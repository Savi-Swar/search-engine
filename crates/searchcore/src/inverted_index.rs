//! An inverted index with BM25 scoring.
//!
//! Layout: a sorted term dictionary, one posting list per term holding
//! `(doc_id, tf)` pairs in increasing `doc_id`, per-document lengths, and
//! an external-id table. Build is single-pass with an in-memory map; query
//! evaluation is document-at-a-time over the matching posting lists with a
//! bounded min-heap for the top-k.
//!
//! With `Bm25Params::block_max` set, evaluation uses block-max WAND (Ding and
//! Suel, SIGIR 2011): each posting list is cut into blocks of `BLOCK`
//! postings, and each block keeps its last doc id, largest tf and smallest
//! document length. BM25 rises with tf and falls with document length for any
//! `k1 >= 0` and `b` in `[0, 1]`, so those two numbers give an upper bound on
//! the block's term score whatever the parameters, the collection statistics
//! or the norm quantisation (Lucene's one-byte lengths are monotone too).
//! Documents whose bound cannot beat the current k-th score are skipped. The
//! result is the same top-k with the same scores as exhaustive evaluation.

use crate::analyzer::Analyzer;
use crate::io::*;
use crate::packed::{Packed, PackedList};
use crate::storage::{Arr, Reader, StrTable, Writer, heap, invalid};
use memmap2::{Mmap, MmapMut};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering as AtomicOrdering};
use std::sync::{Arc, RwLock};

mod merge;
mod reorder;
pub use merge::MergeStats;
pub use reorder::{BpParams, BpStats};

const MAGIC: &[u8; 4] = b"SEII";
/// Version 1: length-prefixed strings and arrays back to back, read into the
/// heap. Version 2: 8-byte aligned sections (`storage`), memory-mapped on
/// load, with the block-max metadata and the sorted external-id order stored
/// so loading reads nothing but the small headers and string tables.
///
/// Version 3 is version 2 with the two posting arrays (`docs`, `tfs`: 8 bytes
/// a posting) replaced by the bit-packed blocks of `packed`: the blocks'
/// bytes, a start offset per block and two width bytes per block. Everything
/// else, the block-max metadata included, is laid out as in version 2.
const VERSION_V1: u32 = 1;
const VERSION: u32 = 2;
const VERSION_V3: u32 = 3;

#[derive(Clone, Copy, Debug)]
pub struct Bm25Params {
    pub k1: f32,
    pub b: f32,
    /// Quantise document lengths the way Lucene stores norms (one byte,
    /// `SmallFloat.intToByte4`: exact up to 40, then 24 plus the top four bits of
    /// the length minus 24, rounded down).
    /// Off by default; on, it reproduces Lucene's lossy length normalisation.
    pub lucene_norms: bool,
    /// Block-max WAND instead of exhaustive document-at-a-time scoring. Same
    /// top-k and scores; fewer documents scored.
    pub block_max: bool,
    /// MaxScore (Turtle and Flood, 1995), the default: candidates come only
    /// from the lists that could still lift a document into the top-k, and
    /// the other lists are probed in order of their bound until the document
    /// cannot make it. Same top-k and scores as exhaustive scoring. Takes
    /// precedence over `block_max`; with both off, every posting is scored
    /// (the reference the equality checks compare against).
    pub maxscore: bool,
    /// With `maxscore`, skip ranges of candidates with the essential lists'
    /// block bounds before visiting them (block-max MaxScore): when the
    /// current blocks' bounds plus the non-essential lists' bounds cannot
    /// beat the k-th score, no document up to the end of the shortest of
    /// those blocks can, so every essential cursor moves past it. A candidate
    /// that survives is first bounded with its own term frequencies and its
    /// blocks' shortest documents, so most are rejected before their length
    /// is read. Same top-k and scores. Off by default: plain MaxScore stays
    /// the default path.
    pub block_maxscore: bool,
    /// With `maxscore`: how many postings ahead to prefetch the length (or
    /// cached norm) of each essential list's upcoming documents; 0 is off.
    /// Changes no result, only when memory is fetched.
    pub prefetch: u8,
    /// With `maxscore`: read each candidate's BM25 norm from a per-document
    /// table instead of computing it from the length. The table holds the
    /// values `norm` returns, so scores are bit-identical; it is built on
    /// first use (4 bytes per document) and rebuilt when k1, b, the average
    /// length or `lucene_norms` change.
    pub norm_table: bool,
    /// With `maxscore` (not `block_maxscore`): find the next candidate in the
    /// same pass over the essential lists that scores the current one, so a
    /// step scans them once instead of twice. When the essential set shrinks
    /// the fused minimum is dropped and the new set scanned, so the
    /// candidates, results and every work counter but `pivot_scan` are
    /// unchanged; `pivot_scan` also counts the dropped passes' comparisons,
    /// at most the query's terms squared more.
    pub fused_pivot: bool,
    /// With `maxscore` (not `block_maxscore`), 0 is off: every posting list
    /// of at least `TIER_MIN_DF` postings gets a high tier, a copy of its
    /// postings whose term score (without the query weight) is at least
    /// `cut`, the score of its `df / tiers`-th best posting. The query then
    /// reads two lists for such a term: the high tier, with the list's bound,
    /// and the whole list, bounded by `cut` and passing over the high tier's
    /// documents. A document is scored from exactly one of the two, with the
    /// same arithmetic, so results and scores are bit-identical; the low
    /// postings stop being candidates once the k-th score is out of reach of
    /// `cut` plus the other lists' bounds. The tiers are built on first use
    /// and rebuilt when k1, b, the average length, `lucene_norms` or `tiers`
    /// change.
    pub tiers: u32,
    /// With `maxscore` (not `block_maxscore`, not `tiers`), 0 or 1 is off: a
    /// long query is evaluated as `ranges` MaxScore runs over consecutive
    /// doc-id ranges at once, one thread each, that share one k-th score: a
    /// range takes the highest k-th score any range has reached as its own
    /// threshold when that is higher. A document is pruned only when its
    /// bound cannot reach a threshold that k documents of some range already
    /// reach, so it cannot be in the top k, and the ranges' heaps merged give
    /// the serial top k and scores. Which documents are pruned depends on
    /// timing, so the work counters vary from run to run; results do not.
    pub ranges: u8,
    /// With `ranges`: cut the doc ids where the query's postings split into
    /// equal parts (sampled at block ends), instead of into equal doc-id spans.
    pub range_mass: bool,
    /// With `ranges`: split only a query whose lists hold at least
    /// `range_min` postings per document of the collection (0 splits all).
    pub range_min: f32,
    /// With `maxscore` (not `tiers`): a lower bound on the k-th score the
    /// caller already knows, such as a k-th score another shard of the same
    /// collection reached with the same statistics. MaxScore starts its
    /// threshold there instead of at minus infinity, so a document whose
    /// bound is clearly below it is never scored. While `floor` is at most
    /// the true k-th score the top k and their scores are unchanged (a
    /// document scoring exactly the floor is kept); above it, the result
    /// holds only documents that could beat the floor and may have fewer than
    /// k. Minus infinity (the default) is off; block-max WAND and exhaustive
    /// evaluation ignore it.
    pub floor: f32,
}

/// The shortest posting list `Bm25Params::tiers` splits.
pub const TIER_MIN_DF: usize = 4096;

impl Default for Bm25Params {
    /// Pyserini / Anserini defaults, which are what the BEIR reference numbers
    /// use, evaluated with MaxScore (exact, so the evaluator never changes a
    /// result; `bench/wand_equality.py` checks that on all 13 BEIR datasets).
    fn default() -> Self {
        Bm25Params {
            k1: 0.9,
            b: 0.4,
            lucene_norms: false,
            block_max: false,
            maxscore: true,
            block_maxscore: false,
            prefetch: 0,
            norm_table: false,
            fused_pivot: false,
            tiers: 0,
            ranges: 0,
            range_mass: false,
            range_min: 0.0,
            floor: f32::NEG_INFINITY,
        }
    }
}

/// Postings per block for block-max WAND, by default
/// (`InvertedIndex::set_block_size` changes it).
pub const BLOCK: usize = 128;

/// The largest block size an index can have. A packed block of consecutive
/// documents with frequency 1 takes no bytes, so without a bound a file could
/// claim a list as long as the collection for every term at a few bytes a
/// term: postings by the square of the file's size, all of which `load`
/// decodes to check. With the bound a block's 22 bytes of metadata, start
/// and widths stand for at most 65,536 postings, so the work is linear in
/// the file.
pub const MAX_BLOCK: usize = 1 << 16;

/// The two raw posting arrays, `docs` and `tfs`.
type RawPostings<'a> = (&'a [u32], &'a [u32]);

/// Per-block metadata, computed from the postings (not stored in the file).
/// Term `i`'s blocks are `offsets[i]..offsets[i + 1]` in the other vectors.
#[derive(Default)]
struct Blocks {
    /// postings per block
    size: usize,
    offsets: Arr<u64>,
    last_doc: Arr<u32>,
    max_tf: Arr<u32>,
    min_len: Arr<u32>,
}

fn compute_blocks(
    offsets: &[u64],
    docs: &[u32],
    tfs: &[u32],
    doc_len: &[u32],
    size: usize,
) -> Blocks {
    let mut b_offsets = Vec::with_capacity(offsets.len());
    let (mut last_doc, mut max_tf, mut min_len) = (Vec::new(), Vec::new(), Vec::new());
    b_offsets.push(0);
    for w in offsets.windows(2) {
        let (start, end) = (w[0] as usize, w[1] as usize);
        let mut i = start;
        while i < end {
            let j = (i + size).min(end);
            last_doc.push(docs[j - 1]);
            max_tf.push(tfs[i..j].iter().copied().max().unwrap_or(0));
            min_len.push(
                docs[i..j]
                    .iter()
                    .map(|&d| doc_len[d as usize])
                    .min()
                    .unwrap_or(0),
            );
            i = j;
        }
        b_offsets.push(last_doc.len() as u64);
    }
    Blocks {
        size,
        offsets: b_offsets.into(),
        last_doc: last_doc.into(),
        max_tf: max_tf.into(),
        min_len: min_len.into(),
    }
}

/// Bits needed to store `v`: 0 for 0, 32 for `u32::MAX`.
#[inline]
pub fn bit_width(v: u32) -> u32 {
    32 - v.leading_zeros()
}

/// `InvertedIndex::packed_estimate`'s answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedEstimate {
    pub postings: u64,
    pub blocks: u64,
    /// bytes of the packed doc-id gaps, each block padded to a byte
    pub doc_bytes: u64,
    /// bytes of the packed term frequencies, each block padded to a byte
    pub tf_bytes: u64,
    /// postings stored at each doc-gap width, 0 to 32 bits
    pub doc_width_hist: [u64; 33],
    /// postings stored at each frequency width, 0 to 32 bits
    pub tf_width_hist: [u64; 33],
}

impl Default for PackedEstimate {
    fn default() -> Self {
        PackedEstimate {
            postings: 0,
            blocks: 0,
            doc_bytes: 0,
            tf_bytes: 0,
            doc_width_hist: [0; 33],
            tf_width_hist: [0; 33],
        }
    }
}

/// Whether every term's postings are strictly increasing doc ids below `m`
/// and, given block metadata, every term has one block per `size` postings
/// whose `last_doc` is that block's last posting. The evaluators rely on all
/// of it; `offsets` must already be checked monotonic and to end at
/// `docs.len()`, and `blocks.offsets` to have one entry per term plus one.
fn postings_valid(offsets: &[u64], docs: &[u32], m: usize, blocks: Option<&Blocks>) -> bool {
    for (t, w) in offsets.windows(2).enumerate() {
        let p = &docs[w[0] as usize..w[1] as usize];
        if !p.windows(2).all(|x| x[0] < x[1]) || p.last().is_some_and(|&d| d as usize >= m) {
            return false;
        }
        if let Some(b) = blocks {
            let (bs, be) = (b.offsets[t] as usize, b.offsets[t + 1] as usize);
            if be - bs != p.len().div_ceil(b.size) {
                return false;
            }
            for (j, &last) in b.last_doc[bs..be].iter().enumerate() {
                if last != p[((j + 1) * b.size).min(p.len()) - 1] {
                    return false;
                }
            }
        }
    }
    true
}

/// First index `i` with `xs[i] >= target` in a sorted slice, searched
/// exponentially from the front: O(log distance) rather than O(log len), which
/// is what block-max WAND's many short cursor moves need.
#[inline]
pub(crate) fn gallop(xs: &[u32], target: u32) -> usize {
    if xs.first().is_none_or(|&x| x >= target) {
        return 0;
    }
    let mut bound = 1;
    while bound < xs.len() && xs[bound] < target {
        bound *= 2;
    }
    let lo = bound / 2;
    let hi = (bound + 1).min(xs.len());
    lo + xs[lo..hi].partition_point(|&x| x < target)
}

/// Lucene `SmallFloat.intToByte4` followed by `byte4ToInt`: the document
/// length Lucene's BM25 actually sees after storing the norm in one byte.
/// Lengths under `NUM_FREE_VALUES` are stored as they are; that constant is
/// `255 - longToInt4(Integer.MAX_VALUE)` = 255 - 231 = 24 (it was 40 here
/// until 2026-12-30, which decoded most lengths of 41 and up to the wrong
/// bucket, e.g. 167 to 160 where Lucene gives 152).
pub fn lucene_length(len: u32) -> u32 {
    const FREE: u32 = 24;
    if len < FREE {
        return len;
    }
    let i = len - FREE;
    let num_bits = 32 - i.leading_zeros();
    let encoded = if num_bits < 4 {
        i
    } else {
        let shift = num_bits - 4;
        ((i >> shift) & 0x07) | ((shift + 1) << 3)
    };
    // decode
    let bits = encoded & 0x07;
    let shift = encoded >> 3;
    let decoded = if shift == 0 {
        bits
    } else {
        (bits | 0x08) << (shift - 1)
    };
    decoded + FREE
}

/// Collection statistics BM25 scores against. By default an index uses its
/// own; a segment of a larger live index or a shard of a distributed one is
/// given the global statistics so scores are comparable across pieces, as
/// Lucene scores every segment with `IndexSearcher`'s collection statistics.
#[derive(Clone, Debug, Default)]
pub struct CollectionStats {
    pub num_docs: u64,
    pub total_len: u64,
    /// document frequency per analyzed term; terms absent here fall back to the
    /// local document frequency
    pub df: HashMap<String, u64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Hit {
    pub doc: u32,
    pub score: f32,
}

#[derive(Default)]
pub struct IndexBuilder {
    analyzer: Analyzer,
    /// term -> postings (doc_id, tf), doc ids appended in increasing order
    postings: HashMap<String, Vec<(u32, u32)>>,
    doc_len: Vec<u32>,
    ext_ids: Vec<String>,
}

impl IndexBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, ext_id: &str, text: &str) {
        let doc = self.doc_len.len() as u32;
        let toks = self.analyzer.analyze(text);
        self.doc_len.push(toks.len() as u32);
        self.ext_ids.push(ext_id.to_string());
        let mut tf: HashMap<String, u32> = HashMap::new();
        for t in toks {
            *tf.entry(t).or_insert(0) += 1;
        }
        for (t, f) in tf {
            self.postings.entry(t).or_default().push((doc, f));
        }
    }

    pub fn build(self) -> InvertedIndex {
        let mut terms: Vec<(String, Vec<(u32, u32)>)> = self.postings.into_iter().collect();
        terms.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        let mut dict = Vec::with_capacity(terms.len());
        let mut offsets = Vec::with_capacity(terms.len() + 1);
        let mut docs = Vec::new();
        let mut tfs = Vec::new();
        offsets.push(0u64);
        for (t, p) in terms {
            dict.push(t);
            for (d, f) in p {
                docs.push(d);
                tfs.push(f);
            }
            offsets.push(docs.len() as u64);
        }
        let n = self.doc_len.len();
        let avg = if n == 0 {
            0.0
        } else {
            self.doc_len.iter().map(|&l| l as f64).sum::<f64>() / n as f64
        };
        let blocks = compute_blocks(&offsets, &docs, &tfs, &self.doc_len, BLOCK);
        InvertedIndex {
            analyzer: self.analyzer,
            dict: StrTable::from_strings(&dict),
            offsets: offsets.into(),
            docs: docs.into(),
            tfs: tfs.into(),
            packed: None,
            doc_len: self.doc_len.into(),
            avg_doc_len: avg as f32,
            ext_order: sorted_order(&self.ext_ids).into(),
            ext_ids: StrTable::from_strings(&self.ext_ids),
            blocks,
            norm_cache: RwLock::default(),
            tier_cache: RwLock::default(),
        }
    }
}

/// Every array is an `Arr`: on the heap after a build or a version-1 load,
/// a window into the file's memory map after a version-2 or version-3 load.
pub struct InvertedIndex {
    analyzer: Analyzer,
    /// terms in sorted order
    dict: StrTable,
    /// offsets[i]..offsets[i+1] is the posting range for dict[i]
    offsets: Arr<u64>,
    docs: Arr<u32>,
    tfs: Arr<u32>,
    /// the postings bit-packed instead (`pack`, or a version-3 load); `docs`
    /// and `tfs` are then empty
    packed: Option<Packed>,
    doc_len: Arr<u32>,
    avg_doc_len: f32,
    ext_ids: StrTable,
    /// internal doc ids sorted by external id (stable, so of equal ids the
    /// last added sorts last and wins a lookup)
    ext_order: Arr<u32>,
    /// block-max metadata
    blocks: Blocks,
    /// the per-document norms of `Bm25Params::norm_table`, for one parameter set
    norm_cache: RwLock<Option<Arc<NormTable>>>,
    /// the high tiers of `Bm25Params::tiers`, for one parameter set
    tier_cache: RwLock<Option<Arc<TierTable>>>,
}

/// The high tiers of `Bm25Params::tiers` for one (k1, b, average length,
/// lucene_norms, tiers): per split term, its cut and the postings at or above it.
struct TierTable {
    key: (u32, u32, u32, bool, u32),
    tiers: HashMap<usize, Tier>,
    /// On a packed index the tiers are packed too, in the index's block
    /// size, so a query reads both kinds of list as one type: every tier's
    /// blocks in term order, and the last doc id of each block.
    packed: Option<(Packed, Vec<u32>)>,
}

struct Tier {
    cut: f32,
    /// postings held
    len: usize,
    /// the postings (raw index; empty once packed)
    docs: Vec<u32>,
    tfs: Vec<u32>,
    /// packed index: the number of the tier's first block, and its blocks
    first: usize,
    blocks: usize,
}

/// A posting's term score without the query weight. Which tier a posting
/// belongs to is decided by this one function, at build and at query time.
#[inline(always)]
fn impact(tf: f32, norm: f32, k1: f32) -> f32 {
    tf * (k1 + 1.0) / (tf + norm)
}

/// `InvertedIndex::norm` of every document for one (k1, b, average length,
/// lucene_norms).
struct NormTable {
    key: (u32, u32, u32, bool),
    norms: Vec<f32>,
}

/// Ask the CPU to start loading `xs[i]`. A hint: it reads nothing and cannot
/// fault, and an index past the end is ignored.
#[inline(always)]
fn prefetch_read<T>(xs: &[T], i: usize) {
    if i < xs.len() {
        let p = xs.as_ptr().wrapping_add(i);
        #[cfg(target_arch = "x86_64")]
        #[allow(unused_unsafe)]
        unsafe {
            use core::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
            _mm_prefetch::<{ _MM_HINT_T0 }>(p as *const i8);
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) p, options(nostack, preserves_flags, readonly));
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let _ = p;
    }
}

/// Work counters of query evaluation, for profiling the two evaluators.
/// Counts are exact and machine-independent, unlike times.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EvalStats {
    /// query terms that have a posting list
    pub terms: u64,
    /// postings in those lists: what exhaustive evaluation reads
    pub postings_total: u64,
    /// documents fully scored
    pub scored: u64,
    /// term scores computed (one per matching posting of a scored document)
    pub postings_scored: u64,
    /// loop steps: candidate documents (exhaustive) or pivot steps (block-max)
    pub steps: u64,
    /// cursors visited in pivot selection, summed over steps
    pub pivot_scan: u64,
    /// cursor-order sorts and the cursors they sorted, summed
    pub sorts: u64,
    pub sort_len: u64,
    /// block bounds looked up, and steps where they could not beat theta
    /// (in MaxScore: candidates whose partial score plus the remaining list
    /// bounds could not beat theta)
    pub block_checks: u64,
    pub block_skips: u64,
    /// block-max MaxScore: ranges of candidates skipped on the essential
    /// lists' block bounds, without visiting their documents
    pub range_skips: u64,
    /// block-max MaxScore: candidates rejected on their term frequencies and
    /// their blocks' shortest documents, before their length is read
    pub doc_skips: u64,
    /// cursor seeks (binary searches in a posting list) and postings they passed
    pub seeks: u64,
    pub postings_skipped: u64,
    /// documents pushed into the top-k heap
    pub heap_pushes: u64,
    /// `Bm25Params::ranges`: the doc-id ranges a split query ran as (0 when
    /// it ran whole)
    pub ranges: u64,
    /// times a range published a higher k-th score to the others
    pub shares: u64,
    /// CPU time of the threads a split query started, in nanoseconds (the
    /// calling thread's own time is the caller's to measure: `thread_cpu_ns`)
    pub cpu_ns: u64,
}

/// CPU time the calling thread has used, in nanoseconds.
pub fn thread_cpu_ns() -> u64 {
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `t` is a valid timespec for the call to fill in.
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) };
    if rc != 0 {
        return 0;
    }
    t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64
}

impl std::ops::AddAssign for EvalStats {
    fn add_assign(&mut self, o: Self) {
        self.terms += o.terms;
        self.postings_total += o.postings_total;
        self.scored += o.scored;
        self.postings_scored += o.postings_scored;
        self.steps += o.steps;
        self.pivot_scan += o.pivot_scan;
        self.sorts += o.sorts;
        self.sort_len += o.sort_len;
        self.block_checks += o.block_checks;
        self.block_skips += o.block_skips;
        self.range_skips += o.range_skips;
        self.doc_skips += o.doc_skips;
        self.seeks += o.seeks;
        self.postings_skipped += o.postings_skipped;
        self.heap_pushes += o.heap_pushes;
        self.ranges += o.ranges;
        self.shares += o.shares;
        self.cpu_ns += o.cpu_ns;
    }
}

#[derive(PartialEq)]
struct HeapItem(f32, u32);
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapItem {
    // Min-heap on score; ties broken so the larger doc id is "smaller"
    // (evicted first), giving deterministic ascending-doc-id ordering on ties.
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .0
            .total_cmp(&self.0)
            .then_with(|| self.1.cmp(&other.1))
    }
}

/// Internal doc ids ordered by external id; a stable sort keeps equal ids in
/// insertion order.
fn sorted_order<S: AsRef<str>>(ids: &[S]) -> Vec<u32> {
    let mut order: Vec<u32> = (0..ids.len() as u32).collect();
    order.sort_by(|&a, &b| ids[a as usize].as_ref().cmp(ids[b as usize].as_ref()));
    order
}

impl InvertedIndex {
    /// Write the index to one file, in the format it is held in: version 3
    /// when the postings are packed (`pack`, or a version-3 load), version 2
    /// otherwise. The file is written next to `path` and renamed over it, so
    /// a process that has the old file mapped keeps reading the old contents.
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        self.save_as(path, self.is_packed())
    }

    /// `save`, choosing the format: version 3 (`packed`) or version 2. An
    /// index held the other way is converted on the way out and does not
    /// change itself.
    pub fn save_as(&self, path: &Path, packed: bool) -> std::io::Result<()> {
        let mut tmp_name = path.file_name().unwrap_or_default().to_os_string();
        tmp_name.push(format!(".tmp{}", std::process::id()));
        let tmp = path.with_file_name(tmp_name);
        let result = self
            .write_file(&tmp, packed)
            .and_then(|()| std::fs::rename(&tmp, path));
        if result.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        result
    }

    fn write_file(&self, path: &Path, packed: bool) -> std::io::Result<()> {
        let mut f = BufWriter::new(File::create(path)?);
        self.save_to_as(&mut f, packed)?;
        f.flush()?;
        f.get_ref().sync_all()
    }

    /// Write the index to any writer in the format it is held in: the bytes
    /// `save` puts in a file, so a segment can be one value in another store.
    pub fn save_to(&self, w: &mut impl Write) -> std::io::Result<()> {
        self.save_to_as(w, self.is_packed())
    }

    /// `save_to`, choosing the format as `save_as` does.
    pub fn save_to_as(&self, w: &mut impl Write, packed: bool) -> std::io::Result<()> {
        let (made_packed, made_raw);
        let (raw, pk): (Option<RawPostings>, Option<&Packed>) = match (&self.packed, packed) {
            (None, false) => (Some((&self.docs, &self.tfs)), None),
            (Some(p), true) => (None, Some(p)),
            (None, true) => {
                made_packed =
                    Packed::from_raw(&self.offsets, &self.docs, &self.tfs, self.blocks.size)
                        .map_err(invalid)?;
                (None, Some(&made_packed))
            }
            (Some(p), false) => {
                made_raw = p.to_raw(&self.offsets, &self.blocks.offsets, self.blocks.size);
                (Some((&made_raw.0, &made_raw.1)), None)
            }
        };
        w.write_all(MAGIC)?;
        write_u32(w, if packed { VERSION_V3 } else { VERSION })?;
        write_f32(w, self.avg_doc_len)?;
        write_u32(w, self.blocks.size as u32)?;
        let mut wr = Writer::new(&mut *w, 16);
        wr.strings(&self.dict)?;
        wr.arr(&self.offsets)?;
        if let Some((docs, tfs)) = raw {
            wr.arr(docs)?;
            wr.arr(tfs)?;
        }
        if let Some(p) = pk {
            wr.arr(&p.bytes)?;
            wr.arr(&p.starts)?;
            wr.arr(&p.widths)?;
        }
        wr.arr(&self.doc_len)?;
        wr.strings(&self.ext_ids)?;
        wr.arr(&self.ext_order)?;
        wr.arr(&self.blocks.offsets)?;
        wr.arr(&self.blocks.last_doc)?;
        wr.arr(&self.blocks.max_tf)?;
        wr.arr(&self.blocks.min_len)?;
        wr.into_inner();
        w.flush()
    }

    /// Load an index. A version-2 or version-3 file is memory-mapped: its
    /// arrays stay in the page cache, not on the heap, and loading reads the
    /// string tables, the array offsets, the external-id order and every
    /// posting once to validate them. A version-1 file is read into the heap
    /// as before.
    pub fn load(path: &Path) -> std::io::Result<InvertedIndex> {
        let mut head = [0u8; 8];
        File::open(path)?.read_exact(&mut head)?;
        if &head[..4] != MAGIC {
            return Err(invalid("not an index file"));
        }
        match u32::from_le_bytes(head[4..8].try_into().unwrap()) {
            VERSION_V1 => Self::load_v1(&mut BufReader::with_capacity(1 << 20, File::open(path)?)),
            // SAFETY: the map is read-only and shared; `save` never writes an
            // existing file in place (it renames a new one over it). Another
            // program truncating the file under us is outside what this guards.
            v @ (VERSION | VERSION_V3) => {
                Self::load_mapped(Arc::new(unsafe { Mmap::map(&File::open(path)?)? }), v)
            }
            v => Err(invalid(&format!("unsupported index version {v}"))),
        }
    }

    /// Load an index from any reader of the bytes `save_to` wrote (or an
    /// older version-1 file's bytes).
    pub fn load_from(r: &mut impl Read) -> std::io::Result<InvertedIndex> {
        let mut bytes = Vec::new();
        r.read_to_end(&mut bytes)?;
        Self::from_bytes(&bytes)
    }

    /// Load an index from its serialised bytes. A version-2 or version-3
    /// index is copied once into an anonymous memory map and validated like
    /// a file, so `is_mapped` is true for it too, but its pages are this
    /// process's own memory, not page cache.
    pub fn from_bytes(bytes: &[u8]) -> std::io::Result<InvertedIndex> {
        if bytes.len() < 8 || &bytes[..4] != MAGIC {
            return Err(invalid("not an index file"));
        }
        match u32::from_le_bytes(bytes[4..8].try_into().unwrap()) {
            VERSION_V1 => Self::load_v1(&mut &bytes[..]),
            v @ (VERSION | VERSION_V3) => {
                let mut map = MmapMut::map_anon(bytes.len())?;
                map.copy_from_slice(bytes);
                Self::load_mapped(Arc::new(map.make_read_only()?), v)
            }
            v => Err(invalid(&format!("unsupported index version {v}"))),
        }
    }

    /// A version-2 or version-3 file from its map.
    fn load_mapped(map: Arc<Mmap>, version: u32) -> std::io::Result<InvertedIndex> {
        if map.len() < 16 {
            return Err(invalid("index file truncated"));
        }
        let avg_doc_len = f32::from_le_bytes(map[8..12].try_into().unwrap());
        let block_size = u32::from_le_bytes(map[12..16].try_into().unwrap()) as usize;
        let mut r = Reader::new(map, 16);
        let dict = r.strings()?;
        let offsets: Arr<u64> = r.arr()?;
        let (docs, tfs, packed): (Arr<u32>, Arr<u32>, Option<Packed>) = if version == VERSION_V3 {
            let packed = Packed {
                bytes: r.arr()?,
                starts: r.arr()?,
                widths: r.arr()?,
            };
            (Arr::default(), Arr::default(), Some(packed))
        } else {
            (r.arr()?, r.arr()?, None)
        };
        let doc_len: Arr<u32> = r.arr()?;
        let ext_ids = r.strings()?;
        let ext_order: Arr<u32> = r.arr()?;
        let blocks = Blocks {
            size: block_size,
            offsets: r.arr()?,
            last_doc: r.arr()?,
            max_tf: r.arr()?,
            min_len: r.arr()?,
        };
        if !r.at_end() {
            return Err(invalid("trailing data in index file"));
        }
        let m = doc_len.len();
        let consistent = (1..=MAX_BLOCK).contains(&block_size)
            && offsets.len() == dict.len() + 1
            && offsets.first() == Some(&0)
            && offsets.windows(2).all(|w| w[0] <= w[1])
            && ext_ids.len() == m
            && ext_order.len() == m
            && ext_order.iter().all(|&d| (d as usize) < m)
            && blocks.offsets.len() == dict.len() + 1
            && blocks.offsets.first() == Some(&0)
            && blocks.offsets.windows(2).all(|w| w[0] <= w[1])
            && blocks.offsets.last().copied() == Some(blocks.last_doc.len() as u64)
            && blocks.max_tf.len() == blocks.last_doc.len()
            && blocks.min_len.len() == blocks.last_doc.len()
            && match &packed {
                None => {
                    offsets.last().copied() == Some(docs.len() as u64)
                        && docs.len() == tfs.len()
                        && postings_valid(&offsets, &docs, m, Some(&blocks))
                }
                Some(p) => p.valid(&offsets, &blocks.offsets, &blocks.last_doc, block_size, m),
            };
        // That last check reads every posting once (and so brings the file
        // into the page cache): a corrupt posting is a load error rather than
        // a panic in the middle of a query.
        if !consistent {
            return Err(invalid("inconsistent index file"));
        }
        Ok(InvertedIndex {
            analyzer: Analyzer::new(),
            dict,
            offsets,
            docs,
            tfs,
            packed,
            doc_len,
            avg_doc_len,
            ext_ids,
            ext_order,
            blocks,
            norm_cache: RwLock::default(),
            tier_cache: RwLock::default(),
        })
    }

    fn load_v1(r: &mut impl Read) -> std::io::Result<InvertedIndex> {
        check_magic(r, MAGIC, VERSION_V1)?;
        let avg_doc_len = read_f32(r)?;
        let n = read_u64(r)? as usize;
        let mut dict = Vec::with_capacity(n);
        for _ in 0..n {
            dict.push(read_str(r)?);
        }
        let offsets = read_u64s(r)?;
        let docs = read_u32s(r)?;
        let tfs = read_u32s(r)?;
        let doc_len = read_u32s(r)?;
        let m = read_u64(r)? as usize;
        let mut ext_ids = Vec::with_capacity(m);
        for _ in 0..m {
            ext_ids.push(read_str(r)?);
        }
        let consistent = offsets.len() == dict.len() + 1
            && offsets.first() == Some(&0)
            && offsets.windows(2).all(|w| w[0] <= w[1])
            && offsets.last().copied() == Some(docs.len() as u64)
            && docs.len() == tfs.len()
            && doc_len.len() == m
            && postings_valid(&offsets, &docs, m, None);
        if !consistent {
            return Err(invalid("inconsistent index file"));
        }
        let blocks = compute_blocks(&offsets, &docs, &tfs, &doc_len, BLOCK);
        Ok(InvertedIndex {
            analyzer: Analyzer::new(),
            dict: StrTable::from_strings(&dict),
            offsets: offsets.into(),
            docs: docs.into(),
            tfs: tfs.into(),
            packed: None,
            doc_len: doc_len.into(),
            avg_doc_len,
            ext_order: sorted_order(&ext_ids).into(),
            ext_ids: StrTable::from_strings(&ext_ids),
            blocks,
            norm_cache: RwLock::default(),
            tier_cache: RwLock::default(),
        })
    }

    /// Number of postings (document, term) pairs in the index.
    pub fn num_postings(&self) -> usize {
        self.offsets.last().copied().unwrap_or(0) as usize
    }

    /// Whether the postings are held bit-packed (what a version-3 file holds).
    pub fn is_packed(&self) -> bool {
        self.packed.is_some()
    }

    /// Bit-pack the postings in place (see `packed`): searches return the
    /// same hits with the same work counters, and `save` then writes format
    /// version 3. Nothing happens to an index that is already packed. A
    /// posting with frequency 0, which no build produces, is an error.
    pub fn pack(&mut self) -> std::io::Result<()> {
        if self.packed.is_none() {
            let packed = Packed::from_raw(&self.offsets, &self.docs, &self.tfs, self.blocks.size)
                .map_err(invalid)?;
            self.packed = Some(packed);
            self.docs = Arr::default();
            self.tfs = Arr::default();
        }
        Ok(())
    }

    /// Unpack the postings in place onto the heap, 8 bytes each; the reverse
    /// of `pack`. Nothing happens to an index that is not packed.
    pub fn unpack(&mut self) {
        if let Some(p) = self.packed.take() {
            let (docs, tfs) = p.to_raw(&self.offsets, &self.blocks.offsets, self.blocks.size);
            self.docs = docs.into();
            self.tfs = tfs.into();
        }
    }

    /// Number of block-max blocks over all terms.
    pub fn num_blocks(&self) -> usize {
        self.blocks.last_doc.len()
    }

    /// Bytes of each array as `save` writes it (the payload, without the
    /// 8-byte length each section carries), in file order. A packed index
    /// has `packed_bytes`, `packed_starts` and `packed_widths` where a raw
    /// one has `docs` and `tfs`.
    pub fn section_bytes(&self) -> Vec<(&'static str, usize)> {
        let mut sections = vec![
            ("dict_bytes", self.dict.payload_bytes().0),
            ("dict_ends", self.dict.payload_bytes().1),
            ("offsets", self.offsets.len() * 8),
        ];
        match &self.packed {
            None => sections.extend([("docs", self.docs.len() * 4), ("tfs", self.tfs.len() * 4)]),
            Some(p) => sections.extend([
                ("packed_bytes", p.bytes.len()),
                ("packed_starts", p.starts.len() * 8),
                ("packed_widths", p.widths.len()),
            ]),
        }
        sections.extend([
            ("doc_len", self.doc_len.len() * 4),
            ("ext_ids_bytes", self.ext_ids.payload_bytes().0),
            ("ext_ids_ends", self.ext_ids.payload_bytes().1),
            ("ext_order", self.ext_order.len() * 4),
            ("blocks_offsets", self.blocks.offsets.len() * 8),
            ("blocks_last_doc", self.blocks.last_doc.len() * 4),
            ("blocks_max_tf", self.blocks.max_tf.len() * 4),
            ("blocks_min_len", self.blocks.min_len.len() * 4),
        ]);
        sections
    }

    /// What the postings would take delta-encoded and bit-packed in blocks of
    /// `size` postings per term (the last block of a term is shorter).
    ///
    /// A block stores, for each posting, `doc - previous doc - 1` (the
    /// previous doc of a term's first posting is -1, so that value is the doc
    /// id itself) at the width of the block's largest such value, and
    /// `tf - 1` at the width of the block's largest. A width of 0 stores
    /// nothing. Each part is padded to a whole byte per block. On a packed
    /// index this unpacks every posting into a temporary copy first.
    pub fn packed_estimate(&self, size: usize) -> PackedEstimate {
        assert!(size > 0, "block size must be positive");
        let unpacked = self
            .packed
            .as_ref()
            .map(|p| p.to_raw(&self.offsets, &self.blocks.offsets, self.blocks.size));
        let (docs, tfs): (&[u32], &[u32]) = match &unpacked {
            Some((d, t)) => (d, t),
            None => (&self.docs, &self.tfs),
        };
        let mut est = PackedEstimate {
            postings: docs.len() as u64,
            ..PackedEstimate::default()
        };
        for w in self.offsets.windows(2) {
            let (start, end) = (w[0] as usize, w[1] as usize);
            let mut prev: i64 = -1;
            let mut i = start;
            while i < end {
                let j = (i + size).min(end);
                let (mut max_gap, mut max_tf) = (0u32, 0u32);
                for p in i..j {
                    let d = docs[p] as i64;
                    max_gap = max_gap.max((d - prev - 1) as u32);
                    prev = d;
                    max_tf = max_tf.max(tfs[p].saturating_sub(1));
                }
                let (wd, wt) = (bit_width(max_gap), bit_width(max_tf));
                let n = (j - i) as u64;
                est.doc_bytes += (n * wd as u64).div_ceil(8);
                est.tf_bytes += (n * wt as u64).div_ceil(8);
                est.doc_width_hist[wd as usize] += n;
                est.tf_width_hist[wt as usize] += n;
                est.blocks += 1;
                i = j;
            }
        }
        est
    }

    /// Whether the postings are read from a memory map (a version-2 or
    /// version-3 load).
    pub fn is_mapped(&self) -> bool {
        match &self.packed {
            Some(p) => p.is_mapped(),
            None => self.docs.is_mapped(),
        }
    }

    /// Drop this process's page-table entries for the whole mapped file
    /// (`madvise(MADV_DONTNEED)`), so that the kernel can evict the file's
    /// page-cache pages (for example through `drop_caches`) and the next
    /// searches read them from disk: how a benchmark sees cold-cache queries,
    /// since `load` reads every posting once. Returns false, doing nothing,
    /// for an index on the heap. Searches stay correct during and after it.
    pub fn release_pages(&self) -> std::io::Result<bool> {
        match self.doc_len.map() {
            // SAFETY: the map is a read-only shared mapping of a file that is
            // never written in place (see `load`). MADV_DONTNEED drops only
            // this process's page-table entries; the next access to a page
            // faults it in again from the page cache or the file, with the
            // same bytes, so every slice borrowed from the map stays valid.
            Some(map) => unsafe {
                map.unchecked_advise(memmap2::UncheckedAdvice::DontNeed)?;
                Ok(true)
            },
            None => Ok(false),
        }
    }

    /// Bytes of index data on the heap; a mapped index has only what was
    /// recomputed after loading (a changed block size) here.
    pub fn heap_bytes(&self) -> usize {
        self.dict.heap_bytes()
            + heap(&self.offsets)
            + heap(&self.docs)
            + heap(&self.tfs)
            + self.packed.as_ref().map_or(0, Packed::heap_bytes)
            + heap(&self.doc_len)
            + self.ext_ids.heap_bytes()
            + heap(&self.ext_order)
            + heap(&self.blocks.offsets)
            + heap(&self.blocks.last_doc)
            + heap(&self.blocks.max_tf)
            + heap(&self.blocks.min_len)
            + self.norm_table_bytes()
    }

    /// Bytes held by the cached norm table (0 until `norm_table` is used).
    pub fn norm_table_bytes(&self) -> usize {
        let cache = self.norm_cache.read().unwrap_or_else(|e| e.into_inner());
        cache.as_ref().map_or(0, |t| t.norms.len() * 4)
    }

    /// The norm table for these parameters, built (and kept, replacing one
    /// for other parameters) when it is not the cached one.
    fn norm_table(&self, params: Bm25Params, avg: f32) -> Arc<NormTable> {
        let key = (
            params.k1.to_bits(),
            params.b.to_bits(),
            avg.to_bits(),
            params.lucene_norms,
        );
        {
            let cache = self.norm_cache.read().unwrap_or_else(|e| e.into_inner());
            if let Some(t) = cache.as_ref().filter(|t| t.key == key) {
                return Arc::clone(t);
            }
        }
        let norms = self
            .doc_len
            .iter()
            .map(|&len| self.norm(len, params, avg))
            .collect();
        let table = Arc::new(NormTable { key, norms });
        *self.norm_cache.write().unwrap_or_else(|e| e.into_inner()) = Some(Arc::clone(&table));
        table
    }

    /// Bytes held by the cached high tiers (0 until `tiers` is used).
    pub fn tier_table_bytes(&self) -> usize {
        let cache = self.tier_cache.read().unwrap_or_else(|e| e.into_inner());
        cache.as_ref().map_or(0, |t| match &t.packed {
            None => t.tiers.values().map(|x| x.len * 8).sum(),
            Some((p, last_doc)) => {
                p.bytes.len() + p.starts.len() * 8 + p.widths.len() + last_doc.len() * 4
            }
        })
    }

    /// Terms split by the cached high tiers, and the postings those hold.
    pub fn tier_table_stats(&self) -> (usize, usize) {
        let cache = self.tier_cache.read().unwrap_or_else(|e| e.into_inner());
        cache.as_ref().map_or((0, 0), |t| {
            (t.tiers.len(), t.tiers.values().map(|x| x.len).sum())
        })
    }

    /// The high tiers for these parameters, built (and kept, replacing those
    /// for other parameters) when they are not the cached ones.
    fn tier_table(&self, params: Bm25Params, avg: f32) -> Arc<TierTable> {
        let key = (
            params.k1.to_bits(),
            params.b.to_bits(),
            avg.to_bits(),
            params.lucene_norms,
            params.tiers,
        );
        {
            let cache = self.tier_cache.read().unwrap_or_else(|e| e.into_inner());
            if let Some(t) = cache.as_ref().filter(|t| t.key == key) {
                return Arc::clone(t);
            }
        }
        use rayon::prelude::*;
        let long: Vec<usize> = (0..self.num_terms())
            .filter(|&i| self.df(i) as usize >= TIER_MIN_DF)
            .collect();
        let mut tiers = long
            .into_par_iter()
            .map(|i| (i, self.build_tier(i, params, avg)))
            .collect();
        let packed = self.packed.is_some().then(|| self.pack_tiers(&mut tiers));
        let table = Arc::new(TierTable { key, tiers, packed });
        *self.tier_cache.write().unwrap_or_else(|e| e.into_inner()) = Some(Arc::clone(&table));
        table
    }

    /// Term `i`'s high tier: its postings whose `impact` is at least that of
    /// its `df / tiers`-th best (ties at the cut included).
    fn build_tier(&self, i: usize, params: Bm25Params, avg: f32) -> Tier {
        fn walk<L: List>(
            ix: &InvertedIndex,
            mut l: L,
            p: Bm25Params,
            avg: f32,
        ) -> Vec<(u32, u32, f32)> {
            let mut out = Vec::with_capacity(l.len());
            while l.doc() != u32::MAX {
                let d = l.doc();
                let tf = l.tf();
                let norm = ix.norm(ix.doc_len[d as usize], p, avg);
                out.push((d, tf, impact(tf as f32, norm, p.k1)));
                l.advance();
            }
            out
        }
        let all = match &self.packed {
            None => {
                let (docs, tfs) = self.postings_of(i);
                walk(self, RawList { docs, tfs, pos: 0 }, params, avg)
            }
            Some(p) => walk(self, self.packed_list(p, i), params, avg),
        };
        let keep = (all.len() / params.tiers.max(1) as usize).max(1);
        let mut imp: Vec<f32> = all.iter().map(|x| x.2).collect();
        let (_, cut, _) = imp.select_nth_unstable_by(keep - 1, |a, b| b.total_cmp(a));
        let cut = *cut;
        let (mut docs, mut tfs) = (Vec::new(), Vec::new());
        for &(d, tf, x) in &all {
            if x >= cut {
                docs.push(d);
                tfs.push(tf);
            }
        }
        Tier {
            cut,
            len: docs.len(),
            docs,
            tfs,
            first: 0,
            blocks: 0,
        }
    }

    /// Pack the tiers of a packed index (`TierTable::packed`).
    fn pack_tiers(&self, tiers: &mut HashMap<usize, Tier>) -> (Packed, Vec<u32>) {
        let size = self.blocks.size;
        let mut terms: Vec<usize> = tiers.keys().copied().collect();
        terms.sort_unstable();
        let (mut offsets, mut docs, mut tfs, mut last_doc) = (vec![0u64], vec![], vec![], vec![]);
        for t in terms {
            let tier = tiers.get_mut(&t).expect("a key of tiers");
            tier.first = last_doc.len();
            last_doc.extend(tier.docs.chunks(size).map(|c| c[c.len() - 1]));
            tier.blocks = last_doc.len() - tier.first;
            docs.append(&mut tier.docs);
            tfs.append(&mut tier.tfs);
            offsets.push(docs.len() as u64);
        }
        let packed = Packed::from_raw(&offsets, &docs, &tfs, size)
            .expect("an index posting has a frequency of at least 1");
        (packed, last_doc)
    }

    pub fn num_docs(&self) -> usize {
        self.doc_len.len()
    }

    pub fn num_terms(&self) -> usize {
        self.dict.len()
    }

    pub fn ext_id(&self, doc: u32) -> &str {
        self.ext_ids.get(doc as usize)
    }

    /// Internal doc id of an external id, if present (the last one added if
    /// the id was added more than once).
    pub fn find(&self, ext_id: &str) -> Option<u32> {
        let order = &self.ext_order;
        let p = order.partition_point(|&d| self.ext_ids.get(d as usize) <= ext_id);
        let d = *order.get(p.checked_sub(1)?)?;
        (self.ext_ids.get(d as usize) == ext_id).then_some(d)
    }

    /// Sum of document lengths (tokens after analysis).
    pub fn total_len(&self) -> u64 {
        self.doc_len.iter().map(|&l| l as u64).sum()
    }

    pub fn avg_doc_len(&self) -> f32 {
        self.avg_doc_len
    }

    /// Analyzed query terms with their local document frequency (0 if absent),
    /// one entry per distinct term. What a coordinator sums over shards.
    pub fn term_stats(&self, query: &str) -> Vec<(String, u64)> {
        let mut seen: Vec<(String, u64)> = Vec::new();
        for t in self.analyzer.analyze(query) {
            if seen.iter().any(|(s, _)| *s == t) {
                continue;
            }
            let df = self.term_id(&t).map_or(0, |i| self.df(i));
            seen.push((t, df));
        }
        seen
    }

    /// Document frequencies of terms that are already analyzed, in order (0
    /// for a term not in the index): what a coordinator caches by term, so it
    /// never analyzes a stemmed term a second time.
    pub fn doc_freqs(&self, terms: &[String]) -> Vec<u64> {
        terms
            .iter()
            .map(|t| self.term_id(t).map_or(0, |i| self.df(i)))
            .collect()
    }

    fn term_id(&self, term: &str) -> Option<usize> {
        let (mut lo, mut hi) = (0, self.dict.len());
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            match self.dict.get(mid).cmp(term) {
                Ordering::Less => lo = mid + 1,
                Ordering::Greater => hi = mid,
                Ordering::Equal => return Some(mid),
            }
        }
        None
    }

    /// Postings of term `i`.
    fn df(&self, i: usize) -> u64 {
        self.offsets[i + 1] - self.offsets[i]
    }

    /// Term `i`'s postings of an index that is not packed.
    fn postings_of(&self, i: usize) -> (&[u32], &[u32]) {
        let (s, e) = (self.offsets[i] as usize, self.offsets[i + 1] as usize);
        (&self.docs[s..e], &self.tfs[s..e])
    }

    /// A cursor at the start of term `i`'s packed postings.
    fn packed_list<'a>(&'a self, packed: &'a Packed, i: usize) -> PackedList<'a> {
        let (bs, be) = (
            self.blocks.offsets[i] as usize,
            self.blocks.offsets[i + 1] as usize,
        );
        PackedList::new(
            packed,
            &self.blocks.last_doc[bs..be],
            bs,
            self.blocks.size,
            self.df(i) as usize,
        )
    }

    /// Lucene's BM25 idf: ln(1 + (N - n + 0.5) / (n + 0.5)).
    fn idf(n: u64, df: u64) -> f32 {
        let (n, df) = (n as f64, df as f64);
        ((1.0 + (n - df + 0.5) / (df + 0.5)).ln()) as f32
    }

    /// Document-at-a-time BM25 over the query terms with this index's own
    /// collection statistics and no deletions.
    pub fn search(&self, query: &str, k: usize, params: Bm25Params) -> Vec<Hit> {
        self.search_with(query, k, params, None, None)
    }

    /// BM25 with optional external collection statistics and a tombstone
    /// bitmap (`deleted[doc]`, length `num_docs`) whose documents are skipped.
    /// Repeated query terms count once per occurrence, as Lucene's
    /// BooleanQuery of TermQuerys does.
    pub fn search_with(
        &self,
        query: &str,
        k: usize,
        params: Bm25Params,
        stats: Option<&CollectionStats>,
        deleted: Option<&[bool]>,
    ) -> Vec<Hit> {
        self.search_with_stats(query, k, params, stats, deleted, &mut EvalStats::default())
    }

    /// `search_with`, adding the evaluation's work to `work`.
    pub fn search_with_stats(
        &self,
        query: &str,
        k: usize,
        params: Bm25Params,
        stats: Option<&CollectionStats>,
        deleted: Option<&[bool]>,
        work: &mut EvalStats,
    ) -> Vec<Hit> {
        let toks = self.analyzer.analyze(query);
        if toks.is_empty() || k == 0 {
            return Vec::new();
        }
        // Weight per distinct term = its count in the query (times idf below).
        let mut counts: HashMap<&str, f32> = HashMap::new();
        for t in &toks {
            *counts.entry(t.as_str()).or_insert(0.0) += 1.0;
        }
        let terms: Vec<(&str, f32)> = counts.into_iter().collect();
        self.search_weighted_stats(&terms, k, params, stats, deleted, work)
    }

    /// For each distinct analyzed term of `query`: the term, its count in the
    /// query, and the scores of the term's best `k` documents for that term
    /// alone, weighted by its count, as the evaluator adds them into a full
    /// score (with `stats` when given). Every document's full score is at
    /// least any one term's part (the parts are non-negative and added in
    /// order), so the k-th largest of any k real documents' parts for one
    /// term, pooled over the shards of a collection searched with the same
    /// statistics, is a valid `Bm25Params::floor` for that collection.
    pub fn term_top_scores(
        &self,
        query: &str,
        k: usize,
        params: Bm25Params,
        stats: Option<&CollectionStats>,
        deleted: Option<&[bool]>,
    ) -> Vec<(String, f32, Vec<f32>)> {
        let toks = self.analyzer.analyze(query);
        let mut counts: Vec<(String, f32)> = Vec::new();
        for t in toks {
            match counts.iter_mut().find(|(u, _)| *u == t) {
                Some((_, c)) => *c += 1.0,
                None => counts.push((t, 1.0)),
            }
        }
        let alone = Bm25Params {
            floor: f32::NEG_INFINITY,
            ranges: 0,
            ..params
        };
        counts
            .into_iter()
            .map(|(t, c)| {
                let hits = self.search_weighted_stats(
                    &[(t.as_str(), c)],
                    k,
                    alone,
                    stats,
                    deleted,
                    &mut EvalStats::default(),
                );
                let scores = hits.iter().map(|h| h.score).collect();
                (t, c, scores)
            })
            .collect()
    }

    /// Postings per block of the block-max metadata.
    pub fn block_size(&self) -> usize {
        self.blocks.size
    }

    /// Recompute the block-max metadata with `size` postings per block.
    /// Results do not change, only how much block-max WAND can skip. A
    /// packed index is unpacked, recut and packed again in blocks of `size`.
    /// `size` is from 1 to `MAX_BLOCK`, the range `load` accepts.
    pub fn set_block_size(&mut self, size: usize) {
        assert!(
            (1..=MAX_BLOCK).contains(&size),
            "block size must be from 1 to {MAX_BLOCK}"
        );
        let was_packed = self.is_packed();
        self.unpack();
        self.blocks = compute_blocks(&self.offsets, &self.docs, &self.tfs, &self.doc_len, size);
        if was_packed {
            self.pack()
                .expect("postings that were packed can be packed again");
        }
    }

    /// BM25 over already-analyzed terms with a query weight each: a term
    /// contributes `weight * idf * tf-saturation`. With integer weights equal
    /// to term counts this is exactly `search_with`; fractional weights are
    /// what query expansion (RM3) produces. Terms with weight <= 0 are skipped.
    pub fn search_weighted(
        &self,
        terms: &[(&str, f32)],
        k: usize,
        params: Bm25Params,
        stats: Option<&CollectionStats>,
        deleted: Option<&[bool]>,
    ) -> Vec<Hit> {
        self.search_weighted_stats(terms, k, params, stats, deleted, &mut EvalStats::default())
    }

    /// `search_weighted`, adding the evaluation's work to `work`.
    pub fn search_weighted_stats(
        &self,
        terms: &[(&str, f32)],
        k: usize,
        params: Bm25Params,
        stats: Option<&CollectionStats>,
        deleted: Option<&[bool]>,
        work: &mut EvalStats,
    ) -> Vec<Hit> {
        if k == 0 {
            return Vec::new();
        }
        let (n, avg) = match stats {
            Some(s) if s.num_docs > 0 => (s.num_docs, s.total_len as f32 / s.num_docs as f32),
            _ => (self.num_docs() as u64, self.avg_doc_len),
        };
        let weighted = terms.iter().filter(|(_, w)| *w > 0.0).filter_map(|(t, c)| {
            self.term_id(t).map(|id| {
                let df = stats
                    .and_then(|s| s.df.get(*t).copied())
                    .unwrap_or(self.df(id));
                (id, c * Self::idf(n, df))
            })
        });
        if params.maxscore && params.tiers > 0 && !params.block_maxscore {
            let avg = avg.max(f32::MIN_POSITIVE);
            let table = self.tier_table(params, avg);
            return match &self.packed {
                None => {
                    let full = |term| {
                        let (docs, tfs) = self.postings_of(term);
                        RawList { docs, tfs, pos: 0 }
                    };
                    fn high(t: &Tier) -> RawList<'_> {
                        RawList {
                            docs: &t.docs,
                            tfs: &t.tfs,
                            pos: 0,
                        }
                    }
                    let cursors = self.tier_cursors(weighted, &table, full, high);
                    self.evaluate::<_, true>(cursors, k, params, avg, deleted, work)
                }
                Some(p) => {
                    let (tp, last_doc) = table.packed.as_ref().expect("packed with the index");
                    let high = |t: &Tier| {
                        let b = &last_doc[t.first..t.first + t.blocks];
                        PackedList::new(tp, b, t.first, self.blocks.size, t.len)
                    };
                    let cursors =
                        self.tier_cursors(weighted, &table, |term| self.packed_list(p, term), high);
                    self.evaluate::<_, true>(cursors, k, params, avg, deleted, work)
                }
            };
        }
        // One copy of the evaluators per kind of list, chosen once a query.
        match &self.packed {
            None => {
                let cursors = weighted
                    .map(|(term, w)| {
                        let (docs, tfs) = self.postings_of(term);
                        let list = RawList { docs, tfs, pos: 0 };
                        Cursor {
                            list,
                            w,
                            term,
                            rank: 0,
                            cut: f32::INFINITY,
                            high: false,
                        }
                    })
                    .collect();
                self.evaluate::<_, false>(cursors, k, params, avg, deleted, work)
            }
            Some(p) => {
                let cursors = weighted
                    .map(|(term, w)| Cursor {
                        list: self.packed_list(p, term),
                        w,
                        term,
                        rank: 0,
                        cut: f32::INFINITY,
                        high: false,
                    })
                    .collect();
                self.evaluate::<_, false>(cursors, k, params, avg, deleted, work)
            }
        }
    }

    /// The cursors of `Bm25Params::tiers`: each term's whole list, then, for
    /// a term with a high tier, the tier (after it, so of two equal bounds
    /// the tier sorts last and is essential whenever the whole list is).
    /// `full` and `high` make the two lists of a term: `RawList`s on a raw
    /// index, `PackedList`s on a packed one (its tiers are packed too).
    fn tier_cursors<'a, L: List>(
        &self,
        weighted: impl Iterator<Item = (usize, f32)>,
        table: &'a TierTable,
        full: impl Fn(usize) -> L,
        high: impl Fn(&'a Tier) -> L,
    ) -> Vec<Cursor<L>> {
        let mut out = Vec::new();
        for (term, w) in weighted {
            let tier = table.tiers.get(&term);
            out.push(Cursor {
                list: full(term),
                w,
                term,
                rank: 0,
                cut: tier.map_or(f32::INFINITY, |t| t.cut),
                high: false,
            });
            if let Some(t) = tier {
                out.push(Cursor {
                    list: high(t),
                    w,
                    term,
                    rank: 0,
                    cut: f32::INFINITY,
                    high: true,
                });
            }
        }
        out
    }

    /// The top `k` of the documents the cursors' lists hold, best first.
    ///
    /// Kept out of line: inlined, both copies (raw and packed lists, three
    /// evaluators each) land in `search_weighted_stats` as one function, and
    /// the raw path measured 5.6% slower than before the evaluators were
    /// generic (`results/raw_path_check.json`).
    #[inline(never)]
    fn evaluate<L: List + Clone + Send, const TIER: bool>(
        &self,
        mut cursors: Vec<Cursor<L>>,
        k: usize,
        params: Bm25Params,
        avg: f32,
        deleted: Option<&[bool]>,
        work: &mut EvalStats,
    ) -> Vec<Hit> {
        // Sum term scores in dictionary order, not in the order the terms
        // arrived: callers build them from a HashMap, whose order differs
        // between calls, and float addition is not associative.
        cursors.sort_by_key(|c| c.term);
        for (r, c) in cursors.iter_mut().enumerate() {
            c.rank = r;
        }
        if cursors.is_empty() {
            return Vec::new();
        }
        let counted = cursors.iter().filter(|c| !TIER || !c.high);
        work.terms += counted.clone().count() as u64;
        let postings: u64 = counted.map(|c| c.len() as u64).sum();
        work.postings_total += postings;
        let avg = avg.max(f32::MIN_POSITIVE);
        let split = !TIER
            && params.ranges > 1
            && !params.block_maxscore
            && postings as f64 >= params.range_min as f64 * self.num_docs() as f64;
        let heap = if params.maxscore {
            let table = params.norm_table.then(|| self.norm_table(params, avg));
            let norms = table.as_ref().map(|t| t.norms.as_slice());
            if split {
                self.maxscore_ranges(&mut cursors, k, params, avg, deleted, norms, work)
            } else {
                let none = AtomicU32::new(0);
                self.maxscore::<L, TIER, false>(
                    &mut cursors,
                    k,
                    params,
                    avg,
                    deleted,
                    norms,
                    work,
                    u32::MAX,
                    &none,
                )
            }
        } else if params.block_max {
            self.block_max_wand(&mut cursors, k, params, avg, deleted, work)
        } else {
            self.exhaustive(&mut cursors, k, params, avg, deleted, work)
        };
        let mut out: Vec<Hit> = heap
            .into_iter()
            .map(|HeapItem(s, d)| Hit { doc: d, score: s })
            .collect();
        out.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.doc.cmp(&b.doc)));
        out
    }

    /// BM25 `norm` term for a document: `k1 * (1 - b + b * dl / avg)`.
    #[inline]
    fn norm(&self, raw_len: u32, params: Bm25Params, avg: f32) -> f32 {
        let dl = if params.lucene_norms {
            lucene_length(raw_len)
        } else {
            raw_len
        } as f32;
        params.k1 * (1.0 - params.b + params.b * dl / avg)
    }

    /// Sum of the term scores of every cursor positioned on `doc`, in
    /// dictionary order (`Cursor::rank`), advancing those cursors past it. Block-max WAND
    /// keeps its cursors sorted by document, so summing in cursor order would
    /// round differently from the exhaustive evaluator (off by an ulp).
    #[inline]
    fn score_and_advance<L: List>(
        &self,
        cursors: &mut [Cursor<L>],
        doc: u32,
        params: Bm25Params,
        avg: f32,
        parts: &mut Vec<(usize, f32)>,
        work: &mut EvalStats,
    ) -> f32 {
        let norm = self.norm(self.doc_len[doc as usize], params, avg);
        let k1 = params.k1;
        parts.clear();
        for c in cursors.iter_mut() {
            if c.doc() == doc {
                let tf = c.tf() as f32;
                parts.push((c.rank, c.w * tf * (k1 + 1.0) / (tf + norm)));
                c.advance();
            }
        }
        work.scored += 1;
        work.postings_scored += parts.len() as u64;
        if !parts.is_sorted_by_key(|p| p.0) {
            parts.sort_unstable_by_key(|p| p.0);
        }
        parts.iter().fold(0.0f32, |acc, p| acc + p.1)
    }

    fn offer(heap: &mut BinaryHeap<HeapItem>, k: usize, score: f32, doc: u32) -> u64 {
        if heap.len() < k {
            heap.push(HeapItem(score, doc));
            1
        } else if let Some(top) = heap.peek()
            && (score > top.0 || (score == top.0 && doc < top.1))
        {
            heap.pop();
            heap.push(HeapItem(score, doc));
            1
        } else {
            0
        }
    }

    fn exhaustive<L: List>(
        &self,
        cursors: &mut [Cursor<L>],
        k: usize,
        params: Bm25Params,
        avg: f32,
        deleted: Option<&[bool]>,
        work: &mut EvalStats,
    ) -> BinaryHeap<HeapItem> {
        let mut heap: BinaryHeap<HeapItem> = BinaryHeap::with_capacity(k + 1);
        let mut parts: Vec<(usize, f32)> = Vec::with_capacity(cursors.len());
        loop {
            // Next candidate = min current doc over cursors.
            let mut cand = u32::MAX;
            for c in cursors.iter() {
                cand = cand.min(c.doc());
            }
            if cand == u32::MAX {
                break;
            }
            work.steps += 1;
            if deleted.is_some_and(|d| d[cand as usize]) {
                for c in cursors.iter_mut() {
                    if c.doc() == cand {
                        c.advance();
                    }
                }
                continue;
            }
            let score = self.score_and_advance(cursors, cand, params, avg, &mut parts, work);
            work.heap_pushes += Self::offer(&mut heap, k, score, cand);
        }
        heap
    }

    /// Upper bound of one block's term score for a cursor with weight `w`.
    #[inline]
    fn block_bound(&self, block: usize, w: f32, params: Bm25Params, avg: f32) -> f32 {
        let tf = self.blocks.max_tf[block] as f32;
        let norm = self.norm(self.blocks.min_len[block], params, avg);
        w * tf * (params.k1 + 1.0) / (tf + norm)
    }

    /// Whole-list score bound per cursor: the largest of its block bounds.
    fn list_bounds<L: List>(
        &self,
        cursors: &[Cursor<L>],
        params: Bm25Params,
        avg: f32,
    ) -> Vec<f32> {
        cursors
            .iter()
            .map(|c| {
                let (s, e) = (
                    self.blocks.offsets[c.term] as usize,
                    self.blocks.offsets[c.term + 1] as usize,
                );
                (s..e)
                    .map(|bi| self.block_bound(bi, c.w, params, avg))
                    .fold(0.0, f32::max)
            })
            .collect()
    }

    /// MaxScore. Lists are ordered by their score bound; the shortest prefix
    /// of low-bound lists whose bounds together cannot beat the k-th best
    /// score so far is "non-essential": a document found only there cannot
    /// enter the top-k. Candidates are the essential lists' documents in
    /// increasing order, so no per-step cursor ordering is needed. A
    /// candidate's essential scores are added, then the non-essential lists,
    /// largest bound first, are moved to it one by one while the partial
    /// score plus the remaining bounds could still beat the threshold. Every
    /// document that could enter the heap is fully scored, in increasing doc
    /// order, with the same summation order as `exhaustive`, so the heap ends
    /// up identical.
    ///
    /// `RANGE` (`Bm25Params::ranges`): the run stops at document `hi` and
    /// shares its k-th score with the other ranges' runs through `shared`
    /// (the bits of a non-negative f32), taking theirs when it is higher.
    #[allow(clippy::too_many_arguments)]
    fn maxscore<L: List, const TIER: bool, const RANGE: bool>(
        &self,
        cursors: &mut [Cursor<L>],
        k: usize,
        params: Bm25Params,
        avg: f32,
        deleted: Option<&[bool]>,
        norms: Option<&[f32]>,
        work: &mut EvalStats,
        hi: u32,
        shared: &AtomicU32,
    ) -> BinaryHeap<HeapItem> {
        debug_assert!(!(TIER && RANGE));
        let hi = if RANGE { hi } else { u32::MAX };
        let mut heap: BinaryHeap<HeapItem> = BinaryHeap::with_capacity(k + 1);
        let mut parts: Vec<(usize, f32)> = Vec::with_capacity(cursors.len());
        let ahead = params.prefetch as usize;
        let mut ub = self.list_bounds(cursors, params, avg);
        // lists sort by their term's whole bound, so a split term's whole list
        // and tier sit side by side where plain MaxScore puts the term
        let key = if TIER { ub.clone() } else { Vec::new() };
        if TIER {
            // a whole list with a high tier: every posting it scores is below the cut
            for (b, c) in ub.iter_mut().zip(cursors.iter()) {
                if c.cut.is_finite() {
                    *b = b.min(c.w * c.cut);
                }
            }
        }
        let by = if TIER { &key } else { &ub };
        let n = cursors.len();
        let mut ord: Vec<usize> = (0..n).collect();
        ord.sort_by(|&a, &b| by[a].total_cmp(&by[b]).then(a.cmp(&b)));
        // prefix[i]: sum of the bounds of ord[..i]. A document gets a split
        // term's score from its high tier or from its whole list, never both,
        // so the two add the tier's bound: the whole list (bounded by the cut)
        // adds the cut and the tier the rest. Cursors are in term order, a
        // term's whole list right before its tier, and both have the term's
        // bound as key, so the whole list sorts right before the tier: the
        // prefix at the term's end is plain MaxScore's, and a tier is
        // non-essential only with its whole list.
        let mut prefix = vec![0.0f32; n + 1];
        for (i, &c) in ord.iter().enumerate() {
            let b = if TIER && cursors[c].high {
                debug_assert_eq!(cursors[c - 1].term, cursors[c].term);
                (ub[c] - ub[c - 1]).max(0.0)
            } else {
                ub[c]
            };
            prefix[i + 1] = prefix[i] + b;
        }
        let can_beat = |bound: f32, theta: f32| bound * (1.0 + 1e-5) + 1e-6 > theta;
        let at = |c: &Cursor<L>| c.doc();
        let k1 = params.k1;
        // Bm25Params::floor: start from a k-th score the caller already knows
        // (tiers ignore it: their idle tiers wake only as the threshold rises)
        let mut theta = if TIER {
            f32::NEG_INFINITY
        } else {
            params.floor
        };
        // ord[..ne] are the non-essential lists
        let mut ne = 0;
        if !TIER {
            while ne < n && !can_beat(prefix[ne + 1], theta) {
                ne += 1;
            }
        }
        // Bm25Params::tiers: a high tier is idle (not scanned, not moved) while
        // its whole list is essential, since the whole list then offers and
        // scores every one of the term's documents. When the whole list
        // leaves the essential set the tier wakes, moved past the current
        // document, and the whole list leaves its high postings to it (skip).
        let mut idle = vec![false; if TIER { n } else { 0 }];
        let mut skip = vec![false; if TIER { n } else { 0 }];
        if TIER {
            for (x, c) in idle.iter_mut().zip(cursors.iter()) {
                *x = c.high;
            }
        }
        // the essential lists a step reads: ord[ne..] without the idle tiers,
        // rebuilt when ne grows (plain MaxScore reads ord[ne..] itself)
        let mut active: Vec<usize> = if TIER {
            ord.iter().copied().filter(|&i| !idle[i]).collect()
        } else {
            Vec::new()
        };
        // Block-max MaxScore: each cursor's current block, the position where
        // it ends, its score bound and the norm of its shortest document, kept
        // until the cursor leaves the block.
        let use_blocks = params.block_maxscore;
        let mut blk = vec![0usize; n];
        let mut blk_end = vec![0usize; n];
        let mut blk_ub = vec![0.0f32; n];
        let mut blk_norm = vec![0.0f32; n];
        // Fused pivot: the smallest document over ord[ne..] after this step's
        // essential cursors moved, found in the pass that moved them; None
        // when it must be scanned (first step, block-max, or ne grew since).
        let fuse = params.fused_pivot && !use_blocks;
        let mut next_d: Option<u32> = None;
        loop {
            if RANGE {
                // another range's k-th score, when higher than this one's
                let t = f32::from_bits(shared.load(AtomicOrdering::Relaxed));
                if t > theta {
                    theta = t;
                    let was = ne;
                    while ne < n && !can_beat(prefix[ne + 1], theta) {
                        ne += 1;
                    }
                    if ne != was {
                        next_d = None;
                    }
                }
            }
            let ess: &[usize] = if TIER { &active } else { &ord[ne..] };
            let d = match next_d.take() {
                Some(d) => d,
                None => {
                    let mut d = u32::MAX;
                    for &i in ess {
                        work.pivot_scan += 1;
                        d = d.min(at(&cursors[i]));
                    }
                    d
                }
            };
            if d >= hi {
                break;
            }
            if use_blocks && theta > f32::NEG_INFINITY {
                let mut end = u32::MAX;
                for &i in &ord[ne..] {
                    let c = &cursors[i];
                    if c.at_end() {
                        continue;
                    }
                    if c.pos() >= blk_end[i] {
                        let (s, size) = (self.blocks.offsets[c.term] as usize, self.blocks.size);
                        let local = c.pos() / size;
                        blk[i] = s + local;
                        blk_end[i] = ((local + 1) * size).min(c.len());
                        blk_ub[i] = self.block_bound(blk[i], c.w, params, avg);
                        blk_norm[i] = self.norm(self.blocks.min_len[blk[i]], params, avg);
                        work.block_checks += 1;
                    }
                    end = end.min(self.blocks.last_doc[blk[i]]);
                }
                // Documents in [d, end]: an essential list's postings there lie
                // in its current block (end is at most that block's last
                // document), and a list whose cursor is past end has none; the
                // non-essential lists add at most prefix[ne].
                let mut bound = prefix[ne];
                for &i in &ord[ne..] {
                    if at(&cursors[i]) <= end {
                        bound += blk_ub[i];
                    }
                }
                if !can_beat(bound, theta) {
                    work.range_skips += 1;
                    let next = end.saturating_add(1);
                    for &i in &ord[ne..] {
                        if at(&cursors[i]) < next {
                            work.seeks += 1;
                            work.postings_skipped += cursors[i].seek(next);
                        }
                    }
                    continue;
                }
                // d alone: each essential term's score with d's own frequency
                // and the length of its block's shortest document, an upper
                // bound (the score falls as the length grows), so d can be
                // rejected before its length is read.
                work.steps += 1;
                let mut bound = prefix[ne];
                for &i in &ord[ne..] {
                    let c = &mut cursors[i];
                    if at(c) == d {
                        let tf = c.tf() as f32;
                        bound += c.w * tf * (k1 + 1.0) / (tf + blk_norm[i]);
                    }
                }
                if !can_beat(bound, theta) {
                    work.doc_skips += 1;
                    for &i in &ord[ne..] {
                        if at(&cursors[i]) == d {
                            cursors[i].advance();
                        }
                    }
                    continue;
                }
            } else {
                work.steps += 1;
            }
            if deleted.is_some_and(|del| del[d as usize]) {
                let mut m = u32::MAX;
                for &i in ess {
                    if at(&cursors[i]) == d {
                        cursors[i].advance();
                    }
                    if fuse {
                        work.pivot_scan += 1;
                        m = m.min(at(&cursors[i]));
                    }
                }
                if fuse {
                    next_d = Some(m);
                }
                continue;
            }
            let norm = match norms {
                Some(t) => t[d as usize],
                None => self.norm(self.doc_len[d as usize], params, avg),
            };
            parts.clear();
            let mut partial = 0.0f32;
            let mut m = u32::MAX;
            for &i in ess {
                // an essential list is never idle, and an essential whole list never skips: it leaves its high
                // postings to its tier only after it stops being essential
                debug_assert!(!TIER || (!idle[i] && !skip[i]));
                let c = &mut cursors[i];
                if at(c) == d {
                    let tf = c.tf() as f32;
                    let contrib = c.w * tf * (k1 + 1.0) / (tf + norm);
                    parts.push((c.rank, contrib));
                    partial += contrib;
                    c.advance();
                    if ahead > 0
                        && let Some(next) = c.peek(ahead)
                    {
                        // the document this list offers `ahead` steps from now
                        match norms {
                            Some(t) => prefetch_read(t, next as usize),
                            None => prefetch_read(&self.doc_len, next as usize),
                        }
                    }
                }
                if fuse {
                    work.pivot_scan += 1;
                    m = m.min(at(c));
                }
            }
            if fuse {
                next_d = Some(m);
            }
            let mut alive = true;
            for j in (0..ne).rev() {
                if !can_beat(partial + prefix[j + 1], theta) {
                    alive = false;
                    work.block_skips += 1;
                    break;
                }
                // a non-essential tier's whole list is non-essential too, so
                // no idle tier is probed here
                debug_assert!(!TIER || !idle[ord[j]]);
                let skips = TIER && skip[ord[j]];
                let c = &mut cursors[ord[j]];
                if at(c) < d {
                    work.seeks += 1;
                    work.postings_skipped += c.seek(d);
                }
                if at(c) == d {
                    let tf = c.tf() as f32;
                    if !skips || impact(tf, norm, k1) < c.cut {
                        let contrib = c.w * tf * (k1 + 1.0) / (tf + norm);
                        parts.push((c.rank, contrib));
                        partial += contrib;
                    }
                    c.advance();
                }
            }
            if !alive {
                continue;
            }
            work.scored += 1;
            work.postings_scored += parts.len() as u64;
            parts.sort_unstable_by_key(|p| p.0);
            let score = parts.iter().fold(0.0f32, |acc, p| acc + p.1);
            work.heap_pushes += Self::offer(&mut heap, k, score, d);
            if heap.len() >= k {
                let local = heap.peek().map_or(f32::NEG_INFINITY, |t| t.0);
                if RANGE {
                    // publish only a rise: theta is never above the shared
                    // score (it came from there or was published), so an
                    // unchanged k-th score has nothing to add, and an atomic
                    // write on every scored document moved the shared line
                    // between the cores at every step (scores are
                    // non-negative, so their bits order as they do)
                    if local > theta {
                        shared.fetch_max(local.to_bits(), AtomicOrdering::Relaxed);
                        work.shares += 1;
                        theta = local;
                    }
                } else if local > theta {
                    // never below a floor the caller gave
                    theta = local;
                }
                let was = ne;
                while ne < n && !can_beat(prefix[ne + 1], theta) {
                    ne += 1;
                }
                if TIER {
                    for &f in &ord[was..ne] {
                        if cursors[f].cut.is_finite() {
                            // the whole list left: its tier, right after it, wakes
                            debug_assert!(idle[f + 1] && cursors[f + 1].term == cursors[f].term);
                            skip[f] = true;
                            idle[f + 1] = false;
                            work.seeks += 1;
                            work.postings_skipped += cursors[f + 1].seek(d + 1);
                        }
                    }
                    if ne != was {
                        active.clear();
                        active.extend(ord[ne..].iter().copied().filter(|&i| !idle[i]));
                    }
                }
                if ne != was {
                    // the essential set shrank: the minimum found over the old
                    // one may sit in a list that is no longer essential
                    next_d = None;
                }
            }
        }
        heap
    }

    /// `Bm25Params::ranges`: MaxScore over `ranges` consecutive doc-id ranges
    /// at once, the first on the calling thread and the others on threads of
    /// their own, sharing their k-th scores; the ranges' heaps merged are the
    /// serial heap. Each range's work is added to `work`, and the CPU time of
    /// the started threads to `work.cpu_ns`.
    #[allow(clippy::too_many_arguments)]
    fn maxscore_ranges<L: List + Clone + Send>(
        &self,
        cursors: &mut [Cursor<L>],
        k: usize,
        params: Bm25Params,
        avg: f32,
        deleted: Option<&[bool]>,
        norms: Option<&[f32]>,
        work: &mut EvalStats,
    ) -> BinaryHeap<HeapItem> {
        let cuts = self.range_cuts(cursors, params.ranges as usize, params.range_mass);
        // every range starts its own threshold at `params.floor`, so the
        // shared score starts at zero, as without a floor
        let shared = AtomicU32::new(0.0f32.to_bits());
        let runs: Vec<(BinaryHeap<HeapItem>, EvalStats)> = std::thread::scope(|s| {
            let others: Vec<_> = (1..cuts.len() - 1)
                .map(|r| {
                    let mut own = cursors.to_vec();
                    let (lo, hi, shared) = (cuts[r], cuts[r + 1], &shared);
                    s.spawn(move || {
                        let t0 = thread_cpu_ns();
                        let mut w = EvalStats::default();
                        for c in own.iter_mut() {
                            if c.doc() < lo {
                                w.seeks += 1;
                                w.postings_skipped += c.seek(lo);
                            }
                        }
                        let h = self.maxscore::<L, false, true>(
                            &mut own, k, params, avg, deleted, norms, &mut w, hi, shared,
                        );
                        w.cpu_ns += thread_cpu_ns().saturating_sub(t0);
                        (h, w)
                    })
                })
                .collect();
            let mut w = EvalStats::default();
            let h = self.maxscore::<L, false, true>(
                cursors, k, params, avg, deleted, norms, &mut w, cuts[1], &shared,
            );
            let mut out = vec![(h, w)];
            out.extend(
                others
                    .into_iter()
                    .map(|t| t.join().expect("a range's thread")),
            );
            out
        });
        let mut heap: BinaryHeap<HeapItem> = BinaryHeap::with_capacity(k + 1);
        for (h, w) in runs {
            *work += w;
            for HeapItem(score, doc) in h {
                Self::offer(&mut heap, k, score, doc);
            }
        }
        work.ranges += cuts.len() as u64 - 1;
        heap
    }

    /// The `n + 1` doc ids that cut a query into `n` ranges, the first 0 and
    /// the last `u32::MAX`: equal spans of the collection's doc ids, or with
    /// `mass`, equal shares of the query's postings (sampled at block ends,
    /// so a cut can be off by a block's postings).
    fn range_cuts<L: List>(&self, cursors: &[Cursor<L>], n: usize, mass: bool) -> Vec<u32> {
        let docs = self.num_docs() as u64;
        let mut cuts = vec![0u32];
        if mass {
            let mut pts = Vec::new();
            for c in cursors {
                c.list.mass_points(self.blocks.size, &mut pts);
            }
            pts.sort_unstable();
            let total: u64 = pts.iter().map(|p| p.1).sum();
            let (mut seen, mut j) = (0u64, 0usize);
            for r in 1..n as u64 {
                let want = total * r / n as u64;
                while j < pts.len() && seen < want {
                    seen += pts[j].1;
                    j += 1;
                }
                let cut = if j == 0 {
                    0
                } else {
                    pts[j - 1].0.saturating_add(1)
                };
                cuts.push(cut.max(*cuts.last().unwrap()));
            }
        } else {
            for r in 1..n as u64 {
                cuts.push((docs * r / n as u64) as u32);
            }
        }
        cuts.push(u32::MAX);
        cuts
    }

    /// Block-max WAND. Documents are evaluated in increasing doc-id order, as
    /// in `exhaustive`, and every document whose score could enter the top-k
    /// is evaluated, so the heap ends up identical.
    fn block_max_wand<L: List>(
        &self,
        cursors: &mut [Cursor<L>],
        k: usize,
        params: Bm25Params,
        avg: f32,
        deleted: Option<&[bool]>,
        work: &mut EvalStats,
    ) -> BinaryHeap<HeapItem> {
        let mut heap: BinaryHeap<HeapItem> = BinaryHeap::with_capacity(k + 1);
        let mut parts: Vec<(usize, f32)> = Vec::with_capacity(cursors.len());
        let nb = |c: &Cursor<L>| {
            (
                self.blocks.offsets[c.term] as usize,
                self.blocks.offsets[c.term + 1] as usize,
            )
        };
        let list_ub = self.list_bounds(cursors, params, avg);
        // Bounds are compared with a small relative margin so float rounding
        // in a bound can never skip a document that would enter the heap; the
        // margin only costs a few extra evaluations.
        let can_beat = |bound: f32, theta: f32| bound * (1.0 + 1e-5) + 1e-6 > theta;
        let at = |c: &Cursor<L>| c.doc();
        let mut ord: Vec<usize> = (0..cursors.len()).collect();
        loop {
            work.steps += 1;
            work.sorts += 1;
            work.sort_len += ord.len() as u64;
            // Only the cursors moved last step are out of place, and they only
            // moved forward: insertion sort is linear on such nearly sorted input.
            for i in 1..ord.len() {
                let mut j = i;
                while j > 0 && at(&cursors[ord[j - 1]]) > at(&cursors[ord[j]]) {
                    ord.swap(j - 1, j);
                    j -= 1;
                }
            }
            let theta = if heap.len() < k {
                f32::NEG_INFINITY
            } else {
                heap.peek().map_or(f32::NEG_INFINITY, |t| t.0)
            };
            // Pivot: the first position where the list bounds so far can beat theta.
            let mut acc = 0.0f32;
            let mut pivot = None;
            for (r, &i) in ord.iter().enumerate() {
                work.pivot_scan += 1;
                if at(&cursors[i]) == u32::MAX {
                    break;
                }
                acc += list_ub[i];
                if can_beat(acc, theta) {
                    pivot = Some(r);
                    break;
                }
            }
            let Some(mut p) = pivot else { break };
            let d = at(&cursors[ord[p]]);
            while p + 1 < ord.len() && at(&cursors[ord[p + 1]]) == d {
                p += 1;
            }
            // Block bounds of the blocks that would hold d.
            let mut bsum = 0.0f32;
            let mut boundary = u32::MAX;
            for &i in &ord[..=p] {
                let c = &cursors[i];
                let (s, e) = nb(c);
                let from = s + c.pos() / self.blocks.size;
                let bi = from + gallop(&self.blocks.last_doc[from..e], d);
                if bi < e {
                    work.block_checks += 1;
                    bsum += self.block_bound(bi, c.w, params, avg);
                    boundary = boundary.min(self.blocks.last_doc[bi]);
                }
            }
            if can_beat(bsum, theta) {
                // Bring the lagging cursors up to d. If they all land on it,
                // d is evaluated now: the next step would pick the same pivot
                // and pass the same block check, so this only saves the step.
                let mut aligned = true;
                for &i in &ord[..p] {
                    if at(&cursors[i]) < d {
                        work.seeks += 1;
                        work.postings_skipped += cursors[i].seek(d);
                        aligned &= at(&cursors[i]) == d;
                    }
                }
                if aligned {
                    if deleted.is_some_and(|del| del[d as usize]) {
                        for c in cursors.iter_mut() {
                            if at(c) == d {
                                c.advance();
                            }
                        }
                    } else {
                        let score =
                            self.score_and_advance(cursors, d, params, avg, &mut parts, work);
                        work.heap_pushes += Self::offer(&mut heap, k, score, d);
                    }
                }
            } else {
                work.block_skips += 1;
                // Nothing up to the end of the shortest of these blocks can
                // beat theta, nor anything before the next list's document.
                let mut next = boundary.saturating_add(1);
                if p + 1 < ord.len() {
                    next = next.min(at(&cursors[ord[p + 1]]));
                }
                for &i in &ord[..=p] {
                    if at(&cursors[i]) < next {
                        work.seeks += 1;
                        work.postings_skipped += cursors[i].seek(next);
                    }
                }
            }
        }
        heap
    }
}

/// One term's posting list as the evaluators read it: a position in a list
/// of (document, frequency) pairs in increasing document order.
pub(crate) trait List {
    /// Postings in the list.
    fn len(&self) -> usize;
    /// Postings before the current one.
    fn pos(&self) -> usize;
    /// The current posting's document, `u32::MAX` past the end.
    fn doc(&self) -> u32;
    /// The current posting's frequency; the list must not be at its end.
    fn tf(&mut self) -> u32;
    /// Move to the next posting.
    fn advance(&mut self);
    /// Move to the first posting with doc id >= `target`; returns how many
    /// postings it passed.
    fn seek(&mut self, target: u32) -> u64;
    /// The document `ahead` postings from the current one, if the list can
    /// say without work (a prefetch hint, never needed for a result).
    fn peek(&self, ahead: usize) -> Option<u32>;
    /// Sample points of the whole list for `Bm25Params::range_mass`: the last
    /// document of each block of `size` postings, with the block's postings.
    fn mass_points(&self, size: usize, out: &mut Vec<(u32, u64)>);
}

/// Uncompressed postings: two parallel slices.
#[derive(Clone)]
struct RawList<'a> {
    docs: &'a [u32],
    tfs: &'a [u32],
    pos: usize,
}

impl List for RawList<'_> {
    #[inline]
    fn len(&self) -> usize {
        self.docs.len()
    }
    #[inline]
    fn pos(&self) -> usize {
        self.pos
    }
    #[inline]
    fn doc(&self) -> u32 {
        self.docs.get(self.pos).copied().unwrap_or(u32::MAX)
    }
    #[inline]
    fn tf(&mut self) -> u32 {
        self.tfs[self.pos]
    }
    #[inline]
    fn advance(&mut self) {
        self.pos += 1;
    }
    #[inline]
    fn seek(&mut self, target: u32) -> u64 {
        let moved = gallop(&self.docs[self.pos..], target);
        self.pos += moved;
        moved as u64
    }
    #[inline]
    fn peek(&self, ahead: usize) -> Option<u32> {
        self.docs.get(self.pos + ahead).copied()
    }
    fn mass_points(&self, size: usize, out: &mut Vec<(u32, u64)>) {
        for c in self.docs.chunks(size.max(1)) {
            out.push((c[c.len() - 1], c.len() as u64));
        }
    }
}

#[derive(Clone)]
struct Cursor<L> {
    list: L,
    w: f32,
    /// term id, for the block metadata
    term: usize,
    /// position in dictionary order: term scores are summed in this order, so
    /// the float sum is the same whatever order a strategy keeps its cursors in
    rank: usize,
    /// `Bm25Params::tiers`: on a whole list that has a high tier, that tier's
    /// cut; postings whose `impact` reaches it are the high tier's to score.
    /// Infinite otherwise.
    cut: f32,
    /// a high tier of `Bm25Params::tiers`, a second list of a term already
    /// counted: left out of `terms` and `postings_total`
    high: bool,
}

impl<L: List> Cursor<L> {
    #[inline]
    fn len(&self) -> usize {
        self.list.len()
    }
    #[inline]
    fn pos(&self) -> usize {
        self.list.pos()
    }
    #[inline]
    fn at_end(&self) -> bool {
        self.list.pos() >= self.list.len()
    }
    #[inline]
    fn doc(&self) -> u32 {
        self.list.doc()
    }
    #[inline]
    fn tf(&mut self) -> u32 {
        self.list.tf()
    }
    #[inline]
    fn advance(&mut self) {
        self.list.advance()
    }
    #[inline]
    fn seek(&mut self, target: u32) -> u64 {
        self.list.seek(target)
    }
    #[inline]
    fn peek(&self, ahead: usize) -> Option<u32> {
        self.list.peek(ahead)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every posting scored: the reference the pruned evaluators must match.
    /// (`Bm25Params::default()` uses MaxScore.)
    fn exhaustive() -> Bm25Params {
        Bm25Params {
            maxscore: false,
            ..Bm25Params::default()
        }
    }

    fn tiny() -> InvertedIndex {
        let mut b = IndexBuilder::new();
        b.add("d0", "the quick brown fox");
        b.add("d1", "the quick quick dog");
        b.add("d2", "a lazy dog sleeps all day long under the sun");
        b.build()
    }

    #[test]
    fn doc_freqs_of_analyzed_terms_match_term_stats() {
        let ix = tiny();
        let stats = ix.term_stats("quick dogs sleeping zebra the");
        let terms: Vec<String> = stats.iter().map(|(t, _)| t.clone()).collect();
        let want: Vec<u64> = stats.iter().map(|(_, n)| *n).collect();
        assert_eq!(ix.doc_freqs(&terms), want);
        assert_eq!(want, vec![2, 2, 1, 0]); // "the" is a stop word
        // an analyzed term is looked up as is, never analyzed again
        assert_eq!(ix.doc_freqs(&["sleep".into(), "sleeps".into()]), vec![1, 0]);
        assert!(ix.doc_freqs(&[]).is_empty());
    }

    #[test]
    fn weighted_search_matches_counts_and_scales() {
        let ix = tiny();
        let p = Bm25Params::default();
        let plain = ix.search_with("quick dog dog", 3, p, None, None);
        let weighted = ix.search_weighted(&[("quick", 1.0), ("dog", 2.0)], 3, p, None, None);
        assert_eq!(plain.len(), weighted.len());
        for (a, b) in plain.iter().zip(&weighted) {
            assert_eq!(a.doc, b.doc);
            assert!((a.score - b.score).abs() < 1e-5);
        }
        // Halving every weight halves every score; zero weights are ignored.
        let half = ix.search_weighted(
            &[("quick", 0.5), ("dog", 1.0), ("fox", 0.0)],
            3,
            p,
            None,
            None,
        );
        for (a, b) in weighted.iter().zip(&half) {
            assert_eq!(a.doc, b.doc);
            assert!((a.score / 2.0 - b.score).abs() < 1e-5);
        }
        assert!(ix.search_weighted(&[], 3, p, None, None).is_empty());
    }

    #[test]
    fn bit_width_is_the_bits_needed() {
        assert_eq!(bit_width(0), 0);
        assert_eq!(bit_width(1), 1);
        assert_eq!(bit_width(2), 2);
        assert_eq!(bit_width(3), 2);
        assert_eq!(bit_width(255), 8);
        assert_eq!(bit_width(256), 9);
        assert_eq!(bit_width(u32::MAX), 32);
    }

    /// One term in every document of 300: every gap is 1 (stored as 0, width
    /// 0) and every frequency 1 (stored as 0), so the packed postings take no
    /// bytes at all; a second term in every other document needs 1 bit a gap.
    #[test]
    fn packed_estimate_on_lists_with_known_gaps() {
        let mut b = IndexBuilder::new();
        for i in 0..300 {
            let text = if i % 2 == 0 {
                "alpha beta beta beta"
            } else {
                "alpha"
            };
            b.add(&format!("d{i}"), text);
        }
        let ix = b.build();
        assert_eq!(ix.num_postings(), 450);
        let est = ix.packed_estimate(128);
        assert_eq!(est.postings, 450);
        // alpha: 300 postings in blocks of 128, 128, 44; beta: 150 in 128, 22
        assert_eq!(est.blocks, 5);
        assert_eq!(ix.num_blocks(), 5);
        // alpha stores nothing. beta: doc ids 0, 2, 4, ...: the first value is
        // 0 and every later one 1 (gap 2 minus 1), so 1 bit each; tf 3 is
        // stored as 2, 2 bits each.
        assert_eq!(est.doc_bytes, 128 / 8 + 22u64.div_ceil(8));
        assert_eq!(est.tf_bytes, 128 * 2 / 8 + (22u64 * 2).div_ceil(8));
        assert_eq!(est.doc_width_hist[0], 300);
        assert_eq!(est.doc_width_hist[1], 150);
        assert_eq!(est.tf_width_hist[0], 300);
        assert_eq!(est.tf_width_hist[2], 150);
        assert_eq!(est.doc_width_hist.iter().sum::<u64>(), 450);
        // one block per term: a block's first gap is taken from the previous
        // posting of the same term, not from the block's start
        let one = ix.packed_estimate(1000);
        assert_eq!(one.blocks, 2);
        assert_eq!(one.doc_bytes, 150u64.div_ceil(8));
        // blocks of one posting: each stores its own gap at its own width
        let each = ix.packed_estimate(1);
        assert_eq!(each.blocks, 450);
        assert_eq!(each.doc_width_hist[0], 301);
        assert_eq!(each.doc_bytes, 149);
    }

    /// The first posting of a term is stored as its doc id, so a term that
    /// starts late in the collection pays for the distance.
    #[test]
    fn packed_estimate_counts_the_first_doc_id_of_a_term() {
        let mut b = IndexBuilder::new();
        for i in 0..1000 {
            b.add(&format!("d{i}"), if i == 999 { "late" } else { "early" });
        }
        let est = b.build().packed_estimate(128);
        // late: one posting, value 999, 10 bits, padded to 2 bytes
        assert_eq!(est.doc_width_hist[10], 1);
        assert_eq!(est.doc_bytes, 2);
        assert_eq!(est.tf_bytes, 0);
    }

    /// The sections add up to the saved file: 16 fixed bytes, then each
    /// section's 8-byte count and its payload padded to 8 bytes.
    #[test]
    fn section_bytes_add_up_to_the_saved_file() {
        // magic, version, average length, block size: 4 bytes each
        const FIXED_BYTES: usize = 16;
        let ix = tiny();
        let dir = std::env::temp_dir().join(format!("se-sections-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.idx");
        ix.save(&path).unwrap();
        let file = std::fs::metadata(&path).unwrap().len() as usize;
        let sections = ix.section_bytes();
        assert_eq!(sections.len(), 13);
        let padded: usize = sections.iter().map(|(_, n)| 8 + n.div_ceil(8) * 8).sum();
        assert_eq!(file - padded, FIXED_BYTES, "{sections:?}");
        let get = |name: &str| sections.iter().find(|s| s.0 == name).unwrap().1;
        assert_eq!(get("docs"), ix.num_postings() * 4);
        assert_eq!(get("tfs"), get("docs"));
        assert_eq!(get("doc_len"), ix.num_docs() * 4);
        assert_eq!(get("blocks_last_doc"), ix.num_blocks() * 4);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn find_and_term_stats() {
        let ix = tiny();
        assert_eq!(ix.find("d1"), Some(1));
        assert_eq!(ix.find("nope"), None);
        assert_eq!(
            ix.total_len(),
            ix.doc_len.iter().map(|&l| l as u64).sum::<u64>()
        );
        let st = ix.term_stats("quick dog dog zebra");
        assert_eq!(
            st,
            vec![
                ("quick".to_string(), 2),
                ("dog".to_string(), 2),
                ("zebra".to_string(), 0)
            ]
        );
    }

    #[test]
    fn deleted_docs_are_skipped() {
        let ix = tiny();
        let p = Bm25Params::default();
        let all = ix.search("dog", 10, p);
        assert_eq!(all.len(), 2);
        let mut del = vec![false; 3];
        del[all[0].doc as usize] = true;
        let left = ix.search_with("dog", 10, p, None, Some(&del));
        assert_eq!(left.len(), 1);
        assert_eq!(left[0].doc, all[1].doc);
    }

    #[test]
    fn segments_with_global_stats_score_like_one_index() {
        // Whole collection in one index vs. split in two segments scored with
        // the global statistics: identical scores for every document.
        let docs = [
            ("a", "the quick brown fox"),
            ("b", "the quick quick dog"),
            ("c", "a lazy dog sleeps all day long under the sun"),
            ("d", "fox and dog play in the sun"),
        ];
        let mut whole = IndexBuilder::new();
        let mut s1 = IndexBuilder::new();
        let mut s2 = IndexBuilder::new();
        for (i, (id, t)) in docs.iter().enumerate() {
            whole.add(id, t);
            if i % 2 == 0 {
                s1.add(id, t)
            } else {
                s2.add(id, t)
            }
        }
        let (whole, s1, s2) = (whole.build(), s1.build(), s2.build());
        let p = Bm25Params::default();
        let q = "quick dog sun";
        let mut df = HashMap::new();
        for seg in [&s1, &s2] {
            for (t, d) in seg.term_stats(q) {
                *df.entry(t).or_insert(0) += d;
            }
        }
        let stats = CollectionStats {
            num_docs: (s1.num_docs() + s2.num_docs()) as u64,
            total_len: s1.total_len() + s2.total_len(),
            df,
        };
        let mut merged: Vec<(String, f32)> = Vec::new();
        for seg in [&s1, &s2] {
            for h in seg.search_with(q, 10, p, Some(&stats), None) {
                merged.push((seg.ext_id(h.doc).to_string(), h.score));
            }
        }
        merged.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let expect: Vec<(String, f32)> = whole
            .search(q, 10, p)
            .into_iter()
            .map(|h| (whole.ext_id(h.doc).to_string(), h.score))
            .collect();
        assert_eq!(merged.len(), expect.len());
        for (m, e) in merged.iter().zip(&expect) {
            assert_eq!(m.0, e.0);
            assert!((m.1 - e.1).abs() < 1e-5, "{m:?} vs {e:?}");
        }
    }

    #[test]
    fn counts_docs_and_terms() {
        let idx = tiny();
        assert_eq!(idx.num_docs(), 3);
        // quick brown fox dog lazi sleep all day long under sun
        assert_eq!(idx.num_terms(), 11);
    }

    #[test]
    fn ranks_by_bm25() {
        let idx = tiny();
        let hits = idx.search("quick dog", 10, Bm25Params::default());
        assert_eq!(hits.len(), 3);
        assert_eq!(idx.ext_id(hits[0].doc), "d1");
        assert!(hits[0].score > hits[1].score);
        for h in &hits {
            assert!(h.score.is_finite() && h.score > 0.0);
        }
    }

    #[test]
    fn matches_closed_form_bm25() {
        let idx = tiny();
        let hits = idx.search("fox", 10, Bm25Params::default());
        assert_eq!(hits.len(), 1);
        // N=3, df=1: idf = ln(1 + 2.5/1.5); tf=1, dl=3, avgdl=(3+3+8)/3
        let idf = (1.0f32 + 2.5 / 1.5).ln();
        let avg = 14.0 / 3.0;
        let norm = 0.9 * (1.0 - 0.4 + 0.4 * 3.0 / avg);
        let expected = idf * 1.0 * 1.9 / (1.0 + norm);
        assert!((hits[0].score - expected).abs() < 1e-5);
    }

    #[test]
    fn top_k_truncates_and_is_sorted() {
        let idx = tiny();
        let hits = idx.search("the quick lazy dog", 2, Bm25Params::default());
        assert_eq!(hits.len(), 2);
        assert!(hits[0].score >= hits[1].score);
    }

    /// `SmallFloat.byte4ToInt(b)` for every byte `b`, printed by Lucene
    /// 10.5.0 (the Lucene of Anserini 2.4.0) on 2026-12-30.
    const LUCENE_BYTE4_TO_INT: [u32; 256] = [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
        25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 42, 44, 46, 48, 50, 52, 54,
        56, 60, 64, 68, 72, 76, 80, 84, 88, 96, 104, 112, 120, 128, 136, 144, 152, 168, 184, 200,
        216, 232, 248, 264, 280, 312, 344, 376, 408, 440, 472, 504, 536, 600, 664, 728, 792, 856,
        920, 984, 1048, 1176, 1304, 1432, 1560, 1688, 1816, 1944, 2072, 2328, 2584, 2840, 3096,
        3352, 3608, 3864, 4120, 4632, 5144, 5656, 6168, 6680, 7192, 7704, 8216, 9240, 10264, 11288,
        12312, 13336, 14360, 15384, 16408, 18456, 20504, 22552, 24600, 26648, 28696, 30744, 32792,
        36888, 40984, 45080, 49176, 53272, 57368, 61464, 65560, 73752, 81944, 90136, 98328, 106520,
        114712, 122904, 131096, 147480, 163864, 180248, 196632, 213016, 229400, 245784, 262168,
        294936, 327704, 360472, 393240, 426008, 458776, 491544, 524312, 589848, 655384, 720920,
        786456, 851992, 917528, 983064, 1048600, 1179672, 1310744, 1441816, 1572888, 1703960,
        1835032, 1966104, 2097176, 2359320, 2621464, 2883608, 3145752, 3407896, 3670040, 3932184,
        4194328, 4718616, 5242904, 5767192, 6291480, 6815768, 7340056, 7864344, 8388632, 9437208,
        10485784, 11534360, 12582936, 13631512, 14680088, 15728664, 16777240, 18874392, 20971544,
        23068696, 25165848, 27263000, 29360152, 31457304, 33554456, 37748760, 41943064, 46137368,
        50331672, 54525976, 58720280, 62914584, 67108888, 75497496, 83886104, 92274712, 100663320,
        109051928, 117440536, 125829144, 134217752, 150994968, 167772184, 184549400, 201326616,
        218103832, 234881048, 251658264, 268435480, 301989912, 335544344, 369098776, 402653208,
        436207640, 469762072, 503316504, 536870936, 603979800, 671088664, 738197528, 805306392,
        872415256, 939524120, 1006632984, 1073741848, 1207959576, 1342177304, 1476395032,
        1610612760, 1744830488, 1879048216, 2013265944,
    ];

    #[test]
    fn lucene_length_quantisation_matches_smallfloat() {
        // Lucene's own answers for these lengths (byte4ToInt(intToByte4(l)))
        for (l, want) in [
            (0, 0),
            (23, 23),
            (24, 24),
            (25, 25),
            (39, 39),
            (40, 40),
            (41, 40),
            (55, 54),
            (57, 56),
            (100, 96),
            (101, 96),
            (110, 104),
            (152, 152),
            (160, 152),
            (167, 152),
            (168, 168),
            (300, 280),
            (1000, 984),
            (1023, 984),
            (4096, 3864),
            (65535, 61464),
            (1_000_000, 983_064),
            (2_147_483_647, 2_013_265_944),
        ] {
            assert_eq!(lucene_length(l), want, "length {l}");
        }
        // intToByte4 rounds down to a representable length (Lucene checked
        // that none decodes above its length for every length under 2^21),
        // so the stored length is the largest table entry at or under it
        assert!(LUCENE_BYTE4_TO_INT.windows(2).all(|w| w[0] < w[1]));
        let mut b = 0;
        for l in 0..(1u32 << 21) {
            while b + 1 < 256 && LUCENE_BYTE4_TO_INT[b + 1] <= l {
                b += 1;
            }
            assert_eq!(lucene_length(l), LUCENE_BYTE4_TO_INT[b], "length {l}");
        }
    }

    #[test]
    fn save_and_load_round_trip() {
        let idx = tiny();
        let dir = std::env::temp_dir().join(format!("searchcore-ii-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.idx");
        idx.save(&path).unwrap();
        let back = InvertedIndex::load(&path).unwrap();
        assert_eq!(back.num_docs(), idx.num_docs());
        assert_eq!(back.num_terms(), idx.num_terms());
        let p = Bm25Params::default();
        assert_eq!(
            back.search("quick dog", 10, p),
            idx.search("quick dog", 10, p)
        );
        assert_eq!(back.ext_id(2), "d2");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The bytes twin of `save_and_load_round_trip`: the same index through
    /// `save_to` and `from_bytes` / `load_from`, with no file involved, so a
    /// segment can live as a value in another store.
    #[test]
    fn save_to_and_from_bytes_round_trip() {
        let idx = tiny();
        let mut bytes = Vec::new();
        idx.save_to(&mut bytes).unwrap();
        let dir = std::env::temp_dir().join(format!("searchcore-ii-bytes-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.idx");
        idx.save(&path).unwrap();
        assert_eq!(
            std::fs::read(&path).unwrap(),
            bytes,
            "save and save_to write the same bytes"
        );
        let p = Bm25Params::default();
        for back in [
            InvertedIndex::from_bytes(&bytes).unwrap(),
            InvertedIndex::load_from(&mut &bytes[..]).unwrap(),
        ] {
            assert_eq!(back.num_docs(), idx.num_docs());
            assert_eq!(back.num_terms(), idx.num_terms());
            assert_eq!(
                back.search("quick dog", 10, p),
                idx.search("quick dog", 10, p)
            );
            assert_eq!(back.ext_id(2), "d2");
        }
        // a version-1 file's bytes load too
        let v1 = dir.join("tiny.v1.idx");
        save_v1(&idx, &v1);
        let back = InvertedIndex::from_bytes(&std::fs::read(&v1).unwrap()).unwrap();
        assert_eq!(
            back.search("quick dog", 10, p),
            idx.search("quick dog", 10, p)
        );
        // damaged bytes are an error, not a panic
        assert!(InvertedIndex::from_bytes(b"").is_err());
        assert!(InvertedIndex::from_bytes(b"nope1234").is_err());
        // (cut in the middle: the last bytes of a file can be zero padding,
        // and a file without them still holds every section)
        assert!(InvertedIndex::from_bytes(&bytes[..bytes.len() / 2]).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The version-1 writer as it was before version 2, for compatibility tests.
    fn save_v1(idx: &InvertedIndex, path: &Path) {
        let mut w = BufWriter::new(File::create(path).unwrap());
        w.write_all(MAGIC).unwrap();
        write_u32(&mut w, VERSION_V1).unwrap();
        write_f32(&mut w, idx.avg_doc_len).unwrap();
        write_u64(&mut w, idx.dict.len() as u64).unwrap();
        for t in idx.dict.iter() {
            write_str(&mut w, t).unwrap();
        }
        write_u64s(&mut w, &idx.offsets).unwrap();
        write_u32s(&mut w, &idx.docs).unwrap();
        write_u32s(&mut w, &idx.tfs).unwrap();
        write_u32s(&mut w, &idx.doc_len).unwrap();
        write_u64(&mut w, idx.ext_ids.len() as u64).unwrap();
        for id in idx.ext_ids.iter() {
            write_str(&mut w, id).unwrap();
        }
        w.flush().unwrap();
    }

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("searchcore-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Every evaluator gives the same top-k on the mapped copy as on the heap
    /// original, for every query of a random corpus.
    fn assert_same_results(a: &InvertedIndex, b: &InvertedIndex, rng: &mut rand::rngs::StdRng) {
        for _ in 0..60 {
            let q: Vec<String> = (0..4).map(|_| random_word(rng)).collect();
            let q = q.join(" ");
            for (block_max, maxscore) in [(false, false), (true, false), (false, true)] {
                let p = Bm25Params {
                    block_max,
                    maxscore,
                    ..Bm25Params::default()
                };
                assert_eq!(a.search(&q, 10, p), b.search(&q, 10, p), "{q}");
            }
        }
    }

    #[test]
    fn releasing_a_mapped_files_pages_keeps_every_result() {
        let (idx, mut rng) = random_index(12, 3000);
        assert!(!idx.release_pages().unwrap()); // on the heap: nothing to release
        let dir = temp_dir("release");
        for packed in [false, true] {
            let path = dir.join(format!("r{packed}.idx"));
            idx.save_as(&path, packed).unwrap();
            let back = InvertedIndex::load(&path).unwrap();
            assert!(back.is_mapped() && back.is_packed() == packed);
            assert_same_results(&idx, &back, &mut rng);
            assert!(back.release_pages().unwrap());
            assert_same_results(&idx, &back, &mut rng);
            assert!(back.release_pages().unwrap()); // again, after searches touched it
            assert_same_results(&idx, &back, &mut rng);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn version_2_load_is_mapped_and_matches_the_built_index() {
        let (idx, mut rng) = random_index(11, 3000);
        let dir = temp_dir("v2");
        let path = dir.join("r.idx");
        idx.save(&path).unwrap();
        let back = InvertedIndex::load(&path).unwrap();
        assert!(back.is_mapped() && !idx.is_mapped());
        assert_eq!(back.heap_bytes(), 0);
        assert!(idx.heap_bytes() > 0);
        assert_eq!(
            (back.num_docs(), back.num_terms()),
            (idx.num_docs(), idx.num_terms())
        );
        assert_eq!(back.total_len(), idx.total_len());
        assert_eq!(back.block_size(), BLOCK);
        assert_same_results(&idx, &back, &mut rng);
        for d in [0u32, 1, 1234, 2999] {
            assert_eq!(back.ext_id(d), idx.ext_id(d));
            assert_eq!(back.find(idx.ext_id(d)), Some(d));
        }
        assert_eq!(back.find("nope"), None);
        // A different block size is recomputed onto the heap; results stay the same.
        let mut resized = InvertedIndex::load(&path).unwrap();
        resized.set_block_size(32);
        assert!(resized.heap_bytes() > 0);
        assert_same_results(&idx, &resized, &mut rng);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn version_1_files_still_load_and_resave_as_version_2() {
        let (idx, mut rng) = random_index(12, 1500);
        let dir = temp_dir("v1");
        let (v1, v2) = (dir.join("old.idx"), dir.join("new.idx"));
        save_v1(&idx, &v1);
        let old = InvertedIndex::load(&v1).unwrap();
        assert!(!old.is_mapped());
        assert_same_results(&idx, &old, &mut rng);
        old.save(&v2).unwrap();
        let new = InvertedIndex::load(&v2).unwrap();
        assert!(new.is_mapped());
        assert_same_results(&idx, &new, &mut rng);
        assert_eq!(new.find("d77"), Some(77));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn duplicate_external_ids_resolve_to_the_last_added() {
        let mut b = IndexBuilder::new();
        b.add("x", "first");
        b.add("y", "other");
        b.add("x", "second");
        let idx = b.build();
        assert_eq!(idx.find("x"), Some(2));
        let dir = temp_dir("dup");
        let path = dir.join("d.idx");
        idx.save(&path).unwrap();
        assert_eq!(InvertedIndex::load(&path).unwrap().find("x"), Some(2));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn saving_over_a_mapped_file_leaves_the_loaded_index_intact() {
        let (idx, mut rng) = random_index(13, 800);
        let dir = temp_dir("over");
        let path = dir.join("o.idx");
        idx.save(&path).unwrap();
        let mapped = InvertedIndex::load(&path).unwrap();
        tiny().save(&path).unwrap(); // renamed over the old file
        assert_same_results(&idx, &mapped, &mut rng);
        assert_eq!(
            InvertedIndex::load(&path).unwrap().num_docs(),
            tiny().num_docs()
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn corrupt_version_2_files_are_errors() {
        let (idx, _) = random_index(14, 300);
        let dir = temp_dir("bad");
        let path = dir.join("b.idx");
        idx.save(&path).unwrap();
        let good = std::fs::read(&path).unwrap();
        let bad = dir.join("bad.idx");
        for cut in [3, 15, 16, 100, good.len() / 2, good.len() - 8] {
            std::fs::write(&bad, &good[..cut]).unwrap();
            assert!(InvertedIndex::load(&bad).is_err(), "cut at {cut}");
        }
        let mut extra = good.clone();
        extra.extend_from_slice(&[0u8; 8]);
        std::fs::write(&bad, &extra).unwrap();
        assert!(InvertedIndex::load(&bad).is_err());
        let mut version = good.clone();
        version[4] = 9;
        std::fs::write(&bad, &version).unwrap();
        assert!(InvertedIndex::load(&bad).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Saves `idx` after `corrupt` breaks one invariant and expects `load` to refuse it.
    fn assert_rejected(tag: &str, corrupt: impl FnOnce(&mut InvertedIndex)) {
        assert_rejected_as(VERSION, tag, corrupt);
    }

    /// The same, writing the file in format `version` (1 or 2).
    fn assert_rejected_as(version: u32, tag: &str, corrupt: impl FnOnce(&mut InvertedIndex)) {
        let (mut idx, _) = random_index(15, 400);
        corrupt(&mut idx);
        let dir = temp_dir(&format!("rej-v{version}-{tag}"));
        let path = dir.join("x.idx");
        match version {
            VERSION => idx.write_file(&path, false).unwrap(),
            VERSION_V1 => save_v1(&idx, &path),
            _ => unreachable!(),
        }
        assert!(
            InvertedIndex::load(&path).is_err(),
            "v{version} {tag} loaded"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The first term with at least `n` postings.
    fn term_with(ix: &InvertedIndex, n: u64) -> usize {
        ix.offsets
            .windows(2)
            .position(|w| w[1] - w[0] >= n)
            .unwrap()
    }

    /// The second posting of a list repeats the first. Position 1 of a list of
    /// three or more never ends a block, so the block metadata still matches
    /// and only the strictly-increasing check can catch it.
    fn repeat_a_doc_id(ix: &mut InvertedIndex) {
        let s = ix.offsets[term_with(ix, 3)] as usize;
        let mut d = ix.docs.to_vec();
        d[s + 1] = d[s];
        ix.docs = d.into();
    }

    /// The last posting of a list becomes the document count (one past the
    /// last valid id), with its block's `last_doc` changed to match.
    fn last_posting_is_the_doc_count(ix: &mut InvertedIndex) {
        let m = ix.num_docs() as u32;
        let t = term_with(ix, 1);
        let mut d = ix.docs.to_vec();
        d[ix.offsets[t + 1] as usize - 1] = m;
        ix.docs = d.into();
        let mut l = ix.blocks.last_doc.to_vec();
        l[ix.blocks.offsets[t + 1] as usize - 1] = m;
        ix.blocks.last_doc = l.into();
    }

    /// One term gets an extra block that repeats its last block, and the
    /// later terms' block offsets shift to keep the table consistent: every
    /// `last_doc` still matches, so only the block-count check can catch it.
    fn one_block_too_many(ix: &mut InvertedIndex) {
        let t = term_with(ix, 1);
        let at = ix.blocks.offsets[t + 1] as usize;
        let dup = |a: &Arr<u32>| {
            let mut v = a.to_vec();
            v.insert(at, v[at - 1]);
            Arr::from(v)
        };
        let (l, x, n) = (
            dup(&ix.blocks.last_doc),
            dup(&ix.blocks.max_tf),
            dup(&ix.blocks.min_len),
        );
        (ix.blocks.last_doc, ix.blocks.max_tf, ix.blocks.min_len) = (l, x, n);
        let mut o = ix.blocks.offsets.to_vec();
        for b in &mut o[t + 1..] {
            *b += 1;
        }
        ix.blocks.offsets = o.into();
    }

    /// Corruptions that pass every structural check (lengths, offsets, block
    /// table shape) and are caught only by reading the postings, in both
    /// file formats; version 1 also gets its own offset checks.
    #[test]
    fn each_posting_check_rejects_its_corruption_in_both_versions() {
        for v in [VERSION, VERSION_V1] {
            assert_rejected_as(v, "repeated-doc-id", repeat_a_doc_id);
            assert_rejected_as(
                v,
                "last-posting-is-doc-count",
                last_posting_is_the_doc_count,
            );
        }
        assert_rejected_as(VERSION, "one-block-too-many", one_block_too_many);
        assert_rejected_as(VERSION_V1, "offsets-last", |ix| {
            let mut o = ix.offsets.to_vec();
            *o.last_mut().unwrap() -= 1;
            ix.offsets = o.into();
        });
        for v in [VERSION, VERSION_V1] {
            // Term 0's list stays valid and term 1's ends before it starts: a
            // reader that skipped the monotonic check would slice backwards.
            assert_rejected_as(v, "offsets-step-back", |ix| {
                let mut o = ix.offsets.to_vec();
                o[2] = o[1] - 1;
                ix.offsets = o.into();
            });
        }
        // The uncorrupted index loads in both formats, so the rejections above
        // come from the corruptions.
        let (idx, _) = random_index(15, 400);
        let dir = temp_dir("rej-control");
        let path = dir.join("ok.idx");
        idx.write_file(&path, false).unwrap();
        assert!(InvertedIndex::load(&path).is_ok());
        save_v1(&idx, &path);
        assert!(InvertedIndex::load(&path).is_ok());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn each_load_check_rejects_its_corruption() {
        assert_rejected("offsets-not-monotonic", |ix| {
            let mut o = ix.offsets.to_vec();
            o.swap(1, 2);
            ix.offsets = o.into();
        });
        assert_rejected("offsets-last", |ix| {
            let mut o = ix.offsets.to_vec();
            *o.last_mut().unwrap() -= 1;
            ix.offsets = o.into();
        });
        assert_rejected("docs-tfs-len", |ix| {
            let mut t = ix.tfs.to_vec();
            t.pop();
            ix.tfs = t.into();
        });
        assert_rejected("ext-order-range", |ix| {
            let mut e = ix.ext_order.to_vec();
            e[0] = ix.num_docs() as u32;
            ix.ext_order = e.into();
        });
        assert_rejected("block-size-zero", |ix| ix.blocks.size = 0);
        assert_rejected("block-last-doc-range", |ix| {
            let mut l = ix.blocks.last_doc.to_vec();
            l[0] = ix.num_docs() as u32;
            ix.blocks.last_doc = l.into();
        });
        assert_rejected("block-offsets-not-monotonic", |ix| {
            let mut o = ix.blocks.offsets.to_vec();
            o.swap(1, 2);
            ix.blocks.offsets = o.into();
        });
    }

    /// Corrupted copies of a saved index (bit flips, overwritten words,
    /// truncation, from a fixed seed) either fail to load or load and answer
    /// every query with every evaluator without panicking, in format
    /// version 2 and in version 3.
    #[test]
    fn fuzzed_files_fail_to_load_or_answer_without_panicking() {
        for packed in [false, true] {
            fuzz_one_format(packed);
        }
    }

    fn fuzz_one_format(packed: bool) {
        use rand::{RngExt, SeedableRng};
        const CASES: usize = 600;
        let (idx, mut rng) = random_index(16, 400);
        let queries: Vec<String> = (0..12)
            .map(|_| {
                (0..3)
                    .map(|_| random_word(&mut rng))
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect();
        let dir = temp_dir(&format!("fuzz-{packed}"));
        let (path, bad) = (dir.join("good.idx"), dir.join("bad.idx"));
        idx.save_as(&path, packed).unwrap();
        let good = std::fs::read(&path).unwrap();
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        let (mut rejected, mut panicked) = (0, Vec::new());
        for case in 0..CASES {
            let mut bytes = good.clone();
            match case % 3 {
                0 => bytes[rng.random_range(4..good.len())] ^= 1 << rng.random_range(0..8u32),
                1 => {
                    let i = rng.random_range(4..good.len() - 4) & !3;
                    bytes[i..i + 4].copy_from_slice(&rng.random::<u32>().to_le_bytes());
                }
                _ => bytes.truncate(rng.random_range(0..good.len())),
            }
            std::fs::write(&bad, &bytes).unwrap();
            let Ok(ix) = InvertedIndex::load(&bad) else {
                rejected += 1;
                continue;
            };
            let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                for q in &queries {
                    for (block_max, maxscore) in [(false, false), (true, false), (false, true)] {
                        let p = Bm25Params {
                            block_max,
                            maxscore,
                            ..Bm25Params::default()
                        };
                        for hit in ix.search(q, 10, p) {
                            ix.find(ix.ext_id(hit.doc));
                        }
                    }
                }
                ix.total_len();
            }));
            if run.is_err() {
                panicked.push(case);
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(
            panicked.is_empty(),
            "query-time panics in cases {panicked:?} (packed {packed})"
        );
        assert!(
            rejected > CASES / 4,
            "only {rejected} of {CASES} corruptions rejected (packed {packed})"
        );
    }

    /// Every evaluator and switch, on the raw index and on its packed twin:
    /// the same hits (ids and score bits) and the same work counters, with
    /// and without deleted documents, at several block sizes.
    #[test]
    fn a_packed_index_returns_the_same_hits_and_does_the_same_work() {
        use rand::RngExt;
        for size in [1usize, 7, 128, 256] {
            let (mut raw, mut rng) = random_index(31, 2500);
            let (mut packed, _) = random_index(31, 2500);
            raw.set_block_size(size);
            packed.set_block_size(size);
            packed.pack().unwrap();
            assert!(packed.is_packed() && !raw.is_packed());
            assert_eq!(packed.block_size(), size);
            assert_eq!(packed.num_postings(), raw.num_postings());
            let deleted: Vec<bool> = (0..raw.num_docs())
                .map(|_| rng.random_range(0..5) == 0)
                .collect();
            let strategies = [
                (false, false, false, 0u8, false),
                (true, false, false, 0, false),
                (false, true, false, 0, false),
                (false, true, true, 0, false),
                (false, true, false, 8, true),
            ];
            for qi in 0..40 {
                let q: Vec<String> = (0..1 + qi % 6).map(|_| random_word(&mut rng)).collect();
                let q = q.join(" ");
                assert_eq!(raw.term_stats(&q), packed.term_stats(&q), "{q}");
                for (block_max, maxscore, block_maxscore, prefetch, norm_table) in strategies {
                    let p = Bm25Params {
                        block_max,
                        maxscore,
                        block_maxscore,
                        prefetch,
                        norm_table,
                        ..Bm25Params::default()
                    };
                    for k in [1usize, 10, 100] {
                        for del in [None, Some(deleted.as_slice())] {
                            let (mut wr, mut wp) = (EvalStats::default(), EvalStats::default());
                            let hr = raw.search_with_stats(&q, k, p, None, del, &mut wr);
                            let hp = packed.search_with_stats(&q, k, p, None, del, &mut wp);
                            let what = format!("{q:?} k {k} size {size} {p:?}");
                            assert_eq!(hr.len(), hp.len(), "{what}");
                            for (a, b) in hr.iter().zip(&hp) {
                                assert_eq!(
                                    (a.doc, a.score.to_bits()),
                                    (b.doc, b.score.to_bits()),
                                    "{what}"
                                );
                            }
                            assert_eq!(wr, wp, "work for {what}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn pack_and_unpack_are_inverses() {
        let (mut idx, mut rng) = random_index(32, 1200);
        let (same, _) = random_index(32, 1200);
        let (docs, tfs) = (idx.docs.to_vec(), idx.tfs.to_vec());
        let raw_heap = idx.heap_bytes();
        idx.pack().unwrap();
        assert!(idx.docs.is_empty() && idx.tfs.is_empty());
        assert!(
            idx.heap_bytes() < raw_heap / 2,
            "packed {} raw {raw_heap}",
            idx.heap_bytes()
        );
        idx.pack().unwrap(); // nothing to do
        assert_same_results(&same, &idx, &mut rng);
        // a packed index recut at another block size is still packed
        idx.set_block_size(50);
        assert!(idx.is_packed());
        assert_same_results(&same, &idx, &mut rng);
        idx.unpack();
        assert!(!idx.is_packed());
        assert_eq!((idx.docs.to_vec(), idx.tfs.to_vec()), (docs, tfs));
        idx.unpack(); // nothing to do
        assert_same_results(&same, &idx, &mut rng);
    }

    /// The numbers of a section-size list by name.
    fn section(ix: &InvertedIndex, name: &str) -> usize {
        let found: Vec<usize> = ix
            .section_bytes()
            .into_iter()
            .filter(|(n, _)| *n == name)
            .map(|(_, b)| b)
            .collect();
        assert_eq!(found.len(), 1, "{name}");
        found[0]
    }

    /// A version-3 file: written from a raw index, mapped on load, the same
    /// answers, and exactly the size the estimate counts.
    #[test]
    fn version_3_round_trip_is_mapped_and_the_estimated_size() {
        let (idx, mut rng) = random_index(33, 3000);
        let dir = temp_dir("v3");
        let (v2, v3) = (dir.join("raw.idx"), dir.join("packed.idx"));
        idx.save(&v2).unwrap();
        idx.save_as(&v3, true).unwrap();
        assert!(!idx.is_packed(), "save_as does not change the index");
        let (raw_bytes, packed_bytes) = (std::fs::read(&v2).unwrap(), std::fs::read(&v3).unwrap());
        assert_eq!(raw_bytes[4..8], VERSION.to_le_bytes());
        assert_eq!(packed_bytes[4..8], VERSION_V3.to_le_bytes());

        let back = InvertedIndex::load(&v3).unwrap();
        assert!(back.is_packed() && back.is_mapped());
        assert_eq!(back.heap_bytes(), 0);
        assert_eq!(
            (back.num_docs(), back.num_terms(), back.num_postings()),
            (idx.num_docs(), idx.num_terms(), idx.num_postings())
        );
        assert_eq!(back.block_size(), BLOCK);
        assert_same_results(&idx, &back, &mut rng);
        for d in [0u32, 1234, 2999] {
            assert_eq!(back.find(idx.ext_id(d)), Some(d));
        }

        // the size: what packed_estimate counted on the raw index
        let est = idx.packed_estimate(BLOCK);
        assert_eq!(est.blocks as usize, idx.num_blocks());
        assert_eq!(
            section(&back, "packed_bytes"),
            (est.doc_bytes + est.tf_bytes) as usize
        );
        assert_eq!(section(&back, "packed_widths"), 2 * idx.num_blocks());
        assert_eq!(section(&back, "packed_starts"), 8 * (idx.num_blocks() + 1));
        // the estimate read back from the packed index is the same
        assert_eq!(back.packed_estimate(BLOCK), est);
        // and the sections account for the whole file: 16 header bytes, and
        // per section an 8-byte count and padding to a multiple of 8
        let sections = back.section_bytes();
        assert!(!sections.iter().any(|(n, _)| *n == "docs" || *n == "tfs"));
        let total: usize = sections.iter().map(|(_, b)| 8 + b.div_ceil(8) * 8).sum();
        assert_eq!(16 + total, packed_bytes.len());
        assert!(
            packed_bytes.len() < raw_bytes.len() * 6 / 10,
            "packed file {} raw file {}",
            packed_bytes.len(),
            raw_bytes.len()
        );

        // saved again from the loaded index: the same bytes, and back to
        // version 2: the bytes the raw index wrote
        let (again, down) = (dir.join("again.idx"), dir.join("down.idx"));
        back.save(&again).unwrap();
        assert_eq!(std::fs::read(&again).unwrap(), packed_bytes);
        back.save_as(&down, false).unwrap();
        assert_eq!(std::fs::read(&down).unwrap(), raw_bytes);
        // through bytes, with no file
        let mut out = Vec::new();
        back.save_to(&mut out).unwrap();
        assert_eq!(out, packed_bytes);
        let from = InvertedIndex::from_bytes(&out).unwrap();
        assert!(from.is_packed());
        assert_same_results(&idx, &from, &mut rng);
        // a loaded version-3 index recut at another block size
        let mut resized = InvertedIndex::load(&v3).unwrap();
        resized.set_block_size(32);
        assert!(resized.is_packed() && resized.heap_bytes() > 0);
        assert_same_results(&idx, &resized, &mut rng);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Saves a packed `idx` after `corrupt` breaks it and expects `load` to
    /// refuse the version-3 file.
    fn assert_v3_rejected(tag: &str, corrupt: impl FnOnce(&mut InvertedIndex)) {
        let (mut idx, _) = random_index(15, 400);
        idx.pack().unwrap();
        corrupt(&mut idx);
        let dir = temp_dir(&format!("rej-v3-{tag}"));
        let path = dir.join("x.idx");
        idx.write_file(&path, true).unwrap();
        assert!(InvertedIndex::load(&path).is_err(), "v3 {tag} loaded");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn each_load_check_rejects_its_corruption_in_version_3() {
        // the control: the same index, not corrupted, loads
        let (mut idx, _) = random_index(15, 400);
        idx.pack().unwrap();
        let dir = temp_dir("rej-v3-control");
        let path = dir.join("ok.idx");
        idx.write_file(&path, true).unwrap();
        let good = std::fs::read(&path).unwrap();
        assert!(InvertedIndex::load(&path).is_ok());
        for cut in [3, 15, 16, 100, good.len() / 2, good.len() - 8] {
            std::fs::write(&path, &good[..cut]).unwrap();
            assert!(InvertedIndex::load(&path).is_err(), "cut at {cut}");
        }
        let mut extra = good.clone();
        extra.extend_from_slice(&[0u8; 8]);
        std::fs::write(&path, &extra).unwrap();
        assert!(InvertedIndex::load(&path).is_err());
        std::fs::remove_dir_all(&dir).unwrap();

        fn packed(ix: &mut InvertedIndex) -> &mut Packed {
            ix.packed.as_mut().unwrap()
        }
        assert_v3_rejected("gap-bit", |ix| {
            // the first block of a term with several postings has a gap
            // width above 0; flipping a gap bit moves the block's last doc
            let t = term_with(ix, 3);
            let g = ix.blocks.offsets[t] as usize;
            let p = packed(ix);
            assert!(p.widths[2 * g] > 0);
            let mut b = p.bytes.to_vec();
            b[p.starts[g] as usize] ^= 1;
            p.bytes = b.into();
        });
        assert_v3_rejected("width-above-32", |ix| {
            let p = packed(ix);
            let mut w = p.widths.to_vec();
            w[1] = 40;
            p.widths = w.into();
        });
        assert_v3_rejected("width-changed", |ix| {
            let p = packed(ix);
            let mut w = p.widths.to_vec();
            w[0] += 1;
            p.widths = w.into();
        });
        assert_v3_rejected("start-moved", |ix| {
            let p = packed(ix);
            let mut s = p.starts.to_vec();
            s[1] += 1;
            p.starts = s.into();
        });
        assert_v3_rejected("starts-short", |ix| {
            let p = packed(ix);
            let mut s = p.starts.to_vec();
            s.pop();
            p.starts = s.into();
        });
        assert_v3_rejected("bytes-extra", |ix| {
            let p = packed(ix);
            let mut b = p.bytes.to_vec();
            b.push(0);
            p.bytes = b.into();
        });
        assert_v3_rejected("offsets-last", |ix| {
            let mut o = ix.offsets.to_vec();
            *o.last_mut().unwrap() -= 1;
            ix.offsets = o.into();
        });
        assert_v3_rejected("offsets-step-back", |ix| {
            let mut o = ix.offsets.to_vec();
            o[2] = o[1] - 1;
            ix.offsets = o.into();
        });
        assert_v3_rejected("block-last-doc", |ix| {
            let mut l = ix.blocks.last_doc.to_vec();
            l[0] += 1;
            ix.blocks.last_doc = l.into();
        });
        assert_v3_rejected("one-block-too-many", one_block_too_many);
        assert_v3_rejected("block-size-zero", |ix| ix.blocks.size = 0);
        assert_v3_rejected("block-size-other", |ix| ix.blocks.size = 64);
        assert_v3_rejected("ext-order-range", |ix| {
            let mut e = ix.ext_order.to_vec();
            e[0] = ix.num_docs() as u32;
            ix.ext_order = e.into();
        });
        // one document fewer than the largest doc id needs
        assert_v3_rejected("doc-count", |ix| {
            let mut l = ix.doc_len.to_vec();
            l.pop();
            ix.doc_len = l.into();
        });
    }

    /// A header that claims a block size far beyond the postings must not
    /// make the loader allocate by it.
    #[test]
    fn a_huge_block_size_in_a_version_3_header_is_refused_cheaply() {
        let (idx, _) = random_index(15, 400);
        let mut bytes = Vec::new();
        idx.save_to_as(&mut bytes, true).unwrap();
        bytes[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(InvertedIndex::from_bytes(&bytes).is_err());
    }

    /// The block size is bounded at load in both formats. Every list here
    /// is shorter than a block, so the header's block size can be anything
    /// at or above the longest list and the rest of the file still agrees:
    /// only the bound refuses the larger one.
    #[test]
    fn a_block_size_above_the_bound_is_refused_at_load() {
        let (idx, _) = random_index(21, 100);
        assert!((0..idx.num_terms()).all(|t| idx.df(t) < BLOCK as u64));
        for packed in [false, true] {
            let mut bytes = Vec::new();
            idx.save_to_as(&mut bytes, packed).unwrap();
            bytes[12..16].copy_from_slice(&(MAX_BLOCK as u32).to_le_bytes());
            let back = InvertedIndex::from_bytes(&bytes).unwrap();
            assert_eq!((back.block_size(), back.is_packed()), (MAX_BLOCK, packed));
            bytes[12..16].copy_from_slice(&(MAX_BLOCK as u32 + 1).to_le_bytes());
            let err = InvertedIndex::from_bytes(&bytes).err().expect("refused");
            assert_eq!(
                err.kind(),
                std::io::ErrorKind::InvalidData,
                "packed {packed}"
            );
        }
    }

    #[test]
    #[should_panic(expected = "block size must be from 1 to 65536")]
    fn a_block_size_above_the_bound_cannot_be_set() {
        tiny().set_block_size(MAX_BLOCK + 1);
    }

    #[test]
    #[should_panic(expected = "block size must be from 1 to 65536")]
    fn a_block_size_of_zero_cannot_be_set() {
        tiny().set_block_size(0);
    }

    #[test]
    fn unknown_terms_return_nothing() {
        assert!(tiny().search("zebra", 5, Bm25Params::default()).is_empty());
    }

    /// A Zipf-like random corpus big enough for many blocks per common term.
    fn random_index(seed: u64, ndocs: usize) -> (InvertedIndex, rand::rngs::StdRng) {
        use rand::{RngExt, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let mut b = IndexBuilder::new();
        for d in 0..ndocs {
            let len = 3 + rng.random_range(0..60usize);
            let text: Vec<String> = (0..len).map(|_| random_word(&mut rng)).collect();
            b.add(&format!("d{d}"), &text.join(" "));
        }
        (b.build(), rng)
    }

    fn random_word(rng: &mut rand::rngs::StdRng) -> String {
        use rand::RngExt;
        let u: f64 = rng.random::<f64>();
        format!("w{}x", (u.powi(3) * 300.0) as usize)
    }

    #[test]
    fn gallop_finds_the_first_not_less() {
        let xs: Vec<u32> = (0..300).map(|i| i * 3).collect();
        for target in 0..=905 {
            let want = xs.partition_point(|&x| x < target);
            assert_eq!(gallop(&xs, target), want, "target {target}");
        }
        assert_eq!(gallop(&[], 5), 0);
        assert_eq!(gallop(&[7], 5), 0);
        assert_eq!(gallop(&[7], 9), 1);
    }

    #[test]
    fn block_size_changes_work_not_results() {
        use rand::RngExt;
        let (mut ix, mut rng) = random_index(11, 3000);
        let queries: Vec<String> = (0..40)
            .map(|_| {
                let n = 1 + rng.random_range(0..9usize);
                (0..n)
                    .map(|_| random_word(&mut rng))
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect();
        let ex = exhaustive();
        let bm = Bm25Params {
            block_max: true,
            ..ex
        };
        for k in [1, 10, 100] {
            let want: Vec<Vec<Hit>> = queries.iter().map(|q| ix.search(q, k, ex)).collect();
            for size in [1, 3, 17, 128, 1000, MAX_BLOCK] {
                ix.set_block_size(size);
                assert_eq!(ix.block_size(), size);
                for (q, w) in queries.iter().zip(&want) {
                    let got = ix.search(q, k, bm);
                    assert_eq!(got.len(), w.len(), "k={k} size={size} q={q}");
                    for (a, b) in got.iter().zip(w) {
                        assert_eq!((a.doc, a.score.to_bits()), (b.doc, b.score.to_bits()));
                    }
                }
            }
        }
    }

    #[test]
    fn eval_stats_count_the_work() {
        let (ix, _) = random_index(5, 2500);
        let q = "w0x w1x w2x w40x";
        let ex = exhaustive();
        let bm = Bm25Params {
            block_max: true,
            ..ex
        };
        let mut we = EvalStats::default();
        let e = ix.search_with_stats(q, 10, ex, None, None, &mut we);
        let mut wb = EvalStats::default();
        let b = ix.search_with_stats(q, 10, bm, None, None, &mut wb);
        assert_eq!(e.len(), b.len());
        // exhaustive scores every posting of every matching document once
        assert_eq!(we.terms, 4);
        assert_eq!(we.postings_scored, we.postings_total);
        assert_eq!(we.steps, we.scored);
        assert_eq!((we.seeks, we.block_checks, we.sorts), (0, 0, 0));
        // block-max sees the same lists and scores a subset of the documents
        assert_eq!((wb.terms, wb.postings_total), (we.terms, we.postings_total));
        assert!(wb.scored < we.scored, "{wb:?} vs {we:?}");
        assert!(wb.postings_scored + wb.postings_skipped <= wb.postings_total);
        assert_eq!(wb.sorts, wb.steps);
        // stats add up across queries
        let mut sum = we;
        sum += wb;
        assert_eq!(sum.scored, we.scored + wb.scored);
    }

    #[test]
    fn block_max_wand_matches_exhaustive_exactly() {
        use rand::RngExt;
        let settings = [(0.9, 0.4), (1.2, 0.75), (0.0, 0.5), (2.0, 1.0), (0.9, 0.0)];
        for seed in 0..4u64 {
            let ndocs = 1500 + 400 * seed as usize;
            let (ix, mut rng) = random_index(seed, ndocs);
            let deleted: Vec<bool> = (0..ndocs).map(|_| rng.random::<f64>() < 0.05).collect();
            for qn in 0..40 {
                let q: Vec<String> = (0..1 + qn % 6).map(|_| random_word(&mut rng)).collect();
                let q = q.join(" ");
                let (k1, b) = settings[qn % settings.len()];
                for k in [1usize, 10, 100] {
                    for lucene_norms in [false, true] {
                        for del in [None, Some(deleted.as_slice())] {
                            let p = Bm25Params {
                                k1,
                                b,
                                lucene_norms,
                                block_max: false,
                                maxscore: false,
                                block_maxscore: false,
                                prefetch: 0,
                                norm_table: false,
                                fused_pivot: false,
                                tiers: 0,
                                ranges: 0,
                                range_mass: false,
                                range_min: 0.0,
                                floor: f32::NEG_INFINITY,
                            };
                            let bmw = Bm25Params {
                                block_max: true,
                                ..p
                            };
                            let ms = Bm25Params {
                                maxscore: true,
                                ..p
                            };
                            let bmm = Bm25Params {
                                maxscore: true,
                                block_maxscore: true,
                                ..p
                            };
                            assert_eq!(
                                ix.search_with(&q, k, p, None, del),
                                ix.search_with(&q, k, bmm, None, del),
                                "block-max maxscore: seed {seed}, query {q:?}, k {k}, k1 {k1}, b {b}"
                            );
                            assert_eq!(
                                ix.search_with(&q, k, p, None, del),
                                ix.search_with(&q, k, ms, None, del),
                                "maxscore: seed {seed}, query {q:?}, k {k}, k1 {k1}, b {b}"
                            );
                            assert_eq!(
                                ix.search_with(&q, k, p, None, del),
                                ix.search_with(&q, k, bmw, None, del),
                                "seed {seed}, query {q:?}, k {k}, k1 {k1}, b {b}, norms {lucene_norms}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn scores_do_not_depend_on_query_term_order() {
        // Regression: terms used to be summed in the caller's order, which
        // search_with takes from a HashMap, so the same query could round a
        // score differently from call to call (and between evaluators).
        let (ix, _) = random_index(3, 2500);
        let words: Vec<String> = (0..7).map(|i| format!("w{}x", 1 + 13 * i)).collect();
        let base: Vec<(&str, f32)> = words
            .iter()
            .enumerate()
            .map(|(i, w)| (w.as_str(), 1.0 + (i % 3) as f32 * 0.37))
            .collect();
        for (k1, b) in [(0.0, 0.5), (0.9, 0.4), (1.2, 0.75)] {
            for block_max in [false, true] {
                let p = Bm25Params {
                    k1,
                    b,
                    lucene_norms: false,
                    block_max,
                    maxscore: false,
                    block_maxscore: false,
                    prefetch: 0,
                    norm_table: false,
                    fused_pivot: false,
                    tiers: 0,
                    ranges: 0,
                    range_mass: false,
                    range_min: 0.0,
                    floor: f32::NEG_INFINITY,
                };
                let want = ix.search_weighted(&base, 100, p, None, None);
                assert!(!want.is_empty());
                // Every rotation, forwards and reversed: same hits, same bits.
                for r in 0..base.len() {
                    let mut terms = base.clone();
                    terms.rotate_left(r);
                    assert_eq!(ix.search_weighted(&terms, 100, p, None, None), want);
                    terms.reverse();
                    assert_eq!(ix.search_weighted(&terms, 100, p, None, None), want);
                }
                let exhaustive = Bm25Params {
                    block_max: false,
                    ..p
                };
                assert_eq!(ix.search_weighted(&base, 100, exhaustive, None, None), want);
            }
            // Many calls through the HashMap path give bit-identical results.
            let q = words.join(" ");
            let p = Bm25Params {
                k1,
                b,
                lucene_norms: false,
                block_max: false,
                maxscore: false,
                block_maxscore: false,
                prefetch: 0,
                norm_table: false,
                fused_pivot: false,
                tiers: 0,
                ranges: 0,
                range_mass: false,
                range_min: 0.0,
                floor: f32::NEG_INFINITY,
            };
            let first = ix.search_with(&q, 100, p, None, None);
            for _ in 0..50 {
                assert_eq!(ix.search_with(&q, 100, p, None, None), first);
                let bmw = Bm25Params {
                    block_max: true,
                    ..p
                };
                assert_eq!(ix.search_with(&q, 100, bmw, None, None), first);
            }
        }
    }

    #[test]
    fn block_max_wand_matches_with_global_stats_and_weights() {
        let (ix, _) = random_index(9, 3000);
        let mut stats = CollectionStats {
            num_docs: 50_000,
            total_len: ix.total_len() * 16,
            df: HashMap::new(),
        };
        stats.df.insert("w0x".to_string(), 30_000);
        stats.df.insert("w3x".to_string(), 10);
        let terms = [("w0x", 0.3f32), ("w3x", 2.5), ("w40x", 1.0), ("w7x", 0.0)];
        for k in [1usize, 5, 50] {
            let p = exhaustive();
            let bmw = Bm25Params {
                block_max: true,
                ..p
            };
            assert_eq!(
                ix.search_weighted(&terms, k, p, Some(&stats), None),
                ix.search_weighted(&terms, k, bmw, Some(&stats), None)
            );
            let ms = Bm25Params {
                maxscore: true,
                ..p
            };
            assert_eq!(
                ix.search_weighted(&terms, k, p, Some(&stats), None),
                ix.search_weighted(&terms, k, ms, Some(&stats), None)
            );
        }
    }

    #[test]
    fn default_params_use_maxscore_and_match_exhaustive() {
        let p = Bm25Params::default();
        assert!(p.maxscore && !p.block_max);
        let exhaustive = Bm25Params {
            maxscore: false,
            ..p
        };
        let mut builder = IndexBuilder::new();
        for (id, text) in [
            ("a", "rust search engine index"),
            ("b", "search engine ranking with bm25"),
            ("c", "an inverted index maps terms to postings"),
            ("d", "rust rust rust"),
            ("e", "ranking ranking search"),
        ] {
            builder.add(id, text);
        }
        let ix = builder.build();
        // analyzed (stemmed) terms, as query expansion passes them
        let weighted = [
            ("rust", 1.5f32),
            ("search", 0.7),
            ("index", 1.0),
            ("rank", 0.3),
        ];
        for k in [1, 2, 3, 10] {
            for q in [
                "rust search",
                "index ranking engine",
                "postings",
                "nothing here",
            ] {
                assert_eq!(
                    ix.search_with(q, k, p, None, None),
                    ix.search_with(q, k, exhaustive, None, None)
                );
            }
            assert_eq!(
                ix.search_weighted(&weighted, k, p, None, None),
                ix.search_weighted(&weighted, k, exhaustive, None, None)
            );
        }
    }

    #[test]
    fn maxscore_long_queries_match_bit_for_bit_and_skip_work() {
        use rand::RngExt;
        let (ix, mut rng) = random_index(21, 4000);
        let ex = exhaustive();
        let ms = Bm25Params {
            maxscore: true,
            ..ex
        };
        let (mut we, mut wm) = (EvalStats::default(), EvalStats::default());
        for _ in 0..30 {
            let n = 20 + rng.random_range(0..80usize);
            let q: Vec<String> = (0..n).map(|_| random_word(&mut rng)).collect();
            let q = q.join(" ");
            for k in [1, 10, 100, 1000] {
                let a = ix.search_with_stats(&q, k, ex, None, None, &mut we);
                let b = ix.search_with_stats(&q, k, ms, None, None, &mut wm);
                assert_eq!(a.len(), b.len());
                for (x, y) in a.iter().zip(&b) {
                    assert_eq!(
                        (x.doc, x.score.to_bits()),
                        (y.doc, y.score.to_bits()),
                        "{q}"
                    );
                }
            }
        }
        assert!(wm.scored < we.scored && wm.postings_scored < we.postings_scored);
    }

    #[test]
    fn block_max_maxscore_matches_bit_for_bit_and_skips_ranges() {
        use rand::RngExt;
        let (mut ix, mut rng) = random_index(29, 6000);
        let ex = exhaustive();
        let ms = Bm25Params {
            maxscore: true,
            ..ex
        };
        let bmm = Bm25Params {
            block_maxscore: true,
            ..ms
        };
        let queries: Vec<String> = (0..60)
            .map(|i| {
                // short queries, like the BEIR sets, and long ones
                let n = if i % 3 == 0 {
                    20 + rng.random_range(0..40usize)
                } else {
                    1 + rng.random_range(0..6usize)
                };
                (0..n)
                    .map(|_| random_word(&mut rng))
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect();
        let mut deleted = vec![false; ix.num_docs()];
        for d in deleted.iter_mut().step_by(7) {
            *d = true;
        }
        let (mut wm, mut wb) = (EvalStats::default(), EvalStats::default());
        for size in [BLOCK, 32, 512] {
            ix.set_block_size(size);
            for q in &queries {
                for k in [1, 10, 100] {
                    for del in [None, Some(deleted.as_slice())] {
                        let want =
                            ix.search_with_stats(q, k, ex, None, del, &mut EvalStats::default());
                        let a = ix.search_with_stats(q, k, ms, None, del, &mut wm);
                        let b = ix.search_with_stats(q, k, bmm, None, del, &mut wb);
                        for got in [&a, &b] {
                            assert_eq!(want.len(), got.len(), "{q} k {k} size {size}");
                            for (x, y) in want.iter().zip(got.iter()) {
                                assert_eq!(
                                    (x.doc, x.score.to_bits()),
                                    (y.doc, y.score.to_bits()),
                                    "{q} k {k} size {size}"
                                );
                            }
                        }
                    }
                }
            }
        }
        // The same documents are fully scored; the skipped ranges are steps
        // MaxScore takes and block-max MaxScore does not.
        assert!(wb.range_skips > 0 && wb.doc_skips > 0, "{wb:?}");
        assert!(wb.steps < wm.steps, "{} vs {}", wb.steps, wm.steps);
        assert_eq!(wm.doc_skips, 0);
        assert!(wb.scored <= wm.scored);
        assert_eq!(wm.range_skips, 0);
    }

    #[test]
    fn fused_pivot_changes_no_result_or_work_on_either_format() {
        use rand::RngExt;
        let (raw, mut rng) = random_index(37, 6000);
        let (mut packed, _) = random_index(37, 6000);
        packed.pack().unwrap();
        // long queries too, so the essential set shrinks inside a query
        let queries: Vec<String> = (0..60)
            .map(|_| {
                let n = 1 + rng.random_range(0..14usize);
                (0..n)
                    .map(|_| random_word(&mut rng))
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect();
        let mut deleted = vec![false; raw.num_docs()];
        for d in deleted.iter_mut().step_by(7) {
            *d = true;
        }
        let mut dropped = 0;
        for ix in [&raw, &packed] {
            for q in &queries {
                for k in [1, 3, 10, 100] {
                    for del in [None, Some(deleted.as_slice())] {
                        for (prefetch, norm_table, block_maxscore) in [
                            (0, false, false),
                            (8, true, false),
                            (0, true, false),
                            (0, false, true),
                        ] {
                            let base = Bm25Params {
                                prefetch,
                                norm_table,
                                block_maxscore,
                                ..Bm25Params::default()
                            };
                            let fused = Bm25Params {
                                fused_pivot: true,
                                ..base
                            };
                            let (mut wb, mut wf) = (EvalStats::default(), EvalStats::default());
                            let want = ix.search_with_stats(q, k, base, None, del, &mut wb);
                            let got = ix.search_with_stats(q, k, fused, None, del, &mut wf);
                            assert_eq!(want.len(), got.len(), "{q} k {k} {fused:?}");
                            for (x, y) in want.iter().zip(&got) {
                                assert_eq!(
                                    (x.doc, x.score.to_bits()),
                                    (y.doc, y.score.to_bits()),
                                    "{q} k {k} {fused:?}"
                                );
                            }
                            // the same candidates; pivot_scan also counts the
                            // fused passes dropped when the essential set
                            // shrinks, at most terms^2 more
                            let extra = wf.pivot_scan - wb.pivot_scan;
                            assert!(extra <= wb.terms * wb.terms, "{q} k {k} {fused:?}");
                            if block_maxscore {
                                assert_eq!(extra, 0, "block-max MaxScore does not fuse");
                            }
                            let wf = EvalStats {
                                pivot_scan: wb.pivot_scan,
                                ..wf
                            };
                            assert_eq!(wb, wf, "{q} k {k} {fused:?}");
                            dropped += extra;
                        }
                    }
                }
            }
        }
        // the queries did shrink the essential set mid-query
        assert!(dropped > 0);
    }

    #[test]
    fn a_floor_at_most_the_k_th_score_changes_no_result_and_takes_no_more_steps() {
        use rand::RngExt;
        let (raw, mut rng) = random_index(51, 20000);
        let (mut packed, _) = random_index(51, 20000);
        packed.pack().unwrap();
        let queries: Vec<String> = (0..30)
            .map(|_| {
                let n = 1 + rng.random_range(0..12usize);
                (0..n)
                    .map(|_| random_word(&mut rng))
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect();
        let mut deleted = vec![false; raw.num_docs()];
        for d in deleted.iter_mut().step_by(5) {
            *d = true;
        }
        let (mut with, mut without, mut checked, mut above) = (0u64, 0u64, 0, 0);
        for ix in [&raw, &packed] {
            for q in &queries {
                for k in [1, 3, 10, 100] {
                    for del in [None, Some(deleted.as_slice())] {
                        for base in [
                            Bm25Params::default(),
                            Bm25Params {
                                prefetch: 8,
                                norm_table: true,
                                fused_pivot: true,
                                ..Bm25Params::default()
                            },
                            Bm25Params {
                                ranges: 3,
                                ..Bm25Params::default()
                            },
                            Bm25Params {
                                block_maxscore: true,
                                ..Bm25Params::default()
                            },
                        ] {
                            let mut w0 = EvalStats::default();
                            let want = ix.search_with_stats(q, k, base, None, del, &mut w0);
                            if want.len() < k {
                                continue;
                            }
                            let kth = want[k - 1].score;
                            let below = f32::from_bits(kth.to_bits() - 1);
                            for floor in [kth, below, kth * 0.5, 0.0, f32::NEG_INFINITY] {
                                let p = Bm25Params { floor, ..base };
                                let mut w = EvalStats::default();
                                let got = ix.search_with_stats(q, k, p, None, del, &mut w);
                                assert_eq!(want.len(), got.len(), "{q} k {k} {p:?}");
                                for (x, y) in want.iter().zip(&got) {
                                    assert_eq!(
                                        (x.doc, x.score.to_bits()),
                                        (y.doc, y.score.to_bits()),
                                        "{q} k {k} {p:?}"
                                    );
                                }
                                if base.ranges == 0 {
                                    assert!(w.steps <= w0.steps, "{q} k {k} {p:?}");
                                    if floor == kth {
                                        with += w.steps;
                                        without += w0.steps;
                                        // no k-th score passes the floor, so the
                                        // threshold stays at it for the whole run:
                                        // the same work as a heap that never fills
                                        let mut wall = EvalStats::default();
                                        ix.search_with_stats(
                                            q,
                                            ix.num_docs(),
                                            p,
                                            None,
                                            del,
                                            &mut wall,
                                        );
                                        assert_eq!(
                                            (w.steps, w.scored),
                                            (wall.steps, wall.scored),
                                            "{q} k {k} {p:?}"
                                        );
                                    }
                                }
                                checked += 1;
                            }
                            // above the k-th score: every document clearly above
                            // the floor is still found, in its place
                            if kth > 0.0 {
                                let floor = kth * 1.5;
                                let p = Bm25Params { floor, ..base };
                                let got = ix.search_with_stats(
                                    q,
                                    k,
                                    p,
                                    None,
                                    del,
                                    &mut EvalStats::default(),
                                );
                                for (i, x) in want.iter().enumerate() {
                                    if x.score > floor * (1.0 + 1e-4) + 1e-5 {
                                        assert_eq!(
                                            (got[i].doc, got[i].score.to_bits()),
                                            (x.doc, x.score.to_bits()),
                                            "{q} k {k} {p:?}"
                                        );
                                        above += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(checked > 2000, "{checked}");
        assert!(above > 50, "{above}");
        // starting at the k-th score saves steps overall
        assert!(with < without, "{with} {without}");
    }

    #[test]
    fn a_floor_at_the_k_th_score_leaves_out_a_list_that_cannot_reach_it() {
        // "bee" is in every document, so its bound is tiny: with the floor at
        // the k-th score ("ant bee"), "bee" is non-essential from the first
        // step and only "ant"'s documents are visited, while without a floor
        // every document is (the heap fills with low "bee" scores first)
        let mut b = IndexBuilder::new();
        b.add("d0", "bee");
        b.add("d1", "ant bee");
        for i in 0..6 {
            b.add(&format!("long{i}"), "bee zed zed zed zed zed zed zed zed");
        }
        b.add("d2", "ant bee");
        let ix = b.build();
        let p = Bm25Params::default();
        let mut w0 = EvalStats::default();
        let want = ix.search_with_stats("ant bee", 2, p, None, None, &mut w0);
        assert_eq!(want.len(), 2);
        let floor = want[1].score;
        let mut w = EvalStats::default();
        let got = ix.search_with_stats("ant bee", 2, Bm25Params { floor, ..p }, None, None, &mut w);
        let bits = |h: &[Hit]| {
            h.iter()
                .map(|x| (x.doc, x.score.to_bits()))
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(&got), bits(&want));
        assert_eq!((w.steps, w.scored), (2, 2), "only d1 and d2");
        assert_eq!((w0.steps, w0.scored), (9, 9));
    }

    #[test]
    fn tiers_ignore_the_floor() {
        use rand::RngExt;
        let (ix, mut rng) = random_index(53, 20000);
        let (mut bit, mut tiered) = (0, 0);
        for _ in 0..40 {
            let n = 2 + rng.random_range(0..8usize);
            let q: String = (0..n)
                .map(|_| random_word(&mut rng))
                .collect::<Vec<_>>()
                .join(" ");
            for k in [3, 10] {
                let base = Bm25Params {
                    tiers: 8,
                    ..Bm25Params::default()
                };
                let mut w0 = EvalStats::default();
                let want = ix.search_with_stats(&q, k, base, None, None, &mut w0);
                if want.len() < k {
                    continue;
                }
                let floor = want[k - 1].score;
                let mut w = EvalStats::default();
                let got =
                    ix.search_with_stats(&q, k, Bm25Params { floor, ..base }, None, None, &mut w);
                let bits = |h: &[Hit]| {
                    h.iter()
                        .map(|x| (x.doc, x.score.to_bits()))
                        .collect::<Vec<_>>()
                };
                assert_eq!(bits(&got), bits(&want), "{q} k {k}");
                assert_eq!((w.steps, w.scored), (w0.steps, w0.scored), "{q} k {k}");
                tiered += 1;
                // without tiers the same floor saves steps on this query
                let plain = Bm25Params::default();
                let mut p0 = EvalStats::default();
                ix.search_with_stats(&q, k, plain, None, None, &mut p0);
                let mut p1 = EvalStats::default();
                ix.search_with_stats(&q, k, Bm25Params { floor, ..plain }, None, None, &mut p1);
                bit += (p1.steps < p0.steps) as usize;
            }
        }
        assert!(tiered > 40 && bit > 20, "{tiered} {bit}");
    }

    #[test]
    fn a_term_s_k_th_part_is_a_floor_for_the_whole_query() {
        use rand::RngExt;
        let (ix, mut rng) = random_index(52, 5000);
        let mut floors = 0;
        for _ in 0..200 {
            let n = 1 + rng.random_range(0..8usize);
            let q: String = (0..n)
                .map(|_| random_word(&mut rng))
                .collect::<Vec<_>>()
                .join(" ");
            for k in [1, 5, 20] {
                let p = Bm25Params::default();
                let parts = ix.term_top_scores(&q, k, p, None, None);
                // a floor in the caller's params does not cut the one-term scores
                let high = Bm25Params { floor: 1e9, ..p };
                assert_eq!(ix.term_top_scores(&q, k, high, None, None), parts, "{q}");
                let want = ix.search_with(&q, k, p, None, None);
                let toks = ix.analyzer.analyze(&q);
                let distinct: std::collections::HashSet<&String> = toks.iter().collect();
                assert_eq!(parts.len(), distinct.len(), "{q}");
                for (t, c, scores) in &parts {
                    assert_eq!(*c, toks.iter().filter(|u| *u == t).count() as f32, "{q}");
                    // the same scores a weighted search of the term alone gives
                    let alone = ix.search_weighted_stats(
                        &[(t.as_str(), *c)],
                        k,
                        p,
                        None,
                        None,
                        &mut EvalStats::default(),
                    );
                    let bits: Vec<u32> = alone.iter().map(|h| h.score.to_bits()).collect();
                    assert_eq!(scores.iter().map(|s| s.to_bits()).collect::<Vec<_>>(), bits);
                    if scores.len() == k && want.len() == k {
                        assert!(scores[k - 1] <= want[k - 1].score, "{q} {t} k {k}");
                        floors += 1;
                    }
                }
            }
        }
        assert!(floors > 100, "{floors}");
    }

    #[test]
    fn ranges_change_no_result_on_either_format() {
        use rand::RngExt;
        let (raw, mut rng) = random_index(43, 20000);
        let (mut packed, _) = random_index(43, 20000);
        packed.pack().unwrap();
        let queries: Vec<String> = (0..30)
            .map(|_| {
                let n = 1 + rng.random_range(0..12usize);
                (0..n)
                    .map(|_| random_word(&mut rng))
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect();
        let mut deleted = vec![false; raw.num_docs()];
        for d in deleted.iter_mut().step_by(7) {
            *d = true;
        }
        let (mut split, mut whole, mut ties_at_k, mut cpu, mut shares) = (0, 0, 0, 0u64, 0u64);
        for ix in [&raw, &packed] {
            for q in &queries {
                for k in [1, 3, 10, 100] {
                    for del in [None, Some(deleted.as_slice())] {
                        for (prefetch, norm_table, fused_pivot) in
                            [(0, false, false), (8, true, false), (0, true, true)]
                        {
                            let base = Bm25Params {
                                prefetch,
                                norm_table,
                                fused_pivot,
                                ..Bm25Params::default()
                            };
                            let want = ix.search_with_stats(
                                q,
                                k,
                                base,
                                None,
                                del,
                                &mut EvalStats::default(),
                            );
                            // range_min 100: no query here holds 100 postings a
                            // document, so none is split
                            for (ranges, range_mass, range_min) in [
                                (2, false, 0.0),
                                (3, true, 0.0),
                                (7, false, 0.0),
                                (7, true, 0.0),
                                (4, false, 100.0),
                            ] {
                                let p = Bm25Params {
                                    ranges,
                                    range_mass,
                                    range_min,
                                    ..base
                                };
                                let mut w = EvalStats::default();
                                let got = ix.search_with_stats(q, k, p, None, del, &mut w);
                                assert_eq!(want.len(), got.len(), "{q} k {k} {p:?}");
                                for (x, y) in want.iter().zip(&got) {
                                    assert_eq!(
                                        (x.doc, x.score.to_bits()),
                                        (y.doc, y.score.to_bits()),
                                        "{q} k {k} {p:?}"
                                    );
                                }
                                if range_min > 99.0 || w.terms == 0 {
                                    assert_eq!((w.ranges, w.cpu_ns), (0, 0), "{q} {p:?}");
                                    whole += 1;
                                } else {
                                    assert_eq!(w.ranges, ranges as u64, "{q} {p:?}");
                                    // a range publishes only a k-th score that
                                    // rose, which takes a heap push: never once
                                    // a scored document (the shared line then
                                    // moved between the cores at every step)
                                    assert!(w.shares <= w.heap_pushes, "{q} {p:?} {w:?}");
                                    split += 1;
                                    cpu += w.cpu_ns;
                                    shares += w.shares;
                                }
                            }
                            let next = ix.search_with_stats(
                                q,
                                k + 1,
                                base,
                                None,
                                del,
                                &mut EvalStats::default(),
                            );
                            if next.len() > k && next[k - 1].score == next[k].score {
                                ties_at_k += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(split > 1000 && whole > 100, "{split} split, {whole} whole");
        // the tie order (lower doc id first) decides some of these top-k
        assert!(
            ties_at_k > 20,
            "{ties_at_k} results with a tie at the k-th score"
        );
        assert!(cpu > 0, "the started threads' CPU time is counted");
        assert!(shares > 0, "the ranges' publishes are counted");
        // tiers win over ranges: such a query runs whole
        let p = Bm25Params {
            tiers: 8,
            ranges: 4,
            ..Bm25Params::default()
        };
        let mut w = EvalStats::default();
        raw.search_with_stats(&queries[0], 10, p, None, None, &mut w);
        assert_eq!(w.ranges, 0);
        // so does block-max MaxScore
        let p = Bm25Params {
            block_maxscore: true,
            ranges: 4,
            ..Bm25Params::default()
        };
        let mut w = EvalStats::default();
        let hits = raw.search_with_stats(&queries[0], 10, p, None, None, &mut w);
        assert_eq!(w.ranges, 0);
        assert!(!hits.is_empty());
    }

    #[test]
    fn a_tie_with_the_shared_score_is_kept_in_an_earlier_range() {
        // Every document is the same, so every "cat" score is the same. The
        // range from 500 runs first and publishes its k-th score; the range
        // before 500 must then keep documents 0 to 9, which tie that score and
        // win the tie by their lower ids. (From the verifier's mutant sweep: a
        // range that took the shared score a little too high lost them.)
        let mut b = IndexBuilder::new();
        for d in 0..1000 {
            b.add(&format!("d{d}"), "cat fill");
        }
        let ix = b.build();
        let params = Bm25Params::default();
        let avg = ix.avg_doc_len;
        let n = ix.num_docs() as u64;
        let fresh = || -> Vec<Cursor<RawList<'_>>> {
            let term = ix.term_id("cat").unwrap();
            let (docs, tfs) = ix.postings_of(term);
            vec![Cursor {
                list: RawList { docs, tfs, pos: 0 },
                w: InvertedIndex::idf(n, ix.df(term)),
                term,
                rank: 0,
                cut: f32::INFINITY,
                high: false,
            }]
        };
        let shared = AtomicU32::new(0.0f32.to_bits());
        let mut late = fresh();
        late[0].seek(500);
        let mut w = EvalStats::default();
        let top = ix.maxscore::<_, false, true>(
            &mut late,
            10,
            params,
            avg,
            None,
            None,
            &mut w,
            u32::MAX,
            &shared,
        );
        let s = top.peek().unwrap().0;
        assert_eq!(top.len(), 10);
        assert_eq!(f32::from_bits(shared.load(AtomicOrdering::Relaxed)), s);
        let mut w = EvalStats::default();
        let early = ix.maxscore::<_, false, true>(
            &mut fresh(),
            10,
            params,
            avg,
            None,
            None,
            &mut w,
            500,
            &shared,
        );
        let mut docs: Vec<u32> = early.iter().map(|h| h.1).collect();
        docs.sort_unstable();
        assert_eq!(docs, (0..10).collect::<Vec<u32>>());
        assert!(early.iter().all(|h| h.0 == s));
        let mut merged: BinaryHeap<HeapItem> = BinaryHeap::new();
        for HeapItem(sc, d) in top.into_iter().chain(early) {
            InvertedIndex::offer(&mut merged, 10, sc, d);
        }
        let mut m: Vec<u32> = merged.iter().map(|h| h.1).collect();
        m.sort_unstable();
        assert_eq!(m, (0..10).collect::<Vec<u32>>());
    }

    #[test]
    fn a_range_cut_splits_doc_ids_or_postings_evenly() {
        // "cat" is in every document, "dog" only in the last quarter
        let mut b = IndexBuilder::new();
        for d in 0..4000 {
            b.add(&format!("d{d}"), if d >= 3000 { "cat dog" } else { "cat" });
        }
        let ix = b.build();
        let cursors = |terms: &[&str]| -> Vec<Cursor<RawList<'_>>> {
            terms
                .iter()
                .map(|t| {
                    let term = ix.term_id(t).unwrap();
                    let (docs, tfs) = ix.postings_of(term);
                    Cursor {
                        list: RawList { docs, tfs, pos: 0 },
                        w: 1.0,
                        term,
                        rank: 0,
                        cut: f32::INFINITY,
                        high: false,
                    }
                })
                .collect()
        };
        let both = cursors(&["cat", "dog"]);
        assert_eq!(ix.range_cuts(&both, 2, false), vec![0, 2000, u32::MAX]);
        assert_eq!(
            ix.range_cuts(&both, 4, false),
            vec![0, 1000, 2000, 3000, u32::MAX]
        );
        // 5,000 postings: half of them end at doc 2,500, give or take a block
        let cuts = ix.range_cuts(&both, 2, true);
        assert_eq!((cuts.len(), cuts[0], cuts[2]), (3, 0, u32::MAX));
        assert!((2_400..=2_640).contains(&cuts[1]), "{cuts:?}");
        // cuts never go backwards, even with more ranges than blocks
        let few = cursors(&["dog"]);
        let cuts = ix.range_cuts(&few, 40, true);
        assert_eq!(cuts.len(), 41);
        assert!(cuts.windows(2).all(|w| w[0] <= w[1]), "{cuts:?}");
    }

    #[test]
    fn a_shared_k_th_score_lets_one_range_skip_what_another_beat() {
        // "cat" is everywhere, "dog" (rarer, so worth more) only from doc 900:
        // the range from 900 reaches a k-th score that no "cat" alone can
        // beat, and the range before it, sharing that score, leaves "cat"
        // non-essential at once and scores nothing
        let mut b = IndexBuilder::new();
        for d in 0..1000 {
            b.add(
                &format!("d{d}"),
                if d < 900 { "cat fill fill" } else { "cat dog" },
            );
        }
        let ix = b.build();
        let params = Bm25Params::default();
        let avg = ix.avg_doc_len;
        let n = ix.num_docs() as u64;
        let fresh = || -> Vec<Cursor<RawList<'_>>> {
            ["cat", "dog"]
                .iter()
                .enumerate()
                .map(|(rank, t)| {
                    let term = ix.term_id(t).unwrap();
                    let (docs, tfs) = ix.postings_of(term);
                    Cursor {
                        list: RawList { docs, tfs, pos: 0 },
                        w: InvertedIndex::idf(n, ix.df(term)),
                        term,
                        rank,
                        cut: f32::INFINITY,
                        high: false,
                    }
                })
                .collect()
        };
        let shared = AtomicU32::new(0.0f32.to_bits());
        let mut late = fresh();
        for c in late.iter_mut() {
            c.seek(900);
        }
        let mut w = EvalStats::default();
        let top = ix.maxscore::<_, false, true>(
            &mut late,
            10,
            params,
            avg,
            None,
            None,
            &mut w,
            u32::MAX,
            &shared,
        );
        assert_eq!(top.len(), 10);
        assert_eq!(
            f32::from_bits(shared.load(AtomicOrdering::Relaxed)),
            top.peek().unwrap().0
        );
        let mut w = EvalStats::default();
        let early = ix.maxscore::<_, false, true>(
            &mut fresh(),
            10,
            params,
            avg,
            None,
            None,
            &mut w,
            900,
            &shared,
        );
        assert_eq!((early.len(), w.scored), (0, 0));
        // without the shared score the same range scores all its documents
        let mut w = EvalStats::default();
        let alone = ix.maxscore::<_, false, true>(
            &mut fresh(),
            10,
            params,
            avg,
            None,
            None,
            &mut w,
            900,
            &AtomicU32::new(0),
        );
        assert_eq!((alone.len(), w.scored), (10, 900));
    }

    #[test]
    fn tiers_change_no_result_on_either_format() {
        use rand::RngExt;
        let (raw, mut rng) = random_index(41, 20000);
        let (mut packed, _) = random_index(41, 20000);
        packed.pack().unwrap();
        let queries: Vec<String> = (0..40)
            .map(|_| {
                let n = 1 + rng.random_range(0..12usize);
                (0..n)
                    .map(|_| random_word(&mut rng))
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect();
        let mut deleted = vec![false; raw.num_docs()];
        for d in deleted.iter_mut().step_by(7) {
            *d = true;
        }
        let (mut steps_base, mut steps_tier) = (0, 0);
        // results whose k-th score is shared by the next document: the
        // tie order (lower doc id first) decides what is in the top-k
        let mut ties_at_k = 0;
        for ix in [&raw, &packed] {
            assert_eq!(ix.tier_table_bytes(), 0);
            // each set differs from the one before in one of tiers, k1, b and
            // lucene_norms, so a table key that left one out would serve
            // the previous set's cuts and change a score
            for (tiers, k1, b, lucene_norms) in [
                (8, 0.9, 0.4, false),
                (2, 0.9, 0.4, false),
                (64, 0.9, 0.4, false),
                (64, 1.2, 0.4, false),
                (64, 1.2, 0.75, false),
                (64, 1.2, 0.75, true),
                (8, 1.2, 0.75, true),
            ] {
                for q in &queries {
                    for k in [1, 3, 10, 100] {
                        for del in [None, Some(deleted.as_slice())] {
                            for (prefetch, norm_table, fused_pivot) in
                                [(0, false, false), (8, true, false), (0, true, true)]
                            {
                                let base = Bm25Params {
                                    k1,
                                    b,
                                    lucene_norms,
                                    prefetch,
                                    norm_table,
                                    fused_pivot,
                                    ..Bm25Params::default()
                                };
                                let tiered = Bm25Params { tiers, ..base };
                                let (mut wb, mut wt) = (EvalStats::default(), EvalStats::default());
                                let want = ix.search_with_stats(q, k, base, None, del, &mut wb);
                                let got = ix.search_with_stats(q, k, tiered, None, del, &mut wt);
                                assert_eq!(want.len(), got.len(), "{q} k {k} {tiered:?}");
                                for (x, y) in want.iter().zip(&got) {
                                    assert_eq!(
                                        (x.doc, x.score.to_bits()),
                                        (y.doc, y.score.to_bits()),
                                        "{q} k {k} {tiered:?}"
                                    );
                                }
                                let next = ix.search_with_stats(
                                    q,
                                    k + 1,
                                    base,
                                    None,
                                    del,
                                    &mut EvalStats::default(),
                                );
                                if next.len() > k && next[k - 1].score == next[k].score {
                                    ties_at_k += 1;
                                }
                                // a high tier is not another term
                                assert_eq!(wb.terms, wt.terms);
                                assert_eq!(wb.postings_total, wt.postings_total);
                                steps_base += wb.steps;
                                steps_tier += wt.steps;
                            }
                        }
                    }
                }
                let (split, held) = ix.tier_table_stats();
                assert!(split > 5, "{split} terms split");
                // raw tiers take 8 bytes a posting, packed ones less
                let bytes = ix.tier_table_bytes();
                assert!(held > 0 && bytes > 0);
                assert!(if ix.is_packed() {
                    bytes < held * 8
                } else {
                    bytes == held * 8
                });
                // postings tie at the cut (small integer lengths and
                // frequencies): the tier takes them all, the whole list none
                let p = Bm25Params {
                    k1,
                    b,
                    lucene_norms,
                    tiers,
                    ..Bm25Params::default()
                };
                let avg = ix.avg_doc_len.max(f32::MIN_POSITIVE);
                // the cached table is this set's: each tier holds its list's
                // df / tiers best postings (more only by ties at the cut)
                let table = ix.tier_table(p, avg);
                let norm = |d: u32| ix.norm(ix.doc_len[d as usize], p, avg);
                let mut at_cut = 0;
                for (&term, t) in &table.tiers {
                    let keep = ix.df(term) as usize / tiers as usize;
                    let (docs, tfs) = tier_postings(ix, &table, t);
                    assert_eq!(docs.len(), t.len);
                    let tier = || {
                        docs.iter()
                            .zip(&tfs)
                            .map(|(&d, &tf)| impact(tf as f32, norm(d), p.k1))
                    };
                    let above = tier().filter(|&x| x > t.cut).count();
                    assert!(above < keep && keep <= t.len, "{tiers}: {term}");
                    assert!(tier().all(|x| x >= t.cut));
                    at_cut += tier().filter(|&x| x == t.cut).count();
                }
                assert!(at_cut > split, "{at_cut} postings at the cut");
            }
            // block-max MaxScore ignores the tiers
            let q = &queries[0];
            let bmm = Bm25Params {
                block_maxscore: true,
                ..Bm25Params::default()
            };
            let (mut wb, mut wt) = (EvalStats::default(), EvalStats::default());
            ix.search_with_stats(q, 10, bmm, None, None, &mut wb);
            ix.search_with_stats(q, 10, Bm25Params { tiers: 8, ..bmm }, None, None, &mut wt);
            assert_eq!(wb, wt);
        }
        // the tiers took candidates out
        assert!(steps_tier < steps_base, "{steps_tier} >= {steps_base}");
        assert!(ties_at_k > 100, "{ties_at_k} ties at the k-th score");
    }

    /// A tier's postings, read from wherever the table keeps them.
    fn tier_postings(ix: &InvertedIndex, table: &TierTable, t: &Tier) -> (Vec<u32>, Vec<u32>) {
        let Some((tp, last_doc)) = &table.packed else {
            return (t.docs.clone(), t.tfs.clone());
        };
        let b = &last_doc[t.first..t.first + t.blocks];
        let mut l = PackedList::new(tp, b, t.first, ix.blocks.size, t.len);
        let (mut docs, mut tfs) = (Vec::new(), Vec::new());
        while l.doc() != u32::MAX {
            docs.push(l.doc());
            tfs.push(l.tf());
            l.advance();
        }
        (docs, tfs)
    }

    #[test]
    fn the_tier_table_is_rebuilt_when_any_key_parameter_changes() {
        // long documents, so Lucene's one-byte norms differ from the exact
        // lengths and switching lucene_norms moves cuts, not only the key
        use rand::{RngExt, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(41);
        let mut b = IndexBuilder::new();
        for d in 0..4500 {
            let len = 40 + rng.random_range(0..400usize);
            let text: Vec<String> = (0..len)
                .map(|_| format!("w{}x", (rng.random::<f64>().powi(4) * 60.0) as usize))
                .collect();
            b.add(&format!("d{d}"), &text.join(" "));
        }
        let ix = b.build();
        let avg = ix.avg_doc_len.max(f32::MIN_POSITIVE);
        let base = Bm25Params {
            tiers: 16,
            ..Bm25Params::default()
        };
        let cuts = |t: &TierTable| {
            let mut c: Vec<(usize, u32)> =
                t.tiers.iter().map(|(&i, x)| (i, x.cut.to_bits())).collect();
            c.sort_unstable();
            c
        };
        let first = ix.tier_table(base, avg);
        assert!(!first.tiers.is_empty());
        // the same parameters: the cached table itself
        assert!(Arc::ptr_eq(&first, &ix.tier_table(base, avg)));
        for p in [
            Bm25Params { k1: 1.2, ..base },
            Bm25Params { b: 0.75, ..base },
            Bm25Params {
                lucene_norms: true,
                ..base
            },
            Bm25Params { tiers: 8, ..base },
        ] {
            ix.tier_table(base, avg);
            let other = ix.tier_table(p, avg);
            assert!(!Arc::ptr_eq(&first, &other), "{p:?}");
            assert_ne!(cuts(&first), cuts(&other), "{p:?}");
            assert_eq!(other.key, ix.tier_table(p, avg).key);
        }
        // and the average length is in the key too
        let other = ix.tier_table(base, avg * 2.0);
        assert_ne!(cuts(&ix.tier_table(base, avg)), cuts(&other));
    }

    #[test]
    fn a_tier_holds_the_postings_at_or_above_its_cut() {
        let (ix, _) = random_index(41, 20000);
        let p = Bm25Params {
            tiers: 16,
            ..Bm25Params::default()
        };
        let avg = ix.avg_doc_len.max(f32::MIN_POSITIVE);
        let table = ix.tier_table(p, avg);
        assert!(!table.tiers.is_empty());
        let mut tied_past_keep = 0;
        for (&term, t) in &table.tiers {
            assert!(ix.df(term) as usize >= TIER_MIN_DF);
            let (docs, tfs) = ix.postings_of(term);
            let mut want = Vec::new();
            let mut above = 0;
            for (&d, &tf) in docs.iter().zip(tfs) {
                let x = impact(tf as f32, ix.norm(ix.doc_len[d as usize], p, avg), p.k1);
                if x >= t.cut {
                    want.push(d);
                }
                if x > t.cut {
                    above += 1;
                }
            }
            assert_eq!(t.docs, want);
            // the cut is the (df / tiers)-th best impact
            let keep = docs.len() / 16;
            assert!(
                above < keep && keep <= want.len(),
                "{above} {keep} {}",
                want.len()
            );
            tied_past_keep += usize::from(want.len() > keep);
        }
        // ties at the cut took some tiers past df / tiers
        assert!(tied_past_keep > 0);
        let short = (0..ix.num_terms()).filter(|&i| (ix.df(i) as usize) < TIER_MIN_DF);
        for i in short {
            assert!(!table.tiers.contains_key(&i));
        }
        let held: usize = table.tiers.values().map(|t| t.len).sum();
        assert!(table.packed.is_none());
        assert_eq!(ix.tier_table_bytes(), held * 8);
        // a packed index packs its tiers: the same postings, read as a PackedList
        let (mut px, _) = random_index(41, 20000);
        px.pack().unwrap();
        let ptable = px.tier_table(p, avg);
        let (_, last_doc) = ptable.packed.as_ref().expect("packed tiers");
        let mut blocks = 0;
        for (&term, t) in &table.tiers {
            let pt = &ptable.tiers[&term];
            assert_eq!((pt.cut.to_bits(), pt.len), (t.cut.to_bits(), t.len));
            assert!(pt.docs.is_empty() && pt.tfs.is_empty());
            assert_eq!(pt.blocks, t.len.div_ceil(px.blocks.size));
            blocks += pt.blocks;
            let b = &last_doc[pt.first..pt.first + pt.blocks];
            assert_eq!(b.last(), t.docs.last());
            assert_eq!(
                tier_postings(&px, &ptable, pt),
                (t.docs.clone(), t.tfs.clone())
            );
        }
        assert_eq!(blocks, last_doc.len());
        let bytes = px.tier_table_bytes();
        assert!(bytes > 0 && bytes < held * 8, "{bytes} vs {}", held * 8);
        assert_eq!(px.tier_table_stats(), ix.tier_table_stats());
    }

    #[test]
    fn prefetch_and_norm_table_change_no_result_or_work() {
        use rand::RngExt;
        let (ix, mut rng) = random_index(31, 5000);
        let queries: Vec<String> = (0..40)
            .map(|_| {
                let n = 1 + rng.random_range(0..9usize);
                (0..n)
                    .map(|_| random_word(&mut rng))
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect();
        let mut deleted = vec![false; ix.num_docs()];
        for d in deleted.iter_mut().step_by(5) {
            *d = true;
        }
        assert_eq!(ix.norm_table_bytes(), 0);
        // Each set after the third differs from the one before it in exactly
        // one of b, k1 and lucene_norms, so a table key that left any one of
        // them out would serve the previous set's norms and fail here.
        for (k1, b, lucene_norms) in [
            (0.9, 0.4, false),
            (1.2, 0.75, true),
            (0.9, 0.4, false),
            (0.9, 0.75, false),
            (1.2, 0.75, false),
            (1.2, 0.75, true),
        ] {
            let ex = Bm25Params {
                k1,
                b,
                lucene_norms,
                ..exhaustive()
            };
            let ms = Bm25Params {
                maxscore: true,
                ..ex
            };
            for q in &queries {
                for k in [1, 10, 100] {
                    for del in [None, Some(deleted.as_slice())] {
                        let mut w0 = EvalStats::default();
                        let want = ix.search_with_stats(q, k, ex, None, del, &mut w0);
                        let mut wm = EvalStats::default();
                        ix.search_with_stats(q, k, ms, None, del, &mut wm);
                        for (prefetch, norm_table) in
                            [(4, false), (0, true), (16, true), (255, true)]
                        {
                            let p = Bm25Params {
                                prefetch,
                                norm_table,
                                ..ms
                            };
                            let mut w = EvalStats::default();
                            let got = ix.search_with_stats(q, k, p, None, del, &mut w);
                            assert_eq!(want.len(), got.len());
                            for (x, y) in want.iter().zip(&got) {
                                assert_eq!(
                                    (x.doc, x.score.to_bits()),
                                    (y.doc, y.score.to_bits()),
                                    "{q}"
                                );
                            }
                            // the same evaluation, step for step
                            assert_eq!(w, wm, "{q} k {k} prefetch {prefetch} table {norm_table}");
                        }
                    }
                }
            }
            // one table, for the parameters used last
            assert_eq!(ix.norm_table_bytes(), ix.num_docs() * 4);
        }
        // collection statistics change the average length: a new table, same results
        let stats = CollectionStats {
            num_docs: ix.num_docs() as u64 * 3,
            total_len: ix.doc_len.iter().map(|&l| l as u64).sum::<u64>() * 4,
            df: HashMap::new(),
        };
        let ms = Bm25Params::default();
        let nt = Bm25Params {
            norm_table: true,
            prefetch: 8,
            ..ms
        };
        for q in &queries {
            let terms: Vec<(&str, f32)> = q.split(' ').map(|t| (t, 1.0)).collect();
            // Cache the table for these parameters on the index's own average
            // first, so only the average differs when the statistics come in:
            // a key without it would reuse this table and fail below.
            assert_eq!(
                ix.search_weighted(&terms, 10, ms, None, None),
                ix.search_weighted(&terms, 10, nt, None, None)
            );
            assert_eq!(
                ix.search_weighted(&terms, 10, ms, Some(&stats), None),
                ix.search_weighted(&terms, 10, nt, Some(&stats), None)
            );
        }
    }

    #[test]
    fn blocks_cover_every_posting() {
        let (ix, _) = random_index(3, 2000);
        let bl = &ix.blocks;
        assert_eq!(bl.offsets.len(), ix.dict.len() + 1);
        for t in 0..ix.dict.len() {
            let (docs, tfs) = ix.postings_of(t);
            let (s, e) = (bl.offsets[t] as usize, bl.offsets[t + 1] as usize);
            assert_eq!(e - s, docs.len().div_ceil(BLOCK));
            for (j, chunk) in docs.chunks(BLOCK).enumerate() {
                let tchunk = &tfs[j * BLOCK..j * BLOCK + chunk.len()];
                assert_eq!(bl.last_doc[s + j], *chunk.last().unwrap());
                assert_eq!(bl.max_tf[s + j], *tchunk.iter().max().unwrap());
                let min_len = chunk.iter().map(|&d| ix.doc_len[d as usize]).min().unwrap();
                assert_eq!(bl.min_len[s + j], min_len);
            }
        }
    }
}
