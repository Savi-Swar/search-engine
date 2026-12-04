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
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::path::Path;

const MAGIC: &[u8; 4] = b"SEII";
const VERSION: u32 = 1;

#[derive(Clone, Copy, Debug)]
pub struct Bm25Params {
    pub k1: f32,
    pub b: f32,
    /// Quantise document lengths the way Lucene stores norms (one byte,
    /// `SmallFloat.intToByte4`: exact below 40, 4 significant bits above).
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
}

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
        }
    }
}

/// Postings per block for block-max WAND, by default
/// (`InvertedIndex::set_block_size` changes it).
pub const BLOCK: usize = 128;

/// Per-block metadata, computed from the postings (not stored in the file).
/// Term `i`'s blocks are `offsets[i]..offsets[i + 1]` in the other vectors.
#[derive(Default)]
struct Blocks {
    /// postings per block
    size: usize,
    offsets: Vec<u64>,
    last_doc: Vec<u32>,
    max_tf: Vec<u32>,
    min_len: Vec<u32>,
}

fn compute_blocks(
    offsets: &[u64],
    docs: &[u32],
    tfs: &[u32],
    doc_len: &[u32],
    size: usize,
) -> Blocks {
    let mut b = Blocks {
        size,
        offsets: Vec::with_capacity(offsets.len()),
        ..Blocks::default()
    };
    b.offsets.push(0);
    for w in offsets.windows(2) {
        let (start, end) = (w[0] as usize, w[1] as usize);
        let mut i = start;
        while i < end {
            let j = (i + size).min(end);
            b.last_doc.push(docs[j - 1]);
            b.max_tf.push(tfs[i..j].iter().copied().max().unwrap_or(0));
            b.min_len.push(
                docs[i..j]
                    .iter()
                    .map(|&d| doc_len[d as usize])
                    .min()
                    .unwrap_or(0),
            );
            i = j;
        }
        b.offsets.push(b.last_doc.len() as u64);
    }
    b
}

/// First index `i` with `xs[i] >= target` in a sorted slice, searched
/// exponentially from the front: O(log distance) rather than O(log len), which
/// is what block-max WAND's many short cursor moves need.
#[inline]
fn gallop(xs: &[u32], target: u32) -> usize {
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
pub fn lucene_length(len: u32) -> u32 {
    const FREE: u32 = 40;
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
        let ext_index = index_ext_ids(&self.ext_ids);
        let blocks = compute_blocks(&offsets, &docs, &tfs, &self.doc_len, BLOCK);
        InvertedIndex {
            analyzer: self.analyzer,
            dict,
            offsets,
            docs,
            tfs,
            doc_len: self.doc_len,
            avg_doc_len: avg as f32,
            ext_ids: self.ext_ids,
            ext_index,
            blocks,
        }
    }
}

pub struct InvertedIndex {
    analyzer: Analyzer,
    dict: Vec<String>,
    /// offsets[i]..offsets[i+1] is the posting range for dict[i]
    offsets: Vec<u64>,
    docs: Vec<u32>,
    tfs: Vec<u32>,
    doc_len: Vec<u32>,
    avg_doc_len: f32,
    ext_ids: Vec<String>,
    /// external id -> internal doc id, built on construction (not stored)
    ext_index: HashMap<String, u32>,
    /// block-max metadata, built on construction (not stored)
    blocks: Blocks,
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
    pub block_checks: u64,
    pub block_skips: u64,
    /// cursor seeks (binary searches in a posting list) and postings they passed
    pub seeks: u64,
    pub postings_skipped: u64,
    /// documents pushed into the top-k heap
    pub heap_pushes: u64,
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
        self.seeks += o.seeks;
        self.postings_skipped += o.postings_skipped;
        self.heap_pushes += o.heap_pushes;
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

fn index_ext_ids(ids: &[String]) -> HashMap<String, u32> {
    ids.iter()
        .enumerate()
        .map(|(i, s)| (s.clone(), i as u32))
        .collect()
}

impl InvertedIndex {
    /// Write the index to one file.
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let mut w = BufWriter::new(File::create(path)?);
        w.write_all(MAGIC)?;
        write_u32(&mut w, VERSION)?;
        write_f32(&mut w, self.avg_doc_len)?;
        write_u64(&mut w, self.dict.len() as u64)?;
        for t in &self.dict {
            write_str(&mut w, t)?;
        }
        write_u64s(&mut w, &self.offsets)?;
        write_u32s(&mut w, &self.docs)?;
        write_u32s(&mut w, &self.tfs)?;
        write_u32s(&mut w, &self.doc_len)?;
        write_u64(&mut w, self.ext_ids.len() as u64)?;
        for id in &self.ext_ids {
            write_str(&mut w, id)?;
        }
        w.flush()
    }

    pub fn load(path: &Path) -> std::io::Result<InvertedIndex> {
        let mut r = BufReader::with_capacity(1 << 20, File::open(path)?);
        check_magic(&mut r, MAGIC, VERSION)?;
        let avg_doc_len = read_f32(&mut r)?;
        let n = read_u64(&mut r)? as usize;
        let mut dict = Vec::with_capacity(n);
        for _ in 0..n {
            dict.push(read_str(&mut r)?);
        }
        let offsets = read_u64s(&mut r)?;
        let docs = read_u32s(&mut r)?;
        let tfs = read_u32s(&mut r)?;
        let doc_len = read_u32s(&mut r)?;
        let m = read_u64(&mut r)? as usize;
        let mut ext_ids = Vec::with_capacity(m);
        for _ in 0..m {
            ext_ids.push(read_str(&mut r)?);
        }
        if offsets.len() != dict.len() + 1 || docs.len() != tfs.len() || doc_len.len() != m {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "inconsistent index file",
            ));
        }
        let ext_index = index_ext_ids(&ext_ids);
        let blocks = compute_blocks(&offsets, &docs, &tfs, &doc_len, BLOCK);
        Ok(InvertedIndex {
            analyzer: Analyzer::new(),
            dict,
            offsets,
            docs,
            tfs,
            doc_len,
            avg_doc_len,
            ext_ids,
            ext_index,
            blocks,
        })
    }

    pub fn num_docs(&self) -> usize {
        self.doc_len.len()
    }

    pub fn num_terms(&self) -> usize {
        self.dict.len()
    }

    pub fn ext_id(&self, doc: u32) -> &str {
        &self.ext_ids[doc as usize]
    }

    /// Internal doc id of an external id, if present.
    pub fn find(&self, ext_id: &str) -> Option<u32> {
        self.ext_index.get(ext_id).copied()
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
            let df = self.postings(&t).map_or(0, |(d, _)| d.len() as u64);
            seen.push((t, df));
        }
        seen
    }

    fn postings(&self, term: &str) -> Option<(&[u32], &[u32])> {
        self.term_id(term).map(|i| self.postings_of(i))
    }

    fn term_id(&self, term: &str) -> Option<usize> {
        self.dict.binary_search_by(|t| t.as_str().cmp(term)).ok()
    }

    fn postings_of(&self, i: usize) -> (&[u32], &[u32]) {
        let (s, e) = (self.offsets[i] as usize, self.offsets[i + 1] as usize);
        (&self.docs[s..e], &self.tfs[s..e])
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

    /// Postings per block of the block-max metadata.
    pub fn block_size(&self) -> usize {
        self.blocks.size
    }

    /// Recompute the block-max metadata with `size` postings per block.
    /// Results do not change, only how much block-max WAND can skip.
    pub fn set_block_size(&mut self, size: usize) {
        assert!(size > 0, "block size must be positive");
        self.blocks = compute_blocks(&self.offsets, &self.docs, &self.tfs, &self.doc_len, size);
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
        let counts = terms.iter().filter(|(_, w)| *w > 0.0);
        let mut cursors: Vec<Cursor> = counts
            .filter_map(|(t, c)| {
                self.term_id(t).map(|id| {
                    let (docs, tfs) = self.postings_of(id);
                    let df = stats
                        .and_then(|s| s.df.get(*t).copied())
                        .unwrap_or(docs.len() as u64);
                    Cursor {
                        docs,
                        tfs,
                        pos: 0,
                        w: c * Self::idf(n, df),
                        term: id,
                        rank: 0,
                    }
                })
            })
            .collect();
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
        work.terms += cursors.len() as u64;
        work.postings_total += cursors.iter().map(|c| c.docs.len() as u64).sum::<u64>();
        let avg = avg.max(f32::MIN_POSITIVE);
        let heap = if params.maxscore {
            self.maxscore(&mut cursors, k, params, avg, deleted, work)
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
    fn score_and_advance(
        &self,
        cursors: &mut [Cursor],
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
            if c.pos < c.docs.len() && c.docs[c.pos] == doc {
                let tf = c.tfs[c.pos] as f32;
                parts.push((c.rank, c.w * tf * (k1 + 1.0) / (tf + norm)));
                c.pos += 1;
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

    fn exhaustive(
        &self,
        cursors: &mut [Cursor],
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
                if c.pos < c.docs.len() {
                    cand = cand.min(c.docs[c.pos]);
                }
            }
            if cand == u32::MAX {
                break;
            }
            work.steps += 1;
            if deleted.is_some_and(|d| d[cand as usize]) {
                for c in cursors.iter_mut() {
                    if c.pos < c.docs.len() && c.docs[c.pos] == cand {
                        c.pos += 1;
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
    fn list_bounds(&self, cursors: &[Cursor], params: Bm25Params, avg: f32) -> Vec<f32> {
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
    fn maxscore(
        &self,
        cursors: &mut [Cursor],
        k: usize,
        params: Bm25Params,
        avg: f32,
        deleted: Option<&[bool]>,
        work: &mut EvalStats,
    ) -> BinaryHeap<HeapItem> {
        let mut heap: BinaryHeap<HeapItem> = BinaryHeap::with_capacity(k + 1);
        let mut parts: Vec<(usize, f32)> = Vec::with_capacity(cursors.len());
        let ub = self.list_bounds(cursors, params, avg);
        let n = cursors.len();
        let mut ord: Vec<usize> = (0..n).collect();
        ord.sort_by(|&a, &b| ub[a].total_cmp(&ub[b]).then(a.cmp(&b)));
        // prefix[i]: sum of the i smallest list bounds
        let mut prefix = vec![0.0f32; n + 1];
        for (i, &c) in ord.iter().enumerate() {
            prefix[i + 1] = prefix[i] + ub[c];
        }
        let can_beat = |bound: f32, theta: f32| bound * (1.0 + 1e-5) + 1e-6 > theta;
        let at = |c: &Cursor| c.docs.get(c.pos).copied().unwrap_or(u32::MAX);
        let k1 = params.k1;
        let mut theta = f32::NEG_INFINITY;
        // ord[..ne] are the non-essential lists
        let mut ne = 0;
        loop {
            let mut d = u32::MAX;
            for &i in &ord[ne..] {
                work.pivot_scan += 1;
                d = d.min(at(&cursors[i]));
            }
            if d == u32::MAX {
                break;
            }
            work.steps += 1;
            if deleted.is_some_and(|del| del[d as usize]) {
                for &i in &ord[ne..] {
                    if at(&cursors[i]) == d {
                        cursors[i].pos += 1;
                    }
                }
                continue;
            }
            let norm = self.norm(self.doc_len[d as usize], params, avg);
            parts.clear();
            let mut partial = 0.0f32;
            for &i in &ord[ne..] {
                let c = &mut cursors[i];
                if at(c) == d {
                    let tf = c.tfs[c.pos] as f32;
                    let contrib = c.w * tf * (k1 + 1.0) / (tf + norm);
                    parts.push((c.rank, contrib));
                    partial += contrib;
                    c.pos += 1;
                }
            }
            let mut alive = true;
            for j in (0..ne).rev() {
                if !can_beat(partial + prefix[j + 1], theta) {
                    alive = false;
                    work.block_skips += 1;
                    break;
                }
                let c = &mut cursors[ord[j]];
                if at(c) < d {
                    work.seeks += 1;
                    work.postings_skipped += c.seek(d);
                }
                if at(c) == d {
                    let tf = c.tfs[c.pos] as f32;
                    let contrib = c.w * tf * (k1 + 1.0) / (tf + norm);
                    parts.push((c.rank, contrib));
                    partial += contrib;
                    c.pos += 1;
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
                theta = heap.peek().map_or(f32::NEG_INFINITY, |t| t.0);
                while ne < n && !can_beat(prefix[ne + 1], theta) {
                    ne += 1;
                }
            }
        }
        heap
    }

    /// Block-max WAND. Documents are evaluated in increasing doc-id order, as
    /// in `exhaustive`, and every document whose score could enter the top-k
    /// is evaluated, so the heap ends up identical.
    fn block_max_wand(
        &self,
        cursors: &mut [Cursor],
        k: usize,
        params: Bm25Params,
        avg: f32,
        deleted: Option<&[bool]>,
        work: &mut EvalStats,
    ) -> BinaryHeap<HeapItem> {
        let mut heap: BinaryHeap<HeapItem> = BinaryHeap::with_capacity(k + 1);
        let mut parts: Vec<(usize, f32)> = Vec::with_capacity(cursors.len());
        let nb = |c: &Cursor| {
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
        let at = |c: &Cursor| c.docs.get(c.pos).copied().unwrap_or(u32::MAX);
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
                let from = s + c.pos / self.blocks.size;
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
                                c.pos += 1;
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

struct Cursor<'a> {
    docs: &'a [u32],
    tfs: &'a [u32],
    pos: usize,
    w: f32,
    /// term id, for the block metadata
    term: usize,
    /// position in dictionary order: term scores are summed in this order, so
    /// the float sum is the same whatever order a strategy keeps its cursors in
    rank: usize,
}

impl Cursor<'_> {
    /// Move to the first posting with doc id >= `target`; returns how many
    /// postings it passed.
    fn seek(&mut self, target: u32) -> u64 {
        let moved = gallop(&self.docs[self.pos..], target);
        self.pos += moved;
        moved as u64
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

    #[test]
    fn lucene_length_quantisation_matches_smallfloat() {
        // exact below 40, then 4 significant bits (rounded down)
        for l in 0..40 {
            assert_eq!(lucene_length(l), l);
        }
        assert_eq!(lucene_length(40), 40);
        assert_eq!(lucene_length(55), 55); // 15 -> 4 bits exact
        assert_eq!(lucene_length(57), 56); // 17 = 10001b -> 10000b = 16
        assert_eq!(lucene_length(100), 100); // 60 = 111100b keeps 4 significant bits
        assert_eq!(lucene_length(101), 100); // 61 = 111101b -> 111100b = 60
        assert_eq!(lucene_length(110), 104); // 70 = 1000110b -> 1000000b = 64
        assert_eq!(lucene_length(300), 296); // 260 -> 256
        assert_eq!(lucene_length(1000), 1000); // 960 = 1111000000b -> 960
        assert_eq!(lucene_length(1023), 1000);
        assert!(lucene_length(10_000) <= 10_000);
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
            for size in [1, 3, 17, 128, 1000, 100_000] {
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
                            };
                            let bmw = Bm25Params {
                                block_max: true,
                                ..p
                            };
                            let ms = Bm25Params {
                                maxscore: true,
                                ..p
                            };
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
