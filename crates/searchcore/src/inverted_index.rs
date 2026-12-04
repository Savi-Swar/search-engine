//! An inverted index with BM25 scoring.
//!
//! Layout: a sorted term dictionary, one posting list per term holding
//! `(doc_id, tf)` pairs in increasing `doc_id`, per-document lengths, and
//! an external-id table. Build is single-pass with an in-memory map; query
//! evaluation is document-at-a-time over the matching posting lists with a
//! bounded min-heap for the top-k.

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
}

impl Default for Bm25Params {
    /// Pyserini / Anserini defaults, which are what the BEIR reference numbers use.
    fn default() -> Self {
        Bm25Params {
            k1: 0.9,
            b: 0.4,
            lucene_norms: false,
        }
    }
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
        let i = self.dict.binary_search_by(|t| t.as_str().cmp(term)).ok()?;
        let (s, e) = (self.offsets[i] as usize, self.offsets[i + 1] as usize);
        Some((&self.docs[s..e], &self.tfs[s..e]))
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
        self.search_weighted(&terms, k, params, stats, deleted)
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
        if k == 0 {
            return Vec::new();
        }
        let (n, avg) = match stats {
            Some(s) if s.num_docs > 0 => (s.num_docs, s.total_len as f32 / s.num_docs as f32),
            _ => (self.num_docs() as u64, self.avg_doc_len),
        };
        let counts = terms.iter().filter(|(_, w)| *w > 0.0);
        struct Cursor<'a> {
            docs: &'a [u32],
            tfs: &'a [u32],
            pos: usize,
            w: f32,
        }
        let mut cursors: Vec<Cursor> = counts
            .filter_map(|(t, c)| {
                self.postings(t).map(|(docs, tfs)| {
                    let df = stats
                        .and_then(|s| s.df.get(*t).copied())
                        .unwrap_or(docs.len() as u64);
                    Cursor {
                        docs,
                        tfs,
                        pos: 0,
                        w: c * Self::idf(n, df),
                    }
                })
            })
            .collect();
        if cursors.is_empty() {
            return Vec::new();
        }
        let k1 = params.k1;
        let b = params.b;
        let avg = avg.max(f32::MIN_POSITIVE);
        let mut heap: BinaryHeap<HeapItem> = BinaryHeap::with_capacity(k + 1);
        loop {
            // Next candidate = min current doc over cursors.
            let mut cand = u32::MAX;
            for c in &cursors {
                if c.pos < c.docs.len() {
                    cand = cand.min(c.docs[c.pos]);
                }
            }
            if cand == u32::MAX {
                break;
            }
            if deleted.is_some_and(|d| d[cand as usize]) {
                for c in cursors.iter_mut() {
                    if c.pos < c.docs.len() && c.docs[c.pos] == cand {
                        c.pos += 1;
                    }
                }
                continue;
            }
            let raw = self.doc_len[cand as usize];
            let dl = if params.lucene_norms {
                lucene_length(raw)
            } else {
                raw
            } as f32;
            let norm = k1 * (1.0 - b + b * dl / avg);
            let mut score = 0.0f32;
            for c in cursors.iter_mut() {
                if c.pos < c.docs.len() && c.docs[c.pos] == cand {
                    let tf = c.tfs[c.pos] as f32;
                    score += c.w * tf * (k1 + 1.0) / (tf + norm);
                    c.pos += 1;
                }
            }
            if heap.len() < k {
                heap.push(HeapItem(score, cand));
            } else if let Some(top) = heap.peek()
                && (score > top.0 || (score == top.0 && cand < top.1))
            {
                heap.pop();
                heap.push(HeapItem(score, cand));
            }
        }
        let mut out: Vec<Hit> = heap
            .into_iter()
            .map(|HeapItem(s, d)| Hit { doc: d, score: s })
            .collect();
        out.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.doc.cmp(&b.doc)));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
