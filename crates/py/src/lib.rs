//! Python bindings for the Rust search core: inverted index + BM25, HNSW.

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::prelude::*;

use searchcore::hnsw::{Hnsw as RsHnsw, HnswParams, Metric, Storage};
use searchcore::inverted_index::{
    Bm25Params, BpParams, CollectionStats, EvalStats, IndexBuilder, InvertedIndex as RsIndex,
    thread_cpu_ns,
};
use searchcore::query::{Autocomplete as RsAutocomplete, Speller as RsSpeller};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Arc, RwLock};

/// Tombstones, one per internal doc id; empty until the first delete.
///
/// A search releases the GIL while it runs, holding a shared borrow of the
/// index object, so a delete from another thread must not need `&mut self`
/// (pyo3 would refuse it with "Already borrowed"). A search takes a snapshot
/// of the bitmap (an `Arc` clone) before it releases the GIL; a delete writes
/// through `Arc::make_mut`, which copies the bitmap only while a running
/// search still holds the old one. Each search sees the deletes made before
/// it started.
#[derive(Default)]
struct Tombstones {
    deleted: Arc<Vec<bool>>,
    count: usize,
}

// One per index object, so the size difference between variants costs nothing.
#[allow(clippy::large_enum_variant)]
enum IndexState {
    Building(IndexBuilder),
    Built(RsIndex),
}

/// Inverted index with BM25 ranking. `add` documents, `build`, then `search`.
#[pyclass(name = "InvertedIndex")]
struct PyInvertedIndex {
    state: Option<IndexState>,
    k1: f32,
    b: f32,
    // The scoring switches are atomics so their setters take `&self`: a
    // search holds a shared borrow while the GIL is released, and copies the
    // switches (`params`) before it does, so flipping one from another
    // thread affects the next search, not the running one.
    lucene_norms: AtomicBool,
    /// block-max WAND instead of exhaustive scoring (same results)
    block_max: AtomicBool,
    /// MaxScore (the default; same results); wins over block_max. With both
    /// off every posting is scored.
    maxscore: AtomicBool,
    /// with maxscore: skip candidate ranges on block bounds (same results)
    block_maxscore: AtomicBool,
    /// with maxscore: postings ahead to prefetch document lengths (0 = off)
    prefetch: std::sync::atomic::AtomicU8,
    /// with maxscore: per-document norm table instead of computing each norm
    norm_table: AtomicBool,
    /// with maxscore: find the next candidate in the scoring pass
    fused_pivot: AtomicBool,
    /// with maxscore: split long lists into a high tier of 1/tiers (0 = off)
    tiers: std::sync::atomic::AtomicU32,
    /// with maxscore: run a long query as this many doc-id ranges at once
    /// (0 or 1 = off), cut by postings (range_mass) or by doc ids, for
    /// queries holding at least range_min postings a document (f32 bits)
    ranges: std::sync::atomic::AtomicU8,
    range_mass: AtomicBool,
    range_min: std::sync::atomic::AtomicU32,
    tombstones: RwLock<Tombstones>,
}

/// `(num_docs, total_len, {term: df})` as passed from Python.
type PyStats = (u64, u64, HashMap<String, u64>);

fn to_stats(s: Option<PyStats>) -> Option<CollectionStats> {
    s.map(|(num_docs, total_len, df)| CollectionStats {
        num_docs,
        total_len,
        df,
    })
}

impl PyInvertedIndex {
    fn built(&self) -> PyResult<&RsIndex> {
        match self.state.as_ref() {
            Some(IndexState::Built(i)) => Ok(i),
            _ => Err(PyValueError::new_err("call build() first")),
        }
    }

    fn params(&self) -> Bm25Params {
        Bm25Params {
            k1: self.k1,
            b: self.b,
            lucene_norms: self.lucene_norms.load(AtomicOrdering::Relaxed),
            block_max: self.block_max.load(AtomicOrdering::Relaxed),
            maxscore: self.maxscore.load(AtomicOrdering::Relaxed),
            block_maxscore: self.block_maxscore.load(AtomicOrdering::Relaxed),
            prefetch: self.prefetch.load(AtomicOrdering::Relaxed),
            norm_table: self.norm_table.load(AtomicOrdering::Relaxed),
            fused_pivot: self.fused_pivot.load(AtomicOrdering::Relaxed),
            tiers: self.tiers.load(AtomicOrdering::Relaxed),
            ranges: self.ranges.load(AtomicOrdering::Relaxed),
            range_mass: self.range_mass.load(AtomicOrdering::Relaxed),
            range_min: f32::from_bits(self.range_min.load(AtomicOrdering::Relaxed)),
            floor: f32::NEG_INFINITY,
        }
    }

    /// `pack()` or `unpack()`: the postings are replaced in place, which a
    /// running search reads, so this needs the index to itself.
    fn repack(slf: &Bound<'_, Self>, pack: bool) -> PyResult<()> {
        let mut this = slf.try_borrow_mut().map_err(|_| {
            PyRuntimeError::new_err(
                "cannot pack or unpack while a search is running on this index; \
                 do it before the index is shared",
            )
        })?;
        match this.state.as_mut() {
            Some(IndexState::Built(i)) if pack => {
                i.pack().map_err(|e| PyValueError::new_err(e.to_string()))
            }
            Some(IndexState::Built(i)) => {
                i.unpack();
                Ok(())
            }
            _ => Err(PyValueError::new_err("call build() first")),
        }
    }

    /// A built index with the default switches.
    fn from_built(idx: RsIndex, k1: f32, b: f32) -> Self {
        PyInvertedIndex {
            state: Some(IndexState::Built(idx)),
            k1,
            b,
            lucene_norms: AtomicBool::new(false),
            block_max: AtomicBool::new(false),
            maxscore: AtomicBool::new(true),
            block_maxscore: AtomicBool::new(false),
            prefetch: std::sync::atomic::AtomicU8::new(0),
            norm_table: AtomicBool::new(false),
            fused_pivot: AtomicBool::new(false),
            tiers: std::sync::atomic::AtomicU32::new(0),
            ranges: std::sync::atomic::AtomicU8::new(0),
            range_mass: AtomicBool::new(false),
            range_min: std::sync::atomic::AtomicU32::new(0),
            tombstones: RwLock::default(),
        }
    }

    fn tomb(&self) -> std::sync::RwLockReadGuard<'_, Tombstones> {
        // A panic while holding the lock cannot leave a half-written bitmap
        // (one bool and one counter), so a poisoned lock is still usable.
        self.tombstones.read().unwrap_or_else(|e| e.into_inner())
    }

    /// The deletes so far, for one search: None while nothing is deleted.
    fn snapshot(&self) -> Option<Arc<Vec<bool>>> {
        let t = self.tomb();
        (t.count > 0).then(|| Arc::clone(&t.deleted))
    }
}

#[pymethods]
impl PyInvertedIndex {
    #[new]
    #[pyo3(signature = (k1 = 0.9, b = 0.4, lucene_norms = false))]
    fn new(k1: f32, b: f32, lucene_norms: bool) -> Self {
        PyInvertedIndex {
            state: Some(IndexState::Building(IndexBuilder::new())),
            k1,
            b,
            lucene_norms: AtomicBool::new(lucene_norms),
            block_max: AtomicBool::new(false),
            maxscore: AtomicBool::new(true),
            block_maxscore: AtomicBool::new(false),
            prefetch: std::sync::atomic::AtomicU8::new(0),
            norm_table: AtomicBool::new(false),
            fused_pivot: AtomicBool::new(false),
            tiers: std::sync::atomic::AtomicU32::new(0),
            ranges: std::sync::atomic::AtomicU8::new(0),
            range_mass: AtomicBool::new(false),
            range_min: std::sync::atomic::AtomicU32::new(0),
            tombstones: RwLock::default(),
        }
    }

    /// Switch Lucene-style one-byte length norms on or off (no rebuild needed).
    #[setter]
    fn set_lucene_norms(&self, on: bool) {
        self.lucene_norms.store(on, AtomicOrdering::Relaxed);
    }

    #[getter]
    fn get_lucene_norms(&self) -> bool {
        self.lucene_norms.load(AtomicOrdering::Relaxed)
    }

    /// Use block-max WAND (same top-k and scores, fewer documents scored).
    #[setter]
    fn set_block_max(&self, on: bool) {
        self.block_max.store(on, AtomicOrdering::Relaxed);
    }

    #[getter]
    fn get_block_max(&self) -> bool {
        self.block_max.load(AtomicOrdering::Relaxed)
    }

    /// MaxScore, on by default (same top-k and scores as exhaustive scoring);
    /// takes precedence over block_max. Turn both off for exhaustive scoring.
    #[setter]
    fn set_maxscore(&self, on: bool) {
        self.maxscore.store(on, AtomicOrdering::Relaxed);
    }

    #[getter]
    fn get_maxscore(&self) -> bool {
        self.maxscore.load(AtomicOrdering::Relaxed)
    }

    /// Block-max MaxScore: with maxscore on, skip ranges of candidates on the
    /// essential lists' block bounds (same top-k and scores). Off by default.
    #[setter]
    fn set_block_maxscore(&self, on: bool) {
        self.block_maxscore.store(on, AtomicOrdering::Relaxed);
    }

    #[getter]
    fn get_block_maxscore(&self) -> bool {
        self.block_maxscore.load(AtomicOrdering::Relaxed)
    }

    /// With maxscore: prefetch the length (or cached norm) of the document
    /// each essential list offers this many postings ahead; 0 is off. Same
    /// results.
    #[setter]
    fn set_prefetch(&self, ahead: u8) {
        self.prefetch.store(ahead, AtomicOrdering::Relaxed);
    }

    #[getter]
    fn get_prefetch(&self) -> u8 {
        self.prefetch.load(AtomicOrdering::Relaxed)
    }

    /// With maxscore: read norms from a per-document table (4 bytes per
    /// document, built on first use) instead of computing each. Same results.
    #[setter]
    fn set_norm_table(&self, on: bool) {
        self.norm_table.store(on, AtomicOrdering::Relaxed);
    }

    #[getter]
    fn get_norm_table(&self) -> bool {
        self.norm_table.load(AtomicOrdering::Relaxed)
    }

    /// With maxscore (not block_maxscore): find the next candidate in the same
    /// pass over the essential lists that scores the current one. Same results
    /// and work counters, but `pivot_scan` (which also counts the passes
    /// dropped when the essential set shrinks).
    #[setter]
    fn set_fused_pivot(&self, on: bool) {
        self.fused_pivot.store(on, AtomicOrdering::Relaxed);
    }

    #[getter]
    fn get_fused_pivot(&self) -> bool {
        self.fused_pivot.load(AtomicOrdering::Relaxed)
    }

    /// With maxscore (not block_maxscore), 0 is off: every list of at least
    /// 4,096 postings gets a high tier of its best 1/tiers postings by term
    /// score, built on first use. Same results and scores; fewer candidates.
    #[setter]
    fn set_tiers(&self, n: u32) {
        self.tiers.store(n, AtomicOrdering::Relaxed);
    }

    #[getter]
    fn get_tiers(&self) -> u32 {
        self.tiers.load(AtomicOrdering::Relaxed)
    }

    /// With maxscore (not block_maxscore, not tiers), 0 or 1 is off: run a
    /// long query as this many consecutive doc-id ranges at once, one thread
    /// each, sharing their k-th scores. Same results and scores.
    #[setter]
    fn set_ranges(&self, n: u8) {
        self.ranges.store(n, AtomicOrdering::Relaxed);
    }

    #[getter]
    fn get_ranges(&self) -> u8 {
        self.ranges.load(AtomicOrdering::Relaxed)
    }

    /// With ranges: cut where the query's postings split evenly (True) or
    /// into equal doc-id spans (False, the default).
    #[setter]
    fn set_range_mass(&self, on: bool) {
        self.range_mass.store(on, AtomicOrdering::Relaxed);
    }

    #[getter]
    fn get_range_mass(&self) -> bool {
        self.range_mass.load(AtomicOrdering::Relaxed)
    }

    /// With ranges: split only queries whose lists hold at least this many
    /// postings per document of the collection (0 splits every query).
    #[setter]
    fn set_range_min(&self, x: f32) -> PyResult<()> {
        if !(x >= 0.0 && x.is_finite()) {
            return Err(PyValueError::new_err(
                "range_min must be a finite number >= 0",
            ));
        }
        self.range_min.store(x.to_bits(), AtomicOrdering::Relaxed);
        Ok(())
    }

    #[getter]
    fn get_range_min(&self) -> f32 {
        f32::from_bits(self.range_min.load(AtomicOrdering::Relaxed))
    }

    fn add(&mut self, doc_id: &str, text: &str) -> PyResult<()> {
        match self.state.as_mut() {
            Some(IndexState::Building(b)) => {
                b.add(doc_id, text);
                Ok(())
            }
            _ => Err(PyValueError::new_err("index already built")),
        }
    }

    fn build(&mut self) -> PyResult<()> {
        match self.state.take() {
            Some(IndexState::Building(b)) => {
                self.state = Some(IndexState::Built(b.build()));
                Ok(())
            }
            other => {
                self.state = other;
                Err(PyValueError::new_err("index already built"))
            }
        }
    }

    /// A built index over `ids[i]`, `texts[i]`, in that order: the index
    /// `add` for each pair and then `build` give, made with the GIL released
    /// (only copying the two lists out of Python holds it), so other Python
    /// threads, such as searches of a live index, run while it builds.
    #[staticmethod]
    #[pyo3(signature = (ids, texts, k1 = 0.9, b = 0.4, lucene_norms = false))]
    fn from_docs(
        py: Python<'_>,
        ids: Vec<String>,
        texts: Vec<String>,
        k1: f32,
        b: f32,
        lucene_norms: bool,
    ) -> PyResult<Self> {
        if ids.len() != texts.len() {
            return Err(PyValueError::new_err(format!(
                "from_docs: {} ids but {} texts",
                ids.len(),
                texts.len()
            )));
        }
        let idx = py.detach(move || {
            let mut builder = IndexBuilder::new();
            for (id, text) in ids.iter().zip(&texts) {
                builder.add(id, text);
            }
            builder.build()
        });
        let out = Self::from_built(idx, k1, b);
        out.lucene_norms
            .store(lucene_norms, AtomicOrdering::Relaxed);
        Ok(out)
    }

    #[getter]
    fn num_docs(&self) -> PyResult<usize> {
        Ok(self.built()?.num_docs())
    }

    #[getter]
    fn num_terms(&self) -> PyResult<usize> {
        Ok(self.built()?.num_terms())
    }

    /// Write the built index to `path`. `packed=True` writes format version
    /// 3 (the postings delta-encoded and bit-packed, about a fifth of their
    /// raw size), `packed=False` version 2 (8 bytes a posting); left out, the
    /// file has the format the index is held in (`is_packed`). The index
    /// itself does not change.
    #[pyo3(signature = (path, packed = None))]
    fn save(&self, py: Python<'_>, path: &str, packed: Option<bool>) -> PyResult<()> {
        let idx = self.built()?;
        let packed = packed.unwrap_or(idx.is_packed());
        py.detach(|| idx.save_as(std::path::Path::new(path), packed))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// The built index as the bytes `save` writes to a file.
    #[pyo3(signature = (packed = None))]
    fn to_bytes<'py>(
        &self,
        py: Python<'py>,
        packed: Option<bool>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let idx = self.built()?;
        let packed = packed.unwrap_or(idx.is_packed());
        // Serialised without the GIL, as `save` writes its file: an rkv
        // store calls this for every segment a refresh or merge writes.
        let out = py
            .detach(|| {
                let mut out = Vec::new();
                idx.save_to_as(&mut out, packed).map(|()| out)
            })
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyBytes::new(py, &out))
    }

    /// Whether the postings are held bit-packed: true after `pack()` or
    /// after loading a version-3 file.
    #[getter]
    fn is_packed(&self) -> PyResult<bool> {
        Ok(self.built()?.is_packed())
    }

    /// Bit-pack the postings in place: the same hits and work counters, a
    /// fifth of the memory for postings. Refused while a search is running.
    fn pack(slf: &Bound<'_, Self>) -> PyResult<()> {
        Self::repack(slf, true)
    }

    /// Unpack the postings in place onto the heap (8 bytes each); the
    /// reverse of `pack()`. Refused while a search is running.
    fn unpack(slf: &Bound<'_, Self>) -> PyResult<()> {
        Self::repack(slf, false)
    }

    /// Load an index from the bytes `to_bytes` (or `save`) wrote.
    #[staticmethod]
    #[pyo3(signature = (data, k1 = 0.9, b = 0.4, lucene_norms = false))]
    fn from_bytes(data: &[u8], k1: f32, b: f32, lucene_norms: bool) -> PyResult<Self> {
        let idx = RsIndex::from_bytes(data).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyInvertedIndex {
            state: Some(IndexState::Built(idx)),
            k1,
            b,
            lucene_norms: AtomicBool::new(lucene_norms),
            block_max: AtomicBool::new(false),
            maxscore: AtomicBool::new(true),
            block_maxscore: AtomicBool::new(false),
            prefetch: std::sync::atomic::AtomicU8::new(0),
            norm_table: AtomicBool::new(false),
            fused_pivot: AtomicBool::new(false),
            tiers: std::sync::atomic::AtomicU32::new(0),
            ranges: std::sync::atomic::AtomicU8::new(0),
            range_mass: AtomicBool::new(false),
            range_min: std::sync::atomic::AtomicU32::new(0),
            tombstones: RwLock::default(),
        })
    }

    /// Load an index written by `save`.
    #[staticmethod]
    #[pyo3(signature = (path, k1 = 0.9, b = 0.4, lucene_norms = false))]
    fn load(path: &str, k1: f32, b: f32, lucene_norms: bool) -> PyResult<Self> {
        let idx = RsIndex::load(std::path::Path::new(path))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyInvertedIndex {
            state: Some(IndexState::Built(idx)),
            k1,
            b,
            lucene_norms: AtomicBool::new(lucene_norms),
            block_max: AtomicBool::new(false),
            maxscore: AtomicBool::new(true),
            block_maxscore: AtomicBool::new(false),
            prefetch: std::sync::atomic::AtomicU8::new(0),
            norm_table: AtomicBool::new(false),
            fused_pivot: AtomicBool::new(false),
            tiers: std::sync::atomic::AtomicU32::new(0),
            ranges: std::sync::atomic::AtomicU8::new(0),
            range_mass: AtomicBool::new(false),
            range_min: std::sync::atomic::AtomicU32::new(0),
            tombstones: RwLock::default(),
        })
    }

    /// Merge saved index files into one version-3 file at `out`, without
    /// holding their postings on the heap. The parts' documents follow one
    /// another in the order given; the result is the file one index over all
    /// of them would save with `packed=True`, byte for byte. Returns a dict:
    /// `parts`, `docs`, `terms`, `postings`, `blocks`, `file_bytes`,
    /// `longest_list` (the postings the merge buffers at once).
    #[staticmethod]
    fn merge_files<'py>(
        py: Python<'py>,
        paths: Vec<String>,
        out: &str,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let parts: Vec<&std::path::Path> = paths.iter().map(std::path::Path::new).collect();
        let stats = py
            .detach(|| RsIndex::merge_files(&parts, std::path::Path::new(out)))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let d = pyo3::types::PyDict::new(py);
        d.set_item("parts", stats.parts)?;
        d.set_item("docs", stats.docs)?;
        d.set_item("terms", stats.terms)?;
        d.set_item("postings", stats.postings)?;
        d.set_item("blocks", stats.blocks)?;
        d.set_item("file_bytes", stats.file_bytes)?;
        d.set_item("longest_list", stats.longest_list)?;
        Ok(d)
    }

    /// Whether the postings are read from a memory map of the file (an index
    /// loaded from a version-2 or version-3 file) rather than held on the heap.
    #[getter]
    fn is_mapped(&self) -> PyResult<bool> {
        Ok(self.built()?.is_mapped())
    }

    /// Drop this process's mapping of the index file's pages so the kernel
    /// can evict them from the page cache (``madvise(MADV_DONTNEED)``); the
    /// next searches read them again. For cold-cache benchmarks, after
    /// ``load``, which reads every posting. False (a no-op) on the heap.
    fn release_pages(&self) -> PyResult<bool> {
        self.built()?
            .release_pages()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    /// Bytes of index data on the heap (near 0 for a mapped index).
    #[getter]
    fn heap_bytes(&self) -> PyResult<usize> {
        Ok(self.built()?.heap_bytes())
    }

    /// Number of postings (document, term pairs).
    #[getter]
    fn num_postings(&self) -> PyResult<usize> {
        Ok(self.built()?.num_postings())
    }

    /// Number of block-max blocks over all terms, at the current block size.
    #[getter]
    fn num_blocks(&self) -> PyResult<usize> {
        Ok(self.built()?.num_blocks())
    }

    /// `(name, bytes)` of each array as `save` writes it, in file order. A
    /// packed index has `packed_bytes`, `packed_starts` and `packed_widths`
    /// where a raw one has `docs` and `tfs`.
    fn section_bytes(&self) -> PyResult<Vec<(&'static str, usize)>> {
        Ok(self.built()?.section_bytes())
    }

    /// A new document order by recursive graph bisection (BP): returns
    /// `(order, stats)` with `order[new] = old`, for `permuted`. Terms with
    /// fewer than `min_df` documents are left out; `iterations` rounds of
    /// swaps per split at most; `depth` levels of splits (None:
    /// log2(documents) - 5). Deterministic. `stats` has `terms`, `postings`
    /// (the forward index), `depth`, `splits` and `swaps`.
    /// With `groups` (one group id per document), BP orders the groups,
    /// each a node holding its documents' terms, and lists each group's
    /// documents together in their current order (`bp_order_grouped`).
    #[pyo3(signature = (min_df = 2, iterations = 20, depth = None, groups = None))]
    fn bp_order<'py>(
        &self,
        py: Python<'py>,
        min_df: usize,
        iterations: usize,
        depth: Option<usize>,
        groups: Option<Vec<u32>>,
    ) -> PyResult<(Vec<u32>, Bound<'py, pyo3::types::PyDict>)> {
        let idx = self.built()?;
        let p = BpParams {
            min_df,
            iterations,
            depth,
        };
        let (order, st) = match groups {
            None => py.detach(|| idx.bp_order(p)),
            Some(g) => py
                .detach(|| idx.bp_order_grouped(&g, p))
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
        };
        let d = pyo3::types::PyDict::new(py);
        d.set_item("terms", st.terms)?;
        d.set_item("postings", st.postings)?;
        d.set_item("depth", st.depth)?;
        d.set_item("splits", st.splits)?;
        d.set_item("swaps", st.swaps)?;
        Ok((order, d))
    }

    /// The same index with document `order[i]` renumbered `i`: the same
    /// documents, terms and postings, so every search returns the same
    /// documents with the same scores (equal scores are ordered by the new
    /// ids). Packed when this index is; k1, b and lucene_norms copied, the
    /// other switches at their defaults. Refused while documents are deleted.
    fn permuted(&self, py: Python<'_>, order: Vec<u32>) -> PyResult<Self> {
        let idx = self.built()?;
        if self.tomb().count > 0 {
            return Err(PyValueError::new_err(
                "cannot renumber an index with deleted documents",
            ));
        }
        let re = py
            .detach(|| idx.permuted(&order))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mut out = PyInvertedIndex::from_built(re, self.k1, self.b);
        out.lucene_norms = AtomicBool::new(self.lucene_norms.load(AtomicOrdering::Relaxed));
        Ok(out)
    }

    /// BP's cost estimate of the current order in bits: log2 of every gap
    /// between a term's consecutive documents, over the terms with at least
    /// `min_df` documents (and fewer than all).
    #[pyo3(signature = (min_df = 2))]
    fn log_gap_bits(&self, py: Python<'_>, min_df: usize) -> PyResult<f64> {
        let idx = self.built()?;
        Ok(py.detach(|| idx.log_gap_bits(min_df)))
    }

    /// What the postings would take delta-encoded and bit-packed in blocks of
    /// `size` postings: a dict with `postings`, `blocks`, `doc_bytes`,
    /// `tf_bytes` and the postings stored at each bit width
    /// (`doc_width_hist`, `tf_width_hist`, 33 entries each).
    #[pyo3(signature = (size=128))]
    fn packed_estimate<'py>(
        &self,
        py: Python<'py>,
        size: usize,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        if size == 0 {
            return Err(PyValueError::new_err("size must be positive"));
        }
        let idx = self.built()?;
        let est = py.detach(|| idx.packed_estimate(size));
        let d = pyo3::types::PyDict::new(py);
        d.set_item("block_size", size)?;
        d.set_item("postings", est.postings)?;
        d.set_item("blocks", est.blocks)?;
        d.set_item("doc_bytes", est.doc_bytes)?;
        d.set_item("tf_bytes", est.tf_bytes)?;
        d.set_item("doc_width_hist", est.doc_width_hist.to_vec())?;
        d.set_item("tf_width_hist", est.tf_width_hist.to_vec())?;
        Ok(d)
    }

    /// Bytes of the cached per-document norm table (0 until a search runs
    /// with `norm_table` on); included in `heap_bytes`.
    #[getter]
    fn norm_table_bytes(&self) -> PyResult<usize> {
        Ok(self.built()?.norm_table_bytes())
    }

    /// Bytes held by the cached high tiers of `tiers` (0 until used).
    #[getter]
    fn tier_table_bytes(&self) -> PyResult<usize> {
        Ok(self.built()?.tier_table_bytes())
    }

    /// (terms split, postings held) by the cached high tiers.
    #[getter]
    fn tier_table_stats(&self) -> PyResult<(usize, usize)> {
        Ok(self.built()?.tier_table_stats())
    }

    /// Sum of analyzed document lengths; with `num_docs` the global average.
    #[getter]
    fn total_len(&self) -> PyResult<u64> {
        Ok(self.built()?.total_len())
    }

    /// Number of documents marked deleted (they stay in the file until a rebuild).
    #[getter]
    fn num_deleted(&self) -> usize {
        self.tomb().count
    }

    /// Analyzed query terms with their document frequency in this index.
    fn term_stats(&self, query: &str) -> PyResult<Vec<(String, u64)>> {
        Ok(self.built()?.term_stats(query))
    }

    /// Document frequencies of already-analyzed terms, in order (0 if absent).
    fn doc_freqs(&self, terms: Vec<String>) -> PyResult<Vec<u64>> {
        Ok(self.built()?.doc_freqs(&terms))
    }

    /// Whether `doc_id` is in this index (deleted or not).
    fn contains(&self, doc_id: &str) -> PyResult<bool> {
        Ok(self.built()?.find(doc_id).is_some())
    }

    /// Mark a document deleted so searches skip it. Returns False if absent or
    /// already deleted. Safe while other threads search this index: those
    /// searches finish with the deletes they started with.
    fn delete(&self, doc_id: &str) -> PyResult<bool> {
        let idx = self.built()?;
        let Some(i) = idx.find(doc_id) else {
            return Ok(false);
        };
        let mut t = self.tombstones.write().unwrap_or_else(|e| e.into_inner());
        if t.deleted.is_empty() {
            t.deleted = Arc::new(vec![false; idx.num_docs()]);
        }
        if t.deleted[i as usize] {
            return Ok(false);
        }
        Arc::make_mut(&mut t.deleted)[i as usize] = true;
        t.count += 1;
        Ok(true)
    }

    fn is_deleted(&self, doc_id: &str) -> PyResult<bool> {
        let idx = self.built()?;
        let t = self.tomb();
        Ok(idx
            .find(doc_id)
            .is_some_and(|i| t.deleted.get(i as usize).copied().unwrap_or(false)))
    }

    /// Top-k `(doc_id, score)` for one query. `stats` is optional global
    /// collection statistics `(num_docs, total_len, {term: df})` for scoring a
    /// segment or shard consistently with its siblings.
    #[pyo3(signature = (query, k = 10, stats = None))]
    ///
    /// The GIL is released while the index is searched, so a threaded server
    /// (FastAPI runs sync handlers on a thread pool) searches in parallel.
    fn search(
        &self,
        py: Python<'_>,
        query: &str,
        k: usize,
        stats: Option<PyStats>,
    ) -> PyResult<Vec<(String, f32)>> {
        let idx = self.built()?;
        let st = to_stats(stats);
        let (p, snap) = (self.params(), self.snapshot());
        Ok(py.detach(|| {
            let del = snap.as_deref().map(Vec::as_slice);
            idx.search_with(query, k, p, st.as_ref(), del)
                .into_iter()
                .map(|h| (idx.ext_id(h.doc).to_string(), h.score))
                .collect()
        }))
    }

    /// Top-k for analyzed terms with a weight each (``analyze`` gives the
    /// terms); used for query expansion.
    #[pyo3(signature = (terms, k = 10, stats = None))]
    fn search_weighted(
        &self,
        py: Python<'_>,
        terms: Vec<(String, f32)>,
        k: usize,
        stats: Option<PyStats>,
    ) -> PyResult<Vec<(String, f32)>> {
        let idx = self.built()?;
        let st = to_stats(stats);
        let (p, snap) = (self.params(), self.snapshot());
        let borrowed: Vec<(&str, f32)> = terms.iter().map(|(t, w)| (t.as_str(), *w)).collect();
        Ok(py.detach(|| {
            let del = snap.as_deref().map(Vec::as_slice);
            idx.search_weighted(&borrowed, k, p, st.as_ref(), del)
                .into_iter()
                .map(|h| (idx.ext_id(h.doc).to_string(), h.score))
                .collect()
        }))
    }

    /// Postings per block of the block-max metadata (default 128). Setting it
    /// recomputes the metadata; results do not change.
    #[getter]
    fn get_block_size(&self) -> PyResult<usize> {
        Ok(self.built()?.block_size())
    }

    ///
    /// The metadata is rebuilt in place, which a running search reads, so
    /// this is refused while a search (on any thread) is running.
    #[setter]
    fn set_block_size(slf: &Bound<'_, Self>, size: usize) -> PyResult<()> {
        if !(1..=searchcore::inverted_index::MAX_BLOCK).contains(&size) {
            return Err(PyValueError::new_err(format!(
                "block size must be from 1 to {}",
                searchcore::inverted_index::MAX_BLOCK
            )));
        }
        let mut this = slf.try_borrow_mut().map_err(|_| {
            PyRuntimeError::new_err(
                "cannot change block_size while a search is running on this index; \
                 set it before the index is shared",
            )
        })?;
        match this.state.as_mut() {
            Some(IndexState::Built(i)) => {
                i.set_block_size(size);
                Ok(())
            }
            _ => Err(PyValueError::new_err("call build() first")),
        }
    }

    /// Profile queries one at a time on one thread with the GIL released:
    /// per query, the internal doc ids and score bits of the top-k (for exact
    /// comparison), the wall time in nanoseconds, and the work counters. With
    /// `cpu=True` the counters also hold `cpu_ns`, the CPU time of this thread
    /// and of any threads the query started (`ranges`), which differs from
    /// run to run like the wall time (so it is left out by default, and equal
    /// work stays equal dicts). `stats` scores every query with those
    /// collection statistics, as `search(stats=...)` does (a shard scoring
    /// with the coordinator's summed statistics). `floors`, one per query,
    /// starts each query's MaxScore threshold at that score
    /// (`Bm25Params::floor`): a lower bound on the k-th score, such as one
    /// another shard of the collection reached with the same statistics.
    #[pyo3(signature = (queries, k = 10, cpu = false, stats = None, floors = None))]
    #[allow(clippy::type_complexity)]
    fn profile_batch(
        &self,
        py: Python<'_>,
        queries: Vec<String>,
        k: usize,
        cpu: bool,
        stats: Option<PyStats>,
        floors: Option<Vec<f32>>,
    ) -> PyResult<Vec<(Vec<(u32, u32)>, u64, HashMap<&'static str, u64>)>> {
        let idx = self.built()?;
        let (p, snap) = (self.params(), self.snapshot());
        let st = to_stats(stats);
        if let Some(f) = &floors {
            if f.len() != queries.len() {
                return Err(PyValueError::new_err(format!(
                    "floors has {} values for {} queries",
                    f.len(),
                    queries.len()
                )));
            }
            if f.iter().any(|x| x.is_nan()) {
                return Err(PyValueError::new_err("a floor is NaN"));
            }
        }
        let rows = py.detach(|| {
            let del = snap.as_deref().map(Vec::as_slice);
            queries
                .iter()
                .enumerate()
                .map(|(i, q)| {
                    let mut w = EvalStats::default();
                    let p = match &floors {
                        Some(f) => Bm25Params { floor: f[i], ..p },
                        None => p,
                    };
                    let cpu = thread_cpu_ns();
                    let t = std::time::Instant::now();
                    let hits = idx.search_with_stats(q, k, p, st.as_ref(), del, &mut w);
                    let ns = t.elapsed().as_nanos() as u64;
                    w.cpu_ns += thread_cpu_ns().saturating_sub(cpu);
                    let top = hits.iter().map(|h| (h.doc, h.score.to_bits())).collect();
                    (top, ns, w)
                })
                .collect::<Vec<_>>()
        });
        Ok(rows
            .into_iter()
            .map(|(top, ns, w)| {
                let mut m = HashMap::from([
                    ("terms", w.terms),
                    ("postings_total", w.postings_total),
                    ("scored", w.scored),
                    ("postings_scored", w.postings_scored),
                    ("steps", w.steps),
                    ("pivot_scan", w.pivot_scan),
                    ("sorts", w.sorts),
                    ("sort_len", w.sort_len),
                    ("block_checks", w.block_checks),
                    ("block_skips", w.block_skips),
                    ("range_skips", w.range_skips),
                    ("doc_skips", w.doc_skips),
                    ("seeks", w.seeks),
                    ("postings_skipped", w.postings_skipped),
                    ("heap_pushes", w.heap_pushes),
                    ("ranges", w.ranges),
                    ("shares", w.shares),
                ]);
                if cpu {
                    m.insert("cpu_ns", w.cpu_ns);
                }
                (top, ns, m)
            })
            .collect())
    }

    /// For each distinct analyzed term of `query`, in first-seen order: the
    /// term, its count in the query, and the scores of the term's best `k`
    /// documents for that term alone, weighted by the count, as a full score
    /// adds them (with `stats` when given). The k-th largest of any k of
    /// these, pooled over a collection's shards searched with the same
    /// statistics, is a valid `floor` for the whole query.
    #[pyo3(signature = (query, k = 10, stats = None))]
    fn term_top_scores(
        &self,
        py: Python<'_>,
        query: &str,
        k: usize,
        stats: Option<PyStats>,
    ) -> PyResult<Vec<(String, f32, Vec<f32>)>> {
        let idx = self.built()?;
        let (p, snap) = (self.params(), self.snapshot());
        let st = to_stats(stats);
        Ok(py.detach(|| {
            let del = snap.as_deref().map(Vec::as_slice);
            idx.term_top_scores(query, k, p, st.as_ref(), del)
        }))
    }

    /// Top-k for many queries, evaluated in parallel with the GIL released.
    #[pyo3(signature = (queries, k = 10, stats = None))]
    fn search_batch(
        &self,
        py: Python<'_>,
        queries: Vec<String>,
        k: usize,
        stats: Option<PyStats>,
    ) -> PyResult<Vec<Vec<(String, f32)>>> {
        let idx = self.built()?;
        let p = self.params();
        let st = to_stats(stats);
        let snap = self.snapshot();
        Ok(py.detach(|| {
            let del = snap.as_deref().map(Vec::as_slice);
            queries
                .par_iter()
                .map(|q| {
                    idx.search_with(q, k, p, st.as_ref(), del)
                        .into_iter()
                        .map(|h| (idx.ext_id(h.doc).to_string(), h.score))
                        .collect()
                })
                .collect()
        }))
    }
}

/// Tokenize with the Lucene-style English analyzer (for tests and debugging).
#[pyfunction]
fn analyze(text: &str) -> Vec<String> {
    searchcore::analyzer::Analyzer::new().analyze(text)
}

/// The float32 distance kernel HNSW uses in this process ("portable", "avx2"
/// or "avx512"), every kernel this CPU could run, and how many cache lines
/// of each neighbour row the layer search prefetches (0: none; a very large
/// number: the whole row). `SE_HNSW_KERNEL` picks the kernel and
/// `SE_HNSW_PREFETCH` (`0`, a number of lines, or `all`) the prefetch, each
/// read once.
#[pyfunction]
fn hnsw_kernel() -> (String, Vec<String>, u32) {
    use searchcore::hnsw::Kernel;
    let avail = Kernel::available()
        .iter()
        .map(|k| k.name().to_string())
        .collect();
    let pf = searchcore::hnsw::prefetch_lines();
    (Kernel::current().name().to_string(), avail, pf)
}

fn parse_storage(s: &str) -> PyResult<Storage> {
    match s {
        "f32" => Ok(Storage::F32),
        "f16" => Ok(Storage::F16),
        "i8" => Ok(Storage::I8),
        _ => Err(PyValueError::new_err(format!(
            "storage must be f32, f16 or i8, not {s:?}"
        ))),
    }
}

fn parse_metric(s: &str) -> PyResult<Metric> {
    match s {
        "cosine" => Ok(Metric::Cosine),
        "l2" => Ok(Metric::L2),
        "ip" | "inner_product" => Ok(Metric::InnerProduct),
        _ => Err(PyValueError::new_err(
            "metric must be 'cosine', 'l2' or 'ip'",
        )),
    }
}

fn buffer_to_vec(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<(Vec<f32>, usize, usize)> {
    let buf: PyBuffer<f32> = PyBuffer::get(obj)?;
    if !buf.is_c_contiguous() {
        return Err(PyValueError::new_err("array must be C-contiguous float32"));
    }
    let shape = buf.shape();
    let (n, dim) = match shape.len() {
        1 => (1usize, shape[0]),
        2 => (shape[0], shape[1]),
        _ => return Err(PyValueError::new_err("expected a 1-D or 2-D float32 array")),
    };
    let v = buf.to_vec(py)?;
    Ok((v, n, dim))
}

/// Hand-built HNSW index over float32 vectors.
#[pyclass(name = "Hnsw")]
struct PyHnsw {
    inner: RsHnsw,
}

#[pymethods]
impl PyHnsw {
    /// Build from an `(n, dim)` C-contiguous float32 array.
    #[new]
    #[pyo3(signature = (data, m = 16, ef_construction = 200, metric = "cosine", seed = 42))]
    fn new(
        py: Python<'_>,
        data: &Bound<'_, PyAny>,
        m: usize,
        ef_construction: usize,
        metric: &str,
        seed: u64,
    ) -> PyResult<Self> {
        let (v, _n, dim) = buffer_to_vec(py, data)?;
        let params = HnswParams {
            m,
            ef_construction,
            metric: parse_metric(metric)?,
            seed,
        };
        let inner = py.detach(move || RsHnsw::build(v, dim, params));
        Ok(PyHnsw { inner })
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    /// Write vectors and graph to `path`. `storage` ("f32", "f16" or "i8")
    /// sets how the vectors are stored; by default, as they are now.
    #[pyo3(signature = (path, storage = None))]
    fn save(&self, py: Python<'_>, path: &str, storage: Option<&str>) -> PyResult<()> {
        let p = std::path::Path::new(path);
        let s = match storage {
            Some(s) => parse_storage(s)?,
            None => self.inner.storage(),
        };
        py.detach(|| self.inner.save_as(p, s))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// How the vectors are stored: "f32", "f16" or "i8".
    #[getter]
    fn storage(&self) -> &'static str {
        match self.inner.storage() {
            Storage::F32 => "f32",
            Storage::F16 => "f16",
            Storage::I8 => "i8",
        }
    }

    /// Ask the kernel to read the mapped vectors in now
    /// (`madvise(MADV_WILLNEED)`). Pins nothing; a no-op on the heap.
    fn will_need(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.inner.will_need())
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Move the vectors into this process's own memory (off a mapped
    /// file), with `huge` onto 2 MiB pages (Linux), and collapse the layer-0
    /// links onto huge pages. Answers are unchanged, and it never fails for
    /// want of huge pages: the vectors then go to the heap. Returns
    /// ``{"vector_bytes": int, "vectors_huge": int | None,
    /// "links_collapse": int | None}``; each huge-page entry is None without
    /// ``huge``, 0 on success, -1 when there was nothing to try (not Linux,
    /// nothing whole to advise) or the errno of the call that failed.
    #[pyo3(signature = (huge = false))]
    fn relocate<'py>(
        &mut self,
        py: Python<'py>,
        huge: bool,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let r = py.detach(|| self.inner.relocate(huge));
        let d = pyo3::types::PyDict::new(py);
        d.set_item("vector_bytes", r.vector_bytes)?;
        d.set_item("vectors_huge", r.vectors_huge)?;
        d.set_item("links_collapse", r.links_collapse)?;
        Ok(d)
    }

    /// Load an index written by `save`.
    #[staticmethod]
    fn load(py: Python<'_>, path: &str) -> PyResult<Self> {
        let p = std::path::Path::new(path);
        let inner = py
            .detach(|| RsHnsw::load(p))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyHnsw { inner })
    }

    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    #[getter]
    fn max_level(&self) -> usize {
        self.inner.max_level()
    }

    /// Nodes with no layer-0 path from the entry point (0 after build or load).
    #[getter]
    fn unreachable(&self) -> usize {
        self.inner.unreachable()
    }

    /// Nodes the reachability repair linked at build or load.
    #[getter]
    fn repaired(&self) -> usize {
        self.inner.repaired()
    }

    /// Nodes that were unreachable before that repair.
    #[getter]
    fn unreachable_before_repair(&self) -> usize {
        self.inner.unreachable_before_repair()
    }

    /// Self-links removed at build or load (0 for a build with the fixed insert).
    #[getter]
    fn self_links_removed(&self) -> usize {
        self.inner.self_links_removed()
    }

    #[getter]
    fn memory_bytes(&self) -> usize {
        self.inner.memory_bytes()
    }

    /// True when the vectors are read from the mapped index file (a file in
    /// format version 2, loaded with `load`) rather than held on the heap.
    #[getter]
    fn vectors_mapped(&self) -> bool {
        self.inner.vectors_mapped()
    }

    /// Search one query vector. Returns `(ids, distances)`.
    #[pyo3(signature = (query, k = 10, ef = 64))]
    fn search(
        &self,
        py: Python<'_>,
        query: &Bound<'_, PyAny>,
        k: usize,
        ef: usize,
    ) -> PyResult<(Vec<u32>, Vec<f32>)> {
        let (q, _n, dim) = buffer_to_vec(py, query)?;
        if dim != self.inner.dim() {
            return Err(PyValueError::new_err("query dimension mismatch"));
        }
        let inner = &self.inner;
        let r = py.detach(|| inner.search(&q, k, ef));
        Ok(r.iter()
            .map(|x| x.0)
            .collect::<Vec<_>>()
            .into_iter()
            .zip(r.iter().map(|x| x.1))
            .unzip())
    }

    /// Search an `(nq, dim)` batch in parallel. Returns flat `(ids, distances)`
    /// of length `nq * k`; rows with fewer than k hits are padded with
    /// `u32::MAX` and `inf`.
    #[pyo3(signature = (queries, k = 10, ef = 64, threads = 0))]
    fn search_batch(
        &self,
        py: Python<'_>,
        queries: &Bound<'_, PyAny>,
        k: usize,
        ef: usize,
        threads: usize,
    ) -> PyResult<(Vec<u32>, Vec<f32>)> {
        let (q, nq, dim) = buffer_to_vec(py, queries)?;
        if dim != self.inner.dim() {
            return Err(PyValueError::new_err("query dimension mismatch"));
        }
        let inner = &self.inner;
        let run = || {
            let rows: Vec<Vec<(u32, f32)>> = q
                .par_chunks(dim)
                .map(|qv| inner.search(qv, k, ef))
                .collect();
            let mut ids = Vec::with_capacity(nq * k);
            let mut ds = Vec::with_capacity(nq * k);
            for r in rows {
                for j in 0..k {
                    let (i, d) = r.get(j).copied().unwrap_or((u32::MAX, f32::INFINITY));
                    ids.push(i);
                    ds.push(d);
                }
            }
            (ids, ds)
        };
        Ok(py.detach(|| {
            if threads > 0 {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                pool.install(run)
            } else {
                run()
            }
        }))
    }

    /// Exact search by brute force over the stored vectors, for ground truth.
    #[pyo3(signature = (queries, k = 10))]
    fn brute_force_batch(
        &self,
        py: Python<'_>,
        queries: &Bound<'_, PyAny>,
        k: usize,
    ) -> PyResult<(Vec<u32>, Vec<f32>)> {
        let (q, nq, dim) = buffer_to_vec(py, queries)?;
        if dim != self.inner.dim() {
            return Err(PyValueError::new_err("query dimension mismatch"));
        }
        let inner = &self.inner;
        Ok(py.detach(|| {
            let rows = inner.brute_force_batch(&q, k);
            let mut ids = Vec::with_capacity(nq * k);
            let mut ds = Vec::with_capacity(nq * k);
            for r in rows {
                for j in 0..k {
                    let (i, d) = r.get(j).copied().unwrap_or((u32::MAX, f32::INFINITY));
                    ids.push(i);
                    ds.push(d);
                }
            }
            (ids, ds)
        }))
    }
}

/// Surface words (lowercased, possessive stripped, not stemmed) for building
/// the speller and autocomplete vocabularies.
#[pyfunction]
fn surface_words(text: &str) -> Vec<String> {
    searchcore::query::surface_words(text)
}

/// Symmetric-delete spelling corrector over a corpus vocabulary.
/// `add_text` documents (or `add_word` counts), `build`, then `suggest` / `correct`.
#[pyclass(name = "Speller")]
struct PySpeller {
    counts: HashMap<String, u32>,
    built: Option<RsSpeller>,
    max_distance: usize,
    min_count: u32,
}

#[pymethods]
impl PySpeller {
    #[new]
    #[pyo3(signature = (max_distance = 2, min_count = 1))]
    fn new(max_distance: usize, min_count: u32) -> Self {
        PySpeller {
            counts: HashMap::new(),
            built: None,
            max_distance,
            min_count,
        }
    }

    fn add_text(&mut self, text: &str) {
        for w in searchcore::query::surface_words(text) {
            *self.counts.entry(w).or_insert(0) += 1;
        }
    }

    #[pyo3(signature = (word, count = 1))]
    fn add_word(&mut self, word: &str, count: u32) {
        *self.counts.entry(word.to_lowercase()).or_insert(0) += count;
    }

    fn build(&mut self, py: Python<'_>) {
        let counts = std::mem::take(&mut self.counts);
        let (md, mc) = (self.max_distance, self.min_count);
        self.built = Some(py.detach(|| RsSpeller::build(counts, md, mc)));
    }

    fn __len__(&self) -> PyResult<usize> {
        Ok(self.speller()?.len())
    }

    fn count(&self, word: &str) -> PyResult<u32> {
        Ok(self.speller()?.count(word))
    }

    /// `[(word, distance, count)]` ordered by distance, then frequency.
    #[pyo3(signature = (word, k = 5))]
    fn suggest(&self, word: &str, k: usize) -> PyResult<Vec<(String, u8, u32)>> {
        Ok(self
            .speller()?
            .suggest(word, k)
            .into_iter()
            .map(|s| (s.word, s.distance, s.count))
            .collect())
    }

    fn correct(&self, query: &str) -> PyResult<String> {
        Ok(self.speller()?.correct(query))
    }

    fn save(&self, path: &str) -> PyResult<()> {
        self.speller()?
            .save(std::path::Path::new(path))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[staticmethod]
    fn load(py: Python<'_>, path: &str) -> PyResult<Self> {
        let sp = py
            .detach(|| RsSpeller::load(std::path::Path::new(path)))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PySpeller {
            counts: HashMap::new(),
            max_distance: sp.max_distance(),
            min_count: 1,
            built: Some(sp),
        })
    }
}

impl PySpeller {
    fn speller(&self) -> PyResult<&RsSpeller> {
        self.built
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("call build() first"))
    }
}

/// Weighted prefix completion. `add(completion, weight)`, `build`, `complete(prefix, k)`.
#[pyclass(name = "Autocomplete")]
struct PyAutocomplete {
    items: Vec<(String, u32)>,
    built: Option<RsAutocomplete>,
    precomputed_k: usize,
    /// Entries the last `complete` call read (see `last_entries_read`).
    last_read: AtomicUsize,
}

#[pymethods]
impl PyAutocomplete {
    #[new]
    #[pyo3(signature = (precomputed_k = 10))]
    fn new(precomputed_k: usize) -> Self {
        PyAutocomplete {
            items: Vec::new(),
            built: None,
            precomputed_k,
            last_read: AtomicUsize::new(0),
        }
    }

    #[pyo3(signature = (completion, weight = 1))]
    fn add(&mut self, completion: &str, weight: u32) {
        self.items.push((completion.to_string(), weight));
    }

    fn build(&mut self, py: Python<'_>) {
        let items = std::mem::take(&mut self.items);
        let k = self.precomputed_k;
        self.built = Some(py.detach(|| RsAutocomplete::build(items, k)));
    }

    fn __len__(&self) -> PyResult<usize> {
        Ok(self.ac()?.len())
    }

    /// Top-`k` completions by weight, ties by string. `block_max=False` reads
    /// every entry that begins with the prefix (no short-prefix tables, no
    /// skipped blocks): the same answer, kept as the reference.
    #[pyo3(signature = (prefix, k = 10, block_max = true))]
    fn complete(&self, prefix: &str, k: usize, block_max: bool) -> PyResult<Vec<(String, u32)>> {
        let (found, read) = self.ac()?.complete_counted(prefix, k, block_max);
        self.last_read.store(read, AtomicOrdering::Relaxed);
        Ok(found)
    }

    /// How many table entries the last `complete` call read: what shows
    /// that the call the benchmark times honoured its `block_max` flag.
    #[getter]
    fn last_entries_read(&self) -> usize {
        self.last_read.load(AtomicOrdering::Relaxed)
    }

    /// How many entries of the sorted table `complete` with the same
    /// arguments reads: the whole range for `block_max=False`, fewer when
    /// block maxima skip blocks, 0 for an answer from the short-prefix tables.
    #[pyo3(signature = (prefix, k = 10, block_max = true))]
    fn entries_read(&self, prefix: &str, k: usize, block_max: bool) -> PyResult<usize> {
        Ok(self.ac()?.complete_counted(prefix, k, block_max).1)
    }

    /// The form the table stores a completion in (trimmed, lower-cased).
    #[staticmethod]
    fn normalize(s: &str) -> String {
        RsAutocomplete::normalize(s)
    }

    fn save(&self, path: &str) -> PyResult<()> {
        self.ac()?
            .save(std::path::Path::new(path))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[staticmethod]
    fn load(py: Python<'_>, path: &str) -> PyResult<Self> {
        let ac = py
            .detach(|| RsAutocomplete::load(std::path::Path::new(path)))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyAutocomplete {
            items: Vec::new(),
            precomputed_k: 10,
            built: Some(ac),
            last_read: AtomicUsize::new(0),
        })
    }
}

impl PyAutocomplete {
    fn ac(&self) -> PyResult<&RsAutocomplete> {
        self.built
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("call build() first"))
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyInvertedIndex>()?;
    m.add_class::<PyHnsw>()?;
    m.add_class::<PySpeller>()?;
    m.add_class::<PyAutocomplete>()?;
    m.add_function(wrap_pyfunction!(analyze, m)?)?;
    m.add_function(wrap_pyfunction!(surface_words, m)?)?;
    m.add_function(wrap_pyfunction!(hnsw_kernel, m)?)?;
    Ok(())
}
