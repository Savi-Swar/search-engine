//! Hierarchical Navigable Small World graph (Malkov & Yashunin, 2016),
//! written from the paper. No FAISS, no hnswlib.
//!
//! Build: all vectors are supplied up front; node levels are drawn from the
//! geometric distribution with `mL = 1/ln(M)`; insertions run in parallel
//! with one lock per node's adjacency lists. Neighbour selection is the
//! paper's heuristic (Algorithm 4, without `extendCandidates` or
//! `keepPrunedConnections`, the same choice hnswlib makes).
//!
//! Search: the graph is frozen into flat adjacency arrays after build so a
//! query is lock-free pointer chasing over two contiguous allocations.
//!
//! File: format version 2 puts the vectors at a fixed, 64-byte aligned offset,
//! so `load` maps the file and points into it instead of copying the vectors
//! onto the heap; the graph (a small fraction of the bytes) is still read into
//! memory. Version 1 files load as before, onto the heap.
//!
//! Reachability: the heuristic prunes reverse links, so a few nodes can end
//! up with no layer-0 path from the entry point; no search can return them.
//! After freezing, a repair pass links every such node from its nearest
//! reachable node (`Hnsw::repaired` counts them), so every node is reachable.

use crate::io::*;
use crate::storage::invalid;
use memmap2::Mmap;
use rand::RngExt;
use rand::SeedableRng;
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::ops::Deref;
use std::path::Path;
use std::sync::{Arc, RwLock};

const MAGIC: &[u8; 4] = b"SEHN";
/// Version 1: header, graph, vectors. Version 2: header, zero padding, vectors
/// starting at byte `VECTORS_AT`, graph.
const VERSION: u32 = 2;
/// Magic, version and the seven header fields.
const HEADER_BYTES: usize = 34;
/// Where a version 2 file's vectors start: a multiple of 64, so every row of
/// a mapped file starts on a 4-byte boundary (and on a cache line when the
/// row size is a multiple of 64 bytes). The 8 bytes before it hold the count.
const VECTORS_AT: usize = 64;
// The vectors are written little-endian and a mapped file is read as native
// floats, so the mapping is only right on a little-endian target.
#[cfg(not(target_endian = "little"))]
compile_error!("hnsw maps little-endian vectors as native f32s");
const HEADER_PAD: usize = VECTORS_AT - 8 - HEADER_BYTES;

impl Metric {
    fn to_u8(self) -> u8 {
        match self {
            Metric::Cosine => 0,
            Metric::L2 => 1,
            Metric::InnerProduct => 2,
        }
    }
    fn from_u8(v: u8) -> Option<Metric> {
        match v {
            0 => Some(Metric::Cosine),
            1 => Some(Metric::L2),
            2 => Some(Metric::InnerProduct),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Metric {
    /// 1 - dot(a, b). Vectors are L2-normalised at build and query time.
    Cosine,
    /// Squared Euclidean distance.
    L2,
    /// Negative inner product (for maximum inner product search).
    InnerProduct,
}

#[derive(Clone, Copy, Debug)]
pub struct HnswParams {
    pub m: usize,
    pub ef_construction: usize,
    pub metric: Metric,
    pub seed: u64,
}

impl Default for HnswParams {
    fn default() -> Self {
        HnswParams {
            m: 16,
            ef_construction: 200,
            metric: Metric::Cosine,
            seed: 42,
        }
    }
}

// ---------------------------------------------------------------- distance

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let (ca, ra) = a.as_chunks::<8>();
    let (cb, rb) = b.as_chunks::<8>();
    let mut acc = [0.0f32; 8];
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    let mut s = acc.iter().sum::<f32>();
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

#[inline]
fn l2_sq(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let (ca, ra) = a.as_chunks::<8>();
    let (cb, rb) = b.as_chunks::<8>();
    let mut acc = [0.0f32; 8];
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..8 {
            let d = x[i] - y[i];
            acc[i] += d * d;
        }
    }
    let mut s = acc.iter().sum::<f32>();
    for (x, y) in ra.iter().zip(rb) {
        let d = x - y;
        s += d * d;
    }
    s
}

#[inline]
pub fn distance(metric: Metric, a: &[f32], b: &[f32]) -> f32 {
    match metric {
        Metric::Cosine => 1.0 - dot(a, b),
        Metric::L2 => l2_sq(a, b),
        Metric::InnerProduct => -dot(a, b),
    }
}

pub fn normalize_rows(data: &mut [f32], dim: usize) {
    data.par_chunks_mut(dim).for_each(|row| {
        let n = dot(row, row).sqrt();
        if n > 0.0 {
            for x in row.iter_mut() {
                *x /= n;
            }
        }
    });
}

// ---------------------------------------------------------------- heaps

/// (distance, id) ordered so that BinaryHeap pops the *largest* distance.
#[derive(Clone, Copy, PartialEq)]
struct Far(f32, u32);
impl Eq for Far {}
impl PartialOrd for Far {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Far {
    fn cmp(&self, o: &Self) -> Ordering {
        self.0.total_cmp(&o.0).then(self.1.cmp(&o.1))
    }
}

/// (distance, id) ordered so that BinaryHeap pops the *smallest* distance.
#[derive(Clone, Copy, PartialEq)]
struct Near(f32, u32);
impl Eq for Near {}
impl PartialOrd for Near {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Near {
    fn cmp(&self, o: &Self) -> Ordering {
        o.0.total_cmp(&self.0).then(o.1.cmp(&self.1))
    }
}

struct Visited {
    bits: Vec<u64>,
}
impl Visited {
    fn new(n: usize) -> Self {
        Visited {
            bits: vec![0u64; n.div_ceil(64)],
        }
    }
    #[inline]
    fn insert(&mut self, i: u32) -> bool {
        let (w, b) = ((i >> 6) as usize, i & 63);
        let was = (self.bits[w] >> b) & 1;
        self.bits[w] |= 1u64 << b;
        was == 0
    }
}

// ---------------------------------------------------------------- graph

/// Adjacency for one node during construction: `links[l]` is the list at
/// layer `l`, for `l <= level`.
struct NodeLinks {
    links: Vec<Vec<u32>>,
}

/// Row-major vectors: on the heap, or a window into a mapped index file.
/// The pointer and length are kept beside the owner so reading a row costs the
/// same in both cases (no branch on which one it is).
struct Floats {
    ptr: *const f32,
    len: usize,
    owner: Owner,
}

/// What keeps a `Floats`' memory alive.
#[allow(dead_code)] // the payloads are held, never read
enum Owner {
    Heap(Vec<f32>),
    Map(Arc<Mmap>),
}

// SAFETY: `ptr..ptr + len` points into `owner`, which is never changed after
// construction and travels with the struct. A `Vec`'s buffer and a map's pages
// stay where they are when their handle moves, both owners are themselves
// `Send + Sync`, and nothing writes through the pointer.
unsafe impl Send for Floats {}
unsafe impl Sync for Floats {}

impl Floats {
    fn heap(v: Vec<f32>) -> Floats {
        Floats {
            ptr: v.as_ptr(),
            len: v.len(),
            owner: Owner::Heap(v),
        }
    }

    /// `count` floats starting `offset` bytes into `map`.
    fn mapped(map: Arc<Mmap>, offset: usize, count: usize) -> std::io::Result<Floats> {
        let inside = count
            .checked_mul(size_of::<f32>())
            .and_then(|bytes| offset.checked_add(bytes))
            .is_some_and(|end| end <= map.len());
        if !inside {
            return Err(invalid("index file truncated"));
        }
        // SAFETY: `offset` is inside the map (checked above).
        let ptr = unsafe { map.as_ptr().add(offset) } as *const f32;
        if !(ptr as usize).is_multiple_of(align_of::<f32>()) {
            return Err(invalid("misaligned vectors"));
        }
        Ok(Floats {
            ptr,
            len: count,
            owner: Owner::Map(map),
        })
    }

    fn is_mapped(&self) -> bool {
        matches!(self.owner, Owner::Map(_))
    }
}

impl Deref for Floats {
    type Target = [f32];
    #[inline]
    fn deref(&self) -> &[f32] {
        // SAFETY: `ptr` is aligned and valid for `len` floats for as long as
        // `owner` lives (a `Vec`'s own buffer, or a range `mapped` checked
        // lies inside the map); every bit pattern is a valid `f32`; the
        // memory is not written while `self` exists.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

/// Everything shared by the builder and the frozen index.
struct Store {
    dim: usize,
    metric: Metric,
    data: Floats,
}

impl Store {
    #[inline]
    fn vec(&self, i: u32) -> &[f32] {
        let s = i as usize * self.dim;
        &self.data[s..s + self.dim]
    }
    #[inline]
    fn dist(&self, a: &[f32], i: u32) -> f32 {
        distance(self.metric, a, self.vec(i))
    }
}

struct Builder<'a> {
    store: &'a Store,
    params: HnswParams,
    m0: usize,
    levels: Vec<u8>,
    nodes: Vec<RwLock<NodeLinks>>,
    /// (entry point, max level)
    entry: RwLock<(u32, u8)>,
}

impl Builder<'_> {
    /// Beam search at one layer. Returns candidates sorted by distance,
    /// nearest first, at most `ef` of them.
    fn search_layer(&self, q: &[f32], ep: &[Far], ef: usize, layer: usize) -> Vec<Far> {
        let mut visited = Visited::new(self.nodes.len());
        let mut cands: BinaryHeap<Near> = BinaryHeap::with_capacity(ef * 2);
        let mut results: BinaryHeap<Far> = BinaryHeap::with_capacity(ef + 1);
        for &Far(d, id) in ep {
            if visited.insert(id) {
                cands.push(Near(d, id));
                results.push(Far(d, id));
            }
        }
        while let Some(Near(d, c)) = cands.pop() {
            let worst = results.peek().map(|f| f.0).unwrap_or(f32::INFINITY);
            if d > worst && results.len() >= ef {
                break;
            }
            let node = self.nodes[c as usize].read().unwrap();
            let Some(nbrs) = node.links.get(layer) else {
                continue;
            };
            for &nb in nbrs.iter() {
                if !visited.insert(nb) {
                    continue;
                }
                let dn = self.store.dist(q, nb);
                let worst = results.peek().map(|f| f.0).unwrap_or(f32::INFINITY);
                if results.len() < ef || dn < worst {
                    cands.push(Near(dn, nb));
                    results.push(Far(dn, nb));
                    if results.len() > ef {
                        results.pop();
                    }
                }
            }
        }
        let mut v = results.into_vec();
        v.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        v
    }

    /// Algorithm 4: keep a candidate only if it is closer to the query than
    /// to every already-selected neighbour. `cands` nearest first.
    fn select_heuristic(&self, cands: &[Far], m: usize) -> Vec<u32> {
        if cands.len() <= m {
            return cands.iter().map(|f| f.1).collect();
        }
        let mut out: Vec<u32> = Vec::with_capacity(m);
        for &Far(dq, c) in cands {
            if out.len() >= m {
                break;
            }
            let vc = self.store.vec(c);
            let good = out.iter().all(|&s| self.store.dist(vc, s) > dq);
            if good {
                out.push(c);
            }
        }
        out
    }

    fn insert(&self, id: u32) {
        let q = self.store.vec(id);
        let level = self.levels[id as usize] as usize;
        let (mut ep, max_level) = *self.entry.read().unwrap();
        let max_level = max_level as usize;
        let mut ep_d = self.store.dist(q, ep);

        // Greedy descent through layers above our level.
        for l in ((level + 1)..=max_level).rev() {
            let r = self.search_layer(q, &[Far(ep_d, ep)], 1, l);
            if let Some(&Far(d, n)) = r.first() {
                ep = n;
                ep_d = d;
            }
        }
        // Insert at each layer from min(level, max_level) down to 0.
        let mut eps = vec![Far(ep_d, ep)];
        for l in (0..=level.min(max_level)).rev() {
            let m_l = if l == 0 { self.m0 } else { self.params.m };
            // Another thread may already link to us at this layer, so our own
            // search can reach us at distance 0. Selecting ourselves would make
            // a self-link, and the heuristic would then reject every other
            // candidate (none is closer to us than we are), leaving a dead end.
            let cands: Vec<Far> = self
                .search_layer(q, &eps, self.params.ef_construction, l)
                .into_iter()
                .filter(|f| f.1 != id)
                .collect();
            let selected = self.select_heuristic(&cands, m_l);
            {
                // Another thread may already have added reverse links to us
                // at this layer (it found us through an upper layer), so
                // merge rather than overwrite, and prune if that overflows.
                let mut me = self.nodes[id as usize].write().unwrap();
                let list = &mut me.links[l];
                for &s in &selected {
                    if !list.contains(&s) {
                        list.push(s);
                    }
                }
                if list.len() > m_l {
                    let mut all: Vec<Far> = list
                        .iter()
                        .map(|&x| Far(self.store.dist(q, x), x))
                        .collect();
                    all.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                    *list = self.select_heuristic(&all, m_l);
                }
            }
            for &nb in &selected {
                let mut node = self.nodes[nb as usize].write().unwrap();
                let list = &mut node.links[l];
                if list.len() < m_l {
                    list.push(id);
                } else {
                    // Prune with the heuristic from the neighbour's point of view.
                    let vn = self.store.vec(nb);
                    let mut all: Vec<Far> = list
                        .iter()
                        .map(|&x| Far(self.store.dist(vn, x), x))
                        .collect();
                    all.push(Far(self.store.dist(vn, id), id));
                    all.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                    *list = self.select_heuristic(&all, m_l);
                }
            }
            if !cands.is_empty() {
                eps = cands;
            }
        }
        if level > max_level {
            let mut e = self.entry.write().unwrap();
            if level > e.1 as usize {
                *e = (id, level as u8);
            }
        }
    }
}

/// Magic and version of an index file; the version is 1 or 2.
fn read_version(r: &mut impl Read) -> std::io::Result<u32> {
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err(invalid("wrong file type"));
    }
    match read_u32(r)? {
        v @ (1 | VERSION) => Ok(v),
        v => Err(invalid(&format!(
            "unsupported version {v}, expected 1 or {VERSION}"
        ))),
    }
}

/// The fixed fields after the magic and version, the same in both versions.
struct Header {
    dim: usize,
    metric: Metric,
    m: usize,
    ef_construction: usize,
    seed: u64,
    entry: u32,
    max_level: u8,
}

impl Header {
    fn read(r: &mut impl Read) -> std::io::Result<Header> {
        Ok(Header {
            dim: read_u32(r)? as usize,
            metric: Metric::from_u8(read_u8(r)?).ok_or_else(|| invalid("bad metric"))?,
            m: read_u32(r)? as usize,
            ef_construction: read_u32(r)? as usize,
            seed: read_u64(r)?,
            entry: read_u32(r)?,
            max_level: read_u8(r)?,
        })
    }
}

/// The frozen adjacency as a file holds it.
struct Graph {
    levels: Vec<u8>,
    len0: Vec<u8>,
    adj0: Vec<u32>,
    upper: Vec<Vec<Vec<u32>>>,
}

impl Graph {
    fn read(r: &mut impl Read) -> std::io::Result<Graph> {
        let levels = read_u8s(r)?;
        let len0 = read_u8s(r)?;
        let adj0 = read_u32s(r)?;
        let n = read_u64(r)? as usize;
        // A damaged count must not reserve memory the file cannot back.
        let mut upper = Vec::with_capacity(n.min(levels.len()));
        for _ in 0..n {
            let k = read_u8(r)? as usize;
            let mut lists = Vec::with_capacity(k);
            for _ in 0..k {
                lists.push(read_u32s(r)?);
            }
            upper.push(lists);
        }
        Ok(Graph {
            levels,
            len0,
            adj0,
            upper,
        })
    }
}

/// Frozen, searchable index.
pub struct Hnsw {
    store: Store,
    params: HnswParams,
    m0: usize,
    levels: Vec<u8>,
    entry: u32,
    max_level: u8,
    /// layer-0 adjacency: node i's neighbours are `adj0[i*m0 .. i*m0 + len0[i]]`
    adj0: Vec<u32>,
    len0: Vec<u8>,
    /// upper layers: `upper[i]` has `levels[i]` lists for layers 1..=levels[i]
    upper: Vec<Vec<Vec<u32>>>,
    /// nodes the reachability repair had to link (at build or load)
    repaired: usize,
    /// nodes with no layer-0 path from the entry point before that repair
    unreachable_before_repair: usize,
    /// self-links removed at build or load (files from before the fix of the
    /// insert race may hold some)
    self_links_removed: usize,
}

impl Hnsw {
    /// Build from `n * dim` row-major f32 values.
    pub fn build(mut data: Vec<f32>, dim: usize, params: HnswParams) -> Hnsw {
        assert!(
            dim > 0 && data.len().is_multiple_of(dim),
            "data length must be a multiple of dim"
        );
        let n = data.len() / dim;
        assert!(params.m >= 2, "M must be at least 2");
        if params.metric == Metric::Cosine {
            normalize_rows(&mut data, dim);
        }
        let store = Store {
            dim,
            metric: params.metric,
            data: Floats::heap(data),
        };
        let m0 = params.m * 2;
        let ml = 1.0 / (params.m as f64).ln();
        let mut rng = rand::rngs::StdRng::seed_from_u64(params.seed);
        let levels: Vec<u8> = (0..n)
            .map(|_| {
                let u: f64 = rng.random::<f64>().max(1e-12);
                ((-u.ln() * ml).floor() as usize).min(31) as u8
            })
            .collect();
        let nodes: Vec<RwLock<NodeLinks>> = levels
            .iter()
            .map(|&l| {
                RwLock::new(NodeLinks {
                    links: (0..=l as usize)
                        .map(|k| Vec::with_capacity(if k == 0 { m0 } else { params.m }))
                        .collect(),
                })
            })
            .collect();
        let mut hnsw = Hnsw {
            store,
            params,
            m0,
            levels: levels.clone(),
            entry: 0,
            max_level: 0,
            adj0: Vec::new(),
            len0: Vec::new(),
            upper: Vec::new(),
            repaired: 0,
            unreachable_before_repair: 0,
            self_links_removed: 0,
        };
        if n == 0 {
            return hnsw;
        }
        let builder = Builder {
            store: &hnsw.store,
            params,
            m0,
            levels,
            nodes,
            entry: RwLock::new((0, hnsw.levels[0])),
        };
        // Node 0 is the initial entry point; insert the rest in parallel.
        (1..n as u32)
            .into_par_iter()
            .for_each(|i| builder.insert(i));

        let (entry, max_level) = *builder.entry.read().unwrap();
        hnsw.entry = entry;
        hnsw.max_level = max_level;
        // Freeze.
        let mut adj0 = vec![0u32; n * m0];
        let mut len0 = vec![0u8; n];
        let mut upper = Vec::with_capacity(n);
        for (i, node) in builder.nodes.into_iter().enumerate() {
            let mut links = node.into_inner().unwrap().links;
            let l0 = std::mem::take(&mut links[0]);
            len0[i] = l0.len() as u8;
            adj0[i * m0..i * m0 + l0.len()].copy_from_slice(&l0);
            links.remove(0);
            upper.push(links);
        }
        hnsw.adj0 = adj0;
        hnsw.len0 = len0;
        hnsw.upper = upper;
        hnsw.self_links_removed = hnsw.remove_self_links();
        (hnsw.unreachable_before_repair, hnsw.repaired) = hnsw.repair_reachability();
        hnsw
    }

    /// Write the frozen index (vectors and graph) to one file. The bytes go
    /// to a temporary file that is then renamed over `path`, so a process
    /// that has the old file mapped keeps reading the old bytes.
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let mut tmp_name = path.file_name().unwrap_or_default().to_os_string();
        tmp_name.push(format!(".tmp{}", std::process::id()));
        let tmp = path.with_file_name(tmp_name);
        let write = || {
            let mut f = BufWriter::with_capacity(4 << 20, File::create(&tmp)?);
            self.save_to(&mut f)?;
            f.get_ref().sync_all()
        };
        let result = write().and_then(|()| std::fs::rename(&tmp, path));
        if result.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        result
    }

    /// Write the frozen index (format version 2) to any writer: the bytes
    /// `save` puts in a file.
    pub fn save_to(&self, w: &mut impl Write) -> std::io::Result<()> {
        w.write_all(MAGIC)?;
        write_u32(w, VERSION)?;
        self.write_header(w)?;
        w.write_all(&[0u8; HEADER_PAD])?;
        write_f32s(w, &self.store.data)?; // the count, then the vectors at VECTORS_AT
        self.write_graph(w)?;
        w.flush()
    }

    fn write_header(&self, w: &mut impl Write) -> std::io::Result<()> {
        write_u32(w, self.store.dim as u32)?;
        write_u8(w, self.store.metric.to_u8())?;
        write_u32(w, self.params.m as u32)?;
        write_u32(w, self.params.ef_construction as u32)?;
        write_u64(w, self.params.seed)?;
        write_u32(w, self.entry)?;
        write_u8(w, self.max_level)
    }

    fn write_graph(&self, w: &mut impl Write) -> std::io::Result<()> {
        write_u8s(w, &self.levels)?;
        write_u8s(w, &self.len0)?;
        write_u32s(w, &self.adj0)?;
        write_u64(w, self.upper.len() as u64)?;
        for lists in &self.upper {
            write_u8(w, lists.len() as u8)?;
            for l in lists {
                write_u32s(w, l)?;
            }
        }
        Ok(())
    }

    /// The version 1 layout (graph before vectors), kept so tests can check
    /// that files written before version 2 still load.
    #[cfg(test)]
    fn save_v1_to(&self, w: &mut impl Write) -> std::io::Result<()> {
        w.write_all(MAGIC)?;
        write_u32(w, 1)?;
        self.write_header(w)?;
        self.write_graph(w)?;
        write_f32s(w, &self.store.data)?;
        w.flush()
    }

    /// Load an index file. A version 2 file is mapped: its vectors stay in
    /// the file (the page cache holds what queries touch) and only the graph
    /// is read into memory. A version 1 file is read onto the heap.
    pub fn load(path: &Path) -> std::io::Result<Hnsw> {
        let mut head = [0u8; 8];
        File::open(path)?.read_exact(&mut head)?;
        if read_version(&mut &head[..])? == 1 {
            let mut r = BufReader::with_capacity(4 << 20, File::open(path)?);
            return Self::load_from(&mut r);
        }
        // SAFETY: the map is read-only and shared; `save` never writes an
        // existing file in place (it renames a new one over it). Another
        // program truncating the file under us is outside what this guards.
        let map = Arc::new(unsafe { Mmap::map(&File::open(path)?)? });
        let truncated = || invalid("index file truncated");
        let mut r = map.get(8..).ok_or_else(truncated)?;
        let header = Header::read(&mut r)?;
        let mut count = map.get(VECTORS_AT - 8..VECTORS_AT).ok_or_else(truncated)?;
        let count = read_u64(&mut count)? as usize;
        let data = Floats::mapped(map.clone(), VECTORS_AT, count)?;
        let mut tail = &map[VECTORS_AT + count * size_of::<f32>()..];
        let graph = Graph::read(&mut tail)?;
        Self::assemble(header, graph, data)
    }

    /// Load an index from any reader of the bytes `save_to` wrote (either
    /// format version); everything lands on the heap.
    pub fn load_from(r: &mut impl BufRead) -> std::io::Result<Hnsw> {
        let version = read_version(r)?;
        let header = Header::read(r)?;
        if version == 1 {
            let graph = Graph::read(r)?;
            let data = read_f32s(r)?;
            return Self::assemble(header, graph, Floats::heap(data));
        }
        let mut pad = [0u8; HEADER_PAD];
        r.read_exact(&mut pad)?;
        let data = read_f32s(r)?;
        let graph = Graph::read(r)?;
        Self::assemble(header, graph, Floats::heap(data))
    }

    fn assemble(header: Header, graph: Graph, data: Floats) -> std::io::Result<Hnsw> {
        let Header {
            dim,
            metric,
            m,
            ef_construction,
            seed,
            entry,
            max_level,
        } = header;
        let Graph {
            levels,
            len0,
            adj0,
            upper,
        } = graph;
        let n = upper.len();
        let m0 = m * 2;
        let consistent = n == levels.len()
            && n == len0.len()
            && n.checked_mul(m0) == Some(adj0.len())
            && n.checked_mul(dim) == Some(data.len())
            && (n == 0 || (entry as usize) < n)
            && len0.iter().all(|&l| l as usize <= m0)
            && adj0.iter().all(|&j| (j as usize) < n.max(1))
            && upper.iter().flatten().flatten().all(|&j| (j as usize) < n);
        if !consistent {
            return Err(invalid("inconsistent index file"));
        }
        let mut h = Hnsw {
            store: Store { dim, metric, data },
            params: HnswParams {
                m,
                ef_construction,
                metric,
                seed,
            },
            m0,
            levels,
            entry,
            max_level,
            adj0,
            len0,
            upper,
            repaired: 0,
            unreachable_before_repair: 0,
            self_links_removed: 0,
        };
        // Files written before these passes existed may hold self-links and
        // orphans.
        h.self_links_removed = h.remove_self_links();
        (h.unreachable_before_repair, h.repaired) = h.repair_reachability();
        Ok(h)
    }

    /// True when the vectors are a window into the mapped index file, not a
    /// copy on the heap.
    pub fn vectors_mapped(&self) -> bool {
        self.store.data.is_mapped()
    }

    /// Self-links removed when this index was built or loaded.
    pub fn self_links_removed(&self) -> usize {
        self.self_links_removed
    }

    /// Drop every link from a node to itself, at every layer. A node left
    /// with no layer-0 neighbours gets links to its nearest other nodes, so a
    /// search that starts there can leave it. Returns the links dropped.
    fn remove_self_links(&mut self) -> usize {
        let n = self.len();
        let mut removed = 0;
        let mut dead = Vec::new();
        for i in 0..n {
            let s = i * self.m0;
            let len = self.len0[i] as usize;
            let kept: Vec<u32> = self.adj0[s..s + len]
                .iter()
                .copied()
                .filter(|&j| j as usize != i)
                .collect();
            if kept.len() < len {
                removed += len - kept.len();
                self.adj0[s..s + kept.len()].copy_from_slice(&kept);
                self.len0[i] = kept.len() as u8;
                if kept.is_empty() && n > 1 {
                    dead.push(i as u32);
                }
            }
            for list in &mut self.upper[i] {
                let before = list.len();
                list.retain(|&j| j as usize != i);
                removed += before - list.len();
            }
        }
        // A dead node gets its nearest `m` other nodes, not the layer-0 cap
        // m0: enough for a search to leave it. Its other slots stay free; the
        // reachability repair that runs next may fill one if it links an
        // orphan from this node.
        for u in dead {
            let q = self.store.vec(u).to_vec();
            let near: Vec<u32> = self
                .search(&q, self.m0 + 1, (self.m0 * 4).max(64))
                .into_iter()
                .map(|(id, _)| id)
                .filter(|&id| id != u)
                .take(self.params.m)
                .collect();
            let s = u as usize * self.m0;
            self.adj0[s..s + near.len()].copy_from_slice(&near);
            self.len0[u as usize] = near.len() as u8;
        }
        removed
    }

    /// Nodes with no layer-0 path from the entry point (0 after build or load).
    pub fn unreachable(&self) -> usize {
        let (reach, _) = self.reachable_from_entry();
        reach.iter().filter(|r| !**r).count()
    }

    /// Nodes the reachability repair linked when this index was built or loaded.
    pub fn repaired(&self) -> usize {
        self.repaired
    }

    /// Nodes that had no layer-0 path from the entry point when this index
    /// was built or loaded, before the repair (linking one orphan can make a
    /// whole cut-off group reachable, so this is at least `repaired`).
    pub fn unreachable_before_repair(&self) -> usize {
        self.unreachable_before_repair
    }

    /// Layer-0 reachability from the entry point, and each node's in-degree
    /// counted over edges from reachable nodes.
    fn reachable_from_entry(&self) -> (Vec<bool>, Vec<u32>) {
        let n = self.len();
        let mut reach = vec![false; n];
        let mut indeg = vec![0u32; n];
        if n > 0 {
            reach[self.entry as usize] = true;
            self.mark_reachable(&mut reach, &mut indeg, vec![self.entry]);
        }
        (reach, indeg)
    }

    fn mark_reachable(&self, reach: &mut [bool], indeg: &mut [u32], mut stack: Vec<u32>) {
        while let Some(x) = stack.pop() {
            for &nb in self.neighbors(x, 0) {
                indeg[nb as usize] += 1;
                if !reach[nb as usize] {
                    reach[nb as usize] = true;
                    stack.push(nb);
                }
            }
        }
    }

    /// Link every node with no layer-0 path from the entry point from its
    /// nearest reachable node: a free slot if that node has one, otherwise in
    /// place of its farthest neighbour that has another reachable in-link.
    /// Candidates come from a search, which only ever visits reachable nodes.
    /// Repeats until nothing is unreachable (replacing a link can, rarely, cut
    /// off a cycle); returns how many nodes were linked.
    fn repair_reachability(&mut self) -> (usize, usize) {
        let n = self.len();
        let mut linked = 0;
        let mut before = None;
        for _round in 0..16 {
            let (mut reach, mut indeg) = self.reachable_from_entry();
            before.get_or_insert_with(|| reach.iter().filter(|r| !**r).count());
            if reach.iter().all(|&r| r) {
                return (before.unwrap_or(0), linked);
            }
            for u in 0..n as u32 {
                if reach[u as usize] {
                    continue;
                }
                let q = self.store.vec(u).to_vec();
                let ef = (self.m0 * 4).max(64);
                let mut cands: Vec<u32> = self
                    .search(&q, ef, ef)
                    .into_iter()
                    .map(|(id, _)| id)
                    .filter(|&r| r != u && reach[r as usize])
                    .collect();
                if cands.is_empty() {
                    // Fall back to every reachable node, nearest first.
                    let mut all: Vec<(f32, u32)> = (0..n as u32)
                        .filter(|&r| reach[r as usize])
                        .map(|r| (self.store.dist(&q, r), r))
                        .collect();
                    all.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                    cands = all.into_iter().map(|(_, r)| r).collect();
                }
                let done = cands.iter().any(|&r| self.link(r, u, &mut indeg));
                if !done {
                    continue; // no slot anywhere this round; the next round retries
                }
                linked += 1;
                reach[u as usize] = true;
                self.mark_reachable(&mut reach, &mut indeg, vec![u]);
            }
        }
        debug_assert_eq!(
            self.unreachable(),
            0,
            "reachability repair did not converge"
        );
        (before.unwrap_or(0), linked)
    }

    /// Add the layer-0 link `r -> u`. Returns false if `r`'s list is full and
    /// every neighbour in it depends on `r` for its only reachable in-link.
    fn link(&mut self, r: u32, u: u32, indeg: &mut [u32]) -> bool {
        let s = r as usize * self.m0;
        let len = self.len0[r as usize] as usize;
        if self.neighbors(r, 0).contains(&u) {
            return false;
        }
        if len < self.m0 {
            self.adj0[s + len] = u;
            self.len0[r as usize] += 1;
            indeg[u as usize] += 1;
            return true;
        }
        let vr = self.store.vec(r);
        let victim = (0..len)
            .filter(|&j| indeg[self.adj0[s + j] as usize] >= 2)
            .max_by(|&a, &b| {
                let da = self.store.dist(vr, self.adj0[s + a]);
                let db = self.store.dist(vr, self.adj0[s + b]);
                da.total_cmp(&db)
            });
        let Some(j) = victim else { return false };
        indeg[self.adj0[s + j] as usize] -= 1;
        self.adj0[s + j] = u;
        indeg[u as usize] += 1;
        true
    }

    pub fn len(&self) -> usize {
        self.levels.len()
    }
    pub fn is_empty(&self) -> bool {
        self.levels.is_empty()
    }
    pub fn dim(&self) -> usize {
        self.store.dim
    }
    pub fn max_level(&self) -> usize {
        self.max_level as usize
    }
    pub fn params(&self) -> HnswParams {
        self.params
    }

    /// Approximate bytes of vectors plus graph. The vectors are counted
    /// whether they are on the heap or mapped from the file
    /// ([`vectors_mapped`](Self::vectors_mapped)), so for a mapped index this
    /// is not heap use: the page cache decides how much of them is resident.
    pub fn memory_bytes(&self) -> usize {
        let vecs = self.store.data.len() * 4;
        let g0 = self.adj0.len() * 4 + self.len0.len();
        let gu: usize = self
            .upper
            .iter()
            .map(|ls| ls.iter().map(|l| l.len() * 4).sum::<usize>())
            .sum();
        vecs + g0 + gu
    }

    #[inline]
    fn neighbors(&self, node: u32, layer: usize) -> &[u32] {
        if layer == 0 {
            let s = node as usize * self.m0;
            &self.adj0[s..s + self.len0[node as usize] as usize]
        } else {
            self.upper[node as usize]
                .get(layer - 1)
                .map(|v| v.as_slice())
                .unwrap_or(&[])
        }
    }

    fn search_layer(
        &self,
        q: &[f32],
        ep: Far,
        ef: usize,
        layer: usize,
        visited: &mut Visited,
    ) -> BinaryHeap<Far> {
        let mut cands: BinaryHeap<Near> = BinaryHeap::with_capacity(ef * 2);
        let mut results: BinaryHeap<Far> = BinaryHeap::with_capacity(ef + 1);
        visited.insert(ep.1);
        cands.push(Near(ep.0, ep.1));
        results.push(ep);
        while let Some(Near(d, c)) = cands.pop() {
            let worst = results.peek().map(|f| f.0).unwrap_or(f32::INFINITY);
            if d > worst && results.len() >= ef {
                break;
            }
            for &nb in self.neighbors(c, layer) {
                if !visited.insert(nb) {
                    continue;
                }
                let dn = self.store.dist(q, nb);
                let worst = results.peek().map(|f| f.0).unwrap_or(f32::INFINITY);
                if results.len() < ef || dn < worst {
                    cands.push(Near(dn, nb));
                    results.push(Far(dn, nb));
                    if results.len() > ef {
                        results.pop();
                    }
                }
            }
        }
        results
    }

    /// k nearest neighbours of `q` with beam width `ef` (clamped to >= k).
    /// Returns `(id, distance)` nearest first.
    pub fn search(&self, q: &[f32], k: usize, ef: usize) -> Vec<(u32, f32)> {
        if self.is_empty() || k == 0 {
            return Vec::new();
        }
        assert_eq!(q.len(), self.store.dim, "query dimension mismatch");
        let qn: Vec<f32>;
        let q = if self.params.metric == Metric::Cosine {
            let n = dot(q, q).sqrt();
            qn = if n > 0.0 {
                q.iter().map(|x| x / n).collect()
            } else {
                q.to_vec()
            };
            &qn[..]
        } else {
            q
        };
        let ef = ef.max(k);
        let mut visited = Visited::new(self.len());
        let mut ep = Far(self.store.dist(q, self.entry), self.entry);
        for l in (1..=self.max_level as usize).rev() {
            // Greedy: ef = 1.
            let mut changed = true;
            while changed {
                changed = false;
                for &nb in self.neighbors(ep.1, l) {
                    let d = self.store.dist(q, nb);
                    if d < ep.0 {
                        ep = Far(d, nb);
                        changed = true;
                    }
                }
            }
        }
        let results = self.search_layer(q, ep, ef, 0, &mut visited);
        let mut v: Vec<(u32, f32)> = results.into_iter().map(|Far(d, i)| (i, d)).collect();
        v.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        v.truncate(k);
        v
    }

    /// Exact k nearest neighbours by brute force (used for recall ground truth).
    pub fn brute_force(&self, q: &[f32], k: usize) -> Vec<(u32, f32)> {
        let qn: Vec<f32>;
        let q = if self.params.metric == Metric::Cosine {
            let n = dot(q, q).sqrt();
            qn = if n > 0.0 {
                q.iter().map(|x| x / n).collect()
            } else {
                q.to_vec()
            };
            &qn[..]
        } else {
            q
        };
        let mut heap: BinaryHeap<Far> = BinaryHeap::with_capacity(k + 1);
        for i in 0..self.len() as u32 {
            let d = self.store.dist(q, i);
            if heap.len() < k {
                heap.push(Far(d, i));
            } else if let Some(top) = heap.peek()
                && d < top.0
            {
                heap.pop();
                heap.push(Far(d, i));
            }
        }
        let mut v: Vec<(u32, f32)> = heap.into_iter().map(|Far(d, i)| (i, d)).collect();
        v.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random_data(n: usize, dim: usize, seed: u64) -> Vec<f32> {
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        (0..n * dim).map(|_| rng.random::<f32>() - 0.5).collect()
    }

    /// Standard-normal data (Box-Muller, as numpy's standard_normal).
    fn gaussian_data(n: usize, dim: usize, seed: u64) -> Vec<f32> {
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        (0..n * dim)
            .map(|_| {
                let (u1, u2): (f32, f32) = (rng.random::<f32>().max(1e-12), rng.random());
                (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
            })
            .collect()
    }

    fn self_recall(idx: &Hnsw, ef: usize) -> usize {
        (0..idx.len() as u32)
            .filter(|&i| idx.search(idx.store.vec(i), 1, ef)[0].0 == i)
            .count()
    }

    /// Gaussian data in 48 dimensions leaves a few orphans per build without
    /// the repair (the Python self-recall test found 1-12 per 3,000 points).
    /// The parallel build is nondeterministic, so this asserts only the
    /// property it is about; search quality is tested on a deterministic
    /// build below.
    #[test]
    fn every_node_is_reachable_after_parallel_builds() {
        let (n, dim) = (3000, 48);
        let data = gaussian_data(n, dim, 0);
        let mut repaired = 0;
        for metric in [Metric::L2, Metric::Cosine] {
            for _ in 0..10 {
                let p = HnswParams {
                    metric,
                    ..HnswParams::default()
                };
                let idx = Hnsw::build(data.clone(), dim, p);
                assert_eq!(idx.unreachable(), 0);
                repaired += idx.repaired();
                assert!(idx.unreachable_before_repair() >= idx.repaired());
            }
        }
        // the builds did leave orphans, so the repair was exercised
        assert!(repaired > 0);
    }

    /// Search quality on a build that replays exactly: one thread inserts in
    /// order, and levels come from the seed, so the graph is the same every run.
    #[test]
    fn single_threaded_build_is_deterministic_and_finds_itself() {
        let (n, dim) = (3000, 48);
        let data = gaussian_data(n, dim, 0);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        for metric in [Metric::L2, Metric::Cosine] {
            let p = HnswParams {
                metric,
                ..HnswParams::default()
            };
            let a = pool.install(|| Hnsw::build(data.clone(), dim, p));
            let b = pool.install(|| Hnsw::build(data.clone(), dim, p));
            // the same graph, not just the same summary numbers
            assert_eq!(a.entry, b.entry);
            assert_eq!(a.max_level(), b.max_level());
            assert_eq!(a.len0, b.len0);
            assert_eq!(a.adj0, b.adj0);
            assert_eq!(a.upper, b.upper);
            let found = self_recall(&a, 64);
            assert_eq!(found, self_recall(&b, 64));
            assert_eq!(a.unreachable(), 0);
            assert!(
                found as f64 / n as f64 >= 0.99,
                "{metric:?}: {found} of {n}"
            );
        }
    }

    #[test]
    fn repair_links_a_cut_off_node_and_load_repairs_old_files() {
        let (n, dim) = (800, 8);
        let mut idx = Hnsw::build(random_data(n, dim, 4), dim, HnswParams::default());
        assert_eq!(idx.unreachable(), 0);
        // Cut node 7 off by hand: remove every layer-0 link into it.
        let target = 7u32;
        for r in 0..n {
            let s = r * idx.m0;
            let len = idx.len0[r] as usize;
            let kept: Vec<u32> = idx.adj0[s..s + len]
                .iter()
                .copied()
                .filter(|&x| x != target)
                .collect();
            idx.adj0[s..s + kept.len()].copy_from_slice(&kept);
            idx.len0[r] = kept.len() as u8;
        }
        if idx.entry == target {
            return; // nothing to cut off from itself
        }
        assert!(idx.unreachable() >= 1);
        let dir = std::env::temp_dir().join(format!("hnsw-orphan-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("i.hnsw");
        idx.save(&path).unwrap();
        let loaded = Hnsw::load(&path).unwrap();
        assert_eq!(loaded.unreachable(), 0);
        assert!(loaded.repaired() >= 1);
        assert!(loaded.unreachable_before_repair() >= loaded.repaired());
        assert_eq!(loaded.search(loaded.store.vec(target), 1, 64)[0].0, target);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn distances_match_naive() {
        let a: Vec<f32> = (0..37).map(|i| i as f32 * 0.1).collect();
        let b: Vec<f32> = (0..37).map(|i| (37 - i) as f32 * 0.05).collect();
        let naive_dot: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        let naive_l2: f32 = a.iter().zip(&b).map(|(x, y)| (x - y) * (x - y)).sum();
        assert!((dot(&a, &b) - naive_dot).abs() < 1e-3);
        assert!((l2_sq(&a, &b) - naive_l2).abs() < 1e-3);
    }

    #[test]
    fn recall_on_random_vectors_is_high() {
        let (n, dim) = (5000, 32);
        let data = random_data(n, dim, 1);
        let idx = Hnsw::build(data.clone(), dim, HnswParams::default());
        assert_eq!(idx.len(), n);
        let queries = random_data(100, dim, 2);
        let mut hits = 0;
        for q in queries.chunks(dim) {
            let truth: Vec<u32> = idx.brute_force(q, 10).into_iter().map(|x| x.0).collect();
            let got = idx.search(q, 10, 64);
            assert_eq!(got.len(), 10);
            hits += got.iter().filter(|(i, _)| truth.contains(i)).count();
        }
        let recall = hits as f32 / 1000.0;
        assert!(recall > 0.9, "recall@10 = {recall}");
    }

    #[test]
    fn l2_metric_finds_exact_self() {
        let (n, dim) = (1000, 16);
        let data = random_data(n, dim, 3);
        let idx = Hnsw::build(
            data.clone(),
            dim,
            HnswParams {
                metric: Metric::L2,
                ..Default::default()
            },
        );
        for i in [0usize, 17, 999] {
            let q = &data[i * dim..(i + 1) * dim];
            let got = idx.search(q, 1, 32);
            assert_eq!(got[0].0 as usize, i);
            assert!(got[0].1.abs() < 1e-6);
        }
    }

    #[test]
    fn layer0_degree_bounded_by_2m() {
        let dim = 8;
        let idx = Hnsw::build(
            random_data(2000, dim, 4),
            dim,
            HnswParams {
                m: 4,
                ..Default::default()
            },
        );
        assert!(idx.len0.iter().all(|&l| l as usize <= 8));
        assert!(idx.max_level() >= 1);
    }

    #[test]
    fn save_and_load_round_trip() {
        let dim = 24;
        let data = random_data(1500, dim, 9);
        let idx = Hnsw::build(
            data.clone(),
            dim,
            HnswParams {
                m: 8,
                ..Default::default()
            },
        );
        let dir = std::env::temp_dir().join(format!("searchcore-hnsw-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("g.hnsw");
        idx.save(&path).unwrap();
        let back = Hnsw::load(&path).unwrap();
        assert!(back.vectors_mapped() && !idx.vectors_mapped());
        assert_eq!(back.len(), idx.len());
        assert_eq!(back.max_level(), idx.max_level());
        assert_eq!(back.memory_bytes(), idx.memory_bytes());
        for q in random_data(20, dim, 10).chunks(dim) {
            assert_eq!(back.search(q, 5, 32), idx.search(q, 5, 32));
        }
        // The vectors sit at the fixed offset, bit for bit.
        let bytes = std::fs::read(&path).unwrap();
        let first = &bytes[VECTORS_AT..VECTORS_AT + 4 * dim];
        let want: Vec<u8> = idx
            .store
            .vec(0)
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        assert_eq!(first, &want[..]);
        // Saving again over a file that is mapped replaces it by rename: the
        // loaded index keeps answering from the bytes it mapped.
        let other = Hnsw::build(random_data(700, dim, 11), dim, HnswParams::default());
        other.save(&path).unwrap();
        for q in random_data(20, dim, 10).chunks(dim) {
            assert_eq!(back.search(q, 5, 32), idx.search(q, 5, 32));
        }
        assert_eq!(Hnsw::load(&path).unwrap().len(), 700);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1); // no temporary left
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn version_1_files_still_load_and_damaged_files_are_errors() {
        let dim = 24;
        let idx = Hnsw::build(
            random_data(900, dim, 9),
            dim,
            HnswParams {
                m: 8,
                ..Default::default()
            },
        );
        let dir = std::env::temp_dir().join(format!("searchcore-hnsw-v1-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("g.hnsw");
        let mut v1 = Vec::new();
        idx.save_v1_to(&mut v1).unwrap();
        std::fs::write(&path, &v1).unwrap();
        let from_file = Hnsw::load(&path).unwrap();
        let from_bytes = Hnsw::load_from(&mut &v1[..]).unwrap();
        assert!(!from_file.vectors_mapped() && !from_bytes.vectors_mapped());
        for q in random_data(20, dim, 10).chunks(dim) {
            assert_eq!(from_file.search(q, 5, 32), idx.search(q, 5, 32));
            assert_eq!(from_bytes.search(q, 5, 32), idx.search(q, 5, 32));
        }

        let mut v2 = Vec::new();
        idx.save_to(&mut v2).unwrap();
        let load = |bytes: &[u8]| {
            std::fs::write(&path, bytes).unwrap();
            Hnsw::load(&path)
        };
        assert!(load(&v2).is_ok());
        // Cut short anywhere: inside the header, the vectors or the graph.
        for cut in [3, 8, 40, VECTORS_AT, VECTORS_AT + 100, v2.len() - 5] {
            assert!(load(&v2[..cut]).is_err(), "cut at {cut}");
            assert!(Hnsw::load_from(&mut &v2[..cut]).is_err(), "cut at {cut}");
        }
        // A wrong magic, an unknown version, a vector count that runs past the
        // end of the file, and a neighbour id that is not a node.
        let mut bad = v2.clone();
        bad[0] = b'X';
        assert!(load(&bad).is_err());
        let mut bad = v2.clone();
        bad[4] = 9;
        assert!(load(&bad).is_err());
        let mut bad = v2.clone();
        bad[VECTORS_AT - 8..VECTORS_AT].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(load(&bad).is_err());
        let mut bad = v2.clone();
        let adj0_at = VECTORS_AT + 4 * dim * 900 + 2 * (8 + 900) + 8;
        bad[adj0_at..adj0_at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(load(&bad).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Every consistency check in `assemble`: a file whose header or graph
    /// does not fit its own node count is refused, whichever part is off.
    #[test]
    fn a_graph_that_does_not_fit_its_nodes_is_refused() {
        let dim = 8;
        let idx = Hnsw::build(
            random_data(600, dim, 3),
            dim,
            HnswParams {
                m: 4,
                ..Default::default()
            },
        );
        let mut good = Vec::new();
        idx.save_to(&mut good).unwrap();
        let n = 600u32;
        let damaged = |damage: &dyn Fn(&mut Hnsw)| {
            let mut h = Hnsw::load_from(&mut &good[..]).unwrap();
            damage(&mut h);
            let mut bytes = Vec::new();
            h.save_to(&mut bytes).unwrap();
            Hnsw::load_from(&mut &bytes[..])
        };
        assert!(damaged(&|_| {}).is_ok());
        assert!(
            damaged(&|h| h.entry = n).is_err(),
            "entry point one past the nodes"
        );
        assert!(
            damaged(&|h| h.entry = n + 77).is_err(),
            "entry point far out"
        );
        assert!(
            damaged(&|h| h.len0[5] = (h.m0 + 1) as u8).is_err(),
            "list longer than m0"
        );
        assert!(
            damaged(&|h| h.adj0[0] = n).is_err(),
            "layer-0 neighbour one past the nodes"
        );
        let upper_node = (0..n as usize).find(|&i| !idx.upper[i].is_empty()).unwrap();
        assert!(
            damaged(&|h| h.upper[upper_node][0].push(n)).is_err(),
            "upper-layer neighbour that is not a node"
        );
        assert!(
            damaged(&|h| {
                let mut more = h.store.data.to_vec();
                more.extend(std::iter::repeat_n(0.0, dim));
                h.store.data = Floats::heap(more);
            })
            .is_err(),
            "one vector more than nodes"
        );
    }

    /// The bytes twin of `save_and_load_round_trip`: `save_to` / `load_from`
    /// with no file involved.
    #[test]
    fn save_to_and_load_from_round_trip() {
        let dim = 24;
        let idx = Hnsw::build(
            random_data(1500, dim, 9),
            dim,
            HnswParams {
                m: 8,
                ..Default::default()
            },
        );
        let mut bytes = Vec::new();
        idx.save_to(&mut bytes).unwrap();
        let back = Hnsw::load_from(&mut &bytes[..]).unwrap();
        assert!(!back.vectors_mapped());
        assert_eq!(back.len(), idx.len());
        assert_eq!(back.max_level(), idx.max_level());
        assert_eq!(back.memory_bytes(), idx.memory_bytes());
        for q in random_data(20, dim, 10).chunks(dim) {
            assert_eq!(back.search(q, 5, 32), idx.search(q, 5, 32));
        }
        assert!(Hnsw::load_from(&mut &bytes[..bytes.len() - 5]).is_err());
    }

    #[test]
    fn empty_and_single() {
        let e = Hnsw::build(vec![], 4, HnswParams::default());
        assert!(e.search(&[1.0, 0.0, 0.0, 0.0], 5, 10).is_empty());
        let s = Hnsw::build(vec![1.0, 0.0, 0.0, 0.0], 4, HnswParams::default());
        assert_eq!(s.search(&[1.0, 0.0, 0.0, 0.0], 5, 10), vec![(0, 0.0)]);
    }

    fn self_links(idx: &Hnsw) -> usize {
        (0..idx.len() as u32)
            .map(|i| {
                (0..=idx.levels[i as usize] as usize)
                    .filter(|&l| idx.neighbors(i, l).contains(&i))
                    .count()
            })
            .sum()
    }

    /// The parallel insert race that let a node select itself (another
    /// thread's reverse link made it reachable from its own search at
    /// distance 0) showed up in about 1 build in 8 of this data, and as a
    /// query that returned 1 result instead of 10 in about 1 in 40.
    #[test]
    fn parallel_builds_have_no_self_links_and_full_results() {
        let (n, dim) = (5000, 32);
        let data = random_data(n, dim, 1);
        let queries = random_data(100, dim, 2);
        for _ in 0..30 {
            let idx = Hnsw::build(data.clone(), dim, HnswParams::default());
            assert_eq!(self_links(&idx), 0);
            assert_eq!(idx.self_links_removed(), 0, "the build made a self-link");
            for q in queries.chunks(dim) {
                assert_eq!(idx.search(q, 10, 64).len(), 10);
            }
        }
    }

    #[test]
    fn load_removes_self_links_from_old_files() {
        let (n, dim) = (800, 8);
        let mut idx = Hnsw::build(random_data(n, dim, 5), dim, HnswParams::default());
        // As the race left it: a node whose only layer-0 neighbour is itself,
        // and an upper-layer node that also lists itself.
        let a = 11u32;
        idx.adj0[a as usize * idx.m0] = a;
        idx.len0[a as usize] = 1;
        let b = (0..n as u32)
            .find(|&i| idx.levels[i as usize] >= 1 && i != a)
            .unwrap();
        idx.upper[b as usize][0].push(b);
        assert_eq!(self_links(&idx), 2);
        let dir = std::env::temp_dir().join(format!("hnsw-selflinks-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("old.hnsw");
        idx.save(&path).unwrap();
        let back = Hnsw::load(&path).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(back.self_links_removed(), 2);
        assert_eq!(self_links(&back), 0);
        assert!(!back.neighbors(a, 0).is_empty());
        assert_eq!(back.unreachable(), 0);
        // a search that starts at the former dead end gets out of it
        assert_eq!(back.search(back.store.vec(a), 10, 64).len(), 10);
    }

    /// A search returns min(k, n) hits, for every metric, small and odd sizes
    /// included (one node, a top layer with one node, k above n).
    #[test]
    fn search_returns_min_k_n_hits() {
        for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
            for (n, seed) in [(1, 3), (2, 4), (7, 5), (31, 6), (200, 7), (1500, 8)] {
                let dim = 12;
                let p = HnswParams {
                    metric,
                    ..HnswParams::default()
                };
                let idx = Hnsw::build(random_data(n, dim, seed), dim, p);
                let queries = random_data(20, dim, seed + 100);
                for q in queries.chunks(dim) {
                    for k in [1, 5, 10, 50] {
                        for ef in [1, 16, 64] {
                            let got = idx.search(q, k, ef);
                            assert_eq!(got.len(), k.min(n), "{metric:?} n={n} k={k} ef={ef}");
                        }
                    }
                }
            }
        }
    }
}
