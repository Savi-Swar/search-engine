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

use crate::io::*;
use rand::RngExt;
use rand::SeedableRng;
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::path::Path;
use std::sync::RwLock;

const MAGIC: &[u8; 4] = b"SEHN";
const VERSION: u32 = 1;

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

/// Everything shared by the builder and the frozen index.
struct Store {
    dim: usize,
    metric: Metric,
    data: Vec<f32>,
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
            let cands = self.search_layer(q, &eps, self.params.ef_construction, l);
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
            eps = cands;
        }
        if level > max_level {
            let mut e = self.entry.write().unwrap();
            if level > e.1 as usize {
                *e = (id, level as u8);
            }
        }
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
            data,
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
        hnsw
    }

    /// Write the frozen index (vectors and graph) to one file.
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let mut w = BufWriter::with_capacity(4 << 20, File::create(path)?);
        w.write_all(MAGIC)?;
        write_u32(&mut w, VERSION)?;
        write_u32(&mut w, self.store.dim as u32)?;
        write_u8(&mut w, self.store.metric.to_u8())?;
        write_u32(&mut w, self.params.m as u32)?;
        write_u32(&mut w, self.params.ef_construction as u32)?;
        write_u64(&mut w, self.params.seed)?;
        write_u32(&mut w, self.entry)?;
        write_u8(&mut w, self.max_level)?;
        write_u8s(&mut w, &self.levels)?;
        write_u8s(&mut w, &self.len0)?;
        write_u32s(&mut w, &self.adj0)?;
        write_u64(&mut w, self.upper.len() as u64)?;
        for lists in &self.upper {
            write_u8(&mut w, lists.len() as u8)?;
            for l in lists {
                write_u32s(&mut w, l)?;
            }
        }
        write_f32s(&mut w, &self.store.data)?;
        w.flush()
    }

    pub fn load(path: &Path) -> std::io::Result<Hnsw> {
        let bad = |m: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, m.to_string());
        let mut r = BufReader::with_capacity(4 << 20, File::open(path)?);
        check_magic(&mut r, MAGIC, VERSION)?;
        let dim = read_u32(&mut r)? as usize;
        let metric = Metric::from_u8(read_u8(&mut r)?).ok_or_else(|| bad("bad metric"))?;
        let m = read_u32(&mut r)? as usize;
        let ef_construction = read_u32(&mut r)? as usize;
        let seed = read_u64(&mut r)?;
        let entry = read_u32(&mut r)?;
        let max_level = read_u8(&mut r)?;
        let levels = read_u8s(&mut r)?;
        let len0 = read_u8s(&mut r)?;
        let adj0 = read_u32s(&mut r)?;
        let n = read_u64(&mut r)? as usize;
        let mut upper = Vec::with_capacity(n);
        for _ in 0..n {
            let k = read_u8(&mut r)? as usize;
            let mut lists = Vec::with_capacity(k);
            for _ in 0..k {
                lists.push(read_u32s(&mut r)?);
            }
            upper.push(lists);
        }
        let data = read_f32s(&mut r)?;
        let m0 = m * 2;
        if n != levels.len() || n != len0.len() || adj0.len() != n * m0 || data.len() != n * dim {
            return Err(bad("inconsistent index file"));
        }
        Ok(Hnsw {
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
        })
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

    /// Approximate bytes used by vectors plus graph.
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
        assert_eq!(back.len(), idx.len());
        assert_eq!(back.max_level(), idx.max_level());
        assert_eq!(back.memory_bytes(), idx.memory_bytes());
        for q in random_data(20, dim, 10).chunks(dim) {
            assert_eq!(back.search(q, 5, 32), idx.search(q, 5, 32));
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn empty_and_single() {
        let e = Hnsw::build(vec![], 4, HnswParams::default());
        assert!(e.search(&[1.0, 0.0, 0.0, 0.0], 5, 10).is_empty());
        let s = Hnsw::build(vec![1.0, 0.0, 0.0, 0.0], 4, HnswParams::default());
        assert_eq!(s.search(&[1.0, 0.0, 0.0, 0.0], 5, 10), vec![(0, 0.0)]);
    }
}
