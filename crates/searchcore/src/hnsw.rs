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
/// starting at byte `VECTORS_AT`, graph. Version 3: version 2 with the
/// padding's first byte naming the storage (`Storage`) and the next four the
/// int8 scale; written only for float16 and int8, so a float32 index still
/// writes the same version 2 bytes it always did.
const VERSION: u32 = 2;
const VERSION_QUANT: u32 = 3;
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

/// Which float32 distance kernel `dot` and `l2_sq` run. Picked once per
/// process: the widest one this CPU has (AVX-512, else AVX2 with FMA, on
/// x86_64), or the one `SE_HNSW_KERNEL` names (`portable`, `avx2`,
/// `avx512`), so one binary can time them against each other. A named kernel
/// the CPU lacks falls back to the best it has. Graph build and search use
/// it; brute force (`Hnsw::brute_force`, `brute_force_batch`) always uses the
/// portable kernel, so exact answers, recall ground truth and the served
/// ranker's dense features stay bit for bit what they were before these
/// kernels, whatever the CPU. The SIMD kernels sum in another order (with
/// fused multiply-adds), so their distances can differ from the portable
/// kernel's in the last bits; `tests::every_kernel_is_within_the_summation_bound`
/// states by how much.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    Portable = 1,
    Avx2 = 2,
    Avx512 = 3,
}

static KERNEL: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

impl Kernel {
    pub fn name(self) -> &'static str {
        match self {
            Kernel::Portable => "portable",
            Kernel::Avx2 => "avx2",
            Kernel::Avx512 => "avx512",
        }
    }
    /// The CPU features kernel `self` runs on, spelled as /proc/cpuinfo
    /// spells them. A table, so a test pins it on any CPU: on one that has
    /// every feature, checking the wrong one gives the same answer.
    pub const fn needs(self) -> &'static [&'static str] {
        match self {
            Kernel::Portable => &[],
            Kernel::Avx2 => &["avx2", "fma"],
            Kernel::Avx512 => &["avx512f"],
        }
    }
    /// Whether this CPU has the instructions kernel `self` runs. The x86
    /// kernels are `unsafe` to call without them; this is the one check
    /// every dispatch rests on (`is_x86_feature_detected!` caches its answer,
    /// so a call is a few loads and bit tests; the dispatch calls it only in
    /// debug builds, and `current` caches its choice).
    #[inline]
    pub fn usable(self) -> bool {
        self.needs().iter().all(|f| cpu_has(f))
    }
    /// The kernels this CPU can run, narrowest first.
    pub fn available() -> Vec<Kernel> {
        [Kernel::Portable, Kernel::Avx2, Kernel::Avx512]
            .into_iter()
            .filter(|k| k.usable())
            .collect()
    }
    fn choose(requested: Option<&str>) -> Kernel {
        Kernel::choose_from(&Kernel::available(), requested)
    }
    /// The kernel `requested` names if it is in `avail`, else the last
    /// (widest) of `avail`, which always holds `Portable`. Split from
    /// `choose` so a test can stand in for a CPU without AVX-512 or AVX2.
    fn choose_from(avail: &[Kernel], requested: Option<&str>) -> Kernel {
        let best = *avail.last().unwrap();
        match requested {
            Some(name) => avail
                .iter()
                .copied()
                .find(|k| k.name() == name)
                .unwrap_or(best),
            None => best,
        }
    }
    /// The kernel in use (chosen on first call).
    #[inline]
    pub fn current() -> Kernel {
        use std::sync::atomic::Ordering::Relaxed;
        match KERNEL.load(Relaxed) {
            1 => Kernel::Portable,
            2 => Kernel::Avx2,
            3 => Kernel::Avx512,
            _ => {
                let k = Kernel::choose(std::env::var("SE_HNSW_KERNEL").ok().as_deref());
                KERNEL.store(k as u8, Relaxed);
                k
            }
        }
    }
}

/// Whether this CPU has x86 feature `f`: one `is_x86_feature_detected!` per
/// name `Kernel::needs` uses; any other name, and every name off x86, is
/// false.
#[inline]
fn cpu_has(f: &str) -> bool {
    match f {
        #[cfg(target_arch = "x86_64")]
        "avx2" => is_x86_feature_detected!("avx2"),
        #[cfg(target_arch = "x86_64")]
        "fma" => is_x86_feature_detected!("fma"),
        #[cfg(target_arch = "x86_64")]
        "avx512f" => is_x86_feature_detected!("avx512f"),
        _ => false,
    }
}

/// Inner product with kernel `k`. Private: `k` must be one this CPU can
/// run (`Kernel::current()`, `Kernel::Portable` or an entry of
/// `Kernel::available()`, which are all `usable`); a debug build checks it.
#[inline]
fn dot_k(k: Kernel, a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    debug_assert!(k.usable());
    match k {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `k` is `Avx512` only when `usable` saw `avx512f` on this CPU
        // (the contract above); the kernel reads `min(a.len(), b.len())` values.
        Kernel::Avx512 => unsafe { x86::dot_avx512(a, b) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: as above, with `avx2` and `fma`.
        Kernel::Avx2 => unsafe { x86::dot_avx2(a, b) },
        _ => dot_portable(a, b),
    }
}

/// Squared L2 distance with kernel `k`; the contract of `dot_k`.
#[inline]
fn l2_k(k: Kernel, a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    debug_assert!(k.usable());
    match k {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: as in `dot_k`.
        Kernel::Avx512 => unsafe { x86::l2_avx512(a, b) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: as in `dot_k`, with `avx2` and `fma`.
        Kernel::Avx2 => unsafe { x86::l2_avx2(a, b) },
        _ => l2_portable(a, b),
    }
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    dot_k(Kernel::current(), a, b)
}

#[cfg(test)]
#[inline]
fn l2_sq(a: &[f32], b: &[f32]) -> f32 {
    l2_k(Kernel::current(), a, b)
}

/// Eight lanes at a time; LLVM vectorises this to whatever the build target
/// has (NEON on Apple silicon, SSE2 in a default x86_64 build).
#[inline]
fn dot_portable(a: &[f32], b: &[f32]) -> f32 {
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
fn l2_portable(a: &[f32], b: &[f32]) -> f32 {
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

/// AVX2+FMA and AVX-512 kernels: several independent accumulators so the
/// fused multiply-adds overlap, one horizontal sum at the end, a scalar tail.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    /// Sum of the eight lanes. No memory access: safe to call from code that
    /// has the same features enabled.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn hsum256(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps::<1>(s, s));
        _mm_cvtss_f32(s)
    }

    #[target_feature(enable = "avx2,fma")]
    /// # Safety
    ///
    /// The CPU must have `avx2` and `fma` (`Kernel::Avx2.usable()`). The slices may
    /// differ in length; only the first `min(a.len(), b.len())` values are read.
    pub unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
        // SAFETY: the CPU has the features (the contract above). Every
        // vector load reads `8` floats at an offset `o` with
        // `o + 8 <= n`, and the scalar tail reads `i < n`, where `n` is the
        // shorter slice's length, so no read leaves either slice; `loadu`
        // needs no alignment.
        unsafe {
            let n = a.len().min(b.len());
            let (pa, pb) = (a.as_ptr(), b.as_ptr());
            let mut acc = [_mm256_setzero_ps(); 4];
            let mut i = 0;
            while i + 32 <= n {
                for (j, a) in acc.iter_mut().enumerate() {
                    let o = i + 8 * j;
                    *a =
                        _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(o)), _mm256_loadu_ps(pb.add(o)), *a);
                }
                i += 32;
            }
            while i + 8 <= n {
                acc[0] = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i)),
                    _mm256_loadu_ps(pb.add(i)),
                    acc[0],
                );
                i += 8;
            }
            let v = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
            let mut s = hsum256(v);
            while i < n {
                s += *pa.add(i) * *pb.add(i);
                i += 1;
            }
            s
        }
    }

    #[target_feature(enable = "avx2,fma")]
    /// # Safety
    ///
    /// The CPU must have `avx2` and `fma` (`Kernel::Avx2.usable()`). The slices may
    /// differ in length; only the first `min(a.len(), b.len())` values are read.
    pub unsafe fn l2_avx2(a: &[f32], b: &[f32]) -> f32 {
        // SAFETY: the CPU has the features (the contract above). Every
        // vector load reads `8` floats at an offset `o` with
        // `o + 8 <= n`, and the scalar tail reads `i < n`, where `n` is the
        // shorter slice's length, so no read leaves either slice; `loadu`
        // needs no alignment.
        unsafe {
            let n = a.len().min(b.len());
            let (pa, pb) = (a.as_ptr(), b.as_ptr());
            let mut acc = [_mm256_setzero_ps(); 4];
            let mut i = 0;
            while i + 32 <= n {
                for (j, a) in acc.iter_mut().enumerate() {
                    let o = i + 8 * j;
                    let d = _mm256_sub_ps(_mm256_loadu_ps(pa.add(o)), _mm256_loadu_ps(pb.add(o)));
                    *a = _mm256_fmadd_ps(d, d, *a);
                }
                i += 32;
            }
            while i + 8 <= n {
                let d = _mm256_sub_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)));
                acc[0] = _mm256_fmadd_ps(d, d, acc[0]);
                i += 8;
            }
            let v = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
            let mut s = hsum256(v);
            while i < n {
                let d = *pa.add(i) - *pb.add(i);
                s += d * d;
                i += 1;
            }
            s
        }
    }

    #[target_feature(enable = "avx512f")]
    /// # Safety
    ///
    /// The CPU must have `avx512f` (`Kernel::Avx512.usable()`). The slices may
    /// differ in length; only the first `min(a.len(), b.len())` values are read.
    pub unsafe fn dot_avx512(a: &[f32], b: &[f32]) -> f32 {
        // SAFETY: the CPU has the features (the contract above). Every
        // vector load reads `16` floats at an offset `o` with
        // `o + 16 <= n`, and the scalar tail reads `i < n`, where `n` is the
        // shorter slice's length, so no read leaves either slice; `loadu`
        // needs no alignment.
        unsafe {
            let n = a.len().min(b.len());
            let (pa, pb) = (a.as_ptr(), b.as_ptr());
            let mut acc0 = _mm512_setzero_ps();
            let mut acc1 = _mm512_setzero_ps();
            let mut i = 0;
            while i + 32 <= n {
                acc0 =
                    _mm512_fmadd_ps(_mm512_loadu_ps(pa.add(i)), _mm512_loadu_ps(pb.add(i)), acc0);
                acc1 = _mm512_fmadd_ps(
                    _mm512_loadu_ps(pa.add(i + 16)),
                    _mm512_loadu_ps(pb.add(i + 16)),
                    acc1,
                );
                i += 32;
            }
            if i + 16 <= n {
                acc0 =
                    _mm512_fmadd_ps(_mm512_loadu_ps(pa.add(i)), _mm512_loadu_ps(pb.add(i)), acc0);
                i += 16;
            }
            let mut s = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
            while i < n {
                s += *pa.add(i) * *pb.add(i);
                i += 1;
            }
            s
        }
    }

    #[target_feature(enable = "avx512f")]
    /// # Safety
    ///
    /// The CPU must have `avx512f` (`Kernel::Avx512.usable()`). The slices may
    /// differ in length; only the first `min(a.len(), b.len())` values are read.
    pub unsafe fn l2_avx512(a: &[f32], b: &[f32]) -> f32 {
        // SAFETY: the CPU has the features (the contract above). Every
        // vector load reads `16` floats at an offset `o` with
        // `o + 16 <= n`, and the scalar tail reads `i < n`, where `n` is the
        // shorter slice's length, so no read leaves either slice; `loadu`
        // needs no alignment.
        unsafe {
            let n = a.len().min(b.len());
            let (pa, pb) = (a.as_ptr(), b.as_ptr());
            let mut acc0 = _mm512_setzero_ps();
            let mut acc1 = _mm512_setzero_ps();
            let mut i = 0;
            while i + 32 <= n {
                let d0 = _mm512_sub_ps(_mm512_loadu_ps(pa.add(i)), _mm512_loadu_ps(pb.add(i)));
                let d1 = _mm512_sub_ps(
                    _mm512_loadu_ps(pa.add(i + 16)),
                    _mm512_loadu_ps(pb.add(i + 16)),
                );
                acc0 = _mm512_fmadd_ps(d0, d0, acc0);
                acc1 = _mm512_fmadd_ps(d1, d1, acc1);
                i += 32;
            }
            if i + 16 <= n {
                let d = _mm512_sub_ps(_mm512_loadu_ps(pa.add(i)), _mm512_loadu_ps(pb.add(i)));
                acc0 = _mm512_fmadd_ps(d, d, acc0);
                i += 16;
            }
            let mut s = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
            while i < n {
                let d = *pa.add(i) - *pb.add(i);
                s += d * d;
                i += 1;
            }
            s
        }
    }
}

/// Cache lines of a neighbour row the layer search prefetches, plus one (0:
/// not read yet).
static PREFETCH: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// Lines prefetched per neighbour row by default.
pub const PREFETCH_LINES_DEFAULT: u32 = 2;
/// `SE_HNSW_PREFETCH=all`: every line of the row.
pub const PREFETCH_ALL: u32 = u32::MAX - 1;

/// Parse `SE_HNSW_PREFETCH`: unset or unreadable is the default, `0` is off,
/// `all` the whole row, a number that many lines.
pub fn parse_prefetch(v: Option<&str>) -> u32 {
    match v.map(str::trim) {
        Some("all") => PREFETCH_ALL,
        Some(n) => n
            .parse::<u32>()
            .map_or(PREFETCH_LINES_DEFAULT, |n| n.min(PREFETCH_ALL)),
        None => PREFETCH_LINES_DEFAULT,
    }
}

/// How many cache lines of each neighbour row the query-time layer search
/// prefetches: `SE_HNSW_PREFETCH` (`0` off, a number of lines, or `all`;
/// default 2), read once, so one binary can time every setting. Results are
/// the same whatever it is.
#[inline]
pub fn prefetch_lines() -> u32 {
    use std::sync::atomic::Ordering::Relaxed;
    match PREFETCH.load(Relaxed) {
        0 => {
            let n = parse_prefetch(std::env::var("SE_HNSW_PREFETCH").ok().as_deref());
            PREFETCH.store(n + 1, Relaxed);
            n
        }
        n => n - 1,
    }
}

/// Whether the layer search prefetches at all.
#[inline]
pub fn prefetch_rows() -> bool {
    prefetch_lines() > 0
}

/// Ask the CPU to start loading the cache line at `p`. A hint only: no
/// effect on results, and a no-op on targets without an instruction for it.
#[inline(always)]
fn prefetch(p: *const u8) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: a prefetch never faults, whatever the address.
    unsafe {
        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(p as *const i8)
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: as above; PRFM does not fault.
    unsafe {
        std::arch::asm!("prfm pldl1keep, [{0}]", in(reg) p, options(nostack, preserves_flags, readonly))
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = p;
}

#[inline]
pub fn distance(metric: Metric, a: &[f32], b: &[f32]) -> f32 {
    distance_k(Kernel::current(), metric, a, b)
}

/// `distance` with kernel `k` (the contract of `dot_k`).
#[inline]
fn distance_k(k: Kernel, metric: Metric, a: &[f32], b: &[f32]) -> f32 {
    match metric {
        Metric::Cosine => 1.0 - dot_k(k, a, b),
        Metric::L2 => l2_k(k, a, b),
        Metric::InnerProduct => -dot_k(k, a, b),
    }
}

/// `dot` and `l2_sq` against a stored row whose values `f` turns into
/// float32, eight lanes at a time like the float32 kernels.
#[inline]
fn dot_with<T: Copy>(a: &[f32], b: &[T], f: impl Fn(T) -> f32) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let (ca, ra) = a.as_chunks::<8>();
    let (cb, rb) = b.as_chunks::<8>();
    let mut acc = [0.0f32; 8];
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * f(y[i]);
        }
    }
    let mut s = acc.iter().sum::<f32>();
    for (x, &y) in ra.iter().zip(rb) {
        s += x * f(y);
    }
    s
}

#[inline]
fn l2_sq_with<T: Copy>(a: &[f32], b: &[T], f: impl Fn(T) -> f32) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let (ca, ra) = a.as_chunks::<8>();
    let (cb, rb) = b.as_chunks::<8>();
    let mut acc = [0.0f32; 8];
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..8 {
            let d = x[i] - f(y[i]);
            acc[i] += d * d;
        }
    }
    let mut s = acc.iter().sum::<f32>();
    for (x, &y) in ra.iter().zip(rb) {
        let d = x - f(y);
        s += d * d;
    }
    s
}

/// `distance` from a float32 query to a float16 row.
#[inline]
pub fn distance_f16(metric: Metric, a: &[f32], b: &[u16]) -> f32 {
    match metric {
        Metric::Cosine => 1.0 - dot_with(a, b, f16_to_f32),
        Metric::L2 => l2_sq_with(a, b, f16_to_f32),
        Metric::InnerProduct => -dot_with(a, b, f16_to_f32),
    }
}

/// `distance` from a float32 query to an int8 row whose values are
/// `code * scale`. The dot product is taken over the codes and scaled once.
#[inline]
pub fn distance_i8(metric: Metric, a: &[f32], b: &[i8], scale: f32) -> f32 {
    match metric {
        Metric::Cosine => 1.0 - scale * dot_with(a, b, |c| c as f32),
        Metric::L2 => l2_sq_with(a, b, |c| c as f32 * scale),
        Metric::InnerProduct => -scale * dot_with(a, b, |c| c as f32),
    }
}

/// Scale each row to unit length. The norm uses the portable kernel, so
/// stored vectors (and with them brute force's answers and a saved file's
/// vector bytes) are the same whichever kernel this CPU searches with.
pub fn normalize_rows(data: &mut [f32], dim: usize) {
    data.par_chunks_mut(dim).for_each(|row| {
        let n = dot_k(Kernel::Portable, row, row).sqrt();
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

/// Values a mapped file may be read as directly: plain numbers for which
/// every bit pattern is a valid value.
trait Plain: Copy + Send + Sync + 'static {}
impl Plain for f32 {}
impl Plain for u16 {}
impl Plain for i8 {}

/// Row-major values: on the heap, or a window into a mapped index file.
/// The pointer and length are kept beside the owner so reading a row costs the
/// same in both cases (no branch on which one it is).
struct Slab<T: Plain> {
    ptr: *const T,
    len: usize,
    owner: Owner<T>,
}

/// What keeps a `Slab`'s memory alive.
#[allow(dead_code)] // the payloads are held, never read
enum Owner<T> {
    Heap(Vec<T>),
    Map(Arc<Mmap>),
    /// An anonymous mapping (`Hnsw::relocate` with huge pages).
    Anon(memmap2::MmapMut),
}

// SAFETY: `ptr..ptr + len` points into `owner`, which is never changed after
// construction and travels with the struct. A `Vec`'s buffer and a map's pages
// stay where they are when their handle moves, both owners are themselves
// `Send + Sync`, and nothing writes through the pointer.
unsafe impl<T: Plain> Send for Slab<T> {}
unsafe impl<T: Plain> Sync for Slab<T> {}

type Floats = Slab<f32>;

impl<T: Plain> Slab<T> {
    fn heap(v: Vec<T>) -> Slab<T> {
        Slab {
            ptr: v.as_ptr(),
            len: v.len(),
            owner: Owner::Heap(v),
        }
    }

    /// `count` values starting `offset` bytes into `map`.
    fn mapped(map: Arc<Mmap>, offset: usize, count: usize) -> std::io::Result<Slab<T>> {
        let inside = count
            .checked_mul(size_of::<T>())
            .and_then(|bytes| offset.checked_add(bytes))
            .is_some_and(|end| end <= map.len());
        if !inside {
            return Err(invalid("index file truncated"));
        }
        // SAFETY: `offset` is inside the map (checked above).
        let ptr = unsafe { map.as_ptr().add(offset) } as *const T;
        if !(ptr as usize).is_multiple_of(align_of::<T>()) {
            return Err(invalid("misaligned vectors"));
        }
        Ok(Slab {
            ptr,
            len: count,
            owner: Owner::Map(map),
        })
    }

    fn is_mapped(&self) -> bool {
        matches!(self.owner, Owner::Map(_))
    }

    /// The same values in memory of this process's own: a `Vec`, or with
    /// `huge` an anonymous mapping advised `MADV_HUGEPAGE` before the copy
    /// touches it, so the kernel can back it with 2 MiB pages. Never fails:
    /// huge pages are a placement hint, so when they are not to be had the
    /// values go to a `Vec`. The second value says what became of them
    /// (see `HugeOutcome`).
    fn relocated(&self, huge: bool) -> (Slab<T>, HugeOutcome) {
        if !huge {
            return (Slab::heap(self.to_vec()), None);
        }
        if !cfg!(target_os = "linux") {
            return (Slab::heap(self.to_vec()), Some(HUGE_NOT_TRIED));
        }
        self.relocated_with(huge_map)
    }

    /// `relocated(true)` with the mapping made by `map` (a test stands in a
    /// failing or short one). An error from `map`, or a mapping of the wrong
    /// length, leaves the values on the heap.
    fn relocated_with(
        &self,
        map: impl FnOnce(usize) -> std::io::Result<memmap2::MmapMut>,
    ) -> (Slab<T>, HugeOutcome) {
        let bytes = self.len * size_of::<T>();
        if bytes == 0 {
            return (Slab::heap(Vec::new()), Some(HUGE_NOT_TRIED));
        }
        let mut map = match map(bytes) {
            Ok(m) if m.len() == bytes => m,
            Ok(_) => return (Slab::heap(self.to_vec()), Some(HUGE_NOT_TRIED)),
            Err(e) => {
                let errno = e.raw_os_error().unwrap_or(HUGE_NOT_TRIED);
                return (Slab::heap(self.to_vec()), Some(errno));
            }
        };
        // SAFETY: the source is `self.len` live values, `bytes` bytes, valid
        // for reads (`Deref`); `map` is a fresh writable mapping exactly
        // `bytes` long (checked above); a fresh mapping cannot overlap them.
        unsafe {
            std::ptr::copy_nonoverlapping(self.ptr as *const u8, map.as_mut_ptr(), bytes);
        }
        // The mapping is page aligned, so `ptr` is aligned for `T`, and it
        // lives in `owner` as long as the slab; it is never written again.
        let slab = Slab {
            ptr: map.as_ptr() as *const T,
            len: self.len,
            owner: Owner::Anon(map),
        };
        (slab, Some(0))
    }

    /// Ask the kernel to read the mapped range in ahead of use
    /// (`madvise(MADV_WILLNEED)`). A no-op for values on the heap.
    fn will_need(&self) -> std::io::Result<()> {
        if let Owner::Map(map) = &self.owner {
            let offset = self.ptr as usize - map.as_ptr() as usize;
            map.advise_range(memmap2::Advice::WillNeed, offset, self.len * size_of::<T>())?;
        }
        Ok(())
    }
}

impl<T: Plain> Deref for Slab<T> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        // SAFETY: `ptr` is aligned and valid for `len` values for as long as
        // `owner` lives (a `Vec`'s own buffer, or a range `mapped` checked
        // lies inside the map); every bit pattern is a valid `T` (`Plain`);
        // the memory is not written while `self` exists.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

/// What `Hnsw::relocate` did about huge pages for one region: `None` when
/// they were not asked for, `Some(0)` when the region is on memory advised
/// (or collapsed) for them, `Some(HUGE_NOT_TRIED)` when there was nothing to
/// try (not Linux, an empty region, no whole huge page inside it), and
/// `Some(errno)` when the call that asks for them failed; the values then
/// sit on ordinary pages and answers are unchanged.
pub type HugeOutcome = Option<i32>;
/// `HugeOutcome` value for "nothing to try" (no errno is negative).
pub const HUGE_NOT_TRIED: i32 = -1;

/// A fresh anonymous mapping of `bytes`, advised `MADV_HUGEPAGE` on Linux.
fn huge_map(bytes: usize) -> std::io::Result<memmap2::MmapMut> {
    let map = memmap2::MmapMut::map_anon(bytes)?;
    #[cfg(target_os = "linux")]
    map.advise(memmap2::Advice::HugePage)?;
    Ok(map)
}

/// What `Hnsw::relocate` moved and what became of the huge pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Relocated {
    /// Bytes of vectors copied into this process's own memory.
    pub vector_bytes: usize,
    /// The vectors' huge pages (`HugeOutcome`).
    pub vectors_huge: HugeOutcome,
    /// The layer-0 links' `MADV_HUGEPAGE` + `MADV_COLLAPSE` (`HugeOutcome`).
    pub links_collapse: HugeOutcome,
}

/// Ask Linux to back the 2 MiB-aligned middle of `v` with huge pages now
/// (`MADV_HUGEPAGE`, then `MADV_COLLAPSE`, 25, Linux 6.1+). Returns 0 or the
/// errno of the call that failed (the pages stay as they were);
/// `HUGE_NOT_TRIED` off Linux or when no whole huge page fits.
fn collapse<T>(v: &[T]) -> i32 {
    #[cfg(target_os = "linux")]
    {
        const HUGE: usize = 2 << 20;
        let start = (v.as_ptr() as usize).next_multiple_of(HUGE);
        let end = (v.as_ptr() as usize + std::mem::size_of_val(v)) / HUGE * HUGE;
        if end <= start {
            return HUGE_NOT_TRIED;
        }
        for advice in [libc::MADV_HUGEPAGE, 25] {
            // SAFETY: `start..end` is 2 MiB aligned (so page aligned) and lies
            // inside `v`'s live allocation, which the borrow keeps alive;
            // neither advice changes the bytes there, only how they are paged.
            if unsafe { libc::madvise(start as *mut libc::c_void, end - start, advice) } != 0 {
                return std::io::Error::last_os_error()
                    .raw_os_error()
                    .unwrap_or(HUGE_NOT_TRIED);
            }
        }
        0
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = v;
        HUGE_NOT_TRIED
    }
}

/// How a frozen index stores its vectors. The graph is the same in all three
/// and is always built from float32; a query stays float32 and each stored
/// row is converted inside the distance kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Storage {
    /// 4 bytes a value, exact.
    F32,
    /// IEEE half precision, 2 bytes a value: about 3 significant digits.
    F16,
    /// One signed byte a value times one scale for the whole index
    /// (`max |x| / 127`), 1 byte a value.
    I8,
}

impl Storage {
    fn to_u8(self) -> u8 {
        match self {
            Storage::F32 => 0,
            Storage::F16 => 1,
            Storage::I8 => 2,
        }
    }
    fn from_u8(v: u8) -> Option<Storage> {
        match v {
            0 => Some(Storage::F32),
            1 => Some(Storage::F16),
            2 => Some(Storage::I8),
            _ => None,
        }
    }
    /// Bytes one stored value takes.
    pub fn value_bytes(self) -> usize {
        match self {
            Storage::F32 => 4,
            Storage::F16 => 2,
            Storage::I8 => 1,
        }
    }
}

/// The largest finite half: a value above it cannot be stored as float16.
pub const F16_MAX: f32 = 65504.0;

/// The nearest half to `x` (ties to even), or `None` if `x` is not finite or
/// its magnitude is over `F16_MAX`.
pub fn f32_to_f16(x: f32) -> Option<u16> {
    if !x.is_finite() || x.abs() > F16_MAX {
        return None;
    }
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let a = b & 0x7fff_ffff;
    if a < 0x3880_0000 {
        // Below 2^-14, the smallest normal half: a subnormal half counts in
        // steps of 2^-24. Scaling by a power of two is exact, and a result of
        // 1024 is the encoding of the smallest normal, as it should be.
        let m = (f32::from_bits(a) * 16_777_216.0).round_ties_even() as u32;
        return Some(sign | m as u16);
    }
    // Rebias the exponent (127 -> 15) and keep the top 10 mantissa bits,
    // rounding the 13 dropped bits to nearest, ties to even; a carry out of
    // the mantissa moves into the exponent, which is the right result.
    let mut h = (a >> 13) - ((127 - 15) << 10);
    let rest = a & 0x1fff;
    if rest > 0x1000 || (rest == 0x1000 && h & 1 == 1) {
        h += 1;
    }
    Some(sign | h as u16)
}

/// The value of a finite half. Moving the exponent and mantissa into place
/// and scaling by 2^112 is exact for every finite half, subnormals included;
/// infinities and NaNs are never stored (`f32_to_f16` refuses them).
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let v = f32::from_bits((h as u32 & 0x7fff) << 13) * f32::from_bits(0x7780_0000);
    f32::from_bits(v.to_bits() | ((h as u32 & 0x8000) << 16))
}

/// A frozen index's vectors in their stored form.
enum Vectors {
    F32(Floats),
    F16(Slab<u16>),
    /// The codes and the scale that turns a code back into a value.
    I8(Slab<i8>, f32),
}

impl Vectors {
    fn len(&self) -> usize {
        match self {
            Vectors::F32(d) => d.len(),
            Vectors::F16(d) => d.len(),
            Vectors::I8(d, _) => d.len(),
        }
    }
    fn storage(&self) -> Storage {
        match self {
            Vectors::F32(_) => Storage::F32,
            Vectors::F16(_) => Storage::F16,
            Vectors::I8(..) => Storage::I8,
        }
    }
    fn is_mapped(&self) -> bool {
        match self {
            Vectors::F32(d) => d.is_mapped(),
            Vectors::F16(d) => d.is_mapped(),
            Vectors::I8(d, _) => d.is_mapped(),
        }
    }
    fn will_need(&self) -> std::io::Result<()> {
        match self {
            Vectors::F32(d) => d.will_need(),
            Vectors::F16(d) => d.will_need(),
            Vectors::I8(d, _) => d.will_need(),
        }
    }
    /// Values `s..e` as float32.
    fn decode(&self, s: usize, e: usize) -> std::borrow::Cow<'_, [f32]> {
        use std::borrow::Cow;
        match self {
            Vectors::F32(d) => Cow::Borrowed(&d[s..e]),
            Vectors::F16(d) => Cow::Owned(d[s..e].iter().map(|&h| f16_to_f32(h)).collect()),
            Vectors::I8(d, scale) => {
                Cow::Owned(d[s..e].iter().map(|&c| c as f32 * scale).collect())
            }
        }
    }
}

/// Everything shared by the builder and the frozen index.
struct Store {
    dim: usize,
    metric: Metric,
    data: Vectors,
}

impl Store {
    /// Row `i` as stored float32. Only for float32 storage: the builder,
    /// which always holds float32, and tests. Other code uses `row`.
    #[inline]
    fn vec(&self, i: u32) -> &[f32] {
        let s = i as usize * self.dim;
        match &self.data {
            Vectors::F32(d) => &d[s..s + self.dim],
            _ => unreachable!("vec() on quantised storage; use row()"),
        }
    }
    /// Row `i` as float32, converted if it is stored quantised.
    fn row(&self, i: u32) -> std::borrow::Cow<'_, [f32]> {
        let s = i as usize * self.dim;
        self.data.decode(s, s + self.dim)
    }
    /// Start loading the first cache lines of row `i`, so the distance that
    /// follows finds them on their way (the hardware prefetcher takes the
    /// rest of the row once it sees the sequential reads).
    #[inline(always)]
    fn prefetch_row(&self, i: u32, lines: u32) {
        let s = i as usize * self.dim;
        let (p, bytes, width) = match &self.data {
            Vectors::F32(d) => (d.as_ptr() as *const u8, s * 4, 4),
            Vectors::F16(d) => (d.as_ptr() as *const u8, s * 2, 2),
            Vectors::I8(d, _) => (d.as_ptr() as *const u8, s, 1),
        };
        // SAFETY: `s` is the start of a row that exists, so the address is
        // inside the allocation; later lines may be past a short row's end,
        // which a prefetch tolerates (it never faults).
        let row = unsafe { p.add(bytes) };
        // a row not aligned to a line touches one line more than its length
        let row_lines = (self.dim * width).div_ceil(64) as u32 + 1;
        for k in 0..lines.min(row_lines) {
            prefetch(row.wrapping_add(64 * k as usize));
        }
    }
    /// Distance from the float32 vector `a` to stored row `i`.
    #[inline]
    fn dist(&self, a: &[f32], i: u32) -> f32 {
        self.dist_k(Kernel::current(), a, i)
    }
    /// `dist` with kernel `k` for float32 rows (the contract of `dot_k`);
    /// float16 and int8 rows have one kernel.
    #[inline]
    fn dist_k(&self, k: Kernel, a: &[f32], i: u32) -> f32 {
        let s = i as usize * self.dim;
        let e = s + self.dim;
        match &self.data {
            Vectors::F32(d) => distance_k(k, self.metric, a, &d[s..e]),
            Vectors::F16(d) => distance_f16(self.metric, a, &d[s..e]),
            Vectors::I8(d, scale) => distance_i8(self.metric, a, &d[s..e], *scale),
        }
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
/// A k-best heap's hits, nearest first (ties by row number).
fn sorted_hits(heap: BinaryHeap<Far>) -> Vec<(u32, f32)> {
    let mut v: Vec<(u32, f32)> = heap.into_iter().map(|Far(d, i)| (i, d)).collect();
    v.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    v
}

/// Rows per block in `Hnsw::brute_force_batch`.
const BRUTE_BLOCK: usize = 16_384;

/// The storage and int8 scale a file's header padding names: float32 for
/// versions 1 and 2, whose padding is all zeros.
fn storage_from_pad(version: u32, pad: &[u8]) -> std::io::Result<(Storage, f32)> {
    if version != VERSION_QUANT {
        return Ok((Storage::F32, 0.0));
    }
    let storage = Storage::from_u8(pad[0]).ok_or_else(|| invalid("bad vector storage"))?;
    let scale = f32::from_le_bytes([pad[1], pad[2], pad[3], pad[4]]);
    if storage == Storage::F32 || (storage == Storage::I8 && !(scale.is_finite() && scale > 0.0)) {
        return Err(invalid("bad vector storage"));
    }
    Ok((storage, scale))
}

/// A count of values, then that many values of `size` bytes, as raw bytes.
/// Reads in chunks, so a damaged count fails at the end of the input instead
/// of reserving memory the input cannot back.
fn read_values(r: &mut impl Read, size: usize) -> std::io::Result<Vec<u8>> {
    let count = read_u64(r)?;
    let total = usize::try_from(count)
        .ok()
        .and_then(|c| c.checked_mul(size))
        .ok_or_else(|| invalid("vector count too large"))?;
    let mut out = Vec::with_capacity(total.min(4 << 20));
    let mut buf = vec![0u8; 4 << 20];
    let mut remaining = total;
    while remaining > 0 {
        let take = remaining.min(buf.len());
        r.read_exact(&mut buf[..take])?;
        out.extend_from_slice(&buf[..take]);
        remaining -= take;
    }
    Ok(out)
}

fn read_version(r: &mut impl Read) -> std::io::Result<u32> {
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err(invalid("wrong file type"));
    }
    match read_u32(r)? {
        v @ (1 | VERSION | VERSION_QUANT) => Ok(v),
        v => Err(invalid(&format!(
            "unsupported version {v}, expected 1, {VERSION} or {VERSION_QUANT}"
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
            data: Vectors::F32(Floats::heap(data)),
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

    /// Write the frozen index (vectors and graph) to one file, in the
    /// storage it has. The bytes go to a temporary file that is then renamed
    /// over `path`, so a process that has the old file mapped keeps reading
    /// the old bytes.
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        self.save_as(path, self.storage())
    }

    /// `save` with the vectors stored as `storage` (the graph is unchanged).
    pub fn save_as(&self, path: &Path, storage: Storage) -> std::io::Result<()> {
        let mut tmp_name = path.file_name().unwrap_or_default().to_os_string();
        tmp_name.push(format!(".tmp{}", std::process::id()));
        let tmp = path.with_file_name(tmp_name);
        let write = || {
            let mut f = BufWriter::with_capacity(4 << 20, File::create(&tmp)?);
            self.save_to_as(&mut f, storage)?;
            f.get_ref().sync_all()
        };
        let result = write().and_then(|()| std::fs::rename(&tmp, path));
        if result.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        result
    }

    /// Write the frozen index to any writer, in the storage it has: the
    /// bytes `save` puts in a file.
    pub fn save_to(&self, w: &mut impl Write) -> std::io::Result<()> {
        self.save_to_as(w, self.storage())
    }

    /// `save_to` with the vectors stored as `storage`: format version 2 for
    /// float32, version 3 otherwise. Fails, writing nothing past the header,
    /// if a value cannot be stored as `storage` (float16 past `F16_MAX`).
    pub fn save_to_as(&self, w: &mut impl Write, storage: Storage) -> std::io::Result<()> {
        let scale = match storage {
            Storage::I8 => self.i8_scale(),
            _ => 0.0,
        };
        w.write_all(MAGIC)?;
        let version = if storage == Storage::F32 {
            VERSION
        } else {
            VERSION_QUANT
        };
        write_u32(w, version)?;
        self.write_header(w)?;
        let mut pad = [0u8; HEADER_PAD];
        if storage != Storage::F32 {
            pad[0] = storage.to_u8();
            pad[1..5].copy_from_slice(&scale.to_le_bytes());
        }
        w.write_all(&pad)?;
        // The count of values, then the values at VECTORS_AT.
        write_u64(w, self.store.data.len() as u64)?;
        self.write_values(w, storage, scale)?;
        self.write_graph(w)?;
        w.flush()
    }

    /// The storage the vectors are held in.
    pub fn storage(&self) -> Storage {
        self.store.data.storage()
    }

    /// The int8 scale for these vectors: the largest magnitude over 127, so
    /// every value maps into -127..=127 (1.0 for all-zero vectors).
    fn i8_scale(&self) -> f32 {
        let max = (0..self.len() as u32)
            .into_par_iter()
            .map(|i| self.store.row(i).iter().fold(0.0f32, |m, x| m.max(x.abs())))
            .reduce(|| 0.0, f32::max);
        if max > 0.0 { max / 127.0 } else { 1.0 }
    }

    /// Every value, row by row, converted to `storage`, little-endian.
    fn write_values(
        &self,
        w: &mut impl Write,
        storage: Storage,
        scale: f32,
    ) -> std::io::Result<()> {
        if let (Storage::F32, Vectors::F32(d)) = (storage, &self.store.data) {
            // Chunked so a 1.5 GB vector table does not need a second copy.
            for chunk in d.chunks(1 << 20) {
                let mut buf = Vec::with_capacity(chunk.len() * 4);
                for x in chunk {
                    buf.extend_from_slice(&x.to_le_bytes());
                }
                w.write_all(&buf)?;
            }
            return Ok(());
        }
        // Enough rows at a time for about 4 MB of output.
        let rows = ((4 << 20) / (self.store.dim * storage.value_bytes()).max(1)).max(1);
        let mut buf = Vec::with_capacity(rows * self.store.dim * storage.value_bytes());
        for start in (0..self.len()).step_by(rows) {
            buf.clear();
            for i in start..(start + rows).min(self.len()) {
                for &x in self.store.row(i as u32).iter() {
                    match storage {
                        Storage::F32 => buf.extend_from_slice(&x.to_le_bytes()),
                        Storage::F16 => {
                            let h = f32_to_f16(x).ok_or_else(|| {
                                invalid(&format!("value {x} cannot be stored as float16"))
                            })?;
                            buf.extend_from_slice(&h.to_le_bytes());
                        }
                        Storage::I8 => {
                            buf.push((x / scale).round().clamp(-127.0, 127.0) as i8 as u8);
                        }
                    }
                }
            }
            w.write_all(&buf)?;
        }
        Ok(())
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
        write_f32s(w, &self.store.data.decode(0, self.store.data.len()))?;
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
        let version = read_version(&mut &map[..])?;
        let pad = map
            .get(HEADER_BYTES..HEADER_BYTES + HEADER_PAD)
            .ok_or_else(truncated)?;
        let (storage, scale) = storage_from_pad(version, pad)?;
        let mut count = map.get(VECTORS_AT - 8..VECTORS_AT).ok_or_else(truncated)?;
        let count = read_u64(&mut count)? as usize;
        let data = match storage {
            Storage::F32 => Vectors::F32(Slab::mapped(map.clone(), VECTORS_AT, count)?),
            Storage::F16 => Vectors::F16(Slab::mapped(map.clone(), VECTORS_AT, count)?),
            Storage::I8 => Vectors::I8(Slab::mapped(map.clone(), VECTORS_AT, count)?, scale),
        };
        // `mapped` checked that the values fit inside the map.
        let mut tail = &map[VECTORS_AT + count * storage.value_bytes()..];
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
            return Self::assemble(header, graph, Vectors::F32(Floats::heap(data)));
        }
        let mut pad = [0u8; HEADER_PAD];
        r.read_exact(&mut pad)?;
        let (storage, scale) = storage_from_pad(version, &pad)?;
        let data = match storage {
            Storage::F32 => Vectors::F32(Floats::heap(read_f32s(r)?)),
            Storage::F16 => {
                let bytes = read_values(r, 2)?;
                let v = bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_le_bytes(*c));
                Vectors::F16(Slab::heap(v.collect()))
            }
            Storage::I8 => {
                let bytes = read_values(r, 1)?;
                Vectors::I8(
                    Slab::heap(bytes.into_iter().map(|b| b as i8).collect()),
                    scale,
                )
            }
        };
        let graph = Graph::read(r)?;
        Self::assemble(header, graph, data)
    }

    fn assemble(header: Header, graph: Graph, data: Vectors) -> std::io::Result<Hnsw> {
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

    /// Ask the kernel to read the mapped vectors in now
    /// (`madvise(MADV_WILLNEED)`), so the first queries do not fault them in
    /// one page at a time. It pins nothing: the pages can still be evicted
    /// under memory pressure. A no-op when the vectors are on the heap.
    pub fn will_need(&self) -> std::io::Result<()> {
        self.store.data.will_need()
    }

    /// Move the vectors into this process's own memory (a mapped file's
    /// vectors are copied off the page cache) and, with `huge`, onto 2 MiB
    /// pages: the vectors through a fresh mapping advised `MADV_HUGEPAGE`,
    /// the layer-0 links in place by `MADV_HUGEPAGE` then `MADV_COLLAPSE`
    /// (Linux 6.1+). Results are unchanged; only where the bytes live moves.
    /// Huge pages are a hint: when the system has none (no THP, an old
    /// kernel, not Linux) the vectors go to the heap and the links stay
    /// where they are, and `Relocated` reports the errno instead of failing.
    pub fn relocate(&mut self, huge: bool) -> Relocated {
        let (data, vectors_huge) = match &self.store.data {
            Vectors::F32(d) => {
                let (d, h) = d.relocated(huge);
                (Vectors::F32(d), h)
            }
            Vectors::F16(d) => {
                let (d, h) = d.relocated(huge);
                (Vectors::F16(d), h)
            }
            Vectors::I8(d, scale) => {
                let (d, h) = d.relocated(huge);
                (Vectors::I8(d, *scale), h)
            }
        };
        let vector_bytes = match &data {
            Vectors::F32(d) => d.len() * 4,
            Vectors::F16(d) => d.len() * 2,
            Vectors::I8(d, _) => d.len(),
        };
        self.store.data = data;
        let links_collapse = huge.then(|| collapse(&self.adj0));
        Relocated {
            vector_bytes,
            vectors_huge,
            links_collapse,
        }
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
            let q = self.store.row(u).into_owned();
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
                let q = self.store.row(u).into_owned();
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
        let vr = self.store.row(r);
        let victim = (0..len)
            .filter(|&j| indeg[self.adj0[s + j] as usize] >= 2)
            .max_by(|&a, &b| {
                let da = self.store.dist(&vr, self.adj0[s + a]);
                let db = self.store.dist(&vr, self.adj0[s + b]);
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
        let vecs = self.store.data.len() * self.store.data.storage().value_bytes();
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
        // A candidate's unvisited neighbours, gathered first so all their rows
        // are requested from memory before the first distance waits on one.
        let mut fresh: Vec<u32> = Vec::with_capacity(self.m0);
        let lines = prefetch_lines();
        let pf = lines > 0;
        while let Some(Near(d, c)) = cands.pop() {
            let worst = results.peek().map(|f| f.0).unwrap_or(f32::INFINITY);
            if d > worst && results.len() >= ef {
                break;
            }
            if pf && layer == 0 {
                // The next candidate's level-0 links, so its expansion does
                // not start with a miss (hnswlib does the same).
                if let Some(Near(_, next)) = cands.peek() {
                    let s = *next as usize * self.m0;
                    prefetch(self.adj0[s..].as_ptr() as *const u8);
                }
            }
            fresh.clear();
            for &nb in self.neighbors(c, layer) {
                if visited.insert(nb) {
                    if pf {
                        self.store.prefetch_row(nb, lines);
                    }
                    fresh.push(nb);
                }
            }
            for &nb in &fresh {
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

    /// Exact k nearest neighbours by brute force (used for recall ground
    /// truth, and by the server for the ranker's dense features). Always the
    /// portable kernel, query normalisation included, so its answers are the
    /// same whichever kernel search uses on this CPU.
    pub fn brute_force(&self, q: &[f32], k: usize) -> Vec<(u32, f32)> {
        let q = self.prepare_query(q);
        let mut heap: BinaryHeap<Far> = BinaryHeap::with_capacity(k + 1);
        self.scan_rows(&q, k, 0..self.len() as u32, &mut heap);
        sorted_hits(heap)
    }

    /// `brute_force` for many queries (`qs` holds them back to back), with
    /// the same answers. It walks the rows once in blocks and scores every
    /// query against a block before moving on, so mapped vectors are read
    /// from disk once rather than once per query.
    pub fn brute_force_batch(&self, qs: &[f32], k: usize) -> Vec<Vec<(u32, f32)>> {
        const BLOCK: u32 = BRUTE_BLOCK as u32;
        let dim = self.store.dim;
        let queries: Vec<Vec<f32>> = qs.chunks(dim).map(|q| self.prepare_query(q)).collect();
        let mut heaps: Vec<BinaryHeap<Far>> = (0..queries.len())
            .map(|_| BinaryHeap::with_capacity(k + 1))
            .collect();
        let n = self.len() as u32;
        for start in (0..n).step_by(BLOCK as usize) {
            let rows = start..(start + BLOCK).min(n);
            heaps
                .par_iter_mut()
                .zip(queries.par_iter())
                .for_each(|(heap, q)| self.scan_rows(q, k, rows.clone(), heap));
        }
        heaps.into_iter().map(sorted_hits).collect()
    }

    /// The query as the index compares it: unit length under cosine.
    fn prepare_query(&self, q: &[f32]) -> Vec<f32> {
        if self.params.metric == Metric::Cosine {
            let n = dot_k(Kernel::Portable, q, q).sqrt();
            if n > 0.0 {
                return q.iter().map(|x| x / n).collect();
            }
        }
        q.to_vec()
    }

    /// Offer every row in `rows` to a k-best heap (largest distance on top).
    fn scan_rows(
        &self,
        q: &[f32],
        k: usize,
        rows: std::ops::Range<u32>,
        heap: &mut BinaryHeap<Far>,
    ) {
        for i in rows {
            let d = self.store.dist_k(Kernel::Portable, q, i);
            if heap.len() < k {
                heap.push(Far(d, i));
            } else if let Some(top) = heap.peek()
                && d < top.0
            {
                heap.pop();
                heap.push(Far(d, i));
            }
        }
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

    /// Unit roundoff of f32 and f64.
    const U32: f64 = f32::EPSILON as f64 / 2.0;
    const U64: f64 = f64::EPSILON / 2.0;
    /// gamma_n = n u / (1 - n u) (Higham, "Accuracy and Stability of
    /// Numerical Algorithms", 2nd ed., section 3.1).
    fn gamma(n: usize, u: f64) -> f64 {
        let nu = n as f64 * u;
        assert!(nu < 0.5);
        nu / (1.0 - nu)
    }

    /// The error bound a kernel must meet: for an inner product of n terms
    /// summed in any order, with or without fused multiply-adds,
    /// |fl(x.y) - x.y| <= gamma_n * sum |x_i y_i| (Higham eq. 3.5; a fused
    /// multiply-add rounds once where a multiply and an add round twice, so
    /// the bound holds for it too). f32 products are exact in f64 (48 of 53
    /// bits), so the f64 reference carries at most gamma_n(f64) of its own.
    /// Each operation that underflows can add an absolute error of up to
    /// half the smallest subnormal, 2^-150: 2n operations at most.
    fn dot_bound(n: usize, abs_sum: f64) -> f64 {
        (gamma(n, U32) + gamma(n, U64)) * abs_sum + 2.0 * n as f64 * 2f64.powi(-150)
    }

    /// For squared L2 each term is (a_i - b_i)^2 with the difference rounded
    /// once and the square rounded once more without a fused multiply-add:
    /// two more roundings per term, so gamma_{n+2} of sum (a_i - b_i)^2
    /// (the reference's differences are exact in f64 for these inputs, or
    /// off by one f64 rounding, inside gamma_{n+2}(f64)).
    fn l2_bound(n: usize, sum: f64) -> f64 {
        (gamma(n + 2, U32) + gamma(n + 2, U64)) * sum + 3.0 * n as f64 * 2f64.powi(-150)
    }

    fn reference(a: &[f32], b: &[f32]) -> (f64, f64, f64) {
        let mut dot = 0f64;
        let mut abs = 0f64;
        let mut l2 = 0f64;
        for (&x, &y) in a.iter().zip(b) {
            let p = x as f64 * y as f64;
            dot += p;
            abs += p.abs();
            let d = x as f64 - y as f64;
            l2 += d * d;
        }
        (dot, abs, l2)
    }

    fn check_every_kernel(a: &[f32], b: &[f32], what: &str) {
        let n = a.len();
        let (dot, abs, l2) = reference(a, b);
        let (db, lb) = (dot_bound(n, abs), l2_bound(n, l2));
        for k in Kernel::available() {
            let d = dot_k(k, a, b) as f64;
            let l = l2_k(k, a, b) as f64;
            assert!(
                (d - dot).abs() <= db,
                "{} dot, {what}, n={n}: {d} vs {dot} (bound {db})",
                k.name()
            );
            assert!(
                (l - l2).abs() <= lb,
                "{} l2, {what}, n={n}: {l} vs {l2} (bound {lb})",
                k.name()
            );
        }
    }

    /// Every kernel this CPU has is within the summation bound of an exact
    /// (f64) inner product and squared distance, on random inputs at every
    /// length up to 130 (each tail of the 32-wide body, the 8- or 16-wide
    /// step and the scalar remainder) and at embedding widths, and on
    /// adversarial ones: heavy cancellation, magnitudes from 1e-15 to 1e15,
    /// subnormals, equal values, one huge entry, and slices that start off
    /// a 32-byte boundary. The bound is derived, not tuned: see `dot_bound`.
    #[test]
    fn every_kernel_is_within_the_summation_bound() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        let mut lengths: Vec<usize> = (0..=130).collect();
        lengths.extend([255, 256, 257, 384, 385, 768, 1000, 1536]);
        for &n in &lengths {
            let a: Vec<f32> = (0..n).map(|_| rng.random_range(-1.0f32..1.0)).collect();
            let b: Vec<f32> = (0..n).map(|_| rng.random_range(-1.0f32..1.0)).collect();
            check_every_kernel(&a, &b, "uniform");
            // cancellation: x paired with -x, plus small noise
            let a: Vec<f32> = (0..n)
                .map(|i| {
                    let x = 1e6f32 * (1 + i / 2) as f32;
                    if i % 2 == 0 {
                        x
                    } else {
                        -x + rng.random_range(-1.0f32..1.0)
                    }
                })
                .collect();
            let b = vec![1.0f32; n];
            check_every_kernel(&a, &b, "cancellation");
            // magnitudes 1e-15 to 1e15, random signs (no product overflows)
            let wide = |rng: &mut rand::rngs::StdRng| {
                let e = rng.random_range(-15.0f32..15.0);
                let s = if rng.random_bool(0.5) { 1.0 } else { -1.0 };
                s * 10f32.powf(e)
            };
            let a: Vec<f32> = (0..n).map(|_| wide(&mut rng)).collect();
            let b: Vec<f32> = (0..n).map(|_| wide(&mut rng)).collect();
            check_every_kernel(&a, &b, "wide");
            // subnormal and near-subnormal values
            let a: Vec<f32> = (0..n).map(|_| rng.random_range(-1e-37f32..1e-37)).collect();
            let b: Vec<f32> = (0..n).map(|_| rng.random_range(-1e-3f32..1e-3)).collect();
            check_every_kernel(&a, &b, "subnormal");
            check_every_kernel(&vec![0.3f32; n], &vec![0.7f32; n], "equal");
            let mut a: Vec<f32> = (0..n).map(|_| rng.random_range(-1.0f32..1.0)).collect();
            if n > 0 {
                a[n / 2] = 3e18;
            }
            let b: Vec<f32> = (0..n).map(|_| rng.random_range(-1.0f32..1.0)).collect();
            check_every_kernel(&a, &b, "one huge");
        }
        // unaligned: every start offset within a 32-byte line
        let buf_a: Vec<f32> = (0..1100).map(|_| rng.random_range(-1.0f32..1.0)).collect();
        let buf_b: Vec<f32> = (0..1100).map(|_| rng.random_range(-1.0f32..1.0)).collect();
        for off in 0..8 {
            for n in [7usize, 16, 33, 100, 384, 1000] {
                check_every_kernel(&buf_a[off..off + n], &buf_b[7 - off..7 - off + n], "offset");
            }
        }
    }

    /// Non-finite inputs give the same class of answer from every kernel: a
    /// NaN anywhere gives NaN, and one infinite term gives that infinity.
    #[test]
    fn every_kernel_propagates_nan_and_infinity() {
        for n in [1usize, 8, 17, 40, 385] {
            for at in [0, n / 2, n - 1] {
                let b = vec![0.5f32; n];
                let mut a = vec![0.25f32; n];
                a[at] = f32::NAN;
                for k in Kernel::available() {
                    assert!(dot_k(k, &a, &b).is_nan(), "{} dot n={n} at={at}", k.name());
                    assert!(l2_k(k, &a, &b).is_nan(), "{} l2 n={n} at={at}", k.name());
                }
                a[at] = f32::INFINITY;
                for k in Kernel::available() {
                    assert_eq!(
                        dot_k(k, &a, &b),
                        f32::INFINITY,
                        "{} n={n} at={at}",
                        k.name()
                    );
                    assert_eq!(l2_k(k, &a, &b), f32::INFINITY, "{} n={n} at={at}", k.name());
                }
            }
        }
    }

    /// The portable kernel is the body `dot` had before the SIMD kernels
    /// (renamed, not changed): its result is pinned to the bit against that
    /// summation order written out, so a change to its order fails here.
    #[test]
    fn the_portable_kernel_sums_in_its_fixed_order() {
        let a: Vec<f32> = (0..37).map(|i| (i as f32 * 0.37).sin()).collect();
        let b: Vec<f32> = (0..37).map(|i| (i as f32 * 0.11).cos()).collect();
        // the order: eight lane sums over whole chunks, then the lanes
        // added left to right, then the tail one by one
        let mut acc = [0f32; 8];
        for c in 0..4 {
            for l in 0..8 {
                acc[l] += a[8 * c + l] * b[8 * c + l];
            }
        }
        let mut want = acc.iter().sum::<f32>();
        for i in 32..37 {
            want += a[i] * b[i];
        }
        assert_eq!(dot_portable(&a, &b).to_bits(), want.to_bits());
        assert_eq!(dot_k(Kernel::Portable, &a, &b).to_bits(), want.to_bits());
    }

    /// The x86 kernels' summation orders written out in scalar code, one
    /// rounding per step as the vector code rounds (`mul_add` is the fused
    /// multiply-add). `squared` takes the difference first, as the l2
    /// kernels do.
    fn term(squared: bool, x: f32, y: f32, acc: f32) -> f32 {
        if squared {
            let d = x - y;
            d.mul_add(d, acc)
        } else {
            x.mul_add(y, acc)
        }
    }

    fn tail(squared: bool, a: &[f32], b: &[f32], mut s: f32) -> f32 {
        for (x, y) in a.iter().zip(b) {
            s += if squared { (x - y) * (x - y) } else { x * y };
        }
        s
    }

    /// `hsum256` and `_mm512_reduce_add_ps` both end the same way: the
    /// low half of four lanes plus the high half, then lane 0 + lane 1.
    fn sum4(v: [f32; 4]) -> f32 {
        (v[0] + v[2]) + (v[1] + v[3])
    }

    /// `dot_avx2` / `l2_avx2`: four 8-lane accumulators over 32-value
    /// blocks, then 8-value blocks into the first, the accumulators added
    /// (0 + 1) + (2 + 3), `hsum256` (low 4 lanes + high 4, then `sum4`),
    /// then the tail one by one.
    fn emulate_avx2(squared: bool, a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let mut acc = [[0f32; 8]; 4];
        let mut i = 0;
        while i + 32 <= n {
            for (j, lanes) in acc.iter_mut().enumerate() {
                for (l, v) in lanes.iter_mut().enumerate() {
                    *v = term(squared, a[i + 8 * j + l], b[i + 8 * j + l], *v);
                }
            }
            i += 32;
        }
        while i + 8 <= n {
            for (l, v) in acc[0].iter_mut().enumerate() {
                *v = term(squared, a[i + l], b[i + l], *v);
            }
            i += 8;
        }
        let v: [f32; 8] =
            std::array::from_fn(|l| (acc[0][l] + acc[1][l]) + (acc[2][l] + acc[3][l]));
        let s = sum4(std::array::from_fn(|l| v[l] + v[l + 4]));
        tail(squared, &a[i..n], &b[i..n], s)
    }

    /// `dot_avx512` / `l2_avx512`: two 16-lane accumulators over 32-value
    /// blocks, one more 16-value block into the first, the two added, then
    /// `_mm512_reduce_add_ps` (lanes k + k+8, then k + k+4, then `sum4`),
    /// then the tail one by one.
    fn emulate_avx512(squared: bool, a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let (mut acc0, mut acc1) = ([0f32; 16], [0f32; 16]);
        let mut i = 0;
        while i + 32 <= n {
            for l in 0..16 {
                acc0[l] = term(squared, a[i + l], b[i + l], acc0[l]);
                acc1[l] = term(squared, a[i + 16 + l], b[i + 16 + l], acc1[l]);
            }
            i += 32;
        }
        if i + 16 <= n {
            for (l, v) in acc0.iter_mut().enumerate() {
                *v = term(squared, a[i + l], b[i + l], *v);
            }
            i += 16;
        }
        let v: [f32; 16] = std::array::from_fn(|l| acc0[l] + acc1[l]);
        let h: [f32; 8] = std::array::from_fn(|l| v[l] + v[l + 8]);
        let s = sum4(std::array::from_fn(|l| h[l] + h[l + 4]));
        tail(squared, &a[i..n], &b[i..n], s)
    }

    /// Inputs whose sum depends on the order: lengths across every block
    /// edge, values of mixed sign and size.
    fn order_inputs() -> Vec<(Vec<f32>, Vec<f32>)> {
        let mut rng = rand::rngs::StdRng::seed_from_u64(31);
        let mut lens: Vec<usize> = (0..=100).collect();
        lens.extend([127, 128, 129, 255, 256, 257, 384, 768, 1000, 1536]);
        lens.into_iter()
            .map(|n| {
                let mut v = || -> Vec<f32> {
                    (0..n)
                        .map(|_| (rng.random::<f32>() - 0.5) * 10f32.powi(rng.random_range(-3..4)))
                        .collect()
                };
                (v(), v())
            })
            .collect()
    }

    /// The emulations tell the kernels apart: on these inputs each order
    /// gives other bits than the others somewhere, so a dispatch arm that
    /// runs the wrong kernel fails the test below on any x86 CPU that has
    /// the kernel it should run.
    #[test]
    fn the_kernel_orders_differ_on_the_test_inputs() {
        let ins = order_inputs();
        for squared in [false, true] {
            let portable = |a: &[f32], b: &[f32]| {
                if squared {
                    l2_portable(a, b)
                } else {
                    dot_portable(a, b)
                }
            };
            let differ = |f: &dyn Fn(&[f32], &[f32]) -> f32, g: &dyn Fn(&[f32], &[f32]) -> f32| {
                ins.iter()
                    .filter(|(a, b)| f(a, b).to_bits() != g(a, b).to_bits())
                    .count()
            };
            let avx2 = |a: &[f32], b: &[f32]| emulate_avx2(squared, a, b);
            let avx512 = |a: &[f32], b: &[f32]| emulate_avx512(squared, a, b);
            assert!(differ(&avx2, &avx512) >= 20, "squared {squared}");
            assert!(differ(&avx2, &portable) >= 20, "squared {squared}");
            assert!(differ(&avx512, &portable) >= 20, "squared {squared}");
        }
    }

    /// Each x86 kernel this CPU has, reached through the dispatch
    /// (`dot_k` / `l2_k`), sums in its own order to the bit.
    #[test]
    fn every_x86_kernel_sums_in_its_own_order() {
        let ins = order_inputs();
        for k in Kernel::available() {
            let emulate: fn(bool, &[f32], &[f32]) -> f32 = match k {
                Kernel::Portable => continue,
                Kernel::Avx2 => emulate_avx2,
                Kernel::Avx512 => emulate_avx512,
            };
            for (a, b) in &ins {
                let n = a.len();
                assert_eq!(
                    dot_k(k, a, b).to_bits(),
                    emulate(false, a, b).to_bits(),
                    "{k:?} dot n {n}"
                );
                assert_eq!(
                    l2_k(k, a, b).to_bits(),
                    emulate(true, a, b).to_bits(),
                    "{k:?} l2 n {n}"
                );
            }
        }
    }

    /// On Linux the kernels offered are exactly what /proc/cpuinfo says the
    /// CPU has (Miri has no /proc and reports only the features it was
    /// built with).
    #[cfg(all(target_os = "linux", target_arch = "x86_64", not(miri)))]
    #[test]
    fn the_kernels_offered_match_the_cpu_flags() {
        let info = std::fs::read_to_string("/proc/cpuinfo").unwrap();
        let flags: std::collections::HashSet<&str> = info
            .lines()
            .find(|l| l.starts_with("flags"))
            .and_then(|l| l.split_once(':'))
            .unwrap()
            .1
            .split_whitespace()
            .collect();
        for f in ["avx2", "fma", "avx512f"] {
            assert_eq!(cpu_has(f), flags.contains(f), "{f}");
        }
        let mut want = vec![Kernel::Portable];
        if flags.contains("avx2") && flags.contains("fma") {
            want.push(Kernel::Avx2);
        }
        if flags.contains("avx512f") {
            want.push(Kernel::Avx512);
        }
        assert_eq!(
            Kernel::available(),
            want,
            "flags avx2 {} fma {} avx512f {}",
            flags.contains("avx2"),
            flags.contains("fma"),
            flags.contains("avx512f")
        );
    }

    /// What each kernel needs, pinned: these are the instructions its
    /// `target_feature` attribute enables.
    #[test]
    fn each_kernel_needs_the_features_it_is_compiled_for() {
        assert!(Kernel::Portable.needs().is_empty());
        assert_eq!(Kernel::Avx2.needs(), ["avx2", "fma"]);
        assert_eq!(Kernel::Avx512.needs(), ["avx512f"]);
        assert!(Kernel::Portable.usable());
        assert!(!cpu_has("no-such-feature"));
        #[cfg(not(target_arch = "x86_64"))]
        for f in ["avx2", "fma", "avx512f"] {
            assert!(!cpu_has(f));
        }
    }

    #[test]
    fn a_named_kernel_is_used_only_if_the_cpu_has_it() {
        let avail = Kernel::available();
        let best = *avail.last().unwrap();
        assert_eq!(avail[0], Kernel::Portable);
        assert!(avail.iter().all(|k| k.usable()));
        assert_eq!(Kernel::choose(None), best);
        assert_eq!(Kernel::choose(Some("portable")), Kernel::Portable);
        assert_eq!(Kernel::choose(Some("no-such-kernel")), best);
        for k in [Kernel::Avx2, Kernel::Avx512] {
            let want = if avail.contains(&k) { k } else { best };
            assert_eq!(Kernel::choose(Some(k.name())), want);
        }
        #[cfg(not(target_arch = "x86_64"))]
        assert_eq!(avail, vec![Kernel::Portable]);
    }

    /// The choice on CPUs this machine may not be: one without AVX-512 (AVX2
    /// is the widest, and asking for AVX-512 gets AVX2) and one without
    /// either (everything falls back to the portable kernel).
    #[test]
    fn the_choice_falls_back_on_a_cpu_without_avx512_or_avx2() {
        use Kernel::*;
        let no512 = [Portable, Avx2];
        assert_eq!(Kernel::choose_from(&no512, None), Avx2);
        assert_eq!(Kernel::choose_from(&no512, Some("avx512")), Avx2);
        assert_eq!(Kernel::choose_from(&no512, Some("avx2")), Avx2);
        assert_eq!(Kernel::choose_from(&no512, Some("portable")), Portable);
        let scalar = [Portable];
        for req in [
            None,
            Some("avx512"),
            Some("avx2"),
            Some("portable"),
            Some("x"),
        ] {
            assert_eq!(Kernel::choose_from(&scalar, req), Portable);
        }
        let all = [Portable, Avx2, Avx512];
        assert_eq!(Kernel::choose_from(&all, None), Avx512);
        assert_eq!(Kernel::choose_from(&all, Some("avx2")), Avx2);
    }

    /// Brute force and row normalisation use the portable kernel whatever
    /// search uses: its distances are the portable kernel's to the bit.
    #[test]
    fn brute_force_uses_the_portable_kernel() {
        let (n, dim) = (300, 37);
        for metric in [Metric::Cosine, Metric::L2, Metric::InnerProduct] {
            let data = random_data(n, dim, 11);
            let idx = Hnsw::build(
                data.clone(),
                dim,
                HnswParams {
                    metric,
                    ..Default::default()
                },
            );
            let q = &random_data(1, dim, 12)[..];
            let qp = if metric == Metric::Cosine {
                let norm = dot_portable(q, q).sqrt();
                q.iter().map(|x| x / norm).collect::<Vec<f32>>()
            } else {
                q.to_vec()
            };
            for (i, d) in idx.brute_force(q, n) {
                let row = idx.store.vec(i);
                let want = match metric {
                    Metric::Cosine => 1.0 - dot_portable(&qp, row),
                    Metric::L2 => l2_portable(&qp, row),
                    Metric::InnerProduct => -dot_portable(&qp, row),
                };
                assert_eq!(d.to_bits(), want.to_bits(), "{metric:?} row {i}");
            }
            if metric == Metric::Cosine {
                for i in 0..n as u32 {
                    let raw = &data[i as usize * dim..(i as usize + 1) * dim];
                    let norm = dot_portable(raw, raw).sqrt();
                    let want: Vec<u32> = raw.iter().map(|x| (x / norm).to_bits()).collect();
                    let got: Vec<u32> = idx.store.vec(i).iter().map(|x| x.to_bits()).collect();
                    assert_eq!(got, want, "row {i} normalised with the portable kernel");
                }
            }
        }
    }

    /// Huge pages that cannot be had leave the values on the heap, equal,
    /// with the reason reported: the mapping refused (an errno), a mapping
    /// of the wrong length, an empty slab; a mapping that works holds them.
    #[test]
    fn relocation_falls_back_when_huge_pages_fail() {
        let vals: Vec<f32> = (0..5000).map(|i| i as f32 * 0.5).collect();
        let slab = Slab::heap(vals.clone());
        let (moved, out) = slab.relocated_with(|_| Err(std::io::Error::from_raw_os_error(22)));
        assert_eq!((&moved[..], out), (&vals[..], Some(22)));
        assert!(matches!(moved.owner, Owner::Heap(_)));
        let (moved, out) = slab.relocated_with(|_| Err(std::io::Error::other("no errno")));
        assert_eq!((&moved[..], out), (&vals[..], Some(HUGE_NOT_TRIED)));
        let (moved, out) = slab.relocated_with(|b| memmap2::MmapMut::map_anon(b / 2));
        assert_eq!((&moved[..], out), (&vals[..], Some(HUGE_NOT_TRIED)));
        assert!(matches!(moved.owner, Owner::Heap(_)));
        let (moved, out) = slab.relocated_with(memmap2::MmapMut::map_anon);
        assert_eq!((&moved[..], out), (&vals[..], Some(0)));
        assert!(matches!(moved.owner, Owner::Anon(_)));
        let empty: Slab<f32> = Slab::heap(Vec::new());
        let (moved, out) = empty.relocated_with(|_| panic!("nothing to map"));
        assert_eq!((moved.len(), out), (0, Some(HUGE_NOT_TRIED)));
        // without huge pages asked for, a plain copy and no outcome
        let (moved, out) = slab.relocated(false);
        assert_eq!((&moved[..], out), (&vals[..], None));
        // (Miri runs everything above, the anonymous mapping and the copy
        // included, but has no MADV_HUGEPAGE, which the real path calls.)
        if cfg!(miri) {
            return;
        }
        let (moved, out) = slab.relocated(true);
        assert_eq!(&moved[..], &vals[..]);
        if cfg!(target_os = "linux") {
            assert!(out.is_some());
        } else {
            assert_eq!(out, Some(HUGE_NOT_TRIED));
            assert!(matches!(moved.owner, Owner::Heap(_)));
        }
        // a region too small for one whole huge page is not tried
        assert_eq!(collapse(&vals[..16]), HUGE_NOT_TRIED);
    }

    #[test]
    fn prefetch_setting_parses() {
        assert_eq!(parse_prefetch(None), PREFETCH_LINES_DEFAULT);
        assert_eq!(parse_prefetch(Some("0")), 0);
        assert_eq!(parse_prefetch(Some("6")), 6);
        assert_eq!(parse_prefetch(Some(" all ")), PREFETCH_ALL);
        assert_eq!(parse_prefetch(Some("lots")), PREFETCH_LINES_DEFAULT);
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
    fn every_finite_half_decodes_and_encodes_back_to_itself() {
        for h in 0..=u16::MAX {
            if h & 0x7c00 == 0x7c00 {
                continue; // infinities and NaNs are never stored
            }
            let x = f16_to_f32(h);
            assert_eq!(f32_to_f16(x), Some(h), "half {h:#06x} decoded to {x}");
        }
        // Known values: 1, -2, the largest finite, the smallest subnormal.
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x7bff), F16_MAX);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f32_to_f16(F16_MAX * 1.0001), None);
        assert_eq!(f32_to_f16(f32::NAN), None);
        assert_eq!(f32_to_f16(f32::INFINITY), None);
    }

    #[test]
    fn encoding_a_float_picks_the_nearest_half_with_ties_to_even() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(5);
        for _ in 0..200_000 {
            // Magnitudes from subnormal halves to near the largest.
            let x = (rng.random::<f32>() - 0.5) * 2f32.powi(rng.random_range(-26..16));
            let h = f32_to_f16(x).unwrap();
            let err = (f16_to_f32(h) - x).abs();
            // Neither neighbour of h (in the same sign) is strictly closer.
            for nb in [h.wrapping_sub(1), h.wrapping_add(1)] {
                if nb & 0x7c00 == 0x7c00 || (nb ^ h) & 0x8000 != 0 {
                    continue;
                }
                let e = (f16_to_f32(nb) - x).abs();
                assert!(
                    err < e || (err == e && h & 1 == 0),
                    "{x}: {h:#06x} vs {nb:#06x}"
                );
            }
        }
        // An exact tie between two halves goes to the even one: 1 + 2^-11
        // lies halfway between 1 (0x3c00) and the next half (0x3c01).
        assert_eq!(f32_to_f16(1.0 + 2f32.powi(-11)), Some(0x3c00));
        assert_eq!(f32_to_f16(1.0 + 3.0 * 2f32.powi(-11)), Some(0x3c02));
    }

    #[test]
    fn quantised_kernels_match_the_float32_kernel_on_decoded_rows() {
        let dim = 37; // not a multiple of 8, so the tail loop runs too
        let mut rng = rand::rngs::StdRng::seed_from_u64(6);
        for _ in 0..200 {
            let a: Vec<f32> = (0..dim).map(|_| rng.random::<f32>() - 0.5).collect();
            let b: Vec<f32> = (0..dim).map(|_| rng.random::<f32>() - 0.5).collect();
            let h: Vec<u16> = b.iter().map(|&x| f32_to_f16(x).unwrap()).collect();
            let hb: Vec<f32> = h.iter().map(|&x| f16_to_f32(x)).collect();
            let scale = 0.5 / 127.0;
            let c: Vec<i8> = b.iter().map(|&x| (x / scale).round() as i8).collect();
            let cb: Vec<f32> = c.iter().map(|&x| x as f32 * scale).collect();
            for metric in [Metric::Cosine, Metric::L2, Metric::InnerProduct] {
                let close = |x: f32, y: f32| (x - y).abs() <= 1e-5 * (1.0 + y.abs());
                assert!(close(
                    distance_f16(metric, &a, &h),
                    distance(metric, &a, &hb)
                ));
                assert!(close(
                    distance_i8(metric, &a, &c, scale),
                    distance(metric, &a, &cb)
                ));
            }
        }
    }

    #[test]
    fn quantised_storage_round_trips_and_keeps_recall() {
        let (n, dim) = (2000, 32);
        let data = gaussian_data(n, dim, 12);
        let params = HnswParams {
            m: 12,
            ..Default::default()
        };
        let idx = Hnsw::build(data, dim, params);
        let dir = std::env::temp_dir().join(format!("searchcore-hnsw-q-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f32_path = dir.join("f32.hnsw");
        idx.save(&f32_path).unwrap();
        let f32_len = std::fs::metadata(&f32_path).unwrap().len() as usize;
        let queries = gaussian_data(100, dim, 13);
        let truth: Vec<Vec<u32>> = queries
            .chunks(dim)
            .map(|q| idx.brute_force(q, 10).into_iter().map(|x| x.0).collect())
            .collect();
        let recall = |h: &Hnsw| {
            let mut hit = 0;
            for (q, t) in queries.chunks(dim).zip(&truth) {
                let got: Vec<u32> = h.search(q, 10, 64).into_iter().map(|x| x.0).collect();
                hit += got.iter().filter(|g| t.contains(g)).count();
            }
            hit as f64 / (10 * truth.len()) as f64
        };
        let base = recall(&idx);
        // relocating a mapped index (heap, or huge pages) changes no answer
        let relocates = |path: &std::path::Path, storage: Storage| {
            let reference = Hnsw::load(path).unwrap();
            for huge in [false, true] {
                let mut moved = Hnsw::load(path).unwrap();
                assert!(moved.vectors_mapped());
                let r = moved.relocate(huge);
                assert!(!moved.vectors_mapped());
                assert_eq!(moved.storage(), storage);
                assert_eq!(r.vector_bytes, n * dim * storage.value_bytes());
                assert_eq!(r.links_collapse.is_some(), huge);
                assert_eq!(r.vectors_huge.is_some(), huge);
                for q in queries.chunks(dim) {
                    assert_eq!(moved.search(q, 10, 64), reference.search(q, 10, 64));
                }
            }
        };
        let f32_path = dir.join("F32.hnsw");
        idx.save_as(&f32_path, Storage::F32).unwrap();
        relocates(&f32_path, Storage::F32);
        for (storage, min_recall) in [(Storage::F16, base - 0.005), (Storage::I8, base - 0.05)] {
            let path = dir.join(format!("{storage:?}.hnsw"));
            idx.save_as(&path, storage).unwrap();
            // Only the vectors shrink: values are 2 or 1 bytes instead of 4.
            let len = std::fs::metadata(&path).unwrap().len() as usize;
            assert_eq!(f32_len - len, n * dim * (4 - storage.value_bytes()));
            let mapped = Hnsw::load(&path).unwrap();
            let mut bytes = std::io::Cursor::new(std::fs::read(&path).unwrap());
            let heap = Hnsw::load_from(&mut bytes).unwrap();
            assert!(mapped.vectors_mapped() && !heap.vectors_mapped());
            assert_eq!((mapped.storage(), heap.storage()), (storage, storage));
            assert_eq!(mapped.memory_bytes(), heap.memory_bytes());
            for q in queries.chunks(dim) {
                assert_eq!(mapped.search(q, 10, 64), heap.search(q, 10, 64));
            }
            relocates(&path, storage);
            let r = recall(&mapped);
            assert!(
                r >= min_recall,
                "{storage:?}: recall {r} against float32 {base}"
            );
            // A quantised index saves in its own storage by default, to the
            // same bytes, and back to float32 as its decoded values.
            let mut again = Vec::new();
            mapped.save_to(&mut again).unwrap();
            assert_eq!(again, std::fs::read(&path).unwrap());
            let mut wide = Vec::new();
            mapped.save_to_as(&mut wide, Storage::F32).unwrap();
            let wide = Hnsw::load_from(&mut std::io::Cursor::new(wide)).unwrap();
            assert_eq!(wide.storage(), Storage::F32);
            for i in [0u32, 7, n as u32 - 1] {
                assert_eq!(wide.store.vec(i), &mapped.store.row(i)[..]);
            }
            mapped.will_need().unwrap();
        }
        // Float32 keeps writing format version 2, as before this change.
        assert_eq!(std::fs::read(&f32_path).unwrap()[4..8], 2u32.to_le_bytes());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn values_a_half_cannot_hold_are_refused_and_damaged_storage_is_an_error() {
        let dim = 4;
        let data: Vec<f32> = (0..400).map(|i| i as f32 * 1000.0).collect();
        let idx = Hnsw::build(
            data,
            dim,
            HnswParams {
                metric: Metric::L2,
                ..Default::default()
            },
        );
        assert!(idx.save_to_as(&mut Vec::new(), Storage::F16).is_err());
        let mut ok = Vec::new();
        idx.save_to_as(&mut ok, Storage::I8).unwrap();
        // The storage byte and the int8 scale live in the header padding. Each
        // damaged pad must be refused for what it says, not because a wrong
        // storage then reads past the end of the values: a version 3 file
        // naming float32 (byte 0) is refused as such.
        let refused = |bad: Vec<u8>| {
            let err = Hnsw::load_from(&mut std::io::Cursor::new(bad))
                .err()
                .expect("a damaged pad must not load");
            assert!(err.to_string().contains("bad vector storage"), "{err}");
        };
        for byte in [9u8, 0] {
            let mut bad = ok.clone();
            bad[HEADER_BYTES] = byte;
            refused(bad);
        }
        for scale in [f32::NAN, 0.0, -1.0, f32::INFINITY] {
            let mut bad = ok.clone();
            bad[HEADER_BYTES + 1..HEADER_BYTES + 5].copy_from_slice(&scale.to_le_bytes());
            refused(bad);
        }
        for cut in [HEADER_BYTES + 3, VECTORS_AT + 10, ok.len() - 3] {
            assert!(Hnsw::load_from(&mut std::io::Cursor::new(&ok[..cut])).is_err());
        }
    }

    #[test]
    fn batched_brute_force_matches_one_query_at_a_time() {
        let dim = 16;
        // More rows than one block, and a row count that does not divide it.
        let data = random_data(40_000, dim, 21);
        let idx = Hnsw::build(data.clone(), dim, HnswParams::default());
        let mut qs = random_data(50, dim, 22);
        // Rows at the edges of each block, searched for themselves: each must
        // come back first, so a scan that skips a block's first or last row
        // fails here (random queries rarely rank those rows in a top 7).
        let edges = [
            0usize,
            BRUTE_BLOCK - 1,
            BRUTE_BLOCK,
            2 * BRUTE_BLOCK - 1,
            2 * BRUTE_BLOCK,
            39_999,
        ];
        for &r in &edges {
            qs.extend_from_slice(&data[r * dim..(r + 1) * dim]);
        }
        let batch = idx.brute_force_batch(&qs, 7);
        assert_eq!(batch.len(), 50 + edges.len());
        for (q, got) in qs.chunks(dim).zip(&batch) {
            assert_eq!(got, &idx.brute_force(q, 7));
        }
        for (&r, got) in edges.iter().zip(&batch[50..]) {
            assert_eq!(got[0].0 as usize, r, "row {r} must find itself first");
        }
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
                let mut more = h.store.data.decode(0, h.store.data.len()).into_owned();
                more.extend(std::iter::repeat_n(0.0, dim));
                h.store.data = Vectors::F32(Floats::heap(more));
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
