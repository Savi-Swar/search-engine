//! Posting lists delta-encoded and bit-packed block by block (index format
//! version 3).
//!
//! A term's postings are cut into the same blocks as the block-max metadata
//! (`size` postings each, the last one shorter). A block stores, for each
//! posting, `doc - previous doc - 1` at the width of the block's largest such
//! value (the previous doc of a term's first posting is -1, and of a later
//! block's first posting the last doc of the block before, which the block
//! metadata holds), then `tf - 1` at the width of the block's largest. Each
//! part is padded to a whole byte. A width of 0 stores nothing.
//!
//! A block decodes without any other block, so a cursor that skips to a
//! document reads the last doc ids of the blocks it passes and decodes one.

use crate::bitpack::{gaps_to_docs, pack, packed_len, unpack};
use crate::inverted_index::{List, bit_width, gallop};
use crate::storage::{Arr, heap};

/// Every posting of an index, packed. Blocks are numbered across all terms
/// in dictionary order, like the block-max metadata.
#[derive(Default)]
pub(crate) struct Packed {
    /// the blocks' bytes back to back: block `g` is `starts[g]..starts[g + 1]`,
    /// its doc gaps first, then its frequencies
    pub(crate) bytes: Arr<u8>,
    /// one entry per block and one more
    pub(crate) starts: Arr<u64>,
    /// two per block: the bits of a doc gap, the bits of a frequency minus one
    pub(crate) widths: Arr<u8>,
}

/// Postings in block `j` of a list of `len` postings cut every `size`.
#[inline]
fn block_len(len: usize, size: usize, j: usize) -> usize {
    (len - j * size).min(size)
}

impl Packed {
    /// Pack raw postings: term `t`'s are `offsets[t]..offsets[t + 1]` of
    /// `docs` and `tfs`, strictly increasing in `docs`. A frequency of 0
    /// cannot be stored and is an error.
    pub(crate) fn from_raw(
        offsets: &[u64],
        docs: &[u32],
        tfs: &[u32],
        size: usize,
    ) -> Result<Packed, &'static str> {
        assert!(size > 0, "block size must be positive");
        let mut bytes = Vec::new();
        let mut starts = vec![0u64];
        let mut widths = Vec::new();
        let (mut gaps, mut freqs) = (Vec::new(), Vec::new());
        for w in offsets.windows(2) {
            let (start, end) = (w[0] as usize, w[1] as usize);
            let mut prev: i64 = -1;
            let mut i = start;
            while i < end {
                let j = (i + size).min(end);
                let (wd, wt) = encode_block(
                    &docs[i..j],
                    &tfs[i..j],
                    &mut prev,
                    (&mut gaps, &mut freqs),
                    &mut bytes,
                )?;
                widths.push(wd);
                widths.push(wt);
                starts.push(bytes.len() as u64);
                i = j;
            }
        }
        Ok(Packed {
            bytes: bytes.into(),
            starts: starts.into(),
            widths: widths.into(),
        })
    }

    /// Decode block `g`'s doc ids into `out`, whose length is the block's
    /// posting count; `prev` is the doc id before the block's first (-1 at
    /// the start of a list). Returns the block's last doc id, or `None` when
    /// a doc id leaves the `u32` range (a corrupt block).
    #[inline]
    pub(crate) fn docs(&self, g: usize, prev: i64, out: &mut [u32]) -> Option<u32> {
        let start = self.starts[g] as usize;
        unpack(&self.bytes[start..], self.widths[2 * g] as u32, out);
        gaps_to_docs(out, prev)
    }

    /// Decode block `g`'s frequencies **minus one** into `out`, whose length
    /// is the block's posting count.
    #[inline]
    pub(crate) fn freqs(&self, g: usize, out: &mut [u32]) {
        let start = self.starts[g] as usize + packed_len(out.len(), self.widths[2 * g] as u32);
        unpack(&self.bytes[start..], self.widths[2 * g + 1] as u32, out);
    }

    /// Whether every block decodes, inside its own bytes, to increasing doc
    /// ids below `m` that end at the block's `last_doc`, with frequencies
    /// that fit a `u32`. `offsets` and `b_offsets` (the postings and blocks
    /// of each term) must already be checked monotonic, to start at 0 and to
    /// have one entry per term plus one, and `b_offsets` to end at
    /// `last_doc.len()`. This reads every posting once; after it, no cursor
    /// over these postings can index out of bounds.
    pub(crate) fn valid(
        &self,
        offsets: &[u64],
        b_offsets: &[u64],
        last_doc: &[u32],
        size: usize,
        m: usize,
    ) -> bool {
        let nb = last_doc.len();
        if size == 0
            || self.widths.len() != 2 * nb
            || self.starts.len() != nb + 1
            || self.starts[0] != 0
            || self.starts[nb] != self.bytes.len() as u64
            || self.widths.iter().any(|&w| w > 32)
        {
            return false;
        }
        // A list holds each document at most once, so no block is longer
        // than the doc count: the buffer never follows a length or a block
        // size that only a corrupt file would claim.
        let longest = offsets.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0);
        let mut buf = vec![0u32; size.min(longest as usize).min(m)];
        for (t, w) in offsets.windows(2).enumerate() {
            let len = (w[1] - w[0]) as usize;
            let (bs, be) = (b_offsets[t] as usize, b_offsets[t + 1] as usize);
            if be - bs != len.div_ceil(size) {
                return false;
            }
            let mut prev: i64 = -1;
            for g in bs..be {
                let n = block_len(len, size, g - bs);
                if n > buf.len() {
                    return false;
                }
                let (wd, wt) = (self.widths[2 * g] as u32, self.widths[2 * g + 1] as u32);
                let need = (packed_len(n, wd) + packed_len(n, wt)) as u64;
                let (s, e) = (self.starts[g], self.starts[g + 1]);
                if e.checked_sub(s) != Some(need) || e > self.bytes.len() as u64 {
                    return false;
                }
                let out = &mut buf[..n];
                match self.docs(g, prev, out) {
                    Some(last) if last == last_doc[g] && (last as usize) < m => prev = last as i64,
                    _ => return false,
                }
                // Only a 32-bit frequency field can hold the one value whose
                // frequency (stored + 1) does not fit.
                if wt == 32 {
                    self.freqs(g, out);
                    if out.contains(&u32::MAX) {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Every posting, unpacked: the `docs` and `tfs` arrays of a raw index.
    /// The packed data must be `valid` for the same arguments.
    pub(crate) fn to_raw(
        &self,
        offsets: &[u64],
        b_offsets: &[u64],
        size: usize,
    ) -> (Vec<u32>, Vec<u32>) {
        let total = offsets.last().copied().unwrap_or(0) as usize;
        let (mut docs, mut tfs) = (vec![0u32; total], vec![0u32; total]);
        for (t, w) in offsets.windows(2).enumerate() {
            let (start, len) = (w[0] as usize, (w[1] - w[0]) as usize);
            let bs = b_offsets[t] as usize;
            let mut prev: i64 = -1;
            for j in 0..len.div_ceil(size) {
                let n = block_len(len, size, j);
                let at = start + j * size;
                let last = self.docs(bs + j, prev, &mut docs[at..at + n]);
                prev = last.map_or(prev, |d| d as i64);
                let out = &mut tfs[at..at + n];
                self.freqs(bs + j, out);
                for f in out {
                    *f += 1;
                }
            }
        }
        (docs, tfs)
    }

    pub(crate) fn heap_bytes(&self) -> usize {
        heap(&self.bytes) + heap(&self.starts) + heap(&self.widths)
    }

    pub(crate) fn is_mapped(&self) -> bool {
        self.bytes.is_mapped()
    }
}

/// Append one block of a posting list to `bytes`: `doc - previous doc - 1`
/// of each posting at the widest one's bit width, then `tf - 1` at its
/// widest, each part padded to a byte. `prev` is the doc id before the
/// block's first (-1 at the start of a list) and is left at the block's
/// last. `scratch` is two buffers reused between calls. Returns the two
/// widths. The one encoder: `Packed::from_raw` and the streaming merge both
/// write through it, so their files agree byte for byte.
pub(crate) fn encode_block(
    docs: &[u32],
    tfs: &[u32],
    prev: &mut i64,
    scratch: (&mut Vec<u32>, &mut Vec<u32>),
    bytes: &mut Vec<u8>,
) -> Result<(u8, u8), &'static str> {
    let (gaps, freqs) = scratch;
    gaps.clear();
    freqs.clear();
    let (mut max_gap, mut max_freq) = (0u32, 0u32);
    for (&d, &tf) in docs.iter().zip(tfs) {
        let d = d as i64;
        if d <= *prev {
            return Err("doc ids of a posting list are not increasing");
        }
        let gap = (d - *prev - 1) as u32;
        *prev = d;
        let freq = tf
            .checked_sub(1)
            .ok_or("a posting with frequency 0 cannot be packed")?;
        max_gap = max_gap.max(gap);
        max_freq = max_freq.max(freq);
        gaps.push(gap);
        freqs.push(freq);
    }
    let (wd, wt) = (bit_width(max_gap), bit_width(max_freq));
    pack(gaps, wd, bytes);
    pack(freqs, wt, bytes);
    Ok((wd as u8, wt as u8))
}

/// A cursor over one term's packed postings. It holds one decoded block of
/// doc ids, and that block's frequencies once one of them is asked for.
#[derive(Clone)]
pub(crate) struct PackedList<'a> {
    packed: &'a Packed,
    /// the last doc id of each of this term's blocks
    last_docs: &'a [u32],
    /// the number of the term's first block
    first: usize,
    /// postings per block
    size: usize,
    len: usize,
    pos: usize,
    /// the current doc id, `u32::MAX` past the end
    cur: u32,
    /// which of the term's blocks `docs` holds
    block: usize,
    /// the current posting's place in `docs`
    i: usize,
    /// postings in the decoded block
    n: usize,
    docs: Vec<u32>,
    /// frequencies minus one of block `freq_block`
    freqs: Vec<u32>,
    freq_block: usize,
}

impl<'a> PackedList<'a> {
    /// A cursor at the first of `len` postings whose blocks start at number
    /// `first` and end in the doc ids `last_docs`.
    pub(crate) fn new(
        packed: &'a Packed,
        last_docs: &'a [u32],
        first: usize,
        size: usize,
        len: usize,
    ) -> Self {
        let cap = size.min(len);
        let mut list = PackedList {
            packed,
            last_docs,
            first,
            size,
            len,
            pos: 0,
            cur: u32::MAX,
            block: 0,
            i: 0,
            n: 0,
            docs: vec![0; cap],
            freqs: vec![0; cap],
            freq_block: usize::MAX,
        };
        if len > 0 {
            list.load(0);
            list.cur = list.docs[0];
        }
        list
    }

    /// Decode block `b` of the term and stand on its first posting.
    #[inline]
    fn load(&mut self, b: usize) {
        let n = block_len(self.len, self.size, b);
        let prev = if b == 0 {
            -1
        } else {
            self.last_docs[b - 1] as i64
        };
        self.packed.docs(self.first + b, prev, &mut self.docs[..n]);
        self.block = b;
        self.n = n;
        self.i = 0;
    }
}

impl List for PackedList<'_> {
    #[inline]
    fn len(&self) -> usize {
        self.len
    }
    #[inline]
    fn pos(&self) -> usize {
        self.pos
    }
    #[inline]
    fn doc(&self) -> u32 {
        self.cur
    }
    #[inline]
    fn tf(&mut self) -> u32 {
        if self.freq_block != self.block {
            self.packed
                .freqs(self.first + self.block, &mut self.freqs[..self.n]);
            self.freq_block = self.block;
        }
        self.freqs[self.i] + 1
    }
    #[inline]
    fn advance(&mut self) {
        self.pos += 1;
        self.i += 1;
        if self.i < self.n {
            self.cur = self.docs[self.i];
        } else if self.pos < self.len {
            self.load(self.block + 1);
            self.cur = self.docs[0];
        } else {
            self.cur = u32::MAX;
        }
    }
    #[inline]
    fn seek(&mut self, target: u32) -> u64 {
        if self.cur >= target {
            return 0;
        }
        // Not at the end (`cur` would be `u32::MAX`), so `block` is decoded.
        let old = self.pos;
        if self.last_docs[self.block] < target {
            let b = self.block + 1 + gallop(&self.last_docs[self.block + 1..], target);
            if b >= self.last_docs.len() {
                self.pos = self.len;
                self.i = self.n;
                self.cur = u32::MAX;
                return (self.len - old) as u64;
            }
            self.load(b);
        }
        // The block's last doc id is at least `target`, so this stays inside it.
        self.i += gallop(&self.docs[self.i..self.n], target);
        self.pos = self.block * self.size + self.i;
        self.cur = self.docs[self.i];
        (self.pos - old) as u64
    }
    #[inline]
    fn peek(&self, ahead: usize) -> Option<u32> {
        // Only inside the decoded block: the last few postings of a block
        // go without a hint.
        if self.i + ahead < self.n {
            Some(self.docs[self.i + ahead])
        } else {
            None
        }
    }
    fn mass_points(&self, _size: usize, out: &mut Vec<(u32, u64)>) {
        for (b, &d) in self.last_docs.iter().enumerate() {
            out.push((d, block_len(self.len, self.size, b) as u64));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// Raw arrays of a few lists: `(offsets, docs, tfs)`.
    fn raw(lists: &[Vec<(u32, u32)>]) -> (Vec<u64>, Vec<u32>, Vec<u32>) {
        let (mut offsets, mut docs, mut tfs) = (vec![0u64], Vec::new(), Vec::new());
        for l in lists {
            for &(d, f) in l {
                docs.push(d);
                tfs.push(f);
            }
            offsets.push(docs.len() as u64);
        }
        (offsets, docs, tfs)
    }

    /// Block offsets and last doc ids as `compute_blocks` gives them.
    fn blocks(offsets: &[u64], docs: &[u32], size: usize) -> (Vec<u64>, Vec<u32>) {
        let (mut b_offsets, mut last) = (vec![0u64], Vec::new());
        for w in offsets.windows(2) {
            for chunk in docs[w[0] as usize..w[1] as usize].chunks(size) {
                last.push(*chunk.last().unwrap());
            }
            b_offsets.push(last.len() as u64);
        }
        (b_offsets, last)
    }

    /// The layout byte by byte: one list of five postings in blocks of four.
    /// Docs 0, 1, 3, 10 have gaps 0, 0, 1, 6 (3 bits each: 12 bits, two
    /// bytes) and frequencies 1, 2, 1, 4 are stored as 0, 1, 0, 3 (2 bits:
    /// one byte). The second block is doc 300 alone: the gap from 10 is 289
    /// (9 bits, two bytes) and frequency 1 stores nothing.
    #[test]
    fn layout_of_two_blocks() {
        let (offsets, docs, tfs) = raw(&[vec![(0, 1), (1, 2), (3, 1), (10, 4), (300, 1)]]);
        let p = Packed::from_raw(&offsets, &docs, &tfs, 4).unwrap();
        assert_eq!(&*p.widths, &[3, 2, 9, 0]);
        assert_eq!(&*p.starts, &[0, 3, 5]);
        // gaps 0,0,1,6 at 3 bits: 000 000 001 110 from the low end
        // = 0b01_000_000, 0b0000_1100; freqs 0,1,0,3 at 2 bits = 0b11_00_01_00
        assert_eq!(
            &*p.bytes,
            &[0b0100_0000, 0b0000_1100, 0b1100_0100, 289u16 as u8, 1]
        );
        let (b_offsets, last) = blocks(&offsets, &docs, 4);
        assert!(p.valid(&offsets, &b_offsets, &last, 4, 301));
        assert_eq!(p.to_raw(&offsets, &b_offsets, 4), (docs, tfs));
    }

    #[test]
    fn frequency_zero_and_unsorted_docs_cannot_be_packed() {
        let (offsets, docs, tfs) = raw(&[vec![(0, 1), (1, 0)]]);
        assert!(Packed::from_raw(&offsets, &docs, &tfs, 4).is_err());
        let (offsets, docs, tfs) = raw(&[vec![(5, 1), (5, 1)]]);
        assert!(Packed::from_raw(&offsets, &docs, &tfs, 4).is_err());
        let (offsets, docs, tfs) = raw(&[vec![(5, 1), (4, 1)]]);
        assert!(Packed::from_raw(&offsets, &docs, &tfs, 4).is_err());
    }

    /// The widest values: doc id `u32::MAX - 1` first in a list (a 32-bit
    /// gap) and frequency `u32::MAX` (stored as `u32::MAX - 1`).
    #[test]
    fn extreme_values_round_trip() {
        let big = u32::MAX - 1;
        let (offsets, docs, tfs) = raw(&[vec![(big, u32::MAX)], vec![(0, 1), (big, 7)]]);
        let p = Packed::from_raw(&offsets, &docs, &tfs, 128).unwrap();
        assert_eq!(&*p.widths, &[32, 32, 32, 3]);
        let (b_offsets, last) = blocks(&offsets, &docs, 128);
        assert!(p.valid(&offsets, &b_offsets, &last, 128, u32::MAX as usize));
        assert!(
            !p.valid(&offsets, &b_offsets, &last, 128, big as usize),
            "a doc id must be below the doc count"
        );
        assert_eq!(p.to_raw(&offsets, &b_offsets, 128), (docs, tfs));
    }

    fn list_of(n: usize, seed: u64) -> Vec<(u32, u32)> {
        use rand::{RngExt, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let mut d = 0u32;
        (0..n)
            .map(|i| {
                d += if i == 0 {
                    rng.random_range(0..50)
                } else {
                    rng.random_range(1..400)
                };
                (d, rng.random_range(1..9))
            })
            .collect()
    }

    /// One valid packing and, per mutation, what `valid` must refuse.
    #[test]
    fn valid_refuses_each_inconsistency() {
        let lists = vec![list_of(300, 1), list_of(7, 2), list_of(128, 3)];
        let (offsets, docs, tfs) = raw(&lists);
        let (b_offsets, last) = blocks(&offsets, &docs, 128);
        let m = *docs.iter().max().unwrap() as usize + 1;
        let good = || Packed::from_raw(&offsets, &docs, &tfs, 128).unwrap();
        let check = |p: &Packed| p.valid(&offsets, &b_offsets, &last, 128, m);
        assert!(check(&good()));
        let own = |a: &Arr<u8>| a.to_vec();

        let mut p = good();
        let mut w = own(&p.widths);
        w[0] = 33;
        p.widths = w.into();
        assert!(!check(&p), "a width above 32");

        let mut p = good();
        let mut w = own(&p.widths);
        w[2] += 1;
        p.widths = w.into();
        assert!(!check(&p), "a width that does not match the block's bytes");

        let mut p = good();
        let mut b = own(&p.bytes);
        b[0] ^= 1;
        p.bytes = b.into();
        assert!(!check(&p), "a changed gap moves the block's last doc id");

        let mut p = good();
        let mut b = own(&p.bytes);
        b.push(0);
        p.bytes = b.into();
        assert!(!check(&p), "bytes past the last block");

        let mut p = good();
        let mut s = p.starts.to_vec();
        s[1] += 1;
        p.starts = s.into();
        assert!(!check(&p), "a moved block start");

        let mut p = good();
        let mut s = p.starts.to_vec();
        s.pop();
        p.starts = s.into();
        assert!(!check(&p), "a missing block start");

        // the same postings cut differently from the metadata
        let other = Packed::from_raw(&offsets, &docs, &tfs, 64).unwrap();
        assert!(!check(&other), "blocks of another size");
        // a doc id at or past the doc count
        assert!(!good().valid(&offsets, &b_offsets, &last, 128, m - 1));
        // a last doc id the metadata does not agree with
        let mut wrong = last.clone();
        wrong[1] += 1;
        assert!(!good().valid(&offsets, &b_offsets, &wrong, 128, m + 1));
        // one block too few for a term
        let mut fewer = b_offsets.clone();
        fewer[1] -= 1;
        assert!(!good().valid(&offsets, &fewer, &last, 128, m));
    }

    /// Three files that one check each stands against; with that check gone,
    /// the first two panic in `unpack` and the third reads past `widths` in
    /// a query.
    #[test]
    fn valid_refuses_what_only_one_check_stops() {
        // one posting whose doc-id width is 40 bits, with the 5 bytes that
        // width would take: everything agrees but the width itself
        let wide = Packed {
            bytes: vec![0u8; 5].into(),
            starts: vec![0u64, 5].into(),
            widths: vec![40u8, 0].into(),
        };
        assert!(!wide.valid(&[0, 1], &[0, 1], &[0], 128, 1));
        // the same posting at the widest width there is, to show the shape
        // is otherwise a valid one
        let widest = Packed {
            bytes: vec![0u8; 4].into(),
            starts: vec![0u64, 4].into(),
            widths: vec![32u8, 0].into(),
        };
        assert!(widest.valid(&[0, 1], &[0, 1], &[0], 128, 1));

        // one posting at 8 bits whose block is given no bytes
        let empty = Packed {
            bytes: Vec::new().into(),
            starts: vec![0u64, 0].into(),
            widths: vec![8u8, 0].into(),
        };
        assert!(!empty.valid(&[0, 1], &[0, 1], &[0], 128, 1));

        // 200 postings in blocks of 128 need two blocks; the metadata holds
        // one, a valid block of documents 0..=127
        let short = Packed {
            bytes: Vec::new().into(),
            starts: vec![0u64, 0].into(),
            widths: vec![0u8, 0].into(),
        };
        assert!(!short.valid(&[0, 200], &[0, 1], &[127], 128, 200));
        // with the 128 postings that one block holds, the same data is valid
        assert!(short.valid(&[0, 128], &[0, 1], &[127], 128, 200));
    }

    /// A list of 2^40 consecutive documents takes no bytes at width 0, so
    /// only the doc count can refuse it; the check must not allocate a
    /// buffer of that length first.
    #[test]
    fn valid_refuses_a_list_longer_than_the_doc_count_without_allocating_it() {
        let p = Packed {
            bytes: Vec::new().into(),
            starts: vec![0u64, 0].into(),
            widths: vec![0u8, 0].into(),
        };
        let (offsets, b_offsets) = ([0u64, 1 << 40], [0u64, 1]);
        assert!(!p.valid(&offsets, &b_offsets, &[5], 1 << 41, 6));
        // the same shape at a length the doc count allows is a valid list
        // of documents 0..=5, each with frequency 1
        assert!(p.valid(&[0, 6], &b_offsets, &[5], 1 << 41, 6));
        assert_eq!(
            p.to_raw(&[0, 6], &b_offsets, 1 << 41),
            (vec![0, 1, 2, 3, 4, 5], vec![1; 6])
        );
    }

    /// A stored frequency of `u32::MAX` would be frequency 2^32.
    #[test]
    fn valid_refuses_a_frequency_that_does_not_fit() {
        let (offsets, docs, tfs) = raw(&[vec![(3, u32::MAX)]]);
        let (b_offsets, last) = blocks(&offsets, &docs, 128);
        let mut p = Packed::from_raw(&offsets, &docs, &tfs, 128).unwrap();
        assert!(p.valid(&offsets, &b_offsets, &last, 128, 4));
        let mut b = p.bytes.to_vec();
        let n = b.len();
        b[n - 4..].copy_from_slice(&u32::MAX.to_le_bytes());
        p.bytes = b.into();
        assert!(!p.valid(&offsets, &b_offsets, &last, 128, 4));
    }

    /// The cursor against a plain walk of the list: every posting by
    /// `advance`, and the position and count of a `seek` from every place.
    fn check_cursor(list: &[(u32, u32)], size: usize, targets: &[u32]) {
        let (offsets, docs, tfs) = raw(&[vec![(1, 1)], list.to_vec()]);
        let p = Packed::from_raw(&offsets, &docs, &tfs, size).unwrap();
        let (b_offsets, last) = blocks(&offsets, &docs, size);
        let (bs, be) = (b_offsets[1] as usize, b_offsets[2] as usize);
        let new = || PackedList::new(&p, &last[bs..be], bs, size, list.len());

        let mut c = new();
        assert_eq!(c.len(), list.len());
        for (i, &(d, f)) in list.iter().enumerate() {
            assert_eq!((c.pos(), c.doc()), (i, d));
            // frequencies are read for some postings only, as a query does
            if i % 3 != 1 {
                assert_eq!(c.tf(), f, "tf at {i}");
            }
            for ahead in [1usize, 8] {
                if let Some(next) = c.peek(ahead) {
                    assert_eq!(next, list[i + ahead].0, "peek {ahead} at {i}");
                }
            }
            c.advance();
        }
        assert_eq!((c.pos(), c.doc()), (list.len(), u32::MAX));
        assert_eq!(c.peek(1), None);
        assert_eq!(c.seek(7), 0);

        for &t in targets {
            for from in (0..list.len()).step_by((list.len() / 7).max(1)) {
                let mut c = new();
                for _ in 0..from {
                    c.advance();
                }
                let want = from + list[from..].partition_point(|&(d, _)| d < t);
                assert_eq!(c.seek(t), (want - from) as u64, "seek {t} from {from}");
                assert_eq!(c.pos(), want);
                match list.get(want) {
                    Some(&(d, f)) => {
                        assert_eq!(c.doc(), d);
                        assert_eq!(c.tf(), f);
                    }
                    None => assert_eq!(c.doc(), u32::MAX),
                }
                // a second seek to the same place does not move
                assert_eq!(c.seek(t), 0);
            }
        }
    }

    #[test]
    fn cursor_walks_and_seeks_like_the_raw_list() {
        for (n, size) in [
            (1usize, 4usize),
            (4, 4),
            (5, 4),
            (129, 128),
            (700, 128),
            (700, 1),
        ] {
            let list = list_of(n, n as u64 + size as u64);
            let last = list.last().unwrap().0;
            let mut targets = vec![0, 1, last - 1, last, last + 1, u32::MAX];
            targets.extend(list.iter().step_by(11).flat_map(|&(d, _)| [d, d + 1]));
            check_cursor(&list, size, &targets);
        }
    }

    #[test]
    fn an_empty_list_is_at_its_end() {
        let p = Packed::from_raw(&[0, 0], &[], &[], 128).unwrap();
        let mut c = PackedList::new(&p, &[], 0, 128, 0);
        assert_eq!((c.len(), c.pos(), c.doc()), (0, 0, u32::MAX));
        assert_eq!(c.seek(5), 0);
        assert_eq!(c.peek(0), None);
        c.advance();
        assert_eq!(c.doc(), u32::MAX);
    }

    proptest! {
        /// Any lists, any block size: packing then unpacking gives the lists
        /// back, the packing is valid, and its size is the sum the estimate
        /// counts (each part of each block rounded up to a byte).
        #[test]
        fn round_trip_and_size(
            lists in prop::collection::vec(
                prop::collection::vec((0u32..5000, 1u32..70000), 0..300), 1..5),
            size in 1usize..200,
        ) {
            let lists: Vec<Vec<(u32, u32)>> = lists
                .into_iter()
                .map(|l| {
                    let mut d = -1i64;
                    l.into_iter()
                        .map(|(gap, f)| {
                            d += gap as i64 + 1;
                            (d as u32, f)
                        })
                        .collect()
                })
                .collect();
            let (offsets, docs, tfs) = raw(&lists);
            let p = Packed::from_raw(&offsets, &docs, &tfs, size).unwrap();
            let (b_offsets, last) = blocks(&offsets, &docs, size);
            let m = docs.iter().max().map_or(0, |&d| d as usize + 1);
            prop_assert!(p.valid(&offsets, &b_offsets, &last, size, m));
            let mut want = 0usize;
            for l in &lists {
                let mut prev = -1i64;
                for chunk in l.chunks(size) {
                    let (mut g, mut f) = (0u32, 0u32);
                    for &(d, tf) in chunk {
                        g = g.max((d as i64 - prev - 1) as u32);
                        prev = d as i64;
                        f = f.max(tf - 1);
                    }
                    want += packed_len(chunk.len(), bit_width(g))
                        + packed_len(chunk.len(), bit_width(f));
                }
            }
            prop_assert_eq!(p.bytes.len(), want);
            prop_assert_eq!(p.widths.len(), 2 * last.len());
            prop_assert_eq!(p.to_raw(&offsets, &b_offsets, size), (docs, tfs));
        }
    }
}
