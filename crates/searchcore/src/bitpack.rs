//! Fixed-width bit packing of `u32` values.
//!
//! `n` values of `width` bits each are laid end to end, least significant
//! bit first, and the last byte is zero-padded: value `i` occupies bits
//! `i * width .. (i + 1) * width` of the byte string read as one
//! little-endian integer. A width of 0 stores nothing (every value is 0).

/// Bytes `n` values of `width` bits take.
#[inline]
pub fn packed_len(n: usize, width: u32) -> usize {
    (n * width as usize).div_ceil(8)
}

/// Append `values` at `width` bits each to `out`. Every value must fit in
/// `width` bits and `width` must be at most 32.
pub fn pack(values: &[u32], width: u32, out: &mut Vec<u8>) {
    assert!(width <= 32, "width {width} above 32");
    if width == 0 {
        debug_assert!(values.iter().all(|&v| v == 0));
        return;
    }
    out.reserve(packed_len(values.len(), width));
    let (mut acc, mut bits) = (0u64, 0u32);
    for &v in values {
        debug_assert!(
            width == 32 || v >> width == 0,
            "{v} does not fit {width} bits"
        );
        // at most 7 bits are pending, so 7 + 32 fit the accumulator
        acc |= (v as u64) << bits;
        bits += width;
        while bits >= 8 {
            out.push(acc as u8);
            acc >>= 8;
            bits -= 8;
        }
    }
    if bits > 0 {
        out.push(acc as u8);
    }
}

/// Read `out.len()` values of `width` bits from the start of `bytes`.
/// `bytes` must hold at least `packed_len(out.len(), width)` bytes and
/// `width` must be at most 32; both are checked.
pub fn unpack(bytes: &[u8], width: u32, out: &mut [u32]) {
    assert!(width <= 32, "width {width} above 32");
    if width == 0 {
        out.fill(0);
        return;
    }
    let need = packed_len(out.len(), width);
    assert!(bytes.len() >= need, "{} bytes, {need} needed", bytes.len());
    let mask = if width == 32 {
        u32::MAX as u64
    } else {
        (1u64 << width) - 1
    };
    let w = width as usize;
    // Values whose 8-byte window lies inside `bytes`: one unaligned load,
    // a shift of at most 7 and a mask (7 + 32 bits fit the window).
    let fast = if bytes.len() >= 8 {
        (((bytes.len() - 8) * 8) / w + 1).min(out.len())
    } else {
        0
    };
    for (i, o) in out[..fast].iter_mut().enumerate() {
        let bit = i * w;
        let word = u64::from_le_bytes(bytes[bit / 8..bit / 8 + 8].try_into().unwrap());
        *o = ((word >> (bit % 8)) & mask) as u32;
    }
    for (i, o) in out.iter_mut().enumerate().skip(fast) {
        let bit = i * w;
        let start = bit / 8;
        let mut window = [0u8; 8];
        let take = (bytes.len() - start).min(8);
        window[..take].copy_from_slice(&bytes[start..start + take]);
        *o = ((u64::from_le_bytes(window) >> (bit % 8)) & mask) as u32;
    }
}

/// Turn stored gaps into doc ids in place: each value `v` becomes
/// `previous + v + 1`, starting from `prev` (the doc id before the first, or
/// -1 at the start of a list). Returns the last doc id, or `None` when a
/// sum leaves the `u32` range (a corrupt block) or `values` is empty.
#[inline]
pub fn gaps_to_docs(values: &mut [u32], prev: i64) -> Option<u32> {
    let mut last = prev;
    for v in values.iter_mut() {
        last += *v as i64 + 1;
        // Wraps on overflow; the range check below reports it.
        *v = last as u32;
    }
    if values.is_empty() || last > u32::MAX as i64 {
        return None;
    }
    Some(last as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inverted_index::bit_width;
    use proptest::prelude::*;

    #[test]
    fn packed_len_rounds_up_to_a_byte() {
        assert_eq!(packed_len(0, 7), 0);
        assert_eq!(packed_len(128, 0), 0);
        assert_eq!(packed_len(1, 1), 1);
        assert_eq!(packed_len(8, 1), 1);
        assert_eq!(packed_len(9, 1), 2);
        assert_eq!(packed_len(128, 13), 208);
        assert_eq!(packed_len(3, 32), 12);
    }

    /// The layout, byte by byte: 3-bit values 1, 2, 3, 4, 5 are the bits
    /// 001 010 011 100 101 from the low end: 0b11_010_001, 0b1_100_0 ... .
    #[test]
    fn layout_is_least_significant_bit_first() {
        let mut out = Vec::new();
        pack(&[1, 2, 3, 4, 5], 3, &mut out);
        assert_eq!(out, vec![0b1101_0001, 0b0101_1000]);
        let mut back = [0u32; 5];
        unpack(&out, 3, &mut back);
        assert_eq!(back, [1, 2, 3, 4, 5]);
        // pack appends
        pack(&[0xAB], 8, &mut out);
        assert_eq!(out, vec![0b1101_0001, 0b0101_1000, 0xAB]);
    }

    #[test]
    fn width_zero_stores_nothing_and_reads_zeros() {
        let mut out = vec![9u8];
        pack(&[0, 0, 0], 0, &mut out);
        assert_eq!(out, vec![9]);
        let mut back = [7u32; 3];
        unpack(&[], 0, &mut back);
        assert_eq!(back, [0, 0, 0]);
    }

    #[test]
    fn every_width_round_trips_its_largest_values() {
        for width in 1..=32u32 {
            let max = if width == 32 {
                u32::MAX
            } else {
                (1 << width) - 1
            };
            for n in [1usize, 2, 7, 8, 9, 127, 128, 129] {
                let values: Vec<u32> = (0..n)
                    .map(|i| match i % 3 {
                        0 => max,
                        1 => 0,
                        _ => max / 3 + i as u32 % (max / 2 + 1),
                    })
                    .collect();
                let mut bytes = Vec::new();
                pack(&values, width, &mut bytes);
                assert_eq!(bytes.len(), packed_len(n, width), "width {width} n {n}");
                let mut back = vec![u32::MAX; n];
                unpack(&bytes, width, &mut back);
                assert_eq!(back, values, "width {width} n {n}");
                // more bytes after the block do not change what is read
                bytes.extend_from_slice(&[0xFF; 9]);
                let mut again = vec![0u32; n];
                unpack(&bytes, width, &mut again);
                assert_eq!(again, values, "width {width} n {n} with trailing bytes");
            }
        }
    }

    #[test]
    #[should_panic(expected = "needed")]
    fn unpack_refuses_a_short_buffer() {
        let mut back = [0u32; 4];
        unpack(&[0u8; 3], 7, &mut back);
    }

    #[test]
    #[should_panic(expected = "above 32")]
    fn unpack_refuses_a_width_above_32() {
        let mut back = [0u32; 1];
        unpack(&[0u8; 16], 33, &mut back);
    }

    #[test]
    fn gaps_become_doc_ids() {
        let mut v = [5, 0, 0, 9];
        assert_eq!(gaps_to_docs(&mut v, -1), Some(17));
        assert_eq!(v, [5, 6, 7, 17]);
        let mut v = [0, 2];
        assert_eq!(gaps_to_docs(&mut v, 17), Some(21));
        assert_eq!(v, [18, 21]);
        assert_eq!(gaps_to_docs(&mut [], 3), None);
        // the largest doc id is reachable, one past it is not
        let mut v = [u32::MAX];
        assert_eq!(gaps_to_docs(&mut v, -1), Some(u32::MAX));
        let mut v = [u32::MAX - 1, 0];
        assert_eq!(gaps_to_docs(&mut v, -1), Some(u32::MAX));
        let mut v = [u32::MAX, 0];
        assert_eq!(gaps_to_docs(&mut v, -1), None);
        let mut v = [0];
        assert_eq!(gaps_to_docs(&mut v, u32::MAX as i64), None);
    }

    proptest! {
        #[test]
        fn pack_then_unpack_is_the_identity(
            values in proptest::collection::vec(any::<u32>(), 0..300),
            shift in 0u32..32,
        ) {
            let values: Vec<u32> = values.iter().map(|v| v >> shift).collect();
            let width = values.iter().copied().map(bit_width).max().unwrap_or(0);
            let mut bytes = Vec::new();
            pack(&values, width, &mut bytes);
            prop_assert_eq!(bytes.len(), packed_len(values.len(), width));
            let mut back = vec![1u32; values.len()];
            unpack(&bytes, width, &mut back);
            prop_assert_eq!(&back, &values);
            // a wider width than needed round-trips too
            if width < 32 {
                let mut wide = Vec::new();
                pack(&values, width + 1, &mut wide);
                let mut back = vec![1u32; values.len()];
                unpack(&wide, width + 1, &mut back);
                prop_assert_eq!(&back, &values);
            }
        }
    }
}
