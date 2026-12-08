//! Minimal little-endian binary serialisation helpers shared by the index
//! formats. Each file starts with a 4-byte magic and a u32 version.

use std::io::{self, BufRead, Read, Write};

pub fn write_u8(w: &mut impl Write, v: u8) -> io::Result<()> {
    w.write_all(&[v])
}
pub fn write_u32(w: &mut impl Write, v: u32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
pub fn write_u64(w: &mut impl Write, v: u64) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
pub fn write_f32(w: &mut impl Write, v: f32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
pub fn write_str(w: &mut impl Write, s: &str) -> io::Result<()> {
    write_u32(w, s.len() as u32)?;
    w.write_all(s.as_bytes())
}
pub fn write_u8s(w: &mut impl Write, v: &[u8]) -> io::Result<()> {
    write_u64(w, v.len() as u64)?;
    w.write_all(v)
}
pub fn write_u32s(w: &mut impl Write, v: &[u32]) -> io::Result<()> {
    write_u64(w, v.len() as u64)?;
    let mut buf = Vec::with_capacity(v.len() * 4);
    for x in v {
        buf.extend_from_slice(&x.to_le_bytes());
    }
    w.write_all(&buf)
}
pub fn write_u64s(w: &mut impl Write, v: &[u64]) -> io::Result<()> {
    write_u64(w, v.len() as u64)?;
    let mut buf = Vec::with_capacity(v.len() * 8);
    for x in v {
        buf.extend_from_slice(&x.to_le_bytes());
    }
    w.write_all(&buf)
}
pub fn write_f32s(w: &mut impl Write, v: &[f32]) -> io::Result<()> {
    write_u64(w, v.len() as u64)?;
    // chunked so a 1.5 GB vector table does not need a second copy in memory
    for chunk in v.chunks(1 << 20) {
        let mut buf = Vec::with_capacity(chunk.len() * 4);
        for x in chunk {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        w.write_all(&buf)?;
    }
    Ok(())
}

pub fn read_u8(r: &mut impl Read) -> io::Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}
pub fn read_u32(r: &mut impl Read) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
pub fn read_u64(r: &mut impl Read) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
pub fn read_f32(r: &mut impl Read) -> io::Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}
/// Largest allocation made ahead of the bytes that fill it. A count read from
/// a file is not trusted: a damaged one would otherwise ask for terabytes
/// before the first read could fail.
const CHUNK: usize = 64 << 20;

/// `n` items of `size` bytes each as a byte count, or an error when it
/// overflows (a damaged count, not a real file).
fn byte_count(n: u64, size: usize) -> io::Result<usize> {
    usize::try_from(n)
        .ok()
        .and_then(|n| n.checked_mul(size))
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "length out of range"))
}

/// Exactly `n` bytes, allocated at most `CHUNK` ahead of what was read, so a
/// count larger than the file is an `UnexpectedEof`, not an abort.
fn read_bytes(r: &mut impl Read, n: usize) -> io::Result<Vec<u8>> {
    let mut b = Vec::with_capacity(n.min(CHUNK));
    while b.len() < n {
        let start = b.len();
        b.resize(start + (n - start).min(CHUNK), 0);
        r.read_exact(&mut b[start..])?;
    }
    Ok(b)
}

pub fn read_str(r: &mut impl Read) -> io::Result<String> {
    let n = read_u32(r)? as usize;
    let b = read_bytes(r, n)?;
    String::from_utf8(b).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}
pub fn read_u8s(r: &mut impl Read) -> io::Result<Vec<u8>> {
    let n = byte_count(read_u64(r)?, 1)?;
    read_bytes(r, n)
}
pub fn read_u32s(r: &mut impl Read) -> io::Result<Vec<u32>> {
    let n = byte_count(read_u64(r)?, 4)?;
    let b = read_bytes(r, n)?;
    Ok(b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect())
}
pub fn read_u64s(r: &mut impl Read) -> io::Result<Vec<u64>> {
    let n = byte_count(read_u64(r)?, 8)?;
    let b = read_bytes(r, n)?;
    Ok(b.as_chunks::<8>()
        .0
        .iter()
        .map(|c| u64::from_le_bytes(*c))
        .collect())
}
pub fn read_f32s(r: &mut impl BufRead) -> io::Result<Vec<f32>> {
    let mut remaining = byte_count(read_u64(r)?, 4)?;
    let mut out = Vec::with_capacity((remaining / 4).min(CHUNK / 4));
    let mut buf = vec![0u8; 4 << 20];
    while remaining > 0 {
        let take = remaining.min(buf.len());
        r.read_exact(&mut buf[..take])?;
        out.extend(
            buf[..take]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c)),
        );
        remaining -= take;
    }
    Ok(out)
}

pub fn check_magic(r: &mut impl Read, magic: &[u8; 4], version: u32) -> io::Result<()> {
    let mut m = [0u8; 4];
    r.read_exact(&mut m)?;
    if &m != magic {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "wrong file type",
        ));
    }
    let v = read_u32(r)?;
    if v != version {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported version {v}, expected {version}"),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A count far larger than what follows it: an error, with no attempt to
    /// allocate the count first.
    #[test]
    fn a_count_larger_than_the_data_is_an_error_not_an_abort() {
        let mut huge = (1u64 << 60).to_le_bytes().to_vec();
        huge.extend_from_slice(&[1, 2, 3, 4]);
        assert!(read_u8s(&mut &huge[..]).is_err());
        assert!(read_u32s(&mut &huge[..]).is_err());
        assert!(read_u64s(&mut &huge[..]).is_err());
        assert!(read_f32s(&mut &huge[..]).is_err());
        let max = u64::MAX.to_le_bytes();
        let err = read_u32s(&mut &max[..]).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{err}");
        // 200 MB claimed, 4 bytes present: more than one chunk is asked for.
        let mut big = (50u64 << 20).to_le_bytes().to_vec();
        big.extend_from_slice(&[0; 4]);
        let err = read_u32s(&mut &big[..]).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
    }

    #[test]
    fn lists_round_trip_across_a_chunk_boundary() {
        let v: Vec<u32> = (0..(CHUNK / 4 + 3) as u32).collect();
        let mut bytes = Vec::new();
        write_u32s(&mut bytes, &v).unwrap();
        assert_eq!(read_u32s(&mut &bytes[..]).unwrap(), v);
        let mut bytes = Vec::new();
        write_str(&mut bytes, "héllo").unwrap();
        assert_eq!(read_str(&mut &bytes[..]).unwrap(), "héllo");
    }

    /// Every list type reads back what was written and stops at its own
    /// end: a sentinel written after each list is the next thing read.
    #[test]
    fn each_list_type_round_trips_and_reads_exactly_its_own_bytes() {
        const END: u32 = 0xC0FF_EE11;
        let mut bytes = Vec::new();
        let u8s: Vec<u8> = (0..=255).collect();
        let u32s: Vec<u32> = vec![0, 1, u32::MAX, 0x0102_0304];
        let u64s: Vec<u64> = vec![0, 1, u64::MAX, 0x0102_0304_0506_0708, 1 << 40];
        let f32s: Vec<f32> = vec![0.0, -1.5, f32::MAX, 1e-30];
        write_u8s(&mut bytes, &u8s).unwrap();
        write_u32(&mut bytes, END).unwrap();
        write_u32s(&mut bytes, &u32s).unwrap();
        write_u32(&mut bytes, END).unwrap();
        write_u64s(&mut bytes, &u64s).unwrap();
        write_u32(&mut bytes, END).unwrap();
        write_f32s(&mut bytes, &f32s).unwrap();
        write_u32(&mut bytes, END).unwrap();
        let mut r = &bytes[..];
        assert_eq!(read_u8s(&mut r).unwrap(), u8s);
        assert_eq!(read_u32(&mut r).unwrap(), END);
        assert_eq!(read_u32s(&mut r).unwrap(), u32s);
        assert_eq!(read_u32(&mut r).unwrap(), END);
        assert_eq!(read_u64s(&mut r).unwrap(), u64s);
        assert_eq!(read_u32(&mut r).unwrap(), END);
        assert_eq!(read_f32s(&mut r).unwrap(), f32s);
        assert_eq!(read_u32(&mut r).unwrap(), END);
        assert!(r.is_empty());
    }
}
