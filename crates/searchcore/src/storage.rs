//! Arrays that live either on the heap or in a read-only memory map.
//!
//! A saved index (format version 2) lays every array out at an 8-byte aligned
//! offset in little-endian order, so a loaded index can point straight into a
//! map of the file instead of copying it. Mapped pages are clean page cache:
//! the kernel reads them on first touch and can drop them under memory
//! pressure, so they do not count towards the process's footprint.
//!
//! The map is shared and read-only. The file must not be changed in place
//! while it is mapped; `InvertedIndex::save` writes a new file and renames it
//! over the old path, which leaves existing maps on the old inode.

use memmap2::Mmap;
use std::io::{self, Write};
use std::ops::Deref;
use std::sync::Arc;

#[cfg(target_endian = "big")]
compile_error!(
    "index files are little-endian and mapped as-is; big-endian hosts are not supported"
);

/// Plain little-endian integers that any aligned byte pattern is a valid value of.
///
/// # Safety
///
/// `Reader::arr` turns mapped bytes into `&[T]`, so every bit pattern of
/// `size_of::<T>()` bytes must be a valid `T` (true for the unsigned integers
/// implemented here, false for `bool`, `char` or references).
pub unsafe trait Plain: Copy + 'static {
    fn write_le(v: &[Self], w: &mut impl Write) -> io::Result<()>;
}

macro_rules! plain {
    ($($t:ty),*) => {$(
        // SAFETY: every bit pattern is a valid unsigned integer.
        unsafe impl Plain for $t {
            fn write_le(v: &[Self], w: &mut impl Write) -> io::Result<()> {
                for chunk in v.chunks(1 << 16) {
                    let mut buf = Vec::with_capacity(chunk.len() * size_of::<$t>());
                    for x in chunk {
                        buf.extend_from_slice(&x.to_le_bytes());
                    }
                    w.write_all(&buf)?;
                }
                Ok(())
            }
        }
    )*};
}
plain!(u8, u32, u64);

/// A slice of `T` that is either owned or a window into a shared map.
pub enum Arr<T: Plain> {
    Owned(Vec<T>),
    Mapped {
        map: Arc<Mmap>,
        offset: usize,
        len: usize,
    },
}

impl<T: Plain> Default for Arr<T> {
    fn default() -> Self {
        Arr::Owned(Vec::new())
    }
}

impl<T: Plain> From<Vec<T>> for Arr<T> {
    fn from(v: Vec<T>) -> Self {
        Arr::Owned(v)
    }
}

impl<T: Plain> Deref for Arr<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        match self {
            Arr::Owned(v) => v,
            Arr::Mapped { map, offset, len } => {
                // SAFETY: `Reader::arr` checked that `offset..offset + len *
                // size_of::<T>()` lies inside the map and that `offset` is a
                // multiple of `align_of::<T>()` (the map itself is page
                // aligned); `T` is a plain integer, valid for any bytes; the
                // map lives as long as `self` through the Arc.
                unsafe { std::slice::from_raw_parts(map.as_ptr().add(*offset) as *const T, *len) }
            }
        }
    }
}

impl<T: Plain> Arr<T> {
    pub fn is_mapped(&self) -> bool {
        matches!(self, Arr::Mapped { .. })
    }

    /// The file map a mapped array reads from.
    pub fn map(&self) -> Option<&Arc<Mmap>> {
        match self {
            Arr::Mapped { map, .. } => Some(map),
            Arr::Owned(_) => None,
        }
    }
}

/// Strings stored as one byte blob plus the end offset of each string.
#[derive(Default)]
pub struct StrTable {
    bytes: Arr<u8>,
    ends: Arr<u64>,
}

impl StrTable {
    pub fn from_strings<S: AsRef<str>>(items: &[S]) -> StrTable {
        let mut bytes = Vec::new();
        let mut ends = Vec::with_capacity(items.len());
        for s in items {
            bytes.extend_from_slice(s.as_ref().as_bytes());
            ends.push(bytes.len() as u64);
        }
        StrTable {
            bytes: bytes.into(),
            ends: ends.into(),
        }
    }

    pub fn len(&self) -> usize {
        self.ends.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }

    pub fn get(&self, i: usize) -> &str {
        let start = if i == 0 { 0 } else { self.ends[i - 1] as usize };
        let end = self.ends[i] as usize;
        // SAFETY: the blob was built from `&str`s or checked to be UTF-8 at
        // load, and every boundary in `ends` was checked to be a char boundary.
        unsafe { std::str::from_utf8_unchecked(&self.bytes[start..end]) }
    }

    pub fn iter(&self) -> impl Iterator<Item = &str> {
        (0..self.len()).map(|i| self.get(i))
    }

    /// Bytes held on the heap (0 when mapped).
    pub fn heap_bytes(&self) -> usize {
        heap(&self.bytes) + heap(&self.ends)
    }

    /// Bytes of the string blob and of the end offsets, as written to a file.
    pub fn payload_bytes(&self) -> (usize, usize) {
        (self.bytes.len(), self.ends.len() * 8)
    }

    pub fn is_mapped(&self) -> bool {
        self.bytes.is_mapped()
    }

    fn write(&self, w: &mut Writer<impl Write>) -> io::Result<()> {
        w.arr(&self.bytes)?;
        w.arr(&self.ends)
    }

    fn read(r: &mut Reader) -> io::Result<StrTable> {
        let bytes: Arr<u8> = r.arr()?;
        let ends: Arr<u64> = r.arr()?;
        let text = std::str::from_utf8(&bytes).map_err(|_| invalid("string table is not UTF-8"))?;
        let mut prev = 0u64;
        for &e in ends.iter() {
            if e < prev || e as usize > text.len() || !text.is_char_boundary(e as usize) {
                return Err(invalid("bad string table offsets"));
            }
            prev = e;
        }
        if prev as usize != text.len() {
            return Err(invalid("string table offsets do not cover the blob"));
        }
        Ok(StrTable { bytes, ends })
    }
}

pub fn heap<T: Plain>(a: &Arr<T>) -> usize {
    match a {
        Arr::Owned(v) => v.capacity() * size_of::<T>(),
        Arr::Mapped { .. } => 0,
    }
}

pub fn invalid(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.to_string())
}

/// Writes 8-byte aligned sections: a `u64` element count, the elements
/// little-endian, zero padding to the next multiple of 8.
pub struct Writer<W: Write> {
    w: W,
    pos: usize,
}

impl<W: Write> Writer<W> {
    /// `w` must be at a multiple of 8 bytes into the file, `pos` bytes in.
    pub fn new(w: W, pos: usize) -> Self {
        assert!(pos.is_multiple_of(8), "sections start 8-byte aligned");
        Writer { w, pos }
    }

    pub fn arr<T: Plain>(&mut self, v: &[T]) -> io::Result<()> {
        self.w.write_all(&(v.len() as u64).to_le_bytes())?;
        T::write_le(v, &mut self.w)?;
        let n = 8 + std::mem::size_of_val(v);
        let pad = (8 - n % 8) % 8;
        self.w.write_all(&[0u8; 8][..pad])?;
        self.pos += n + pad;
        Ok(())
    }

    pub fn strings(&mut self, t: &StrTable) -> io::Result<()> {
        t.write(self)
    }

    /// A `u8` section whose `len` bytes are read from `r`: what `arr` writes
    /// for a byte slice, for a payload too large to hold. An `r` that ends
    /// early is an error.
    pub fn bytes_from(&mut self, len: u64, r: impl io::Read) -> io::Result<()> {
        self.w.write_all(&len.to_le_bytes())?;
        let copied = io::copy(&mut r.take(len), &mut self.w)?;
        if copied != len {
            return Err(invalid("section source ended early"));
        }
        let n = 8 + len as usize;
        let pad = (8 - n % 8) % 8;
        self.w.write_all(&[0u8; 8][..pad])?;
        self.pos += n + pad;
        Ok(())
    }

    pub fn into_inner(self) -> W {
        self.w
    }
}

/// Reads the sections `Writer` wrote, as windows into one map.
pub struct Reader {
    map: Arc<Mmap>,
    pos: usize,
}

impl Reader {
    pub fn new(map: Arc<Mmap>, pos: usize) -> Self {
        Reader { map, pos }
    }

    fn u64_at(&self, at: usize) -> io::Result<u64> {
        let b = self
            .map
            .get(at..at + 8)
            .ok_or_else(|| invalid("index file truncated"))?;
        Ok(u64::from_le_bytes(b.try_into().unwrap()))
    }

    pub fn arr<T: Plain>(&mut self) -> io::Result<Arr<T>> {
        let len = self.u64_at(self.pos)? as usize;
        let offset = self.pos + 8;
        let bytes = len
            .checked_mul(size_of::<T>())
            .ok_or_else(|| invalid("section too large"))?;
        let end = offset
            .checked_add(bytes)
            .filter(|&e| e <= self.map.len())
            .ok_or_else(|| invalid("index file truncated"))?;
        if !offset.is_multiple_of(align_of::<T>())
            || !(self.map.as_ptr() as usize).is_multiple_of(align_of::<T>())
        {
            return Err(invalid("misaligned section"));
        }
        self.pos = end.div_ceil(8) * 8;
        Ok(Arr::Mapped {
            map: self.map.clone(),
            offset,
            len,
        })
    }

    pub fn strings(&mut self) -> io::Result<StrTable> {
        StrTable::read(self)
    }

    pub fn at_end(&self) -> bool {
        self.pos >= self.map.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;

    #[test]
    fn a_streamed_section_is_what_arr_writes_and_a_short_source_is_an_error() {
        let bytes: Vec<u8> = (0..13u8).collect();
        let mut whole = Writer::new(Vec::new(), 0);
        whole.arr(&bytes).unwrap();
        let mut streamed = Writer::new(Vec::new(), 0);
        streamed.bytes_from(13, &bytes[..]).unwrap();
        assert_eq!(streamed.into_inner(), whole.into_inner());
        // a longer source is read only as far as the length given
        let mut longer = Writer::new(Vec::new(), 0);
        longer.bytes_from(5, &bytes[..]).unwrap();
        let mut five = Writer::new(Vec::new(), 0);
        five.arr(&bytes[..5]).unwrap();
        assert_eq!(longer.into_inner(), five.into_inner());
        // a source one byte short is refused, not padded
        let mut short = Writer::new(Vec::new(), 0);
        let err = short.bytes_from(14, &bytes[..]).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn sections_round_trip_through_a_map() {
        let dir = std::env::temp_dir().join(format!("se-storage-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("s.bin");
        let names = StrTable::from_strings(&["", "a", "héllo", "zz"]);
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&[7u8; 8]).unwrap();
            let mut w = Writer::new(&mut f, 8);
            w.arr::<u8>(&[1, 2, 3]).unwrap();
            w.arr::<u32>(&[10, 20, 30]).unwrap();
            w.arr::<u64>(&[u64::MAX]).unwrap();
            w.strings(&names).unwrap();
        }
        let map = Arc::new(unsafe { Mmap::map(&File::open(&path).unwrap()).unwrap() });
        let mut r = Reader::new(map, 8);
        assert_eq!(&*r.arr::<u8>().unwrap(), &[1, 2, 3]);
        let b: Arr<u32> = r.arr().unwrap();
        assert!(b.is_mapped());
        assert_eq!(&*b, &[10, 20, 30]);
        assert_eq!(&*r.arr::<u64>().unwrap(), &[u64::MAX]);
        let s = r.strings().unwrap();
        assert_eq!(s.iter().collect::<Vec<_>>(), vec!["", "a", "héllo", "zz"]);
        assert!(r.at_end());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn truncated_file_is_an_error_not_a_panic() {
        let dir = std::env::temp_dir().join(format!("se-storage-t-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.bin");
        let mut f = File::create(&path).unwrap();
        f.write_all(&100u64.to_le_bytes()).unwrap();
        f.write_all(&[0u8; 16]).unwrap();
        drop(f);
        let map = Arc::new(unsafe { Mmap::map(&File::open(&path).unwrap()).unwrap() });
        assert!(Reader::new(map, 0).arr::<u32>().is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn non_utf8_or_bad_offsets_are_rejected() {
        let dir = std::env::temp_dir().join(format!("se-storage-u-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (blob, ends) in [
            (vec![0xffu8, 0xfe], vec![2u64]),
            ("héllo".as_bytes().to_vec(), vec![2u64, 6]), // 2 splits 'é'
            (b"abc".to_vec(), vec![2u64]),                // does not cover the blob
            (b"abcd".to_vec(), vec![3u64, 1, 4]),         // not monotonic
        ] {
            let path = dir.join("u.bin");
            let mut f = File::create(&path).unwrap();
            let mut w = Writer::new(&mut f, 0);
            w.arr::<u8>(&blob).unwrap();
            w.arr::<u64>(&ends).unwrap();
            drop(f);
            let map = Arc::new(unsafe { Mmap::map(&File::open(&path).unwrap()).unwrap() });
            assert!(Reader::new(map, 0).strings().is_err());
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
