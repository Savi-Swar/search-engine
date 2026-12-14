//! Merge saved index files into one version-3 file without holding the
//! postings on the heap.
//!
//! `IndexBuilder` keeps every posting in memory until the file is written:
//! about 21 bytes a posting at its peak (`results/index_scale_*.json`), which
//! is more than a 16 GB machine has for 20 million passages. The way around
//! it is to build the collection as a run of smaller indexes, save each, and
//! merge the files. The parts are memory-mapped, the merged postings go to
//! disk one term at a time, and what stays on the heap is what the file's
//! small sections need: the dictionary, the document lengths and ids, and
//! the per-block metadata.
//!
//! The merged file is the file one `IndexBuilder` over the same documents in
//! the same order would save with `packed = true`, byte for byte (tested).

use super::*;
use crate::packed::encode_block;
use std::fs;
use std::path::PathBuf;

/// What `InvertedIndex::merge_files` wrote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MergeStats {
    pub parts: usize,
    pub docs: usize,
    pub terms: usize,
    pub postings: u64,
    pub blocks: usize,
    /// bytes of the merged file
    pub file_bytes: u64,
    /// the longest posting list, which is what the merge buffers (8 bytes a posting)
    pub longest_list: usize,
}

/// A file removed when the value is dropped: the postings' temporary file,
/// and the output's temporary name until it is renamed.
struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn beside(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(format!(".{suffix}{}", std::process::id()));
    path.with_file_name(name)
}

impl InvertedIndex {
    /// Merge the saved indexes `parts` (any format `load` reads) into one
    /// version-3 file at `out`. The parts' documents follow one another:
    /// document `d` of part `i` becomes `d` plus the document counts of the
    /// parts before it. The result is written next to `out` and renamed over
    /// it, as `save` does.
    pub fn merge_files(parts: &[&Path], out: &Path) -> std::io::Result<MergeStats> {
        let loaded = parts
            .iter()
            .map(|p| InvertedIndex::load(p))
            .collect::<std::io::Result<Vec<_>>>()?;
        merge_into(&loaded, out)
    }

    /// Append term `i`'s postings to `docs` and `tfs`, doc ids moved up by `base`.
    fn append_postings(&self, i: usize, base: u32, docs: &mut Vec<u32>, tfs: &mut Vec<u32>) {
        match &self.packed {
            None => {
                let (d, t) = self.postings_of(i);
                docs.extend(d.iter().map(|&x| x + base));
                tfs.extend_from_slice(t);
            }
            Some(p) => {
                let mut list = self.packed_list(p, i);
                while list.pos() < list.len() {
                    docs.push(list.doc() + base);
                    tfs.push(list.tf());
                    list.advance();
                }
            }
        }
    }
}

fn merge_into(parts: &[InvertedIndex], out: &Path) -> std::io::Result<MergeStats> {
    let Some(first) = parts.first() else {
        return Err(invalid("nothing to merge"));
    };
    let size = first.blocks.size;
    if parts.iter().any(|p| p.blocks.size != size) {
        return Err(invalid("the parts have different block sizes"));
    }
    let n: usize = parts.iter().map(|p| p.num_docs()).sum();
    // u32::MAX is the cursors' end-of-list value, so it is never a doc id
    if n as u64 >= u32::MAX as u64 {
        return Err(invalid("more documents than a doc id can number"));
    }

    // --- per-document sections, concatenated ---
    let mut bases = Vec::with_capacity(parts.len());
    let mut doc_len: Vec<u32> = Vec::with_capacity(n);
    let (mut ext_bytes, mut ext_ends) = (Vec::new(), Vec::with_capacity(n));
    for p in parts {
        bases.push(doc_len.len() as u32);
        doc_len.extend_from_slice(&p.doc_len);
        for id in p.ext_ids.iter() {
            ext_bytes.extend_from_slice(id.as_bytes());
            ext_ends.push(ext_bytes.len() as u64);
        }
    }
    let avg = if n == 0 {
        0.0
    } else {
        doc_len.iter().map(|&l| l as f64).sum::<f64>() / n as f64
    };
    let ext = |i: u32| {
        let start = if i == 0 {
            0
        } else {
            ext_ends[i as usize - 1] as usize
        };
        &ext_bytes[start..ext_ends[i as usize] as usize]
    };
    // UTF-8 bytes compare as the strings do; the sort is stable, as the builder's is
    let mut ext_order: Vec<u32> = (0..n as u32).collect();
    ext_order.sort_by(|&a, &b| ext(a).cmp(ext(b)));

    // --- postings, one term at a time, to a file of their own ---
    let scratch = Scratch(beside(out, "postings.tmp"));
    let mut postings_file = BufWriter::with_capacity(1 << 20, File::create(&scratch.0)?);
    let (mut dict_bytes, mut dict_ends) = (Vec::new(), Vec::new());
    let mut offsets = vec![0u64];
    let mut b_offsets = vec![0u64];
    let mut starts = vec![0u64];
    let mut widths: Vec<u8> = Vec::new();
    let (mut last_doc, mut max_tf, mut min_len) = (Vec::new(), Vec::new(), Vec::new());
    let (mut docs, mut tfs): (Vec<u32>, Vec<u32>) = (Vec::new(), Vec::new());
    let (mut gaps, mut freqs, mut block) = (Vec::new(), Vec::new(), Vec::new());
    let (mut written, mut total, mut longest) = (0u64, 0u64, 0usize);
    let mut at = vec![0usize; parts.len()];
    loop {
        // the smallest term any part still has
        let mut next: Option<&str> = None;
        for (p, part) in parts.iter().enumerate() {
            if at[p] < part.dict.len() {
                let t = part.dict.get(at[p]);
                if next.is_none_or(|m| t < m) {
                    next = Some(t);
                }
            }
        }
        let Some(term) = next else { break };
        docs.clear();
        tfs.clear();
        for (p, part) in parts.iter().enumerate() {
            if at[p] < part.dict.len() && part.dict.get(at[p]) == term {
                part.append_postings(at[p], bases[p], &mut docs, &mut tfs);
                at[p] += 1;
            }
        }
        longest = longest.max(docs.len());
        let mut prev: i64 = -1;
        for (d, t) in docs.chunks(size).zip(tfs.chunks(size)) {
            block.clear();
            let (wd, wt) = encode_block(d, t, &mut prev, (&mut gaps, &mut freqs), &mut block)
                .map_err(invalid)?;
            postings_file.write_all(&block)?;
            written += block.len() as u64;
            starts.push(written);
            widths.push(wd);
            widths.push(wt);
            last_doc.push(d[d.len() - 1]);
            max_tf.push(t.iter().copied().max().unwrap_or(0));
            min_len.push(d.iter().map(|&x| doc_len[x as usize]).min().unwrap_or(0));
        }
        total += docs.len() as u64;
        dict_bytes.extend_from_slice(term.as_bytes());
        dict_ends.push(dict_bytes.len() as u64);
        offsets.push(total);
        b_offsets.push(last_doc.len() as u64);
    }
    postings_file.flush()?;
    drop(postings_file);

    // --- the file, in `save_to_as`'s section order ---
    let tmp = Scratch(beside(out, "tmp"));
    let mut f = BufWriter::with_capacity(1 << 20, File::create(&tmp.0)?);
    f.write_all(MAGIC)?;
    write_u32(&mut f, VERSION_V3)?;
    write_f32(&mut f, avg as f32)?;
    write_u32(&mut f, size as u32)?;
    let mut wr = Writer::new(&mut f, 16);
    wr.arr(&dict_bytes)?;
    wr.arr(&dict_ends)?;
    wr.arr(&offsets)?;
    wr.bytes_from(written, BufReader::new(File::open(&scratch.0)?))?;
    wr.arr(&starts)?;
    wr.arr(&widths)?;
    wr.arr(&doc_len)?;
    wr.arr(&ext_bytes)?;
    wr.arr(&ext_ends)?;
    wr.arr(&ext_order)?;
    wr.arr(&b_offsets)?;
    wr.arr(&last_doc)?;
    wr.arr(&max_tf)?;
    wr.arr(&min_len)?;
    wr.into_inner();
    f.flush()?;
    f.get_ref().sync_all()?;
    let file_bytes = f.get_ref().metadata()?.len();
    drop(f);
    fs::rename(&tmp.0, out)?;
    Ok(MergeStats {
        parts: parts.len(),
        docs: n,
        terms: dict_ends.len(),
        postings: total,
        blocks: last_doc.len(),
        file_bytes,
        longest_list: longest,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("se-merge-{tag}-{}", std::process::id()));
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn build(docs: &[(String, String)]) -> InvertedIndex {
        let mut b = IndexBuilder::new();
        for (id, text) in docs {
            b.add(id, text);
        }
        b.build()
    }

    fn packed_bytes(ix: &InvertedIndex) -> Vec<u8> {
        let mut out = Vec::new();
        ix.save_to_as(&mut out, true).unwrap();
        out
    }

    /// Save `docs` cut at `cuts` as parts (the format of each chosen by
    /// `packed`), merge them, and return the merged file's bytes and stats.
    fn merge_cut(
        tag: &str,
        docs: &[(String, String)],
        cuts: &[usize],
        packed: &[bool],
    ) -> (Vec<u8>, MergeStats) {
        let d = dir(tag);
        let mut paths = Vec::new();
        let mut from = 0;
        for (i, &to) in cuts.iter().chain([docs.len()].iter()).enumerate() {
            let path = d.join(format!("part{i}.idx"));
            build(&docs[from..to])
                .save_as(&path, packed[i % packed.len()])
                .unwrap();
            paths.push(path);
            from = to;
        }
        let out = d.join("merged.idx");
        let refs: Vec<&Path> = paths.iter().map(|p| p.as_path()).collect();
        let stats = InvertedIndex::merge_files(&refs, &out).unwrap();
        let bytes = fs::read(&out).unwrap();
        // nothing is left beside the output but the parts
        let left = fs::read_dir(&d).unwrap().count();
        assert_eq!(left, paths.len() + 1);
        fs::remove_dir_all(&d).unwrap();
        (bytes, stats)
    }

    fn corpus(n: usize, seed: u64) -> Vec<(String, String)> {
        // a small vocabulary with a skew, so lists cross block boundaries and
        // some terms are missing from some parts
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        (0..n)
            .map(|i| {
                let words = 1 + next() % 12;
                let text: Vec<String> = (0..words)
                    .map(|_| {
                        let r = next() % 100;
                        let w = if r < 60 { next() % 5 } else { next() % 400 };
                        format!("w{w}")
                    })
                    .collect();
                (format!("d{}", i % (n.max(4) - 3)), text.join(" "))
            })
            .collect()
    }

    #[test]
    fn the_merged_file_is_the_file_one_build_would_save() {
        let docs = corpus(1200, 7);
        let whole = build(&docs);
        let want = packed_bytes(&whole);
        for (tag, cuts, packed) in [
            ("a", vec![400usize, 800], vec![true]),
            ("b", vec![1, 129, 130, 1000], vec![false]),
            ("c", vec![600], vec![true, false]),
            ("d", vec![], vec![true]),
        ] {
            let (got, stats) = merge_cut(tag, &docs, &cuts, &packed);
            assert!(got == want, "cuts {cuts:?} packed {packed:?}");
            assert_eq!(stats.parts, cuts.len() + 1);
            assert_eq!(stats.docs, docs.len());
            assert_eq!(stats.terms, whole.num_terms());
            assert_eq!(stats.postings, whole.num_postings() as u64);
            assert_eq!(stats.blocks, whole.num_blocks());
            assert_eq!(stats.file_bytes, want.len() as u64);
            let longest = (0..whole.num_terms()).map(|i| whole.df(i)).max().unwrap();
            assert_eq!(stats.longest_list as u64, longest);
        }
    }

    #[test]
    fn empty_parts_and_an_empty_collection_merge() {
        let docs = corpus(300, 3);
        let want = packed_bytes(&build(&docs));
        // empty parts at the start, in the middle and at the end
        let (got, stats) = merge_cut("e", &docs, &[0, 150, 150, 300], &[true, false]);
        assert!(got == want);
        assert_eq!((stats.parts, stats.docs), (5, 300));
        let none: Vec<(String, String)> = Vec::new();
        let (got, stats) = merge_cut("f", &none, &[0], &[true]);
        assert!(got == packed_bytes(&build(&none)));
        assert_eq!(
            (stats.docs, stats.terms, stats.postings, stats.blocks),
            (0, 0, 0, 0)
        );
    }

    #[test]
    fn the_merged_file_loads_and_answers_as_the_whole_index() {
        let docs = corpus(900, 11);
        let whole = build(&docs);
        let d = dir("g");
        let (a, b, out) = (d.join("a.idx"), d.join("b.idx"), d.join("m.idx"));
        build(&docs[..500]).save_as(&a, true).unwrap();
        build(&docs[500..]).save_as(&b, false).unwrap();
        InvertedIndex::merge_files(&[&a, &b], &out).unwrap();
        let merged = InvertedIndex::load(&out).unwrap();
        assert!(merged.is_packed() && merged.is_mapped());
        assert_eq!(merged.num_docs(), whole.num_docs());
        for q in ["w0 w1", "w3 w250 w17", "w399", "w2 w2 w4 w100 w101"] {
            for k in [1, 10, 100] {
                let (x, y) = (
                    merged.search(q, k, Bm25Params::default()),
                    whole.search(q, k, Bm25Params::default()),
                );
                assert_eq!(x.len(), y.len());
                for (h, g) in x.iter().zip(&y) {
                    assert_eq!(
                        (h.doc, h.score.to_bits()),
                        (g.doc, g.score.to_bits()),
                        "{q}"
                    );
                }
            }
        }
        // a repeated external id resolves to the last document added, across parts
        let last = docs.iter().rposition(|(id, _)| id == "d0").unwrap();
        assert!(docs.iter().filter(|(id, _)| id == "d0").count() > 1);
        assert_eq!(merged.find("d0"), Some(last as u32));
        assert_eq!(merged.find("d0"), whole.find("d0"));
        fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn merging_nothing_or_mismatched_blocks_is_an_error_and_leaves_no_file() {
        let d = dir("h");
        let out = d.join("m.idx");
        assert!(InvertedIndex::merge_files(&[], &out).is_err());
        let docs = corpus(300, 5);
        let (a, b) = (d.join("a.idx"), d.join("b.idx"));
        build(&docs[..150]).save_as(&a, true).unwrap();
        let mut other = build(&docs[150..]);
        other.set_block_size(64);
        other.save_as(&b, true).unwrap();
        let err = InvertedIndex::merge_files(&[&a, &b], &out).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData, "{err}");
        // a missing part
        assert!(InvertedIndex::merge_files(&[&a, &d.join("absent.idx")], &out).is_err());
        let names: Vec<String> = fs::read_dir(&d)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names.len(), 2, "{names:?}");
        fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn an_existing_output_is_replaced_only_by_a_finished_merge() {
        let d = dir("i");
        let out = d.join("m.idx");
        fs::write(&out, b"old").unwrap();
        let docs = corpus(200, 9);
        let (a, b) = (d.join("a.idx"), d.join("b.idx"));
        build(&docs[..100]).save_as(&a, true).unwrap();
        let mut other = build(&docs[100..]);
        other.set_block_size(64);
        other.save_as(&b, true).unwrap();
        assert!(InvertedIndex::merge_files(&[&a, &b], &out).is_err());
        assert_eq!(fs::read(&out).unwrap(), b"old");
        build(&docs[100..]).save_as(&b, true).unwrap();
        InvertedIndex::merge_files(&[&a, &b], &out).unwrap();
        assert!(fs::read(&out).unwrap() == packed_bytes(&build(&docs)));
        fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_merge_that_cannot_open_its_temporary_file_leaves_the_old_output() {
        let d = dir("k");
        let out = d.join("m.idx");
        fs::write(&out, b"old").unwrap();
        let docs = corpus(200, 17);
        let (a, b) = (d.join("a.idx"), d.join("b.idx"));
        build(&docs[..100]).save_as(&a, true).unwrap();
        build(&docs[100..]).save_as(&b, true).unwrap();
        // the parts are good and the postings get written; then the file's
        // own temporary name turns out to be a directory
        let taken = beside(&out, "tmp");
        fs::create_dir(&taken).unwrap();
        assert!(InvertedIndex::merge_files(&[&a, &b], &out).is_err());
        assert_eq!(fs::read(&out).unwrap(), b"old");
        assert!(!beside(&out, "postings.tmp").exists());
        fs::remove_dir(&taken).unwrap();
        InvertedIndex::merge_files(&[&a, &b], &out).unwrap();
        assert!(fs::read(&out).unwrap() == packed_bytes(&build(&docs)));
        fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_merge_that_fails_at_the_end_removes_its_temporary_files() {
        let d = dir("j");
        let docs = corpus(200, 13);
        let (a, b) = (d.join("a.idx"), d.join("b.idx"));
        build(&docs[..100]).save_as(&a, true).unwrap();
        build(&docs[100..]).save_as(&b, false).unwrap();
        // the output path is a directory with something in it: everything is
        // written, and the final rename fails
        let out = d.join("taken");
        fs::create_dir_all(out.join("inside")).unwrap();
        assert!(InvertedIndex::merge_files(&[&a, &b], &out).is_err());
        let mut names: Vec<String> = fs::read_dir(&d)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        assert_eq!(names, ["a.idx", "b.idx", "taken"]);
        fs::remove_dir_all(&d).unwrap();
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(24))]
        #[test]
        fn any_cut_into_parts_merges_to_the_same_bytes(
            n in 0usize..500,
            seed in 0u64..1000,
            cuts in proptest::collection::vec(0usize..500, 0..5),
            packed in proptest::collection::vec(any::<bool>(), 1..4),
        ) {
            let docs = corpus(n, seed);
            let mut cuts: Vec<usize> = cuts.into_iter().map(|c| c.min(n)).collect();
            cuts.sort_unstable();
            let tag = format!("p{n}-{seed}-{}", cuts.len());
            let (got, _) = merge_cut(&tag, &docs, &cuts, &packed);
            prop_assert!(got == packed_bytes(&build(&docs)));
        }
    }
}
