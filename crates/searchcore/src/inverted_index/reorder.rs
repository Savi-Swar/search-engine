//! Document reordering: renumber the documents so that documents sharing
//! terms sit next to each other, by recursive graph bisection (BP; Dhulipala
//! et al., KDD 2016, as implemented in PISA and studied by Mackenzie et al.,
//! ECIR 2019).
//!
//! `bp_order` computes the order and `permuted` builds the index under it.
//! A permuted index holds the same documents, terms and postings under new
//! internal ids, so every query returns the same documents with the same
//! scores; only the order of documents with equal scores, which follows the
//! internal id, can differ.
//!
//! BP splits the documents in two and moves documents between the halves to
//! lower an estimate of the bits the postings would take as gaps: a term
//! with `d` of its documents in a half of `n` documents costs about
//! `d * log2(n / (d + 1))` bits there. Each round computes, for every
//! document, how much the cost falls if it alone moved to the other half,
//! sorts both halves by that gain, and swaps the best pairs while the two
//! gains sum to more than zero. After `iterations` rounds (or a round with no
//! swap) each half is split the same way, down to `depth` levels. Everything
//! is deterministic: the first split is the current order, ties in gain keep
//! the current order, and the halves run in parallel but never share state.

use super::*;

/// Settings of `InvertedIndex::bp_order`.
#[derive(Clone, Copy, Debug)]
pub struct BpParams {
    /// Only terms with at least this many documents (and fewer than all of
    /// them) take part; rarer terms barely change the cost.
    pub min_df: usize,
    /// Rounds of swaps per split, at most.
    pub iterations: usize,
    /// Levels of splits; `None` is `log2(documents) - 5`, which leaves parts
    /// of about 32 documents, as PISA's default.
    pub depth: Option<usize>,
}

impl Default for BpParams {
    fn default() -> Self {
        BpParams {
            min_df: 2,
            iterations: 20,
            depth: None,
        }
    }
}

/// What one `bp_order` call did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BpStats {
    /// terms that took part, and their postings (the forward index)
    pub terms: usize,
    pub postings: usize,
    /// levels split, parts split and documents swapped over all of them
    pub depth: usize,
    pub splits: usize,
    pub swaps: u64,
}

/// Documents to term ids, for the terms that take part.
struct Forward {
    offsets: Vec<u64>,
    terms: Vec<u32>,
}

impl Forward {
    fn of(&self, doc: u32) -> &[u32] {
        let d = doc as usize;
        &self.terms[self.offsets[d] as usize..self.offsets[d + 1] as usize]
    }
}

/// `log2(n / (d + 1))` weighted by `d`: the gap-cost estimate of one term
/// with `d` documents in a part of `n`.
#[inline]
fn cost(d: f64, log_n: f64) -> f64 {
    if d <= 0.0 {
        0.0
    } else {
        d * (log_n - (d + 1.0).log2())
    }
}

/// Cost saved by moving one document of the term from a part of `n_from`
/// documents (holding `from` of the term's) to one of `n_to` (holding `to`).
#[inline]
fn move_gain(from: i64, to: i64, log_from: f64, log_to: f64) -> f64 {
    let before = cost(from as f64, log_from) + cost(to as f64, log_to);
    let after = cost((from - 1) as f64, log_from) + cost((to + 1) as f64, log_to);
    before - after
}

impl InvertedIndex {
    /// The postings as raw slices (unpacked into a copy when packed).
    fn raw_postings(&self) -> (std::borrow::Cow<'_, [u32]>, std::borrow::Cow<'_, [u32]>) {
        match &self.packed {
            Some(p) => {
                let (d, t) = p.to_raw(&self.offsets, &self.blocks.offsets, self.blocks.size);
                (d.into(), t.into())
            }
            None => ((&self.docs[..]).into(), (&self.tfs[..]).into()),
        }
    }

    /// A new document order by recursive graph bisection: `order[new] = old`.
    /// See the module documentation.
    pub fn bp_order(&self, params: BpParams) -> (Vec<u32>, BpStats) {
        let n = self.num_docs();
        let mut stats = BpStats::default();
        let mut order: Vec<u32> = (0..n as u32).collect();
        if n < 2 {
            return (order, stats);
        }
        let fwd = self.forward(params.min_df, &mut stats);
        let depth = params
            .depth
            .unwrap_or_else(|| ((n as f64).log2().floor() as usize).saturating_sub(5));
        stats.depth = depth;
        let (splits, swaps) = bisect(&fwd, &mut order, depth, params.iterations);
        stats.splits = splits;
        stats.swaps = swaps;
        (order, stats)
    }

    /// BP over groups of documents: `groups[doc]` names each document's
    /// group (ids `0..` any count). A group is one node, holding every term
    /// of its documents; BP orders the groups, and the result lists each
    /// group's documents together, in their current order. So an order that
    /// already keeps a source document's passages together keeps them, and
    /// only which documents follow which changes. Terms take part when they
    /// occur in at least `min_df` groups and not in all of them; depth
    /// `None` is `log2(groups) - 5`. Fails unless `groups` has one entry per
    /// document.
    pub fn bp_order_grouped(
        &self,
        groups: &[u32],
        params: BpParams,
    ) -> std::io::Result<(Vec<u32>, BpStats)> {
        let n = self.num_docs();
        if groups.len() != n {
            return Err(invalid(&format!(
                "groups has {} entries for {n} documents",
                groups.len()
            )));
        }
        let mut stats = BpStats::default();
        // dense group ids in order of first appearance
        let mut dense: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
        let gid: Vec<u32> = groups
            .iter()
            .map(|g| {
                let next = dense.len() as u32;
                *dense.entry(*g).or_insert(next)
            })
            .collect();
        let ng = dense.len();
        // each group's documents, in their current order
        let mut members_off = vec![0usize; ng + 1];
        for &g in &gid {
            members_off[g as usize + 1] += 1;
        }
        for i in 1..=ng {
            members_off[i] += members_off[i - 1];
        }
        let mut fill = members_off.clone();
        let mut members = vec![0u32; n];
        for (d, &g) in gid.iter().enumerate() {
            members[fill[g as usize]] = d as u32;
            fill[g as usize] += 1;
        }
        let mut order: Vec<u32> = (0..ng as u32).collect();
        if ng >= 2 {
            let fwd = self.group_forward(&gid, ng, params.min_df, &mut stats);
            let depth = params
                .depth
                .unwrap_or_else(|| ((ng as f64).log2().floor() as usize).saturating_sub(5));
            stats.depth = depth;
            let (splits, swaps) = bisect(&fwd, &mut order, depth, params.iterations);
            stats.splits = splits;
            stats.swaps = swaps;
        }
        let docs: Vec<u32> = order
            .iter()
            .flat_map(|&g| {
                members[members_off[g as usize]..members_off[g as usize + 1]]
                    .iter()
                    .copied()
            })
            .collect();
        Ok((docs, stats))
    }

    /// Groups to the terms of their documents, each term once per group.
    fn group_forward(&self, gid: &[u32], ng: usize, min_df: usize, stats: &mut BpStats) -> Forward {
        let (docs, _) = self.raw_postings();
        // per term: its groups, sorted and deduplicated
        let mut per_term: Vec<(u32, Vec<u32>)> = Vec::new();
        let mut buf: Vec<u32> = Vec::new();
        for t in 0..self.num_terms() {
            buf.clear();
            buf.extend(
                docs[self.offsets[t] as usize..self.offsets[t + 1] as usize]
                    .iter()
                    .map(|&d| gid[d as usize]),
            );
            buf.sort_unstable();
            buf.dedup();
            if buf.len() >= min_df.max(1) && buf.len() < ng {
                per_term.push((t as u32, buf.clone()));
            }
        }
        stats.terms = per_term.len();
        let mut counts = vec![0u64; ng + 1];
        for (_, gs) in &per_term {
            for &g in gs {
                counts[g as usize + 1] += 1;
            }
        }
        for i in 1..=ng {
            counts[i] += counts[i - 1];
        }
        let total = counts[ng] as usize;
        stats.postings = total;
        let mut fill = counts.clone();
        let mut terms = vec![0u32; total];
        for (t, gs) in &per_term {
            for &g in gs {
                terms[fill[g as usize] as usize] = *t;
                fill[g as usize] += 1;
            }
        }
        Forward {
            offsets: counts,
            terms,
        }
    }

    fn forward(&self, min_df: usize, stats: &mut BpStats) -> Forward {
        let n = self.num_docs();
        let (docs, _) = self.raw_postings();
        let keep = |t: usize| {
            let df = (self.offsets[t + 1] - self.offsets[t]) as usize;
            df >= min_df.max(1) && df < n
        };
        let mut counts = vec![0u64; n + 1];
        for t in 0..self.num_terms() {
            if keep(t) {
                stats.terms += 1;
                for &d in &docs[self.offsets[t] as usize..self.offsets[t + 1] as usize] {
                    counts[d as usize + 1] += 1;
                }
            }
        }
        for i in 1..=n {
            counts[i] += counts[i - 1];
        }
        let total = counts[n] as usize;
        stats.postings = total;
        let mut fill = counts.clone();
        let mut terms = vec![0u32; total];
        for t in 0..self.num_terms() {
            if keep(t) {
                for &d in &docs[self.offsets[t] as usize..self.offsets[t + 1] as usize] {
                    terms[fill[d as usize] as usize] = t as u32;
                    fill[d as usize] += 1;
                }
            }
        }
        Forward {
            offsets: counts,
            terms,
        }
    }

    /// The same index with its documents renumbered: document `order[i]`
    /// becomes document `i`. Same documents, terms, postings and statistics,
    /// so every search returns the same documents with the same scores (ties
    /// are ordered by the new ids); packed when this index is. Fails unless
    /// `order` holds every document once.
    pub fn permuted(&self, order: &[u32]) -> std::io::Result<InvertedIndex> {
        let n = self.num_docs();
        if order.len() != n {
            return Err(invalid(&format!(
                "order has {} entries for {n} documents",
                order.len()
            )));
        }
        let mut new_of = vec![u32::MAX; n];
        for (new, &old) in order.iter().enumerate() {
            let o = old as usize;
            if o >= n || new_of[o] != u32::MAX {
                return Err(invalid(&format!("order is not a permutation (at {new})")));
            }
            new_of[o] = new as u32;
        }
        let (docs, tfs) = self.raw_postings();
        let mut new_docs = Vec::with_capacity(docs.len());
        let mut new_tfs = Vec::with_capacity(tfs.len());
        let mut pairs: Vec<(u32, u32)> = Vec::new();
        for w in self.offsets.windows(2) {
            let (s, e) = (w[0] as usize, w[1] as usize);
            pairs.clear();
            pairs.extend((s..e).map(|i| (new_of[docs[i] as usize], tfs[i])));
            pairs.sort_unstable_by_key(|p| p.0);
            for &(d, f) in &pairs {
                new_docs.push(d);
                new_tfs.push(f);
            }
        }
        drop((docs, tfs));
        let doc_len: Vec<u32> = order.iter().map(|&o| self.doc_len[o as usize]).collect();
        let ext_ids: Vec<&str> = order
            .iter()
            .map(|&o| self.ext_ids.get(o as usize))
            .collect();
        let dict: Vec<&str> = self.dict.iter().collect();
        let offsets: Vec<u64> = self.offsets.to_vec();
        let blocks = compute_blocks(&offsets, &new_docs, &new_tfs, &doc_len, self.blocks.size);
        let mut out = InvertedIndex {
            analyzer: Analyzer::new(),
            dict: StrTable::from_strings(&dict),
            offsets: offsets.into(),
            docs: new_docs.into(),
            tfs: new_tfs.into(),
            packed: None,
            doc_len: doc_len.into(),
            avg_doc_len: self.avg_doc_len,
            ext_order: sorted_order(&ext_ids).into(),
            ext_ids: StrTable::from_strings(&ext_ids),
            blocks,
            norm_cache: RwLock::default(),
            tier_cache: RwLock::default(),
        };
        if self.is_packed() {
            out.pack()?;
        }
        Ok(out)
    }

    /// The BP cost estimate of the current order, in bits: per term, each
    /// gap between consecutive documents costs `log2(gap)` (the first counts
    /// from document 0, a gap of 1 costs 0). Terms filtered as `bp_order`
    /// filters them. A lower total means smaller gaps.
    pub fn log_gap_bits(&self, min_df: usize) -> f64 {
        let n = self.num_docs();
        let (docs, _) = self.raw_postings();
        let mut bits = 0.0;
        for t in 0..self.num_terms() {
            let (s, e) = (self.offsets[t] as usize, self.offsets[t + 1] as usize);
            let df = e - s;
            if df < min_df.max(1) || df >= n {
                continue;
            }
            let mut prev = 0u32;
            for (i, &d) in docs[s..e].iter().enumerate() {
                let gap = if i == 0 { d + 1 } else { d - prev };
                bits += (gap as f64).log2();
                prev = d;
            }
        }
        bits
    }
}

/// Split `docs` (global ids, in their current order) and recurse into the
/// halves; returns (parts split, documents swapped).
fn bisect(fwd: &Forward, docs: &mut [u32], depth: usize, iterations: usize) -> (usize, u64) {
    if depth == 0 || docs.len() < 4 {
        return (0, 0);
    }
    let swaps = split(fwd, docs, iterations);
    let mid = docs.len() / 2;
    let (left, right) = docs.split_at_mut(mid);
    let ((sl, wl), (sr, wr)) = if left.len() > 4096 {
        rayon::join(
            || bisect(fwd, left, depth - 1, iterations),
            || bisect(fwd, right, depth - 1, iterations),
        )
    } else {
        (
            bisect(fwd, left, depth - 1, iterations),
            bisect(fwd, right, depth - 1, iterations),
        )
    };
    (1 + sl + sr, swaps + wl + wr)
}

/// One split: the first half of `docs` against the second, improved by
/// swaps in place. Returns the documents swapped (two per swap).
fn split(fwd: &Forward, docs: &mut [u32], iterations: usize) -> u64 {
    let p = docs.len();
    let mid = p / 2;
    // Local term ids, so the degree arrays fit the part.
    let mut uniq: Vec<u32> = docs
        .iter()
        .flat_map(|&d| fwd.of(d).iter().copied())
        .collect();
    uniq.sort_unstable();
    uniq.dedup();
    let nt = uniq.len();
    if nt == 0 {
        return 0;
    }
    // local doc i = docs[i] at the start; its terms as local ids
    let mut loc_off = Vec::with_capacity(p + 1);
    let mut loc_terms = Vec::new();
    loc_off.push(0usize);
    for &d in docs.iter() {
        for t in fwd.of(d) {
            loc_terms.push(uniq.binary_search(t).expect("term of the part") as u32);
        }
        loc_off.push(loc_terms.len());
    }
    let terms_of = |i: u32| &loc_terms[loc_off[i as usize]..loc_off[i as usize + 1]];
    // where[k] = local doc at position k
    let mut at: Vec<u32> = (0..p as u32).collect();
    let (n1, n2) = (mid as f64, (p - mid) as f64);
    let (log1, log2) = (n1.log2(), n2.log2());
    let mut deg1 = vec![0i64; nt];
    let mut deg2 = vec![0i64; nt];
    let mut g12 = vec![0f64; nt];
    let mut g21 = vec![0f64; nt];
    let mut swapped = 0u64;
    let mut left_gain: Vec<(f64, u32)> = Vec::with_capacity(mid);
    let mut right_gain: Vec<(f64, u32)> = Vec::with_capacity(p - mid);
    for _ in 0..iterations {
        deg1.iter_mut().for_each(|x| *x = 0);
        deg2.iter_mut().for_each(|x| *x = 0);
        for &i in &at[..mid] {
            for &t in terms_of(i) {
                deg1[t as usize] += 1;
            }
        }
        for &i in &at[mid..] {
            for &t in terms_of(i) {
                deg2[t as usize] += 1;
            }
        }
        for t in 0..nt {
            g12[t] = move_gain(deg1[t], deg2[t], log1, log2);
            g21[t] = move_gain(deg2[t], deg1[t], log2, log1);
        }
        left_gain.clear();
        right_gain.clear();
        for (k, &i) in at[..mid].iter().enumerate() {
            let g: f64 = terms_of(i).iter().map(|&t| g12[t as usize]).sum();
            left_gain.push((g, k as u32));
        }
        for (k, &i) in at[mid..].iter().enumerate() {
            let g: f64 = terms_of(i).iter().map(|&t| g21[t as usize]).sum();
            right_gain.push((g, (mid + k) as u32));
        }
        // best gain first; equal gains keep the current position order
        let by_gain = |a: &(f64, u32), b: &(f64, u32)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
        left_gain.sort_unstable_by(by_gain);
        right_gain.sort_unstable_by(by_gain);
        let mut moved = 0u64;
        for (l, r) in left_gain.iter().zip(&right_gain) {
            if l.0 + r.0 <= 0.0 {
                break;
            }
            at.swap(l.1 as usize, r.1 as usize);
            moved += 2;
        }
        swapped += moved;
        if moved == 0 {
            break;
        }
    }
    // Each half keeps its documents in their earlier relative order, so a
    // part that needs no change stays as it was.
    let mut first: Vec<u32> = at[..mid].to_vec();
    let mut second: Vec<u32> = at[mid..].to_vec();
    first.sort_unstable();
    second.sort_unstable();
    let old: Vec<u32> = docs.to_vec();
    for (k, &i) in first.iter().chain(second.iter()).enumerate() {
        docs[k] = old[i as usize];
    }
    swapped
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{RngExt, SeedableRng, rngs::StdRng};

    /// Documents from `topics` disjoint vocabularies, interleaved by id, so
    /// the input order is the worst one for gaps.
    fn topical(n: usize, topics: usize, seed: u64) -> InvertedIndex {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut b = IndexBuilder::new();
        for i in 0..n {
            let topic = i % topics;
            let len = rng.random_range(3..12);
            let words: Vec<String> = (0..len)
                .map(|_| format!("t{topic}w{}", rng.random_range(0..20)))
                .collect();
            b.add(&format!("d{i}"), &words.join(" "));
        }
        b.build()
    }

    fn top(ix: &InvertedIndex, q: &str, k: usize) -> Vec<(String, u32)> {
        let mut hits: Vec<(String, u32)> = ix
            .search(q, k, Bm25Params::default())
            .into_iter()
            .map(|h| (ix.ext_id(h.doc).to_string(), h.score.to_bits()))
            .collect();
        hits.sort();
        hits
    }

    #[test]
    fn bp_order_is_a_permutation_and_deterministic() {
        let ix = topical(500, 4, 1);
        let (a, st) = ix.bp_order(BpParams::default());
        let (b, _) = ix.bp_order(BpParams::default());
        assert_eq!(a, b);
        let mut s = a.clone();
        s.sort_unstable();
        assert_eq!(s, (0..500u32).collect::<Vec<_>>());
        assert!(st.splits > 0 && st.swaps > 0 && st.terms > 0);
    }

    #[test]
    fn bp_groups_documents_of_a_topic() {
        let ix = topical(512, 4, 2);
        let (order, _) = ix.bp_order(BpParams::default());
        let re = ix.permuted(&order).unwrap();
        let (before, after) = (ix.log_gap_bits(2), re.log_gap_bits(2));
        assert!(after < 0.6 * before, "{after} vs {before}");
        // the first quarter of the new order is mostly one topic
        let topic = |d: u32| (ix.ext_id(d)[1..].parse::<usize>().unwrap()) % 4;
        let mut counts = [0usize; 4];
        for &o in &order[..128] {
            counts[topic(o)] += 1;
        }
        assert!(*counts.iter().max().unwrap() >= 120, "{counts:?}");
    }

    #[test]
    fn permuted_index_answers_the_same() {
        for packed in [false, true] {
            let mut ix = topical(700, 3, 3);
            if packed {
                ix.pack().unwrap();
            }
            let (order, _) = ix.bp_order(BpParams::default());
            let re = ix.permuted(&order).unwrap();
            assert_eq!(re.is_packed(), packed);
            assert_eq!(re.num_docs(), ix.num_docs());
            assert_eq!(re.num_postings(), ix.num_postings());
            assert_eq!(re.total_len(), ix.total_len());
            for (new, &old) in order.iter().enumerate() {
                assert_eq!(re.ext_id(new as u32), ix.ext_id(old));
                assert_eq!(re.find(ix.ext_id(old)), Some(new as u32));
            }
            for q in ["t0w1 t0w2", "t1w3 t2w4 t1w5", "t2w7", "t0w0 t1w0 t2w0"] {
                for k in [1, 10, 1000] {
                    assert_eq!(top(&ix, q, k).len(), top(&re, q, k).len());
                    // ties at the k-th score may differ, so compare at k = all
                }
                assert_eq!(top(&ix, q, 1000), top(&re, q, 1000), "{q}");
            }
            // every evaluator agrees on the permuted index
            for q in ["t0w1 t0w2 t1w1", "t2w3"] {
                let exh = Bm25Params {
                    maxscore: false,
                    block_max: false,
                    ..Default::default()
                };
                let bm = Bm25Params {
                    maxscore: false,
                    block_max: true,
                    ..Default::default()
                };
                let bms = Bm25Params {
                    block_maxscore: true,
                    ..Default::default()
                };
                let base = re.search(q, 10, exh);
                for p in [bm, bms, Bm25Params::default()] {
                    let h = re.search(q, 10, p);
                    assert_eq!(
                        h.iter()
                            .map(|x| (x.doc, x.score.to_bits()))
                            .collect::<Vec<_>>(),
                        base.iter()
                            .map(|x| (x.doc, x.score.to_bits()))
                            .collect::<Vec<_>>()
                    );
                }
            }
        }
    }

    #[test]
    fn permuted_by_the_identity_saves_the_same_file() {
        let ix = topical(300, 2, 4);
        let id: Vec<u32> = (0..300).collect();
        let re = ix.permuted(&id).unwrap();
        let (mut a, mut b) = (Vec::new(), Vec::new());
        ix.save_to(&mut a).unwrap();
        re.save_to(&mut b).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn permuted_refuses_what_is_not_a_permutation() {
        let ix = topical(10, 2, 5);
        assert!(ix.permuted(&[0, 1, 2]).is_err());
        let mut dup: Vec<u32> = (0..10).collect();
        dup[3] = 4;
        assert!(ix.permuted(&dup).is_err());
        let mut out: Vec<u32> = (0..10).collect();
        out[9] = 10;
        assert!(ix.permuted(&out).is_err());
    }

    #[test]
    fn move_gain_favours_joining_the_terms_majority() {
        // a term with 1 document on the left and 9 on the right: moving the
        // lone one right lowers the cost, moving one of the 9 left raises it
        let (l, r) = (8f64.log2(), 16f64.log2());
        assert!(move_gain(1, 9, l, r) > 0.0);
        assert!(move_gain(9, 1, r, l) < 0.0);
    }

    #[test]
    fn grouped_order_keeps_each_group_together_in_its_order() {
        // groups of 5 consecutive documents, every group one topic drawn at
        // random, words from a large vocabulary so no two groups hold the
        // same terms (an exactly even start is a saddle BP cannot leave)
        let mut rng = StdRng::seed_from_u64(3);
        let mut b = IndexBuilder::new();
        let (ng, per) = (80usize, 5usize);
        let mut groups = Vec::new();
        let mut topic_of = Vec::new();
        for g in 0..ng {
            let topic = rng.random_range(0..4u32);
            topic_of.push(topic);
            for _ in 0..per {
                let len = rng.random_range(3..12);
                let words: Vec<String> = (0..len)
                    .map(|_| format!("t{topic}w{}", rng.random_range(0..200)))
                    .collect();
                b.add(&format!("d{}", groups.len()), &words.join(" "));
                groups.push(g as u32 * 7 + 1); // any ids, not dense
            }
        }
        let ix = b.build();
        let p = BpParams {
            depth: Some(3),
            ..BpParams::default()
        };
        let (order, st) = ix.bp_order_grouped(&groups, p).unwrap();
        let (again, _) = ix.bp_order_grouped(&groups, p).unwrap();
        assert_eq!(order, again);
        let mut s = order.clone();
        s.sort_unstable();
        assert_eq!(s, (0..(ng * per) as u32).collect::<Vec<_>>());
        // every group is one run, its documents in their current order
        for run in order.chunks(per) {
            let g = groups[run[0] as usize];
            assert!(run.iter().all(|&d| groups[d as usize] == g));
            assert!(run.windows(2).all(|w| w[0] < w[1]));
        }
        assert!(st.terms > 0 && st.swaps > 0);
        // and it groups topics: a lower gap cost than the interleaved input
        let re = ix.permuted(&order).unwrap();
        // topic changes between consecutive groups: 64 in the random input
        let topics: Vec<u32> = order
            .chunks(per)
            .map(|r| topic_of[(groups[r[0] as usize] as usize - 1) / 7])
            .collect();
        let changes = topics.windows(2).filter(|w| w[0] != w[1]).count();
        assert!(changes < 20, "{changes} topic changes over {ng} groups");
        // the same answers
        for q in ["t0w1 t0w2", "t1w3 t2w4 t3w5", "t2w7"] {
            assert_eq!(top(&ix, q, 50), top(&re, q, 50));
        }
    }

    #[test]
    fn grouped_order_with_one_group_per_document_is_bp_order() {
        let ix = topical(300, 3, 5);
        let ids: Vec<u32> = (0..300).collect();
        let p = BpParams::default();
        assert_eq!(ix.bp_order_grouped(&ids, p).unwrap(), ix.bp_order(p));
    }

    #[test]
    fn grouped_order_refuses_a_wrong_length_and_keeps_one_group() {
        let ix = topical(40, 2, 9);
        assert!(ix.bp_order_grouped(&[0; 39], BpParams::default()).is_err());
        let (order, st) = ix.bp_order_grouped(&[5; 40], BpParams::default()).unwrap();
        assert_eq!(order, (0..40).collect::<Vec<_>>());
        assert_eq!(st.swaps, 0);
    }

    #[test]
    fn depth_zero_keeps_the_order() {
        let ix = topical(200, 2, 6);
        let (order, st) = ix.bp_order(BpParams {
            depth: Some(0),
            ..Default::default()
        });
        assert_eq!(order, (0..200).collect::<Vec<_>>());
        assert_eq!((st.splits, st.swaps), (0, 0));
    }
}
