//! Query understanding: spelling correction and autocomplete.
//!
//! * [`Speller`] is a symmetric-delete ("SymSpell") corrector over the corpus
//!   vocabulary. Every vocabulary word is indexed under all strings reachable
//!   by deleting up to `max_distance` characters; a lookup generates the same
//!   deletes of the input, so candidates are found with hash lookups instead of
//!   scanning the dictionary, then verified with the Damerau-Levenshtein
//!   (optimal string alignment) distance and ranked by distance then frequency.
//! * [`Autocomplete`] ranks completions of a prefix by weight. Entries are kept
//!   sorted so a prefix is a contiguous range found by binary search; the
//!   ranges of one- and two-character prefixes, which can cover most of the
//!   table, have their top-k precomputed at build time so no query scans more
//!   than one three-character range.
//!
//! Both work on surface words (lowercased, possessive stripped, not stemmed,
//! stop words kept), see [`surface_words`], because users type surface words.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use unicode_segmentation::UnicodeSegmentation;

use crate::analyzer::strip_possessive;
use crate::io::*;

const SPELLER_MAGIC: &[u8; 4] = b"SESP";
const AUTOCOMPLETE_MAGIC: &[u8; 4] = b"SEAC";
const VERSION: u32 = 1;

/// Min-heap of `(weight, Reverse(entry id))` used to keep the top-k per prefix.
type TopHeap = BinaryHeap<Reverse<(u32, Reverse<u32>)>>;

/// Lowercased alphanumeric words with a trailing possessive removed; the
/// vocabulary the speller and autocomplete are built from.
pub fn surface_words(text: &str) -> Vec<String> {
    text.unicode_words()
        .filter(|w| w.chars().any(|c| c.is_alphabetic() || c.is_ascii_digit()))
        .map(|w| strip_possessive(&w.to_lowercase()).to_string())
        .filter(|w| !w.is_empty())
        .collect()
}

/// Damerau-Levenshtein distance in the optimal-string-alignment form (one
/// adjacent transposition counts as one edit, substrings are not edited twice).
/// Returns `max + 1` as soon as the distance is known to exceed `max`.
pub fn edit_distance(a: &[char], b: &[char], max: usize) -> usize {
    if a.len().abs_diff(b.len()) > max {
        return max + 1;
    }
    if a.is_empty() {
        return b.len();
    }
    if b.is_empty() {
        return a.len();
    }
    let w = b.len() + 1;
    let mut prev2 = vec![0usize; w];
    let mut prev: Vec<usize> = (0..w).collect();
    let mut cur = vec![0usize; w];
    for i in 1..=a.len() {
        cur[0] = i;
        let mut row_min = cur[0];
        for j in 1..=b.len() {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            let mut v = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + cost);
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                v = v.min(prev2[j - 2] + 1);
            }
            cur[j] = v;
            row_min = row_min.min(v);
        }
        if row_min > max {
            return max + 1;
        }
        std::mem::swap(&mut prev2, &mut prev);
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

/// All strings obtained from `word` by deleting up to `depth` characters
/// (excluding `word` itself).
fn deletes(word: &[char], depth: usize, out: &mut Vec<String>) {
    fn rec(word: &[char], depth: usize, seen: &mut Vec<String>) {
        if depth == 0 || word.len() <= 1 {
            return;
        }
        for i in 0..word.len() {
            let mut d: Vec<char> = Vec::with_capacity(word.len() - 1);
            d.extend_from_slice(&word[..i]);
            d.extend_from_slice(&word[i + 1..]);
            let s: String = d.iter().collect();
            if !seen.contains(&s) {
                seen.push(s);
                rec(&d, depth - 1, seen);
            }
        }
    }
    rec(word, depth, out);
}

/// A spelling suggestion: the word, its edit distance from the input and its
/// corpus frequency.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Suggestion {
    pub word: String,
    pub distance: u8,
    pub count: u32,
}

/// Symmetric-delete spelling corrector.
pub struct Speller {
    words: Vec<String>,
    counts: Vec<u32>,
    by_word: HashMap<String, u32>,
    /// delete string -> ids of vocabulary words that produce it
    deletes: HashMap<String, Vec<u32>>,
    max_distance: usize,
}

impl Speller {
    /// Build from `(word, count)` pairs, keeping words seen at least `min_count`
    /// times. `max_distance` is the largest edit distance suggested (1 or 2).
    pub fn build<I: IntoIterator<Item = (String, u32)>>(
        counts: I,
        max_distance: usize,
        min_count: u32,
    ) -> Self {
        let max_distance = max_distance.clamp(1, 2);
        let mut merged: HashMap<String, u32> = HashMap::new();
        for (w, c) in counts {
            *merged.entry(w).or_insert(0) += c;
        }
        let mut pairs: Vec<(String, u32)> = merged
            .into_iter()
            .filter(|(_, c)| *c >= min_count)
            .collect();
        pairs.sort();
        let mut words = Vec::with_capacity(pairs.len());
        let mut wcounts = Vec::with_capacity(pairs.len());
        let mut by_word = HashMap::with_capacity(pairs.len());
        let mut del: HashMap<String, Vec<u32>> = HashMap::new();
        let mut scratch = Vec::new();
        for (id, (w, c)) in pairs.into_iter().enumerate() {
            let chars: Vec<char> = w.chars().collect();
            scratch.clear();
            deletes(&chars, max_distance, &mut scratch);
            for d in scratch.drain(..) {
                del.entry(d).or_default().push(id as u32);
            }
            by_word.insert(w.clone(), id as u32);
            words.push(w);
            wcounts.push(c);
        }
        Speller {
            words,
            counts: wcounts,
            by_word,
            deletes: del,
            max_distance,
        }
    }

    pub fn len(&self) -> usize {
        self.words.len()
    }

    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    pub fn max_distance(&self) -> usize {
        self.max_distance
    }

    /// Frequency of `word` in the vocabulary, 0 if absent.
    pub fn count(&self, word: &str) -> u32 {
        self.by_word
            .get(word)
            .map_or(0, |&i| self.counts[i as usize])
    }

    /// Up to `k` suggestions within `max_distance`, ordered by distance then
    /// frequency (descending) then word. An exact vocabulary match is returned
    /// first with distance 0.
    pub fn suggest(&self, word: &str, k: usize) -> Vec<Suggestion> {
        let word = word.to_lowercase();
        let chars: Vec<char> = word.chars().collect();
        let mut cands: Vec<u32> = Vec::new();
        if let Some(&id) = self.by_word.get(&word) {
            cands.push(id);
        }
        if let Some(ids) = self.deletes.get(&word) {
            cands.extend_from_slice(ids);
        }
        let mut scratch = Vec::new();
        deletes(&chars, self.max_distance, &mut scratch);
        for d in &scratch {
            if let Some(&id) = self.by_word.get(d) {
                cands.push(id);
            }
            if let Some(ids) = self.deletes.get(d) {
                cands.extend_from_slice(ids);
            }
        }
        cands.sort_unstable();
        cands.dedup();
        let mut out: Vec<Suggestion> = cands
            .into_iter()
            .filter_map(|id| {
                let w = &self.words[id as usize];
                let wc: Vec<char> = w.chars().collect();
                let d = edit_distance(&chars, &wc, self.max_distance);
                (d <= self.max_distance).then(|| Suggestion {
                    word: w.clone(),
                    distance: d as u8,
                    count: self.counts[id as usize],
                })
            })
            .collect();
        out.sort_by(|a, b| {
            a.distance
                .cmp(&b.distance)
                .then_with(|| b.count.cmp(&a.count))
                .then_with(|| a.word.cmp(&b.word))
        });
        out.truncate(k);
        out
    }

    /// Correct each word of a query that is not in the vocabulary to its best
    /// suggestion; words in the vocabulary and words with no suggestion are kept.
    pub fn correct(&self, query: &str) -> String {
        surface_words(query)
            .into_iter()
            .map(|w| {
                if self.by_word.contains_key(&w) {
                    return w;
                }
                self.suggest(&w, 1).pop().map_or(w, |s| s.word)
            })
            .collect::<Vec<_>>()
            .join(" ")
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        self.save_to(&mut BufWriter::new(File::create(path)?))
    }

    /// Write the vocabulary to any writer: the bytes `save` puts in a file.
    pub fn save_to(&self, w: &mut impl Write) -> std::io::Result<()> {
        w.write_all(SPELLER_MAGIC)?;
        write_u32(w, VERSION)?;
        write_u32(w, self.max_distance as u32)?;
        write_u64(w, self.words.len() as u64)?;
        for (word, c) in self.words.iter().zip(&self.counts) {
            write_str(w, word)?;
            write_u32(w, *c)?;
        }
        w.flush()
    }

    pub fn load(path: &Path) -> std::io::Result<Speller> {
        Self::load_from(&mut BufReader::new(File::open(path)?))
    }

    /// Load a speller from any reader of the bytes `save_to` wrote.
    pub fn load_from(r: &mut impl Read) -> std::io::Result<Speller> {
        check_magic(r, SPELLER_MAGIC, VERSION)?;
        let max_distance = read_u32(r)? as usize;
        let n = read_u64(r)? as usize;
        let mut pairs = Vec::with_capacity(n);
        for _ in 0..n {
            let w = read_str(r)?;
            let c = read_u32(r)?;
            pairs.push((w, c));
        }
        Ok(Speller::build(pairs, max_distance, 1))
    }
}

/// Weighted prefix completion.
pub struct Autocomplete {
    /// sorted by string
    entries: Vec<(String, u32)>,
    /// precomputed top-k entry ids for prefixes of 1 and 2 characters
    short: HashMap<String, Vec<u32>>,
    precomputed_k: usize,
}

impl Autocomplete {
    /// Build from `(completion, weight)` pairs; duplicate completions add their
    /// weights. `precomputed_k` is the largest `k` served from the short-prefix
    /// tables (larger `k` falls back to a scan).
    pub fn build<I: IntoIterator<Item = (String, u32)>>(items: I, precomputed_k: usize) -> Self {
        let mut merged: HashMap<String, u32> = HashMap::new();
        for (s, w) in items {
            let s = s.trim().to_lowercase();
            if !s.is_empty() {
                *merged.entry(s).or_insert(0) += w;
            }
        }
        let mut entries: Vec<(String, u32)> = merged.into_iter().collect();
        entries.sort();
        let mut ac = Autocomplete {
            entries,
            short: HashMap::new(),
            precomputed_k,
        };
        let mut heaps: HashMap<String, TopHeap> = HashMap::new();
        for (id, (s, w)) in ac.entries.iter().enumerate() {
            for n in 1..=2 {
                let Some(prefix) = s.char_indices().nth(n).map(|(i, _)| &s[..i]) else {
                    // the whole string is shorter than n+1 chars: it is its own prefix
                    if s.chars().count() == n {
                        heaps.entry(s.clone()).or_default();
                    }
                    continue;
                };
                let heap = heaps.entry(prefix.to_string()).or_default();
                heap.push(Reverse((*w, Reverse(id as u32))));
                if heap.len() > precomputed_k {
                    heap.pop();
                }
            }
        }
        // Entries equal to a short prefix belong to that prefix's range too.
        for (id, (s, w)) in ac.entries.iter().enumerate() {
            if s.chars().count() <= 2
                && let Some(heap) = heaps.get_mut(s)
            {
                heap.push(Reverse((*w, Reverse(id as u32))));
                if heap.len() > precomputed_k {
                    heap.pop();
                }
            }
        }
        for (prefix, heap) in heaps {
            let mut ids: Vec<(u32, u32)> = heap
                .into_iter()
                .map(|Reverse((w, Reverse(id)))| (w, id))
                .collect();
            ids.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            ac.short
                .insert(prefix, ids.into_iter().map(|(_, id)| id).collect());
        }
        ac
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Top-`k` completions of `prefix` by weight (ties by string), as
    /// `(completion, weight)`.
    pub fn complete(&self, prefix: &str, k: usize) -> Vec<(String, u32)> {
        let prefix = prefix.trim_start().to_lowercase();
        if prefix.is_empty() || k == 0 {
            return Vec::new();
        }
        if prefix.chars().count() <= 2 && k <= self.precomputed_k {
            return self
                .short
                .get(&prefix)
                .map(|ids| {
                    ids.iter()
                        .take(k)
                        .map(|&id| self.entries[id as usize].clone())
                        .collect()
                })
                .unwrap_or_default();
        }
        let start = self
            .entries
            .partition_point(|(s, _)| s.as_str() < prefix.as_str());
        let mut heap: BinaryHeap<Reverse<(u32, Reverse<usize>)>> = BinaryHeap::new();
        for (i, (s, w)) in self.entries[start..].iter().enumerate() {
            if !s.starts_with(&prefix) {
                break;
            }
            heap.push(Reverse((*w, Reverse(start + i))));
            if heap.len() > k {
                heap.pop();
            }
        }
        let mut out: Vec<(u32, usize)> = heap
            .into_iter()
            .map(|Reverse((w, Reverse(i)))| (w, i))
            .collect();
        out.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        out.into_iter()
            .map(|(_, i)| self.entries[i].clone())
            .collect()
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        self.save_to(&mut BufWriter::new(File::create(path)?))
    }

    /// Write the entries to any writer: the bytes `save` puts in a file.
    pub fn save_to(&self, w: &mut impl Write) -> std::io::Result<()> {
        w.write_all(AUTOCOMPLETE_MAGIC)?;
        write_u32(w, VERSION)?;
        write_u32(w, self.precomputed_k as u32)?;
        write_u64(w, self.entries.len() as u64)?;
        for (s, c) in &self.entries {
            write_str(w, s)?;
            write_u32(w, *c)?;
        }
        w.flush()
    }

    pub fn load(path: &Path) -> std::io::Result<Autocomplete> {
        Self::load_from(&mut BufReader::new(File::open(path)?))
    }

    /// Load from any reader of the bytes `save_to` wrote.
    pub fn load_from(r: &mut impl Read) -> std::io::Result<Autocomplete> {
        check_magic(r, AUTOCOMPLETE_MAGIC, VERSION)?;
        let k = read_u32(r)? as usize;
        let n = read_u64(r)? as usize;
        let mut items = Vec::with_capacity(n);
        for _ in 0..n {
            let s = read_str(r)?;
            let c = read_u32(r)?;
            items.push((s, c));
        }
        Ok(Autocomplete::build(items, k))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chars(s: &str) -> Vec<char> {
        s.chars().collect()
    }

    #[test]
    fn distance_counts_transposition_as_one() {
        assert_eq!(edit_distance(&chars("kitten"), &chars("sitting"), 9), 3);
        assert_eq!(edit_distance(&chars("teh"), &chars("the"), 2), 1);
        assert_eq!(edit_distance(&chars("abc"), &chars("abc"), 2), 0);
        assert_eq!(edit_distance(&chars(""), &chars("ab"), 2), 2);
        // early exit returns max + 1
        assert_eq!(edit_distance(&chars("abcdef"), &chars("uvwxyz"), 2), 3);
    }

    fn speller() -> Speller {
        Speller::build(
            [
                ("neural".to_string(), 500),
                ("network".to_string(), 400),
                ("networks".to_string(), 300),
                ("natural".to_string(), 200),
                ("learning".to_string(), 900),
            ],
            2,
            1,
        )
    }

    #[test]
    fn suggests_by_distance_then_frequency() {
        let sp = speller();
        let s = sp.suggest("netwrok", 3);
        assert_eq!(s[0].word, "network");
        assert_eq!(s[0].distance, 1);
        let s = sp.suggest("neutral", 3);
        // "neural" (delete t) and "natural" (substitute) are both distance 1; more frequent first
        assert_eq!(s[0].word, "neural");
        assert_eq!(s[1].word, "natural");
        assert_eq!(sp.suggest("learning", 1)[0].distance, 0);
        assert!(sp.suggest("zzzzzzzz", 3).is_empty());
    }

    #[test]
    fn corrects_only_unknown_words() {
        let sp = speller();
        assert_eq!(
            sp.correct("Nueral netwrok learning"),
            "neural network learning"
        );
        assert_eq!(sp.correct("zzzzzzzz network"), "zzzzzzzz network");
    }

    #[test]
    fn speller_roundtrip() {
        let sp = speller();
        let dir = std::env::temp_dir().join(format!("speller-{}", std::process::id()));
        sp.save(&dir).unwrap();
        let back = Speller::load(&dir).unwrap();
        assert_eq!(back.len(), 5);
        assert_eq!(back.suggest("netwrok", 1)[0].word, "network");
        std::fs::remove_file(dir).unwrap();
    }

    #[test]
    fn speller_bytes_roundtrip() {
        let sp = speller();
        let mut bytes = Vec::new();
        sp.save_to(&mut bytes).unwrap();
        let back = Speller::load_from(&mut &bytes[..]).unwrap();
        assert_eq!(back.len(), 5);
        assert_eq!(back.suggest("netwrok", 1)[0].word, "network");
        assert!(Speller::load_from(&mut &bytes[..bytes.len() - 1]).is_err());
    }

    fn ac() -> Autocomplete {
        Autocomplete::build(
            [
                ("neural networks".to_string(), 50),
                ("neural machine translation".to_string(), 80),
                ("network pruning".to_string(), 10),
                ("nearest neighbor search".to_string(), 30),
                ("graph neural networks".to_string(), 60),
                ("n".to_string(), 1),
            ],
            3,
        )
    }

    #[test]
    fn completes_by_weight_for_long_and_short_prefixes() {
        let a = ac();
        let got: Vec<String> = a.complete("neu", 2).into_iter().map(|(s, _)| s).collect();
        assert_eq!(got, ["neural machine translation", "neural networks"]);
        // short prefix: precomputed table, includes the entry equal to the prefix
        let got: Vec<String> = a.complete("n", 3).into_iter().map(|(s, _)| s).collect();
        assert_eq!(
            got,
            [
                "neural machine translation",
                "neural networks",
                "nearest neighbor search"
            ]
        );
        let got: Vec<String> = a.complete("n", 10).into_iter().map(|(s, _)| s).collect();
        assert_eq!(got.len(), 5);
        assert!(got.contains(&"n".to_string()));
        assert!(a.complete("x", 5).is_empty());
        assert!(a.complete("", 5).is_empty());
        assert_eq!(a.complete("NEURAL N", 1)[0].0, "neural networks");
    }

    #[test]
    fn autocomplete_roundtrip() {
        let a = ac();
        let dir = std::env::temp_dir().join(format!("ac-{}", std::process::id()));
        a.save(&dir).unwrap();
        let back = Autocomplete::load(&dir).unwrap();
        assert_eq!(back.len(), a.len());
        assert_eq!(back.complete("ne", 1), a.complete("ne", 1));
        std::fs::remove_file(dir).unwrap();
    }

    #[test]
    fn autocomplete_bytes_roundtrip() {
        let a = ac();
        let mut bytes = Vec::new();
        a.save_to(&mut bytes).unwrap();
        let back = Autocomplete::load_from(&mut &bytes[..]).unwrap();
        assert_eq!(back.len(), a.len());
        assert_eq!(back.complete("ne", 1), a.complete("ne", 1));
        assert!(Autocomplete::load_from(&mut &bytes[..bytes.len() - 1]).is_err());
    }

    #[test]
    fn surface_words_keep_stop_words_and_drop_symbols() {
        assert_eq!(
            surface_words("The Student's © networks"),
            ["the", "student", "networks"]
        );
    }
}
