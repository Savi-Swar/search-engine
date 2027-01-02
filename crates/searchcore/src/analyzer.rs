//! Text analysis that reproduces the token streams of Lucene's English
//! analyzer as Anserini configures it (`DefaultEnglishAnalyzer`):
//! `StandardTokenizer`, the possessive filter, lowercasing, Lucene's 33 stop
//! words, Porter stemming.
//!
//! The point of matching Lucene here is that the BEIR comparison in the
//! README should be about the index and the scorer, not about tokenization.
//!
//! Words are UAX #29 segments (`unicode-segmentation`), adjusted by three
//! tables read off Lucene itself (`lucene_chars.rs`, written by
//! `python -m search_engine.bench.lucene_chars tables`):
//! - a character Lucene breaks on everywhere and never keeps (`BREAK`) is
//!   read as a space: our crate's Unicode tables are newer than Lucene's, so
//!   it knows letters and joiners Lucene's grammar does not;
//! - a segment becomes a token only if it holds a character Lucene makes a
//!   token of on its own (`WORD`): letters, digits of any script, the
//!   pictographs Lucene emits as emoji tokens; plus keycaps and flag pairs;
//! - a run of Southeast Asian characters (`SEA`: Thai, Lao, Myanmar, Khmer)
//!   is one token, as Lucene's `SOUTHEAST_ASIAN` rule makes it, where UAX #29
//!   breaks after every letter.
//!
//! A token longer than Lucene's 255 UTF-16 units is cut there, and the rest
//! is tokenized again, as `StandardTokenizer` does. Lowercasing maps one
//! character to one as Java's `Character.toLowerCase` does (İ to i, every Σ
//! to σ).

use crate::lucene_chars::{BREAK, SEA, WORD};
use crate::porter::porter_stem;
use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::HashSet;
use unicode_segmentation::UnicodeSegmentation;

/// Lucene's `EnglishAnalyzer` default stop set (`ENGLISH_STOP_WORDS_SET`), 33 words.
pub const LUCENE_ENGLISH_STOP_WORDS: [&str; 33] = [
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "if", "in", "into", "is", "it",
    "no", "not", "of", "on", "or", "such", "that", "the", "their", "then", "there", "these",
    "they", "this", "to", "was", "will", "with",
];

/// `StandardAnalyzer.DEFAULT_MAX_TOKEN_LENGTH`, in UTF-16 code units.
pub const MAX_TOKEN_UTF16: usize = 255;

fn in_table(table: &[(u32, u32)], c: char) -> bool {
    let c = c as u32;
    table
        .binary_search_by(|&(lo, hi)| {
            if hi < c {
                Ordering::Less
            } else if lo > c {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        })
        .is_ok()
}

fn is_word(c: char) -> bool {
    if c.is_ascii() {
        c.is_ascii_alphanumeric()
    } else {
        in_table(&WORD, c)
    }
}

fn is_break(c: char) -> bool {
    !c.is_ascii() && in_table(&BREAK, c)
}

fn is_sea(c: char) -> bool {
    !c.is_ascii() && in_table(&SEA, c)
}

fn is_regional_indicator(c: char) -> bool {
    ('\u{1F1E6}'..='\u{1F1FF}').contains(&c)
}

/// Whether Lucene makes a token of this UAX #29 segment.
fn kept(seg: &str) -> bool {
    if seg.chars().any(is_word) {
        return true;
    }
    // Emoji tokens made of characters Lucene does not keep alone: a keycap
    // (`#` or `*`, an optional U+FE0F, U+20E3) and a pair of flag letters.
    let mut cs = seg.chars();
    if matches!(cs.next(), Some('#' | '*')) && seg.contains('\u{20E3}') {
        return true;
    }
    seg.chars().filter(|&c| is_regional_indicator(c)).count() >= 2
}

/// Byte index where the first `MAX_TOKEN_UTF16` UTF-16 units of `s` end, or
/// `None` when `s` is no longer than that.
fn utf16_cut(s: &str) -> Option<usize> {
    // A character takes no more UTF-16 units than UTF-8 bytes.
    if s.len() <= MAX_TOKEN_UTF16 {
        return None;
    }
    let mut units = 0;
    for (i, c) in s.char_indices() {
        units += c.len_utf16();
        if units > MAX_TOKEN_UTF16 {
            return Some(i);
        }
    }
    None
}

/// A character Lucene makes an emoji token of: kept alone, neither a letter
/// or digit nor Southeast Asian.
fn is_pict(c: char) -> bool {
    !c.is_ascii() && is_word(c) && !c.is_alphanumeric() && !is_sea(c)
}

/// UAX #29's Format class (Cf less the joiners and U+200B), which every
/// Lucene token absorbs.
fn is_format(c: char) -> bool {
    matches!(
        c,
        '\u{AD}'
            | '\u{600}'..='\u{605}'
            | '\u{61C}'
            | '\u{6DD}'
            | '\u{70F}'
            | '\u{180E}'
            | '\u{200E}'
            | '\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'..='\u{2064}'
            | '\u{2066}'..='\u{206F}'
            | '\u{FEFF}'
            | '\u{E0001}'
    )
}

fn is_modifier(c: char) -> bool {
    ('\u{1F3FB}'..='\u{1F3FF}').contains(&c)
}

/// UAX #29's ExtendNumLet (connector punctuation and U+202F), which joins
/// the letters and digits after it into the word.
fn is_extend_num_let(c: char) -> bool {
    matches!(
        c,
        '_' | '\u{202F}'
            | '\u{203F}'
            | '\u{2040}'
            | '\u{2054}'
            | '\u{FE33}'
            | '\u{FE34}'
            | '\u{FE4D}'..='\u{FE4F}' | '\u{FF3F}'
    )
}

/// Whether a segment starting with `first` is a token start for Lucene: a
/// word character, a Southeast Asian character, the start of a keycap or a
/// flag pair, a joiner before a pictograph, or connector punctuation before
/// a letter or digit. A segment starting otherwise (a space or punctuation
/// that UAX #29 attached marks or joiners to) loses its first character,
/// since Lucene skips it and starts at the next.
fn starts_token(first: char, seg: &str) -> bool {
    let second = seg.chars().nth(1);
    is_word(first)
        || is_sea(first)
        || (matches!(first, '#' | '*') && seg.contains('\u{20E3}'))
        || (is_regional_indicator(first) && second.is_some_and(is_regional_indicator))
        || (first == '\u{200D}' && second.is_some_and(|c| c == '\u{200D}' || is_pict(c)))
        || (is_extend_num_let(first)
            && seg
                .chars()
                .any(|c| is_word(c) && c.is_alphanumeric() && !is_sea(c)))
}

/// Where Lucene's token ends inside a UAX #29 segment, when it ends early.
/// An emoji token keeps the marks UAX #29 attaches to a pictograph, but ends
/// after a variation selector (unless a joiner or the keycap mark follows)
/// and after a skin tone; one led by a skin tone (which UAX #29 glues to the
/// next letter when it starts a segment) keeps only Format characters, the
/// keycap mark and joiners. Other tokens end at a joiner followed by a
/// pictograph: UAX #29 joins those, Lucene's word rules do not.
fn token_end(seg: &str) -> Option<usize> {
    let mut cs = seg.char_indices().peekable();
    while let Some(&(_, '\u{200D}')) = cs.peek() {
        cs.next();
    }
    let (_, base) = *cs.peek()?;
    if is_pict(base) {
        cs.next();
        let led = is_modifier(base);
        let mut stop = led;
        let mut joined = false;
        for (i, c) in cs {
            let ok = if c == '\u{200D}' {
                joined = true;
                true
            } else if is_pict(c) {
                let ok = joined || (is_modifier(c) && !stop);
                if ok {
                    stop = is_modifier(c);
                }
                joined = false;
                ok
            } else if c == '\u{20E3}' || is_format(c) {
                true
            } else if matches!(c, '\u{FE0E}' | '\u{FE0F}') {
                let ok = !stop;
                stop = true;
                ok
            } else {
                !stop && !led
            };
            if !ok {
                return Some(i);
            }
        }
        return None;
    }
    let mut prev_zwj = false;
    for (i, c) in cs {
        if prev_zwj && is_pict(c) {
            return Some(i);
        }
        prev_zwj = c == '\u{200D}';
    }
    None
}

struct Tokens<F: FnMut(&str)> {
    emit_token: F,
    /// The open Southeast Asian run: consecutive segments that start with a
    /// Southeast Asian character, marks and joiners included.
    run: String,
}

impl<F: FnMut(&str)> Tokens<F> {
    fn flush_run(&mut self) {
        if self.run.is_empty() {
            return;
        }
        let run = std::mem::take(&mut self.run);
        // The rest of a cut run is scanned again; a run is cut into pieces.
        let mut rest = run.as_str();
        while let Some(cut) = utf16_cut(rest) {
            (self.emit_token)(&rest[..cut]);
            rest = &rest[cut..];
        }
        (self.emit_token)(rest);
    }

    fn emit(&mut self, seg: &str) {
        match utf16_cut(seg) {
            None => (self.emit_token)(seg),
            Some(cut) => {
                (self.emit_token)(&seg[..cut]);
                self.text(&seg[cut..]);
            }
        }
    }

    fn piece(&mut self, seg: &str) {
        let bytes = seg.as_bytes();
        if seg.is_ascii() {
            // No table, joiner or Southeast Asian rule touches ASCII: a
            // segment is a token if it starts with a letter or digit (UAX #29
            // makes `_ab` one segment, kept as Lucene keeps it).
            self.flush_run();
            if bytes.iter().any(u8::is_ascii_alphanumeric) {
                self.emit(seg);
            }
            return;
        }
        let first = seg.chars().next().expect("segments are not empty");
        if !starts_token(first, seg) {
            self.flush_run();
            let rest = &seg[first.len_utf8()..];
            if !rest.is_empty() {
                self.text(rest);
            }
            return;
        }
        let (head, tail) = match token_end(seg) {
            Some(end) => (&seg[..end], &seg[end..]),
            None => (seg, ""),
        };
        if is_sea(first) {
            self.run.push_str(head);
        } else {
            self.flush_run();
            if kept(head) {
                self.emit(head);
            }
        }
        if !tail.is_empty() {
            self.flush_run();
            self.text(tail);
        }
    }

    fn text(&mut self, text: &str) {
        for seg in text.split_word_bounds() {
            self.piece(seg);
        }
    }
}

/// Calls `f` with each of Lucene's `StandardTokenizer` tokens of `text`,
/// before any filter, in order.
pub fn for_each_token(text: &str, f: impl FnMut(&str)) {
    let mut t = Tokens {
        emit_token: f,
        run: String::new(),
    };
    if text.is_ascii() {
        // No table, joiner or Southeast Asian rule touches ASCII, and Lucene
        // keeps exactly the segments with a letter or digit, which is what
        // `unicode_words` yields (with the crate's fast path for ASCII).
        for word in text.unicode_words() {
            t.emit(word);
        }
        return;
    }
    let mapped: Cow<str> = if text.chars().any(is_break) {
        Cow::Owned(
            text.chars()
                .map(|c| if is_break(c) { ' ' } else { c })
                .collect(),
        )
    } else {
        Cow::Borrowed(text)
    };
    t.text(&mapped);
    t.flush_run();
}

/// Lucene's `StandardTokenizer` tokens of `text`, before any filter.
pub fn lucene_tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for_each_token(text, |t| out.push(t.to_string()));
    out
}

/// Java's `Character.toLowerCase`, one character to one: U+0130 becomes
/// `i` (Rust's full mapping adds U+0307) and Σ is always σ (Rust's string
/// lowercasing writes ς at a word's end).
pub fn java_lowercase(s: &str) -> String {
    if s.is_ascii() {
        return s.to_ascii_lowercase();
    }
    s.chars()
        .map(|c| c.to_lowercase().next().unwrap_or(c))
        .collect()
}

pub struct Analyzer {
    stop: HashSet<&'static str>,
}

impl Default for Analyzer {
    fn default() -> Self {
        Self::new()
    }
}

impl Analyzer {
    pub fn new() -> Self {
        Analyzer {
            stop: LUCENE_ENGLISH_STOP_WORDS.iter().copied().collect(),
        }
    }

    /// Tokenize, lowercase, drop stop words, stem. Returns owned tokens.
    pub fn analyze(&self, text: &str) -> Vec<String> {
        let mut out = Vec::new();
        for_each_token(text, |word| {
            let lower = java_lowercase(word);
            let base = strip_possessive(&lower);
            if !base.is_empty() && !self.stop.contains(base) {
                out.push(porter_stem(base));
            }
        });
        out
    }
}

pub fn strip_possessive(s: &str) -> &str {
    // EnglishPossessiveFilter removes a trailing 's, ’s or ＇s (Lucene checks
    // for 's' or 'S'; the token is lowercased first here).
    for suffix in ["'s", "\u{2019}s", "\u{FF07}s"] {
        if let Some(stripped) = s.strip_suffix(suffix) {
            return stripped;
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stems_and_drops_stop_words() {
        let a = Analyzer::new();
        let toks =
            a.analyze("The Microstructural development of human newborns' brains is assessed");
        assert_eq!(
            toks,
            vec![
                "microstructur",
                "develop",
                "human",
                "newborn",
                "brain",
                "assess"
            ]
        );
    }

    #[test]
    fn keeps_numbers_and_strips_possessive() {
        let a = Analyzer::new();
        assert_eq!(a.analyze("Alice's 3.5 cats"), vec!["alic", "3.5", "cat"]);
    }

    // Every expected stream below is what Lucene's analyzer in Anserini
    // 2.4.0 returned for the same input
    // (`python -m search_engine.bench.lucene_chars`).

    #[test]
    fn keeps_the_symbols_lucene_keeps() {
        let a = Analyzer::new();
        assert_eq!(
            a.analyze("CO₂ levels² © 2020"),
            vec!["co", "level", "©", "2020"]
        );
        assert_eq!(
            a.analyze("Café® ©© ™ ↔"),
            vec!["café", "®", "©", "©", "™", "↔"]
        );
        assert_eq!(a.analyze("#️⃣ 1️⃣"), vec!["#️⃣", "1️⃣"]);
        assert_eq!(a.analyze("🇺🇸🇬🇧 x🇺"), vec!["🇺🇸", "🇬🇧", "x"]);
        assert_eq!(
            a.analyze("👨\u{200d}👩\u{200d}👧 x"),
            vec!["👨\u{200d}👩\u{200d}👧", "x"]
        );
    }

    #[test]
    fn digits_of_any_script() {
        let a = Analyzer::new();
        assert_eq!(a.analyze("٣٤٥ x १२"), vec!["٣٤٥", "x", "१२"]);
    }

    #[test]
    fn southeast_asian_runs_are_one_token() {
        let a = Analyzer::new();
        assert_eq!(a.analyze("qz กักกัน qz"), vec!["qz", "กักกัน", "qz"]);
    }

    #[test]
    fn lowercases_one_character_to_one_as_java() {
        let a = Analyzer::new();
        assert_eq!(a.analyze("İstanbul ΣΑΣ"), vec!["istanbul", "σασ"]);
    }

    #[test]
    fn breaks_where_lucene_tables_break() {
        let a = Analyzer::new();
        // U+00B8 is a word joiner in our crate's newer Unicode tables, not
        // in Lucene's; the MS MARCO mojibake "Ã¸" is full of it.
        assert_eq!(a.analyze("brã¸nsted"), vec!["brã", "nsted"]);
        // Letters newer than Lucene's tables are not tokens.
        assert!(a.analyze("ﾞ \u{898} ꟁ").is_empty());
        assert_eq!(a.analyze("_ab x_y"), vec!["_ab", "x_y"]);
    }

    #[test]
    fn possessives_with_every_apostrophe() {
        let a = Analyzer::new();
        assert_eq!(a.analyze("John＇s Mary’s"), vec!["john", "mari"]);
    }

    #[test]
    fn cuts_tokens_at_255_utf16_units() {
        let a = Analyzer::new();
        let ones = "1".repeat(600);
        assert_eq!(
            a.analyze(&ones),
            vec!["1".repeat(255), "1".repeat(255), "1".repeat(90)]
        );
        let thai = "ก".repeat(300);
        assert_eq!(a.analyze(&thai), vec!["ก".repeat(255), "ก".repeat(45)]);
    }

    #[test]
    fn empty_input() {
        assert!(Analyzer::new().analyze("   ").is_empty());
    }
}
