//! Text analysis that mirrors Lucene's `EnglishAnalyzer`: Unicode word
//! segmentation, lowercasing, Lucene's English stop list, Porter stemming.
//!
//! The point of matching Lucene here is that the BEIR comparison in the
//! README should be about the index and the scorer, not about tokenization.

use crate::porter::porter_stem;
use std::collections::HashSet;
use unicode_segmentation::UnicodeSegmentation;

/// Lucene's `EnglishAnalyzer` default stop set (`ENGLISH_STOP_WORDS_SET`), 33 words.
pub const LUCENE_ENGLISH_STOP_WORDS: [&str; 33] = [
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "if", "in", "into", "is", "it",
    "no", "not", "of", "on", "or", "such", "that", "the", "their", "then", "there", "these",
    "they", "this", "to", "was", "will", "with",
];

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
        for word in text.unicode_words() {
            // Lucene's StandardTokenizer emits only tokens containing a letter
            // or digit; `unicode_words` already guarantees that. It also
            // strips a trailing possessive "'s" via EnglishPossessiveFilter.
            // StandardTokenizer only emits <ALPHANUM>/<NUM>-type tokens; UAX#29
            // segmentation also yields symbol-only pieces such as "²" or "©".
            if !word
                .chars()
                .any(|c| c.is_alphabetic() || c.is_ascii_digit())
            {
                continue;
            }
            let lower = word.to_lowercase();
            let base = strip_possessive(&lower);
            if base.is_empty() || self.stop.contains(base) {
                continue;
            }
            out.push(porter_stem(base));
        }
        out
    }
}

pub fn strip_possessive(s: &str) -> &str {
    // EnglishPossessiveFilter removes a trailing 's or ’s.
    if let Some(stripped) = s.strip_suffix("'s") {
        stripped
    } else if let Some(stripped) = s.strip_suffix("\u{2019}s") {
        stripped
    } else {
        s
    }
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

    #[test]
    fn drops_symbol_only_tokens_like_lucene() {
        let a = Analyzer::new();
        assert_eq!(a.analyze("CO₂ levels² © 2020"), vec!["co", "level", "2020"]);
    }

    #[test]
    fn empty_input() {
        assert!(Analyzer::new().analyze("   ").is_empty());
    }
}
