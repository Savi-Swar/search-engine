//! Emoji rules of `analyzer.rs` pinned against Lucene (Anserini 2.4.0),
//! kept outside `analyzer.rs` so its sha256, which the corpora runs record,
//! stays the measured file's.

use searchcore::analyzer::Analyzer;

#[test]
fn emoji_edges_lucene_keeps() {
    // Each input below pins one rule of `kept` or `token_end`; every
    // expected stream is Lucene's for the same input (Anserini 2.4.0).
    let a = Analyzer::new();
    // A second variation selector ends the token.
    assert_eq!(
        a.analyze("qz 😀\u{fe0f}\u{fe0f} qz"),
        vec!["qz", "😀\u{fe0f}", "qz"]
    );
    // U+FEFF is a Format character: kept after a skin tone.
    assert_eq!(
        a.analyze("qz 😀🏻\u{feff} qz"),
        vec!["qz", "😀🏻\u{feff}", "qz"]
    );
    // U+1F3FF is the last skin tone, U+1F1FF (Z) the last flag letter.
    assert_eq!(a.analyze("qz 👍🏿 qz"), vec!["qz", "👍🏿", "qz"]);
    assert_eq!(a.analyze("qz 🇿🇦 qz"), vec!["qz", "🇿🇦", "qz"]);
    // A Southeast Asian character is never an emoji base: two Thai tone
    // marks are one Southeast Asian run.
    assert_eq!(
        a.analyze("qz \u{e48}\u{e48} qz"),
        vec!["qz", "\u{e48}\u{e48}", "qz"]
    );
}

#[test]
fn a_mark_after_a_skin_tone_led_sequence_is_a_known_difference() {
    // Ours, not Lucene's: Lucene keeps the combining mark, giving
    // "🏻\u{200d}😀\u{301}" (a skin-tone difference named in the README).
    // Pinned so a change to the rule shows here.
    let a = Analyzer::new();
    assert_eq!(
        a.analyze("qz 🏻\u{200d}😀\u{301} qz"),
        vec!["qz", "🏻\u{200d}😀", "qz"]
    );
}

#[test]
fn tokens_are_cut_at_255_utf16_units_not_characters() {
    // 200 characters of U+1D41A (two UTF-16 units each): Lucene's tokens
    // are 127 and 73 characters long.
    let a = Analyzer::new();
    let text = format!("qz {} qz", "\u{1d41a}".repeat(200));
    let lens: Vec<usize> = a.analyze(&text).iter().map(|t| t.chars().count()).collect();
    assert_eq!(lens, vec![2, 127, 73, 2]);
}
