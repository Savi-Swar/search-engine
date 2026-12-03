//! The original Porter stemmer (Porter, 1980), as implemented by Lucene's
//! `PorterStemFilter`. Written from the published algorithm so that our
//! analyzer produces the same stems Lucene's `EnglishAnalyzer` does.
//!
//! Like Lucene's `PorterStemmer`, it runs on every token (digits, dots and
//! non-ASCII letters are treated as consonants) and leaves words of length
//! <= 2 alone.

fn is_consonant(w: &[char], i: usize) -> bool {
    match w[i] {
        'a' | 'e' | 'i' | 'o' | 'u' => false,
        'y' => i == 0 || !is_consonant(w, i - 1),
        _ => true,
    }
}

/// Measure m of the stem w[0..=j]: number of VC sequences.
fn measure(w: &[char], j: usize) -> usize {
    // j is the index of the last letter of the stem (inclusive); stem may be empty when j is usize::MAX
    let mut n = 0;
    let mut i = 0;
    let end = j.wrapping_add(1);
    if end == 0 {
        return 0;
    }
    // skip initial consonants
    while i < end && is_consonant(w, i) {
        i += 1;
    }
    loop {
        // in vowel run
        while i < end && !is_consonant(w, i) {
            i += 1;
        }
        if i >= end {
            return n;
        }
        // in consonant run
        while i < end && is_consonant(w, i) {
            i += 1;
        }
        n += 1;
        if i >= end {
            return n;
        }
    }
}

fn has_vowel(w: &[char], j: usize) -> bool {
    let end = j.wrapping_add(1);
    (0..end).any(|i| !is_consonant(w, i))
}

/// Stem ends with a double consonant.
fn double_c(w: &[char], j: usize) -> bool {
    j >= 1 && w[j] == w[j - 1] && is_consonant(w, j)
}

/// cvc where the second c is not w, x or y.
fn cvc(w: &[char], j: usize) -> bool {
    if j < 2 || !is_consonant(w, j) || is_consonant(w, j - 1) || !is_consonant(w, j - 2) {
        return false;
    }
    !matches!(w[j], 'w' | 'x' | 'y')
}

struct St {
    b: Vec<char>,
    /// index of the last letter of the current stem (after suffix removal), inclusive
    j: usize,
    /// index of the last letter of the word
    k: usize,
}

impl St {
    fn ends(&mut self, s: &str) -> bool {
        let n = s.len();
        if n > self.k + 1
            || !self.b[self.k + 1 - n..=self.k]
                .iter()
                .copied()
                .eq(s.chars())
        {
            return false;
        }
        self.j = (self.k + 1 - n).wrapping_sub(1);
        true
    }
    fn set_to(&mut self, s: &str) {
        self.b.truncate(self.j.wrapping_add(1));
        self.b.extend(s.chars());
        self.k = self.b.len() - 1;
    }
    fn m(&self) -> usize {
        measure(&self.b, self.j)
    }
    fn r(&mut self, s: &str) {
        if self.m() > 0 {
            self.set_to(s);
        }
    }

    fn step1ab(&mut self) {
        if self.b[self.k] == 's' {
            if self.ends("sses") {
                self.k -= 2;
            } else if self.ends("ies") {
                self.set_to("i");
            } else if self.k >= 1 && self.b[self.k - 1] != 's' {
                self.k -= 1;
            }
            self.b.truncate(self.k + 1);
        }
        if self.ends("eed") {
            if self.m() > 0 {
                self.k -= 1;
                self.b.truncate(self.k + 1);
            }
        } else if (self.ends("ed") || self.ends("ing")) && has_vowel(&self.b, self.j) {
            self.k = self.j;
            self.b.truncate(self.k.wrapping_add(1));
            if self.ends("at") {
                self.set_to("ate");
            } else if self.ends("bl") {
                self.set_to("ble");
            } else if self.ends("iz") {
                self.set_to("ize");
            } else if double_c(&self.b, self.k) {
                if !matches!(self.b[self.k], 'l' | 's' | 'z') {
                    self.k -= 1;
                    self.b.truncate(self.k + 1);
                }
            } else if self.m() == 1 && cvc(&self.b, self.k) {
                self.j = self.k;
                self.set_to("e");
            }
        }
    }

    fn step1c(&mut self) {
        if self.ends("y") && has_vowel(&self.b, self.j) {
            self.b[self.k] = 'i';
        }
    }

    fn step2(&mut self) {
        if self.k < 1 {
            return;
        }
        let rules: &[(&str, &str)] = match self.b[self.k - 1] {
            'a' => &[("ational", "ate"), ("tional", "tion")],
            'c' => &[("enci", "ence"), ("anci", "ance")],
            'e' => &[("izer", "ize")],
            // Lucene/Porter's published C code uses "bli" -> "ble" (not "abli" -> "able")
            'l' => &[
                ("bli", "ble"),
                ("alli", "al"),
                ("entli", "ent"),
                ("eli", "e"),
                ("ousli", "ous"),
            ],
            'o' => &[("ization", "ize"), ("ation", "ate"), ("ator", "ate")],
            's' => &[
                ("alism", "al"),
                ("iveness", "ive"),
                ("fulness", "ful"),
                ("ousness", "ous"),
            ],
            't' => &[("aliti", "al"), ("iviti", "ive"), ("biliti", "ble")],
            'g' => &[("logi", "log")],
            _ => return,
        };
        for (suf, rep) in rules {
            if self.ends(suf) {
                self.r(rep);
                return;
            }
        }
    }

    fn step3(&mut self) {
        let rules: &[(&str, &str)] = match self.b[self.k] {
            'e' => &[("icate", "ic"), ("ative", ""), ("alize", "al")],
            'i' => &[("iciti", "ic")],
            'l' => &[("ical", "ic"), ("ful", "")],
            's' => &[("ness", "")],
            _ => return,
        };
        for (suf, rep) in rules {
            if self.ends(suf) {
                self.r(rep);
                return;
            }
        }
    }

    fn step4(&mut self) {
        if self.k < 1 {
            return;
        }
        let sufs: &[&str] = match self.b[self.k - 1] {
            'a' => &["al"],
            'c' => &["ance", "ence"],
            'e' => &["er"],
            'i' => &["ic"],
            'l' => &["able", "ible"],
            'n' => &["ant", "ement", "ment", "ent"],
            'o' => &["ion", "ou"],
            's' => &["ism"],
            't' => &["ate", "iti"],
            'u' => &["ous"],
            'v' => &["ive"],
            'z' => &["ize"],
            _ => return,
        };
        for suf in sufs {
            if self.ends(suf) {
                if *suf == "ion" {
                    // -ion only after s or t
                    if self.j == usize::MAX || !matches!(self.b[self.j], 's' | 't') {
                        return;
                    }
                }
                if self.m() > 1 {
                    self.k = self.j;
                    self.b.truncate(self.k.wrapping_add(1));
                }
                return;
            }
        }
    }

    fn step5(&mut self) {
        self.j = self.k;
        if self.b[self.k] == 'e' {
            // measure of the stem without the final e
            let m = if self.k == 0 {
                0
            } else {
                measure(&self.b, self.k - 1)
            };
            if m > 1 || (m == 1 && !cvc(&self.b, self.k - 1)) {
                self.k -= 1;
                self.b.truncate(self.k + 1);
            }
        }
        self.j = self.k;
        if self.b[self.k] == 'l' && double_c(&self.b, self.k) && measure(&self.b, self.k) > 1 {
            self.k -= 1;
            self.b.truncate(self.k + 1);
        }
    }
}

/// Porter-stem a lowercase token.
pub fn porter_stem(word: &str) -> String {
    let chars: Vec<char> = word.chars().collect();
    if chars.len() <= 2 {
        return word.to_string();
    }
    let k = chars.len() - 1;
    let mut st = St { b: chars, j: 0, k };
    st.step1ab();
    if st.k > 0 {
        st.step1c();
        st.step2();
        st.step3();
        st.step4();
        st.step5();
    }
    st.b.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn porter_reference_cases() {
        // From Porter's paper and Lucene's PorterStemFilter behaviour.
        let cases = [
            ("caresses", "caress"),
            ("ponies", "poni"),
            ("ties", "ti"),
            ("caress", "caress"),
            ("cats", "cat"),
            ("feed", "feed"),
            ("agreed", "agre"),
            ("plastered", "plaster"),
            ("bled", "bled"),
            ("motoring", "motor"),
            ("sing", "sing"),
            ("conflated", "conflat"),
            ("troubled", "troubl"),
            ("sized", "size"),
            ("hopping", "hop"),
            ("tanned", "tan"),
            ("falling", "fall"),
            ("hissing", "hiss"),
            ("fizzed", "fizz"),
            ("failing", "fail"),
            ("filing", "file"),
            ("happy", "happi"),
            ("sky", "sky"),
            ("relational", "relat"),
            ("conditional", "condit"),
            ("rational", "ration"),
            ("valenci", "valenc"),
            ("hesitanci", "hesit"),
            ("digitizer", "digit"),
            ("conformabli", "conform"),
            ("radicalli", "radic"),
            ("differentli", "differ"),
            ("vileli", "vile"),
            ("analogousli", "analog"),
            ("vietnamization", "vietnam"),
            ("predication", "predic"),
            ("operator", "oper"),
            ("feudalism", "feudal"),
            ("decisiveness", "decis"),
            ("hopefulness", "hope"),
            ("callousness", "callous"),
            ("formaliti", "formal"),
            ("sensitiviti", "sensit"),
            ("sensibiliti", "sensibl"),
            ("triplicate", "triplic"),
            ("formative", "form"),
            ("formalize", "formal"),
            ("electriciti", "electr"),
            ("electrical", "electr"),
            ("hopeful", "hope"),
            ("goodness", "good"),
            ("revival", "reviv"),
            ("allowance", "allow"),
            ("inference", "infer"),
            ("airliner", "airlin"),
            ("gyroscopic", "gyroscop"),
            ("adjustable", "adjust"),
            ("defensible", "defens"),
            ("irritant", "irrit"),
            ("replacement", "replac"),
            ("adjustment", "adjust"),
            ("dependent", "depend"),
            ("adoption", "adopt"),
            ("homologou", "homolog"),
            ("communism", "commun"),
            ("activate", "activ"),
            ("angulariti", "angular"),
            ("homologous", "homolog"),
            ("effective", "effect"),
            ("bowdlerize", "bowdler"),
            ("probate", "probat"),
            ("rate", "rate"),
            ("cease", "ceas"),
            ("controll", "control"),
            ("roll", "roll"),
            ("generalizations", "gener"),
            ("oscillators", "oscil"),
            ("microstructural", "microstructur"),
            ("development", "develop"),
            ("newborns", "newborn"),
            ("assessed", "assess"),
            ("alice", "alic"),
            ("is", "is"),
            ("a", "a"),
            // Lucene runs Porter on every token, so these match PorterStemFilter:
            ("i.e", "i."),
            ("60s", "60"),
            ("1990s", "1990"),
            ("naïve", "naïv"),
            ("2weeks", "2week"),
            ("epigen.molgen.mpg.de", "epigen.molgen.mpg.d"),
            ("background:chronic", "background:chron"),
        ];
        for (w, want) in cases {
            assert_eq!(porter_stem(w), want, "stem({w})");
        }
    }
}
