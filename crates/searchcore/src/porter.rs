//! The original Porter stemmer (Porter, 1980), as implemented by Lucene's
//! `PorterStemFilter`. Written from the published algorithm so that our
//! analyzer produces the same stems Lucene's `EnglishAnalyzer` does.
//!
//! Operates on ASCII lowercase letters; words shorter than 3 characters
//! and non-letter characters are returned unchanged (Lucene's `PorterStemmer`
//! also leaves words of length <= 2 alone).

fn is_consonant(w: &[u8], i: usize) -> bool {
    match w[i] {
        b'a' | b'e' | b'i' | b'o' | b'u' => false,
        b'y' => i == 0 || !is_consonant(w, i - 1),
        _ => true,
    }
}

/// Measure m of the stem w[0..=j]: number of VC sequences.
fn measure(w: &[u8], j: usize) -> usize {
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

fn has_vowel(w: &[u8], j: usize) -> bool {
    let end = j.wrapping_add(1);
    (0..end).any(|i| !is_consonant(w, i))
}

/// Stem ends with a double consonant.
fn double_c(w: &[u8], j: usize) -> bool {
    j >= 1 && w[j] == w[j - 1] && is_consonant(w, j)
}

/// cvc where the second c is not w, x or y.
fn cvc(w: &[u8], j: usize) -> bool {
    if j < 2 || !is_consonant(w, j) || is_consonant(w, j - 1) || !is_consonant(w, j - 2) {
        return false;
    }
    !matches!(w[j], b'w' | b'x' | b'y')
}

struct St {
    b: Vec<u8>,
    /// index of the last letter of the current stem (after suffix removal), inclusive
    j: usize,
    /// index of the last letter of the word
    k: usize,
}

impl St {
    fn ends(&mut self, s: &[u8]) -> bool {
        let n = s.len();
        if n > self.k + 1 || &self.b[self.k + 1 - n..=self.k] != s {
            return false;
        }
        self.j = (self.k + 1 - n).wrapping_sub(1);
        true
    }
    fn set_to(&mut self, s: &[u8]) {
        self.b.truncate(self.j.wrapping_add(1));
        self.b.extend_from_slice(s);
        self.k = self.b.len() - 1;
    }
    fn m(&self) -> usize {
        measure(&self.b, self.j)
    }
    fn r(&mut self, s: &[u8]) {
        if self.m() > 0 {
            self.set_to(s);
        }
    }

    fn step1ab(&mut self) {
        if self.b[self.k] == b's' {
            if self.ends(b"sses") {
                self.k -= 2;
            } else if self.ends(b"ies") {
                self.set_to(b"i");
            } else if self.k >= 1 && self.b[self.k - 1] != b's' {
                self.k -= 1;
            }
            self.b.truncate(self.k + 1);
        }
        if self.ends(b"eed") {
            if self.m() > 0 {
                self.k -= 1;
                self.b.truncate(self.k + 1);
            }
        } else if (self.ends(b"ed") || self.ends(b"ing")) && has_vowel(&self.b, self.j) {
            self.k = self.j;
            self.b.truncate(self.k.wrapping_add(1));
            if self.ends(b"at") {
                self.set_to(b"ate");
            } else if self.ends(b"bl") {
                self.set_to(b"ble");
            } else if self.ends(b"iz") {
                self.set_to(b"ize");
            } else if double_c(&self.b, self.k) {
                if !matches!(self.b[self.k], b'l' | b's' | b'z') {
                    self.k -= 1;
                    self.b.truncate(self.k + 1);
                }
            } else if self.m() == 1 && cvc(&self.b, self.k) {
                self.j = self.k;
                self.set_to(b"e");
            }
        }
    }

    fn step1c(&mut self) {
        if self.ends(b"y") && has_vowel(&self.b, self.j) {
            self.b[self.k] = b'i';
        }
    }

    fn step2(&mut self) {
        if self.k < 1 {
            return;
        }
        let rules: &[(&[u8], &[u8])] = match self.b[self.k - 1] {
            b'a' => &[(b"ational", b"ate"), (b"tional", b"tion")],
            b'c' => &[(b"enci", b"ence"), (b"anci", b"ance")],
            b'e' => &[(b"izer", b"ize")],
            // Lucene/Porter's published C code uses "bli" -> "ble" (not "abli" -> "able")
            b'l' => &[
                (b"bli", b"ble"),
                (b"alli", b"al"),
                (b"entli", b"ent"),
                (b"eli", b"e"),
                (b"ousli", b"ous"),
            ],
            b'o' => &[(b"ization", b"ize"), (b"ation", b"ate"), (b"ator", b"ate")],
            b's' => &[
                (b"alism", b"al"),
                (b"iveness", b"ive"),
                (b"fulness", b"ful"),
                (b"ousness", b"ous"),
            ],
            b't' => &[(b"aliti", b"al"), (b"iviti", b"ive"), (b"biliti", b"ble")],
            b'g' => &[(b"logi", b"log")],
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
        let rules: &[(&[u8], &[u8])] = match self.b[self.k] {
            b'e' => &[(b"icate", b"ic"), (b"ative", b""), (b"alize", b"al")],
            b'i' => &[(b"iciti", b"ic")],
            b'l' => &[(b"ical", b"ic"), (b"ful", b"")],
            b's' => &[(b"ness", b"")],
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
        let sufs: &[&[u8]] = match self.b[self.k - 1] {
            b'a' => &[b"al"],
            b'c' => &[b"ance", b"ence"],
            b'e' => &[b"er"],
            b'i' => &[b"ic"],
            b'l' => &[b"able", b"ible"],
            b'n' => &[b"ant", b"ement", b"ment", b"ent"],
            b'o' => &[b"ion", b"ou"],
            b's' => &[b"ism"],
            b't' => &[b"ate", b"iti"],
            b'u' => &[b"ous"],
            b'v' => &[b"ive"],
            b'z' => &[b"ize"],
            _ => return,
        };
        for suf in sufs {
            if self.ends(suf) {
                if *suf == b"ion" {
                    // -ion only after s or t
                    if self.j == usize::MAX || !matches!(self.b[self.j], b's' | b't') {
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
        if self.b[self.k] == b'e' {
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
        if self.b[self.k] == b'l' && double_c(&self.b, self.k) && measure(&self.b, self.k) > 1 {
            self.k -= 1;
            self.b.truncate(self.k + 1);
        }
    }
}

/// Porter-stem a lowercase word. Non-ASCII-letter input is returned as is.
pub fn porter_stem(word: &str) -> String {
    if word.len() <= 2 || !word.bytes().all(|c| c.is_ascii_lowercase()) {
        return word.to_string();
    }
    let mut st = St {
        b: word.as_bytes().to_vec(),
        j: 0,
        k: word.len() - 1,
    };
    st.step1ab();
    if st.k > 0 {
        st.step1c();
        st.step2();
        st.step3();
        st.step4();
        st.step5();
    }
    String::from_utf8(st.b).unwrap()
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
        ];
        for (w, want) in cases {
            assert_eq!(porter_stem(w), want, "stem({w})");
        }
    }
}
