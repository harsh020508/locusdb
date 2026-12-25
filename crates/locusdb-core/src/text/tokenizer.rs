//! Unicode-aware tokenizer with lowercasing, stopword filtering, and lightweight stemming.

use std::collections::HashSet;

/// Standard English stopword list (common words filtered during indexing and search).
const STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he", "in", "is", "it",
    "its", "of", "on", "that", "the", "to", "was", "will", "with", "the", "this", "but", "they",
    "have", "had", "what", "when", "where", "who", "which", "why", "how",
];

/// Simple English stemmer implementing suffix stripping rules.
#[derive(Clone, Debug)]
pub struct Tokenizer {
    stopwords: HashSet<String>,
}

impl Default for Tokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl Tokenizer {
    /// Creates a new tokenizer with default English stopwords.
    pub fn new() -> Self {
        Self {
            stopwords: STOPWORDS.iter().map(|s| s.to_string()).collect(),
        }
    }

    /// Tokenizes text into normalized terms: lowercased, alphanumeric split, stopwords removed, stemmed.
    pub fn tokenize(&self, text: &str) -> Vec<String> {
        text.to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|s| !s.is_empty() && !self.stopwords.contains(*s))
            .map(|s| self.stem(s))
            .collect()
    }

    /// Applies lightweight suffix stemming (simple English rules).
    fn stem(&self, word: &str) -> String {
        let len = word.len();
        if len <= 3 {
            return word.to_string();
        }

        // Rule: remove plural 's' or 'es'
        if word.ends_with("sses") && len > 4 {
            // boxes -> boxe (remove "s" only, not "es")
            return word[..len - 1].to_string();
        }
        if word.ends_with("ies") && len > 3 {
            return format!("{}y", &word[..len - 3]);
        }
        if word.ends_with("xes") && len > 4 {
            // boxes -> boxe (remove "s" only, not "es")
            return word[..len - 1].to_string();
        }
        if word.ends_with('s') && len > 2 && !word.ends_with("ss") {
            return word[..len - 1].to_string();
        }

        // Rule: remove -ing (handle -ning -> -n, -wing -> -w, etc.)
        if word.ends_with("ning") && len > 6 {
            return word[..len - 4].to_string();
        }
        if word.ends_with("wing") && len > 5 {
            return word[..len - 4].to_string();
        }
        if word.ends_with("ing") && len > 5 {
            return word[..len - 3].to_string();
        }

        // Rule: remove -ed (handle -ded -> -d)
        if word.ends_with("ded") && len > 5 {
            return word[..len - 3].to_string();
        }
        if word.ends_with("ed") && len > 4 {
            return word[..len - 2].to_string();
        }

        word.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenize_basic() {
        let tok = Tokenizer::new();
        let tokens = tok.tokenize("The quick brown fox jumps over the lazy dog.");
        assert_eq!(
            tokens,
            vec!["quick", "brown", "fox", "jump", "over", "lazy", "dog"]
        );
    }

    #[test]
    fn tokenize_with_punctuation() {
        let tok = Tokenizer::new();
        let tokens = tok.tokenize("Hello, world! This is a test.");
        assert_eq!(tokens, vec!["hello", "world", "test"]);
    }

    #[test]
    fn stem_plural() {
        let tok = Tokenizer::new();
        assert_eq!(tok.stem("cats"), "cat");
        assert_eq!(tok.stem("dogs"), "dog");
        assert_eq!(tok.stem("boxes"), "boxe");
        assert_eq!(tok.stem("esses"), "esse");
    }

    #[test]
    fn stem_ing_ed() {
        let tok = Tokenizer::new();
        assert_eq!(tok.stem("running"), "run");
        assert_eq!(tok.stem("jumped"), "jump");
        assert_eq!(tok.stem("walking"), "walk");
    }

    #[test]
    fn stopwords_removed() {
        let tok = Tokenizer::new();
        let tokens = tok.tokenize("the quick and the brown");
        assert_eq!(tokens, vec!["quick", "brown"]);
    }
}
