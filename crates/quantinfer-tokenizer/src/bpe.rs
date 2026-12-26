//! GGUF byte-level BPE tokenizer.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::sync::LazyLock;
use unicode_normalization_alignments::{is_nfc, UnicodeNormalization};

use super::{Result, Tokenizer, TokenizerError};

/// Byte-level BPE tokenizer assembled from the tokenizer arrays stored in GGUF.
#[derive(Debug, Clone)]
pub struct GgufBpeTokenizer {
    tokens: Vec<String>,
    merge_ranks: HashMap<(usize, usize), (usize, usize)>,
    byte_ids: [Option<usize>; 256],
    byte_decoder: HashMap<char, u8>,
    special_tokens: Vec<(String, usize)>,
    bos_token_id: Option<usize>,
    eos_token_id: Option<usize>,
    pre_tokenizer: GgufPreTokenizer,
    skipped: HashSet<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GgufPreTokenizer {
    ByteLevel,
    SmolLm,
    Qwen,
}

impl GgufBpeTokenizer {
    pub fn new(
        tokens: Vec<String>,
        merges: &[String],
        bos_token_id: Option<usize>,
        eos_token_id: Option<usize>,
    ) -> Result<Self> {
        Self::new_with_pre(tokens, merges, bos_token_id, eos_token_id, None)
    }

    /// Build a GGUF BPE tokenizer while honoring the converter's pre-tokenizer
    /// declaration. The current runtime implements the GPT-2 byte-level family.
    pub fn new_with_pre(
        tokens: Vec<String>,
        merges: &[String],
        bos_token_id: Option<usize>,
        eos_token_id: Option<usize>,
        pre_tokenizer: Option<&str>,
    ) -> Result<Self> {
        let pre_tokenizer = match pre_tokenizer.unwrap_or("default") {
            "default" | "gpt2" => GgufPreTokenizer::ByteLevel,
            "smollm" => GgufPreTokenizer::SmolLm,
            "qwen2" | "qwen2new" => GgufPreTokenizer::Qwen,
            value => {
                return Err(TokenizerError::InvalidInput(format!(
                    "unsupported GGUF pre-tokenizer {value:?}"
                )))
            }
        };
        if tokens.is_empty() {
            return Err(TokenizerError::InvalidInput(
                "GGUF tokenizer vocabulary cannot be empty".to_owned(),
            ));
        }
        for token_id in [bos_token_id, eos_token_id].into_iter().flatten() {
            if token_id >= tokens.len() {
                return Err(TokenizerError::InvalidInput(format!(
                    "GGUF tokenizer special token id {token_id} is outside the vocabulary"
                )));
            }
        }

        let mut token_ids = HashMap::with_capacity(tokens.len());
        for (token_id, token) in tokens.iter().enumerate() {
            token_ids.entry(token.as_str()).or_insert(token_id);
        }

        let mut merge_ranks = HashMap::with_capacity(merges.len());
        for (rank, merge) in merges.iter().enumerate() {
            let mut parts = merge.split_whitespace();
            let Some(left) = parts.next() else {
                return Err(TokenizerError::InvalidInput(format!(
                    "invalid empty BPE merge at rank {rank}"
                )));
            };
            let Some(right) = parts.next() else {
                return Err(TokenizerError::InvalidInput(format!(
                    "BPE merge at rank {rank} must contain two tokens"
                )));
            };
            if parts.next().is_some() {
                return Err(TokenizerError::InvalidInput(format!(
                    "BPE merge at rank {rank} contains more than two tokens"
                )));
            }
            let id = |piece: &str| {
                token_ids.get(piece).copied().ok_or_else(|| {
                    TokenizerError::InvalidInput(format!(
                        "BPE merge at rank {rank} references missing token {piece:?}"
                    ))
                })
            };
            let merged = id(&format!("{left}{right}"))?;
            merge_ranks
                .entry((id(left)?, id(right)?))
                .or_insert((rank, merged));
        }

        let byte_encoder = byte_encoder();
        let byte_ids =
            byte_encoder.map(|c| token_ids.get(c.encode_utf8(&mut [0; 4]) as &str).copied());
        let byte_decoder = byte_encoder
            .iter()
            .enumerate()
            .map(|(byte, character)| (*character, byte as u8))
            .collect();
        let skipped = tokens
            .iter()
            .enumerate()
            .filter(|(_, token)| is_decode_skipped_token(token))
            .map(|(id, _)| id)
            .collect();
        let mut special_tokens: Vec<_> = tokens
            .iter()
            .enumerate()
            .filter(|(token_id, token)| {
                !token.is_empty()
                    && !is_reserved(token)
                    && (is_special_token(token)
                        || Some(*token_id) == bos_token_id
                        || Some(*token_id) == eos_token_id)
            })
            .map(|(token_id, token)| (token.to_string(), token_id))
            .collect();
        special_tokens.sort_by_key(|left| std::cmp::Reverse(left.0.len()));

        Ok(Self {
            tokens,
            merge_ranks,
            byte_ids,
            byte_decoder,
            special_tokens,
            bos_token_id,
            eos_token_id,
            pre_tokenizer,
            skipped,
        })
    }

    /// GGML control tokens are skipped, user-defined tokens are literal,
    /// and padding rows are never matched as strings.
    pub fn with_token_types(mut self, types: &[i32]) -> Result<Self> {
        if types.len() != self.tokens.len() {
            return Err(TokenizerError::InvalidInput(
                "token types must match vocabulary".into(),
            ));
        }
        self.special_tokens.clear();
        self.skipped.clear();
        for (id, (&kind, token)) in types.iter().zip(&self.tokens).enumerate() {
            if matches!(kind, 3 | 5) {
                self.skipped.insert(id);
            }
            if !token.is_empty()
                && kind != 5
                && (matches!(kind, 3 | 4)
                    || Some(id) == self.bos_token_id
                    || Some(id) == self.eos_token_id)
            {
                self.special_tokens.push((token.clone(), id));
            }
        }
        self.special_tokens
            .sort_by_key(|(text, _)| std::cmp::Reverse(text.len()));
        Ok(self)
    }

    fn encode_segment(&self, text: &str) -> Result<Vec<usize>> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let mut encoded = Vec::new();
        let normalized;
        let text = if self.pre_tokenizer == GgufPreTokenizer::Qwen && !is_nfc(text) {
            normalized = text.nfc().map(|(ch, _)| ch).collect::<String>();
            &normalized
        } else {
            text
        };
        let segments = byte_level_segments(text, self.pre_tokenizer)?;
        for segment in segments {
            encoded.extend(self.encode_piece(segment)?);
        }
        Ok(encoded)
    }

    fn encode_piece(&self, text: &str) -> Result<Vec<usize>> {
        // A linked sequence of byte positions keeps the original left-to-right
        // tie break. Each successful merge changes at most two adjacent pairs.
        // Rechecking the rank invalidates obsolete entries in the priority queue.
        struct Symbol {
            id: usize,
            prev: Option<usize>,
            next: usize,
        }
        let mut symbols = text
            .bytes()
            .enumerate()
            .map(|(index, byte)| {
                let id = self.byte_ids[byte as usize].ok_or_else(|| {
                    TokenizerError::InvalidInput(format!(
                        "GGUF tokenizer vocabulary cannot encode byte {byte}"
                    ))
                })?;
                Ok(Symbol {
                    id,
                    prev: index.checked_sub(1),
                    next: index + 1,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let candidate = |symbols: &[Symbol], index: usize| {
            let left = symbols.get(index)?;
            let right = symbols.get(left.next)?;
            let (rank, id) = self.merge_ranks.get(&(left.id, right.id))?;
            Some(Reverse((*rank, index, *id)))
        };
        let mut queue: BinaryHeap<_> = (0..symbols.len())
            .filter_map(|i| candidate(&symbols, i))
            .collect();
        while let Some(entry @ Reverse((_, index, id))) = queue.pop() {
            if candidate(&symbols, index) != Some(entry) {
                continue;
            }
            let right = symbols[index].next;
            let next = symbols[right].next;
            symbols[right].next = usize::MAX;
            symbols[index].id = id;
            symbols[index].next = next;
            if let Some(after) = symbols.get_mut(next) {
                after.prev = Some(index);
            }
            for i in [symbols[index].prev, Some(index)].into_iter().flatten() {
                if let Some(pair) = candidate(&symbols, i) {
                    queue.push(pair);
                }
            }
        }
        Ok(symbols
            .into_iter()
            .filter(|s| s.next != usize::MAX)
            .map(|s| s.id)
            .collect())
    }
}

// Rust regex lacks negative lookahead. Reproduce \s+(?!\S) by leaving
// the last scalar of a nonterminal whitespace run for the next match.
fn byte_level_segments(text: &str, pre: GgufPreTokenizer) -> Result<Vec<&str>> {
    static QWEN: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(
        r"\A(?:(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+)"
    ).expect("static byte-level expression")
    });
    static GPT2: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r"\A(?:'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+)")
            .expect("static GPT-2 expression")
    });
    // SmolLM applies Digits(individual_digits=true) before ByteLevel. A
    // number is a segment of its own, so whitespace before it is terminal.
    static SMOLLM: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r"\A(?:'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+|\s+)")
            .expect("static SmolLM expression")
    });
    let split = match pre {
        GgufPreTokenizer::Qwen => &QWEN,
        GgufPreTokenizer::ByteLevel => &GPT2,
        GgufPreTokenizer::SmolLm => &SMOLLM,
    };
    let mut rest = text;
    let mut segments = Vec::new();
    while !rest.is_empty() {
        let mut segment = split
            .find(rest)
            .ok_or_else(|| TokenizerError::InvalidInput("pre-tokenizer could not advance".into()))?
            .as_str();
        if segment.len() < rest.len()
            && (pre != GgufPreTokenizer::Qwen || !segment.contains(['\r', '\n']))
            && segment.chars().all(char::is_whitespace)
            && !(pre == GgufPreTokenizer::SmolLm
                && rest[segment.len()..].starts_with(char::is_numeric))
        {
            if let Some((offset, _)) = segment.char_indices().next_back() {
                if offset != 0 {
                    segment = &segment[..offset];
                }
            }
        }
        if segment.is_empty() {
            return Err(TokenizerError::InvalidInput("empty BPE segment".into()));
        }
        segments.push(segment);
        rest = &rest[segment.len()..];
    }
    Ok(segments)
}

impl Tokenizer for GgufBpeTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<usize>> {
        let mut output = Vec::new();
        let mut segment_start = 0;
        let mut cursor = 0;
        while cursor < text.len() {
            let rest = &text[cursor..];
            let special = self
                .special_tokens
                .iter()
                .find(|(token, _)| rest.starts_with(token));
            if let Some((token, token_id)) = special {
                output.extend(self.encode_segment(&text[segment_start..cursor])?);
                output.push(*token_id);
                cursor += token.len();
                segment_start = cursor;
            } else {
                cursor += rest
                    .chars()
                    .next()
                    .expect("cursor is below text length")
                    .len_utf8();
            }
        }
        output.extend(self.encode_segment(&text[segment_start..])?);
        Ok(output)
    }

    fn decode(&self, token_ids: &[usize]) -> Result<String> {
        String::from_utf8(self.decoded_bytes(token_ids)?)
            .map_err(|_| TokenizerError::InvalidInput("decoded tokens are not UTF-8".to_owned()))
    }

    fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    fn eos_token_id(&self) -> Option<usize> {
        self.eos_token_id
    }
}

impl GgufBpeTokenizer {
    /// Generated byte pieces may end in the middle of a Unicode scalar.
    /// Unknown token IDs still fail. Keep decode() strict for validation.
    pub fn decode_generated(&self, token_ids: &[usize]) -> Result<String> {
        Ok(String::from_utf8_lossy(&self.decoded_bytes(token_ids)?).into_owned())
    }
    fn decoded_bytes(&self, token_ids: &[usize]) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        for token_id in token_ids {
            let token = self
                .tokens
                .get(*token_id)
                .ok_or(TokenizerError::UnknownToken(*token_id))?;
            if Some(*token_id) == self.bos_token_id
                || Some(*token_id) == self.eos_token_id
                || self.skipped.contains(token_id)
            {
                continue;
            }
            for character in token.chars() {
                if let Some(byte) = self.byte_decoder.get(&character) {
                    bytes.push(*byte);
                } else {
                    let mut encoded = [0_u8; 4];
                    bytes.extend_from_slice(character.encode_utf8(&mut encoded).as_bytes());
                }
            }
        }
        Ok(bytes)
    }
}

fn is_reserved(token: &str) -> bool {
    token
        .strip_prefix("<|reserved_")
        .and_then(|s| s.strip_suffix("|>"))
        .is_some_and(|n| n.parse::<usize>().is_ok())
}

fn is_special_token(token: &str) -> bool {
    (token.starts_with("<|") && token.ends_with("|>"))
        || matches!(
            token,
            "<think>"
                | "</think>"
                | "<tool_call>"
                | "</tool_call>"
                | "<tool_response>"
                | "</tool_response>"
        )
}

fn is_decode_skipped_token(token: &str) -> bool {
    token.starts_with("<|")
        && token.ends_with("|>")
        && !matches!(
            token,
            "<|fim_prefix|>"
                | "<|fim_middle|>"
                | "<|fim_suffix|>"
                | "<|fim_pad|>"
                | "<|repo_name|>"
                | "<|file_sep|>"
        )
}

fn byte_encoder() -> [char; 256] {
    let mut bytes = Vec::new();
    bytes.extend(33_u8..=126);
    bytes.extend(161_u8..=172);
    bytes.extend(174_u8..=255);
    let mut codepoints: Vec<u32> = bytes.iter().map(|byte| u32::from(*byte)).collect();
    let mut next_codepoint = 0_u32;
    for byte in 0_u8..=255 {
        if !bytes.contains(&byte) {
            bytes.push(byte);
            codepoints.push(256 + next_codepoint);
            next_codepoint += 1;
        }
    }
    let mut encoder = ['\0'; 256];
    for (byte, codepoint) in bytes.into_iter().zip(codepoints) {
        encoder[byte as usize] = char::from_u32(codepoint).expect("byte encoder codepoint");
    }
    encoder
}

#[cfg(test)]
mod regression {
    use super::*;
    #[test]
    fn unicode_split_is_total_and_preserves_boundaries() {
        for space in char::from_u32(0).into_iter().chain(
            (1..=0x10ffff)
                .filter_map(char::from_u32)
                .filter(|c| c.is_whitespace()),
        ) {
            for suffix in ["\n", "\r\n", "   x", " !", "\t  \n\n  1", ""] {
                let s = format!("{space}{suffix}");
                for pre in [
                    GgufPreTokenizer::Qwen,
                    GgufPreTokenizer::SmolLm,
                    GgufPreTokenizer::ByteLevel,
                ] {
                    let segments = byte_level_segments(&s, pre).unwrap();
                    assert!(segments.iter().all(|s| !s.is_empty()));
                    assert_eq!(segments.concat(), s);
                }
            }
        }
        assert_eq!(
            byte_level_segments("    return x", GgufPreTokenizer::Qwen).unwrap(),
            ["   ", " return", " x"]
        );
        assert_eq!(
            byte_level_segments("北京  上海", GgufPreTokenizer::Qwen).unwrap(),
            ["北京", " ", " 上海"]
        );
        let mut seed = 17_u32;
        for _ in 0..100 {
            let text: String = (0..128)
                .filter_map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    char::from_u32(seed % 0x110000)
                })
                .collect();
            assert_eq!(
                byte_level_segments(&text, GgufPreTokenizer::Qwen)
                    .unwrap()
                    .concat(),
                text
            );
        }
    }

    #[test]
    fn smollm_isolates_digits_before_the_gpt2_whitespace_split() {
        let text = "code.\n\nvalues  42!";
        assert_eq!(
            byte_level_segments(text, GgufPreTokenizer::SmolLm).unwrap(),
            ["code", ".", "\n", "\n", "values", "  ", "4", "2", "!"]
        );
        assert_eq!(
            byte_level_segments(text, GgufPreTokenizer::ByteLevel).unwrap(),
            ["code", ".", "\n", "\n", "values", " ", " 42", "!"]
        );
        assert_eq!(
            byte_level_segments(text, GgufPreTokenizer::Qwen).unwrap(),
            ["code", ".\n\n", "values", " ", " ", "4", "2", "!"]
        );
    }

    #[test]
    fn repeated_merges_keep_leftmost_order_and_handle_long_runs() {
        let tokenizer = GgufBpeTokenizer::new(
            vec!["a".into(), "aa".into(), "aaaa".into()],
            &["a a".into(), "aa aa".into()],
            None,
            None,
        )
        .unwrap();
        assert_eq!(tokenizer.encode("aaaaaaa").unwrap(), [2, 1, 0]);
        assert_eq!(
            tokenizer.encode(&"a".repeat(65536)).unwrap(),
            vec![2; 16384]
        );
        assert!(GgufBpeTokenizer::new(vec!["a".into()], &["a a".into()], None, None).is_err());
    }

    #[test]
    fn generation_decodes_byte_prefixes_and_uses_control_flags() {
        let mut tokens: Vec<String> = byte_encoder().iter().map(char::to_string).collect();
        tokens.extend([
            "<|fim_prefix|>".to_string(),
            "<|some_control|>".into(),
            "<|reserved_258|>".into(),
        ]);
        let mut types = vec![1; 256];
        types.extend([4, 3, 5]);
        let bpe = GgufBpeTokenizer::new_with_pre(tokens, &[], None, None, Some("qwen2"))
            .unwrap()
            .with_token_types(&types)
            .unwrap();
        assert_eq!(
            bpe.encode("Cafe\u{301}").unwrap(),
            bpe.encode("Café").unwrap()
        );
        assert_eq!(bpe.decode(&[256, 257, 258]).unwrap(), "<|fim_prefix|>");
        assert_ne!(bpe.encode("<|reserved_258|>").unwrap(), [258]);
        for s in ["龘", "🦀", "Hi你好"] {
            let ids = bpe.encode(s).unwrap();
            for end in 0..=ids.len() {
                assert_eq!(
                    bpe.decode_generated(&ids[..end]).unwrap(),
                    String::from_utf8_lossy(&s.as_bytes()[..end])
                );
            }
        }
        assert!(bpe.decode(&[0xe9]).is_err());
        assert!(bpe.decode_generated(&[999]).is_err());
    }
}
