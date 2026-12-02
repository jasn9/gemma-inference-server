//! Gemma-compatible tokenizer matching Python's `TinyGemmaTokenizer` and Gemma turn template.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Deserialize)]
struct TokenizerFile {
    vocab: Vec<String>,
}

const SPECIALS: [&str; 6] = [
    "<pad>",
    "<bos>",
    "<eos>",
    "<unk>",
    "<start_of_turn>",
    "<end_of_turn>",
];

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'\'' || b == b'-'
}

/// Deterministic scanner matching Python's regex:
/// `<pad>|<bos>|<eos>|<unk>|<start_of_turn>|<end_of_turn>|\n| ?[A-Za-z0-9_'-]+| ?[^\sA-Za-z0-9_'-]`
fn scan_pieces(text: &str) -> Vec<&str> {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut i = 0;
    let mut pieces = Vec::new();

    while i < n {
        // 1. Check special tags
        let mut matched_special = false;
        for &tag in &SPECIALS {
            if text[i..].starts_with(tag) {
                pieces.push(&text[i..i + tag.len()]);
                i += tag.len();
                matched_special = true;
                break;
            }
        }
        if matched_special {
            continue;
        }

        // 2. Newline
        if bytes[i] == b'\n' {
            pieces.push(&text[i..i + 1]);
            i += 1;
            continue;
        }

        // 3. Optional leading single space followed by word or single non-ws punctuation
        if bytes[i] == b' ' {
            if i + 1 < n && is_word_byte(bytes[i + 1]) {
                let start = i;
                i += 2;
                while i < n && is_word_byte(bytes[i]) {
                    i += 1;
                }
                pieces.push(&text[start..i]);
                continue;
            }
            if i + 1 < n && !bytes[i + 1].is_ascii_whitespace() && !is_word_byte(bytes[i + 1]) {
                // Make sure we don't consume a space before a special tag?
                // Python's regex ` ?[^\sA-Za-z0-9_'-]` WILL consume ` <` if not matched earlier,
                // matching `<` as non-word only if preceded by space; same exact semantics.
                let start = i;
                let ch_len = text[i + 1..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
                i += 1 + ch_len;
                pieces.push(&text[start..i]);
                continue;
            }
            // Bare whitespace not followed by non-whitespace is skipped by regex
            i += 1;
            continue;
        }

        // Skip other ASCII whitespace (e.g. \r, \t)
        if bytes[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }

        // 4. Word without leading space
        if is_word_byte(bytes[i]) {
            let start = i;
            i += 1;
            while i < n && is_word_byte(bytes[i]) {
                i += 1;
            }
            pieces.push(&text[start..i]);
            continue;
        }

        // 5. Single non-whitespace punctuation / UTF-8 char
        let ch_len = text[i..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
        pieces.push(&text[i..i + ch_len]);
        i += ch_len;
    }

    pieces
}

#[derive(Clone)]
pub struct TinyGemmaTokenizer {
    id_to_token: Vec<String>,
    token_to_id: HashMap<String, usize>,
    pub pad_token_id: usize,
    pub bos_token_id: usize,
    pub eos_token_id: usize,
    pub unk_token_id: usize,
    pub start_of_turn_id: usize,
    pub end_of_turn_id: usize,
}

impl TinyGemmaTokenizer {
    pub fn from_vocab(vocab: Vec<String>) -> Self {
        let mut token_to_id = HashMap::with_capacity(vocab.len());
        for (i, tok) in vocab.iter().enumerate() {
            token_to_id.insert(tok.clone(), i);
        }
        let get = |s: &str, fb: usize| *token_to_id.get(s).unwrap_or(&fb);
        let pad_token_id = get("<pad>", 0);
        let bos_token_id = get("<bos>", 1);
        let eos_token_id = get("<eos>", 2);
        let unk_token_id = get("<unk>", 3);
        let start_of_turn_id = get("<start_of_turn>", 4);
        let end_of_turn_id = get("<end_of_turn>", 5);

        Self {
            id_to_token: vocab,
            token_to_id,
            pad_token_id,
            bos_token_id,
            eos_token_id,
            unk_token_id,
            start_of_turn_id,
            end_of_turn_id,
        }
    }

    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let raw = fs::read_to_string(path.as_ref())
            .map_err(|e| format!("Failed to read tokenizer {:?}: {e}", path.as_ref()))?;
        let parsed: TokenizerFile =
            serde_json::from_str(&raw).map_err(|e| format!("Invalid tokenizer.json: {e}"))?;
        Ok(Self::from_vocab(parsed.vocab))
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    pub fn is_stop_token(&self, token_id: usize) -> bool {
        token_id == self.eos_token_id || token_id == self.end_of_turn_id
    }

    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<usize> {
        let mut ids = Vec::new();
        if add_bos {
            ids.push(self.bos_token_id);
        }
        for piece in scan_pieces(text) {
            if let Some(&id) = self.token_to_id.get(piece) {
                ids.push(id);
            } else if let Some(&id) = self.token_to_id.get(&piece.to_lowercase()) {
                ids.push(id);
            } else {
                let stripped = piece.trim_start_matches(' ');
                if let Some(&id) = self.token_to_id.get(stripped) {
                    ids.push(id);
                } else if let Some(&id) = self.token_to_id.get(&stripped.to_lowercase()) {
                    ids.push(id);
                } else {
                    ids.push(self.unk_token_id);
                }
            }
        }
        ids
    }

    pub fn decode_token(&self, token_id: usize) -> String {
        if let Some(tok) = self.id_to_token.get(token_id) {
            if matches!(
                tok.as_str(),
                "<pad>" | "<bos>" | "<eos>" | "<unk>" | "<start_of_turn>" | "<end_of_turn>"
            ) {
                return String::new();
            }
            return tok.clone();
        }
        String::new()
    }

    pub fn token_label(&self, token_id: usize) -> String {
        self.id_to_token
            .get(token_id)
            .cloned()
            .unwrap_or_else(|| format!("<id:{token_id}>"))
    }

    pub fn decode(&self, token_ids: &[usize]) -> String {
        let mut out = String::new();
        for &tid in token_ids {
            out.push_str(&self.decode_token(tid));
        }
        out
    }

    pub fn apply_chat_template(&self, messages: &[ChatMessage]) -> String {
        let mut out = String::new();
        let mut system_prefix = String::new();
        for msg in messages {
            let mut content = msg.content.trim().to_string();
            if msg.role == "system" {
                system_prefix = if content.is_empty() {
                    String::new()
                } else {
                    format!("{content}\n")
                };
                continue;
            }
            let gemma_role = if msg.role == "assistant" {
                "model"
            } else {
                "user"
            };
            if gemma_role == "user" && !system_prefix.is_empty() {
                content = format!("{system_prefix}{content}");
                system_prefix.clear();
            }
            out.push_str(&format!(
                "<start_of_turn>{gemma_role}\n{content}<end_of_turn>\n"
            ));
        }
        out.push_str("<start_of_turn>model\n");
        out
    }
}
