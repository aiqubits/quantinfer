//! Tokenizer and prompt-template boundaries.

#![forbid(unsafe_code)]

mod bpe;
mod byte;
mod chat_template;
mod qwen_chat;
mod types;

pub use bpe::GgufBpeTokenizer;
pub use byte::ByteTokenizer;
pub use chat_template::HuggingFaceChatTemplate;
pub use qwen_chat::Qwen3ChatTemplate;
pub use types::{
    ChatMessage, ChatTemplate, ChatTemplateOptions, Result, ThinkingMode, Tokenizer, TokenizerError,
};

/// Exact UTF-8 tokenizer configuration and its SHA-256, preserved across containers.
pub const TOKENIZER_CONFIG_METADATA_KEY: &str = "quantinfer.tokenizer.config_json";
pub const TOKENIZER_CONFIG_SHA256_KEY: &str = "quantinfer.tokenizer.config_sha256";
pub const MAX_TOKENIZER_CONFIG_BYTES: usize = 16 * 1024 * 1024;

#[cfg(test)]
mod tests;
