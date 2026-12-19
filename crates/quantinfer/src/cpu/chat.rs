//! Model-bound official templates for native QIF and compatible GGUF artifacts.
use quantinfer_format::{sha256_hex, GgufReader, GgufValue};
use quantinfer_runtime::{Result, RuntimeError};
use quantinfer_tokenizer::{
    HuggingFaceChatTemplate, MAX_TOKENIZER_CONFIG_BYTES, TOKENIZER_CONFIG_METADATA_KEY,
    TOKENIZER_CONFIG_SHA256_KEY,
};

pub fn load_chat_template(reader: &GgufReader) -> Result<Option<HuggingFaceChatTemplate>> {
    let invalid = |message: &str| RuntimeError::InvalidInput(message.into());
    if let Some(value) = reader.metadata_value(TOKENIZER_CONFIG_METADATA_KEY)? {
        let GgufValue::String(config) = value else {
            return Err(invalid("tokenizer configuration metadata must be a string"));
        };
        if config.len() > MAX_TOKENIZER_CONFIG_BYTES {
            return Err(invalid("tokenizer configuration exceeds its byte limit"));
        }
        let Some(GgufValue::String(expected)) =
            reader.metadata_value(TOKENIZER_CONFIG_SHA256_KEY)?
        else {
            return Err(invalid(
                "tokenizer configuration requires its SHA-256 metadata",
            ));
        };
        if !expected.eq_ignore_ascii_case(&sha256_hex(config.as_bytes())) {
            return Err(invalid("tokenizer configuration SHA-256 mismatch"));
        }
        return HuggingFaceChatTemplate::from_config_json(config)
            .map(Some)
            .map_err(|error| invalid(&error.to_string()));
    }
    if reader
        .metadata_value(TOKENIZER_CONFIG_SHA256_KEY)?
        .is_some()
    {
        return Err(invalid(
            "tokenizer configuration checksum has no configuration",
        ));
    }
    let Some(value) = reader.metadata_value("tokenizer.chat_template")? else {
        return Ok(None);
    };
    let GgufValue::String(source) = value else {
        return Err(invalid("tokenizer.chat_template must be a string"));
    };
    let token = |name: &str| -> Result<String> {
        let index = match reader.metadata_value(name)? {
            None => return Ok(String::new()),
            Some(GgufValue::U32(index)) => *index as usize,
            Some(GgufValue::U64(index)) => {
                usize::try_from(*index).map_err(|_| invalid("special token ID overflows usize"))?
            }
            Some(_) => return Err(invalid("special token ID must be an unsigned integer")),
        };
        let Some(GgufValue::Array(tokens)) = reader.metadata_value("tokenizer.ggml.tokens")? else {
            return Err(invalid("special token ID requires a tokenizer vocabulary"));
        };
        match tokens.get(index) {
            Some(GgufValue::String(token)) => Ok(token.clone()),
            _ => Err(invalid(
                "special token ID is outside the tokenizer vocabulary",
            )),
        }
    };
    HuggingFaceChatTemplate::from_template(
        source,
        &token("tokenizer.ggml.bos_token_id")?,
        &token("tokenizer.ggml.eos_token_id")?,
    )
    .map(Some)
    .map_err(|error| invalid(&error.to_string()))
}
