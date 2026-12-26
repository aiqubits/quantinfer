//! Hugging Face tokenizer metadata extraction.

use std::fs;
use std::io::Read;
use std::path::Path;

use serde_json::Value;

/// Preserve the original configuration bytes so its digest identifies the
/// exact official template input, independently of container serialization.
pub(crate) fn load_chat_config(path: &Path) -> Result<String, String> {
    let mut bytes = Vec::new();
    fs::File::open(path)
        .map_err(|e| format!("cannot open {}: {e}", path.display()))?
        .take(quantinfer_tokenizer::MAX_TOKENIZER_CONFIG_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    if bytes.len() > quantinfer_tokenizer::MAX_TOKENIZER_CONFIG_BYTES {
        return Err("tokenizer configuration exceeds its byte limit".into());
    }
    let config = String::from_utf8(bytes)
        .map_err(|e| format!("tokenizer configuration is not UTF-8: {e}"))?;
    quantinfer_tokenizer::HuggingFaceChatTemplate::from_config_json(&config)
        .map_err(|e| e.to_string())?;
    Ok(config)
}

pub(crate) struct TokenizerMetadata {
    pub(crate) sha256: String,
    pub(crate) pre: Option<&'static str>,
    pub(crate) tokens: Vec<String>,
    pub(crate) merges: Vec<String>,
    pub(crate) bos_token_id: Option<usize>,
    pub(crate) eos_token_id: Option<usize>,
    pub(crate) token_types: Vec<i32>,
    pub(crate) add_bos_token: bool,
    pub(crate) add_eos_token: bool,
}

pub(crate) fn load_tokenizer_metadata(
    tokenizer_path: &Path,
    config_json: &str,
) -> Result<TokenizerMetadata, String> {
    let config: Value = serde_json::from_str(config_json)
        .map_err(|error| format!("cannot parse model config for tokenizer ids: {error}"))?;
    let model_vocab_size = config
        .get("vocab_size")
        .and_then(Value::as_u64)
        .and_then(|size| usize::try_from(size).ok())
        .filter(|size| *size > 0)
        .ok_or_else(|| "model config is missing a positive vocab_size".to_owned())?;
    let tokenizer_json = fs::read_to_string(tokenizer_path)
        .map_err(|error| format!("cannot read {}: {error}", tokenizer_path.display()))?;
    let root: Value = serde_json::from_str(&tokenizer_json)
        .map_err(|error| format!("cannot parse {}: {error}", tokenizer_path.display()))?;
    let vocab = root
        .get("model")
        .and_then(|model| model.get("vocab"))
        .and_then(Value::as_object)
        .ok_or_else(|| "tokenizer.json is missing model.vocab".to_owned())?;
    let maximum_id = vocab
        .values()
        .filter_map(Value::as_u64)
        .max()
        .ok_or_else(|| "tokenizer.json model.vocab is empty".to_owned())?;
    let maximum_id = usize::try_from(maximum_id)
        .map_err(|_| "tokenizer vocabulary id overflows usize".to_owned())?;
    if maximum_id >= model_vocab_size {
        return Err(format!(
            "tokenizer vocabulary id {maximum_id} exceeds model vocabulary {model_vocab_size}"
        ));
    }
    let token_count = maximum_id
        .checked_add(1)
        .ok_or_else(|| "tokenizer vocabulary size overflows usize".to_owned())?;
    let mut tokens = vec![None; token_count];
    let mut token_types = vec![1; token_count];
    for (token, value) in vocab {
        let token_id = value
            .as_u64()
            .ok_or_else(|| format!("tokenizer id for {token:?} is not an integer"))?;
        let token_id = usize::try_from(token_id)
            .map_err(|_| format!("tokenizer id for {token:?} overflows usize"))?;
        if token_id >= tokens.len() {
            return Err(format!(
                "tokenizer vocabulary id {token_id} is out of range"
            ));
        }
        if let Some(existing) = &tokens[token_id] {
            if existing != token {
                return Err(format!(
                    "tokenizer vocabulary contains conflicting id {token_id}"
                ));
            }
            continue;
        }
        tokens[token_id] = Some(token.clone());
    }
    if let Some(added_tokens) = root.get("added_tokens").and_then(Value::as_array) {
        for added_token in added_tokens {
            let Some(token) = added_token.get("content").and_then(Value::as_str) else {
                continue;
            };
            let Some(token_id) = added_token.get("id").and_then(Value::as_u64) else {
                continue;
            };
            let token_id = usize::try_from(token_id)
                .map_err(|_| format!("added tokenizer id for {token:?} overflows usize"))?;
            if token_id >= model_vocab_size {
                return Err(format!(
                    "added tokenizer id {token_id} exceeds model vocabulary {model_vocab_size}"
                ));
            }
            if token_id >= tokens.len() {
                tokens.resize(token_id + 1, None);
                token_types.resize(token_id + 1, 1);
            }
            if let Some(existing) = &tokens[token_id] {
                if existing != token {
                    return Err(format!(
                        "tokenizer vocabulary contains conflicting id {token_id}"
                    ));
                }
            }
            if tokens[token_id].is_none() {
                tokens[token_id] = Some(token.to_owned());
            }
            token_types[token_id] =
                if added_token.get("special").and_then(Value::as_bool) == Some(true) {
                    3 // GGML control token
                } else {
                    4 // GGML user-defined token
                };
        }
    }
    let tokens: Vec<String> = tokens
        .into_iter()
        .enumerate()
        .map(|(token_id, token)| {
            token.ok_or_else(|| format!("tokenizer vocabulary is missing id {token_id}"))
        })
        .collect::<Result<_, _>>()?;
    let merges = root
        .get("model")
        .and_then(|model| model.get("merges"))
        .and_then(Value::as_array)
        .map(|merges| {
            merges
                .iter()
                .map(|merge| {
                    if let Some(merge) = merge.as_str() {
                        Ok(merge.to_owned())
                    } else if let Some(parts) = merge.as_array() {
                        if parts.len() != 2 {
                            return Err(
                                "tokenizer merge arrays must contain two strings".to_owned()
                            );
                        }
                        let left = parts[0].as_str().ok_or_else(|| {
                            "tokenizer merge left side is not a string".to_owned()
                        })?;
                        let right = parts[1].as_str().ok_or_else(|| {
                            "tokenizer merge right side is not a string".to_owned()
                        })?;
                        Ok(format!("{left} {right}"))
                    } else {
                        Err("tokenizer merge must be a string or two-item array".to_owned())
                    }
                })
                .collect::<Result<Vec<_>, _>>()
        })
        .transpose()?
        .unwrap_or_default();
    let bos_token_id = token_id_from_value(config.get("bos_token_id"));
    let eos_token_id = token_id_from_value(config.get("eos_token_id"));
    let template = root["post_processor"]["single"].as_array();
    let matches_special = |entry: Option<&Value>, token: Option<usize>| {
        let Some(text) = token.and_then(|id| tokens.get(id)) else {
            return false;
        };
        entry.and_then(|entry| entry["SpecialToken"]["id"].as_str()) == Some(text.as_str())
    };
    let add_bos_token = matches_special(template.and_then(|items| items.first()), bos_token_id);
    let add_eos_token = matches_special(template.and_then(|items| items.last()), eos_token_id);
    let pre = &root["pre_tokenizer"];
    let smollm = pre["type"] == "Sequence"
        && matches!(pre["pretokenizers"].as_array().map(Vec::as_slice),
            Some([digits, bytes])
                if digits["type"] == "Digits" && digits["individual_digits"] == true
                && bytes["type"] == "ByteLevel" && bytes["add_prefix_space"] == false
                && bytes["use_regex"] == true);
    Ok(TokenizerMetadata {
        sha256: quantinfer_format::sha256_hex(tokenizer_json.as_bytes()),
        pre: smollm.then_some("smollm"),
        tokens,
        merges,
        bos_token_id,
        eos_token_id,
        token_types,
        add_bos_token,
        add_eos_token,
    })
}

fn token_id_from_value(value: Option<&Value>) -> Option<usize> {
    value.and_then(|value| {
        value
            .as_u64()
            .or_else(|| value.as_array()?.first()?.as_u64())
            .and_then(|id| usize::try_from(id).ok())
    })
}

pub(crate) fn generation_eos(json: &str, vocab_size: usize) -> Result<Vec<usize>, String> {
    let doc: Value = serde_json::from_str(json).map_err(|e| e.to_string())?;
    if !doc.is_object() {
        return Err("generation configuration must be an object".into());
    }
    let Some(raw) = doc.get("eos_token_id").filter(|v| !v.is_null()) else {
        return Ok(vec![]);
    };
    let values = raw
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or(std::slice::from_ref(raw));
    if values.is_empty() {
        return Err("empty EOS list".into());
    }
    let mut ids = Vec::new();
    for value in values {
        let id = value
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n < vocab_size)
            .ok_or("invalid EOS ID for model vocabulary")?;
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    Ok(ids)
}
