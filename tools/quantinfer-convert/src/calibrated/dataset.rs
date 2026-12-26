//! Immutable, bounded JSONL calibration input for offline model workflows.

use std::{fs::File, io::Read, path::Path};

use quantinfer_format::sha256_hex;

pub(super) struct PromptDataset {
    pub entries: Vec<PromptEntry>,
    pub sha256: String,
}

pub(super) enum PromptEntry {
    Text(String),
    Tokens(Vec<usize>),
}

/// Hash the actual numeric rows, using the independent Python reference JSONL encoding.
pub(super) fn tokens_sha256(rows: &[Vec<usize>]) -> Result<String, String> {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    for tokens in rows {
        hash.update(b"{\"tokens\":");
        hash.update(serde_json::to_vec(tokens).map_err(|e| e.to_string())?);
        hash.update(b"}\n");
    }
    Ok(super::validation::hex(hash))
}

pub(super) fn read_dataset(path: &Path, maximum_bytes: usize) -> Result<PromptDataset, String> {
    let limit = maximum_bytes
        .checked_add(1)
        .ok_or("dataset size limit overflows")?;
    let mut bytes = Vec::new();
    File::open(path)
        .map_err(|error| format!("cannot open {}: {error}", path.display()))?
        .take(limit as u64)
        .read_to_end(&mut bytes)
        .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    if bytes.len() > maximum_bytes {
        return Err(format!(
            "{} exceeds the dataset byte budget",
            path.display()
        ));
    }
    let text =
        std::str::from_utf8(&bytes).map_err(|error| format!("dataset is not UTF-8: {error}"))?;
    let mut entries = Vec::new();
    for (index, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let value: serde_json::Value = serde_json::from_str(line)
            .map_err(|error| format!("invalid JSON at dataset line {}: {error}", index + 1))?;
        if let Some(tokens) = value.get("tokens") {
            let tokens = tokens
                .as_array()
                .ok_or_else(|| format!("dataset line {} tokens must be an array", index + 1))?
                .iter()
                .map(|token| {
                    let token = token.as_u64().ok_or_else(|| {
                        format!(
                            "dataset line {} tokens must be unsigned integers",
                            index + 1
                        )
                    })?;
                    usize::try_from(token)
                        .map_err(|_| format!("dataset line {} token overflows usize", index + 1))
                })
                .collect::<Result<Vec<_>, _>>()?;
            if tokens.is_empty() {
                return Err(format!(
                    "dataset line {} requires nonempty tokens",
                    index + 1
                ));
            }
            entries.push(PromptEntry::Tokens(tokens));
        } else {
            let prompt = value
                .as_str()
                .or_else(|| value.get("text").and_then(serde_json::Value::as_str))
                .filter(|value| !value.is_empty())
                .ok_or_else(|| {
                    format!("dataset line {} requires a nonempty text string", index + 1)
                })?;
            entries.push(PromptEntry::Text(prompt.to_owned()));
        }
    }
    if entries.is_empty() {
        return Err("dataset contains no prompts".into());
    }
    Ok(PromptDataset {
        entries,
        sha256: sha256_hex(&bytes),
    })
}

#[cfg(test)]
mod tests {
    use super::{read_dataset, PromptEntry};

    fn read(content: &str) -> Result<super::PromptDataset, String> {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), content).unwrap();
        read_dataset(file.path(), 4096)
    }

    #[test]
    fn accepts_text_and_prerendered_token_entries() {
        let dataset = read("{\"tokens\":[1,2,3]}\n{\"text\":\"hello\"}\n").unwrap();
        assert!(
            matches!(dataset.entries[0], PromptEntry::Tokens(ref tokens) if tokens == &[1, 2, 3])
        );
        assert!(matches!(dataset.entries[1], PromptEntry::Text(ref text) if text == "hello"));
    }

    #[test]
    fn rejects_malformed_token_entries() {
        for line in [
            r#"{"tokens":[]}"#,
            r#"{"tokens":[-1]}"#,
            r#"{"tokens":[1.5]}"#,
            r#"{"tokens":null}"#,
        ] {
            assert!(
                read(line).is_err(),
                "accepted malformed dataset line {line}"
            );
        }
    }
}

#[test]
fn hashes_canonical_token_rows_independent_of_source_whitespace() {
    let digest = tokens_sha256(&[vec![1, 2], vec![3]]).unwrap();
    assert_eq!(
        digest,
        sha256_hex(b"{\"tokens\":[1,2]}\n{\"tokens\":[3]}\n")
    );
}
