//! Stage a complete candidate before making any output discoverable.
use quantinfer_format::{GgmlType, GgufReader};
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

pub(super) fn check(path: &Path, requested: &str, fallbacks: &[Value]) -> Result<Value, String> {
    let reader = GgufReader::open_path(path).map_err(|e| e.to_string())?;
    if reader.qif_metadata().is_some() {
        reader.verify_qif().map_err(|e| e.to_string())?;
    }
    let mut by_type = BTreeMap::new();
    let (mut total, mut quantized, mut bytes, mut packed, mut count) =
        (0u64, 0u64, 0u64, 0u64, 0usize);
    for tensor in reader.tensors() {
        let elements = tensor
            .shape
            .iter()
            .try_fold(1u64, |n, &d| n.checked_mul(d as u64))
            .ok_or("tensor size overflow")?;
        total = total
            .checked_add(elements)
            .ok_or("parameter count overflow")?;
        bytes = bytes
            .checked_add(tensor.size as u64)
            .ok_or("byte count overflow")?;
        *by_type
            .entry(format!("{:?}", tensor.dtype))
            .or_insert(0usize) += 1;
        if !matches!(tensor.dtype, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16) {
            quantized += elements;
            packed += tensor.size as u64;
            count += 1;
        }
    }
    if total == 0 || bytes == 0 {
        return Err("empty weight inventory".into());
    }
    drop(reader);
    quantinfer::cpu::verify_dense_model(path)
        .map_err(|e| format!("model preflight failed: {e}"))?;
    Ok(json!({"requested":requested,"tensors_by_storage":by_type,
        "quantized_tensors":count,"parameters":total,"quantized_parameters":quantized,
        "parameter_fraction":quantized as f64/total as f64,
        "tensor_payload_bytes":bytes,"quantized_payload_bytes":packed,
        "payload_fraction":packed as f64/bytes as f64,
        "payload_bits_per_weight":8.0*bytes as f64/total as f64,
        "fallbacks":fallbacks,"model_verified":true}))
}

pub(super) fn parent(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

// Immutable files first, manifest last. No existing file is removed on
// rollback. Staged files are in the destination filesystem.
pub(super) fn publish(entries: &[(PathBuf, PathBuf)]) -> Result<(), String> {
    let mut installed: Vec<&Path> = Vec::new();
    for (source, dest) in entries {
        let result = if source.is_dir() {
            install_dir(source, dest)
        } else {
            fs::hard_link(source, dest)
        };
        if let Err(e) = result {
            let mut message = format!("cannot publish {}: {e}", dest.display());
            for path in installed.into_iter().rev() {
                if let Err(err) = fs::remove_file(path) {
                    message.push_str(&format!("; rollback {}: {err}", path.display()));
                }
            }
            return Err(message);
        }
        installed.push(dest);
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn install_dir(source: &Path, dest: &Path) -> std::io::Result<()> {
    use rustix::fs::{renameat_with, RenameFlags, CWD};
    Ok(renameat_with(
        CWD,
        source,
        CWD,
        dest,
        RenameFlags::NOREPLACE,
    )?)
}

#[cfg(not(target_os = "linux"))]
fn install_dir(source: &Path, dest: &Path) -> std::io::Result<()> {
    if dest.try_exists()? {
        return Err(std::io::ErrorKind::AlreadyExists.into());
    }
    fs::rename(source, dest)
}

/// Explicit replacements require a dedicated directory with the same files.
/// Exchange the complete directory so readers never observe partial contents.
#[cfg(target_os = "linux")]
pub(super) fn replace(stage: &Path, output: &Path) -> Result<(), String> {
    use rustix::fs::{renameat_with, RenameFlags, CWD};
    let names = |dir: &Path| -> Result<std::collections::BTreeSet<_>, String> {
        if !fs::symlink_metadata(dir)
            .map_err(|e| e.to_string())?
            .is_dir()
        {
            return Err("replacement requires a dedicated package directory".into());
        }
        fs::read_dir(dir)
            .map_err(|e| e.to_string())?
            .map(|e| {
                let file = e.map_err(|e| e.to_string())?;
                if !file.file_type().map_err(|e| e.to_string())?.is_file() {
                    return Err("package contains non-file entries".into());
                }
                Ok(file.file_name())
            })
            .collect()
    };
    if names(stage)? != names(output)? {
        return Err("replacement package inventory differs".into());
    }
    quantinfer_format::ModelPackage::open(output)
        .and_then(|pkg| pkg.verify_all())
        .map_err(|e| format!("invalid existing package: {e}"))?;
    quantinfer_format::ModelPackage::open(stage)
        .and_then(|pkg| pkg.verify_all())
        .map_err(|e| format!("invalid replacement package: {e}"))?;
    renameat_with(CWD, stage, CWD, output, RenameFlags::EXCHANGE)
        .map_err(|e| format!("atomic package exchange: {e}"))
}

#[cfg(not(target_os = "linux"))]
pub(super) fn replace(_stage: &Path, _output: &Path) -> Result<(), String> {
    Err("atomic package exchange requires Linux, publish to a new location".into())
}
