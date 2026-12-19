//! Shared QIF publication policy for GGUF and SafeTensors conversion.
use crate::common::optional_value;
use quantinfer_format::{qif::Codec, GgufReader, GgufSpool, GgufTranscoder};
use std::path::Path;

pub(crate) struct QifOptions {
    package: bool,
    codec: Codec,
    shard_bytes: Option<usize>,
}

impl QifOptions {
    pub(crate) fn parse(arguments: &[String]) -> Result<Self, String> {
        Self::parse_with_default(arguments, false)
    }

    pub(super) fn parse_with_default(
        arguments: &[String],
        default_package: bool,
    ) -> Result<Self, String> {
        let package = match optional_value(arguments, "--qif-profile").as_deref() {
            None => default_package,
            Some("single") => false,
            Some("package") => true,
            _ => return Err("--qif-profile must be single or package".into()),
        };
        let codec = match optional_value(arguments, "--qif-codec").as_deref() {
            None | Some("none") => Codec::None,
            Some("zstd") => Codec::Zstd,
            Some("lz4") => Codec::Lz4,
            _ => return Err("--qif-codec must be none, zstd or lz4".into()),
        };
        let shard_bytes = optional_value(arguments, "--max-shard-bytes")
            .map(|value| {
                value
                    .parse::<usize>()
                    .ok()
                    .filter(|value| *value > 0)
                    .ok_or_else(|| "--max-shard-bytes must be a positive integer".to_owned())
            })
            .transpose()?;
        if shard_bytes.is_some() && !package {
            return Err("--max-shard-bytes requires --qif-profile package".into());
        }
        Ok(Self {
            package,
            codec,
            shard_bytes,
        })
    }

    pub(super) fn repack(&self, reader: &GgufReader, output: &Path) -> Result<(), String> {
        quantinfer_format::qif::repack_package(reader, output, self.shard_bytes, self.codec)
            .map_err(|error| error.to_string())
    }

    pub(super) fn publish_gguf(
        &self,
        source: GgufTranscoder<std::fs::File>,
        model_id: &str,
        output: &Path,
    ) -> Result<(), String> {
        if self.package {
            return source
                .write_qif_package(model_id, output, self.shard_bytes, self.codec)
                .map_err(|error| error.to_string());
        }
        let parent = output
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let mut temporary =
            tempfile::NamedTempFile::new_in(parent).map_err(|error| error.to_string())?;
        let mut payload = tempfile::tempfile_in(parent).map_err(|error| error.to_string())?;
        source
            .write_qif(model_id, temporary.as_file_mut(), &mut payload, self.codec)
            .map_err(|error| error.to_string())?;
        temporary
            .persist_noclobber(output)
            .map_err(|error| error.to_string())?;
        Ok(())
    }

    pub(super) fn publish_spool(
        &self,
        spool: GgufSpool<std::fs::File>,
        model_id: &str,
        output: &Path,
    ) -> Result<(), String> {
        if self.package {
            return spool
                .finish_qif_package(model_id, output, self.shard_bytes, self.codec)
                .map_err(|error| error.to_string());
        }
        let parent = output
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let mut temporary =
            tempfile::NamedTempFile::new_in(parent).map_err(|error| error.to_string())?;
        let mut payload = tempfile::tempfile_in(parent).map_err(|error| error.to_string())?;
        spool
            .finish_qif(model_id, temporary.as_file_mut(), &mut payload, self.codec)
            .map_err(|error| error.to_string())?;
        temporary
            .persist_noclobber(output)
            .map_err(|error| error.to_string())?;
        Ok(())
    }

    #[cfg(any(feature = "gptq", feature = "awq", feature = "autoround"))]
    pub(crate) fn publish_tensors<'a>(
        &self,
        manifest: quantinfer_format::ModelManifest,
        metadata: &std::collections::BTreeMap<String, quantinfer_format::qif::MetadataValue>,
        tensor_bytes: impl FnMut(&str) -> quantinfer_format::Result<&'a [u8]>,
        output: &Path,
    ) -> Result<(), String> {
        if self.package {
            return quantinfer_format::qif::write_qif_package_with_codec(
                manifest,
                metadata,
                tensor_bytes,
                output,
                self.shard_bytes,
                self.codec,
            )
            .map_err(|error| error.to_string());
        }
        let parent = output
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let mut temporary = tempfile::NamedTempFile::new_in(parent).map_err(|e| e.to_string())?;
        quantinfer_format::qif::write_qif_with_codec(
            manifest,
            metadata,
            tensor_bytes,
            temporary.as_file_mut(),
            self.codec,
        )
        .map_err(|e| e.to_string())?;
        temporary
            .persist_noclobber(output)
            .map_err(|e| e.to_string())?;
        Ok(())
    }
}
