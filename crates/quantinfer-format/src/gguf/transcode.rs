//! Bounded seekable GGUF input for streaming QIF publication.
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use super::reader::PackedTensorReader;
use super::{FormatError, Result, SpoolSource, MAX_GGUF_HEADER_BYTES};

/// GGUF-to-QIF transcode source, without retaining the whole input file.
///
/// Header parsing uses a growing prefix (64 KiB up to the existing 64 MiB
/// header limit), so it may read ahead into payload. After parsing, the prefix
/// is dropped and tensors are sought individually. Publication can hold two
/// tensors at once when checking aliases, plus codec/control workspace.
/// The caller must keep the input contents stable throughout publication.
pub struct GgufTranscoder<F> {
    source: SpoolSource<F>,
}

impl<F: Read + Seek> GgufTranscoder<F> {
    pub fn open(mut input: F) -> Result<Self> {
        let io_error = |error| FormatError::Io(format!("cannot read GGUF source: {error}"));
        let length = input.seek(SeekFrom::End(0)).map_err(io_error)?;
        let length = usize::try_from(length)
            .map_err(|_| FormatError::Invalid("GGUF file length overflows usize".into()))?;
        input.rewind().map_err(io_error)?;
        let limit = length.min(MAX_GGUF_HEADER_BYTES);
        let mut prefix = Vec::new();
        let mut size = limit.min(64 * 1024);
        let controls = loop {
            let previous = prefix.len();
            prefix.try_reserve_exact(size - previous).map_err(|error| {
                FormatError::Invalid(format!("cannot allocate GGUF header prefix: {error}"))
            })?;
            prefix.resize(size, 0);
            input
                .read_exact(&mut prefix[previous..])
                .map_err(io_error)?;
            match PackedTensorReader::parse_gguf_controls(&prefix, length) {
                Ok(controls) => break controls,
                Err(error) => {
                    if size == limit || !prefix.starts_with(b"GGUF\x03\x00\x00\x00") {
                        return Err(error);
                    }
                }
            }
            size = size.saturating_mul(2).min(limit);
        };
        drop(prefix);
        let names = controls
            .tensors
            .iter()
            .enumerate()
            .map(|(i, tensor)| (tensor.name.clone(), i))
            .collect();
        let payload_start = controls.data_start as u64;
        Ok(Self {
            source: SpoolSource {
                scratch: input,
                controls,
                names,
                payload_start,
            },
        })
    }

    /// Publish SINGLE with encoded payload staged on a caller-provided scratch
    /// stream, rather than accumulated in memory. Output is not transactional;
    /// callers publishing paths should use a temporary file and no-clobber rename.
    pub fn write_qif(
        self,
        model_id: impl Into<String>,
        output: &mut impl Write,
        payload_scratch: &mut (impl Read + Write + Seek),
        codec: crate::qif::Codec,
    ) -> Result<()> {
        crate::qif_v2::write_spooled_single(self.source, model_id, output, payload_scratch, codec)
    }

    /// Stream PACKAGE shards, validate the complete staged package, then publish.
    pub fn write_qif_package(
        self,
        model_id: impl Into<String>,
        output: impl AsRef<Path>,
        max_shard_bytes: Option<usize>,
        codec: crate::qif::Codec,
    ) -> Result<()> {
        crate::qif_v2::write_spooled_package(
            self.source,
            model_id,
            output.as_ref(),
            max_shard_bytes,
            codec,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::types::PendingTensor;
    use crate::{qif, GgmlType, GgufReader, GgufValue, GgufWriter};
    use std::{collections::BTreeMap, fs, io::Cursor};

    fn fixture(ggml: bool) -> Vec<u8> {
        let mut writer = GgufWriter::new();
        writer.insert_metadata("general.architecture", GgufValue::String("fixture".into()));
        if ggml {
            writer.insert_metadata("general.file_type", GgufValue::U32(0));
        } else {
            writer.insert_metadata("fixture.tie_word_embeddings", GgufValue::Bool(false));
        }
        // Non-square and divisible by every block size in either layout.
        for (dtype, block, bytes) in [
            (GgmlType::F32, 1, 4),
            (GgmlType::F16, 1, 2),
            (GgmlType::BF16, 1, 2),
            (GgmlType::Q8_0, 32, 34),
            (GgmlType::Q4_0, 32, 18),
            (GgmlType::Q4_K, 256, 144),
            (GgmlType::Q5_K, 256, 176),
            (GgmlType::Q6_K, 256, 210),
        ] {
            let mut data = vec![0; 256 * 512 / block * bytes];
            if dtype == GgmlType::Q4_0 {
                for block in data.as_chunks_mut::<18>().0 {
                    block[1] = 60; // finite F16 scale=1
                    block[2..].copy_from_slice(&std::array::from_fn::<_, 16, _>(|i| i as u8 * 13));
                }
            }
            writer.tensors.push(PendingTensor {
                name: format!("{dtype:?}"),
                dtype,
                shape: vec![256, 512],
                data,
            });
        }
        writer
            .add_f32_tensor("alias", vec![256, 512], &vec![0.0; 256 * 512])
            .unwrap();
        writer.finish().unwrap()
    }

    fn files(root: &Path) -> BTreeMap<String, Vec<u8>> {
        fs::read_dir(root)
            .unwrap()
            .map(|entry| {
                let entry = entry.unwrap();
                (
                    entry.file_name().to_str().unwrap().to_owned(),
                    fs::read(entry.path()).unwrap(),
                )
            })
            .collect()
    }

    #[test]
    fn streaming_matches_owned_eight_encodings_two_layouts_three_codecs_both_profiles() {
        let root = std::env::temp_dir().join(format!("gguf-stream-parity-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        for ggml in [false, true] {
            let bytes = fixture(ggml);
            let owned = GgufReader::open(bytes.clone()).unwrap();
            for codec in [qif::Codec::None, qif::Codec::Zstd, qif::Codec::Lz4] {
                let mut reference = Vec::new();
                qif::import_gguf_with_codec(&owned, "fixture", &mut reference, codec).unwrap();
                let mut actual = Vec::new();
                GgufTranscoder::open(Cursor::new(&bytes))
                    .unwrap()
                    .write_qif("fixture", &mut actual, &mut Cursor::new(Vec::new()), codec)
                    .unwrap();
                assert_eq!(actual, reference);
                let a = root.join("streamed");
                let b = root.join("owned");
                GgufTranscoder::open(Cursor::new(&bytes))
                    .unwrap()
                    .write_qif_package("fixture", &a, Some(65536), codec)
                    .unwrap();
                qif::import_gguf_package(&owned, "fixture", &b, Some(65536), codec).unwrap();
                assert_eq!(files(&a), files(&b));
                GgufReader::open_path(&a).unwrap().verify_qif().unwrap();
                fs::remove_dir_all(a).unwrap();
                fs::remove_dir_all(b).unwrap();
            }
        }
        fs::remove_dir(root).unwrap();
    }

    #[test]
    fn grows_header_prefix_and_rejects_truncated_source() {
        let mut writer = GgufWriter::new();
        writer.insert_metadata("general.architecture", GgufValue::String("fixture".into()));
        writer.insert_metadata("large", GgufValue::String("x".repeat(150_000)));
        writer
            .add_f32_tensor("weight", vec![100_000], &vec![1.0; 100_000])
            .unwrap();
        let bytes = writer.finish().unwrap();
        let mut output = Vec::new();
        GgufTranscoder::open(Cursor::new(&bytes))
            .unwrap()
            .write_qif(
                "fixture",
                &mut output,
                &mut Cursor::new(Vec::new()),
                qif::Codec::None,
            )
            .unwrap();
        qif::Reader::open(&output).unwrap().verify().unwrap();
        for end in [0, 4, 20, 100_000, bytes.len() - 1] {
            assert!(GgufTranscoder::open(Cursor::new(&bytes[..end])).is_err());
        }
    }
}
