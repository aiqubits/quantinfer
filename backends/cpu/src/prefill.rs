//! Independent causal query ranges share immutable keys and values. Each
//! range owns its output and score slice, preserving the per-query sum order.
use quantinfer_backend_cpu_simd::{
    gqa_wide, gqa_with_buffer, gqa_with_scores, GqaDecode, KvElement,
};
use quantinfer_kernel::{GqaPrefill, KernelError, Result};

use crate::CpuScalar;

fn split_rows(start: usize, complete: usize, tile: usize) -> usize {
    let a = start as f64;
    let b = (start + complete) as f64;
    let midpoint = (((a * a + b * b) * 0.5).sqrt() - a) / tile as f64;
    (midpoint.round() as usize * tile).clamp(tile, complete - tile)
}

// Keep up to 32 queries per KV panel. The wide kernel reuses each
// key broadcast across two tiles even at the first 128-token prefix.
fn score_lanes<T: KvElement>(rows: usize, end: usize, wide: bool) -> usize {
    const SCORE_ELEMENTS: usize = 2 * 1024 * 1024 / size_of::<f32>();
    let (width, batch) = if wide {
        (16, rows >= 32 && end >= 128)
    } else {
        (8, rows >= 64 && end >= 512)
    };
    if T::BATCH_PREFILL && batch {
        width * (SCORE_ELEMENTS / end / width).clamp(1, 64 / width)
    } else {
        width
    }
}

// Up to eight four-query tiles share a KV panel. Keep the stack scores
// in a separate frame, bounded by 32 KiB per worker. The SIMD kernel
// uses only whole eight-lane spans that fit at the visible length.
#[inline(never)]
fn short_narrow<T: KvElement, const CAP: usize>(
    input: GqaPrefill<'_, T>,
    output: &mut [f32],
) -> Option<usize> {
    let mut scores = [0.; CAP];
    gqa_with_buffer(
        input.queries,
        input.keys,
        input.values,
        input.start_position,
        output,
        &mut scores,
    )
}

fn validate_views<T: KvElement>(
    input: &GqaPrefill<'_, T>,
    output: &[f32],
) -> Result<(usize, usize)> {
    let invalid = || KernelError::InvalidInput("inconsistent GQA prefill buffers".into());
    let rows = input.queries.len() / 2048;
    let end = input.start_position.checked_add(rows).ok_or_else(invalid)?;
    if !input.queries.len().is_multiple_of(2048)
        || output.len() != input.queries.len()
        || input.keys.len() != input.values.len()
        || !input.keys.len().is_multiple_of(T::ROW)
        || end > input.keys.len() / T::ROW
    {
        return Err(invalid());
    }

    Ok((rows, end))
}

impl CpuScalar {
    /// Use up to four score spans for the complete eight-row tiles. A
    /// remaining four-row tile can reuse the same stack storage on AVX2.
    /// The caller handles at most three remaining single queries.
    #[inline(never)]
    pub(crate) fn short_wide<const CAP: usize>(
        input: GqaPrefill<'_, impl KvElement>,
        output: &mut [f32],
    ) -> Result<(usize, usize)> {
        Self::wide_tiles(input, output, &mut [0.; CAP])
    }

    // Each partition may finish with a complete four-row AVX2 tile.
    // It can reuse the wide tile's scores once the prefix has been stored.
    fn wide_tiles(
        input: GqaPrefill<'_, impl KvElement>,
        output: &mut [f32],
        scores: &mut [f32],
    ) -> Result<(usize, usize)> {
        let (rows, end) = validate_views(&input, output)?;
        let invalid = || KernelError::InvalidInput("invalid wide GQA tile".into());
        if rows < 8 || end > scores.len() / 16 {
            return Err(invalid());
        }
        let prefix = rows / 8 * 8;
        let (dst, suffix) = output.split_at_mut(prefix * 2048);
        let (q, tail) = input.queries.split_at(prefix * 2048);
        let wide = gqa_wide(
            q,
            input.keys,
            input.values,
            input.start_position,
            dst,
            scores,
        )
        .filter(|&n| n == prefix)
        .ok_or_else(invalid)?;
        let narrow = if rows - wide >= 4 {
            gqa_with_buffer(
                tail,
                input.keys,
                input.values,
                input.start_position + wide,
                suffix,
                &mut scores[..end * 8],
            )
            .ok_or_else(invalid)?
        } else {
            0
        };
        Ok((wide, narrow))
    }

    pub(crate) fn online_prefill(
        &self,
        input: GqaPrefill<'_>,
        output: &mut [f32],
    ) -> Result<usize> {
        let invalid = || KernelError::InvalidInput("incomplete online GQA dispatch".into());
        let (rows, end) = validate_views(&input, output)?;
        let start = input.start_position;
        let threads = self.effective_threads();
        let kernel = match self.config().isa.effective() {
            crate::CpuIsa::Avx512 => quantinfer_backend_cpu_simd::gqa_online,
            crate::CpuIsa::Avx2 => quantinfer_backend_cpu_simd::gqa_online_avx2,
            _ => return Err(invalid()),
        };
        let run = |q: &[f32], pos, out: &mut [f32]| kernel(q, input.keys, input.values, pos, out);
        if rows < 16 || end < 128 || threads == 1 {
            return run(input.queries, start, output).ok_or_else(invalid);
        }
        let complete = rows / 8 * 8;
        let split = split_rows(start, complete, 8);
        let (qa, qb) = input.queries[..complete * 2048].split_at(split * 2048);
        let (oa, ob) = output[..complete * 2048].split_at_mut(split * 2048);
        let (first, second) = Self::pool_for(threads)?
            .install(|| rayon::join(|| run(qa, start, oa), || run(qb, start + split, ob)));
        if first == Some(split) && second == Some(complete - split) {
            Ok(complete)
        } else {
            Err(invalid())
        }
    }

    pub(crate) fn tiled_prefill<T: KvElement>(
        &self,
        input: GqaPrefill<'_, T>,
        output: &mut [f32],
        scores: &mut Vec<f32>,
        wide: bool,
    ) -> Result<usize> {
        let invalid = || KernelError::InvalidInput("inconsistent GQA prefill buffers".into());
        let (rows, end) = validate_views(&input, output)?;
        let threads = self.effective_threads();
        if !wide && rows >= 16 && end <= 32 {
            return short_narrow::<_, 2048>(input, output).ok_or_else(invalid);
        }
        let (tile, width) = if wide { (8, 16) } else { (4, 8) };
        // A populated F32 prefix benefits from reusing KV before the
        // long-context heap batching threshold. A 32 KiB stack buffer
        // fits four score spans at 256 keys and two through 511.
        let mixed = wide && !rows.is_multiple_of(8);
        let stack_batch = if mixed {
            end < 512
        } else {
            !wide && T::BATCH_PREFILL && rows >= 32 && input.start_position >= 128 && end < 512
        };
        let lanes = if stack_batch {
            0
        } else {
            score_lanes::<T>(rows, end, wide)
        };
        let partition = |queries: &[f32], start_position, dst: &mut [f32], buf: &mut [f32]| {
            if mixed {
                let part = GqaPrefill {
                    queries,
                    start_position,
                    ..input
                };
                let result = if stack_batch {
                    Self::short_wide::<8192>(part, dst)
                } else {
                    Self::wide_tiles(part, dst, buf)
                };
                result.ok().map(|(eight, four)| eight + four)
            } else if stack_batch {
                short_narrow::<_, 8192>(
                    GqaPrefill {
                        queries,
                        start_position,
                        ..input
                    },
                    dst,
                )
            } else if wide {
                gqa_wide(queries, input.keys, input.values, start_position, dst, buf)
            } else {
                gqa_with_buffer(queries, input.keys, input.values, start_position, dst, buf)
            }
        };
        if rows < 16 || end < 128 || threads == 1 {
            if wide || stack_batch || lanes > width {
                let count = end.checked_mul(lanes).ok_or_else(invalid)?;
                reserve_scores(scores, count)?;
                return partition(
                    input.queries,
                    input.start_position,
                    output,
                    &mut scores[..count],
                )
                .ok_or_else(invalid);
            }
            return gqa_with_scores(
                input.queries,
                input.keys,
                input.values,
                input.start_position,
                output,
                Some(scores),
            )
            .ok_or_else(invalid);
        }
        // The two partitions receive disjoint bounded score buffers.
        // Earlier rows see fewer keys. Split near the median of the cumulative visible KV lengths, aligned to complete tiles.
        let step = if mixed { 4 } else { tile };
        let complete = rows / step * step;
        let start = input.start_position;
        // Keep the four-row tail on the second worker. Rounding the old
        // split down cannot increase the first worker's score allocation.
        let split = split_rows(start, complete, step) / tile * tile;
        // Each eight-row tile uses one 16-lane score span. A worker
        // assigned fewer than four tiles cannot use the extra spans.
        let worker_lanes = |n: usize| if wide { lanes.min(2 * n) } else { lanes };
        let first_len = (start + split)
            .checked_mul(worker_lanes(split))
            .ok_or_else(invalid)?;
        let count = end
            .checked_mul(worker_lanes(complete - split))
            .and_then(|n| n.checked_add(first_len))
            .ok_or_else(invalid)?;
        reserve_scores(scores, count)?;
        let (qa, qb) = input.queries[..complete * 2048].split_at(split * 2048);
        let (oa, ob) = output[..complete * 2048].split_at_mut(split * 2048);
        let (sa, sb) = scores[..count].split_at_mut(first_len);
        let (first, second) = Self::pool_for(threads)?.install(|| {
            rayon::join(
                || partition(qa, start, oa, sa),
                || partition(qb, start + split, ob, sb),
            )
        });
        match (first, second) {
            (Some(0), Some(0)) => Ok(0),
            (Some(x), Some(y)) if x == split && y == complete - split => Ok(complete),
            _ => Err(invalid()),
        }
    }
}

fn reserve_scores(scores: &mut Vec<f32>, count: usize) -> Result<()> {
    if scores.len() < count {
        scores
            .try_reserve_exact(count - scores.len())
            .map_err(|_| {
                KernelError::InvalidInput("cannot allocate parallel score tiles".into())
            })?;
        scores.resize(count, 0.);
    }

    Ok(())
}

// One entry is one token. Only an index of borrowed rows is built,
// never a concatenated K or V buffer. Each head borrows the original page.
#[derive(Clone, Copy)]
struct PageRow<'a>(&'a [f32; 1024]);

impl KvElement for PageRow<'_> {
    const ROW: usize = 1;
    const BATCH_PREFILL: bool = true;

    #[inline]
    fn head<'a>(input: &'a [Self], offset: usize, _: &'a mut [f32; 128]) -> &'a [f32; 128] {
        input[0].0[offset..offset + 128].try_into().unwrap()
    }

    #[inline]
    fn panel<'a>(
        input: &'a [Self],
        offset: usize,
        scratch: &'a mut [f32; 1024],
    ) -> (&'a [f32], usize, usize) {
        // The eight borrowed heads need not lie in the same physical page.
        for (dst, row) in scratch.as_chunks_mut::<128>().0.iter_mut().zip(input) {
            dst.copy_from_slice(&row.0[offset..offset + 128]);
        }
        (scratch, 128, 0)
    }
}

// One 16-lane score span at the limit fits the 32 KiB score buffer.
const PAGE_PREFIX: usize = 512;
// Two tables of borrowed rows require at most 32 KiB on x86-64.
const LONG_PAGE_PREFIX: usize = 2048;

fn index_pages<const N: usize>(pages: &[std::sync::Arc<Vec<f32>>], end: usize) -> [PageRow<'_>; N] {
    let mut index = [PageRow(&[0.; 1024]); N];
    let mut rows = pages.iter().flat_map(|p| p.as_chunks::<1024>().0);
    for entry in &mut index[..end] {
        *entry = PageRow(rows.next().expect("validated paged prefix"));
    }
    index
}

impl CpuScalar {
    fn page_tiles<const CAP: usize>(
        &self,
        input: GqaPrefill<'_, impl KvElement>,
        output: &mut [f32],
    ) -> Result<usize> {
        if self.config.isa.effective() == crate::CpuIsa::Avx512 {
            let (wide, narrow) = Self::short_wide::<CAP>(input, output)?;
            Ok(wide + narrow)
        } else {
            short_narrow::<_, CAP>(input, output)
                .ok_or_else(|| KernelError::InvalidInput("invalid paged GQA tile".into()))
        }
    }

    #[inline(never)]
    fn indexed_page_tiles(
        &self,
        input: quantinfer_kernel::PagedGqa<'_>,
        output: &mut [f32],
        end: usize,
    ) -> Result<usize> {
        let keys = index_pages::<PAGE_PREFIX>(input.keys, end);
        let values = index_pages::<PAGE_PREFIX>(input.values, end);
        let start = input.start_position;
        let rows = output.len() / 2048;
        let run = |queries: &[f32], start_position, out: &mut [f32]| {
            let view = GqaPrefill {
                queries,
                keys: &keys[..end],
                values: &values[..end],
                query_heads: input.query_heads,
                key_value_heads: input.key_value_heads,
                head_dim: input.head_dim,
                start_position,
            };
            self.page_tiles::<{ PAGE_PREFIX * 16 }>(view, out)
        };
        let threads = self.effective_threads();
        if threads == 1 || end < 96 {
            return run(input.queries, start, output);
        }
        // Align the split to both tile widths, so only the final
        // partition can leave a suffix for the ordered pair kernel.
        let split = split_rows(start, rows / 8 * 8, 8);
        let (qa, qb) = input.queries.split_at(split * 2048);
        let (oa, ob) = output.split_at_mut(split * 2048);
        let (a, b) = Self::pool_for(threads)?
            .install(|| rayon::join(|| run(qa, start, oa), || run(qb, start + split, ob)));
        if a? != split {
            return Err(KernelError::InvalidInput(
                "incomplete paged GQA prefix".into(),
            ));
        }
        Ok(split + b?)
    }

    // For larger prefixes keep the scores in the not-yet-written suffix
    // of the output. After both partitions finish, score_pairs overwrites
    // that suffix, starting with the first page for each query.
    #[inline(never)]
    fn long_page_tiles(
        &self,
        input: quantinfer_kernel::PagedGqa<'_>,
        output: &mut [f32],
        end: usize,
    ) -> Result<usize> {
        let keys = index_pages::<LONG_PAGE_PREFIX>(input.keys, end);
        let values = index_pages::<LONG_PAGE_PREFIX>(input.values, end);
        let start = input.start_position;
        let threads = self.effective_threads().min(2);
        let rows = output.len() / 2048;
        let wide = self.config.isa.effective() == crate::CpuIsa::Avx512;
        let tile = if wide { 8 } else { 4 };
        let kernel = if wide {
            gqa_wide::<PageRow<'_>>
        } else {
            gqa_with_buffer::<PageRow<'_>>
        };
        // Reserve one score span per worker. Even two 16-lane spans
        // at 2048 keys fit in 32 output rows, leaving at least 32 rows
        // for the tiled prefix. Round only the prefix down to whole tiles.
        let stride = end * 2 * tile;
        let count = (rows - (stride * threads).div_ceil(2048)) / tile * tile;
        let (dest, scores) = output.split_at_mut(count * 2048);
        let queries = &input.queries[..dest.len()];
        let run = |queries: &[f32], pos, out: &mut [f32], buf: &mut [f32]| {
            kernel(queries, &keys[..end], &values[..end], pos, out, buf)
                == Some(queries.len() / 2048)
        };
        let complete = if threads == 1 {
            run(queries, start, dest, scores)
        } else {
            let split = split_rows(start, count, tile);
            let (qa, qb) = queries.split_at(split * 2048);
            let (oa, ob) = dest.split_at_mut(split * 2048);
            let (sa, sb) = scores.split_at_mut(stride);
            let (first, last) = Self::pool_for(threads)?.install(|| {
                rayon::join(|| run(qa, start, oa, sa), || run(qb, start + split, ob, sb))
            });
            first && last
        };
        if !complete {
            return Err(KernelError::InvalidInput(
                "incomplete paged GQA tiles".into(),
            ));
        }
        Ok(count)
    }

    pub(crate) fn paged_attention(
        &self,
        input: quantinfer_kernel::PagedGqa<'_>,
        output: &mut [f32],
        scores: &mut Vec<f32>,
        kernel: GqaDecode,
    ) -> Result<()> {
        let invalid = || KernelError::InvalidInput("inconsistent paged GQA buffers".into());
        if input.queries.is_empty()
            || !input.queries.len().is_multiple_of(2048)
            || output.len() != input.queries.len()
            || input.keys.len() != input.values.len()
        {
            return Err(invalid());
        }
        let rows = output.len() / 2048;
        let end = input.start_position.checked_add(rows).ok_or_else(invalid)?;
        let available = input
            .keys
            .iter()
            .zip(input.values)
            .try_fold(0usize, |n, (k, v)| {
                if k.len() != v.len() || k.is_empty() || !k.len().is_multiple_of(1024) {
                    return Err(invalid());
                }
                n.checked_add(k.len() / 1024).ok_or_else(invalid)
            })?;
        if end > available {
            return Err(invalid());
        }
        // When all visible KV fits on one short page, borrow its committed
        // prefix, even if the page table already contains later tokens.
        // Keep a single global softmax for every query spanning pages.
        let done = if rows >= 16 && end <= 64 && end <= input.keys[0].len() / 1024 {
            let prefix = GqaPrefill {
                queries: input.queries,
                keys: &input.keys[0][..end * 1024],
                values: &input.values[0][..end * 1024],
                query_heads: input.query_heads,
                key_value_heads: input.key_value_heads,
                head_dim: input.head_dim,
                start_position: input.start_position,
            };
            if end <= 32 {
                self.page_tiles::<2048>(prefix, output)?
            } else {
                self.page_tiles::<4096>(prefix, output)?
            }
        } else if rows >= 16 && end <= PAGE_PREFIX {
            // Index only visible rows. Both workers share the same page
            // references and normalize across the entire causal prefix.
            self.indexed_page_tiles(input, output, end)?
        } else if rows >= 64 && end <= LONG_PAGE_PREFIX {
            self.long_page_tiles(input, output, end)?
        } else {
            0
        };
        if done == rows {
            scores.clear();
            return Ok(());
        }
        let queries = &input.queries[done * 2048..];
        self.score_pairs(
            input.start_position + done,
            &mut output[done * 2048..],
            scores,
            |pair, _, dst, buf| {
                kernel.paged_pair(
                    pair % 8,
                    &queries[pair * 256..(pair + 1) * 256],
                    input.keys,
                    input.values,
                    dst,
                    buf,
                );
            },
        )
    }

    // Tiled prefill already validated the shape, the contiguous KV prefix,
    // and the output length. Use at most two score rows per worker. A cold
    // or undersized workspace leaves the suffix to the runtime fallback.
    pub(crate) fn ordered_suffix(
        &self,
        input: GqaPrefill<'_>,
        output: &mut [f32],
        scores: &mut Vec<f32>,
        completed: usize,
    ) -> Result<usize> {
        let rows = output.len() / 2048;
        let end = input.start_position + rows;
        let workers = self.effective_threads().min(2);
        if scores.capacity() < 2 * end * workers {
            return Ok(completed);
        }
        let Some(kernel) = self.float_isa().and_then(GqaDecode::for_isa) else {
            return Ok(completed);
        };
        let queries = &input.queries[completed * 2048..];
        self.score_pairs(
            input.start_position + completed,
            &mut output[completed * 2048..],
            scores,
            |pair, visible, dst, buf| {
                kernel.pair_with_scores(
                    pair % 8,
                    &queries[pair * 256..(pair + 1) * 256],
                    &input.keys[..visible * 1024],
                    &input.values[..visible * 1024],
                    dst,
                    buf,
                );
            },
        )?;
        Ok(rows)
    }

    fn score_pairs(
        &self,
        start: usize,
        output: &mut [f32],
        scores: &mut Vec<f32>,
        run: impl Fn(usize, usize, &mut [f32], &mut [f32]) + Sync,
    ) -> Result<()> {
        let invalid = || KernelError::InvalidInput("GQA score size overflow".into());
        let rows = output.len() / 2048;
        let end = start.checked_add(rows).ok_or_else(invalid)?;
        let stride = end.checked_mul(2).ok_or_else(invalid)?;
        let parallel = self.effective_threads() > 1 && end.saturating_mul(rows) >= 512;
        let count = stride
            .checked_mul(if parallel { 2 } else { 1 })
            .ok_or_else(invalid)?;
        reserve_scores(scores, count)?;
        let compute = |base: usize, out: &mut [f32], buf: &mut [f32]| {
            for (i, dst) in out.as_chunks_mut::<256>().0.iter_mut().enumerate() {
                let pair = base + i;
                let visible = start + pair / 8 + 1;
                run(pair, visible, dst, &mut buf[..visible * 2]);
            }
        };
        if parallel {
            // A fresh prompt split in half by row count leaves about
            // three quarters of the visible keys to the second job.
            // Balance by visible length while the prompt dominates. With
            // a long prefix or a decode tail, keep equal head-pair counts.
            let split = if rows >= 16 && start < rows {
                split_rows(start, rows, 1) * 8
            } else {
                rows * 4
            };
            let (first, last) = output.split_at_mut(split * 256);
            let (a, b) = scores.split_at_mut(stride);
            Self::pool_for(2)?
                .install(|| rayon::join(|| compute(0, first, a), || compute(split, last, b)));
        } else {
            compute(0, output, scores);
        }
        scores.clear();
        Ok(())
    }
}

#[test]
fn short_gqa_completes_tails_without_retaining_scores() {
    use crate::{CpuIsa, CpuRuntimeConfig};
    use quantinfer_kernel::KernelBackend;
    if CpuIsa::Avx2.effective() != CpuIsa::Avx2 {
        return;
    }
    for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
        if isa.effective() != isa {
            continue;
        }
        let cpu = CpuScalar::with_config(CpuRuntimeConfig {
            isa,
            threads: 2,
            workspace_reuse: true,
        });
        for (rows, start, lanes) in [
            (16, 0, 0),
            (26, 0, 0),
            (24, 8, 0),
            (32, 0, 0),
            (32, 1, 8),
            (36, 0, 8),
            (63, 64, 8),
            (127, 0, 8),
            (31, 97, 8),
        ] {
            let end = start + rows;
            let q = vec![0.; rows * 2048];
            let kv = vec![0.25; end * 1024];
            let mut scores = vec![];
            let mut out = vec![f32::NAN; q.len()];
            let input = GqaPrefill {
                queries: &q,
                keys: &kv,
                values: &kv,
                query_heads: 16,
                key_value_heads: 8,
                head_dim: 128,
                start_position: start,
            };
            let n = cpu
                .gqa_prefill_with_scratch(input, &mut out, &mut scores)
                .unwrap();
            assert_eq!(n, rows);
            if end <= 32 || (isa == CpuIsa::Avx512 && end < 128) {
                assert_eq!(scores.capacity(), 0);
            } else if end == 128 {
                // The 31-row boundary case splits after 16 complete rows.
                assert_eq!(scores.len(), (start + 16 + end) * lanes);
            } else {
                assert_eq!(scores.len(), end * lanes);
            }
            assert!(out.iter().all(|x| (*x - 0.25).abs() < 1e-6));
        }
    }
}

#[test]
fn gqa_prefill_suffix_respects_stack_bounds_causality_and_phase_counters() {
    use crate::{CpuIsa, CpuRuntimeConfig};
    use quantinfer_kernel::KernelBackend;
    if CpuIsa::Avx2.effective() != CpuIsa::Avx2 {
        return;
    }
    let q = vec![0.; 26 * 2048];
    let mut kv = vec![0.25; 4098 * 1024];
    for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
        if isa.effective() != isa {
            continue;
        }
        let cpu = CpuScalar::with_config(CpuRuntimeConfig {
            isa,
            threads: 2,
            workspace_reuse: true,
        });
        for (start, count, tiles, expected) in [
            (0, 2, 0, 2),
            (0, 7, 0, 7),
            (0, 8, 0, 8),
            (0, 15, 0, 15),
            (7, 8, 0, 8),
            (8, 8, 0, 8),
            (0, 26, 24, 26),
            (256, 8, 4, 8),
            (1022, 3, 0, 3),
            (4094, 2, 0, 2),
            (4095, 2, 0, 0),
            (4092, 5, 4, 5),
        ] {
            let end = start + count;
            // Even when the cache includes later rows, the last visible
            // value must only contribute to the final query.
            kv[(end - 1) * 1024..end * 1024].fill(1.);
            kv[end * 1024..(end + 1) * 1024].fill(f32::NAN);
            let input = GqaPrefill {
                queries: &q[..count * 2048],
                keys: &kv,
                values: &kv,
                query_heads: 16,
                key_value_heads: 8,
                head_dim: 128,
                start_position: start,
            };
            let mut out = vec![0.; count * 2048];
            let before = (
                CpuScalar::gqa_prefill_rows(),
                CpuScalar::gqa_decode_rows(),
                CpuScalar::gqa_grouped_decode_rows(),
            );
            let done = cpu
                .gqa_prefill_with_scratch(input, &mut out, &mut Vec::new())
                .unwrap();
            assert_eq!(done, expected);
            assert_eq!(CpuScalar::gqa_prefill_rows().wrapping_sub(before.0), tiles);
            assert_eq!(CpuScalar::gqa_decode_rows(), before.1);
            assert_eq!(CpuScalar::gqa_grouped_decode_rows(), before.2);
            if expected == 0 {
                // A previous chunk may have left sufficient capacity, but
                // one float less than two score rows per worker must decline.
                for (capacity, done) in [(4 * end - 1, 0), (4 * end, count)] {
                    let mut scores = Vec::with_capacity(capacity);
                    let ptr = scores.as_ptr();
                    let mut long = vec![0.; count * 2048];
                    assert_eq!(
                        cpu.gqa_prefill_with_scratch(input, &mut long, &mut scores)
                            .unwrap(),
                        done
                    );
                    assert_eq!(scores.as_ptr(), ptr);
                    assert_eq!(scores.capacity(), capacity);
                    assert_eq!(CpuScalar::gqa_prefill_rows(), before.0);
                    assert_eq!(CpuScalar::gqa_decode_rows(), before.1);
                    assert_eq!(CpuScalar::gqa_grouped_decode_rows(), before.2);
                }
            }
            for (i, row) in out.as_chunks::<2048>().0.iter().enumerate() {
                let value = if i >= done {
                    0.
                } else if i + 1 == count {
                    0.25 + 0.75 / end as f32
                } else {
                    0.25
                };
                assert!(row.iter().all(|x| (*x - value).abs() < 1e-5));
            }
            kv[(end - 1) * 1024..(end + 1) * 1024].fill(0.25);
        }
    }
}

#[test]
fn ordered_score_groups_taper_at_two_mib_per_worker() {
    for (end, narrow, wide) in [
        (127, 8, 16),
        (128, 8, 64),
        (511, 8, 64),
        (512, 64, 64),
        (1023, 64, 64),
        (1024, 64, 64),
        (8192, 64, 64),
        (8193, 56, 48),
        (16384, 32, 32),
        (16385, 24, 16),
        (32768, 16, 16),
        (32769, 8, 16),
    ] {
        assert_eq!(score_lanes::<f32>(128, end, false), narrow);
        assert_eq!(score_lanes::<f32>(128, end, true), wide);
        assert_eq!(score_lanes::<f32>(32, end, true), wide);
        assert_eq!(score_lanes::<f32>(24, end, true), 16);
        assert_eq!(
            score_lanes::<quantinfer_core::Q8_0Block>(128, end, true),
            16
        );
        assert_eq!(score_lanes::<f32>(63, end, false), 8);
        assert_eq!(
            score_lanes::<quantinfer_core::Q8_0Block>(128, end, false),
            8
        );
    }
}
