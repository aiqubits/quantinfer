//! Independent causal query ranges share immutable keys and values. Each
//! range owns its output and score slice, preserving the per-query sum order.
use quantinfer_backend_cpu_simd::{gqa_wide, gqa_with_buffer, gqa_with_scores, KvElement};
use quantinfer_kernel::{GqaPrefill, KernelError, Result};

use crate::CpuScalar;

impl CpuScalar {
    pub(crate) fn tiled_prefill<T: KvElement>(
        &self,
        input: GqaPrefill<'_, T>,
        output: &mut [f32],
        scores: &mut Vec<f32>,
        wide: bool,
    ) -> Result<usize> {
        let invalid = || KernelError::InvalidInput("inconsistent GQA prefill buffers".into());
        let rows = input.queries.len() / 2048;
        let end = input.start_position.checked_add(rows).ok_or_else(invalid)?;
        if !input.queries.len().is_multiple_of(2048)
            || output.len() != input.queries.len()
            || input.keys.len() != input.values.len()
            || !input.keys.len().is_multiple_of(1024)
            || end > input.keys.len() / 1024
        {
            return Err(invalid());
        }
        let threads = self.effective_threads();
        let (tile, lanes) = if wide { (8, 16) } else { (4, 8) };
        let run = if wide {
            gqa_wide::<T>
        } else {
            gqa_with_buffer::<T>
        };
        if rows < 16 || end < 128 || threads == 1 {
            if wide {
                let count = end.checked_mul(lanes).ok_or_else(invalid)?;
                reserve_scores(scores, count)?;
                return run(
                    input.queries,
                    input.keys,
                    input.values,
                    input.start_position,
                    output,
                    scores,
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
        // For the primary 1-2 core workload, bound the workspace to two
        // score tiles. Earlier rows see fewer keys. Split near the
        // median of the cumulative visible KV lengths, aligned to complete tiles.
        let complete = rows / tile * tile;
        let start = input.start_position;
        let a = start as f64;
        let b = (start + complete) as f64;
        let midpoint = (((a * a + b * b) * 0.5).sqrt() - a) / tile as f64;
        let split = (midpoint.round() as usize * tile).clamp(tile, complete - tile);
        let first_len = (start + split).checked_mul(lanes).ok_or_else(invalid)?;
        let count = end
            .checked_mul(lanes)
            .and_then(|n| n.checked_add(first_len))
            .ok_or_else(invalid)?;
        reserve_scores(scores, count)?;
        let (qa, qb) = input.queries[..complete * 2048].split_at(split * 2048);
        let (oa, ob) = output[..complete * 2048].split_at_mut(split * 2048);
        let (sa, sb) = scores[..count].split_at_mut(first_len);
        let (first, second) = Self::pool_for(threads)?.install(|| {
            rayon::join(
                || run(qa, input.keys, input.values, start, oa, sa),
                || run(qb, input.keys, input.values, start + split, ob, sb),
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
