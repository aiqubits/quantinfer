//! Ordered dense attention for head layouts without a specialized tile.
//! Each SIMD lane follows one key. Up to four queries of the same KV head
//! share the key transpose, including odd group sizes and token boundaries.

/// Token-major contiguous GQA, MQA or MHA. KV may contain a future suffix.
#[derive(Clone, Copy)]
pub struct DenseAttention<'a> {
    pub queries: &'a [f32],
    pub keys: &'a [f32],
    pub values: &'a [f32],
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub start: usize,
}

impl DenseAttention<'_> {
    /// None means inconsistent shapes or unavailable scratch. Zero means
    /// unsupported shape or ISA. Either case leaves the output untouched.
    pub fn apply(self, out: &mut [f32], scratch: &mut Vec<f32>) -> Option<usize> {
        if self.query_heads == 0
            || self.kv_heads == 0
            || self.head_dim == 0
            || !self.query_heads.is_multiple_of(self.kv_heads)
        {
            return None;
        }
        let q = self.query_heads.checked_mul(self.head_dim)?;
        let kv = self.kv_heads.checked_mul(self.head_dim)?;
        let count = self.queries.len() / q;
        let end = self.start.checked_add(count)?;
        if out.len() != self.queries.len()
            || !self.queries.len().is_multiple_of(q)
            || self.keys.len() != self.values.len()
            || !self.keys.len().is_multiple_of(kv)
            || end > self.keys.len() / kv
        {
            return None;
        }
        // The last seven keys use scalar dots. Avoid dispatching an
        // entirely scalar prefix or billing it as a vectorized call.
        #[cfg(target_arch = "x86_64")]
        if count != 0
            && end >= 8
            && matches!(self.head_dim, 64 | 128 | 256)
            && std::arch::is_x86_feature_detected!("avx2")
        {
            let width = (self.queries.len() / self.head_dim / self.kv_heads).min(4);
            let len = end.checked_mul(width)?;
            if scratch.len() < len {
                scratch.try_reserve_exact(len - scratch.len()).ok()?;
                scratch.resize(len, 0.0);
            }
            // SAFETY: runtime AVX2 detection, complete rows, visible KV range
            // and space for all simultaneous query scores are checked above.
            unsafe {
                match self.head_dim {
                    64 => x86::run::<64>(self, out, scratch),
                    128 => x86::run::<128>(self, out, scratch),
                    256 => x86::run::<256>(self, out, scratch),
                    _ => unreachable!(),
                }
            }
            return Some(count);
        }
        let _ = scratch;
        Some(0)
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::DenseAttention;
    use crate::decode::x86::transpose;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    pub(super) fn run<const D: usize>(
        input: DenseAttention<'_>,
        out: &mut [f32],
        scores: &mut [f32],
    ) {
        let n = out.len() / D / input.kv_heads;
        for head in 0..input.kv_heads {
            let mut i = 0;
            while i + 4 <= n {
                tile::<D, 4>(input, head, i, out, scores);
                i += 4;
            }
            if i + 2 <= n {
                tile::<D, 2>(input, head, i, out, scores);
                i += 2;
            }
            if i < n {
                tile::<D, 1>(input, head, i, out, scores);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    fn tile<const D: usize, const N: usize>(
        input: DenseAttention<'_>,
        head: usize,
        first: usize,
        out: &mut [f32],
        scores: &mut [f32],
    ) {
        let group = input.query_heads / input.kv_heads;
        let stride = input.kv_heads * D;
        let offset = head * D;
        let row = |i: usize| (first + i) / group;
        let visible = |i| input.start + row(i) + 1;
        let end = visible(N - 1);
        let index = |i| (row(i) * input.query_heads + head * group + (first + i) % group) * D;
        let query: [&[f32; D]; N] =
            std::array::from_fn(|i| input.queries[index(i)..][..D].try_into().unwrap());
        let scale = (D as f32).sqrt().recip();
        let mut k = 0;
        while k + 8 <= end {
            let mut sums = [_mm256_set1_ps(-0.0); N];
            let keys = &input.keys[k * stride..];
            for d in (0..D).step_by(8) {
                let cols = transpose(keys, stride, offset + d);
                for (j, col) in cols.into_iter().enumerate() {
                    for i in 0..N {
                        let q = _mm256_set1_ps(query[i][d + j]);
                        sums[i] = _mm256_add_ps(sums[i], _mm256_mul_ps(q, col));
                    }
                }
            }
            for (i, sum) in sums.into_iter().enumerate() {
                let dst = &mut scores[i * end + k..][..8];
                // SAFETY: exactly eight scores fit in this checked slice.
                unsafe {
                    _mm256_storeu_ps(dst.as_mut_ptr(), _mm256_mul_ps(sum, _mm256_set1_ps(scale)))
                };
            }
            k += 8;
        }
        for i in 0..N {
            // Each row gets its own causal extent. No future score, key
            // remainder or value participates, even if non-finite.
            let weights = &mut scores[i * end..][..visible(i)];
            for (key, dst) in weights.iter_mut().enumerate().skip(k) {
                let src = &input.keys[key * stride + offset..][..D];
                *dst = query[i].iter().zip(src).map(|(q, k)| q * k).sum::<f32>() * scale;
            }
            let max = weights.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let denom = weights
                .iter_mut()
                .map(|s| {
                    *s = (*s - max).exp();
                    *s
                })
                .sum::<f32>();
            let result = &mut out[index(i)..][..D];
            result.fill(0.0);
            for (key, &score) in weights.iter().enumerate() {
                let v = &input.values[key * stride + offset..][..D];
                let w = _mm256_set1_ps(score / denom);
                for (dst, src) in result
                    .as_chunks_mut::<8>()
                    .0
                    .iter_mut()
                    .zip(v.as_chunks::<8>().0)
                {
                    // SAFETY: both operands are complete eight-element arrays
                    // and dst is exclusive. Preserve the scalar key order.
                    unsafe {
                        let sum = _mm256_loadu_ps(dst.as_ptr());
                        let term = _mm256_mul_ps(w, _mm256_loadu_ps(src.as_ptr()));
                        _mm256_storeu_ps(dst.as_mut_ptr(), _mm256_add_ps(sum, term));
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_ranges_and_unsupported_widths_leave_output_untouched() {
        let q = [1.; 2 * 64];
        let kv = [0.; 8 * 64];
        let input = DenseAttention {
            queries: &q,
            keys: &kv,
            values: &kv,
            query_heads: 2,
            kv_heads: 1,
            head_dim: 64,
            start: 7,
        };
        let mut out = [3.; 128];
        let mut scores = vec![];
        for invalid in [
            DenseAttention { start: 8, ..input },
            DenseAttention {
                start: usize::MAX,
                ..input
            },
            DenseAttention {
                kv_heads: 0,
                ..input
            },
            DenseAttention {
                query_heads: 0,
                ..input
            },
            DenseAttention {
                query_heads: usize::MAX,
                ..input
            },
            DenseAttention {
                query_heads: 3,
                kv_heads: 2,
                ..input
            },
            DenseAttention {
                head_dim: 0,
                ..input
            },
            DenseAttention {
                keys: &kv[1..],
                ..input
            },
            DenseAttention {
                values: &kv[1..],
                ..input
            },
            DenseAttention {
                queries: &q[1..],
                ..input
            },
        ] {
            assert_eq!(invalid.apply(&mut out, &mut scores), None);
        }
        assert_eq!(input.apply(&mut out[1..], &mut scores), None);
        for fallback in [
            DenseAttention { start: 6, ..input },
            DenseAttention {
                head_dim: 32,
                ..input
            },
        ] {
            assert_eq!(fallback.apply(&mut out, &mut scores), Some(0));
        }
        assert_eq!(out, [3.; 128]);
        assert!(scores.is_empty());
    }
}
