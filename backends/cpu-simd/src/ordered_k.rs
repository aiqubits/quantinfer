//! Strict K-quant projections. Prefill uses one token per lane, decode
//! one output per lane. Both preserve ascending K order.
use super::SimdIsa;

type Inputs<const R: usize = 16> = [[f32; R]; 256];
type Weights = [[f32; 256]; 8];
type Sums<const R: usize = 16> = [[f32; R]; 8];

#[derive(Clone, Copy, Debug)]
pub struct OrderedKTile<const R: usize = 16>(unsafe fn(&Inputs<R>, &Weights, &mut Sums<R>));

impl OrderedKTile {
    pub fn for_isa(isa: SimdIsa) -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        match isa {
            SimdIsa::Avx512 if std::arch::is_x86_feature_detected!("avx512f") => {
                return Some(Self(x86::wide))
            }
            SimdIsa::Avx2 if std::arch::is_x86_feature_detected!("avx2") => {
                return Some(Self(x86::narrow))
            }
            _ => {}
        }
        let _ = isa;
        None
    }
}

impl OrderedKTile<32> {
    pub fn wide_for_isa(isa: SimdIsa) -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        if isa == SimdIsa::Avx512 && std::arch::is_x86_feature_detected!("avx512f") {
            return Some(Self(x86::paired));
        }
        let _ = isa;
        None
    }
}

impl<const R: usize> OrderedKTile<R> {
    /// Reuse one weight expansion across complete AVX2 vectors.
    /// These heights cover the remaining rows of a 32-token batch.
    pub fn avx2_for_isa(isa: SimdIsa) -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        if isa == SimdIsa::Avx2
            && matches!(R, 8 | 16 | 24 | 32)
            && std::arch::is_x86_feature_detected!("avx2")
        {
            return Some(Self(x86::narrow::<R>));
        }
        let _ = isa;
        None
    }

    /// Advance R independent tokens by one K block for eight outputs.
    pub fn accumulate(self, x: &Inputs<R>, w: &Weights, y: &mut Sums<R>) {
        // SAFETY: the constructors check the ISA and select the matching height.
        unsafe { (self.0)(x, w, y) }
    }
}

/// Single-token products share the same eight decoded weight rows.
#[derive(Clone, Copy, Debug)]
pub struct OrderedKRow(unsafe fn(&[f32; 256], &Weights, &mut [f32; 8]));

impl OrderedKRow {
    pub fn for_isa(isa: SimdIsa) -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        if matches!(isa, SimdIsa::Avx2 | SimdIsa::Avx512)
            && std::arch::is_x86_feature_detected!("avx2")
        {
            return Some(Self(x86::row));
        }
        let _ = isa;
        None
    }

    pub fn accumulate(self, x: &[f32; 256], w: &Weights, y: &mut [f32; 8]) {
        // SAFETY: the only constructor checks AVX2.
        unsafe { (self.0)(x, w, y) }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    pub(super) fn row(x: &[f32; 256], w: &Weights, y: &mut [f32; 8]) {
        use crate::decode::x86::transpose;
        // SAFETY: y contains eight floats. The transpose checks all reads.
        let mut sums = unsafe { _mm256_loadu_ps(y.as_ptr()) };
        for (i, factors) in x.as_chunks::<8>().0.iter().enumerate() {
            let weights = transpose(w.as_flattened(), 256, i * 8);
            for (v, &a) in weights.into_iter().zip(factors) {
                sums = _mm256_add_ps(sums, _mm256_mul_ps(v, _mm256_set1_ps(a)));
            }
        }
        // SAFETY: store exactly eight floats into y.
        unsafe { _mm256_storeu_ps(y.as_mut_ptr(), sums) };
    }

    // Share each broadcast across two 16-token vectors. AVX-512 has
    // enough registers for all sixteen independent running sums.
    #[target_feature(enable = "avx512f")]
    pub(super) fn paired(x: &Inputs<32>, w: &Weights, y: &mut Sums<32>) {
        // SAFETY: Each row holds two complete 16-lane vectors.
        unsafe {
            let mut sums = y.each_ref().map(|r| {
                [
                    _mm512_loadu_ps(r.as_ptr()),
                    _mm512_loadu_ps(r.as_ptr().add(16)),
                ]
            });
            for (i, row) in x.iter().enumerate() {
                let a = _mm512_loadu_ps(row.as_ptr());
                let b = _mm512_loadu_ps(row.as_ptr().add(16));
                for col in 0..8 {
                    let v = _mm512_set1_ps(w[col][i]);
                    sums[col][0] = _mm512_add_ps(sums[col][0], _mm512_mul_ps(a, v));
                    sums[col][1] = _mm512_add_ps(sums[col][1], _mm512_mul_ps(b, v));
                }
            }
            for (row, [a, b]) in y.iter_mut().zip(sums) {
                _mm512_storeu_ps(row.as_mut_ptr(), a);
                _mm512_storeu_ps(row.as_mut_ptr().add(16), b);
            }
        }
    }

    macro_rules! kernel {
        ($name:ident, $isa:literal, $width:literal, $load:ident, $set:ident,
         $add:ident, $mul:ident, $store:ident) => {
            #[target_feature(enable = $isa)]
            pub(super) fn $name<const R: usize>(x: &Inputs<R>, w: &Weights, y: &mut Sums<R>) {
                debug_assert!(R.is_multiple_of($width));
                for lane in (0..R).step_by($width) {
                    // SAFETY: 8 or 16 contiguous lanes fit in every input
                    // and output row. Unaligned moves require no padding.
                    unsafe {
                        let mut sums = y.each_ref().map(|row| $load(row.as_ptr().add(lane)));
                        for (i, a) in x.iter().enumerate() {
                            let values = $load(a.as_ptr().add(lane));
                            for col in 0..8 {
                                sums[col] = $add(sums[col], $mul(values, $set(w[col][i])));
                            }
                        }
                        for (row, sum) in y.iter_mut().zip(sums) {
                            $store(row.as_mut_ptr().add(lane), sum);
                        }
                    }
                }
            }
        };
    }
    kernel!(
        wide,
        "avx512f",
        16,
        _mm512_loadu_ps,
        _mm512_set1_ps,
        _mm512_add_ps,
        _mm512_mul_ps,
        _mm512_storeu_ps
    );
    kernel!(
        narrow,
        "avx2",
        8,
        _mm256_loadu_ps,
        _mm256_set1_ps,
        _mm256_add_ps,
        _mm256_mul_ps,
        _mm256_storeu_ps
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordered_avx2_tiles_require_complete_vectors_and_the_selected_isa() {
        let isa = SimdIsa::Avx2;
        assert!(OrderedKTile::<0>::avx2_for_isa(isa).is_none());
        assert!(OrderedKTile::<7>::avx2_for_isa(isa).is_none());
        assert!(OrderedKTile::<17>::avx2_for_isa(isa).is_none());
        assert!(OrderedKTile::<40>::avx2_for_isa(isa).is_none());
        assert!(OrderedKTile::<32>::avx2_for_isa(SimdIsa::Neon).is_none());
        assert!(OrderedKTile::<32>::avx2_for_isa(SimdIsa::Avx512).is_none());
        let supported = OrderedKTile::for_isa(isa).is_some();
        assert_eq!(OrderedKTile::<8>::avx2_for_isa(isa).is_some(), supported);
        assert_eq!(OrderedKTile::<24>::avx2_for_isa(isa).is_some(), supported);
        assert_eq!(OrderedKTile::<32>::avx2_for_isa(isa).is_some(), supported);
    }
}
