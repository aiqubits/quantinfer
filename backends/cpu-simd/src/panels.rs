//! GGML output-row GEMM and GEMV. Each SIMD lane owns one output channel.
//! The strict kernel matches the 16,8,4,2,1 tree of QuantizedDot. VNNI only
//! runs for explicitly quantized inputs and corrects unsigned Q4 zero points.
use super::{ActivationQ8, SimdIsa};
use quantinfer_core::Q4Panel;

type Kernel = unsafe fn(&[f32], &[ActivationQ8], &[Q4Panel], &mut [f32], usize);
#[derive(Clone, Copy)]
pub struct PanelKernel {
    run: Kernel,
    quantized: bool,
    pub lanes: usize,
}

impl PanelKernel {
    pub fn select(isa: SimdIsa, quantized: bool) -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        if isa != SimdIsa::Neon && std::arch::is_x86_feature_detected!("avx2") {
            let wide = isa == SimdIsa::Avx512 && std::arch::is_x86_feature_detected!("avx512f");
            let (run, lanes): (Kernel, _) = if quantized {
                if wide && std::arch::is_x86_feature_detected!("avx512vnni") {
                    (x86::dot512, 16)
                } else if std::arch::is_x86_feature_detected!("avxvnni") {
                    (x86::dot256, 8)
                } else {
                    return None;
                }
            } else if wide {
                (x86::strict512, 16)
            } else {
                (x86::strict256, 8)
            };
            return Some(Self {
                run,
                quantized,
                lanes,
            });
        }
        let _ = (isa, quantized);
        None
    }

    /// A caller can split a single row over disjoint output panel ranges.
    pub fn apply(
        &self,
        x: &[f32],
        a: &[ActivationQ8],
        panels: &[Q4Panel],
        dst: &mut [f32],
        rows: usize,
    ) {
        assert!((1..=4).contains(&rows) && !dst.is_empty() && dst.len().is_multiple_of(16 * rows));
        let cols = dst.len() / rows;
        let n = cols / 16;
        assert!(!panels.is_empty() && panels.len().is_multiple_of(n));
        let blocks = panels.len() / n;
        assert_eq!(
            blocks.checked_mul(rows).and_then(|v| v.checked_mul(32)),
            Some(x.len())
        );
        assert_eq!(a.len(), if self.quantized { x.len() / 32 } else { 0 });
        // SAFETY: select checked the ISA. Only complete input blocks, panels
        // and output rows can reach the kernels. No buffers alias dst.
        unsafe { (self.run)(x, a, panels, dst, rows) };
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    macro_rules! strict {
        ($name:ident,$isa:literal,$width:literal,$load:ident,$set:ident,$seti:ident,
         $shr:ident,$and:ident,$sub:ident,$cvt:ident,$mul:ident,$add:ident,$loadf:ident,$store:ident) => {
            #[target_feature(enable=$isa)]
            pub(super) fn $name(x:&[f32], _a:&[ActivationQ8], panels:&[Q4Panel], dst:&mut[f32], rows:usize) {
                let columns=dst.len()/rows;
                let blocks=x.len()/rows/32;
                let mask=$seti(15);
                let bias=$seti(8);
                for (group, weights) in panels.chunks_exact(blocks).enumerate() {
                    for lane in (0..16).step_by($width) {
                        let mut sums=[$set(0.);4];
                        for (k,w) in weights.iter().enumerate() {
                            // SAFETY: each group spans sixteen 32-bit words. The
                            // offset is 0 or 8 words for AVX2 and 0 for AVX512.
                            let packed=w.groups.each_ref().map(|g|unsafe{$load(g.as_ptr().add(lane*4).cast())});
                            let scale=unsafe{$loadf(w.scales.as_ptr().add(lane))};
                            let mut partial=[[$set(0.);4];4];
                            macro_rules! step {
                                ($i:literal) => {{
                                    // Avoid horizontal reductions: codes at offsets
                                    // i and i+16 occupy the same packed byte.
                                    let values=packed.map(|word|{
                                        let lo=$cvt($sub($and($shr::<{$i*8}>(word),mask),bias));
                                        let hi=$cvt($sub($and($shr::<{$i*8+4}>(word),mask),bias));
                                        (lo,hi)
                                    });
                                    for (r,row) in partial[..rows].iter_mut().enumerate(){
                                        let base=(r*blocks+k)*32+$i;
                                        let term=|g:usize|{
                                            $add($mul($set(x[base+g*4]),values[g].0),
                                                 $mul($set(x[base+g*4+16]),values[g].1))
                                        };
                                        row[$i]=$add($add(term(0),term(2)),$add(term(1),term(3)));
                                    }
                                }}
                            }
                            step!(0);step!(1);step!(2);step!(3);
                            for (sum,t) in sums[..rows].iter_mut().zip(partial) {
                                let dot=$add($add(t[0],t[2]),$add(t[1],t[3]));
                                *sum=$add(*sum,$mul(dot,scale));
                            }
                        }
                        for (r,&sum) in sums[..rows].iter().enumerate() {
                            // SAFETY: the caller validated all complete 16-column panels.
                            unsafe{$store(dst.as_mut_ptr().add(r*columns+group*16+lane),sum)};
                        }
                    }
                }
            }
        }
    }
    strict!(
        strict256,
        "avx2",
        8,
        _mm256_loadu_si256,
        _mm256_set1_ps,
        _mm256_set1_epi32,
        _mm256_srli_epi32,
        _mm256_and_si256,
        _mm256_sub_epi32,
        _mm256_cvtepi32_ps,
        _mm256_mul_ps,
        _mm256_add_ps,
        _mm256_loadu_ps,
        _mm256_storeu_ps
    );
    strict!(
        strict512,
        "avx512f",
        16,
        _mm512_loadu_si512,
        _mm512_set1_ps,
        _mm512_set1_epi32,
        _mm512_srli_epi32,
        _mm512_and_si512,
        _mm512_sub_epi32,
        _mm512_cvtepi32_ps,
        _mm512_mul_ps,
        _mm512_add_ps,
        _mm512_loadu_ps,
        _mm512_storeu_ps
    );

    macro_rules! vnni {
        ($name:ident,$isa:literal,$width:literal,$load:ident,$set:ident,$seti:ident,
         $shr:ident,$and:ident,$dot:ident,$cvt:ident,$mul:ident,$add:ident,$loadf:ident,$store:ident) => {
            #[target_feature(enable=$isa)]
            pub(super) fn $name(
                _x: &[f32],
                a: &[ActivationQ8],
                panels: &[Q4Panel],
                dst: &mut [f32],
                rows: usize,
            ) {
                let columns = dst.len() / rows;
                let blocks = a.len() / rows;
                let mask = $seti(0x0f0f0f0f);
                for (group, weights) in panels.chunks_exact(blocks).enumerate() {
                    for lane in (0..16).step_by($width) {
                        let mut sums = [$set(0.); 4];
                        for (k, w) in weights.iter().enumerate() {
                            // SAFETY: each load spans 8 or 16 complete output lanes.
                            let scale = unsafe { $loadf(w.scales.as_ptr().add(lane)) };
                            let codes = w.groups.each_ref().map(|g| {
                                let word = unsafe { $load(g.as_ptr().add(lane * 4).cast()) };
                                ($and(word, mask), $and($shr::<4>(word), mask))
                            });
                            for (r, sum) in sums[..rows].iter_mut().enumerate() {
                                let x = &a[r * blocks + k];
                                let words = x.bytes.as_chunks::<4>().0;
                                let broadcast =
                                    |i: usize| $seti(i32::from_le_bytes(words[i].map(|v| v as u8)));
                                let mut acc = $seti(-x.correction);
                                for (g, &(low, high)) in codes.iter().enumerate() {
                                    acc = $dot(acc, low, broadcast(g));
                                    acc = $dot(acc, high, broadcast(g + 4));
                                }
                                *sum = $add(*sum, $mul($cvt(acc), $mul(scale, $set(x.scale))));
                            }
                        }
                        for (r, &sum) in sums[..rows].iter().enumerate() {
                            // SAFETY: complete row and complete output panel.
                            unsafe {
                                $store(dst.as_mut_ptr().add(r * columns + group * 16 + lane), sum)
                            };
                        }
                    }
                }
            }
        };
    }
    vnni!(
        dot256,
        "avx2,avxvnni",
        8,
        _mm256_loadu_si256,
        _mm256_set1_ps,
        _mm256_set1_epi32,
        _mm256_srli_epi32,
        _mm256_and_si256,
        _mm256_dpbusd_avx_epi32,
        _mm256_cvtepi32_ps,
        _mm256_mul_ps,
        _mm256_add_ps,
        _mm256_loadu_ps,
        _mm256_storeu_ps
    );
    vnni!(
        dot512,
        "avx512f,avx512vnni",
        16,
        _mm512_loadu_si512,
        _mm512_set1_ps,
        _mm512_set1_epi32,
        _mm512_srli_epi32,
        _mm512_and_si512,
        _mm512_dpbusd_epi32,
        _mm512_cvtepi32_ps,
        _mm512_mul_ps,
        _mm512_add_ps,
        _mm512_loadu_ps,
        _mm512_storeu_ps
    );
}
