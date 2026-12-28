//! Optional Linux AMX-INT8 prefill on the same dynamic Q8 blocks as VNNI.
//! All dimensions and zero points are fixed by the packed GGML Q4 contract.
use crate::vnni::ActivationQ8;
use quantinfer_core::{PackedQ4_0Block, Q4Panel};

const M: usize = 16;
const N: usize = 16;
const K: usize = 32;

const _: () = {
    assert!(size_of::<ActivationQ8>() == 40);
    assert!(std::mem::offset_of!(ActivationQ8, correction) == 32);
    assert!(std::mem::offset_of!(ActivationQ8, scale) == 36);
    assert!(size_of::<Q4Panel>() == 320);
    assert!(std::mem::offset_of!(Q4Panel, scales) == 256);
};

unsafe extern "C" {
    fn qi_amx_output(
        a: *const ActivationQ8,
        b: *const Q4Panel,
        out: *mut f32,
        blocks: usize,
        columns: usize,
    );
    fn qi_amx_int8_available() -> std::ffi::c_int;
    fn qi_amx_dots(a: *const i8, b: *const u8, out: *mut i32, count: usize);
}

/// Check hardware support and request Linux tile-state permission once
/// on this thread. Workers must still check before executing instructions.
pub fn amx_int8_available() -> bool {
    thread_local! {
        // SAFETY: this only checks CPUID and requests the Linux XSTATE
        // permission. It is compiled without an AMX target attribute.
        static SUPPORTED:bool=unsafe{qi_amx_int8_available()!=0};
    }
    SUPPORTED.with(|x| *x)
}

/// Decline before touching the result if hardware/OS support is missing.
pub fn amx_panel(a: &[ActivationQ8], b: &[PackedQ4_0Block], out: &mut [f32]) -> bool {
    if !valid(a, b, out) || !amx_int8_available() {
        return false;
    }
    panel(a, b, out, |left, right, dst| {
        // SAFETY: the calling thread passed the AMX and XSTATE checks. Tile
        // buffers have fixed sizes 512, 512 and 1024 bytes, with no aliasing.
        unsafe { qi_amx_dots(left.as_ptr(), right.as_ptr(), dst.as_mut_ptr(), 1) };
    });
    true
}

/// Compute sixteen rows directly from resident VNNI panels. No second
/// weight layout is required for decode or when a worker lacks permission.
pub fn amx_output_panel(a: &[ActivationQ8], b: &[Q4Panel], out: &mut [f32]) -> bool {
    if a.is_empty()
        || !a.len().is_multiple_of(M)
        || out.is_empty()
        || !out.len().is_multiple_of(M * N)
        || (a.len() / M).checked_mul(out.len() / (M * N)) != Some(b.len())
        || !amx_int8_available()
    {
        return false;
    }
    if std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
    {
        // SAFETY: AMX, tile permission and AVX-512F/BW were checked on this
        // worker. The nonaliasing slices above contain exactly 16*blocks
        // inputs, columns/16*blocks panels and 16*columns outputs.
        unsafe {
            qi_amx_output(
                a.as_ptr(),
                b.as_ptr(),
                out.as_mut_ptr(),
                a.len() / M,
                out.len() / M,
            );
        }
        return true;
    }
    output_panel(a, b, out, |left, right, dst| {
        assert_eq!(left.len(), right.len());
        assert_eq!(left.len(), dst.len());
        // SAFETY: the calling thread has tile permission. Each slice has
        // count contiguous non-aliasing buffers of 512, 512 or 1024 bytes.
        unsafe {
            qi_amx_dots(
                left.as_flattened().as_ptr(),
                right.as_flattened().as_ptr(),
                dst.as_flattened_mut().as_mut_ptr(),
                left.len(),
            )
        };
    });
    true
}

fn output_panel(
    a: &[ActivationQ8],
    b: &[Q4Panel],
    out: &mut [f32],
    dot: impl Fn(&[[i8; M * K]], &[[u8; N * K]], &mut [[i32; M * N]]),
) {
    const BATCH: usize = 4;
    let blocks = a.len() / M;
    let columns = out.len() / M;
    let mut left = [[0i8; M * K]; BATCH];
    let mut right = [[0u8; N * K]; BATCH];
    let mut dst = [[0i32; M * N]; BATCH];
    out.fill(0.);
    for k in (0..blocks).step_by(BATCH) {
        let count = (blocks - k).min(BATCH);
        for (offset, tile) in left[..count].iter_mut().enumerate() {
            for (row, data) in tile.as_chunks_mut::<K>().0.iter_mut().enumerate() {
                *data = a[row * blocks + k + offset].bytes;
            }
        }
        for (index, panels) in b.chunks_exact(blocks).enumerate() {
            let group = &panels[k..k + count];
            for (tile, panel) in right.iter_mut().zip(group) {
                // Each nibble plane is already in AMX four-byte dot order.
                let (lo, hi) = tile.split_at_mut(N * K / 2);
                for (i, &byte) in panel.groups.as_flattened().iter().enumerate() {
                    lo[i] = byte & 15;
                    hi[i] = byte >> 4;
                }
            }
            dot(&left[..count], &right[..count], &mut dst[..count]);
            for (row, result) in out.chunks_exact_mut(columns).enumerate() {
                let sums = &mut result[index * N..][..N];
                for (offset, w) in group.iter().enumerate() {
                    let x = &a[row * blocks + k + offset];
                    let product = &dst[offset][row * N..][..N];
                    for c in 0..N {
                        sums[c] += (product[c] - x.correction) as f32 * (x.scale * w.scales[c]);
                    }
                }
            }
        }
    }
}

fn valid(a: &[ActivationQ8], b: &[PackedQ4_0Block], out: &[f32]) -> bool {
    !a.is_empty()
        && a.len().is_multiple_of(M)
        && !out.is_empty()
        && out.len().is_multiple_of(M * N)
        && (a.len() / M).checked_mul(out.len() / M) == Some(b.len())
}

fn panel(
    a: &[ActivationQ8],
    b: &[PackedQ4_0Block],
    out: &mut [f32],
    dot: impl Fn(&[i8; M * K], &[u8; N * K], &mut [i32; M * N]),
) {
    let blocks = a.len() / M;
    let columns = out.len() / M;
    for start in (0..columns).step_by(N) {
        let mut sums = [0.; M * N];
        for k in 0..blocks {
            let mut left = [0i8; M * K];
            let mut right = [0u8; N * K];
            let mut dst = [0i32; M * N];
            for (row, data) in left.as_chunks_mut::<K>().0.iter_mut().enumerate() {
                *data = a[row * blocks + k].bytes;
            }
            for col in 0..N {
                let w = &b[(start + col) * blocks + k];
                for i in 0..K {
                    right[(i / 4) * N * 4 + col * 4 + i % 4] = w.code(i);
                }
            }
            dot(&left, &right, &mut dst);
            for row in 0..M {
                let x = &a[row * blocks + k];
                for col in 0..N {
                    let w = &b[(start + col) * blocks + k];
                    let i = row * N + col;
                    sums[i] += (dst[i] - x.correction) as f32 * (x.scale * w.scale);
                }
            }
        }
        for (row, data) in sums.as_chunks::<N>().0.iter().enumerate() {
            let j = row * columns + start;
            out[j..j + N].copy_from_slice(data);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn interleaved_batches_match_raw_dots_including_short_final_batch() {
        use quantinfer_core::{PackedQuantizedTensor4, Q4OutputPanels};
        for blocks in [1, 2, 3, 4, 5, 10, 31, 32, 33, 63, 64, 65, 96, 97] {
            let a: Vec<_> = (0..M * blocks)
                .map(|r| {
                    ActivationQ8::quantize(&std::array::from_fn(|i| match r % 9 {
                        0 => 0.,
                        1 => 127.,
                        2 => -127.,
                        _ => ((r * 37 + i * 7) % 71) as f32 / 13. - 3.,
                    }))
                    .unwrap()
                })
                .collect();
            let weights = PackedQuantizedTensor4::from_blocks(
                vec![blocks * K, N * 3],
                (0..N * 3 * blocks)
                    .map(|r| PackedQ4_0Block {
                        scale: ((r % 83) as f32 - 43.) / 257.,
                        values: match (r / blocks) % 8 {
                            0 => [0; 16],
                            1 => [0xff; 16],
                            2 => [0x0f; 16],
                            _ => std::array::from_fn(|i| (r * 47 + i * 101) as u8),
                        },
                    })
                    .collect(),
            )
            .unwrap();
            let packed = Q4OutputPanels::pack(&weights).unwrap();
            let b = packed.panels();
            let mut simulated = vec![f32::NAN; M * N * 3];
            output_panel(&a, b, &mut simulated, |left, right, dst| {
                for ((x, w), y) in left.iter().zip(right).zip(dst) {
                    for r in 0..M {
                        for c in 0..N {
                            y[r * N + c] = (0..K)
                                .map(|k| {
                                    i32::from(x[r * K + k])
                                        * i32::from(w[k / 4 * N * 4 + c * 4 + k % 4])
                                })
                                .sum();
                        }
                    }
                }
            });
            for r in 0..M {
                for c in 0..3 * N {
                    let mut expected = 0f32;
                    for k in 0..blocks {
                        let x = &a[r * blocks + k];
                        let w = &weights.blocks()[c * blocks + k];
                        let raw: i32 = (0..K)
                            .map(|i| i32::from(x.bytes[i]) * (i32::from(w.code(i)) - 8))
                            .sum();
                        expected += raw as f32 * (x.scale * w.scale);
                    }
                    assert_eq!(expected.to_bits(), simulated[r * N * 3 + c].to_bits());
                }
            }
            let mut actual = vec![1.; simulated.len()];
            assert!(!amx_output_panel(&a, &b[1..], &mut actual));
            assert!(!amx_output_panel(&a[1..], b, &mut actual));
            assert!(!amx_output_panel(&a, b, &mut actual[1..]));
            assert!(actual.iter().all(|x| *x == 1.));
            let ran = amx_output_panel(&a, b, &mut actual);
            assert_eq!(ran, amx_int8_available());
            if ran {
                assert!(actual
                    .iter()
                    .zip(simulated)
                    .all(|(x, y)| x.to_bits() == y.to_bits()));
            } else {
                assert!(actual.iter().all(|x| *x == 1.));
            }
        }
    }

    #[test]
    fn amx_tile_layout_matches_integer_dot_and_declines_without_os_support() {
        let a: Vec<_> = (0..M * 3)
            .map(|r| {
                ActivationQ8::quantize(&std::array::from_fn(|i| {
                    ((r * 37 + i * 7) % 71) as f32 / 13. - 3.
                }))
                .unwrap()
            })
            .collect();
        let b: Vec<_> = (0..N * 2 * 3)
            .map(|r| PackedQ4_0Block {
                scale: (r as f32 - 43.) / 257.,
                values: std::array::from_fn(|i| (r * 47 + i * 101) as u8),
            })
            .collect();
        let mut simulated = vec![0.; M * N * 2];
        panel(&a, &b, &mut simulated, |x, w, y| {
            for r in 0..M {
                for c in 0..N {
                    for k in 0..K {
                        y[r * N + c] +=
                            i32::from(x[r * K + k]) * i32::from(w[k / 4 * N * 4 + c * 4 + k % 4]);
                    }
                }
            }
        });
        for r in 0..M {
            for c in 0..2 * N {
                let mut expected = 0.;
                for k in 0..3 {
                    let x = &a[r * 3 + k];
                    let w = &b[c * 3 + k];
                    let raw = (0..K)
                        .map(|j| i32::from(x.bytes[j]) * (i32::from(w.code(j)) - 8))
                        .sum::<i32>();
                    expected += raw as f32 * (x.scale * w.scale);
                }
                assert_eq!(expected.to_bits(), simulated[r * N * 2 + c].to_bits());
            }
        }
        let mut actual = vec![1.; simulated.len()];
        assert!(!amx_panel(&a[..a.len() - 1], &b, &mut actual));
        let ran = amx_panel(&a, &b, &mut actual);
        assert_eq!(ran, amx_int8_available());
        if ran {
            for (x, y) in actual.iter().zip(simulated) {
                assert_eq!(x.to_bits(), y.to_bits());
            }
            println!("verified native AMX-INT8");
        } else {
            assert!(actual.iter().all(|x| *x == 1.));
            println!("AMX unavailable, verified tile layout and safe decline");
        }
    }
}
