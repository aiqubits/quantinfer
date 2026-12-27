//! Exact BF16 panels for a shared table or a standalone output head.
//! Logical elements remain F32. CPU kernels access the same physical panels.
use super::{DType, Shape, Storage, Strides, Tensor};
use std::sync::{Arc, OnceLock};

pub const TIED_PANEL: usize = 128;

#[derive(Debug, Clone)]
pub struct TiedBf16 {
    panels: Arc<Vec<u16>>,
    vocabulary: usize,
    hidden: usize,
    head: bool,
    flat: OnceLock<Vec<f32>>,
}

impl TiedBf16 {
    pub(super) fn len(&self) -> usize {
        self.panels.len()
    }

    pub(super) fn logical(&self) -> &[f32] {
        self.flat.get_or_init(|| {
            let mut out = vec![0.; self.len()];
            for (block, panel) in self
                .panels
                .chunks_exact(TIED_PANEL * self.hidden)
                .enumerate()
            {
                for (k, row) in panel.as_chunks::<TIED_PANEL>().0.iter().enumerate() {
                    for (lane, &bits) in row.iter().enumerate() {
                        let v = block * TIED_PANEL + lane;
                        let index = if self.head {
                            k * self.vocabulary + v
                        } else {
                            v * self.hidden + k
                        };
                        out[index] = f32::from_bits(u32::from(bits) << 16);
                    }
                }
            }
            out
        })
    }

    pub(super) fn logical_mut(&mut self) -> &mut [f32] {
        self.logical();
        self.flat.get_mut().expect("materialized tied weight")
    }
}

impl Tensor {
    /// Take ownership of a standalone output projection in physical
    /// [vocabulary / TIED_PANEL, hidden, TIED_PANEL] order. It has no
    /// associated embedding. Logical access materializes [hidden, vocabulary].
    pub fn from_bf16_head_panels(
        hidden: usize,
        vocabulary: usize,
        panels: Vec<u16>,
    ) -> crate::Result<Self> {
        let shape = Shape::new(vec![hidden, vocabulary])?;
        if !vocabulary.is_multiple_of(TIED_PANEL) || panels.len() != shape.num_elements()? {
            return Err(crate::CoreError::InvalidShape(
                "inconsistent BF16 output panels".into(),
            ));
        }
        Ok(Self {
            storage: Storage::TiedBf16(TiedBf16 {
                panels: Arc::new(panels),
                vocabulary,
                hidden,
                head: true,
                flat: OnceLock::new(),
            }),
            dtype: DType::F32,
            strides: Strides::row_major(&shape),
            shape,
            device: super::Device::Cpu,
        })
    }

    /// Replace an embedding and return its transpose only when every value
    /// round-trips bit for bit. Neither tensor is changed on a miss.
    pub fn try_tied_bf16(&mut self) -> Option<Self> {
        let &[vocabulary, hidden] = self.shape.dims() else {
            return None;
        };
        if !vocabulary.is_multiple_of(TIED_PANEL)
            || !matches!(self.storage, Storage::F32(_) | Storage::SharedF32(_))
        {
            return None;
        }
        let original = self.as_f32().ok()?;
        if original
            .iter()
            .any(|v| v.to_bits() & 0xffff != 0 || !v.is_finite())
        {
            return None;
        }
        let mut packed = vec![0u16; original.len()];
        for (table, panel) in original
            .chunks_exact(TIED_PANEL * hidden)
            .zip(packed.chunks_exact_mut(TIED_PANEL * hidden))
        {
            // Eight source streams fit in the L1 working set, and each store
            // writes 16 contiguous bytes instead of one strided element.
            for (group, src) in table.chunks_exact(8 * hidden).enumerate() {
                let mut rows = src.chunks_exact(hidden);
                let rows: [&[f32]; 8] = std::array::from_fn(|_| rows.next().unwrap());
                let lane = group * 8;
                for (k, dst) in panel.as_chunks_mut::<TIED_PANEL>().0.iter_mut().enumerate() {
                    let bits: [u16; 8] =
                        std::array::from_fn(|i| (rows[i][k].to_bits() >> 16) as u16);
                    dst[lane..lane + 8].copy_from_slice(&bits);
                }
            }
        }
        let embedding = TiedBf16 {
            panels: Arc::new(packed),
            vocabulary,
            hidden,
            head: false,
            flat: OnceLock::new(),
        };
        let head = TiedBf16 {
            head: true,
            ..embedding.clone()
        };
        self.storage = Storage::TiedBf16(embedding);
        let shape = Shape::from(vec![hidden, vocabulary]);
        Some(Self {
            storage: Storage::TiedBf16(head),
            dtype: DType::F32,
            strides: Strides::row_major(&shape),
            shape,
            device: self.device,
        })
    }

    /// Physical [vocabulary / 128, hidden, 128] panels. Suppress them after
    /// mutation, materialization, reshaping or a request for the other view.
    pub fn tied_bf16_panels(&self, head: bool) -> Option<&[u16]> {
        let Storage::TiedBf16(view) = &self.storage else {
            return None;
        };
        let shape = if head {
            [view.hidden, view.vocabulary]
        } else {
            [view.vocabulary, view.hidden]
        };
        (view.head == head && self.shape.dims() == shape && view.flat.get().is_none())
            .then_some(view.panels.as_slice())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn independent_panel_heads_validate_shape_and_detach_on_mutation() {
        for (k, n) in [(0, 128), (1, 127), (usize::MAX, 256), (1, 256)] {
            assert!(Tensor::from_bf16_head_panels(k, n, vec![0; 128]).is_err());
        }
        let mut head = Tensor::from_bf16_head_panels(3, 256, (0..768).collect()).unwrap();
        assert!(head.tied_bf16_panels(false).is_none());
        assert_eq!(head.shape().dims(), [3, 256]);
        let original = head.clone();
        let flat = head.as_f32_mut().unwrap();
        assert_eq!(flat[256 + 128].to_bits(), (384 + 128) << 16);
        flat[256 + 128] = 3.;
        assert!(head.tied_bf16_panels(true).is_none());
        assert_eq!(original.tied_bf16_panels(true).unwrap()[512], 512);
        assert_ne!(original.as_f32().unwrap()[384], 3.);
    }

    #[test]
    fn tied_panels_are_lossless_and_keep_views_independent() {
        let (v, k) = (256, 37);
        let mut data: Vec<_> = (0..v * k).map(|i| (i % 71) as f32 - 32.).collect();
        data[0] = -0.;
        data[k + 3] = f32::from_bits(0x0001_0000);
        let mut emb = Tensor::from_f32(vec![v, k], data.clone()).unwrap();
        let mut head = emb.try_tied_bf16().unwrap();
        let original = head.clone();
        let p = emb.tied_bf16_panels(false).unwrap();
        assert_eq!(p.as_ptr(), head.tied_bf16_panels(true).unwrap().as_ptr());
        assert_eq!(std::mem::size_of_val(p), v * k * 2);
        assert!(head.tied_bf16_panels(false).is_none());
        assert!(head
            .reshape(vec![k * v])
            .unwrap()
            .tied_bf16_panels(true)
            .is_none());
        assert!(head.shared_transpose_f32().is_err());
        for (i, &value) in data.iter().enumerate() {
            assert_eq!(value.to_bits(), emb.as_f32().unwrap()[i].to_bits());
            assert_eq!(
                value.to_bits(),
                head.as_f32().unwrap()[(i % k) * v + i / k].to_bits()
            );
        }
        head.as_f32_mut().unwrap()[0] = 111.;
        emb.as_f32_mut().unwrap()[0] = 222.;
        assert_eq!(head.as_f32().unwrap()[0], 111.);
        assert!(head.tied_bf16_panels(true).is_none());
        assert!(original.tied_bf16_panels(true).is_some());
        assert_eq!(original.as_f32().unwrap()[0].to_bits(), (-0f32).to_bits());
    }

    #[test]
    fn inexact_non_finite_and_incomplete_tables_are_unchanged() {
        for (v, last) in [(128, 1.00001), (128, f32::INFINITY), (129, 1.)] {
            let mut data = vec![0.; v];
            data[v - 1] = last;
            let mut emb = Tensor::from_f32(vec![v, 1], data.clone()).unwrap();
            assert!(emb.try_tied_bf16().is_none());
            assert_eq!(emb.as_f32().unwrap(), data);
            assert!(emb.shared_transpose_f32().is_ok());
        }
    }
}
