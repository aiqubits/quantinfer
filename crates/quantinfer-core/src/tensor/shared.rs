//! Shared F32 storage with a compatibility materialization for a transpose.
use std::sync::{Arc, OnceLock};

/// Created by `Tensor::shared_transpose_f32`; logical data remains row-major.
#[derive(Debug, Clone)]
pub struct SharedF32Transpose {
    pub(super) values: Arc<Vec<f32>>,
    pub(super) source_rows: usize,
    pub(super) source_columns: usize,
    row_major: OnceLock<Vec<f32>>,
}

impl SharedF32Transpose {
    pub(super) fn new(values: Arc<Vec<f32>>, rows: usize, columns: usize) -> Self {
        Self {
            values,
            source_rows: rows,
            source_columns: columns,
            row_major: OnceLock::new(),
        }
    }

    pub(super) fn source(&self) -> Option<&[f32]> {
        self.row_major
            .get()
            .is_none()
            .then(|| self.values.as_slice())
    }

    pub(super) fn row_major(&self) -> &[f32] {
        self.row_major.get_or_init(|| self.materialize())
    }

    pub(super) fn row_major_mut(&mut self) -> &mut [f32] {
        self.row_major();
        self.row_major.get_mut().expect("materialized transpose")
    }

    fn materialize(&self) -> Vec<f32> {
        let mut output = vec![0.0; self.values.len()];
        for row in 0..self.source_rows {
            for column in 0..self.source_columns {
                output[column * self.source_rows + row] =
                    self.values[row * self.source_columns + column];
            }
        }
        output
    }
}

#[cfg(test)]
mod tests {
    use crate::Tensor;

    #[test]
    fn shared_transpose_keeps_logical_flat_access_and_independent_mutations() {
        let mut source = Tensor::from_f32(vec![2, 3], vec![1., 2., 3., 4., 5., 6.]).unwrap();
        let mut transposed = source.shared_transpose_f32().unwrap();
        assert_eq!(transposed.shape().dims(), &[3, 2]);
        assert_eq!(
            transposed.shared_transpose_source_f32().unwrap(),
            &[1., 2., 3., 4., 5., 6.]
        );
        let clone = transposed.clone();
        source.as_f32_mut().unwrap()[0] = 9.;
        assert_eq!(transposed.shared_transpose_source_f32().unwrap()[0], 1.);
        assert_eq!(transposed.as_f32().unwrap(), &[1., 4., 2., 5., 3., 6.]);
        assert!(transposed.shared_transpose_source_f32().is_none());
        transposed.as_f32_mut().unwrap()[0] = 7.;
        assert_eq!(source.as_f32().unwrap()[0], 9.);
        assert_eq!(clone.as_f32().unwrap()[0], 1.);
        assert_eq!(
            transposed,
            Tensor::from_f32(vec![3, 2], vec![7., 4., 2., 5., 3., 6.]).unwrap()
        );
    }

    #[test]
    fn reshaped_lazy_transpose_preserves_logical_row_order() {
        let mut source = Tensor::from_f32(vec![2, 3], vec![1., 2., 3., 4., 5., 6.]).unwrap();
        let transposed = source.shared_transpose_f32().unwrap();
        let reshaped = transposed.reshape(vec![1, 6]).unwrap();
        assert!(reshaped.shared_transpose_source_f32().is_none());
        assert_eq!(reshaped.as_f32().unwrap(), &[1., 4., 2., 5., 3., 6.]);
        assert!(transposed.shared_transpose_source_f32().is_some());
    }
}
