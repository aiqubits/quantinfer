//! Request-local key/value cache storage.

use quantinfer_core::{Shape, Tensor};

use crate::{Result, RuntimeError};
pub(crate) mod pages;
mod storage;
pub use storage::KvStorage;
pub(crate) use storage::KvValues;

#[derive(Debug, Clone)]
pub(crate) struct LayerKvCache {
    pub(crate) keys: KvValues,
    pub(crate) values: KvValues,
    pub(crate) sequence_length: usize,
}

/// Per-layer KV storage and attention scratch space for single-sequence inference.
/// Cloning preserves the history and storage policy. Temporary attention and
/// unpacking buffers are request-local and start empty in the new cache.
#[derive(Debug)]
pub struct KvCache {
    pub(crate) layers: Vec<LayerKvCache>,
    pub(crate) attention_scores: Vec<f32>,
    pub(crate) max_sequence_length: usize,
    pub(crate) num_key_value_heads: usize,
    pub(crate) head_dim: usize,
    storage: KvStorage,
    pub(crate) decoded_keys: Vec<f32>,
    pub(crate) decoded_values: Vec<f32>,
}

impl Clone for KvCache {
    fn clone(&self) -> Self {
        Self {
            layers: self.layers.clone(),
            attention_scores: Vec::new(),
            max_sequence_length: self.max_sequence_length,
            num_key_value_heads: self.num_key_value_heads,
            head_dim: self.head_dim,
            storage: self.storage,
            decoded_keys: Vec::new(),
            decoded_values: Vec::new(),
        }
    }
}

impl KvCache {
    pub fn new(
        num_layers: usize,
        max_sequence_length: usize,
        num_key_value_heads: usize,
        head_dim: usize,
    ) -> Result<Self> {
        if num_layers == 0 || max_sequence_length == 0 || num_key_value_heads == 0 || head_dim == 0
        {
            return Err(RuntimeError::InvalidInput(
                "KV cache dimensions must be greater than zero".to_owned(),
            ));
        }
        max_sequence_length
            .checked_mul(num_key_value_heads)
            .and_then(|value| value.checked_mul(head_dim))
            .and_then(|value| value.checked_mul(num_layers))
            .and_then(|value| value.checked_mul(2 * std::mem::size_of::<f32>()))
            .ok_or_else(|| {
                RuntimeError::InvalidInput("KV cache dimensions overflow usize".to_owned())
            })?;
        Ok(Self {
            layers: (0..num_layers)
                .map(|_| LayerKvCache {
                    keys: KvValues::new(KvStorage::F32),
                    values: KvValues::new(KvStorage::F32),
                    sequence_length: 0,
                })
                .collect(),
            attention_scores: Vec::new(),
            max_sequence_length,
            num_key_value_heads,
            head_dim,
            storage: KvStorage::F32,
            decoded_keys: Vec::new(),
            decoded_values: Vec::new(),
        })
    }

    pub fn storage(&self) -> KvStorage {
        self.storage
    }

    /// Change physical storage only while empty, releasing any previous capacity.
    pub fn set_storage(&mut self, storage: KvStorage) -> Result<()> {
        storage.storage_bytes(self.head_dim)?;
        if self.storage == storage {
            return Ok(());
        }
        if self
            .layers
            .iter()
            .any(|l| l.sequence_length != 0 || l.keys.len() != 0 || l.values.len() != 0)
        {
            return Err(RuntimeError::InvalidInput(
                "KV storage can only change on an empty cache".into(),
            ));
        }
        for layer in &mut self.layers {
            layer.keys = KvValues::new(storage);
            layer.values = KvValues::new(storage);
        }
        self.decoded_keys = Vec::new();
        self.decoded_values = Vec::new();
        self.storage = storage;
        Ok(())
    }

    /// Enable request-local F32 pages. Clones share pages until a write.
    /// Dense storage remains the default. Page boundaries are whole tokens.
    pub fn set_page_tokens(&mut self, tokens: usize) -> Result<()> {
        if self.storage != KvStorage::F32
            || tokens == 0
            || self.layers.iter().any(|l| l.sequence_length != 0)
        {
            return Err(RuntimeError::InvalidInput(
                "KV paging requires a positive page size and an empty F32 cache".into(),
            ));
        }
        let size = tokens.min(self.max_sequence_length) * self.num_key_value_heads * self.head_dim;
        for layer in &mut self.layers {
            layer.keys = KvValues::Paged(pages::Pages::new(size));
            layer.values = KvValues::Paged(pages::Pages::new(size));
        }
        Ok(())
    }

    pub fn sequence_length(&self, layer: usize) -> Result<usize> {
        self.layers
            .get(layer)
            .map(|cache| cache.sequence_length)
            .ok_or_else(|| RuntimeError::InvalidInput("KV layer index is out of bounds".to_owned()))
    }

    pub(crate) fn validate_layout(
        &self,
        layers: usize,
        num_key_value_heads: usize,
        head_dim: usize,
    ) -> Result<usize> {
        if self.layers.len() != layers
            || self.num_key_value_heads != num_key_value_heads
            || self.head_dim != head_dim
        {
            return Err(RuntimeError::InvalidInput(
                "KV cache layout differs from model".to_owned(),
            ));
        }
        let sequence_length = self.sequence_length(0)?;
        if self
            .layers
            .iter()
            .any(|layer| layer.sequence_length != sequence_length)
        {
            return Err(RuntimeError::InvalidInput(
                "KV cache layers have different sequence lengths".to_owned(),
            ));
        }
        Ok(sequence_length)
    }

    /// Best-effort reservation for an empty dense F32 cache. On memory
    /// pressure, leave the remaining vectors to normal checked growth.
    pub(crate) fn reserve_dense_prefill(&mut self) {
        // Construction checked the product for all layers and both K and V.
        let limit = self.max_sequence_length * self.num_key_value_heads * self.head_dim;
        for layer in &mut self.layers {
            for buffer in [&mut layer.keys, &mut layer.values] {
                if !matches!(buffer, KvValues::F32(_)) || buffer.reserve(limit, limit).is_err() {
                    return;
                }
            }
        }
    }

    pub fn append(&mut self, layer: usize, key: &Tensor, value: &Tensor) -> Result<()> {
        match key.shape().dims() {
            &[tokens, heads, dim] if value.shape() == key.shape() => {
                self.append_rows(layer, [tokens, heads, dim], key.as_f32()?, value.as_f32()?)
            }
            _ => Err(RuntimeError::InvalidInput(
                "KV tensors must have shape [tokens, num_kv_heads, head_dim]".to_owned(),
            )),
        }
    }

    /// Append a validated token slice without first materializing two tensors.
    pub(crate) fn append_rows(
        &mut self,
        layer: usize,
        [tokens, heads, dim]: [usize; 3],
        key_values: &[f32],
        value_values: &[f32],
    ) -> Result<()> {
        let layer_cache = self.layers.get_mut(layer).ok_or_else(|| {
            RuntimeError::InvalidInput("KV layer index is out of bounds".to_owned())
        })?;
        if heads != self.num_key_value_heads
            || dim != self.head_dim
            || tokens == 0
            || key_values.len() != value_values.len()
            || tokens
                .checked_mul(self.num_key_value_heads)
                .and_then(|n| n.checked_mul(self.head_dim))
                != Some(key_values.len())
        {
            return Err(RuntimeError::InvalidInput("incomplete KV rows".into()));
        }
        let new_length = layer_cache
            .sequence_length
            .checked_add(tokens)
            .ok_or_else(|| {
                RuntimeError::InvalidInput("KV cache sequence length overflows usize".to_owned())
            })?;
        if new_length > self.max_sequence_length {
            return Err(RuntimeError::InvalidInput(
                "KV cache capacity is smaller than the requested sequence".to_owned(),
            ));
        }
        layer_cache.keys.validate_append(key_values)?;
        layer_cache.values.validate_append(value_values)?;
        let width = self
            .num_key_value_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| RuntimeError::InvalidInput("KV row width overflows usize".into()))?;
        let required = new_length.checked_mul(width).ok_or_else(|| {
            RuntimeError::InvalidInput("KV allocation size overflows usize".into())
        })?;
        let maximum = self
            .max_sequence_length
            .checked_mul(width)
            .ok_or_else(|| RuntimeError::InvalidInput("KV capacity overflows usize".into()))?;
        // Vec's ordinary amortized growth can exceed a non-power-of-two context
        // budget. Keep growth bounded, while retaining geometric reuse below it.
        for values in [&mut layer_cache.keys, &mut layer_cache.values] {
            values.reserve(required, maximum)?;
        }
        layer_cache.keys.extend_from_slice(key_values);
        layer_cache.values.extend_from_slice(value_values);
        layer_cache.sequence_length = new_length;
        Ok(())
    }

    /// Materialize the keys used by attention. For Qwen3 Q8_0 with 128-wide
    /// heads these include the per-rotary-pair balancing applied after RoPE.
    pub fn keys(&self, layer: usize) -> Result<Tensor> {
        self.tensor_for(layer, true)
    }

    pub fn values(&self, layer: usize) -> Result<Tensor> {
        self.tensor_for(layer, false)
    }

    pub fn key_values(&self, layer: usize) -> Result<&[f32]> {
        let layer_cache = self.layers.get(layer).ok_or_else(|| {
            RuntimeError::InvalidInput("KV layer index is out of bounds".to_owned())
        })?;
        layer_cache.keys.as_f32()
    }

    pub fn value_values(&self, layer: usize) -> Result<&[f32]> {
        let layer_cache = self.layers.get(layer).ok_or_else(|| {
            RuntimeError::InvalidInput("KV layer index is out of bounds".to_owned())
        })?;
        layer_cache.values.as_f32()
    }

    fn tensor_for(&self, layer: usize, keys: bool) -> Result<Tensor> {
        let layer_cache = self.layers.get(layer).ok_or_else(|| {
            RuntimeError::InvalidInput("KV layer index is out of bounds".to_owned())
        })?;
        let values = if keys {
            &layer_cache.keys
        } else {
            &layer_cache.values
        };
        Ok(Tensor::from_f32(
            Shape::from(vec![
                layer_cache.sequence_length,
                self.num_key_value_heads,
                self.head_dim,
            ]),
            values.decoded(),
        )?)
    }

    pub fn clear(&mut self) {
        self.attention_scores.clear();
        self.decoded_keys.clear();
        self.decoded_values.clear();
        for layer in &mut self.layers {
            layer.keys.clear();
            layer.values.clear();
            layer.sequence_length = 0;
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|layer| layer.keys.memory_bytes() + layer.values.memory_bytes())
            .sum()
    }

    /// Actual retained key/value allocations; excludes attention scratch.
    pub fn allocated_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|layer| layer.keys.allocated_bytes() + layer.values.allocated_bytes())
            .sum()
    }

    pub fn workspace_allocated_bytes(&self) -> usize {
        (self.attention_scores.capacity()
            + self.decoded_keys.capacity()
            + self.decoded_values.capacity())
            * std::mem::size_of::<f32>()
    }

    /// Configured logical key/value limit, rather than current Vec allocations.
    pub fn capacity_bytes(&self) -> usize {
        let elements = self.layers.len()
            * self.max_sequence_length
            * self.num_key_value_heads
            * self.head_dim
            * 2;
        self.storage
            .storage_bytes(elements)
            .expect("validated head dimension and F32 capacity")
    }
}

#[cfg(test)]
mod tests {
    use super::KvCache;
    use quantinfer_core::Tensor;

    #[test]
    fn dense_prefill_reservation_leaves_compact_and_paged_caches_lazy() {
        use super::KvStorage;
        for storage in [KvStorage::F16, KvStorage::Q8_0, KvStorage::F32] {
            let mut cache = KvCache::new(2, 66, 1, 32).unwrap();
            if storage == KvStorage::F32 {
                cache.set_page_tokens(16).unwrap();
            } else {
                cache.set_storage(storage).unwrap();
            }
            cache.reserve_dense_prefill();
            assert_eq!(cache.memory_bytes(), 0);
            assert_eq!(cache.allocated_bytes(), 0);
            cache
                .append_rows(0, [1, 1, 32], &[0.; 32], &[1.; 32])
                .unwrap();
            assert!(cache.allocated_bytes() < cache.capacity_bytes());
        }
    }

    #[test]
    fn borrowed_kv_requires_complete_matching_rows_before_mutating_the_cache() {
        let mut cache = KvCache::new(1, 4, 2, 4).unwrap();
        let row = [1.; 8];
        for (dims, k, v) in [
            ([1, 1, 8], 8, 8),
            ([1, 2, 4], 8, 7),
            ([1, 2, 4], 7, 7),
            ([0, 2, 4], 0, 0),
            ([usize::MAX, 2, 4], 8, 8),
        ] {
            assert!(cache.append_rows(0, dims, &row[..k], &row[..v]).is_err());
            assert_eq!(cache.sequence_length(0).unwrap(), 0);
            assert_eq!(cache.allocated_bytes(), 0);
        }
        cache.append_rows(0, [1, 2, 4], &row, &row).unwrap();
        assert_eq!(cache.sequence_length(0).unwrap(), 1);
    }

    #[test]
    fn rejects_partially_advanced_kv_layers() {
        let mut cache = KvCache::new(2, 4, 1, 2).unwrap();
        let kv = Tensor::from_f32(vec![1, 1, 2], vec![0.0, 0.0]).unwrap();
        cache.append(0, &kv, &kv).unwrap();
        assert!(cache.validate_layout(2, 1, 2).is_err());
    }

    #[test]
    fn non_power_of_two_context_does_not_overallocate_its_kv_budget() {
        let mut cache = KvCache::new(2, 13, 1, 4).unwrap();
        let kv = Tensor::from_f32(vec![1, 1, 4], vec![1.0; 4]).unwrap();
        assert_eq!(cache.allocated_bytes(), 0);
        for position in 1..=13 {
            for layer in 0..2 {
                cache.append(layer, &kv, &kv).unwrap();
            }
            assert_eq!(cache.memory_bytes(), position * 2 * 4 * 2 * 4);
            assert!(cache.allocated_bytes() >= cache.memory_bytes());
            assert!(cache.allocated_bytes() <= cache.capacity_bytes());
        }
        let allocated = cache.allocated_bytes();
        assert_eq!(allocated, cache.capacity_bytes());
        assert!(cache.append(0, &kv, &kv).is_err());
        assert_eq!(cache.sequence_length(0).unwrap(), 13);
        cache.clear();
        assert_eq!(cache.memory_bytes(), 0);
        assert_eq!(cache.allocated_bytes(), allocated);
    }

    #[test]
    fn f16_is_physical_half_storage_with_explicit_decoded_views_and_bounded_growth() {
        let mut cache = KvCache::new(2, 13, 1, 4).unwrap();
        let float_capacity = cache.capacity_bytes();
        cache.set_storage(super::KvStorage::F16).unwrap();
        assert_eq!(cache.capacity_bytes() * 2, float_capacity);
        let row = Tensor::from_f32(vec![1, 1, 4], vec![1.0008, -1.0008, 0.0, 65504.0]).unwrap();
        for position in 1..=13 {
            for layer in 0..2 {
                cache.append(layer, &row, &row).unwrap();
            }
            assert_eq!(cache.memory_bytes(), position * 2 * 4 * 2 * 2);
            assert!(cache.allocated_bytes() <= cache.capacity_bytes());
        }
        assert_eq!(
            &cache.keys(0).unwrap().as_f32().unwrap()[..4],
            &[1.0009766, -1.0009766, 0.0, 65504.0]
        );
        assert!(cache.key_values(0).is_err());
        assert!(cache.set_storage(super::KvStorage::F32).is_err());
        let cloned = cache.clone();
        assert_eq!(cloned.values(1).unwrap(), cache.values(1).unwrap());
        cache.clear();
        cache.set_storage(super::KvStorage::F32).unwrap();
        assert_eq!(cache.allocated_bytes(), 0);
        assert_eq!(cache.capacity_bytes(), float_capacity);
    }

    #[test]
    fn q8_capacity_includes_scales_and_preserves_atomic_append() {
        use super::KvStorage;
        let mut small = KvCache::new(1, 13, 2, 16).unwrap();
        assert!(small.set_storage(KvStorage::Q8_0).is_err());
        assert_eq!(small.storage(), KvStorage::F32);
        assert!(KvStorage::Q8_0.storage_bytes(usize::MAX - 31).is_err());
        let mut cache = KvCache::new(1, 13, 1, 64).unwrap();
        let f32_limit = cache.capacity_bytes();
        cache.set_storage(KvStorage::Q8_0).unwrap();
        assert!(cache.set_page_tokens(4).is_err());
        assert_eq!(cache.capacity_bytes() * 32, f32_limit * 9);
        let mut data = vec![0.; 64];
        data[..4].copy_from_slice(&[-127., -1.5, 0.5, 127.]);
        data[32] = f32::from_bits(1);
        let row = Tensor::from_f32(vec![1, 1, 64], data.clone()).unwrap();
        for pos in 1..=13 {
            cache.append(0, &row, &row).unwrap();
            assert_eq!(cache.memory_bytes(), pos * 2 * 2 * 36);
            assert!(cache.allocated_bytes() <= cache.capacity_bytes());
            if pos == 13 {
                break;
            }
            for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                data[63] = value;
                let invalid = Tensor::from_f32(vec![1, 1, 64], data.clone()).unwrap();
                assert!(cache.append(0, &row, &invalid).is_err());
                assert!(cache.append(0, &invalid, &row).is_err());
                assert_eq!(cache.sequence_length(0).unwrap(), pos);
                assert_eq!(cache.memory_bytes(), pos * 2 * 2 * 36);
            }
        }
        assert!(cache.append(0, &row, &row).is_err());
        assert!(cache.key_values(0).is_err());
        assert!(cache.set_storage(KvStorage::F16).is_err());
        let keys = cache.keys(0).unwrap();
        assert_eq!(&keys.as_f32().unwrap()[..4], &[-127., -2., 1., 127.]);
        assert_eq!(keys.as_f32().unwrap()[32], f32::from_bits(1));
        let clone = cache.clone();
        cache.clear();
        assert_eq!(clone.values(0).unwrap(), keys);
        assert_eq!(cache.memory_bytes(), 0);
        let mut data = vec![0.; 64];
        data[0] = -f32::MAX;
        data[1] = f32::MAX;
        let extreme = Tensor::from_f32(vec![1, 1, 64], data).unwrap();
        cache.append(0, &extreme, &extreme).unwrap();
        assert!(cache
            .values(0)
            .unwrap()
            .as_f32()
            .unwrap()
            .iter()
            .all(|x| x.is_finite()));
        cache.clear();
        cache.set_storage(KvStorage::F32).unwrap();
        assert_eq!(cache.allocated_bytes(), 0);
    }

    #[test]
    fn f16_overflow_does_not_append_either_half_of_a_kv_pair() {
        let mut cache = KvCache::new(1, 4, 1, 1).unwrap();
        cache.set_storage(super::KvStorage::F16).unwrap();
        let key = Tensor::from_f32(vec![1, 1, 1], vec![1.0]).unwrap();
        let bad = Tensor::from_f32(vec![1, 1, 1], vec![70000.0]).unwrap();
        assert!(cache.append(0, &key, &bad).is_err());
        assert_eq!(cache.sequence_length(0).unwrap(), 0);
        assert_eq!(cache.memory_bytes(), 0);
        cache.append(0, &key, &key).unwrap();
        assert_eq!(cache.sequence_length(0).unwrap(), 1);
    }

    #[test]
    fn compact_preflight_checks_every_lane_before_reserving_or_mutating_either_side() {
        use super::KvStorage;
        for storage in [KvStorage::F16, KvStorage::Q8_0] {
            let mut cache = KvCache::new(1, 3, 1, 64).unwrap();
            cache.set_storage(storage).unwrap();
            let mut good = [1.; 64];
            let peak = if storage == KvStorage::F16 {
                65_520.0_f32.next_down()
            } else {
                f32::MAX
            };
            good[0] = peak;
            good[63] = -peak;
            let shape = [1, 1, 64];
            cache.append_rows(0, shape, &good, &good).unwrap();
            let before = cache.keys(0).unwrap();
            let allocated = cache.allocated_bytes();
            for invalid in [
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::NAN,
                f32::from_bits(0xff80_0001),
                65_520.0,
                -65_520.0,
            ] {
                if storage == KvStorage::Q8_0 && invalid.is_finite() {
                    continue;
                }
                for lane in 0..64 {
                    let mut bad = good;
                    bad[lane] = invalid;
                    assert!(cache.append_rows(0, shape, &bad, &good).is_err());
                    assert!(cache.append_rows(0, shape, &good, &bad).is_err());
                }
            }
            assert_eq!(cache.sequence_length(0).unwrap(), 1);
            assert_eq!(cache.allocated_bytes(), allocated);
            assert_eq!(cache.keys(0).unwrap(), before);
            assert_eq!(cache.values(0).unwrap(), before);
        }
    }

    #[test]
    fn f16_slice_conversion_preserves_subnormals_ties_and_signed_zero() {
        let mut cache = KvCache::new(1, 1, 1, 8).unwrap();
        cache.set_storage(super::KvStorage::F16).unwrap();
        let subnormal = 2.0_f32.powi(-24);
        let row = Tensor::from_f32(
            vec![1, 1, 8],
            vec![
                subnormal,
                subnormal / 2.0,
                1.0 + 2.0_f32.powi(-11),
                1.0 + 3.0 * 2.0_f32.powi(-11),
                -0.0,
                65519.0,
                -65519.0,
                1.0 / 3.0,
            ],
        )
        .unwrap();
        cache.append(0, &row, &row).unwrap();
        let expected = [
            subnormal,
            0.0,
            1.0,
            1.001_953_1,
            -0.0,
            65504.0,
            -65504.0,
            0.333_251_95,
        ];
        let actual = cache.keys(0).unwrap();
        assert_eq!(
            actual
                .as_f32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            expected.map(f32::to_bits)
        );
    }
}
