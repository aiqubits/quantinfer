use crate::calibrated::{layer::Layer, model, packing};
use quantinfer::{kernel::KernelBackend, model::TensorRole};
use quantinfer_adapter_awq::{AwqCalibration, AwqClippingPlan, AwqProvider, AwqScalePlan};
use quantinfer_backend_cpu::CpuScalar;
use quantinfer_core::Tensor;
use quantinfer_quant::{QuantizationError, QuantizationProvider};
use serde_json::{json, Value};
use std::mem::size_of;
use TensorRole::*;

#[derive(Clone, Copy)]
enum Block {
    Attention,
    FeedForward,
    Linear,
}

impl Block {
    fn quantized_companions(self) -> &'static [TensorRole] {
        match self {
            Self::Attention => &[OutputProjection],
            Self::FeedForward => &[DownProjection],
            Self::Linear => &[],
        }
    }
}

impl Layer<'_> {
    fn evaluate(&self, input: &Tensor, block: Block, linear: &Tensor) -> Result<Tensor, String> {
        match block {
            Block::Attention => self.attention(input, None),
            Block::FeedForward => self.ffn(input, None),
            Block::Linear => CpuScalar::new()
                .matmul(input, linear)
                .map_err(|e| e.to_string()),
        }
    }

    fn search(
        &mut self,
        provider: &AwqProvider,
        roles: &[TensorRole],
        input: &[Tensor],
        block: Block,
    ) -> Result<AwqScalePlan, String> {
        let originals: Vec<_> = roles
            .iter()
            .map(|&r| self.weight(r).cloned())
            .collect::<Result<_, _>>()?;
        let weights: Vec<_> = originals.iter().collect();
        let width = originals[0].shape().dims()[0];
        let bytes = width
            .checked_mul(size_of::<f64>())
            .ok_or("AWQ statistics overflow")?;
        let mut statistics = AwqCalibration::new(width, bytes).map_err(|e| e.to_string())?;
        for x in input {
            statistics.observe_rows(x).map_err(|e| e.to_string())?;
        }
        let companions: Vec<_> = block
            .quantized_companions()
            .iter()
            .filter(|role| !roles.contains(role))
            .map(|&role| Ok((role, self.weight(role)?.clone())))
            .collect::<Result<_, String>>()?;
        if !companions.is_empty() {
            let elements = originals
                .iter()
                .chain(companions.iter().map(|(_, w)| w))
                .try_fold(0usize, |sum, w| {
                    sum.checked_add(w.shape().num_elements().map_err(|e| e.to_string())?)
                        .ok_or_else(|| "AWQ scale context size overflows".to_owned())
                })?;
            let outputs = input.iter().try_fold(0usize, |sum, x| {
                sum.checked_add(x.shape().num_elements().map_err(|e| e.to_string())?)
                    .ok_or_else(|| "AWQ scale context outputs overflow".to_owned())
            })?;
            let workspace = elements
                .checked_mul(24)
                .and_then(|n| outputs.checked_mul(16)?.checked_add(n))
                .ok_or("AWQ scale context workspace overflows")?;
            if workspace > provider.options().maximum_workspace_bytes {
                return Err("AWQ scale context exceeds workspace budget".into());
            }
        }
        let reference: Vec<_> = input
            .iter()
            .map(|x| self.evaluate(x, block, &originals[0]))
            .collect::<Result<_, _>>()?;
        let result = (|| {
            // Scale candidates must see the packed companion used by the
            // eventual block, rather than an unquantized downstream weight.
            for (role, weight) in &companions {
                let packed = provider
                    .quantize_transformed(weight)
                    .map_err(|e| e.to_string())?;
                model::replace_projection(
                    self.model,
                    self.index,
                    *role,
                    packing::runtime_weight(packed)?,
                )?;
            }
            provider
                .search_scales(&weights, &statistics, |candidate| {
                    let evaluate = || -> Result<f64, String> {
                        let linear = if matches!(block, Block::Linear) {
                            candidate
                                .into_iter()
                                .next()
                                .ok_or("AWQ candidate has no projection")?
                        } else {
                            for (&role, weight) in roles.iter().zip(candidate) {
                                self.set_weight(role, weight)?;
                            }
                            // The block path reads the temporary weights from the model.
                            return self.mean_loss(input, &reference, block, &originals[0]);
                        };
                        self.mean_loss(input, &reference, block, &linear)
                    };
                    evaluate().map_err(QuantizationError::InvalidInput)
                })
                .map_err(|e| format!("AWQ layer {} {roles:?} scale search: {e}", self.index))
        })();
        if !matches!(block, Block::Linear) {
            for (&role, original) in roles.iter().zip(originals) {
                self.set_weight(role, original)?;
            }
        }
        for (role, original) in companions {
            self.set_weight(role, original)?;
        }
        result
    }

    fn search_gqa_output(
        &mut self,
        provider: &AwqProvider,
        input: &[Tensor],
        observed: &[Tensor],
        head_dim: usize,
        repeats: usize,
    ) -> Result<AwqScalePlan, String> {
        let roles = [
            QueryProjection,
            KeyProjection,
            ValueProjection,
            OutputProjection,
        ];
        let width = self.weight(OutputProjection)?.shape().dims()[0];
        let elements = roles.iter().try_fold(0usize, |sum, &role| {
            sum.checked_add(
                self.weight(role)?
                    .shape()
                    .num_elements()
                    .map_err(|e| e.to_string())?,
            )
            .ok_or_else(|| "AWQ GQA weights overflow".to_owned())
        })?;
        let outputs = input.iter().try_fold(0usize, |sum, x| {
            sum.checked_add(x.shape().num_elements().map_err(|e| e.to_string())?)
                .ok_or_else(|| "AWQ GQA outputs overflow".to_owned())
        })?;
        let intermediate = input.iter().try_fold(0usize, |sum, x| {
            let &[rows, _] = x.shape().dims() else {
                return Err("AWQ GQA input must be a matrix".to_owned());
            };
            rows.checked_mul(width)
                .and_then(|n| sum.checked_add(n))
                .ok_or_else(|| "AWQ GQA activations overflow".to_owned())
        })?;
        let workspace = elements
            .checked_mul(24)
            .and_then(|n| outputs.checked_mul(16)?.checked_add(n))
            .and_then(|n| intermediate.checked_mul(16)?.checked_add(n))
            .ok_or("AWQ GQA context workspace overflows")?;
        if workspace > provider.options().maximum_workspace_bytes {
            return Err("AWQ GQA context exceeds workspace budget".into());
        }
        let originals: Vec<_> = roles
            .iter()
            .map(|&r| self.weight(r).cloned())
            .collect::<Result<_, _>>()?;
        let reference = self.block_reference(input, Block::Attention)?;
        let bytes = width
            .checked_mul(size_of::<f64>())
            .ok_or("AWQ GQA statistics overflow")?;
        let mut statistics = AwqCalibration::new(width, bytes).map_err(|e| e.to_string())?;
        for x in observed {
            statistics.observe_rows(x).map_err(|e| e.to_string())?;
        }
        statistics
            .share_repeated_head_channels(head_dim, repeats)
            .map_err(|e| e.to_string())?;
        let result = (|| {
            for (&role, weight) in roles[..2].iter().zip(&originals) {
                let packed = provider
                    .quantize_transformed(weight)
                    .map_err(|e| e.to_string())?;
                model::replace_projection(
                    self.model,
                    self.index,
                    role,
                    packing::runtime_weight(packed)?,
                )?;
            }
            provider
                .search_scales_with_quantized_weights(&[&originals[3]], &statistics, |candidate| {
                    let evaluate = || -> Result<f64, String> {
                        let value =
                            gqa_value_weight(&originals[2], candidate.scales(), head_dim, repeats)?;
                        let value = provider
                            .quantize_transformed(&value)
                            .map_err(|e| e.to_string())?;
                        let output = candidate
                            .into_quantized_weights()
                            .into_iter()
                            .next()
                            .ok_or("AWQ GQA candidate has no output projection")?;
                        for (role, packed) in [(ValueProjection, value), (OutputProjection, output)]
                        {
                            model::replace_projection(
                                self.model,
                                self.index,
                                role,
                                packing::runtime_weight(packed)?,
                            )?;
                        }
                        self.mean_loss(input, &reference, Block::Attention, &originals[3])
                    };
                    evaluate().map_err(QuantizationError::InvalidInput)
                })
                .map_err(|e| format!("AWQ layer {} GQA output scale search: {e}", self.index))
        })();
        for (&role, weight) in roles.iter().zip(originals) {
            self.set_weight(role, weight)?;
        }
        result
    }

    fn search_down(
        &mut self,
        provider: &AwqProvider,
        input: &[Tensor],
        observed: &[Tensor],
    ) -> Result<AwqScalePlan, String> {
        let roles = [GateProjection, UpProjection, DownProjection];
        let elements = roles.iter().try_fold(0usize, |sum, &role| {
            sum.checked_add(
                self.weight(role)?
                    .shape()
                    .num_elements()
                    .map_err(|e| e.to_string())?,
            )
            .ok_or_else(|| "AWQ Down context weights overflow".to_owned())
        })?;
        let outputs = input.iter().try_fold(0usize, |sum, tensor| {
            sum.checked_add(tensor.shape().num_elements().map_err(|e| e.to_string())?)
                .ok_or_else(|| "AWQ Down context outputs overflow".to_owned())
        })?;
        let intermediate = self
            .weight(UpProjection)?
            .shape()
            .dims()
            .get(1)
            .copied()
            .ok_or("AWQ Up projection must be a matrix")?;
        let intermediates = input.iter().try_fold(0usize, |sum, tensor| {
            let dimensions = tensor.shape().dims();
            if dimensions.len() != 2 {
                return Err("AWQ Down context input must be a matrix".to_owned());
            }
            dimensions[0]
                .checked_mul(intermediate)
                .and_then(|n| sum.checked_add(n))
                .ok_or_else(|| "AWQ Down context intermediates overflow".to_owned())
        })?;
        let workspace = elements
            .checked_mul(24)
            .and_then(|n| outputs.checked_mul(16)?.checked_add(n))
            .and_then(|n| intermediates.checked_mul(16)?.checked_add(n))
            .ok_or("AWQ Down context workspace overflows")?;
        if workspace > provider.options().maximum_workspace_bytes {
            return Err("AWQ Down context exceeds workspace budget".into());
        }
        let originals: Vec<_> = roles
            .iter()
            .map(|&role| self.weight(role).cloned())
            .collect::<Result<_, _>>()?;
        let reference = self.block_reference(input, Block::FeedForward)?;
        let width = originals[2].shape().dims()[0];
        let statistics_bytes = width
            .checked_mul(size_of::<f64>())
            .ok_or("AWQ Down statistics overflow")?;
        let mut statistics =
            AwqCalibration::new(width, statistics_bytes).map_err(|e| e.to_string())?;
        for tensor in observed {
            statistics.observe_rows(tensor).map_err(|e| e.to_string())?;
        }
        let result = (|| {
            let gate = provider
                .quantize_transformed(&originals[0])
                .map_err(|e| e.to_string())?;
            model::replace_projection(
                self.model,
                self.index,
                GateProjection,
                packing::runtime_weight(gate)?,
            )?;
            provider
                .search_scales_with_quantized_weights(&[&originals[2]], &statistics, |candidate| {
                    let evaluate = || -> Result<f64, String> {
                        // Folding Down input scales also changes the Up tensor's
                        // quantization. Score the complete stored-grid FFN.
                        let up = candidate
                            .output_weight(&originals[1])
                            .map_err(|e| e.to_string())?;
                        let up = provider
                            .quantize_transformed(&up)
                            .map_err(|e| e.to_string())?;
                        let down = candidate
                            .into_quantized_weights()
                            .into_iter()
                            .next()
                            .ok_or("AWQ Down candidate has no projection")?;
                        for (role, packed) in [(UpProjection, up), (DownProjection, down)] {
                            model::replace_projection(
                                self.model,
                                self.index,
                                role,
                                packing::runtime_weight(packed)?,
                            )?;
                        }
                        self.mean_loss(input, &reference, Block::FeedForward, &originals[2])
                    };
                    evaluate().map_err(QuantizationError::InvalidInput)
                })
                .map_err(|e| format!("AWQ layer {} Down context search: {e}", self.index))
        })();
        for (&role, weight) in roles.iter().zip(originals) {
            self.set_weight(role, weight)?;
        }
        result
    }

    fn mean_loss(
        &self,
        input: &[Tensor],
        reference: &[Tensor],
        block: Block,
        linear: &Tensor,
    ) -> Result<f64, String> {
        let mut squared = 0.0;
        let mut count = 0usize;
        for (x, expected) in input.iter().zip(reference) {
            let actual = self.evaluate(x, block, linear)?;
            if actual.shape() != expected.shape() {
                return Err("AWQ block output shape changed".into());
            }
            let values = actual.as_f32().map_err(|e| e.to_string())?;
            let expected = expected.as_f32().map_err(|e| e.to_string())?;
            count = count
                .checked_add(values.len())
                .ok_or("AWQ loss count overflows")?;
            squared += values
                .iter()
                .zip(expected)
                .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
                .sum::<f64>();
        }
        let loss = squared / count as f64;
        if !loss.is_finite() {
            return Err("AWQ block reconstruction loss is not finite".into());
        }
        Ok(loss)
    }

    fn fold(
        &mut self,
        roles: &[TensorRole],
        upstream: TensorRole,
        plan: &AwqScalePlan,
    ) -> Result<(), String> {
        match upstream {
            InputNormalization | PostAttentionNormalization => {
                let norm = self.norm(upstream)?;
                *norm = plan.normalization(norm).map_err(|e| e.to_string())?;
            }
            UpProjection | ValueProjection => {
                let adjusted = plan
                    .output_weight(self.weight(upstream)?)
                    .map_err(|e| e.to_string())?;
                self.set_weight(upstream, adjusted)?;
            }
            _ => return Err(format!("invalid AWQ upstream role {upstream:?}")),
        }
        for &role in roles {
            let adjusted = plan
                .input_weight(self.weight(role)?)
                .map_err(|e| e.to_string())?;
            self.set_weight(role, adjusted)?;
        }
        Ok(())
    }

    fn search_and_fold(
        &mut self,
        provider: &AwqProvider,
        roles: &[TensorRole],
        upstream: TensorRole,
        input: &[Tensor],
        block: Block,
    ) -> Result<Value, String> {
        let plan = self.search(provider, roles, input, block)?;
        self.fold(roles, upstream, &plan)?;
        Ok(
            json!({"layer":self.index,"roles":roles,"upstream":upstream,"ratio":plan.ratio,
            "loss":plan.loss,"candidate_losses":plan.candidate_losses,
            "quantized_companion_roles":block.quantized_companions()}),
        )
    }

    pub fn scale(
        &mut self,
        provider: &AwqProvider,
        hidden: &[Tensor],
    ) -> Result<Vec<Value>, String> {
        let mut records = Vec::with_capacity(4);
        let attention = self.normalized(InputNormalization, hidden)?;
        records.push(self.search_and_fold(
            provider,
            &[QueryProjection, KeyProjection, ValueProjection],
            InputNormalization,
            &attention,
            Block::Attention,
        )?);
        drop(attention);
        let attention = self.normalized(InputNormalization, hidden)?;
        // GQA shares V channels across several query heads. Use one scale per
        // shared KV dimension and compensate every corresponding O input.
        if self.weight(ValueProjection)?.shape().dims()[1]
            == self.weight(OutputProjection)?.shape().dims()[0]
        {
            let observed = self.observe(&attention, OutputProjection)?;
            records.push(self.search_and_fold(
                provider,
                &[OutputProjection],
                ValueProjection,
                &observed,
                Block::Linear,
            )?);
        } else {
            let head_dim = match &self.model {
                quantinfer::cpu::CpuModel::Qwen3(m) => m.config.effective_head_dim(),
                quantinfer::cpu::CpuModel::Llama(m) => m.config.effective_head_dim(),
            };
            let value_width = self.weight(ValueProjection)?.shape().dims()[1];
            let width = self.weight(OutputProjection)?.shape().dims()[0];
            let repeats = width
                .checked_div(value_width)
                .filter(|&n| n > 0 && width.is_multiple_of(value_width))
                .ok_or("AWQ GQA projection widths disagree")?;
            let observed = self.observe(&attention, OutputProjection)?;
            let plan =
                self.search_gqa_output(provider, &attention, &observed, head_dim, repeats)?;
            let value = gqa_value_weight(
                self.weight(ValueProjection)?,
                plan.scales(),
                head_dim,
                repeats,
            )?;
            let output = plan
                .input_weight(self.weight(OutputProjection)?)
                .map_err(|e| e.to_string())?;
            self.set_weight(ValueProjection, value)?;
            self.set_weight(OutputProjection, output)?;
            records.push(json!({
                "layer":self.index,"roles":[OutputProjection],"upstream":ValueProjection,
                "ratio":plan.ratio,"loss":plan.loss,"candidate_losses":plan.candidate_losses,
                "quantized_companion_roles":[QueryProjection,KeyProjection,ValueProjection],
                "objective":"quantized_grouped_query_attention","head_dim":head_dim,
                "query_heads_per_kv_head":repeats
            }));
        }
        let residual = self.ffn_residual(hidden, &attention)?;
        let feed_forward = self.normalized(PostAttentionNormalization, &residual)?;
        records.push(self.search_and_fold(
            provider,
            &[GateProjection, UpProjection],
            PostAttentionNormalization,
            &feed_forward,
            Block::FeedForward,
        )?);
        drop(feed_forward);
        let feed_forward = self.normalized(PostAttentionNormalization, &residual)?;
        let down = self.observe(&feed_forward, DownProjection)?;
        let plan = self.search_down(provider, &feed_forward, &down)?;
        self.fold(&[DownProjection], UpProjection, &plan)?;
        records.push(json!({
            "layer":self.index,"roles":[DownProjection],"upstream":UpProjection,
            "ratio":plan.ratio,"loss":plan.loss,"candidate_losses":plan.candidate_losses,
            "quantized_companion_roles":[GateProjection,UpProjection],
            "objective":"quantized_feed_forward"
        }));
        Ok(records)
    }

    pub fn clip(
        &mut self,
        provider: &AwqProvider,
        hidden: &[Tensor],
    ) -> Result<Vec<Value>, String> {
        let attention = self.normalized(InputNormalization, hidden)?;
        let output = self.observe(&attention, OutputProjection)?;
        let residual = self.ffn_residual(hidden, &attention)?;
        let feed_forward = self.normalized(PostAttentionNormalization, &residual)?;
        let down = self.observe(&feed_forward, DownProjection)?;
        let attention_roles = [
            QueryProjection,
            KeyProjection,
            ValueProjection,
            OutputProjection,
        ];
        let ffn_roles = [GateProjection, UpProjection, DownProjection];
        let roles: Vec<_> = attention_roles.into_iter().chain(ffn_roles).collect();
        let elements = roles.iter().try_fold(0usize, |sum, &role| {
            sum.checked_add(
                self.weight(role)?
                    .shape()
                    .num_elements()
                    .map_err(|e| e.to_string())?,
            )
            .ok_or_else(|| "AWQ block guard size overflows".to_owned())
        })?;
        // Include saved floating weights, temporary runtime weights/packing,
        // and both reference/output buffers. Model and observed inputs are
        // caller owned, as in the provider's other workspace bounds.
        let outputs = attention
            .iter()
            .chain(&feed_forward)
            .try_fold(0usize, |sum, x| {
                sum.checked_add(x.shape().num_elements().map_err(|e| e.to_string())?)
                    .ok_or_else(|| "AWQ block guard outputs overflow".to_owned())
            })?;
        let workspace = elements
            .checked_mul(24)
            .and_then(|n| outputs.checked_mul(16)?.checked_add(n))
            .ok_or("AWQ block guard workspace overflows")?;
        if workspace > provider.options().maximum_workspace_bytes {
            return Err("AWQ block guard exceeds workspace budget".into());
        }
        let originals: Vec<_> = roles
            .iter()
            .map(|&role| self.weight(role).cloned())
            .collect::<Result<_, _>>()?;
        let attention_reference = self.block_reference(&attention, Block::Attention)?;
        let ffn_reference = self.block_reference(&feed_forward, Block::FeedForward)?;
        let attention_before = self.quantized_block_loss(
            provider,
            &attention_roles,
            &attention,
            &attention_reference,
            Block::Attention,
        )?;
        let ffn_before = self.quantized_block_loss(
            provider,
            &ffn_roles,
            &feed_forward,
            &ffn_reference,
            Block::FeedForward,
        )?;
        // All observations above use the same transformed floating layer.
        // Projection guards alone omit nonlinear/coupled quantization errors.
        // Keep those guards and additionally check the fully quantized blocks.
        let mut records = Vec::with_capacity(5);
        for (roles, samples) in [
            (&[ValueProjection][..], &attention),
            (&[OutputProjection], &output),
            (&[GateProjection, UpProjection], &feed_forward),
            (&[DownProjection], &down),
        ] {
            let input = concatenate(samples)?;
            for &role in roles {
                let (plan, baseline_loss, candidate_loss, accepted) =
                    guarded_clipping(provider, self.weight(role)?, &input)
                        .map_err(|e| format!("AWQ layer {} {role:?} clipping: {e}", self.index))?;
                records.push(json!({"layer":self.index,"role":role,"rows":plan.calibration_rows,
                    "group_loss_before":plan.group_loss_before,"group_loss_after":plan.group_loss_after,
                    "projection_loss_before":baseline_loss,"projection_loss_candidate":candidate_loss,
                    "projection_clipping_accepted":accepted,
                    "clipping_applied":accepted}));
                if accepted {
                    self.set_weight(role, plan.weights)?;
                }
            }
        }
        let attention_candidate = self.quantized_block_loss(
            provider,
            &attention_roles,
            &attention,
            &attention_reference,
            Block::Attention,
        )?;
        let ffn_candidate = self.quantized_block_loss(
            provider,
            &ffn_roles,
            &feed_forward,
            &ffn_reference,
            Block::FeedForward,
        )?;
        for (range, block_roles, before, candidate, name) in [
            (
                0..2,
                &attention_roles[..],
                attention_before,
                attention_candidate,
                "attention",
            ),
            (
                2..5,
                &ffn_roles[..],
                ffn_before,
                ffn_candidate,
                "feed_forward",
            ),
        ] {
            let accepted = candidate <= before;
            if !accepted {
                for (&role, original) in roles.iter().zip(&originals) {
                    if block_roles.contains(&role) {
                        self.set_weight(role, original.clone())?;
                    }
                }
            }
            for row in &mut records[range] {
                row["block"] = json!(name);
                row["block_loss_before"] = json!(before);
                row["block_loss_candidate"] = json!(candidate);
                row["block_clipping_accepted"] = json!(accepted);
                row["clipping_applied"] =
                    json!(accepted && row["projection_clipping_accepted"] == true);
            }
        }
        Ok(records)
    }

    fn block_reference(&self, input: &[Tensor], block: Block) -> Result<Vec<Tensor>, String> {
        input.iter().map(|x| self.evaluate(x, block, x)).collect()
    }

    fn quantized_block_loss(
        &mut self,
        provider: &AwqProvider,
        roles: &[TensorRole],
        input: &[Tensor],
        reference: &[Tensor],
        block: Block,
    ) -> Result<f64, String> {
        let originals: Vec<_> = roles
            .iter()
            .map(|&role| self.weight(role).cloned())
            .collect::<Result<_, _>>()?;
        let result = (|| {
            for (&role, weight) in roles.iter().zip(&originals) {
                let packed = provider
                    .quantize_transformed(weight)
                    .map_err(|e| e.to_string())?;
                let weight = packing::runtime_weight(packed)?;
                model::replace_projection(self.model, self.index, role, weight)?;
            }
            self.mean_loss(input, reference, block, &originals[0])
        })();
        // Restore even when quantization or block evaluation fails.
        for (&role, weight) in roles.iter().zip(originals) {
            self.set_weight(role, weight)?;
        }
        result
    }
}

fn gqa_value_weight(
    weight: &Tensor,
    scales: &[f32],
    head_dim: usize,
    repeats: usize,
) -> Result<Tensor, String> {
    let &[rows, columns] = weight.shape().dims() else {
        return Err("AWQ GQA value weight must be a matrix".into());
    };
    let stride = head_dim
        .checked_mul(repeats)
        .filter(|&n| {
            n > 0
                && rows > 0
                && columns > 0
                && columns.is_multiple_of(head_dim)
                && columns.checked_mul(repeats) == Some(scales.len())
        })
        .ok_or("AWQ GQA value/scale dimensions disagree")?;
    if scales.iter().any(|s| !s.is_finite() || *s <= 0.) {
        return Err("AWQ GQA scales must be finite and positive".into());
    }
    for group in scales.chunks_exact(stride) {
        if group
            .chunks_exact(head_dim)
            .any(|head| head != &group[..head_dim])
        {
            return Err("AWQ GQA query heads must share their KV channel scales".into());
        }
    }
    let source = weight.as_f32().map_err(|e| e.to_string())?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(source.len())
        .map_err(|e| e.to_string())?;
    for (i, &value) in source.iter().enumerate() {
        let channel = i % columns;
        let value = value / scales[channel / head_dim * stride + channel % head_dim];
        if !value.is_finite() {
            return Err("AWQ GQA compensation exceeds finite F32".into());
        }
        values.push(value);
    }
    Tensor::from_f32(vec![rows, columns], values).map_err(|e| e.to_string())
}

fn guarded_clipping(
    provider: &AwqProvider,
    weight: &Tensor,
    input: &Tensor,
) -> Result<(AwqClippingPlan, f64, f64, bool), String> {
    let plan = provider
        .search_clipping(weight, input)
        .map_err(|e| e.to_string())?;
    let workspace = weight
        .shape()
        .num_elements()
        .map_err(|e| e.to_string())?
        .checked_mul(12)
        .and_then(|bytes| {
            input.shape().dims()[0]
                .checked_mul(weight.shape().dims()[1])?
                .checked_mul(8)?
                .checked_add(bytes)
        })
        .ok_or("AWQ complete projection workspace overflows")?;
    if workspace > provider.options().maximum_workspace_bytes {
        return Err("AWQ complete projection exceeds workspace budget".into());
    }
    // Group-local clipping omits cross-group error correlations. Reconstruct
    // the complete projection using final F16 scales before accepting it.
    let backend = CpuScalar::new();
    let reference = backend.matmul(input, weight).map_err(|e| e.to_string())?;
    let loss = |candidate: &Tensor| -> Result<f64, String> {
        let packed = provider
            .quantize_transformed(candidate)
            .map_err(|e| e.to_string())?;
        let restored = provider.dequantize(&packed).map_err(|e| e.to_string())?;
        let actual = backend
            .matmul(input, &restored)
            .map_err(|e| e.to_string())?;
        let values = actual.as_f32().map_err(|e| e.to_string())?;
        let expected = reference.as_f32().map_err(|e| e.to_string())?;
        let loss = values
            .iter()
            .zip(expected)
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
            .sum::<f64>()
            / values.len() as f64;
        if !loss.is_finite() {
            return Err("AWQ complete projection loss is not finite".into());
        }
        Ok(loss)
    };
    let baseline = loss(weight)?;
    let candidate = loss(&plan.weights)?;
    Ok((plan, baseline, candidate, candidate <= baseline))
}

fn concatenate(input: &[Tensor]) -> Result<Tensor, String> {
    let width = input
        .first()
        .ok_or("AWQ has no observations")?
        .shape()
        .dims()[1];
    let rows = input
        .iter()
        .try_fold(0usize, |sum, t| sum.checked_add(t.shape().dims()[0]))
        .ok_or("AWQ clipping row count overflows")?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(
            rows.checked_mul(width)
                .ok_or("AWQ clipping shape overflows")?,
        )
        .map_err(|e| e.to_string())?;
    for tensor in input {
        if tensor.shape().dims()[1] != width {
            return Err("AWQ clipping observation width changed".into());
        }
        values.extend_from_slice(tensor.as_f32().map_err(|e| e.to_string())?);
    }
    Tensor::from_f32(vec![rows, width], values).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use quantinfer_adapter_awq::AwqOptions;

    mod fixture {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/support/calibrated_fixture.rs"
        ));
    }

    fn gqa_output_fixture() -> (Vec<Tensor>, [Tensor; 4], Value) {
        let raw = include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/awq-gqa-output-scales/counterexample.f32"
        ));
        let meta: Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/awq-gqa-output-scales/counterexample.json"
        )))
        .unwrap();
        assert_eq!(quantinfer_format::sha256_hex(raw), meta["fixture_sha256"]);
        let values: Vec<_> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|x| f32::from_le_bytes(*x))
            .collect();
        let mut offset = 0;
        let mut matrix = |rows, columns| {
            let end = offset + rows * columns;
            let x = Tensor::from_f32(vec![rows, columns], values[offset..end].to_vec()).unwrap();
            offset = end;
            x
        };
        let input = vec![matrix(12, 64)];
        let originals = [
            matrix(64, 64),
            matrix(64, 16),
            matrix(64, 16),
            matrix(64, 64),
        ];
        assert_eq!(offset, values.len());
        (input, originals, meta)
    }

    #[test]
    fn shared_gqa_output_scales_preserve_float_attention_and_reduce_quantized_loss() {
        let (input, originals, meta) = gqa_output_fixture();
        let reader = quantinfer_format::GgufReader::open(fixture::model("qwen3", false)).unwrap();
        let mut model = quantinfer::cpu::CpuModel::from_gguf(&reader, None, None).unwrap();
        let mut layer = Layer {
            model: &mut model,
            index: 0,
            context: 32,
        };
        let roles = [
            QueryProjection,
            KeyProjection,
            ValueProjection,
            OutputProjection,
        ];
        for (&role, weight) in roles.iter().zip(&originals) {
            layer.set_weight(role, weight.clone()).unwrap();
        }
        let provider = AwqProvider::new(AwqOptions {
            grid_points: 40,
            ..Default::default()
        })
        .unwrap()
        .with_group_scale_refinement(true);
        let reference = layer.block_reference(&input, Block::Attention).unwrap();
        let observed = layer.observe(&input, OutputProjection).unwrap();
        let mut means = [0f64; 16];
        for row in observed[0].as_f32().unwrap().as_chunks::<64>().0 {
            for (channel, &x) in row.iter().enumerate() {
                let shared = channel / 32 * 8 + channel % 8;
                means[shared] += f64::from(x).abs() / 48.;
            }
        }
        let mut losses = Vec::new();
        for index in 0..40 {
            let s: Vec<_> = means
                .iter()
                .map(|x| x.powf(index as f64 / 40.).max(1e-4))
                .collect();
            let normalizer = (s.iter().copied().fold(f64::INFINITY, f64::min)
                * s.iter().copied().fold(0., f64::max))
            .sqrt();
            let s: Vec<_> = s.iter().map(|x| (x / normalizer) as f32).collect();
            let v = Tensor::from_f32(
                vec![64, 16],
                originals[2]
                    .as_f32()
                    .unwrap()
                    .iter()
                    .enumerate()
                    .map(|(i, x)| x / s[i % 16])
                    .collect(),
            )
            .unwrap();
            let o = Tensor::from_f32(
                vec![64, 64],
                originals[3]
                    .as_f32()
                    .unwrap()
                    .iter()
                    .enumerate()
                    .map(|(i, x)| {
                        let channel = i / 64;
                        x * s[channel / 32 * 8 + channel % 8]
                    })
                    .collect(),
            )
            .unwrap();
            layer.set_weight(ValueProjection, v.clone()).unwrap();
            layer.set_weight(OutputProjection, o.clone()).unwrap();
            let actual = layer.attention(&input[0], None).unwrap();
            let error = actual
                .as_f32()
                .unwrap()
                .iter()
                .zip(reference[0].as_f32().unwrap())
                .map(|(a, b)| (a - b).abs())
                .fold(0., f32::max);
            assert!(error < 1e-5, "equivalent GQA transform: {error}");
            for (&role, weight) in roles.iter().zip([&originals[0], &originals[1], &v, &o]) {
                model::replace_projection(
                    layer.model,
                    0,
                    role,
                    packing::runtime_weight(provider.quantize_transformed(weight).unwrap())
                        .unwrap(),
                )
                .unwrap();
            }
            let loss = layer
                .mean_loss(&input, &reference, Block::Attention, &input[0])
                .unwrap();
            let expected = meta["full_attention_losses"][index].as_f64().unwrap();
            assert!(
                (loss - expected).abs() <= expected * 1e-3 + 1e-8,
                "candidate{index}: {loss} vs{expected}"
            );
            losses.push(loss);
            for (&role, weight) in roles.iter().zip(&originals) {
                layer.set_weight(role, weight.clone()).unwrap();
            }
        }
        let best = losses
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert_eq!(best, meta["selected_index"].as_u64().unwrap() as usize);
        assert!(losses[best] < losses[0] * 0.1);
        println!(
            "gqa_shared_output_scale no_scale={} best={} ratio={}",
            losses[0],
            losses[best],
            best as f64 / 40.
        );
    }

    fn down_scale_fixture() -> (Vec<Tensor>, [Tensor; 3], Value) {
        let raw = include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/awq-down-scale-context/counterexample.f32"
        ));
        let manifest: Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/awq-down-scale-context/counterexample.json"
        )))
        .unwrap();
        assert_eq!(
            quantinfer_format::sha256_hex(raw),
            manifest["fixture_sha256"]
        );
        assert_eq!(raw.len() % 4, 0);
        let values: Vec<_> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect();
        let mut offset = 0;
        let mut tensor = |rows: usize, cols: usize| {
            let end = offset + rows * cols;
            let tensor = Tensor::from_f32(vec![rows, cols], values[offset..end].to_vec()).unwrap();
            offset = end;
            tensor
        };
        let input = vec![tensor(16, 64)];
        let originals = [tensor(64, 128), tensor(64, 128), tensor(128, 64)];
        assert_eq!(offset, values.len());
        (input, originals, manifest)
    }

    #[test]
    fn shared_gqa_output_search_scores_full_attention_and_restores_weights() {
        let (input, originals, meta) = gqa_output_fixture();
        let reader = quantinfer_format::GgufReader::open(fixture::model("qwen3", false)).unwrap();
        let mut model = quantinfer::cpu::CpuModel::from_gguf(&reader, None, None).unwrap();
        let mut layer = Layer {
            model: &mut model,
            index: 0,
            context: 32,
        };
        let roles = [
            QueryProjection,
            KeyProjection,
            ValueProjection,
            OutputProjection,
        ];
        for (&role, weight) in roles.iter().zip(&originals) {
            layer.set_weight(role, weight.clone()).unwrap();
        }
        let provider = AwqProvider::new(AwqOptions {
            grid_points: 40,
            ..Default::default()
        })
        .unwrap()
        .with_group_scale_refinement(true);
        let observed = layer.observe(&input, OutputProjection).unwrap();
        let plan = layer
            .search_gqa_output(&provider, &input, &observed, 8, 4)
            .unwrap();
        assert_eq!(plan.ratio, 23. / 40.);
        assert_eq!(plan.candidate_losses.len(), 40);
        for (actual, expected) in plan
            .candidate_losses
            .iter()
            .zip(meta["full_attention_losses"].as_array().unwrap())
        {
            let expected = expected.as_f64().unwrap();
            assert!((actual - expected).abs() <= expected * 1e-3 + 1e-8);
        }
        for (&role, weight) in roles.iter().zip(&originals) {
            assert_eq!(layer.weight(role).unwrap(), weight);
        }
        let error = layer
            .search_gqa_output(&provider, &[], &observed, 8, 4)
            .unwrap_err();
        assert!(error.contains("reconstruction loss is not finite"));
        for (&role, weight) in roles.iter().zip(&originals) {
            assert_eq!(layer.weight(role).unwrap(), weight);
        }
        let constrained = AwqProvider::new(AwqOptions {
            maximum_workspace_bytes: 1,
            ..Default::default()
        })
        .unwrap();
        assert!(layer
            .search_gqa_output(&constrained, &input, &observed, 8, 4)
            .unwrap_err()
            .contains("GQA context exceeds workspace budget"));
        for (&role, weight) in roles.iter().zip(&originals) {
            assert_eq!(layer.weight(role).unwrap(), weight);
        }
        let reference = layer.block_reference(&input, Block::Attention).unwrap();
        let value = gqa_value_weight(&originals[2], plan.scales(), 8, 4).unwrap();
        let output = plan.input_weight(&originals[3]).unwrap();
        layer.set_weight(ValueProjection, value.clone()).unwrap();
        layer.set_weight(OutputProjection, output.clone()).unwrap();
        let floating = layer.attention(&input[0], None).unwrap();
        assert!(floating
            .as_f32()
            .unwrap()
            .iter()
            .zip(reference[0].as_f32().unwrap())
            .all(|(a, b)| (a - b).abs() < 1e-5));
        for (&role, weight) in roles
            .iter()
            .zip([&originals[0], &originals[1], &value, &output])
        {
            model::replace_projection(
                layer.model,
                0,
                role,
                packing::runtime_weight(provider.quantize_transformed(weight).unwrap()).unwrap(),
            )
            .unwrap();
        }
        let actual = layer
            .mean_loss(&input, &reference, Block::Attention, &input[0])
            .unwrap();
        assert!((actual - plan.loss).abs() <= 1e-12);
    }

    #[test]
    fn shared_gqa_output_statistics_and_compensation_validate_head_mapping() {
        let x = Tensor::from_f32(vec![1, 4], vec![1., 3., 5., 7.]).unwrap();
        let mut statistics = AwqCalibration::new(4, 32).unwrap();
        statistics.observe_rows(&x).unwrap();
        let original = statistics.clone();
        for (width, repeats) in [(0, 2), (2, 0), (3, 2), (usize::MAX, 2)] {
            assert!(statistics
                .share_repeated_head_channels(width, repeats)
                .is_err());
            assert_eq!(statistics, original);
        }
        statistics.share_repeated_head_channels(1, 2).unwrap();
        assert_eq!(statistics.rows(), 1);
        let weight = Tensor::from_f32(vec![32, 2], vec![1.; 64]).unwrap();
        let provider = AwqProvider::new(AwqOptions {
            grid_points: 2,
            ..Default::default()
        })
        .unwrap();
        let output = Tensor::from_f32(vec![32, 2], vec![1.; 64]).unwrap();
        // The provider requires a 32-wide matrix; check the inverse mapping
        // directly, including unequal scales on heads sharing one KV channel.
        assert_eq!(
            gqa_value_weight(&weight, &[2., 2., 4., 4.], 1, 2)
                .unwrap()
                .as_f32()
                .unwrap()[..2],
            [0.5, 0.25]
        );
        for scales in [
            vec![1.; 3],
            vec![1., 2., 1., 1.],
            vec![0.; 4],
            vec![f32::NAN; 4],
        ] {
            assert!(gqa_value_weight(&weight, &scales, 1, 2).is_err());
        }
        assert!(gqa_value_weight(&weight, &[1.; 4], 0, 2).is_err());
        assert!(gqa_value_weight(&weight, &[1.; 4], 1, 0).is_err());
        assert!(gqa_value_weight(&weight, &[1.; 4], usize::MAX, 2).is_err());
        // Repeated-head statistics retain actual rows and shared channel means.
        let mut wide = AwqCalibration::new(32, 256).unwrap();
        let values: Vec<_> = (0..32).map(|i| (i + 1) as f32).collect();
        wide.observe_rows(&Tensor::from_f32(vec![1, 32], values).unwrap())
            .unwrap();
        wide.share_repeated_head_channels(8, 4).unwrap();
        let mut seen = 0;
        provider
            .search_scales_with_quantized_weights(&[&output], &wide, |candidate| {
                for head in candidate.scales().as_chunks::<8>().0 {
                    assert_eq!(head, &candidate.scales()[..8]);
                }
                if seen == 1 {
                    let norm = (13f64.sqrt() * 20f64.sqrt()).sqrt();
                    for (i, &s) in candidate.scales()[..8].iter().enumerate() {
                        assert!((s - f64::sqrt(13. + i as f64) as f32 / norm as f32).abs() < 1e-6);
                    }
                }
                seen += 1;
                Ok(0.)
            })
            .unwrap();
        assert_eq!(seen, 2);
    }

    #[test]
    fn down_scale_linear_proxy_can_worsen_quantized_ffn() {
        let (input, originals, manifest) = down_scale_fixture();
        let reader = quantinfer_format::GgufReader::open(fixture::model("qwen3", false)).unwrap();
        let mut model = quantinfer::cpu::CpuModel::from_gguf(&reader, None, None).unwrap();
        let mut layer = Layer {
            model: &mut model,
            index: 0,
            context: 32,
        };
        let roles = [GateProjection, UpProjection, DownProjection];
        for (&role, weight) in roles.iter().zip(&originals) {
            layer.set_weight(role, weight.clone()).unwrap();
        }
        let provider = AwqProvider::new(AwqOptions {
            grid_points: 40,
            ..Default::default()
        })
        .unwrap()
        .with_group_scale_refinement(true);
        let reference = layer.block_reference(&input, Block::FeedForward).unwrap();
        let down_input = layer.observe(&input, DownProjection).unwrap();
        let linear_plan = layer
            .search(&provider, &[DownProjection], &down_input, Block::Linear)
            .unwrap();
        let scaled = [
            originals[0].clone(),
            linear_plan.output_weight(&originals[1]).unwrap(),
            linear_plan.input_weight(&originals[2]).unwrap(),
        ];
        let mut losses = Vec::new();
        for weights in [originals.clone(), scaled] {
            for (&role, weight) in roles.iter().zip(&weights) {
                let packed = provider.quantize_transformed(weight).unwrap();
                model::replace_projection(
                    layer.model,
                    0,
                    role,
                    packing::runtime_weight(packed).unwrap(),
                )
                .unwrap();
            }
            losses.push(
                layer
                    .mean_loss(&input, &reference, Block::FeedForward, &input[0])
                    .unwrap(),
            );
            for (&role, weight) in roles.iter().zip(&originals) {
                layer.set_weight(role, weight.clone()).unwrap();
            }
        }
        println!(
            "awq_down_scale_counterexample ratio={} no_scale={} linear_choice={}",
            linear_plan.ratio, losses[0], losses[1]
        );
        assert_eq!(linear_plan.ratio, 9. / 40.);
        assert!(losses[1] > losses[0] * 1.05);
        for (actual, key) in losses
            .iter()
            .zip(["actual_no_scaling_loss", "actual_linear_choice_loss"])
        {
            let expected = manifest[key].as_f64().unwrap();
            assert!((actual - expected).abs() <= expected * 1e-4 + 1e-7);
        }
        for (&role, original) in roles.iter().zip(&originals) {
            assert_eq!(layer.weight(role).unwrap(), original);
        }
    }

    #[test]
    fn down_scale_search_scores_quantized_compensation_and_restores_weights() {
        let (input, originals, manifest) = down_scale_fixture();
        let reader = quantinfer_format::GgufReader::open(fixture::model("qwen3", false)).unwrap();
        let mut model = quantinfer::cpu::CpuModel::from_gguf(&reader, None, None).unwrap();
        let mut layer = Layer {
            model: &mut model,
            index: 0,
            context: 32,
        };
        let roles = [GateProjection, UpProjection, DownProjection];
        for (&role, weight) in roles.iter().zip(&originals) {
            layer.set_weight(role, weight.clone()).unwrap();
        }
        let provider = AwqProvider::new(AwqOptions {
            grid_points: 40,
            ..Default::default()
        })
        .unwrap()
        .with_group_scale_refinement(true);
        let observed = layer.observe(&input, DownProjection).unwrap();
        let plan = layer.search_down(&provider, &input, &observed).unwrap();
        assert_eq!(plan.ratio, 0.);
        let expected = manifest["full_ffn_losses"].as_array().unwrap();
        assert_eq!(plan.candidate_losses.len(), 40);
        for (actual, expected) in plan.candidate_losses.iter().zip(expected) {
            let expected = expected.as_f64().unwrap();
            assert!((actual - expected).abs() <= expected * 1e-4 + 1e-7);
        }
        println!(
            "awq_down_scale_selected ratio={} full_ffn_loss={}",
            plan.ratio, plan.loss
        );
        for (&role, original) in roles.iter().zip(&originals) {
            assert_eq!(layer.weight(role).unwrap(), original);
        }

        // Nonempty observed statistics reach the callback; empty evaluation
        // inputs then fail after all temporary quantized weights are installed.
        let error = layer.search_down(&provider, &[], &observed).unwrap_err();
        assert!(error.contains("reconstruction loss is not finite"));
        for (&role, original) in roles.iter().zip(&originals) {
            assert_eq!(layer.weight(role).unwrap(), original);
        }

        let constrained = AwqProvider::new(AwqOptions {
            grid_points: 40,
            maximum_workspace_bytes: 1,
            ..Default::default()
        })
        .unwrap();
        let error = layer
            .search_down(&constrained, &input, &observed)
            .unwrap_err();
        assert!(error.contains("Down context exceeds workspace budget"));
        for (&role, original) in roles.iter().zip(&originals) {
            assert_eq!(layer.weight(role).unwrap(), original);
        }
    }

    #[test]
    fn scale_search_uses_packed_down_projection_and_restores_weights() {
        let raw = include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/awq-scale-objective/counterexample.f32"
        ));
        let manifest: Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/awq-scale-objective/counterexample.json"
        )))
        .unwrap();
        assert_eq!(
            quantinfer_format::sha256_hex(raw),
            manifest["fixture_sha256"]
        );
        let values: Vec<_> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let mut offset = 0;
        let mut tensor = |rows: usize, cols: usize| {
            let end = offset + rows * cols;
            let result = Tensor::from_f32(vec![rows, cols], values[offset..end].to_vec()).unwrap();
            offset = end;
            result
        };
        let input = vec![tensor(8, 64)];
        let originals = [tensor(64, 128), tensor(64, 128), tensor(128, 64)];
        assert_eq!(offset, values.len());
        let reader = quantinfer_format::GgufReader::open(fixture::model("qwen3", false)).unwrap();
        let mut model = quantinfer::cpu::CpuModel::from_gguf(&reader, None, None).unwrap();
        let mut layer = Layer {
            model: &mut model,
            index: 0,
            context: 16,
        };
        let all_roles = [GateProjection, UpProjection, DownProjection];
        for (&role, w) in all_roles.iter().zip(&originals) {
            layer.set_weight(role, w.clone()).unwrap();
        }
        let provider = AwqProvider::new(AwqOptions {
            grid_points: 40,
            ..Default::default()
        })
        .unwrap()
        .with_group_scale_refinement(true);
        let reference = layer.block_reference(&input, Block::FeedForward).unwrap();
        let mut stats = AwqCalibration::new(64, 64 * 8).unwrap();
        stats.observe_rows(&input[0]).unwrap();
        let packed_down =
            packing::runtime_weight(provider.quantize_transformed(&originals[2]).unwrap()).unwrap();
        let mut actual_losses = Vec::new();
        // Reproduce the previous floating-companion objective, while separately
        // measuring every candidate against the packed downstream projection.
        let old = provider
            .search_scales(&[&originals[0], &originals[1]], &stats, |candidate| {
                let result = (|| -> Result<f64, String> {
                    for (&role, w) in all_roles[..2].iter().zip(candidate) {
                        layer.set_weight(role, w)?;
                    }
                    let loss =
                        layer.mean_loss(&input, &reference, Block::FeedForward, &input[0])?;
                    model::replace_projection(layer.model, 0, DownProjection, packed_down.clone())?;
                    actual_losses.push(layer.mean_loss(
                        &input,
                        &reference,
                        Block::FeedForward,
                        &input[0],
                    )?);
                    layer.set_weight(DownProjection, originals[2].clone())?;
                    Ok(loss)
                })();
                result.map_err(QuantizationError::InvalidInput)
            })
            .unwrap();
        for (&role, w) in all_roles.iter().zip(&originals) {
            layer.set_weight(role, w.clone()).unwrap();
        }
        let plan = layer
            .search(&provider, &all_roles[..2], &input, Block::FeedForward)
            .unwrap();
        let old_index = manifest["selected_with_floating_down"].as_u64().unwrap() as usize;
        let new_index = manifest["selected_with_packed_down"].as_u64().unwrap() as usize;
        assert_eq!(old.ratio, old_index as f64 / 40.);
        assert_eq!(plan.ratio, new_index as f64 / 40.);
        assert!(actual_losses[old_index] > plan.loss * 1.02);
        for (got, key) in [
            (actual_losses[old_index], "actual_loss_at_old_selection"),
            (plan.loss, "actual_best_loss"),
        ] {
            let expected = manifest[key].as_f64().unwrap();
            assert!(
                (got - expected).abs() < expected * 1e-4,
                "{key}: {got} vs {expected}"
            );
        }
        for (&role, w) in all_roles.iter().zip(&originals) {
            assert_eq!(layer.weight(role).unwrap(), w);
        }
        assert!(layer
            .search(&provider, &all_roles[..2], &[], Block::FeedForward)
            .is_err());
        for (&role, w) in all_roles.iter().zip(&originals) {
            assert_eq!(layer.weight(role).unwrap(), w);
        }
    }

    #[test]
    fn projection_clipping_can_worsen_fully_quantized_swiglu() {
        let raw = include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/awq-block-clipping/counterexample.f32"
        ));
        let manifest: Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/awq-block-clipping/counterexample.json"
        )))
        .unwrap();
        assert_eq!(quantinfer_format::sha256_hex(raw), manifest["sha256"]);
        let values: Vec<_> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect();
        let mut offset = 0;
        let mut padded = |rows: usize, cols: usize, padded_rows: usize, padded_cols: usize| {
            let mut result = vec![0.; padded_rows * padded_cols];
            for row in 0..rows {
                result[row * padded_cols..row * padded_cols + cols]
                    .copy_from_slice(&values[offset + row * cols..offset + (row + 1) * cols]);
            }
            offset += rows * cols;
            Tensor::from_f32(vec![padded_rows, padded_cols], result).unwrap()
        };
        let input = padded(12, 32, 12, 64);
        let gate = padded(32, 64, 64, 128);
        let up = padded(32, 64, 64, 128);
        let down = padded(64, 32, 128, 64);
        assert_eq!(offset, values.len());
        let reader = quantinfer_format::GgufReader::open(fixture::model("qwen3", false)).unwrap();
        let mut model = quantinfer::cpu::CpuModel::from_gguf(&reader, None, None).unwrap();
        let mut layer = Layer {
            model: &mut model,
            index: 0,
            context: 16,
        };
        for (role, weight) in [
            (GateProjection, gate),
            (UpProjection, up),
            (DownProjection, down),
        ] {
            layer.set_weight(role, weight).unwrap();
        }
        let provider = AwqProvider::default().with_group_scale_refinement(true);
        let roles = [GateProjection, UpProjection, DownProjection];
        let inputs = vec![input];
        let reference = layer.block_reference(&inputs, Block::FeedForward).unwrap();
        let before = layer
            .quantized_block_loss(&provider, &roles, &inputs, &reference, Block::FeedForward)
            .unwrap();
        let down_input = layer.observe(&inputs, DownProjection).unwrap();
        for (role, observed) in [
            (GateProjection, &inputs[0]),
            (UpProjection, &inputs[0]),
            (DownProjection, &down_input[0]),
        ] {
            let (plan, projection_before, projection_after, accepted) =
                guarded_clipping(&provider, layer.weight(role).unwrap(), observed).unwrap();
            assert!(accepted && projection_after < projection_before);
            layer.set_weight(role, plan.weights).unwrap();
        }
        let candidate = layer
            .quantized_block_loss(&provider, &roles, &inputs, &reference, Block::FeedForward)
            .unwrap();
        assert!((before * 2. - manifest["ffn_loss_before"].as_f64().unwrap()).abs() < 1e-6);
        assert!((candidate * 2. - manifest["ffn_loss_candidate"].as_f64().unwrap()).abs() < 1e-6);
        assert!(candidate > before * 1.01, "{before} -> {candidate}");
    }

    #[test]
    fn quantized_block_evaluation_restores_weights_after_failure() {
        let reader = quantinfer_format::GgufReader::open(fixture::model("qwen3", false)).unwrap();
        let mut model = quantinfer::cpu::CpuModel::from_gguf(&reader, None, None).unwrap();
        let mut layer = Layer {
            model: &mut model,
            index: 0,
            context: 16,
        };
        let roles = [GateProjection, UpProjection, DownProjection];
        let original: Vec<_> = roles
            .iter()
            .map(|&role| layer.weight(role).unwrap().clone())
            .collect();
        assert!(layer
            .quantized_block_loss(
                &AwqProvider::default(),
                &roles,
                &[],
                &[],
                Block::FeedForward
            )
            .is_err());
        for (&role, expected) in roles.iter().zip(original) {
            assert_eq!(layer.weight(role).unwrap(), &expected);
        }
    }

    #[test]
    fn group_local_improvement_can_worsen_complete_projection_and_is_rejected() {
        let provider = AwqProvider::new(AwqOptions {
            group_size: 32,
            ..Default::default()
        })
        .unwrap();
        let weight = Tensor::from_f32(
            vec![64, 1],
            (0..64)
                .map(|i| ((i * 37 + 17 + i * i * 3) % 101) as f32 / 17.0 - 3.0)
                .collect(),
        )
        .unwrap();
        let input = Tensor::from_f32(vec![1, 64], vec![1.; 64]).unwrap();
        let (plan, before, after, accepted) = guarded_clipping(&provider, &weight, &input).unwrap();
        assert!(plan.group_loss_after < plan.group_loss_before);
        assert!(after > before + 0.001, "{before} -> {after}");
        assert!(!accepted);
        // Independent F64 projection reconstruction verifies the counterexample.
        for (candidate, measured) in [(&weight, before), (&plan.weights, after)] {
            let packed = provider.quantize_transformed(candidate).unwrap();
            let restored = provider.dequantize(&packed).unwrap();
            let error = restored
                .as_f32()
                .unwrap()
                .iter()
                .zip(weight.as_f32().unwrap())
                .map(|(&a, &b)| f64::from(a) - f64::from(b))
                .sum::<f64>();
            assert!((error * error - measured).abs() < 0.0001);
        }
    }
}
