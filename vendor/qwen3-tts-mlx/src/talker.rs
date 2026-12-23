//! Talker model (28-layer Qwen3-style transformer) and Code Predictor (5-layer sub-talker).

use std::collections::HashMap;
use std::path::Path;

use mlx_rs::{
    builder::Builder,
    module::{Module, ModuleParameters, Param},
    nn,
    ops::indexing::IndexOp,
    quantization::MaybeQuantized,
    Array,
};

use crate::config::{CodePredictorConfig, QuantizationConfig, TalkerConfig};
use crate::error::{Error, Result};
use mlx_rs_core::cache::{KVCache, KeyValueCache};
use mlx_rs_core::utils::{scaled_dot_product_attention, SdpaMask};

// ============================================================================
// Attention with MRoPE
// ============================================================================

pub struct TalkerAttention {
    pub n_heads: i32,
    pub n_kv_heads: i32,
    pub head_dim: i32,
    pub scale: f32,
    pub rope: nn::Rope,

    /// Merged QKV projection: one quantized_matmul instead of three.
    /// Output dim = n_heads*head_dim + 2*n_kv_heads*head_dim.
    pub qkv_proj: MaybeQuantized<nn::Linear>,
    pub q_dim: i32,  // n_heads * head_dim
    pub kv_dim: i32, // n_kv_heads * head_dim
    pub o_proj: MaybeQuantized<nn::Linear>,
    pub q_norm: nn::RmsNorm,
    pub k_norm: nn::RmsNorm,
}

impl TalkerAttention {
    pub fn forward(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: &mut KVCache,
    ) -> Result<Array> {
        let shape = x.shape();
        let b = shape[0];
        let l = shape[1];

        // Batched QKV projection: one matmul instead of three
        let qkv = self.qkv_proj.forward(x)?;
        let qd = self.q_dim;
        let kvd = self.kv_dim;
        let queries = qkv.index((.., .., ..qd));
        let keys = qkv.index((.., .., qd..(qd + kvd)));
        let values = qkv.index((.., .., (qd + kvd)..));

        // Reshape to [B, L, heads, head_dim] then transpose to [B, heads, L, head_dim]
        let mut queries = self
            .q_norm
            .forward(
                &queries
                    .reshape(&[b, l, self.n_heads, -1])?
                    .transpose_axes(&[0, 2, 1, 3])?,
            )?;
        let mut keys = self
            .k_norm
            .forward(
                &keys
                    .reshape(&[b, l, self.n_kv_heads, -1])?
                    .transpose_axes(&[0, 2, 1, 3])?,
            )?;
        let values = values
            .reshape(&[b, l, self.n_kv_heads, -1])?
            .transpose_axes(&[0, 2, 1, 3])?;

        let rope_offset = cache.offset();
        let q_input = nn::RopeInputBuilder::new(&queries)
            .offset(rope_offset)
            .build()
            .unwrap();
        queries = self.rope.forward(q_input)?;
        let k_input = nn::RopeInputBuilder::new(&keys)
            .offset(rope_offset)
            .build()
            .unwrap();
        keys = self.rope.forward(k_input)?;

        // Update KV cache
        let (keys, values) = cache.update_and_fetch(keys, values)?;

        // Attention mask
        let sdpa_mask = match mask {
            Some(m) => Some(SdpaMask::Array(m)),
            None if l > 1 => Some(SdpaMask::Causal),
            None => None,
        };

        let output = scaled_dot_product_attention::<KVCache>(
            queries, keys, values, None, self.scale, sdpa_mask,
        )?
        .transpose_axes(&[0, 2, 1, 3])?
        .reshape(&[b, l, -1])?;

        Ok(self.o_proj.forward(&output)?)
    }
}

// ============================================================================
// MLP (SwiGLU)
// ============================================================================

pub struct TalkerMlp {
    pub gate_proj: MaybeQuantized<nn::Linear>,
    pub up_proj: MaybeQuantized<nn::Linear>,
    pub down_proj: MaybeQuantized<nn::Linear>,
}

impl TalkerMlp {
    pub fn forward(&mut self, x: &Array) -> Result<Array> {
        let gate_raw = self.gate_proj.forward(x)?;
        let up = self.up_proj.forward(x)?;
        let activated = mlx_rs_core::fused_swiglu(&up, &gate_raw)
            .map_err(|e| crate::error::Error::Model(format!("fused_swiglu: {e}")))?;
        Ok(self.down_proj.forward(&activated)?)
    }
}

// ============================================================================
// Transformer Block
// ============================================================================

pub struct TalkerBlock {
    pub self_attn: TalkerAttention,
    pub mlp: TalkerMlp,
    pub input_layernorm: nn::RmsNorm,
    pub post_attention_layernorm: nn::RmsNorm,
}

impl TalkerBlock {
    pub fn forward(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: &mut KVCache,
    ) -> Result<Array> {
        let normed = self.input_layernorm.forward(x)?;
        let attn_out = self.self_attn.forward(&normed, mask, cache)?;
        // Fused: h = x + attn_out, normed = rmsnorm(h, weight)
        let (h, normed) = crate::metal_kernels::fused_residual_rmsnorm(
            &attn_out, x, &self.post_attention_layernorm.weight,
        ).map_err(|e| crate::error::Error::Model(format!("fused_residual_rmsnorm: {e}")))?;
        let mlp_out = self.mlp.forward(&normed)?;
        Ok(h.add(mlp_out)?)
    }
}

// ============================================================================
// Text Projection (2-layer MLP)
// ============================================================================

pub struct TextProjection {
    pub fc1: MaybeQuantized<nn::Linear>,
    pub fc1_bias: Option<Array>,
    pub fc2: MaybeQuantized<nn::Linear>,
    pub fc2_bias: Option<Array>,
}

impl TextProjection {
    pub fn forward(&mut self, x: &Array) -> Result<Array> {
        let mut h = self.fc1.forward(x)?;
        if let Some(bias) = &self.fc1_bias {
            h = h.add(bias)?;
        }
        h = nn::silu(h)?;
        h = self.fc2.forward(&h)?;
        if let Some(bias) = &self.fc2_bias {
            h = h.add(bias)?;
        }
        Ok(h)
    }
}

// ============================================================================
// Code Predictor
// ============================================================================

pub struct CodePredictorAttention {
    pub n_heads: i32,
    pub n_kv_heads: i32,
    pub head_dim: i32,
    pub scale: f32,

    pub qkv_proj: MaybeQuantized<nn::Linear>,
    pub q_dim: i32,
    pub kv_dim: i32,
    pub o_proj: MaybeQuantized<nn::Linear>,
    pub q_norm: nn::RmsNorm,
    pub k_norm: nn::RmsNorm,
    pub rope: nn::Rope,
}

impl CodePredictorAttention {
    pub fn forward(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: &mut KVCache,
    ) -> Result<Array> {
        let shape = x.shape();
        let b = shape[0];
        let l = shape[1];

        let qkv = self.qkv_proj.forward(x)?;
        let qd = self.q_dim;
        let kvd = self.kv_dim;
        let queries = qkv.index((.., .., ..qd));
        let keys = qkv.index((.., .., qd..(qd + kvd)));
        let values = qkv.index((.., .., (qd + kvd)..));

        let mut queries = self
            .q_norm
            .forward(
                &queries
                    .reshape(&[b, l, self.n_heads, -1])?
                    .transpose_axes(&[0, 2, 1, 3])?,
            )?;
        let mut keys = self
            .k_norm
            .forward(
                &keys
                    .reshape(&[b, l, self.n_kv_heads, -1])?
                    .transpose_axes(&[0, 2, 1, 3])?,
            )?;
        let values = values
            .reshape(&[b, l, self.n_kv_heads, -1])?
            .transpose_axes(&[0, 2, 1, 3])?;

        // Standard RoPE for code predictor
        let offset = cache.offset();
        let q_input = nn::RopeInputBuilder::new(&queries)
            .offset(offset)
            .build()
            .unwrap(); // safe: Infallible error type
        queries = self.rope.forward(q_input)?;
        let k_input = nn::RopeInputBuilder::new(&keys)
            .offset(offset)
            .build()
            .unwrap(); // safe: Infallible error type
        keys = self.rope.forward(k_input)?;

        let (keys, values) = cache.update_and_fetch(keys, values)?;

        let sdpa_mask = match mask {
            Some(m) => Some(SdpaMask::Array(m)),
            None if l > 1 => Some(SdpaMask::Causal),
            None => None,
        };

        let output = scaled_dot_product_attention::<KVCache>(
            queries, keys, values, None, self.scale, sdpa_mask,
        )?
        .transpose_axes(&[0, 2, 1, 3])?
        .reshape(&[b, l, -1])?;

        Ok(self.o_proj.forward(&output)?)
    }
}

pub struct CodePredictorBlock {
    pub self_attn: CodePredictorAttention,
    pub mlp: TalkerMlp,
    pub input_layernorm: nn::RmsNorm,
    pub post_attention_layernorm: nn::RmsNorm,
}

impl CodePredictorBlock {
    pub fn forward(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: &mut KVCache,
    ) -> Result<Array> {
        let normed = self.input_layernorm.forward(x)?;
        let attn_out = self.self_attn.forward(&normed, mask, cache)?;
        // Fused: h = x + attn_out, normed = rmsnorm(h, weight)
        let (h, normed) = crate::metal_kernels::fused_residual_rmsnorm(
            &attn_out, x, &self.post_attention_layernorm.weight,
        ).map_err(|e| crate::error::Error::Model(format!("fused_residual_rmsnorm: {e}")))?;
        let mlp_out = self.mlp.forward(&normed)?;
        Ok(h.add(mlp_out)?)
    }
}

pub struct CodePredictor {
    pub layers: Vec<CodePredictorBlock>,
    pub norm: nn::RmsNorm,
    pub codec_embeddings: Vec<nn::Embedding>, // 15 embeddings for codebooks 1-15
    /// Concatenated codebook weights [15*vocab, embed_dim] for batched gather+sum.
    /// Codebook g is at rows [g*vocab .. (g+1)*vocab].
    pub stacked_codec_weights: Array,
    pub codec_vocab_size: i32,
    pub lm_heads: Vec<MaybeQuantized<nn::Linear>>, // 15 heads
    pub small_to_mtp_projection: MaybeQuantized<nn::Linear>,
    pub mtp_proj_bias: Option<Array>,
}

impl CodePredictor {
    /// Codebooks 1-15 for one frame, sampled as codebook 0 is, without waiting
    /// for the GPU: each code goes into the next as an array.
    pub fn codes_later(
        &mut self,
        talker_hidden: &Array,
        code0_embed: &Array,
        config: (f32, i32, f32, f32),
        mut key: Option<&mut crate::sampling::SamplingKey>,
    ) -> Result<Vec<Array>> {
        use mlx_rs::ops::indexing::IndexOp;
        let mut caches: Vec<KVCache> = (0..self.layers.len()).map(|_| KVCache::with_step(16)).collect();
        let mut codes: Vec<Array> = Vec::with_capacity(15);
        for g in 0..15 {
            let input = if g == 0 {
                mlx_rs::ops::concatenate_axis(&[talker_hidden, code0_embed], 1)?
            } else {
                self.codec_embeddings[g - 1].forward(&codes[g - 1].reshape(&[1, 1])?)?
            };
            let mut h = self.small_to_mtp_projection.forward(&input)?;
            if let Some(bias) = &self.mtp_proj_bias {
                h = h.add(bias)?;
            }
            // Two tokens come first; the first must not see the second.
            let mask = if g == 0 {
                Some(mlx_rs_core::utils::create_causal_mask(2, Some(0), None, None)?)
            } else {
                None
            };
            for (layer, cache) in self.layers.iter_mut().zip(&mut caches) {
                h = layer.forward(&h, mask.as_ref(), cache)?;
            }
            let last = self.norm.forward(&h.index((.., -1.., ..)))?;
            let logits = self.lm_heads[g].forward(&last)?;
            codes.push(crate::sampling::sample_later(&logits, config, key.as_deref_mut(), None, None)?);
        }
        Ok(codes)
    }

}

// ============================================================================
// Full Talker
// ============================================================================

pub struct Talker {
    pub config: TalkerConfig,
    pub tts_pad_token_id: u32,

    // Embeddings
    pub text_embedding: nn::Embedding,
    pub codec_embedding: nn::Embedding, // shared across all 16 groups

    // Projection
    pub text_projection: TextProjection,

    // Transformer
    pub layers: Vec<TalkerBlock>,
    pub norm: nn::RmsNorm,

    // Output head
    pub codec_head: MaybeQuantized<nn::Linear>,

    // Code predictor
    pub code_predictor: CodePredictor,

    // KV caches for the main talker
    pub caches: Vec<KVCache>,
}

impl Talker {
    /// Reset KV caches (call before each generation)
    pub fn reset_caches(&mut self) {
        self.caches = (0..self.layers.len())
            .map(|_| KVCache::new())
            .collect();
    }

    /// Forward one step of the talker.
    /// Returns (codebook_0_logits, last_hidden_state)
    pub fn forward_step(
        &mut self,
        input_embeds: Array, // [B, L, hidden_size] — takes ownership, no clone needed
    ) -> Result<(Array, Array)> {
        let l = input_embeds.dim(1);
        let mut h = input_embeds;

        // Create causal mask if needed
        let mask = if l > 1 {
            Some(mlx_rs_core::utils::create_causal_mask(
                l as i32,
                Some(self.caches[0].offset()),
                None,
                None,
            )?)
        } else {
            None
        };

        for (layer, cache) in self.layers.iter_mut().zip(self.caches.iter_mut()) {
            h = layer.forward(&h, mask.as_ref(), cache)?;
        }

        let normed = self.norm.forward(&h)?;
        let logits = self.codec_head.forward(&normed)?;

        // Return normed hidden (not pre-norm h) — code predictor needs post-norm hidden
        Ok((logits, normed))
    }

    /// Build text-only embedding (NO codec component).
    /// Used for role tokens (im_start, assistant, \n) at the start of generation.
    pub fn build_text_only_embedding(&mut self, text_token: u32) -> Result<Array> {
        let tok_arr = Array::from_slice(&[text_token as i32], &[1, 1]);
        let embed = self.text_embedding.forward(&tok_arr)?;
        let projected = self.text_projection.forward(&embed)?;
        // Ensure float32 for downstream sampling
        Ok(projected.as_dtype(mlx_rs::Dtype::Float32)?)
    }

    /// Build projected text embeddings for a batch of token IDs.
    /// Returns [1, seq_len, hidden_size] tensor.
    pub fn build_projected_text_embeddings(&mut self, token_ids: &[u32]) -> Result<Array> {
        let ids: Vec<i32> = token_ids.iter().map(|&t| t as i32).collect();
        let arr = Array::from_slice(&ids, &[1, ids.len() as i32]);
        let embed = self.text_embedding.forward(&arr)?;
        let projected = self.text_projection.forward(&embed)?;
        Ok(projected.as_dtype(mlx_rs::Dtype::Float32)?)
    }

    /// Style, role, language and speaker, then all of the text, then the start
    /// of speech and the frames of it that are there already. Of several
    /// `speakers` it is the mean.
    pub fn build_whole_text_embedding(
        &mut self,
        instruct_tokens: &[u32],
        text_tokens: &[u32],
        codec_prefix: &[u32],
        speakers: &[u32],
        said: &[[i32; 16]],
        tts_config: &crate::config::Qwen3TtsConfig,
    ) -> Result<Array> {
        let c = &tts_config.talker_config;
        let mut words = instruct_tokens.to_vec();
        words.extend([tts_config.im_start_token_id, tts_config.assistant_token_id, 198]);
        let plain = words.len() as i32;
        words.extend(codec_prefix.iter().map(|_| tts_config.tts_pad_token_id));
        words.push(tts_config.tts_bos_token_id);
        words.extend(text_tokens);
        words.extend([tts_config.tts_eos_token_id, tts_config.tts_pad_token_id]);

        let mut sounds: Vec<i32> = codec_prefix.iter().map(|&t| t as i32).collect();
        sounds.resize(words.len() - plain as usize - 1, c.codec_pad_id as i32);
        sounds.push(c.codec_bos_id as i32);

        let words = self.build_projected_text_embeddings(&words)?;
        let mut sounds = self.codec_embedding.forward(&Array::from_slice(&sounds, &[1, sounds.len() as i32]))?;
        if speakers.len() > 1 {
            let ids: Vec<i32> = speakers.iter().map(|&t| t as i32).collect();
            let all = self.codec_embedding.forward(&Array::from_slice(&ids, &[1, ids.len() as i32]))?;
            let at = codec_prefix.len() as i32 - 1;
            let mean = all.as_dtype(mlx_rs::Dtype::Float32)?.mean_axis(1, true)?.as_dtype(sounds.dtype())?;
            sounds = mlx_rs::ops::concatenate_axis(&[&sounds.index((.., ..at, ..)), &mean, &sounds.index((.., at + 1.., ..))], 1)?;
        }
        let spoken = words.index((.., plain.., ..)).add(sounds)?;
        let mut parts = vec![words.index((.., ..plain, ..)), spoken];
        if !said.is_empty() {
            let n = said.len() as i32;
            let codes = Array::from_slice(&said.concat(), &[n, 16]);
            let first = self.codec_embedding.forward(&codes.index((.., 0)).reshape(&[1, n])?)?;
            let vocab = self.code_predictor.codec_vocab_size;
            let rows = codes.index((.., 1..)).add(&Array::arange::<_, i32>(None, 15, None)?.multiply(&mlx_rs::array!(vocab))?)?;
            let rest = self.code_predictor.stacked_codec_weights.index(&rows.reshape(&[-1])?).reshape(&[1, n, 15, -1])?;
            let pad = parts[0].dtype();
            let silent = self.build_projected_text_embeddings(&[tts_config.tts_pad_token_id])?;
            parts.push(first.add(mlx_rs::ops::sum_axis(&rest, 2, None)?)?.add(silent)?.as_dtype(pad)?);
        }
        let all = mlx_rs::ops::concatenate_axis(&parts, 1)?;
        Ok(all.as_dtype(mlx_rs::Dtype::Float32)?)
    }

    /// Build generation embedding with pre-computed text embedding.
    /// Codec: talker's codec_embedding for group 0, code_predictor's for groups 1-15.
    /// Text: provided as pre-computed projected embedding [1, 1, hidden].
    /// What the talker hears of a frame: the sum of its 16 codes and the text.
    pub fn frame_embedding(&mut self, code0_embed: &Array, codes: &Array, text_embed: &Array) -> Result<Array> {
        let vocab = self.code_predictor.codec_vocab_size;
        let rows = codes.add(&Array::arange::<_, i32>(None, 15, None)?.multiply(&mlx_rs::array!(vocab))?)?;
        let sum = mlx_rs::ops::sum_axis(&self.code_predictor.stacked_codec_weights.index(&rows), 0, None)?;
        Ok(code0_embed.add(sum.reshape(&[1, 1, -1])?)?.add(text_embed)?)
    }

}

// ============================================================================
// Weight Loading
// ============================================================================

fn get_weight(weights: &HashMap<String, Array>, key: &str) -> Result<Array> {
    weights
        .get(key)
        .cloned()
        .ok_or_else(|| Error::WeightNotFound(key.to_string()))
}

fn get_weight_optional(weights: &HashMap<String, Array>, key: &str) -> Option<Array> {
    weights.get(key).cloned()
}

fn make_quantized_linear(
    weights: &HashMap<String, Array>,
    prefix: &str,
    group_size: i32,
    bits: i32,
) -> Result<nn::QuantizedLinear> {
    let weight = get_weight(weights, &format!("{prefix}.weight"))?;
    let scales = get_weight(weights, &format!("{prefix}.scales"))?;
    let biases = get_weight(weights, &format!("{prefix}.biases"))?;

    let inner = nn::Linear {
        weight: Param::new(weight),
        bias: Param::new(None),
    };

    let mut ql = nn::QuantizedLinear {
        group_size,
        bits,
        scales: Param::new(scales),
        biases: Param::new(biases),
        inner,
    };
    ql.freeze_parameters(true);
    Ok(ql)
}

fn make_quantized_linear_with_bias(
    weights: &HashMap<String, Array>,
    prefix: &str,
    group_size: i32,
    bits: i32,
) -> Result<(nn::QuantizedLinear, Option<Array>)> {
    let ql = make_quantized_linear(weights, prefix, group_size, bits)?;
    let bias = get_weight_optional(weights, &format!("{prefix}.bias"));
    Ok((ql, bias))
}

fn make_linear(
    weights: &HashMap<String, Array>,
    prefix: &str,
) -> Result<nn::Linear> {
    let weight = get_weight(weights, &format!("{prefix}.weight"))?;
    let bias = get_weight_optional(weights, &format!("{prefix}.bias"));
    Ok(nn::Linear {
        weight: Param::new(weight),
        bias: Param::new(bias),
    })
}

fn make_linear_with_bias(
    weights: &HashMap<String, Array>,
    prefix: &str,
) -> Result<(nn::Linear, Option<Array>)> {
    // Return bias separately — do NOT include it in the nn::Linear too,
    // otherwise the caller applies bias twice (once inside Linear, once externally).
    // This matches make_quantized_linear which sets bias: None in the inner Linear.
    let weight = get_weight(weights, &format!("{prefix}.weight"))?;
    let bias = get_weight_optional(weights, &format!("{prefix}.bias"));
    let linear = nn::Linear {
        weight: Param::new(weight),
        bias: Param::new(None), // bias applied externally
    };
    Ok((linear, bias))
}

/// Merge Q/K/V projections into a single batched linear layer.
/// Concatenates weight/scales/biases along output dim (axis 0).
fn merge_qkv_projections(
    weights: &HashMap<String, Array>,
    prefix: &str,
    quant: Option<&QuantizationConfig>,
    _q_dim: i32,
    _kv_dim: i32,
) -> Result<MaybeQuantized<nn::Linear>> {
    use mlx_rs::ops::concatenate_axis;

    if let Some(q) = quant {
        let q_w = get_weight(weights, &format!("{prefix}.q_proj.weight"))?;
        let k_w = get_weight(weights, &format!("{prefix}.k_proj.weight"))?;
        let v_w = get_weight(weights, &format!("{prefix}.v_proj.weight"))?;
        let q_s = get_weight(weights, &format!("{prefix}.q_proj.scales"))?;
        let k_s = get_weight(weights, &format!("{prefix}.k_proj.scales"))?;
        let v_s = get_weight(weights, &format!("{prefix}.v_proj.scales"))?;
        let q_b = get_weight(weights, &format!("{prefix}.q_proj.biases"))?;
        let k_b = get_weight(weights, &format!("{prefix}.k_proj.biases"))?;
        let v_b = get_weight(weights, &format!("{prefix}.v_proj.biases"))?;

        let merged_w = concatenate_axis(&[&q_w, &k_w, &v_w], 0)?;
        let merged_s = concatenate_axis(&[&q_s, &k_s, &v_s], 0)?;
        let merged_b = concatenate_axis(&[&q_b, &k_b, &v_b], 0)?;

        let inner = nn::Linear {
            weight: Param::new(merged_w),
            bias: Param::new(None),
        };
        let mut ql = nn::QuantizedLinear {
            group_size: q.group_size,
            bits: q.bits,
            scales: Param::new(merged_s),
            biases: Param::new(merged_b),
            inner,
        };
        ql.freeze_parameters(true);
        Ok(MaybeQuantized::Quantized(ql))
    } else {
        let q_w = get_weight(weights, &format!("{prefix}.q_proj.weight"))?;
        let k_w = get_weight(weights, &format!("{prefix}.k_proj.weight"))?;
        let v_w = get_weight(weights, &format!("{prefix}.v_proj.weight"))?;
        let merged_w = concatenate_axis(&[&q_w, &k_w, &v_w], 0)?;
        Ok(MaybeQuantized::Original(nn::Linear {
            weight: Param::new(merged_w),
            bias: Param::new(None),
        }))
    }
}

/// Load a linear layer as MaybeQuantized, auto-detecting from quant config.
fn load_maybe_quantized(
    weights: &HashMap<String, Array>,
    prefix: &str,
    quant: Option<&QuantizationConfig>,
) -> Result<MaybeQuantized<nn::Linear>> {
    if let Some(q) = quant {
        Ok(MaybeQuantized::Quantized(make_quantized_linear(weights, prefix, q.group_size, q.bits)?))
    } else {
        Ok(MaybeQuantized::Original(make_linear(weights, prefix)?))
    }
}

/// Load a linear layer with separate bias, auto-detecting quant.
fn load_maybe_quantized_with_bias(
    weights: &HashMap<String, Array>,
    prefix: &str,
    quant: Option<&QuantizationConfig>,
) -> Result<(MaybeQuantized<nn::Linear>, Option<Array>)> {
    if let Some(q) = quant {
        let (ql, bias) = make_quantized_linear_with_bias(weights, prefix, q.group_size, q.bits)?;
        Ok((MaybeQuantized::Quantized(ql), bias))
    } else {
        let (linear, bias) = make_linear_with_bias(weights, prefix)?;
        Ok((MaybeQuantized::Original(linear), bias))
    }
}

fn load_rms_norm(weights: &HashMap<String, Array>, prefix: &str, eps: f32) -> Result<nn::RmsNorm> {
    Ok(nn::RmsNorm {
        weight: Param::new(get_weight(weights, &format!("{prefix}.weight"))?),
        eps,
    })
}

fn load_talker_attention(
    weights: &HashMap<String, Array>,
    prefix: &str,
    config: &TalkerConfig,
    quant: Option<&QuantizationConfig>,
) -> Result<TalkerAttention> {
    // MRoPE with all 3 dims identical = standard RoPE for TTS
    // Qwen3 uses non-traditional (stride-based) RoPE, matching qwen3-mlx
    let rope = nn::RopeBuilder::new(config.head_dim)
        .base(config.rope_theta)
        .build()
        .map_err(|e| Error::Model(format!("RoPE build error: {e}")))?;

    let q_dim = config.num_attention_heads * config.head_dim;
    let kv_dim = config.num_key_value_heads * config.head_dim;

    // Merge Q/K/V projections into a single batched matmul
    let qkv_proj = merge_qkv_projections(
        weights, prefix, quant, q_dim, kv_dim,
    )?;

    Ok(TalkerAttention {
        n_heads: config.num_attention_heads,
        n_kv_heads: config.num_key_value_heads,
        head_dim: config.head_dim,
        scale: (config.head_dim as f32).sqrt().recip(),
        rope,
        qkv_proj,
        q_dim,
        kv_dim,
        o_proj: load_maybe_quantized(weights, &format!("{prefix}.o_proj"), quant)?,
        q_norm: load_rms_norm(weights, &format!("{prefix}.q_norm"), config.rms_norm_eps)?,
        k_norm: load_rms_norm(weights, &format!("{prefix}.k_norm"), config.rms_norm_eps)?,
    })
}

fn load_mlp(
    weights: &HashMap<String, Array>,
    prefix: &str,
    quant: Option<&QuantizationConfig>,
) -> Result<TalkerMlp> {
    Ok(TalkerMlp {
        gate_proj: load_maybe_quantized(weights, &format!("{prefix}.gate_proj"), quant)?,
        up_proj: load_maybe_quantized(weights, &format!("{prefix}.up_proj"), quant)?,
        down_proj: load_maybe_quantized(weights, &format!("{prefix}.down_proj"), quant)?,
    })
}

fn load_code_predictor_attention(
    weights: &HashMap<String, Array>,
    prefix: &str,
    config: &CodePredictorConfig,
    quant: Option<&QuantizationConfig>,
) -> Result<CodePredictorAttention> {
    let head_dim = config.head_dim;
    let rope = nn::RopeBuilder::new(head_dim)
        .base(config.rope_theta)
        .build()
        .map_err(|e| Error::Model(format!("RoPE build error: {e}")))?;

    let q_dim = config.num_attention_heads * head_dim;
    let kv_dim = config.num_key_value_heads * head_dim;
    let qkv_proj = merge_qkv_projections(weights, prefix, quant, q_dim, kv_dim)?;

    Ok(CodePredictorAttention {
        n_heads: config.num_attention_heads,
        n_kv_heads: config.num_key_value_heads,
        head_dim,
        scale: (head_dim as f32).sqrt().recip(),
        qkv_proj,
        q_dim,
        kv_dim,
        o_proj: load_maybe_quantized(weights, &format!("{prefix}.o_proj"), quant)?,
        q_norm: load_rms_norm(weights, &format!("{prefix}.q_norm"), config.rms_norm_eps())?,
        k_norm: load_rms_norm(weights, &format!("{prefix}.k_norm"), config.rms_norm_eps())?,
        rope,
    })
}

pub fn load_talker(model_dir: &Path, config: &TalkerConfig, quant: Option<&QuantizationConfig>, tts_pad_token_id: u32) -> Result<Talker> {
    // Load all weights
    let weights = load_all_weights(model_dir)?;

    // Text embedding (NOT quantized)
    let text_embedding = nn::Embedding {
        weight: Param::new(get_weight(&weights, "talker.model.text_embedding.weight")?),
    };

    // Codec embedding (NOT quantized, shared for all 16 groups)
    let codec_embedding = nn::Embedding {
        weight: Param::new(get_weight(&weights, "talker.model.codec_embedding.weight")?),
    };

    // Text projection
    let (fc1, fc1_bias) = load_maybe_quantized_with_bias(
        &weights,
        "talker.text_projection.linear_fc1",
        quant,
    )?;
    let (fc2, fc2_bias) = load_maybe_quantized_with_bias(
        &weights,
        "talker.text_projection.linear_fc2",
        quant,
    )?;
    let text_projection = TextProjection {
        fc1,
        fc1_bias,
        fc2,
        fc2_bias,
    };

    // Transformer layers
    let mut layers = Vec::with_capacity(config.num_hidden_layers as usize);
    for i in 0..config.num_hidden_layers {
        let prefix = format!("talker.model.layers.{i}");
        let attn = load_talker_attention(
            &weights,
            &format!("{prefix}.self_attn"),
            config,
            quant,
        )?;
        let mlp = load_mlp(&weights, &format!("{prefix}.mlp"), quant)?;
        let block = TalkerBlock {
            self_attn: attn,
            mlp,
            input_layernorm: load_rms_norm(
                &weights,
                &format!("{prefix}.input_layernorm"),
                config.rms_norm_eps,
            )?,
            post_attention_layernorm: load_rms_norm(
                &weights,
                &format!("{prefix}.post_attention_layernorm"),
                config.rms_norm_eps,
            )?,
        };
        layers.push(block);
    }

    let norm = load_rms_norm(&weights, "talker.model.norm", config.rms_norm_eps)?;
    let codec_head = load_maybe_quantized(&weights, "talker.codec_head", quant)?;

    // Code predictor
    let cp_config = &config.code_predictor_config;
    let mut cp_layers = Vec::with_capacity(cp_config.num_hidden_layers as usize);
    for i in 0..cp_config.num_hidden_layers {
        let prefix = format!("talker.code_predictor.model.layers.{i}");
        let attn = load_code_predictor_attention(
            &weights,
            &format!("{prefix}.self_attn"),
            cp_config,
            quant,
        )?;
        let mlp = load_mlp(&weights, &format!("{prefix}.mlp"), quant)?;
        let block = CodePredictorBlock {
            self_attn: attn,
            mlp,
            input_layernorm: load_rms_norm(
                &weights,
                &format!("{prefix}.input_layernorm"),
                cp_config.rms_norm_eps(),
            )?,
            post_attention_layernorm: load_rms_norm(
                &weights,
                &format!("{prefix}.post_attention_layernorm"),
                cp_config.rms_norm_eps(),
            )?,
        };
        cp_layers.push(block);
    }

    let cp_norm = load_rms_norm(
        &weights,
        "talker.code_predictor.model.norm",
        cp_config.rms_norm_eps(),
    )?;

    // Code predictor embeddings (15 for codebooks 1-15)
    let mut codec_embeddings = Vec::with_capacity(15);
    for i in 0..15 {
        let w = get_weight(
            &weights,
            &format!("talker.code_predictor.model.codec_embedding.{i}.weight"),
        )?;
        codec_embeddings.push(nn::Embedding {
            weight: Param::new(w),
        });
    }

    // Code predictor LM heads (15)
    let mut lm_heads = Vec::with_capacity(15);
    for i in 0..15 {
        lm_heads.push(load_maybe_quantized(
            &weights,
            &format!("talker.code_predictor.lm_head.{i}"),
            quant,
        )?);
    }

    let (mtp_proj, mtp_proj_bias) = load_maybe_quantized_with_bias(
        &weights,
        "talker.code_predictor.small_to_mtp_projection",
        quant,
    )?;

    // Stack codebook weights for batched gather+sum (optimization #1)
    let codec_weight_refs: Vec<&Array> = codec_embeddings
        .iter()
        .map(|e| e.weight.as_ref())
        .collect();
    let stacked_codec_weights =
        mlx_rs::ops::concatenate_axis(&codec_weight_refs, 0)?;
    let codec_vocab_size = cp_config.vocab_size;

    let code_predictor = CodePredictor {
        layers: cp_layers,
        norm: cp_norm,
        codec_embeddings,
        stacked_codec_weights,
        codec_vocab_size,
        lm_heads,
        small_to_mtp_projection: mtp_proj,
        mtp_proj_bias,
    };

    let num_layers = layers.len();
    Ok(Talker {
        config: config.clone(),
        tts_pad_token_id,
        text_embedding,
        codec_embedding,
        text_projection,
        layers,
        norm,
        codec_head,
        code_predictor,
        caches: (0..num_layers).map(|_| KVCache::new()).collect(),
    })
}

/// Load all weights from model.safetensors (or sharded index).
/// Public for speaker encoder loading.
pub fn load_all_weights(model_dir: &Path) -> Result<HashMap<String, Array>> {
    let index_path = model_dir.join("model.safetensors.index.json");
    if index_path.exists() {
        let json = std::fs::read_to_string(&index_path)?;
        let index: serde_json::Value = serde_json::from_str(&json)?;
        let weight_map = index["weight_map"]
            .as_object()
            .ok_or_else(|| Error::Config("Invalid weight index".to_string()))?;

        let files: std::collections::HashSet<&str> =
            weight_map.values().filter_map(|v| v.as_str()).collect();

        let mut all_weights = HashMap::new();
        for file in files {
            let path = model_dir.join(file);
            let loaded = Array::load_safetensors(&path)?;
            all_weights.extend(loaded);
        }
        Ok(all_weights)
    } else {
        let path = model_dir.join("model.safetensors");
        Ok(Array::load_safetensors(&path)?)
    }
}
