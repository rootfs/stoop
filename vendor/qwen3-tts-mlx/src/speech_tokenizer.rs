//! Speech tokenizer decoder: converts 16-codebook discrete codes to 24kHz waveform.

use std::collections::HashMap;
use std::path::Path;

use mlx_rs::{
    array,
    builder::Builder,
    module::{Module, Param},
    nn,
    ops::{
        arange, concatenate_axis,
        indexing::{IndexOp, NewAxis},
        zeros,
    },
    transforms::eval,
    Array,
};

use crate::config::DecoderConfig;
use crate::error::{Error, Result};

// ============================================================================
// Helper: Causal Conv1d (left-padding)
// ============================================================================

pub struct CausalConv1d {
    pub conv: nn::Conv1d,
    pub pad: i32,
    /// The end of what came before, when decoding goes on in pieces.
    pub before: Option<Array>,
}

impl CausalConv1d {
    pub fn forward(&mut self, x: &Array) -> Result<Array> {
        // x: [B, T, C] - pad left by (kernel_size - 1) * dilation
        let x = if self.pad > 0 {
            let before = match self.before.take() {
                Some(before) => before,
                None => zeros::<f32>(&[x.dim(0) as i32, self.pad, x.dim(2) as i32])?,
            };
            let x = concatenate_axis(&[&before, x], 1)?;
            self.before = Some(x.index((.., -self.pad.., ..)));
            x
        } else {
            x.clone()
        };
        Ok(self.conv.forward(&x)?)
    }
}

// ============================================================================
// Helper: Causal ConvTranspose1d
// ============================================================================

pub struct CausalConvTranspose1d {
    pub conv_t: nn::ConvTranspose1d,
    pub trim_right: i32,
    /// What the last piece adds to the start of the next.
    pub over: Option<Array>,
}

impl CausalConvTranspose1d {
    pub fn forward(&mut self, x: &Array) -> Result<Array> {
        let mut y = self.conv_t.forward(&x)?;
        // Trim right to maintain causal property
        if self.trim_right > 0 {
            if let Some(over) = self.over.take() {
                let head = y.index((.., ..self.trim_right, ..)).add(over)?;
                y = concatenate_axis(&[&head, &y.index((.., self.trim_right.., ..))], 1)?;
            }
            let tail = y.index((.., -self.trim_right.., ..));
            // The next piece brings the bias itself.
            self.over = Some(match self.conv_t.bias.as_ref() {
                Some(bias) => tail.subtract(bias)?,
                None => tail,
            });
            let keep = y.dim(1) as i32 - self.trim_right;
            y = y.index((.., ..keep, ..));
        }
        Ok(y)
    }
}

// ============================================================================
// SnakeBeta activation: x + (1/beta) * sin^2(alpha * x)
// ============================================================================

pub struct SnakeBeta {
    pub alpha_exp: Array, // [1, 1, C] — pre-exponentiated at load time
    pub beta_exp: Array,  // [1, 1, C] — pre-exponentiated at load time
}

impl SnakeBeta {
    pub fn forward(&self, x: &Array) -> Result<Array> {
        // x: [B, T, C], alpha_exp/beta_exp: [1, 1, C] (exp already applied at load)
        // Formula: x + sin^2(alpha_exp * x) / (beta_exp + 1e-9)
        crate::metal_kernels::fused_snake_beta(x, &self.alpha_exp, &self.beta_exp)
            .map_err(|e| crate::error::Error::Model(format!("SnakeBeta kernel: {e}")))
    }
}

// ============================================================================
// Residual Unit
// ============================================================================

pub struct ResidualUnit {
    pub act1: SnakeBeta,
    pub conv1: CausalConv1d,
    pub act2: SnakeBeta,
    pub conv2: CausalConv1d,
}

impl ResidualUnit {
    pub fn forward(&mut self, x: &Array) -> Result<Array> {
        let h = self.act1.forward(x)?;
        let h = self.conv1.forward(&h)?;
        let h = self.act2.forward(&h)?;
        let h = self.conv2.forward(&h)?;
        Ok(x.add(h)?)
    }
}

// ============================================================================
// Decoder Block: SnakeBeta → ConvTranspose1d → 3 ResidualUnits
// ============================================================================

pub struct DecoderBlock {
    pub snake: SnakeBeta,
    pub conv_t: CausalConvTranspose1d,
    pub res_units: Vec<ResidualUnit>,
}

impl DecoderBlock {
    pub fn forward(&mut self, x: &Array) -> Result<Array> {
        let mut h = self.snake.forward(x)?;
        h = self.conv_t.forward(&h)?;
        for ru in &mut self.res_units {
            h = ru.forward(&h)?;
        }
        Ok(h)
    }
}

// ============================================================================
// ConvNeXt Block
// ============================================================================

pub struct ConvNeXtBlock {
    pub dwconv: CausalConv1d,
    pub norm_weight: Array,
    pub norm_bias: Array,
    pub pwconv1_weight: Array,
    pub pwconv1_bias: Array,
    pub pwconv2_weight: Array,
    pub pwconv2_bias: Array,
    pub gamma: Array,
}

impl ConvNeXtBlock {
    pub fn forward(&mut self, x: &Array) -> Result<Array> {
        let residual = x.clone();

        // Depthwise conv
        let mut h = self.dwconv.forward(x)?;

        // Layer norm along last dim
        let mean = h.mean_axis(-1, true)?;
        let var = h.var_axis(-1, true, None)?;
        let norm_weight = self.norm_weight.reshape(&[1, 1, -1])?;
        let norm_bias = self.norm_bias.reshape(&[1, 1, -1])?;
        let inv_std = var.add(array!(1e-6f32))?.rsqrt()?;
        h = h
            .subtract(&mean)?
            .multiply(&inv_std)?
            .multiply(&norm_weight)?
            .add(&norm_bias)?;

        // Pointwise MLP (implemented as matmul since these are Linear weights)
        h = h
            .matmul(&self.pwconv1_weight.t())?
            .add(&self.pwconv1_bias)?;
        h = nn::gelu(h)?;
        h = h
            .matmul(&self.pwconv2_weight.t())?
            .add(&self.pwconv2_bias)?;

        // Layer scale
        let gamma = self.gamma.reshape(&[1, 1, -1])?;
        h = h.multiply(&gamma)?;

        Ok(residual.add(h)?)
    }
}

// ============================================================================
// Decoder Transformer Layer (with LayerScale)
// ============================================================================

pub struct DecoderTransformerLayer {
    pub input_layernorm: nn::RmsNorm,
    pub q_proj: nn::Linear,
    pub k_proj: nn::Linear,
    pub v_proj: nn::Linear,
    pub o_proj: nn::Linear,
    pub attn_layer_scale: Array,
    pub post_attention_layernorm: nn::RmsNorm,
    pub gate_proj: nn::Linear,
    pub up_proj: nn::Linear,
    pub down_proj: nn::Linear,
    pub mlp_layer_scale: Array,

    pub n_heads: i32,
    pub head_dim: i32,
    pub rope: nn::Rope,
    /// Keys and values of the frames that can still be attended to.
    pub kept: Option<(Array, Array)>,
}

impl DecoderTransformerLayer {
    #[allow(non_snake_case)]
    pub fn forward(&mut self, x: &Array, mask: Option<&Array>, offset: i32, keep: i32) -> Result<Array> {
        let B = x.dim(0) as i32;
        let L = x.dim(1) as i32;
        let scale = (self.head_dim as f32).sqrt().recip();

        let normed = self.input_layernorm.forward(x)?;
        let q = self.q_proj.forward(&normed)?
            .reshape(&[B, L, self.n_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let k = self.k_proj.forward(&normed)?
            .reshape(&[B, L, self.n_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let v = self.v_proj.forward(&normed)?
            .reshape(&[B, L, self.n_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;

        let q = self.rope.forward(nn::RopeInputBuilder::new(&q).offset(offset).build().unwrap())?;
        let k = self.rope.forward(nn::RopeInputBuilder::new(&k).offset(offset).build().unwrap())?;

        let (k, v) = match self.kept.take() {
            Some((k0, v0)) => (concatenate_axis(&[&k0, &k], 2)?, concatenate_axis(&[&v0, &v], 2)?),
            None => (k, v),
        };
        let from = (k.dim(2) as i32 - keep).max(0);
        self.kept = Some((k.index((.., .., from.., ..)), v.index((.., .., from.., ..))));

        let attn_out = mlx_rs::fast::scaled_dot_product_attention(
            q, k, v, scale,
            mask.map(mlx_rs::fast::ScaledDotProductAttentionMask::Array),
        )?
        .transpose_axes(&[0, 2, 1, 3])?
        .reshape(&[B, L, -1])?;

        let attn_out = self.o_proj.forward(&attn_out)?;
        let attn_scale = self.attn_layer_scale.reshape(&[1, 1, -1])?;
        let attn_out = attn_out.multiply(&attn_scale)?;
        // Fused: h = x + attn_out, normed = rmsnorm(h, weight)
        let (h, normed) = crate::metal_kernels::fused_residual_rmsnorm(
            &attn_out, x, &self.post_attention_layernorm.weight,
        ).map_err(|e| crate::error::Error::Model(format!("fused_residual_rmsnorm: {e}")))?;
        let gate_raw = self.gate_proj.forward(&normed)?;
        let up = self.up_proj.forward(&normed)?;
        let activated = mlx_rs_core::fused_swiglu(&up, &gate_raw)
            .map_err(|e| crate::error::Error::Model(format!("fused_swiglu: {e}")))?;
        let mlp_out = self.down_proj.forward(&activated)?;
        let mlp_scale = self.mlp_layer_scale.reshape(&[1, 1, -1])?;
        let mlp_out = mlp_out.multiply(&mlp_scale)?;

        Ok(h.add(mlp_out)?)
    }
}

// ============================================================================
// Full Speech Tokenizer Decoder
// ============================================================================

pub struct SpeechTokenizerDecoder {
    pub semantic_codebook: Array,
    pub acoustic_codebooks: Vec<Array>,
    pub rvq_first_output_proj: nn::Conv1d,
    pub rvq_rest_output_proj: nn::Conv1d,

    pub pre_conv: CausalConv1d,

    pub pre_transformer_input_proj: nn::Linear,
    pub pre_transformer_output_proj: nn::Linear,
    pub pre_transformer_norm: nn::RmsNorm,
    pub pre_transformer_layers: Vec<DecoderTransformerLayer>,

    pub upsample_convs: Vec<CausalConvTranspose1d>,
    pub upsample_convnext: Vec<ConvNeXtBlock>,

    pub initial_conv: CausalConv1d,
    pub decoder_blocks: Vec<DecoderBlock>,
    pub final_snake: SnakeBeta,
    pub final_conv: CausalConv1d,

    pub config: DecoderConfig,
    /// Frames decoded since `begin`.
    pub done: i32,
}

impl SpeechTokenizerDecoder {

    /// Decode 16-codebook codes to waveform samples.
    pub fn decode(&mut self, codes: &[[u32; 16]]) -> Result<Vec<f32>> {
        self.begin();
        let samples = self.decode_next(codes);
        self.begin();
        samples
    }

    /// Forgets what was decoded before.
    pub fn begin(&mut self) {
        self.done = 0;
        for layer in &mut self.pre_transformer_layers {
            layer.kept = None;
        }
        for conv in [&mut self.pre_conv, &mut self.initial_conv, &mut self.final_conv] {
            conv.before = None;
        }
        for up in &mut self.upsample_convs {
            up.over = None;
        }
        for next in &mut self.upsample_convnext {
            next.dwconv.before = None;
        }
        for block in &mut self.decoder_blocks {
            block.conv_t.over = None;
            for unit in &mut block.res_units {
                unit.conv1.before = None;
                unit.conv2.before = None;
            }
        }
    }

    /// Everything the next piece depends on. Computed with each piece, so that
    /// what led to it can be let go.
    pub fn state(&self) -> Vec<&Array> {
        let mut all = Vec::new();
        for layer in &self.pre_transformer_layers {
            all.extend(layer.kept.iter().flat_map(|(k, v)| [k, v]));
        }
        all.extend(self.upsample_convs.iter().filter_map(|u| u.over.as_ref()));
        all.extend(self.upsample_convnext.iter().filter_map(|n| n.dwconv.before.as_ref()));
        for block in &self.decoder_blocks {
            all.extend(block.conv_t.over.as_ref());
            all.extend(block.res_units.iter().flat_map(|u| [&u.conv1, &u.conv2]).filter_map(|c| c.before.as_ref()));
        }
        all.extend([&self.pre_conv, &self.initial_conv, &self.final_conv].into_iter().filter_map(|c| c.before.as_ref()));
        all
    }

    /// Decodes the frames that follow those decoded since `begin`.
    pub fn decode_next(&mut self, codes: &[[u32; 16]]) -> Result<Vec<f32>> {
        if codes.is_empty() {
            return Ok(vec![]);
        }
        let flat: Vec<i32> = codes.iter().flatten().map(|&c| c as i32).collect();
        let h = self.decode_later(&Array::from_slice(&flat, &[codes.len() as i32, 16]))?;
        let mut all = self.state();
        all.push(&h);
        eval(all)?;
        Ok(h.as_slice::<f32>().to_vec())
    }

    /// As `decode_next`, for codes `[frames, 16]` that need not be computed
    /// yet. The samples are computed when they are first needed.
    pub fn decode_later(&mut self, codes: &Array) -> Result<Array> {
        let num_frames = codes.dim(0) as i32;

        // Step 1: Dequantize
        let quantized = self.dequantize(codes)?;

        // Step 2: Pre-conv
        let h = self.pre_conv.forward(&quantized)?;

        // Step 3: Pre-transformer
        let mut h = self.pre_transformer_input_proj.forward(&h)?;
        let keep = self.config.sliding_window - 1;
        let mask = create_sliding_window_mask(self.done.min(keep), num_frames, self.config.sliding_window)?;
        for layer in &mut self.pre_transformer_layers {
            h = layer.forward(&h, Some(&mask), self.done, keep)?;
        }
        h = self.pre_transformer_norm.forward(&h)?;
        h = self.pre_transformer_output_proj.forward(&h)?;

        // Step 4: ConvNeXt upsample
        for i in 0..self.upsample_convs.len() {
            h = self.upsample_convs[i].forward(&h)?;
            h = self.upsample_convnext[i].forward(&h)?;
        }

        // Step 5: Audio decoder
        h = self.initial_conv.forward(&h)?;
        for block in &mut self.decoder_blocks {
            h = block.forward(&h)?;
        }
        h = self.final_snake.forward(&h)?;
        h = self.final_conv.forward(&h)?;

        self.done += num_frames;
        Ok(mlx_rs::ops::clip(&h, (-1.0f32, 1.0f32))?.reshape(&[-1])?)
    }

    fn dequantize(&mut self, codes: &Array) -> Result<Array> {
        // A frame past the end holds codes that mean no sound.
        let codes = mlx_rs::ops::minimum(codes, &array!(self.semantic_codebook.dim(0) as i32 - 1))?;
        let semantic_embed = gather_embeddings(&self.semantic_codebook, &codes.index((.., 0)).index(NewAxis))?;
        let semantic_out = self.rvq_first_output_proj.forward(&semantic_embed)?;

        let mut acoustic_sum = gather_embeddings(&self.acoustic_codebooks[0], &codes.index((.., 1)).index(NewAxis))?;
        for g in 1..15 {
            let embed = gather_embeddings(&self.acoustic_codebooks[g], &codes.index((.., g as i32 + 1)).index(NewAxis))?;
            acoustic_sum = acoustic_sum.add(embed)?;
        }
        let acoustic_out = self.rvq_rest_output_proj.forward(&acoustic_sum)?;

        Ok(semantic_out.add(acoustic_out)?)
    }
}

/// Gather embeddings: codebook[indices]
fn gather_embeddings(codebook: &Array, indices: &Array) -> Result<Array> {
    // codebook: [vocab_size, dim], indices: [B, T]
    // result: [B, T, dim]
    let flat = indices.flatten(0, -1)?;
    Ok(codebook.index(flat).reshape(&[
        indices.dim(0) as i32,
        indices.dim(1) as i32,
        codebook.dim(1) as i32,
    ])?)
}

/// For `seq_len` new frames after `kept` earlier ones.
fn create_sliding_window_mask(kept: i32, seq_len: i32, window_size: i32) -> Result<Array> {
    let rows = arange::<_, i32>(kept, kept + seq_len, None)?;
    let cols = arange::<_, i32>(0, kept + seq_len, None)?;

    let rows = rows.index((.., NewAxis));
    let cols = cols.index(NewAxis);

    // Causal + sliding window: attend if row >= col AND row - col < window_size
    let causal = rows.ge(&cols)?;
    let window = rows.subtract(&cols)?.lt(&array!(window_size))?;
    let bool_mask = causal.logical_and(&window)?;

    // Convert to float additive mask: 0.0 where attend, -inf where masked
    // scaled_dot_product_attention adds this mask to the attention logits
    let float_mask = mlx_rs::ops::r#where(
        &bool_mask,
        &array!(0.0f32),
        &array!(f32::NEG_INFINITY),
    )?;

    Ok(float_mask)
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

fn transpose_conv_weight(w: &Array) -> Result<Array> {
    Ok(w.transpose_axes(&[0, 2, 1])?)
}

fn transpose_conv_t_weight(w: &Array) -> Result<Array> {
    Ok(w.transpose_axes(&[1, 2, 0])?)
}

fn load_causal_conv1d(
    weights: &HashMap<String, Array>,
    prefix: &str,
    dilation: i32,
) -> Result<CausalConv1d> {
    let w = get_weight(weights, &format!("{prefix}.conv.weight"))?;
    let b = get_weight(weights, &format!("{prefix}.conv.bias"))?;
    let w = transpose_conv_weight(&w)?;

    let out_ch = w.dim(0) as i32;
    let kernel_size = w.dim(1) as i32;
    let in_ch = w.dim(2) as i32;
    let pad = (kernel_size - 1) * dilation;

    let groups = if in_ch == 1 && out_ch > 1 { out_ch } else { 1 };
    let actual_in = in_ch * groups;

    let mut conv = nn::Conv1dBuilder::new(actual_in, out_ch, kernel_size)
        .dilation(dilation)
        .groups(groups)
        .build()?;
    conv.weight = Param::new(w);
    conv.bias = Param::new(Some(b));

    Ok(CausalConv1d { conv, pad, before: None })
}

fn load_causal_conv_transpose1d(
    weights: &HashMap<String, Array>,
    prefix: &str,
    stride: i32,
) -> Result<CausalConvTranspose1d> {
    let w = get_weight(weights, &format!("{prefix}.conv.weight"))?;
    let b = get_weight(weights, &format!("{prefix}.conv.bias"))?;
    let w = transpose_conv_t_weight(&w)?;

    let out_ch = w.dim(0) as i32;
    let kernel_size = w.dim(1) as i32;
    let in_ch = w.dim(2) as i32;

    let mut conv_t = nn::ConvTranspose1dBuilder::new(in_ch, out_ch, kernel_size)
        .stride(stride)
        .build()?;
    conv_t.weight = Param::new(w);
    conv_t.bias = Param::new(Some(b));

    // Causal ConvTranspose1d: trim excess = kernel_size - stride from right
    let trim_right = kernel_size - stride;
    Ok(CausalConvTranspose1d {
        conv_t,
        trim_right,
        over: None,
    })
}

fn load_snake_beta(weights: &HashMap<String, Array>, prefix: &str) -> Result<SnakeBeta> {
    let alpha = get_weight(weights, &format!("{prefix}.alpha"))?;
    let beta = get_weight(weights, &format!("{prefix}.beta"))?;
    // Precompute exp() at load time — alpha/beta are stored in log space
    let alpha_exp = alpha.reshape(&[1, 1, -1])?.exp()?;
    let beta_exp = beta.reshape(&[1, 1, -1])?.exp()?;
    eval([&alpha_exp, &beta_exp])?;
    Ok(SnakeBeta { alpha_exp, beta_exp })
}

fn load_residual_unit(
    weights: &HashMap<String, Array>,
    prefix: &str,
    dilation: i32,
) -> Result<ResidualUnit> {
    Ok(ResidualUnit {
        act1: load_snake_beta(weights, &format!("{prefix}.act1"))?,
        conv1: load_causal_conv1d(weights, &format!("{prefix}.conv1"), dilation)?,
        act2: load_snake_beta(weights, &format!("{prefix}.act2"))?,
        conv2: load_causal_conv1d(weights, &format!("{prefix}.conv2"), 1)?,
    })
}

fn load_linear(weights: &HashMap<String, Array>, prefix: &str) -> Result<nn::Linear> {
    let w = get_weight(weights, &format!("{prefix}.weight"))?;
    let b = weights.get(&format!("{prefix}.bias")).cloned();
    Ok(nn::Linear {
        weight: Param::new(w),
        bias: Param::new(b),
    })
}

fn load_decoder_transformer_layer(
    weights: &HashMap<String, Array>,
    prefix: &str,
    config: &DecoderConfig,
) -> Result<DecoderTransformerLayer> {
    let rope = nn::RopeBuilder::new(config.head_dim)
        .base(config.rope_theta)
        .build()
        .map_err(|e| Error::Model(format!("RoPE build: {e}")))?;

    Ok(DecoderTransformerLayer {
        input_layernorm: nn::RmsNorm {
            weight: Param::new(get_weight(weights, &format!("{prefix}.input_layernorm.weight"))?),
            eps: config.rms_norm_eps,
        },
        q_proj: load_linear(weights, &format!("{prefix}.self_attn.q_proj"))?,
        k_proj: load_linear(weights, &format!("{prefix}.self_attn.k_proj"))?,
        v_proj: load_linear(weights, &format!("{prefix}.self_attn.v_proj"))?,
        o_proj: load_linear(weights, &format!("{prefix}.self_attn.o_proj"))?,
        attn_layer_scale: get_weight(weights, &format!("{prefix}.self_attn_layer_scale.scale"))?,
        post_attention_layernorm: nn::RmsNorm {
            weight: Param::new(get_weight(weights, &format!("{prefix}.post_attention_layernorm.weight"))?),
            eps: config.rms_norm_eps,
        },
        gate_proj: load_linear(weights, &format!("{prefix}.mlp.gate_proj"))?,
        up_proj: load_linear(weights, &format!("{prefix}.mlp.up_proj"))?,
        down_proj: load_linear(weights, &format!("{prefix}.mlp.down_proj"))?,
        mlp_layer_scale: get_weight(weights, &format!("{prefix}.mlp_layer_scale.scale"))?,
        n_heads: config.num_attention_heads,
        head_dim: config.head_dim,
        rope,
        kept: None,
    })
}

fn normalize_codebook(embedding_sum: &Array, cluster_usage: &Array) -> Result<Array> {
    // embedding = embedding_sum / clamp(cluster_usage, min=1e-5).unsqueeze(-1)
    let clamped = mlx_rs::ops::maximum(cluster_usage, &array!(1e-5f32))?;
    Ok(embedding_sum.divide(clamped.index((.., NewAxis)))?)
}

pub fn load_speech_tokenizer(model_dir: &Path, config: &DecoderConfig) -> Result<SpeechTokenizerDecoder> {
    let st_dir = model_dir.join("speech_tokenizer");
    let path = st_dir.join("model.safetensors");
    let weights: HashMap<String, Array> = Array::load_safetensors(&path)?;

    // SplitRVQ codebooks
    let sem_sum = get_weight(&weights, "decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum")?;
    let sem_usage = get_weight(&weights, "decoder.quantizer.rvq_first.vq.layers.0._codebook.cluster_usage")?;
    let semantic_codebook = normalize_codebook(&sem_sum, &sem_usage)?;

    let mut acoustic_codebooks = Vec::with_capacity(15);
    for i in 0..15 {
        let sum = get_weight(&weights, &format!("decoder.quantizer.rvq_rest.vq.layers.{i}._codebook.embedding_sum"))?;
        let usage = get_weight(&weights, &format!("decoder.quantizer.rvq_rest.vq.layers.{i}._codebook.cluster_usage"))?;
        acoustic_codebooks.push(normalize_codebook(&sum, &usage)?);
    }

    // RVQ output projections (Conv1d k=1)
    let rvq_first_w = transpose_conv_weight(&get_weight(&weights, "decoder.quantizer.rvq_first.output_proj.weight")?)?;
    let out_dim = rvq_first_w.dim(0) as i32;
    let in_dim = rvq_first_w.dim(2) as i32;
    let mut rvq_first_output_proj = nn::Conv1dBuilder::new(in_dim, out_dim, 1).bias(false).build()?;
    rvq_first_output_proj.weight = Param::new(rvq_first_w);

    let rvq_rest_w = transpose_conv_weight(&get_weight(&weights, "decoder.quantizer.rvq_rest.output_proj.weight")?)?;
    let out_dim = rvq_rest_w.dim(0) as i32;
    let in_dim = rvq_rest_w.dim(2) as i32;
    let mut rvq_rest_output_proj = nn::Conv1dBuilder::new(in_dim, out_dim, 1).bias(false).build()?;
    rvq_rest_output_proj.weight = Param::new(rvq_rest_w);

    // Pre-conv
    let pre_conv = load_causal_conv1d(&weights, "decoder.pre_conv", 1)?;

    // Pre-transformer
    let pre_transformer_input_proj = load_linear(&weights, "decoder.pre_transformer.input_proj")?;
    let pre_transformer_output_proj = load_linear(&weights, "decoder.pre_transformer.output_proj")?;
    let pre_transformer_norm = nn::RmsNorm {
        weight: Param::new(get_weight(&weights, "decoder.pre_transformer.norm.weight")?),
        eps: config.rms_norm_eps,
    };

    let mut pre_transformer_layers = Vec::with_capacity(config.num_hidden_layers as usize);
    for i in 0..config.num_hidden_layers {
        pre_transformer_layers.push(load_decoder_transformer_layer(
            &weights,
            &format!("decoder.pre_transformer.layers.{i}"),
            config,
        )?);
    }

    // ConvNeXt upsample
    let mut upsample_convs = Vec::new();
    let mut upsample_convnext = Vec::new();
    for (i, &ratio) in config.upsampling_ratios.iter().enumerate() {
        upsample_convs.push(load_causal_conv_transpose1d(&weights, &format!("decoder.upsample.{i}.0"), ratio)?);
        let prefix = format!("decoder.upsample.{i}.1");
        upsample_convnext.push(ConvNeXtBlock {
            dwconv: load_causal_conv1d(&weights, &format!("{prefix}.dwconv"), 1)?,
            norm_weight: get_weight(&weights, &format!("{prefix}.norm.weight"))?,
            norm_bias: get_weight(&weights, &format!("{prefix}.norm.bias"))?,
            pwconv1_weight: get_weight(&weights, &format!("{prefix}.pwconv1.weight"))?,
            pwconv1_bias: get_weight(&weights, &format!("{prefix}.pwconv1.bias"))?,
            pwconv2_weight: get_weight(&weights, &format!("{prefix}.pwconv2.weight"))?,
            pwconv2_bias: get_weight(&weights, &format!("{prefix}.pwconv2.bias"))?,
            gamma: get_weight(&weights, &format!("{prefix}.gamma"))?,
        });
    }

    // Audio decoder
    let initial_conv = load_causal_conv1d(&weights, "decoder.decoder.0", 1)?;
    let dilations = [1, 3, 9];
    let mut decoder_blocks = Vec::new();
    for (b_idx, &rate) in config.upsample_rates.iter().enumerate() {
        let bi = b_idx + 1;
        decoder_blocks.push(DecoderBlock {
            snake: load_snake_beta(&weights, &format!("decoder.decoder.{bi}.block.0"))?,
            conv_t: load_causal_conv_transpose1d(&weights, &format!("decoder.decoder.{bi}.block.1"), rate)?,
            res_units: dilations.iter().enumerate().map(|(r_idx, &dil)| {
                let ri = r_idx + 2;
                load_residual_unit(&weights, &format!("decoder.decoder.{bi}.block.{ri}"), dil)
            }).collect::<Result<Vec<_>>>()?,
        });
    }

    let final_snake = load_snake_beta(&weights, "decoder.decoder.5")?;
    let final_conv = load_causal_conv1d(&weights, "decoder.decoder.6", 1)?;

    Ok(SpeechTokenizerDecoder {
        done: 0,
        semantic_codebook,
        acoustic_codebooks,
        rvq_first_output_proj,
        rvq_rest_output_proj,
        pre_conv,
        pre_transformer_input_proj,
        pre_transformer_output_proj,
        pre_transformer_norm,
        pre_transformer_layers,
        upsample_convs,
        upsample_convnext,
        initial_conv,
        decoder_blocks,
        final_snake,
        final_conv,
        config: config.clone(),
    })
}
