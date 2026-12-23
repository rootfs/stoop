use mlx_rs::{array, error::Exception, Array};

/// Build a pre-computed suppression mask as an Array.
/// Shape [vocab_size] with 0.0 for allowed tokens and -inf for suppressed tokens.
/// Suppresses [2048, 3072) except codec_eos.
pub fn build_suppression_mask(vocab_size: usize, eos_token: u32) -> Array {
    let mut mask = vec![0.0f32; vocab_size];
    for i in 2048..vocab_size.min(3072) {
        if i as u32 != eos_token {
            mask[i] = f32::NEG_INFINITY;
        }
    }
    Array::from_slice(&mask, &[vocab_size as i32])
}

/// Build an EOS suppression mask (for min_new_tokens enforcement).
/// Shape [vocab_size] with 0.0 for all tokens except -inf at eos_token.
pub fn build_eos_suppression_mask(vocab_size: usize, eos_token: u32) -> Array {
    let mut mask = vec![0.0f32; vocab_size];
    if (eos_token as usize) < vocab_size {
        mask[eos_token as usize] = f32::NEG_INFINITY;
    }
    Array::from_slice(&mask, &[vocab_size as i32])
}

/// Build an EOS unit mask for dynamic logit steering.
/// Shape [vocab_size] with 1.0 at eos_token and 0.0 elsewhere.
/// Multiply by a bias value and add to logits to encourage/suppress EOS.
pub fn build_eos_unit_mask(vocab_size: usize, eos_token: u32) -> Array {
    let mut mask = vec![0.0f32; vocab_size];
    if (eos_token as usize) < vocab_size {
        mask[eos_token as usize] = 1.0;
    }
    Array::from_slice(&mask, &[vocab_size as i32])
}

/// What is added to the score of the end mark: nothing until `long` frames,
/// then more and more, so that a voice that has lost its text stops.
pub fn compute_eos_steering_bias(step: usize, long: usize) -> f32 {
    let over = step as f32 / long.max(1) as f32 - 1.0;
    (over * 80.0).clamp(0.0, 40.0)
}

/// PRNG state for seeded sampling. Splits key after each sample.
pub struct SamplingKey {
    key: Array,
}

impl SamplingKey {
    /// Create a new sampling key from a seed.
    pub fn new(seed: u64) -> Result<Self, Exception> {
        let key = mlx_rs::random::key(seed)?;
        Ok(Self { key })
    }

    /// Sample from categorical distribution using this key, then advance state.
    pub fn categorical(&mut self, logits: &Array) -> Result<Array, Exception> {
        let (k1, k2) = mlx_rs::random::split(&self.key, 2)?;
        let token = mlx_rs::random::categorical(logits, None, None, &k1)?;
        self.key = k2;
        Ok(token)
    }
}

/// Samples without waiting for the GPU. `logits` is `[vocab]`; so is the mask.
/// `recent` are the tokens that count as repetition.
pub fn sample_later(
    logits: &Array,
    config: (f32, i32, f32, f32),
    key: Option<&mut SamplingKey>,
    mask: Option<&Array>,
    recent: Option<&Array>,
) -> Result<Array, Exception> {
    let (temperature, top_k, top_p, penalty) = config;
    let mut logits = logits.as_dtype(mlx_rs::Dtype::Float32)?.reshape(&[-1])?;
    if let Some(mask) = mask {
        logits = logits.add(mask)?;
    }
    if let (Some(recent), true) = (recent, penalty != 1.0) {
        let all = Array::arange::<_, i32>(None, logits.dim(0) as i32, None)?;
        let said = all.eq(&recent.reshape(&[-1, 1])?)?.any_axis(0, None)?;
        let positive = logits.gt(&array!(0.0f32))?;
        let lower = mlx_rs::ops::r#where(&positive, &logits.divide(&array!(penalty))?, &logits.multiply(&array!(penalty))?)?;
        logits = mlx_rs::ops::r#where(&said, &lower, &logits)?;
    }
    if temperature <= 0.0 {
        return mlx_rs::ops::indexing::argmax_axis(&logits, -1, None)?.as_dtype(mlx_rs::Dtype::Int32);
    }
    logits = logits.multiply(array!(1.0f32 / temperature))?;
    if top_k > 0 && top_k < logits.dim(0) as i32 {
        logits = apply_top_k(&logits, top_k)?;
    }
    if top_p > 0.0 && top_p < 1.0 {
        logits = apply_top_p(&logits, top_p)?;
    }
    match key {
        Some(key) => key.categorical(&logits)?,
        None => mlx_rs::random::categorical(&logits, None, None, None)?,
    }
    .as_dtype(mlx_rs::Dtype::Int32)
}

/// GPU-resident top-k: keep only the k largest logits, mask rest to -inf.
fn apply_top_k(logits: &Array, k: i32) -> Result<Array, Exception> {
    // topk returns the k largest values (unsorted)
    let top_values = mlx_rs::ops::indexing::topk(logits, k)?;
    // Threshold = minimum of the top-k values
    let threshold = top_values.min_axis(-1, true)?;
    // Mask everything below threshold
    let below = logits.lt(&threshold)?;
    mlx_rs::ops::r#where(&below, &array!(f32::NEG_INFINITY), logits)
}

/// GPU-resident top-p (nucleus) sampling: keep smallest set of tokens with cumulative probability >= p.
fn apply_top_p(logits: &Array, p: f32) -> Result<Array, Exception> {
    // Sort logits descending (negate → ascending sort → negate back)
    let sorted = mlx_rs::ops::sort_axis(&logits.negative()?, -1)?.negative()?;

    // Softmax on sorted logits → probabilities in descending order
    let sorted_probs = mlx_rs::ops::softmax_axis(&sorted, -1, None::<bool>)?;

    // Cumulative sum of sorted probabilities
    let cum_probs = mlx_rs::ops::cumsum(&sorted_probs, Some(-1), None, None)?;

    // Mask: remove tokens where cumsum (before this token) >= p.
    // shifted_cum = cumsum - current_prob gives the cumsum BEFORE this token.
    // Keep tokens where shifted_cum < p (includes the token that crosses p).
    let shifted_cum = cum_probs.subtract(&sorted_probs)?;
    let to_remove = shifted_cum.ge(&array!(p))?;

    // Find threshold: the minimum logit value among kept tokens in sorted space.
    // Replace removed tokens with +MAX so they don't affect the min.
    let kept_sorted = mlx_rs::ops::r#where(&to_remove, &array!(f32::MAX), &sorted)?;
    let threshold = kept_sorted.min_axis(-1, true)?;

    // Apply threshold to original (unsorted) logits
    let below = logits.lt(&threshold)?;
    mlx_rs::ops::r#where(&below, &array!(f32::NEG_INFINITY), logits)
}
