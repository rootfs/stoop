//! The words of a turn, written down with the help of a guess.
//!
//! While somebody speaks, what was said so far is written down again and
//! again, and each time most of it is already known. The model reads the guess
//! in one go, as quick as a single word, and says for each place in it what it
//! would have written. As far as that is the same, the guess is right, and from
//! there on it writes by itself. The words are those it writes without a guess,
//! but for ties, such as a comma or none.

use mlx_rs::ops::indexing::{argmax_axis, IndexOp};
use mlx_rs::Array;

use crate::error::{Error, Result};
use crate::qwen::{Cache, QwenModel};

/// The most of a guess that is read at once.
const AT_ONCE: usize = 48;
/// The same token this often in a row is a model that hangs.
const HANGS: usize = 10;

/// A token, and how sure the model was of it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Token {
    pub id: i32,
    pub sure: f32,
}

/// What follows the last token in the guess, looked for near where it should
/// be: some words may have been added or left out.
fn follows<'a>(guess: &'a [i32], at: usize, last: i32) -> &'a [i32] {
    let near = at.saturating_sub(3)..(at + 8).min(guess.len());
    // The nearest place first.
    let found = near.filter(|&i| guess[i] == last).min_by_key(|&i| i.abs_diff(at));
    found.map_or(&[], |i| &guess[i + 1..(i + 1 + AT_ONCE).min(guess.len())])
}

/// Writes until one of `ends`, or `most` tokens. `cache` has what came before
/// `prompt`; afterwards it holds the prompt, and no more.
pub fn write(
    model: &mut QwenModel,
    cache: &mut Vec<Cache>,
    prompt: &Array,
    guess: &[i32],
    ends: &[i32],
    most: usize,
) -> Result<Vec<Token>> {
    let size = prompt.shape()[2];
    let mut tokens: Vec<Token> = Vec::new();
    let mut read = &guess[..guess.len().min(AT_ONCE)];
    let mut next = prompt.clone();
    let start = cache.first().map_or(0, Cache::len) + prompt.shape()[1];
    loop {
        let input = if read.is_empty() {
            next
        } else {
            let ids = Array::from_slice(read, &[1, read.len() as i32]);
            mlx_rs::ops::concatenate_axis(&[&next, &model.get_token_embeddings(&ids)?.as_dtype(next.dtype())?], 1)?
        };
        let hidden = model.forward_embeddings(&input, cache)?;
        // One answer for what came before the guess, and one for each token in it.
        let places = read.len() as i32 + 1;
        let hidden = hidden.index((.., -places.., ..)).reshape(&[places, size])?;
        let logits = model.compute_logits(&hidden)?.as_dtype(mlx_rs::Dtype::Float32)?;
        let best = argmax_axis(&logits, -1, true)?;
        let score = logits.subtract(&mlx_rs::ops::logsumexp_axis(&logits, -1, true)?)?;
        let sure = mlx_rs::ops::indexing::take_along_axis(&score, &best, -1)?.exp()?;
        let best = best.reshape(&[-1])?.as_dtype(mlx_rs::Dtype::Int32)?;
        let sure = sure.reshape(&[-1])?;
        mlx_rs::transforms::eval([&best, &sure])?;
        let lost = |e: mlx_rs::error::AsSliceError| Error::Inference(e.to_string());
        let (best, sure) = (best.try_as_slice::<i32>().map_err(lost)?, sure.try_as_slice::<f32>().map_err(lost)?);

        for i in 0..best.len() {
            let same = tokens.iter().rev().take(HANGS - 1).filter(|t| t.id == best[i]).count();
            if ends.contains(&best[i]) || tokens.len() >= most || same == HANGS - 1 {
                cache.iter_mut().for_each(|c| c.keep(start));
                return Ok(tokens);
            }
            tokens.push(Token { id: best[i], sure: sure[i] });
            if read.get(i) != Some(&best[i]) {
                break;
            }
        }
        let Some(last) = tokens.last() else { return Err(Error::Inference("no answer".into())) };
        // The last token is not in the cache; what was guessed wrong is.
        cache.iter_mut().for_each(|c| c.keep(start + tokens.len() as i32 - 1));
        read = follows(guess, tokens.len() - 1, last.id);
        next = model.get_token_embeddings(&Array::from_slice(&[last.id], &[1, 1]))?;
    }
}

#[cfg(test)]
mod tests {
    use super::follows;

    #[test]
    fn a_guess_is_taken_up_again_after_a_word_was_added_or_left_out() {
        let guess = [1, 2, 3, 4, 5, 6];
        assert_eq!(follows(&guess, 2, 3), [4, 5, 6]);
        assert_eq!(follows(&guess, 3, 3), [4, 5, 6], "one was added");
        assert_eq!(follows(&guess, 1, 3), [4, 5, 6], "one was left out");
        assert!(follows(&guess, 2, 9).is_empty() && follows(&guess, 5, 6).is_empty() && follows(&[], 0, 1).is_empty());
        assert_eq!(follows(&[7, 1, 7, 2], 2, 7), [2], "the nearest of two");
    }
}
