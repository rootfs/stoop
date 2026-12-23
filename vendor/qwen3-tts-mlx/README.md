# qwen3-tts-mlx

This is a part of `qwen3-tts-mlx` of [OminiX-MLX](https://github.com/OminiX-ai/OminiX-MLX) at
`3c22ec5c4f1d2d48521c6ebaf9f20794e4d062ce`, by its authors, under MIT or Apache 2.0. What Stoop does not use was left
out. What is different, each checked against the original in [mlx-audio](https://github.com/Blaizzy/mlx-audio):

- The model is given the whole text before it speaks, not a word with each frame, and may tell the language itself.
- A manner of speaking can be given together with one of the voices.
- All 16 codes of a frame are sampled, as the model is meant to be used, not only the first.
- The GPU is waited for once for each piece of speech, not 17 times for each frame, and has the next frame to work on
  meanwhile.
- The decoder goes on from where it was, so a piece costs no more for what came before it. In pieces or at once, the
  sound is the same.
- The sound is clipped, not bent by `tanh`. Words are split as by the tokenizer of Qwen2. The decoder looks back 72
  frames, not 73.
- Speech can go on from speech that is there, text and frames, and a voice can be the mean of several.
- Speech is only pressed to end when it is three times as long as the text would take.
