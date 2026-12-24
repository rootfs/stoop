# qwen3-asr-mlx

This is a part of `qwen3-asr-mlx` of [OminiX-MLX](https://github.com/OminiX-ai/OminiX-MLX) at
`3c22ec5c4f1d2d48521c6ebaf9f20794e4d062ce`, by its authors, under MIT or Apache 2.0. What Stoop does not use was left
out. What is different, each checked against the original in [mlx-audio](https://github.com/Blaizzy/mlx-audio):

- Words are split as by the tokenizer of Qwen2. Before, the line breaks of the prompt were lost and some words got other
  tokens, and most speech was heard as nothing.
- The ends of the sound are mirrored before it is cut into frames, as Whisper's features are made.
- What was said before can be given, for names. The language is told from the sound, and comes apart from the words.
- What was written of the same speech before can be given as a guess, which is read in one go. How sure the model was comes
  with each word.
- Nothing is written into the folder of the model.
- Nothing is printed, and a model that is not whole is refused.
