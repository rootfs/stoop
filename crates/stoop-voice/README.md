# stoop-voice

Speech recognition and lively, multilingual speech on Apple silicon, inside your own process. No server, no Python. It is
made for [Stoop](https://github.com/rootfs/stoop) and knows nothing of it.

```toml
[dependencies]
stoop-voice = { git = "https://github.com/rootfs/stoop" }
```

```rust,no_run
# #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
# async fn example() -> stoop_voice::Result<()> {
use futures::StreamExt;
use stoop_voice::{Engine, Manner};

let engine = Engine::load("models/Qwen3-ASR-1.7B-8bit", "models/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit").await?;

let manner = Manner { style: "Warm and calm.".into(), ..Manner::default() };
let mut speech = engine.say("Good morning! 早上好！", &manner);
while let Some(sound) = speech.next().await {
    let samples: Vec<f32> = sound?; // mono, 24 kHz; play it as it comes
}

let microphone = vec![0.0; 16_000]; // mono, 16 kHz
let heard = engine.hear(&microphone, "Names that may come up: Siobhan, Qwen").await?;
println!("{:?}: {}", heard.language, heard.text);
# Ok(())
# }
```

## What you get

- **Speech that is soon heard.** The first sound is there after about 50 ms, and speech is made about five times as fast as
  it plays.
- **Hearing while speaking.** It hears a short sentence in about 110 ms, and in about 135 ms while it is speaking. Drop the
  speech and it stops: the next sentence starts about 100 ms later.
- **A voice with a manner.** Nine voices, each of which takes directions in plain words: "cheerful", "like a patient
  teacher", "whispering".
- **Many languages.** It speaks Chinese, English, French, German, Italian, Japanese, Korean, Portuguese, Russian and Spanish,
  and hears these and more. It tells them itself, also when they are mixed. A word or two alone may sound like any language:
  name those that are spoken with `expect_languages`, and it tries them too.
- **Names it gets right.** Tell it what was said before, or which names may come up. In our test with rare names, errors in
  the letters went from 7 to 0.8 %; with the right names among 40 others, to 2.3 %.
- **Words while they are said.** Hear all that was said so far again and again while somebody speaks. Each time it reads its
  last answer and only writes what is new, so the last time, when they stop, takes half as long or less: 63 ms and not 130
  for read English, 180 and not 470 for long German sentences.
- **It knows when it is unsure.** Each word comes with how sure it was. Of rare names below 0.6, nearly two thirds were
  wrong; of plain English, less than one word in a hundred is that low.
- **One voice throughout.** A sentence can go on from the last one. The jump in pitch between two sentences is then half as
  large.
- **Nothing to look after.** No port, no second program to start or to update, and what is said never leaves the process.

Next to the same models on a good server for them, [oMLX](https://github.com/jundot/omlx), on the same M4 Max:

| | stoop-voice | oMLX |
|---|---|---|
| First sound, in the first piece each sends | about 50 ms (80 ms of sound) | about 65 ms (160 ms of sound) |
| Speech made, in pieces of 320 ms | 4.6–5.3 × as fast as it plays | 4.2–4.3 × |
| Sentences understood again word for word | 53 of 54 | 53 of 54 |
| Letters misheard: read English, read Chinese | 1.6 %, 8.4 % | 1.6 %, 8.4 % |
| Short sentences (commands) | 104 ms | 114 ms |

The table is for sound that is heard once, and for sentences on their own. So speed is not the reason to choose it over a server; being one with your program is. A server is the better choice if
several programs share the models, or if a failure on the GPU must not take your program down with it.

## How it works

```text
your program                      the "voice" thread, which has the models
------------                      ----------------------------------------
engine.hear(sound) ── job ──▶     1. all there is to hear     Qwen3-ASR ┐
             words ◀─────────                                           ├─ MLX ─ GPU
engine.say(text)   ── job ──▶     2. one piece of speech      Qwen3-TTS ┘
             sound ◀─────────     3. back to 1
```

**One thread.** MLX wants to be used from one. The engine is a handle that sends it jobs; clones share the models, and the
last one to go frees them. Hearing comes first: speech is made in pieces, and before each piece the thread looks for
something to hear. That is what makes it possible to cut in.

**Speaking.** The model reads the whole text and the directions, then writes frames of 80 ms, each of them 16 codes, and a
decoder turns codes into sound. The first piece is one frame, to be heard soon; then two, then four, which are made faster.
While the GPU works on one frame, the next is already being prepared, and the decoder keeps its place, so that no piece costs
more than the last.

Speech that goes on from the last sentence is given that sentence, its text and its frames, as if it had just said it. The
style must be the same: what was said weighs more than new directions. For a new tone, start afresh.

**Hearing.** The sound becomes a spectrogram, an encoder turns it into features, and a language model writes down the
language and the words. What you give as context goes before them, which is how it knows the names. A guess, the answer from
when less had been said, is read in one go, and the model tells for each word whether it would have written the same.

The models are [Qwen3-ASR 1.7B](https://huggingface.co/mlx-community/Qwen3-ASR-1.7B-8bit) and
[Qwen3-TTS 1.7B CustomVoice](https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit), 8-bit, both
Apache 2.0. The code that runs them comes from [OminiX-MLX](https://github.com/OminiX-ai/OminiX-MLX);
what was changed is told in [vendor](https://github.com/rootfs/stoop/tree/main/vendor).

## More of it

```rust,no_run
# #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
# async fn more(engine: stoop_voice::Engine, sound_so_far: Vec<f32>, played: usize) -> stoop_voice::Result<()> {
use stoop_voice::{Manner, split_at_heard};

// A voice between two others, that goes on in the tone of its last sentence.
let manner = Manner { voice: "vivian+ryan".into(), style: "Calm.".into(), goes_on: true, ..Manner::default() };
let text = "The meeting went well, and then the lights went out.";
let speech = engine.say(text, &manner);

// Turn to another tone in the middle: from the next pause after what was played.
let scared = Manner { style: "Frightened and tense.".into(), ..manner };
let (end, rest) = engine.say_rest(text, &sound_so_far, played, &scared).await?;

// Where was it cut off? Hear what was played of it.
let (said, unsaid) = split_at_heard(text, "The meeting went well and");
assert_eq!(said, "The meeting went well, and");

// Nobody talks: give back 6 GB. The next call has them again in half a second.
engine.rest();
# Ok(())
# }
```

A change of tone in the middle of a sentence may repeat a short word at the seam: 3 of 32 did in our test. No direction makes
it truly whisper.

## What to know

- It needs macOS 14 or later on Apple silicon and about 6 GB of memory; to build it, Xcode and `cmake`. On other systems it
  compiles to nothing.
- You bring the models: download the two folders above (5.5 GB). They are only read.
- MLX looks for its GPU kernels, `mlx.metallib` (130 MB), beside the program. Cargo puts the file into `target/release`; take
  it along with what you ship. In an app, put it into `Contents/Resources` and a link to it into `Contents/MacOS`. Without it,
  `Engine::load` says so.
- It does not listen to the microphone, play sound or tell speech from silence. Bring your own for that.
- It is not on crates.io, because the MLX bindings it uses are not.

Try it: `cargo run --release -p stoop-voice --example talk -- "Hello there." cheerful` says a text into `speech.wav` and tells
what it hears in it.
