<p align="center"><img src="assets/icon.png" width="128" alt="Stoop: a diving falcon"></p>

<h1 align="center">Stoop</h1>

<p align="center"><b>Talk to your Mac, and GitHub Copilot does it.</b><br>
A native macOS voice assistant: full-duplex speech, computer use and MCP, with Copilot CLI as its brain.</p>

<p align="center">
<a href="https://github.com/rootfs/stoop/releases"><img alt="Release" src="https://img.shields.io/github/v/release/rootfs/stoop?include_prereleases"></a>
<a href="LICENSE"><img alt="License: Apache 2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
<img alt="macOS 14+, Apple silicon" src="https://img.shields.io/badge/macOS_14%2B-Apple_silicon-black">
</p>

<p align="center"><img src="assets/demo.webp" width="720" alt="The Stoop panel: it listens, looks at the screen, answers a question about tomorrow's calendar, and asks before it sends or pays"></p>

## Copilot is the brain, Stoop is the body

Stoop is inspired by [OpenAI's Skydive](https://openai.com/index/meet-skydive/), which lets you talk to your Mac and watch it
work. Skydive works the screen. Stoop works the screen *and* goes past it:

> **Tools first, screen when needed.** Where an app has MCP tools, one call does what would take many clicks. Where it has
> none, Stoop sees, clicks and types as you would. It mixes the two within one task, and you can reuse the MCP
> servers you already have.

Most desktop assistants build their own agent. Stoop does not: it hands every thought to
[Copilot CLI](https://github.com/github/copilot-cli), a complete agent harness, and puts all of its own work into what a
harness lacks: a voice, a face, and hands on your Mac.

<p align="center"><img src="assets/architecture.png" width="900" alt="Architecture. Stoop, on your Mac, is interaction and native UI: voice, panel, a gate for private data and risky actions, and hands on your apps. GitHub Copilot CLI is brain and control: the agent loop with models, sessions, MCP servers and tools, and your account. Words go to Copilot over ACP; tool calls come back over MCP."></p>

| | Copilot CLI | Stoop |
|---|---|---|
| **Role** | Thinks and decides | Listens, speaks, shows, acts |
| **Owns** | Models, agent loop, sessions, MCP servers, sign-in | Audio, turn-taking, panel, screen, keyboard and mouse, safety |
| **Gets better when** | Copilot ships a new model or tool | Talking to a Mac feels more natural |

No agent framework, no API keys, no second subscription: two open protocols,
[ACP](https://agentclientprotocol.com) and [MCP](https://modelcontextprotocol.io), join the halves.

## What it does

- **Talks like a person.** It listens while it speaks and works. Cut in, correct it, or add to a request half-way. It knows
  which word you cut it off at, keeps its tone from one sentence to the next, and asks when it is not sure of a name.
- **Listens to you.** It follows the voice that spoke first, not the television. Whoever says its name takes over.
- **Does several things at once.** Hands jobs to helpers, who use every tool that needs no screen while you go on talking, and tells you when they are done. What needs your approval comes back to you.
- **Mixes tools and screen.** Calls an app's MCP tools when it has them; otherwise reads the screen, clicks and types.
- **Finishes the job.** When a step fails it looks at the screen, answers what is in the way, tries another way, or asks.
- **Sleeps quietly.** Asleep, the microphone is closed and nothing runs; macOS itself listens for the phrase.
- **Speaks your language**, or several in one sentence, in a voice whose manner you choose in plain words.
- **Hears and speaks by itself.** The speech models run inside the app, on your Mac: no server, no key, no other app.
- **Works with the lid closed**, through web pages, MCP servers and app tools.

## Install

Apple silicon, macOS 14 or later, about 6 GB of free memory for speech.

1. Get the `.dmg` from [Releases](https://github.com/rootfs/stoop/releases) and drag Stoop to Applications.
2. Install [Copilot CLI](https://github.com/github/copilot-cli), run `copilot`, and sign in with `/login`.
3. Open Stoop, grant what it asks for, and press **⌥Space**. For a wake phrase, choose *Set Up “Hey Stoop”…* in its menu.

There is nothing else to install. The first start downloads the models that hear and speak (5.5 GB); until they are there,
Stoop makes do with the plain voice and the dictation of macOS.

If macOS cannot check the app, allow it once under System Settings → Privacy & Security → Open Anyway.

## Private and safe

- **Audio never leaves the Mac**, unless you set up a voice server elsewhere. Copilot gets text, and pictures of the app
  being worked on when it needs them. When something is not where it should be, it gets the whole screen, without private
  apps, notifications and web pages behind the front one, and with the personal data found in it blacked out.
- **Personal data is swapped for stand-ins** such as `[email-1]`, and put back only here. A model finds it and can miss some,
  so list apps and sites that must never be shown under `private`; mail, chat and password apps already are.
- **Risky actions are checked.** Sending can be stopped by a word; paying needs your finger.

<p align="center"><img src="assets/asks.png" width="360" alt="About to send a message: say stop, or press the button"> <img src="assets/touch-id.png" width="360" alt="Paying a bill: confirm with Touch ID"></p>

Choose the level in the menu:

| | Full (default) | Quick | Off |
|---|---|---|---|
| Rules, planted instructions, personal data on its way out | ✓ | ✓ | |
| A second Copilot model reviews the action | ✓ | | |
| Sending waits 3 s; buying and security settings need Touch ID | ✓ | by rule only | |

At every level passwords are never typed, and touching the mouse or keyboard stops it. Copilot's other MCP servers run
outside this gate; each use is announced.

## Configure and build

Settings are in `~/Library/Application Support/Stoop/config.toml`: model, voice, privacy, safety. See
[config.example.toml](config.example.toml). MCP servers you added with `copilot mcp add`, and
Copilot's own `web` and `task` (sub-agent) tools, work once named under `tools`.

```sh
scripts/macos-app.sh       # build, sign and install the app and the stoop command
cargo test                 # needs no models
```

Building needs Xcode and `cmake`, for [MLX](https://github.com/ml-explore/mlx).

Stoop hears and speaks with the first of these that works; the setting `speech` changes the order:

1. **Its own engine**, Qwen3-ASR and Qwen3-TTS in Rust: [a crate of its own](crates/stoop-voice), for other projects too.
2. **A voice server** with OpenAI's API, on this Mac or elsewhere, if you set one up under `server`.
3. **macOS**, with its plain voice and its dictation.

## License

[Apache 2.0](LICENSE); the crates under [vendor](vendor) are from [OminiX-MLX](https://github.com/OminiX-ai/OminiX-MLX),
MIT or Apache 2.0. Stoop is an independent project, not affiliated with GitHub, OpenAI or Apple. A *stoop* is a falcon's dive.
