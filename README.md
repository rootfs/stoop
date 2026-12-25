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

<p align="center"><b><a href="https://www.youtube.com/watch?v=MagUe_CCI-o">▶ Watch it work, on YouTube</a></b> (5 minutes): tasks from the OSWorld benchmark, in a virtual Mac, with both voices.</p>

> [!WARNING]
> **Stoop is a personal research project, not a product, and is not affiliated with or endorsed by any company.** It lets an
> AI model use your Mac. It can make mistakes that cannot be undone, send what is on your screen to GitHub Copilot, and use up
> your Copilot plan. It comes as is, with no warranty and no support, and you use it at your own risk.
> **[Read all of the risks](DISCLAIMER.md) before you install it.**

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

**1. Install it** with [Homebrew](https://brew.sh), which brings [Copilot CLI](https://github.com/github/copilot-cli) along:

```sh
brew install --cask rootfs/tap/stoop
```

Homebrew asks twice, whether you trust this source and whether to go on: press `y`.

<p align="center"><img src="assets/install/homebrew.webp" width="640" alt="Terminal: Homebrew asks whether to trust the source, installs Copilot CLI and then Stoop, and shows the risks and the next steps"></p>

If you have Copilot CLI from npm, Homebrew stops there: run `npm uninstall -g @github/copilot` first. Without Homebrew, get the `.dmg` from
[Releases](https://github.com/rootfs/stoop/releases), drag Stoop to Applications, and install Copilot CLI yourself.

**2. Sign in to Copilot:** run `copilot`, then `/login`. It needs a Copilot plan.

**3. Open Stoop.** Apple has not checked this app, so macOS stops its first start. If you trust it, press *Done*, go to System Settings →
Privacy & Security, scroll down to *Open Anyway*, and confirm with your password. If not, [build it yourself](#configure-and-build).

<p align="center"><img src="assets/install/blocked.webp" width="300" alt="macOS: “Stoop” Not Opened. Buttons: Done, Move to Trash"> <img src="assets/install/open-anyway.webp" width="440" alt="Privacy & Security: “Stoop” was blocked to protect your Mac, with the button Open Anyway"></p>

**4. Read the notice.** Until you accept it, Stoop downloads nothing, hears nothing and does nothing.

<p align="center"><img src="assets/install/notice.webp" width="420" alt="Stoop is a research project. Use it at your own risk. The whole notice, with the buttons Quit and I Understand and Accept"></p>

**5. Grant what it asks for, and press ⌥Space.** For a wake phrase, choose *Set Up “Hey Stoop”…* in its menu. The first start downloads the
models that hear and speak (5.5 GB); until they are there, Stoop makes do with the plain voice and the dictation of macOS.

To remove it: `brew uninstall --cask stoop`, or with `--zap` to delete its settings and models too.

## Private and safe

- **Audio never leaves the Mac**, unless you set up a voice server elsewhere. Copilot gets text, and pictures of the app
  being worked on when it needs them. When something is not where it should be, it gets the whole screen, without private
  apps, notifications and web pages behind the front one, and with the personal data found in it blacked out.
- **Ask about a picture**, such as a screenshot of your phone: `stoop ask --picture shot.png "When does it arrive?"`. The text in it is
  read on your Mac and the personal data found is blacked out before Copilot sees it. Names, dates and amounts stay readable.
- **Personal data is swapped for stand-ins** such as `[email-1]`, and put back only here. A model finds it and can miss some,
  so list apps and sites that must never be shown under `private`; mail, chat and password apps already are.
- **Risky actions are checked.** Sending can be stopped by a word; paying needs your finger.
- **A click is checked against what is really there.** Where an app does not describe its buttons, Stoop takes a picture of that spot
  itself, and the reviewing model sees it with the personal data found in it blacked out. If nobody can tell what is there, you get 3 s to stop it.

<p align="center"><img src="assets/asks.png" width="360" alt="About to send a message: say stop, or press the button"> <img src="assets/touch-id.png" width="360" alt="Paying a bill: confirm with Touch ID"></p>

Choose the level in the menu:

| | Full (default) | Quick | Off |
|---|---|---|---|
| Rules, planted instructions, personal data on its way out | ✓ | ✓ | |
| A second Copilot model reviews the action | ✓ | | |
| Sending waits 3 s; buying and security settings need Touch ID | ✓ | by rule only | |

At every level passwords are never typed, and touching the mouse or keyboard stops it. Copilot's other MCP servers run
outside this gate; each use is announced.

## From your iPhone

The app in [ios](ios) asks your Mac from your iPhone, by voice or by typing, also about a screenshot: *Ask Stoop* is in the share sheet and in
Shortcuts, so the Action button can take a screenshot and listen for your question. The Mac does the work. The app cannot tap in other iPhone apps;
Apple does not let any app do that.

1. Build it with Xcode, signed with your own Apple account: `brew install xcodegen && cd ios && xcodegen && open Stoop.xcodeproj`. With a free account,
   first change `STOOP_ID` and `STOOP_GROUP` in `ios/project.yml` to names of your own.
2. On the Mac, run `stoop phone`, and point the iPhone's camera at the code it shows.

- **The Mac listens only while `stoop phone` runs**, and only to phones you let in. The connection is encrypted, and the phone knows your Mac by its
  certificate. For use away from home, put both in a private network such as [Tailscale](https://tailscale.com); never open the port to the internet.
- **Risky actions wait for you to allow them** on the phone, with Face ID. Paying still needs Touch ID on the Mac. Stoop goes on while you use other apps, and
  sends a notification when it needs you; if you close it or the connection is lost, the work stops.
- What you say is turned into words on the iPhone, and the answers come in the voice of your Mac. Pictures go to your Mac, which hides the personal data it finds before Copilot sees them.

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
MIT or Apache 2.0. The licences of all that is built in are in the app, under *Risks and Licenses…* in its menu. No warranty and
no liability: see the [disclaimer](DISCLAIMER.md). A *stoop* is a falcon's dive.
