//! The voice loop: capture → VAD → turn model → [`TurnManager`] → realtime
//! session → playback, all streaming and in memory (design §5, §6.3).
//!
//! One task owns the playback sink and the turn manager, so decisions happen
//! in order. Model calls that take time (turn model, interruption judge,
//! recogniser, TTS) run in their own tasks and report back as messages
//! tagged with the request they answer; stale answers are dropped.

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures::StreamExt;
use futures::stream::BoxStream;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use stoop_core::model::{
    ModelResult, Pcm, REALTIME_SAMPLE_RATE, RealtimeCommand, RealtimeEvent, RealtimeSession,
    ResponseStatus, SpeechToText, TextToSpeech, ToolCall, Transcript, TurnDetector,
};
use stoop_platform::{AudioFormat, AudioFrame, DuplexAudio, PlaybackSink};

use crate::SpeechError;
use crate::judge::{Interruption, InterruptionJudge};
use crate::resample::{StreamResampler, to_pcm16};
use crate::turn::{TurnAction, TurnConfig, TurnEvent, TurnManager, Whose};
use crate::vad::{VAD_FRAME_DURATION, VAD_SAMPLE_RATE, Vad, VadConfig, level_dbfs};
use crate::voice::{SentenceSplitter, VoiceRouter, strip_tags, tone};

/// Audio kept for the turn model and for late starts.
const RING: Duration = Duration::from_secs(10);
/// The turn model's context.
const TURN_WINDOW: Duration = Duration::from_secs(8);
/// Block size of the echo reference, in playback samples (20 ms at 24 kHz).
const ECHO_BLOCK: usize = 480;

#[derive(Debug, Clone)]
pub struct VoiceLoopConfig {
    pub vad: VadConfig,
    pub turn: TurnConfig,
    /// Audio sent before the detected start of speech, so onsets the VAD
    /// needed to see are not clipped.
    pub preroll: Duration,
    /// How far back playback can still be echoing in the microphone
    /// (calibrated echo delay plus device latency).
    pub echo_window: Duration,
    /// Playback progress is polled this often when no audio arrives.
    pub tick: Duration,
}

impl Default for VoiceLoopConfig {
    fn default() -> Self {
        Self {
            vad: VadConfig::default(),
            turn: TurnConfig::default(),
            preroll: Duration::from_millis(240),
            echo_window: Duration::from_millis(200),
            tick: Duration::from_millis(20),
        }
    }
}

/// Where the assistant's voice comes from.
#[derive(Clone)]
#[allow(clippy::large_enum_variant)] // built once per loop
pub enum SpeechOutput {
    /// Play the realtime model's own audio.
    Model,
    /// Speak the reply text with a separate TTS model, voice chosen by
    /// script. The session should be configured for text output.
    Tts {
        tts: Arc<dyn TextToSpeech>,
        router: VoiceRouter,
    },
}

impl std::fmt::Debug for SpeechOutput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SpeechOutput::Model => f.write_str("Model"),
            SpeechOutput::Tts { router, .. } => f
                .debug_struct("Tts")
                .field("default", &router.default)
                .finish(),
        }
    }
}

/// Tells the user from others by their voice, in 16 kHz speech. Called off the
/// audio path. `wary`: a stranger was heard not long ago.
pub trait Strangers: Send + Sync {
    fn whose(&self, speech: &[f32], wary: bool) -> Whose;
}

/// Requests from the application while the loop runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VoiceControl {
    /// Speak this text in the assistant's voice, outside any model reply
    /// (for example progress of a background task). Announcements wait until
    /// the user does not hold the floor and nothing else is being said, and
    /// the user can barge in on them like on a reply. Needs
    /// [`SpeechOutput::Tts`].
    Say(String),
    /// Ask the session for a reply without a user turn (after tool outputs
    /// were sent). It waits until the current reply has finished playing and
    /// the user does not hold the floor, and is dropped if the user ends a
    /// turn first, since that turn's reply sees the tool outputs too.
    Respond,
    /// Drop the announcements that have not started playing (for example
    /// when what they answer has been superseded). One already playing goes
    /// on; the user can barge in on it as usual. Also answers the latest
    /// [`VoiceEvent::UserAudio`], like [`VoiceControl::Keep`].
    Unsay,
    /// The application has taken the latest [`VoiceEvent::UserAudio`] into
    /// account and its announcements still stand. With user audio enabled,
    /// announcements wait after each user turn until the application
    /// answers it with this or [`VoiceControl::Unsay`]: what the user just
    /// said may have made them stale.
    Keep,
}

/// How often the turn so far is told while the user talks.
const SHOW_EVERY: Duration = Duration::from_millis(500);

/// What happened, for the application (UI, history, tools, telemetry).
#[derive(Debug, Clone)]
pub enum VoiceEvent {
    /// The user took the floor.
    UserSpeaking,
    /// The audio of the user turn that just ended (16 kHz mono, at most a
    /// minute), sent just before [`VoiceEvent::UserTurnEnded`] when enabled
    /// with [`VoiceLoop::with_user_audio`]. Announcements wait until the
    /// application answers it with [`VoiceControl::Keep`] or
    /// [`VoiceControl::Unsay`].
    UserAudio(Vec<f32>),
    /// The user paused: their turn so far, if they are asked for
    /// ([`VoiceLoop::with_user_audio`]). Whether they are done is not known
    /// yet, but if the next event of the turn is [`VoiceEvent::UserAudio`],
    /// they said nothing after this. Lets work on their words begin early.
    UserPaused(Vec<f32>),
    /// The user is still talking: their turn so far, about twice a second,
    /// if they are asked for. For captions; a pause or the end follows.
    UserSoFar(Vec<f32>),
    /// The user finished and a reply was requested. `reply` is cancelled if
    /// the user interrupts it, so work started for this turn can stop.
    UserTurnEnded {
        reply: CancellationToken,
    },
    /// What looked like a turn was too short, or a stranger's, and was
    /// dropped. `resumes`: it had cut off an announcement, which is said again
    /// from its beginning before the others that wait.
    UserAudioDiscarded { resumes: bool },
    /// A stranger said this, and has paused.
    Overheard(Vec<f32>),
    /// A turn-model answer, for calibration.
    EndOfTurnPrediction {
        probability: f32,
        latency: Duration,
    },
    /// Barge-in: the reply stopped after the user heard this much of it.
    /// `announcement` is set when what was cut off was a
    /// [`VoiceControl::Say`], which the session never knew about.
    Interrupted {
        audio_end_ms: u32,
        heard_text: String,
        announcement: bool,
        /// The sentence that was cut, to find out how far it had got.
        cut: Option<Cut>,
    },
    ReplyStarted,
    /// Reply text as the model generates it, ahead of the audio.
    ReplyText(String),
    /// Text whose audio has just started playing: a sentence in TTS mode,
    /// the text that came with the audio otherwise. Captions follow this.
    Speaking {
        text: String,
        announcement: bool,
    },
    /// A reply or announcement played to the end (not interrupted).
    ReplyFinished {
        announcement: bool,
    },
    /// A tool call of the reply; answer with [`RealtimeCommand::ToolOutput`].
    ToolCall(ToolCall),
    ReplyDone(ResponseStatus),
    Error(String),
}

/// Longest user turn kept for [`VoiceEvent::UserAudio`].
const USER_AUDIO_MAX: Duration = Duration::from_secs(60);

/// Answers from model tasks.
enum Msg {
    EndProbability {
        id: u64,
        result: ModelResult<f32>,
        took: Duration,
    },
    Verdict {
        id: u64,
        verdict: Interruption,
    },
    Weighed {
        id: u64,
        whose: Whose,
    },
    Transcript {
        generation: u64,
        result: ModelResult<Transcript>,
    },
    TtsAudio {
        generation: u64,
        text: Option<String>,
        pcm: Pcm,
    },
    TtsDone {
        generation: u64,
    },
}

/// The voice loop. Build it with its parts, then [`VoiceLoop::run`] it.
pub struct VoiceLoop {
    audio: Arc<dyn DuplexAudio>,
    session: RealtimeSession,
    detector: Arc<dyn TurnDetector>,
    judge: Option<(Arc<dyn InterruptionJudge>, Arc<dyn SpeechToText>)>,
    output: SpeechOutput,
    config: VoiceLoopConfig,
    vad: Option<Vad>,
    control_tx: mpsc::UnboundedSender<VoiceControl>,
    control: mpsc::UnboundedReceiver<VoiceControl>,
    user_audio: bool,
    strangers: Option<Arc<dyn Strangers>>,
}

impl std::fmt::Debug for VoiceLoop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VoiceLoop")
            .field("output", &self.output)
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl VoiceLoop {
    pub fn new(
        audio: Arc<dyn DuplexAudio>,
        session: RealtimeSession,
        detector: Arc<dyn TurnDetector>,
        output: SpeechOutput,
        config: VoiceLoopConfig,
    ) -> Self {
        let (control_tx, control) = mpsc::unbounded_channel();
        Self {
            audio,
            session,
            detector,
            judge: None,
            output,
            config,
            vad: None,
            control_tx,
            control,
            user_audio: false,
            strangers: None,
        }
    }

    /// Does not take strangers for the user.
    #[must_use]
    pub fn ignoring(mut self, strangers: Option<Arc<dyn Strangers>>) -> Self {
        self.strangers = strangers;
        self
    }

    /// Sends each user turn's audio as [`VoiceEvent::UserAudio`], for
    /// transcription.
    #[must_use]
    pub fn with_user_audio(mut self, on: bool) -> Self {
        self.user_audio = on;
        self
    }

    /// For announcements and deferred replies while the loop runs.
    pub fn control(&self) -> mpsc::UnboundedSender<VoiceControl> {
        self.control_tx.clone()
    }

    /// Lets a model decide whether speech over the assistant is a
    /// backchannel; `stt` transcribes that speech for it. Without a judge
    /// every confirmed barge-in interrupts.
    #[must_use]
    pub fn with_judge(
        mut self,
        judge: Arc<dyn InterruptionJudge>,
        stt: Arc<dyn SpeechToText>,
    ) -> Self {
        self.judge = Some((judge, stt));
        self
    }

    /// Uses this detector instead of the default `earshot` one.
    #[must_use]
    pub fn with_vad(mut self, vad: Vad) -> Self {
        self.vad = Some(vad);
        self
    }

    /// For tool outputs and images while the loop runs.
    pub fn commands(&self) -> mpsc::Sender<RealtimeCommand> {
        self.session.commands.clone()
    }

    /// Runs until `cancel` fires, the session closes or capture stops.
    pub async fn run(
        self,
        events: mpsc::UnboundedSender<VoiceEvent>,
        cancel: CancellationToken,
    ) -> Result<(), SpeechError> {
        let mut capture = self.audio.open_capture().await?;
        let sink = self
            .audio
            .open_playback(AudioFormat {
                sample_rate: REALTIME_SAMPLE_RATE,
                channels: 1,
            })
            .await?;
        let mut turn = self.config.turn.clone();
        turn.use_judge = self.judge.is_some();
        turn.weigh_voices = self.strangers.is_some();
        turn.playback_rate = REALTIME_SAMPLE_RATE;
        let (msg_tx, mut msgs) = mpsc::unbounded_channel();
        let (judge, stt) = self.judge.map_or((None, None), |(j, s)| (Some(j), Some(s)));
        let mut session_events = self.session.events;
        let mut control = self.control;
        drop(self.control_tx);
        let mut r = Runner {
            vad: self
                .vad
                .unwrap_or_else(|| Vad::new(self.config.vad.clone())),
            tm: TurnManager::new(turn),
            preroll: self.config.preroll,
            commands: self.session.commands,
            events,
            msg_tx,
            detector: self.detector,
            judge,
            strangers: self.strangers,
            stt,
            tts: match self.output {
                SpeechOutput::Model => None,
                SpeechOutput::Tts { tts, router } => Some(Tts::new(tts, router)),
            },
            sink,
            written: 0,
            played: 0,
            echo: Echo::new(self.config.echo_window),
            capture_rs: None,
            user_rs: StreamResampler::new(VAD_SAMPLE_RATE, REALTIME_SAMPLE_RATE)?,
            play_rs: None,
            ring: Ring::new(RING),
            forwarding: false,
            stt_tx: None,
            stt_generation: 0,
            stale: false,
            server_done: true,
            awaiting: false,
            current: None,
            cut_announcement: false,
            aloud: VecDeque::new(),
            cut: None,
            captions: VecDeque::new(),
            uncaptioned: String::new(),
            says: VecDeque::new(),
            saying: None,
            cut_off: None,
            reviewing: false,
            respond: false,
            held_turn: false,
            user_audio: self.user_audio.then(Vec::new),
            kept_from: Duration::ZERO,
            voiced: 0,
            told: 0,
            shown: 0,
            reply_cancel: cancel.child_token(),
            cancel: cancel.clone(),
        };
        r.played = r.sink.played_samples();
        r.written = r.played;
        let mut tick = tokio::time::interval(self.config.tick);
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let result = loop {
            tokio::select! {
                biased;
                () = cancel.cancelled() => break Ok(()),
                frame = capture.next() => match frame {
                    Some(frame) => r.on_capture(frame).await?,
                    None => break Err(SpeechError::Session("microphone capture ended".into())),
                },
                Some(msg) = msgs.recv() => r.on_msg(msg).await?,
                event = session_events.recv() => match event {
                    Some(event) => r.on_session(event).await?,
                    None => break Err(SpeechError::Session("realtime session closed".into())),
                },
                Some(c) = control.recv() => r.on_control(c),
                _ = tick.tick() => r.poll_played().await?,
            }
            r.settle().await?;
        };
        r.sink.flush_now();
        r.reply_cancel.cancel();
        result
    }
}

/// The last seconds of 16 kHz capture, addressed by stream time.
struct Ring {
    buf: VecDeque<f32>,
    /// Stream sample index of `buf[0]`.
    base: u64,
    cap: usize,
}

impl Ring {
    fn new(len: Duration) -> Self {
        let cap = samples_at(len, VAD_SAMPLE_RATE) as usize;
        Self {
            buf: VecDeque::with_capacity(cap),
            base: 0,
            cap,
        }
    }

    fn push(&mut self, x: &[f32]) {
        self.buf.extend(x);
        let over = self.buf.len().saturating_sub(self.cap);
        self.buf.drain(..over);
        self.base += over as u64;
    }

    fn since(&self, t: Duration) -> Vec<f32> {
        let i = samples_at(t, VAD_SAMPLE_RATE).saturating_sub(self.base) as usize;
        self.buf.range(i.min(self.buf.len())..).copied().collect()
    }

    fn last(&self, len: Duration) -> Vec<f32> {
        let n = (samples_at(len, VAD_SAMPLE_RATE) as usize).min(self.buf.len());
        self.buf.range(self.buf.len() - n..).copied().collect()
    }
}

fn samples_at(t: Duration, rate: u32) -> u64 {
    (t.as_micros() * u128::from(rate) / 1_000_000) as u64
}

/// Levels of recently queued playback, to predict echo at the microphone.
struct Echo {
    /// (start, end, dBFS) in absolute sink samples.
    blocks: VecDeque<(u64, u64, f32)>,
    window: u64,
}

impl Echo {
    fn new(window: Duration) -> Self {
        Self {
            blocks: VecDeque::new(),
            window: samples_at(window, REALTIME_SAMPLE_RATE).max(1),
        }
    }

    fn add(&mut self, start: u64, pcm: &[f32]) {
        let mut at = start;
        for block in pcm.chunks(ECHO_BLOCK) {
            let end = at + block.len() as u64;
            self.blocks.push_back((at, end, level_dbfs(block)));
            at = end;
        }
    }

    /// Loudest playback that can be echoing now, or `None` if nothing played
    /// recently.
    fn reference(&mut self, played: u64) -> Option<f32> {
        let from = played.saturating_sub(self.window);
        while self.blocks.front().is_some_and(|&(_, end, _)| end <= from) {
            self.blocks.pop_front();
        }
        self.blocks
            .iter()
            .take_while(|&&(start, _, _)| start < played)
            .map(|&(_, _, db)| db)
            .reduce(f32::max)
    }

    /// Forgets audio that was flushed before it played.
    fn flushed(&mut self, played: u64) {
        while self
            .blocks
            .back()
            .is_some_and(|&(start, _, _)| start >= played)
        {
            self.blocks.pop_back();
        }
    }
}

/// Sentence-by-sentence synthesis of the reply text.
struct Tts {
    tts: Arc<dyn TextToSpeech>,
    router: VoiceRouter,
    splitter: SentenceSplitter,
    sentences: Option<mpsc::UnboundedSender<String>>,
    generation: u64,
    cancel: CancellationToken,
}

impl Tts {
    fn new(tts: Arc<dyn TextToSpeech>, router: VoiceRouter) -> Self {
        Self {
            tts,
            router,
            splitter: SentenceSplitter::new(),
            sentences: None,
            generation: 0,
            cancel: CancellationToken::new(),
        }
    }

    fn begin(&mut self, msgs: &mpsc::UnboundedSender<Msg>, parent: &CancellationToken) {
        self.stop();
        self.generation += 1;
        self.cancel = parent.child_token();
        let (tx, mut rx) = mpsc::unbounded_channel::<String>();
        self.sentences = Some(tx);
        let (tts, mut router, generation, cancel, msgs) = (
            self.tts.clone(),
            self.router.clone(),
            self.generation,
            self.cancel.clone(),
            msgs.clone(),
        );
        router.begin_reply();
        tokio::spawn(async move {
            while let Some(sentence) = rx.recv().await {
                let mut voice = router.route(&sentence);
                let (sentence, spoken) = if voice.expressive_tags {
                    (sentence.clone(), sentence)
                } else {
                    let (tone, rest) = tone(&sentence);
                    voice.tone = tone.to_owned();
                    (rest.to_owned(), strip_tags(rest))
                };
                if spoken.trim().is_empty() {
                    continue;
                }
                let mut stream = match tts.speak(&spoken, &voice, cancel.clone()).await {
                    Ok(s) => s,
                    Err(e) => {
                        tracing::warn!(error = %e, "text-to-speech failed; skipping a sentence");
                        continue;
                    }
                };
                let mut text = Some(sentence);
                loop {
                    let next = tokio::select! {
                        () = cancel.cancelled() => return,
                        n = stream.next() => n,
                    };
                    match next {
                        None => break,
                        Some(Ok(pcm)) => {
                            let _ = msgs.send(Msg::TtsAudio {
                                generation,
                                text: text.take(),
                                pcm,
                            });
                        }
                        Some(Err(e)) => {
                            tracing::warn!(error = %e, "text-to-speech stream failed");
                            break;
                        }
                    }
                }
            }
            if !cancel.is_cancelled() {
                let _ = msgs.send(Msg::TtsDone { generation });
            }
        });
    }

    fn push_text(&mut self, text: &str) {
        for s in self.splitter.push(text) {
            if let Some(tx) = &self.sentences {
                let _ = tx.send(s);
            }
        }
    }

    /// The text is complete: speak the rest, then report done.
    fn finish_text(&mut self) {
        if let Some(rest) = self.splitter.finish()
            && let Some(tx) = &self.sentences
        {
            let _ = tx.send(rest);
        }
        self.sentences = None;
    }

    fn stop(&mut self) {
        self.cancel.cancel();
        self.sentences = None;
        self.splitter.clear();
        self.generation += 1;
    }
}

/// A sentence, and so much of its sound as was played, at 16 kHz.
#[derive(Debug, Clone, PartialEq)]
pub struct Cut {
    pub text: String,
    pub sound: Vec<f32>,
}

/// A sentence that is playing or about to.
struct Aloud {
    start: u64,
    text: String,
    sound: Vec<f32>,
}

struct Runner {
    vad: Vad,
    tm: TurnManager,
    preroll: Duration,
    commands: mpsc::Sender<RealtimeCommand>,
    events: mpsc::UnboundedSender<VoiceEvent>,
    msg_tx: mpsc::UnboundedSender<Msg>,
    detector: Arc<dyn TurnDetector>,
    judge: Option<Arc<dyn InterruptionJudge>>,
    strangers: Option<Arc<dyn Strangers>>,
    stt: Option<Arc<dyn SpeechToText>>,
    tts: Option<Tts>,
    sink: Box<dyn PlaybackSink>,
    /// Absolute sink position after everything queued.
    written: u64,
    played: u64,
    echo: Echo,
    capture_rs: Option<StreamResampler>,
    user_rs: StreamResampler,
    play_rs: Option<StreamResampler>,
    ring: Ring,
    /// The user's audio is being streamed to the session.
    forwarding: bool,
    stt_tx: Option<mpsc::UnboundedSender<Vec<f32>>>,
    stt_generation: u64,
    /// The session's current response was cancelled; drop its output until
    /// it reports done.
    stale: bool,
    /// The session has finished generating the current response.
    server_done: bool,
    /// A response was requested and has not started yet.
    awaiting: bool,
    /// What is being said: `Some(true)` for an announcement.
    current: Option<bool>,
    /// The last flush cut off an announcement.
    cut_announcement: bool,
    /// The sentences that were not played to the end.
    aloud: VecDeque<Aloud>,
    cut: Option<Cut>,
    /// Text waiting for its audio to start playing: (sink position, text).
    captions: VecDeque<(u64, String)>,
    /// Model-mode reply text not yet followed by audio.
    uncaptioned: String,
    says: VecDeque<String>,
    /// The announcement being said, and the one that whoever talks now cut off.
    saying: Option<String>,
    cut_off: Option<String>,
    /// A user turn was handed to the application, which has not yet said
    /// whether the announcements still stand.
    reviewing: bool,
    respond: bool,
    /// A user turn was committed while a cancelled response was still
    /// running; it is answered once that response is done.
    held_turn: bool,
    /// The current user turn's audio, when the application wants it.
    user_audio: Option<Vec<f32>>,
    /// The stream time it begins at.
    kept_from: Duration,
    /// How much of it there was when speech was last heard, and when it was
    /// last told of.
    voiced: usize,
    told: usize,
    /// Its length when it was last shown while they talked.
    shown: usize,
    reply_cancel: CancellationToken,
    cancel: CancellationToken,
}

impl Runner {
    fn emit(&self, e: VoiceEvent) {
        let _ = self.events.send(e);
    }

    async fn send(&mut self, c: RealtimeCommand) -> Result<(), SpeechError> {
        self.commands
            .send(c)
            .await
            .map_err(|_| SpeechError::Session("realtime session closed".into()))
    }

    async fn feed(&mut self, event: TurnEvent) -> Result<(), SpeechError> {
        let actions = self.tm.handle(self.vad.now(), event);
        for a in actions {
            self.execute(a).await?;
        }
        Ok(())
    }

    async fn on_capture(&mut self, frame: AudioFrame) -> Result<(), SpeechError> {
        if self.capture_rs.as_ref().map(StreamResampler::from_rate) != Some(frame.sample_rate) {
            self.capture_rs = Some(StreamResampler::new(frame.sample_rate, VAD_SAMPLE_RATE)?);
        }
        let mut x = Vec::with_capacity(frame.samples.len());
        if let Some(rs) = &mut self.capture_rs {
            rs.push(&frame.samples, &mut x);
        }
        self.ring.push(&x);
        if self.forwarding {
            self.send_user_audio(&x).await?;
            self.keep_user_audio(&x);
        }
        if let Some(tx) = &self.stt_tx {
            let _ = tx.send(x.clone());
        }
        self.poll_played().await?;
        let mut frames = Vec::new();
        self.vad.push(&x, &mut frames);
        if self.vad.in_speech()
            && let Some(kept) = &self.user_audio
        {
            self.voiced = kept.len();
            if self.forwarding && self.voiced >= self.shown + samples_at(SHOW_EVERY, VAD_SAMPLE_RATE) as usize {
                self.shown = self.voiced;
                self.emit(VoiceEvent::UserSoFar(kept.clone()));
            }
        }
        for vad in frames {
            let echo_ref_dbfs = self.echo.reference(self.played);
            let actions = self.tm.handle(
                vad.at + VAD_FRAME_DURATION,
                TurnEvent::Frame { vad, echo_ref_dbfs },
            );
            for a in actions {
                self.execute(a).await?;
            }
        }
        Ok(())
    }

    fn keep_user_audio(&mut self, x: &[f32]) {
        if let Some(kept) = &mut self.user_audio {
            let room = (samples_at(USER_AUDIO_MAX, VAD_SAMPLE_RATE) as usize).saturating_sub(kept.len());
            kept.extend_from_slice(&x[..x.len().min(room)]);
        }
    }

    /// Tells of the turn so far, unless nothing was said since last time.
    fn tell_pause(&mut self) {
        if self.voiced != self.told
            && let Some(kept) = &self.user_audio
        {
            self.told = self.voiced;
            self.emit(VoiceEvent::UserPaused(kept.clone()));
        }
    }

    fn on_control(&mut self, c: VoiceControl) {
        match c {
            VoiceControl::Say(text) if self.tts.is_some() => {
                if !text.trim().is_empty() {
                    self.says.push_back(text);
                }
            }
            VoiceControl::Say(_) => {
                tracing::warn!("announcements need a separate TTS voice; dropping one");
            }
            VoiceControl::Respond => self.respond = true,
            VoiceControl::Unsay => {
                self.says.clear();
                self.reviewing = false;
            }
            VoiceControl::Keep => self.reviewing = false,
        }
    }

    /// Bookkeeping after every event: captions whose audio started, the end
    /// of what was being said, and whatever was waiting for the floor.
    async fn settle(&mut self) -> Result<(), SpeechError> {
        while self.captions.front().is_some_and(|(at, _)| self.played > *at) {
            if let Some((_, text)) = self.captions.pop_front() {
                self.emit(VoiceEvent::Speaking {
                    text,
                    announcement: self.current == Some(true),
                });
            }
        }
        if let Some(announcement) = self.current
            && !self.tm.reply_active()
        {
            self.current = None;
            self.captions.clear();
            self.emit(VoiceEvent::ReplyFinished { announcement });
        }
        let free = !self.tm.user_has_floor()
            && !self.tm.reply_active()
            && !self.awaiting
            && self.server_done
            && !self.stale;
        if !free {
            return Ok(());
        }
        if std::mem::take(&mut self.respond) {
            self.awaiting = true;
            self.reply_cancel = self.cancel.child_token();
            return self.send(RealtimeCommand::Respond).await;
        }
        if !self.reviewing
            && let Some(text) = self.says.pop_front()
        {
            self.announce(text).await?;
        }
        Ok(())
    }

    async fn announce(&mut self, text: String) -> Result<(), SpeechError> {
        self.feed(TurnEvent::ReplyStarted).await?;
        if !self.tm.reply_active() {
            self.says.push_front(text);
            return Ok(());
        }
        self.reply_cancel = self.cancel.child_token();
        self.current = Some(true);
        if let Some(tts) = &mut self.tts {
            tts.begin(&self.msg_tx, &self.reply_cancel);
            tts.push_text(&text);
            tts.finish_text();
        }
        self.saying = Some(text);
        Ok(())
    }

    async fn send_user_audio(&mut self, x: &[f32]) -> Result<(), SpeechError> {
        let mut y = Vec::with_capacity(x.len() * 3 / 2 + 64);
        self.user_rs.push(x, &mut y);
        if y.is_empty() {
            return Ok(());
        }
        self.send(RealtimeCommand::Audio(to_pcm16(&y).into())).await
    }

    async fn poll_played(&mut self) -> Result<(), SpeechError> {
        let p = self.sink.played_samples();
        if p != self.played {
            self.played = p;
            self.feed(TurnEvent::Played(p)).await?;
        } else {
            self.feed(TurnEvent::Tick).await?;
        }
        Ok(())
    }

    async fn play(&mut self, pcm: Pcm, text: Option<String>) -> Result<(), SpeechError> {
        let y = if pcm.sample_rate == REALTIME_SAMPLE_RATE {
            pcm.samples
        } else {
            if self.play_rs.as_ref().map(StreamResampler::from_rate) != Some(pcm.sample_rate) {
                self.play_rs = Some(StreamResampler::new(pcm.sample_rate, REALTIME_SAMPLE_RATE)?);
            }
            let mut y = Vec::new();
            if let Some(rs) = &mut self.play_rs {
                rs.push(&pcm.samples, &mut y);
            }
            y
        };
        if let Some(t) = &text {
            self.feed(TurnEvent::ReplyText(t.clone())).await?;
        }
        let caption = match text {
            Some(t) if self.tts.is_some() => t,
            _ => std::mem::take(&mut self.uncaptioned),
        };
        if y.is_empty() {
            self.uncaptioned.insert_str(0, &caption);
            return Ok(());
        }
        if !caption.is_empty() {
            let played = self.played;
            self.aloud.retain(|a| a.start + a.sound.len() as u64 > played);
            self.aloud.push_back(Aloud { start: self.written, text: caption.clone(), sound: Vec::new() });
            self.captions.push_back((self.written, caption));
        }
        if let Some(a) = self.aloud.back_mut() {
            a.sound.extend_from_slice(&y);
        }
        self.sink.push(&y)?;
        let start = self.written;
        self.echo.add(start, &y);
        self.written += y.len() as u64;
        self.feed(TurnEvent::ReplyAudio {
            start,
            samples: y.len() as u64,
        })
        .await
    }

    async fn execute(&mut self, action: TurnAction) -> Result<(), SpeechError> {
        tracing::debug!(?action, "turn");
        match action {
            TurnAction::TrimUserAudio { to } => {
                if let Some(kept) = &mut self.user_audio {
                    kept.truncate(samples_at(to.saturating_sub(self.kept_from), VAD_SAMPLE_RATE) as usize);
                    self.voiced = kept.len();
                }
            }
            TurnAction::BeginUserAudio { from } => {
                self.user_rs.reset();
                self.kept_from = from.saturating_sub(self.preroll);
                let audio = self.ring.since(from.saturating_sub(self.preroll));
                self.forwarding = true;
                self.send_user_audio(&audio).await?;
                if let Some(kept) = &mut self.user_audio {
                    kept.clear();
                }
                self.told = 0;
                self.shown = 0;
                self.keep_user_audio(&audio);
                self.voiced = self.user_audio.as_ref().map_or(0, Vec::len);
                self.cut_announcement = false;
                self.emit(VoiceEvent::UserSpeaking);
            }
            TurnAction::EndUserTurn => {
                self.forwarding = false;
                self.cut_off = None;
                self.send(RealtimeCommand::Commit).await?;
                // The session refuses a new response until the cancelled one
                // reports done; the turn waits for it instead of being lost.
                if self.stale {
                    self.held_turn = true;
                } else {
                    self.send(RealtimeCommand::Respond).await?;
                }
                self.awaiting = true;
                // This reply sees any tool outputs a deferred one was for.
                self.respond = false;
                self.tell_pause();
                if let Some(kept) = &mut self.user_audio {
                    self.reviewing = true;
                    self.events.send(VoiceEvent::UserAudio(std::mem::take(kept))).ok();
                }
                self.reply_cancel = self.cancel.child_token();
                self.emit(VoiceEvent::UserTurnEnded {
                    reply: self.reply_cancel.clone(),
                });
            }
            TurnAction::DiscardUserAudio => {
                self.forwarding = false;
                self.send(RealtimeCommand::ClearAudio).await?;
                let cut = self.cut_off.take();
                self.emit(VoiceEvent::UserAudioDiscarded { resumes: cut.is_some() });
                if let Some(text) = cut {
                    self.says.push_front(text);
                }
            }
            TurnAction::PredictEndOfTurn { id } => {
                self.tell_pause();
                let window = self.ring.last(TURN_WINDOW);
                let (detector, tx) = (self.detector.clone(), self.msg_tx.clone());
                tokio::task::spawn_blocking(move || {
                    let t = Instant::now();
                    let result = detector.end_probability(&window);
                    let _ = tx.send(Msg::EndProbability {
                        id,
                        result,
                        took: t.elapsed(),
                    });
                });
            }
            TurnAction::Transcribe { from } => self.transcribe(from),
            TurnAction::StopTranscribing => self.stt_tx = None,
            TurnAction::JudgeInterruption { id, context } => {
                let Some(judge) = self.judge.clone() else {
                    return Box::pin(self.feed(TurnEvent::Verdict {
                        id,
                        verdict: Interruption::Interrupt,
                    }))
                    .await;
                };
                let (tx, cancel) = (self.msg_tx.clone(), self.reply_cancel.child_token());
                tokio::spawn(async move {
                    let verdict = judge.judge(&context, cancel).await.unwrap_or_else(|e| {
                        tracing::warn!(error = %e, "interruption judge failed; interrupting");
                        Interruption::Interrupt
                    });
                    let _ = tx.send(Msg::Verdict { id, verdict });
                });
            }
            TurnAction::Weigh { id, from, wary } => {
                let (strangers, speech, tx) = (self.strangers.clone(), self.ring.since(from), self.msg_tx.clone());
                tokio::task::spawn_blocking(move || {
                    let whose = strangers.map_or(Whose::Unclear, |s| s.whose(&speech, wary));
                    let _ = tx.send(Msg::Weighed { id, whose });
                });
            }
            TurnAction::Overheard { from } => self.emit(VoiceEvent::Overheard(self.ring.since(from))),
            TurnAction::FlushPlayback => self.flush(),
            TurnAction::CancelReply => {
                if !self.server_done && !self.cut_announcement {
                    self.send(RealtimeCommand::Cancel).await?;
                    self.stale = true;
                }
            }
            TurnAction::TruncateReply {
                audio_end_ms,
                heard_text,
            } => {
                let announcement = std::mem::take(&mut self.cut_announcement);
                if !announcement {
                    // In TTS mode the model's own audio was not played: the
                    // session cuts its reply at the text the user heard.
                    let heard = self.tts.is_some().then(|| heard_text.clone());
                    self.send(RealtimeCommand::Truncate {
                        audio_end_ms,
                        heard_text: heard,
                    })
                    .await?;
                }
                let cut = self.cut.take();
                self.emit(VoiceEvent::Interrupted {
                    audio_end_ms,
                    heard_text,
                    announcement,
                    cut,
                });
            }
        }
        Ok(())
    }

    /// The sentence that is playing now, as far as it was heard.
    fn cut(&mut self) -> Option<Cut> {
        let played = self.played;
        let a = std::mem::take(&mut self.aloud).into_iter().find(|a| (a.start..a.start + a.sound.len() as u64).contains(&played))?;
        let heard = usize::try_from(played - a.start).ok()?;
        let mut sound = Vec::new();
        StreamResampler::new(REALTIME_SAMPLE_RATE, 16_000).ok()?.push(&a.sound[..heard], &mut sound);
        Some(Cut { text: a.text, sound })
    }

    /// Stops whatever is playing at once.
    fn flush(&mut self) {
        self.sink.flush_now();
        self.played = self.sink.played_samples();
        self.written = self.played;
        self.cut = self.cut();
        self.echo.flushed(self.played);
        if let Some(rs) = &mut self.play_rs {
            rs.reset();
        }
        if let Some(tts) = &mut self.tts {
            tts.stop();
        }
        self.reply_cancel.cancel();
        self.cut_announcement = self.current.take() == Some(true);
        self.cut_off = self.saying.take().filter(|_| self.cut_announcement);
        self.captions.clear();
        self.uncaptioned.clear();
    }

    fn transcribe(&mut self, from: Duration) {
        let Some(stt) = self.stt.clone() else { return };
        self.stt_generation += 1;
        let generation = self.stt_generation;
        let (tx, rx) = mpsc::unbounded_channel::<Vec<f32>>();
        let _ = tx.send(self.ring.since(from));
        self.stt_tx = Some(tx);
        let audio: BoxStream<'static, Vec<f32>> =
            futures::stream::unfold(rx, |mut rx| async move { rx.recv().await.map(|x| (x, rx)) })
                .boxed();
        let (msgs, cancel) = (self.msg_tx.clone(), self.reply_cancel.child_token());
        tokio::spawn(async move {
            match stt.stream(audio, cancel).await {
                Ok(mut s) => {
                    while let Some(result) = s.next().await {
                        let _ = msgs.send(Msg::Transcript { generation, result });
                    }
                }
                Err(e) => {
                    let _ = msgs.send(Msg::Transcript {
                        generation,
                        result: Err(e),
                    });
                }
            }
        });
    }

    async fn on_msg(&mut self, msg: Msg) -> Result<(), SpeechError> {
        match msg {
            Msg::EndProbability { id, result, took } => match result {
                Ok(probability) => {
                    tracing::debug!(probability, ?took, "end of turn");
                    self.emit(VoiceEvent::EndOfTurnPrediction {
                        probability,
                        latency: took,
                    });
                    self.feed(TurnEvent::EndProbability { id, probability })
                        .await?;
                }
                Err(e) => {
                    tracing::warn!(error = %e, "turn model failed");
                    self.feed(TurnEvent::EndPredictionFailed { id }).await?;
                }
            },
            Msg::Verdict { id, verdict } => self.feed(TurnEvent::Verdict { id, verdict }).await?,
            Msg::Weighed { id, whose } => self.feed(TurnEvent::Weighed { id, whose }).await?,
            Msg::Transcript { generation, result } => {
                if generation != self.stt_generation {
                    return Ok(());
                }
                match result {
                    Ok(t) => {
                        self.feed(TurnEvent::Transcript {
                            text: t.text,
                            is_final: t.is_final,
                        })
                        .await?
                    }
                    Err(e) => tracing::warn!(error = %e, "speech recognition failed"),
                }
            }
            Msg::TtsAudio {
                generation,
                text,
                pcm,
            } => {
                if self
                    .tts
                    .as_ref()
                    .is_some_and(|t| t.generation == generation)
                    && self.tm.reply_active()
                {
                    self.play(pcm, text).await?;
                }
            }
            Msg::TtsDone { generation } => {
                if self
                    .tts
                    .as_ref()
                    .is_some_and(|t| t.generation == generation)
                {
                    self.feed(TurnEvent::ReplyDone).await?;
                }
            }
        }
        Ok(())
    }

    async fn on_session(&mut self, event: RealtimeEvent) -> Result<(), SpeechError> {
        match event {
            RealtimeEvent::ResponseStarted => {
                // A new response: whatever was cancelled has ended.
                self.stale = false;
                self.server_done = false;
                self.awaiting = false;
                if self.current == Some(true) {
                    // Only if a refused request let an announcement start
                    // early: the reply wins.
                    self.flush();
                    self.cut_announcement = false;
                    self.reply_cancel = self.cancel.child_token();
                }
                self.feed(TurnEvent::ReplyStarted).await?;
                if self.tm.reply_active() {
                    self.current = Some(false);
                    self.captions.clear();
                    self.uncaptioned.clear();
                    if let Some(tts) = &mut self.tts {
                        tts.begin(&self.msg_tx, &self.reply_cancel);
                    }
                    self.emit(VoiceEvent::ReplyStarted);
                }
            }
            RealtimeEvent::Text(t) if !self.stale && self.tm.reply_active() => {
                self.emit(VoiceEvent::ReplyText(t.clone()));
                match &mut self.tts {
                    Some(tts) => tts.push_text(&t),
                    None => {
                        self.uncaptioned.push_str(&t);
                        self.feed(TurnEvent::ReplyText(t)).await?
                    }
                }
            }
            RealtimeEvent::Audio(pcm)
                if !self.stale && self.tm.reply_active() && self.tts.is_none() =>
            {
                self.play(pcm, None).await?;
            }
            RealtimeEvent::ToolCall(call) if !self.stale => self.emit(VoiceEvent::ToolCall(call)),
            RealtimeEvent::ResponseDone { status, .. } => {
                self.server_done = true;
                self.awaiting = false;
                if std::mem::take(&mut self.stale) {
                    if std::mem::take(&mut self.held_turn) {
                        self.awaiting = true;
                        self.send(RealtimeCommand::Respond).await?;
                    }
                    return Ok(());
                }
                match &mut self.tts {
                    Some(tts) => tts.finish_text(),
                    None => self.feed(TurnEvent::ReplyDone).await?,
                }
                self.emit(VoiceEvent::ReplyDone(status));
            }
            RealtimeEvent::Error { code, message } => {
                // A refused request never starts a response.
                self.awaiting = false;
                self.emit(VoiceEvent::Error(format!("{code}: {message}")))
            }
            RealtimeEvent::Text(_)
            | RealtimeEvent::Audio(_)
            | RealtimeEvent::ToolCall(_)
            | RealtimeEvent::Committed
            | RealtimeEvent::Truncated => {}
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use std::sync::Mutex;
    use stoop_core::model::{ModelError, RealtimeCaps, RealtimeConfig};
    use stoop_platform::AudioDevice;

    use crate::vad::SpeechClassifier;

    #[derive(Debug, Default)]
    struct SinkState {
        pushed: u64,
        played: u64,
        flushes: u32,
    }

    struct FakeSink(Arc<Mutex<SinkState>>);

    impl PlaybackSink for FakeSink {
        fn push(&mut self, pcm: &[f32]) -> stoop_platform::Result<()> {
            self.0.lock().unwrap().pushed += pcm.len() as u64;
            Ok(())
        }
        fn flush_now(&mut self) {
            let mut s = self.0.lock().unwrap();
            s.flushes += 1;
            s.pushed = s.played;
        }
        fn played_samples(&self) -> u64 {
            self.0.lock().unwrap().played
        }
        fn queued_samples(&self) -> u64 {
            let s = self.0.lock().unwrap();
            s.pushed - s.played
        }
    }

    struct FakeAudio {
        capture: Mutex<Option<mpsc::UnboundedReceiver<AudioFrame>>>,
        sink: Arc<Mutex<SinkState>>,
    }

    #[async_trait]
    impl DuplexAudio for FakeAudio {
        fn devices(&self) -> stoop_platform::Result<Vec<AudioDevice>> {
            Ok(Vec::new())
        }
        async fn open_capture(&self) -> stoop_platform::Result<BoxStream<'static, AudioFrame>> {
            let rx = self.capture.lock().unwrap().take().unwrap();
            Ok(futures::stream::unfold(
                rx,
                |mut rx| async move { rx.recv().await.map(|f| (f, rx)) },
            )
            .boxed())
        }
        async fn open_playback(
            &self,
            format: AudioFormat,
        ) -> stoop_platform::Result<Box<dyn PlaybackSink>> {
            assert_eq!(
                format,
                AudioFormat {
                    sample_rate: REALTIME_SAMPLE_RATE,
                    channels: 1
                }
            );
            Ok(Box::new(FakeSink(self.sink.clone())))
        }
        fn device_changes(&self) -> BoxStream<'static, stoop_platform::DeviceChange> {
            futures::stream::empty().boxed()
        }
    }

    /// Speech is anything louder than `threshold` dBFS.
    struct Loudness(f32);

    impl SpeechClassifier for Loudness {
        fn predict(&mut self, frame: &[f32]) -> f32 {
            if level_dbfs(frame) > self.0 {
                0.95
            } else {
                0.02
            }
        }
        fn reset(&mut self) {}
    }

    struct Always(f32);

    impl TurnDetector for Always {
        fn end_probability(&self, window: &[f32]) -> ModelResult<f32> {
            if window.is_empty() {
                return Err(ModelError::Protocol("empty window".into()));
            }
            Ok(self.0)
        }
    }

    fn tone(secs: f32, amp: f32, rate: u32) -> Vec<f32> {
        let n = (secs * rate as f32) as usize;
        (0..n)
            .map(|i| amp * (std::f32::consts::TAU * 220.0 * i as f32 / rate as f32).sin())
            .collect()
    }

    struct Rig {
        mic: mpsc::UnboundedSender<AudioFrame>,
        sink: Arc<Mutex<SinkState>>,
        server_rx: mpsc::Receiver<RealtimeCommand>,
        server_tx: mpsc::Sender<RealtimeEvent>,
        events: mpsc::UnboundedReceiver<VoiceEvent>,
        control: mpsc::UnboundedSender<VoiceControl>,
        cancel: CancellationToken,
    }

    impl Rig {
        fn start() -> Self {
            Self::start_with(SpeechOutput::Model)
        }

        fn start_with(output: SpeechOutput) -> Self {
            Self::start_ignoring(output, None)
        }

        fn start_ignoring(output: SpeechOutput, strangers: Option<Arc<dyn Strangers>>) -> Self {
            let (mic, capture) = mpsc::unbounded_channel();
            let sink = Arc::new(Mutex::new(SinkState::default()));
            let audio = Arc::new(FakeAudio {
                capture: Mutex::new(Some(capture)),
                sink: sink.clone(),
            });
            let (commands, server_rx) = mpsc::channel(4096);
            let (server_tx, session_events) = mpsc::channel(64);
            let session = RealtimeSession {
                commands,
                events: session_events,
                caps: RealtimeCaps::default(),
                config: RealtimeConfig::default(),
            };
            let config = VoiceLoopConfig::default();
            let vad = Vad::with_classifier(config.vad.clone(), Box::new(Loudness(-45.0)));
            let voice = VoiceLoop::new(audio, session, Arc::new(Always(0.9)), output, config)
                .with_vad(vad)
                .with_user_audio(true)
                .ignoring(strangers);
            let control = voice.control();
            let (tx, events) = mpsc::unbounded_channel();
            let cancel = CancellationToken::new();
            tokio::spawn(voice.run(tx, cancel.clone()));
            Self {
                mic,
                sink,
                server_rx,
                server_tx,
                events,
                control,
                cancel,
            }
        }

        fn start_tts() -> Self {
            Self::start_with(Self::tts())
        }

        fn tts() -> SpeechOutput {
            let voice = stoop_core::model::Voice {
                model: "tts".into(),
                voice: None,
                language: "en".into(),
                expressive_tags: false, style: String::new(), tone: String::new(),
            };
            SpeechOutput::Tts {
                tts: Arc::new(ToneTts),
                router: VoiceRouter::new(voice),
            }
        }

        async fn wait_pushed(&self, n: u64) {
            for _ in 0..200 {
                if self.sink.lock().unwrap().pushed >= n {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            panic!("{n} samples never queued");
        }

        /// Plays everything queued.
        fn play_all(&self) {
            let mut s = self.sink.lock().unwrap();
            s.played = s.pushed;
        }

        async fn user_turn(&mut self) {
            self.say(&tone(0.2, 0.0, 48_000));
            self.say(&tone(0.5, 0.3, 48_000));
            self.say(&tone(0.4, 0.0, 48_000));
            self.wait_for(|e| matches!(e, VoiceEvent::UserTurnEnded { .. }))
                .await;
        }

        /// Sends capture at 48 kHz in 20 ms frames.
        fn say(&self, samples: &[f32]) {
            for chunk in samples.chunks(960) {
                self.mic
                    .send(AudioFrame {
                        sample_rate: 48_000,
                        samples: chunk.to_vec(),
                    })
                    .unwrap();
            }
        }

        async fn wait_for(&mut self, what: impl Fn(&VoiceEvent) -> bool) -> VoiceEvent {
            let deadline = tokio::time::sleep(Duration::from_secs(5));
            tokio::pin!(deadline);
            loop {
                tokio::select! {
                    () = &mut deadline => panic!("timed out"),
                    e = self.events.recv() => {
                        let e = e.expect("loop ended");
                        if what(&e) {
                            return e;
                        }
                    }
                }
            }
        }

        fn commands(&mut self) -> Vec<RealtimeCommand> {
            let mut out = Vec::new();
            while let Ok(c) = self.server_rx.try_recv() {
                out.push(c);
            }
            out
        }
    }

    #[tokio::test]
    async fn a_turn_is_streamed_committed_and_answered() {
        let mut rig = Rig::start();
        rig.say(&tone(0.3, 0.0, 48_000));
        rig.say(&tone(0.8, 0.3, 48_000));
        rig.say(&tone(0.6, 0.0, 48_000));
        rig.wait_for(|e| matches!(e, VoiceEvent::UserTurnEnded { .. }))
            .await;
        let cmds = rig.commands();
        let n = cmds.len();
        assert!(
            matches!(
                cmds[n - 2..],
                [RealtimeCommand::Commit, RealtimeCommand::Respond]
            ),
            "{cmds:?}"
        );
        let audio: usize = cmds
            .iter()
            .map(|c| match c {
                RealtimeCommand::Audio(a) => a.len(),
                _ => 0,
            })
            .sum();
        let secs = audio as f32 / REALTIME_SAMPLE_RATE as f32;
        // Speech plus preroll, and the pause audio streamed until the turn
        // model answered (all capture arrives at once here), never the
        // leading silence.
        assert!((1.0..1.7).contains(&secs), "{secs} s streamed");
        rig.cancel.cancel();
    }

    #[tokio::test]
    async fn barge_in_stops_playback_and_truncates_to_what_was_heard() {
        let mut rig = Rig::start();
        rig.say(&tone(0.2, 0.0, 48_000));
        rig.say(&tone(0.5, 0.3, 48_000));
        rig.say(&tone(0.4, 0.0, 48_000));
        rig.wait_for(|e| matches!(e, VoiceEvent::UserTurnEnded { .. }))
            .await;
        rig.commands();

        rig.server_tx
            .send(RealtimeEvent::ResponseStarted)
            .await
            .unwrap();
        rig.server_tx
            .send(RealtimeEvent::Text("Hello there. ".into()))
            .await
            .unwrap();
        let reply = Pcm {
            sample_rate: REALTIME_SAMPLE_RATE,
            samples: tone(2.0, 0.1, REALTIME_SAMPLE_RATE),
        };
        rig.server_tx
            .send(RealtimeEvent::Audio(reply))
            .await
            .unwrap();
        for _ in 0..200 {
            if rig.sink.lock().unwrap().pushed == 48_000 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        rig.sink.lock().unwrap().played = 24_000;

        // Echo of the reply (well below playback minus the echo loss) is
        // speech to the VAD but not an interruption.
        rig.say(&tone(0.5, 0.02, 48_000));
        rig.say(&tone(0.1, 0.0, 48_000));
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(rig.sink.lock().unwrap().flushes, 0);

        rig.say(&tone(0.3, 0.3, 48_000));
        let e = rig
            .wait_for(|e| matches!(e, VoiceEvent::Interrupted { .. }))
            .await;
        let VoiceEvent::Interrupted {
            audio_end_ms,
            heard_text,
            ..
        } = e
        else {
            unreachable!()
        };
        assert_eq!((audio_end_ms, heard_text.as_str()), (1000, "Hello"));
        assert_eq!(rig.sink.lock().unwrap().flushes, 1);
        let cmds = rig.commands();
        let cancel = cmds
            .iter()
            .position(|c| matches!(c, RealtimeCommand::Cancel))
            .expect("cancelled");
        let truncate = cmds
            .iter()
            .position(|c| {
                matches!(
                    c,
                    RealtimeCommand::Truncate {
                        audio_end_ms: 1000,
                        heard_text: None
                    }
                )
            })
            .unwrap();
        assert!(cancel < truncate);
        // The cancelled reply's late audio is not played, and its late tool
        // call and completion are not reported.
        let late = Pcm {
            sample_rate: REALTIME_SAMPLE_RATE,
            samples: tone(1.0, 0.1, REALTIME_SAMPLE_RATE),
        };
        rig.server_tx
            .send(RealtimeEvent::Audio(late))
            .await
            .unwrap();
        let call = stoop_core::model::ToolCall {
            id: "c1".into(),
            name: "click".into(),
            arguments: "{}".into(),
        };
        rig.server_tx
            .send(RealtimeEvent::ToolCall(call))
            .await
            .unwrap();
        rig.server_tx
            .send(RealtimeEvent::ResponseDone {
                status: ResponseStatus::Cancelled,
                usage: None,
            })
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(rig.sink.lock().unwrap().pushed, 24_000);
        while let Ok(e) = rig.events.try_recv() {
            assert!(
                !matches!(e, VoiceEvent::ToolCall(_) | VoiceEvent::ReplyDone(_)),
                "stale {e:?}"
            );
        }
        rig.cancel.cancel();
    }

    #[tokio::test]
    async fn a_turn_that_cuts_in_is_answered_once_the_cancelled_reply_is_done() {
        let mut rig = Rig::start();
        rig.user_turn().await;
        rig.server_tx
            .send(RealtimeEvent::ResponseStarted)
            .await
            .unwrap();
        rig.server_tx
            .send(RealtimeEvent::Text("I ".into()))
            .await
            .unwrap();
        let reply = Pcm {
            sample_rate: REALTIME_SAMPLE_RATE,
            samples: tone(2.0, 0.1, REALTIME_SAMPLE_RATE),
        };
        rig.server_tx
            .send(RealtimeEvent::Audio(reply))
            .await
            .unwrap();
        rig.wait_pushed(48_000).await;
        rig.sink.lock().unwrap().played = 24_000;
        rig.commands();

        // The rest of the request cuts in while the session still runs the
        // first reply.
        rig.user_turn().await;
        let cmds = rig.commands();
        assert!(cmds.iter().any(|c| matches!(c, RealtimeCommand::Cancel)), "{cmds:?}");
        assert!(cmds.iter().any(|c| matches!(c, RealtimeCommand::Commit)), "{cmds:?}");
        assert!(!cmds.iter().any(|c| matches!(c, RealtimeCommand::Respond)), "{cmds:?}");

        rig.server_tx
            .send(RealtimeEvent::ResponseDone {
                status: ResponseStatus::Cancelled,
                usage: None,
            })
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(100)).await;
        let cmds = rig.commands();
        assert!(matches!(cmds[..], [RealtimeCommand::Respond]), "{cmds:?}");
        rig.cancel.cancel();
    }

    /// Speaks every sentence as two seconds of tone.
    struct ToneTts;

    #[async_trait]
    impl TextToSpeech for ToneTts {
        async fn speak(
            &self,
            _text: &str,
            _voice: &stoop_core::model::Voice,
            _cancel: CancellationToken,
        ) -> ModelResult<BoxStream<'static, ModelResult<Pcm>>> {
            let pcm = Pcm {
                sample_rate: REALTIME_SAMPLE_RATE,
                samples: tone(2.0, 0.1, REALTIME_SAMPLE_RATE),
            };
            Ok(futures::stream::iter([Ok(pcm)]).boxed())
        }
    }

    #[tokio::test]
    async fn barge_in_with_separate_tts_truncates_by_the_heard_text() {
        let voice = stoop_core::model::Voice {
            model: "tts".into(),
            voice: None,
            language: "en".into(),
            expressive_tags: false, style: String::new(), tone: String::new(),
        };
        let mut rig = Rig::start_with(SpeechOutput::Tts {
            tts: Arc::new(ToneTts),
            router: VoiceRouter::new(voice),
        });
        rig.say(&tone(0.2, 0.0, 48_000));
        rig.say(&tone(0.5, 0.3, 48_000));
        rig.say(&tone(0.4, 0.0, 48_000));
        rig.wait_for(|e| matches!(e, VoiceEvent::UserTurnEnded { .. }))
            .await;
        rig.commands();

        rig.server_tx
            .send(RealtimeEvent::ResponseStarted)
            .await
            .unwrap();
        rig.server_tx
            .send(RealtimeEvent::Text("Hello there. How are you? ".into()))
            .await
            .unwrap();
        for _ in 0..200 {
            if rig.sink.lock().unwrap().pushed >= 48_000 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert!(
            rig.sink.lock().unwrap().pushed >= 48_000,
            "TTS audio queued"
        );
        rig.sink.lock().unwrap().played = 24_000;

        rig.say(&tone(0.3, 0.3, 48_000));
        let e = rig
            .wait_for(|e| matches!(e, VoiceEvent::Interrupted { .. }))
            .await;
        let VoiceEvent::Interrupted { heard_text, cut, .. } = e else {
            unreachable!()
        };
        assert!(heard_text.starts_with("Hello"), "{heard_text:?}");
        // One second of it was played, at whichever rate.
        let cut = cut.expect("nothing was cut");
        assert!(cut.text.starts_with("Hello") && cut.sound.len().abs_diff(16_000) < 800, "{:?} {}", cut.text, cut.sound.len());
        let cmds = rig.commands();
        let heard = cmds.iter().find_map(|c| match c {
            RealtimeCommand::Truncate {
                heard_text: Some(t),
                ..
            } => Some(t.clone()),
            _ => None,
        });
        assert_eq!(heard.as_deref(), Some(heard_text.as_str()), "{cmds:?}");
        rig.cancel.cancel();
    }

    #[test]
    fn echo_reference_tracks_what_is_playing() {
        let mut echo = Echo::new(Duration::from_millis(200));
        assert_eq!(echo.reference(0), None);
        let mut pcm = tone(1.0, 0.1, REALTIME_SAMPLE_RATE);
        pcm.extend(tone(1.0, 0.5, REALTIME_SAMPLE_RATE));
        echo.add(1000, &pcm);
        assert_eq!(echo.reference(1000), None, "nothing played yet");
        let quiet = echo.reference(1000 + 12_000).unwrap();
        assert!(
            (quiet - level_dbfs(&tone(1.0, 0.1, 24_000))).abs() < 0.5,
            "{quiet}"
        );
        // Just after the loud part starts, the loud part dominates…
        let loud = echo.reference(1000 + 24_000 + 960).unwrap();
        assert!(loud > quiet + 10.0);
        // …and after a flush, unplayed audio is forgotten.
        echo.flushed(1000 + 24_000);
        let after = echo.reference(1000 + 24_000 + 960).unwrap();
        assert!((after - quiet).abs() < 0.5);
        assert_eq!(
            echo.reference(1000 + 24_000 + 24_000),
            None,
            "silence once the window passes"
        );
    }

    #[test]
    fn ring_addresses_audio_by_stream_time() {
        let mut ring = Ring::new(Duration::from_millis(100));
        let x: Vec<f32> = (0..3200).map(|i| i as f32).collect();
        ring.push(&x);
        assert_eq!(ring.buf.len(), 1600);
        assert_eq!(ring.since(Duration::from_millis(150))[0], 2400.0);
        assert_eq!(ring.since(Duration::ZERO)[0], 1600.0, "older audio is gone");
        assert_eq!(ring.last(Duration::from_millis(10)), x[3040..].to_vec());
    }

    #[tokio::test]
    async fn an_announcement_is_captioned_as_it_plays_and_never_reaches_the_session() {
        let mut rig = Rig::start_tts();
        rig.control
            .send(VoiceControl::Say("Opening Keynote. 正在打开。".into()))
            .unwrap();
        rig.wait_pushed(48_000).await;
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert!(
            !matches!(rig.events.try_recv(), Ok(VoiceEvent::Speaking { .. })),
            "captioned before it played"
        );
        rig.sink.lock().unwrap().played = 1;
        let e = rig
            .wait_for(|e| matches!(e, VoiceEvent::Speaking { .. }))
            .await;
        assert!(
            matches!(&e, VoiceEvent::Speaking { text, announcement: true } if text == "Opening Keynote. "),
            "{e:?}"
        );
        rig.wait_pushed(96_000).await;
        rig.play_all();
        let e = rig
            .wait_for(|e| matches!(e, VoiceEvent::Speaking { .. }))
            .await;
        assert!(matches!(&e, VoiceEvent::Speaking { text, .. } if text == "正在打开。"), "{e:?}");
        rig.play_all();
        rig.wait_for(|e| matches!(e, VoiceEvent::ReplyFinished { announcement: true }))
            .await;
        assert!(
            rig.commands()
                .iter()
                .all(|c| matches!(c, RealtimeCommand::Audio(_))),
            "the session heard about an announcement"
        );
        rig.cancel.cancel();
    }

    #[tokio::test]
    async fn barging_in_on_an_announcement_does_not_truncate_the_conversation() {
        let mut rig = Rig::start_tts();
        rig.control
            .send(VoiceControl::Say("Step one is done. Now the next part.".into()))
            .unwrap();
        rig.say(&tone(0.2, 0.0, 48_000));
        rig.wait_pushed(48_000).await;
        rig.sink.lock().unwrap().played = 24_000;
        rig.say(&tone(0.5, 0.3, 48_000));
        let e = rig
            .wait_for(|e| matches!(e, VoiceEvent::Interrupted { .. }))
            .await;
        assert!(
            matches!(&e, VoiceEvent::Interrupted { heard_text, announcement: true, .. } if heard_text.starts_with("Step")),
            "{e:?}"
        );
        assert_eq!(rig.sink.lock().unwrap().flushes, 1);
        let cmds = rig.commands();
        assert!(
            !cmds.iter().any(|c| matches!(
                c,
                RealtimeCommand::Truncate { .. } | RealtimeCommand::Cancel
            )),
            "{cmds:?}"
        );
        rig.cancel.cancel();
    }

    struct Everyone;
    impl Strangers for Everyone {
        fn whose(&self, _: &[f32], _: bool) -> Whose {
            Whose::Stranger
        }
    }

    #[tokio::test]
    async fn what_a_stranger_cut_off_is_said_again_and_in_its_place() {
        let mut rig = Rig::start_ignoring(Rig::tts(), Some(Arc::new(Everyone)));
        for s in ["One is first.", "Two is second."] {
            rig.control.send(VoiceControl::Say(s.into())).unwrap();
        }
        rig.wait_pushed(12_000).await;
        rig.sink.lock().unwrap().played = 6_000;
        rig.say(&tone(1.6, 0.5, 48_000));
        rig.wait_for(|e| matches!(e, VoiceEvent::Interrupted { announcement: true, .. })).await;
        rig.wait_for(|e| matches!(e, VoiceEvent::UserAudioDiscarded { resumes: true })).await;
        rig.say(&tone(0.4, 0.0, 48_000));
        tokio::time::sleep(Duration::from_millis(200)).await;
        rig.play_all();
        rig.say(&tone(0.1, 0.0, 48_000));
        let e = rig.wait_for(|e| matches!(e, VoiceEvent::Speaking { .. })).await;
        assert!(matches!(&e, VoiceEvent::Speaking { text, .. } if text.starts_with("One")), "{e:?}");
        rig.cancel.cancel();
    }

    #[tokio::test]
    async fn the_turn_so_far_is_told_while_the_user_talks() {
        let mut rig = Rig::start_tts();
        rig.say(&tone(0.2, 0.0, 48_000));
        rig.say(&tone(1.6, 0.3, 48_000));
        rig.say(&tone(0.4, 0.0, 48_000));
        let mut lengths = Vec::new();
        let next = |e: &VoiceEvent| matches!(e, VoiceEvent::UserSoFar(_) | VoiceEvent::UserPaused(_));
        while let VoiceEvent::UserSoFar(x) = rig.wait_for(next).await {
            lengths.push(x.len());
        }
        assert!((2..=3).contains(&lengths.len()) && lengths.is_sorted(), "{lengths:?}");
        rig.cancel.cancel();
    }

    #[tokio::test]
    async fn a_pause_tells_the_turn_so_far_once_and_before_the_end() {
        let mut rig = Rig::start_tts();
        rig.say(&tone(0.2, 0.0, 48_000));
        rig.say(&tone(0.5, 0.3, 48_000));
        rig.say(&tone(0.4, 0.0, 48_000));
        let paused = rig.wait_for(|e| matches!(e, VoiceEvent::UserPaused(_) | VoiceEvent::UserAudio(_))).await;
        let VoiceEvent::UserPaused(so_far) = paused else { panic!("the end came before the pause") };
        let next = rig.wait_for(|e| matches!(e, VoiceEvent::UserPaused(_) | VoiceEvent::UserAudio(_))).await;
        let VoiceEvent::UserAudio(all) = next else { panic!("the same pause was told twice") };
        assert!(all.len() >= so_far.len() && all[..so_far.len()] == so_far[..]);
        rig.cancel.cancel();
    }

    #[tokio::test]
    async fn announcements_wait_for_the_user_and_the_reply() {
        let mut rig = Rig::start_tts();
        rig.say(&tone(0.2, 0.0, 48_000));
        rig.say(&tone(0.5, 0.3, 48_000));
        rig.say(&tone(0.4, 0.0, 48_000));
        let audio = rig
            .wait_for(|e| matches!(e, VoiceEvent::UserAudio(_)))
            .await;
        if let VoiceEvent::UserAudio(x) = &audio {
            // Preroll, the speech and the pause, at 16 kHz.
            assert!((10_000..=17_600).contains(&x.len()), "{}", x.len());
        }
        rig.control.send(VoiceControl::Keep).unwrap();
        rig.wait_for(|e| matches!(e, VoiceEvent::UserTurnEnded { .. }))
            .await;
        rig.server_tx
            .send(RealtimeEvent::ResponseStarted)
            .await
            .unwrap();
        rig.control
            .send(VoiceControl::Say("Progress.".into()))
            .unwrap();
        rig.server_tx
            .send(RealtimeEvent::Text("The answer. ".into()))
            .await
            .unwrap();
        rig.server_tx
            .send(RealtimeEvent::ResponseDone {
                status: ResponseStatus::Completed,
                usage: None,
            })
            .await
            .unwrap();
        rig.wait_pushed(48_000).await;
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert_eq!(rig.sink.lock().unwrap().pushed, 48_000, "spoke over the reply");
        rig.play_all();
        let e = rig
            .wait_for(|e| matches!(e, VoiceEvent::ReplyFinished { .. }))
            .await;
        assert!(matches!(e, VoiceEvent::ReplyFinished { announcement: false }));
        rig.wait_pushed(96_000).await;
        rig.play_all();
        rig.wait_for(|e| matches!(e, VoiceEvent::ReplyFinished { announcement: true }))
            .await;
        rig.cancel.cancel();
    }

    #[tokio::test]
    async fn announcements_wait_for_the_app_to_hear_the_user_out() {
        let mut rig = Rig::start_tts();
        rig.say(&tone(0.2, 0.0, 48_000));
        rig.say(&tone(0.5, 0.3, 48_000));
        rig.wait_for(|e| matches!(e, VoiceEvent::UserSpeaking)).await;
        // An answer to something earlier, queued while the user says more.
        rig.control.send(VoiceControl::Say("Stale.".into())).unwrap();
        rig.say(&tone(0.4, 0.0, 48_000));
        rig.wait_for(|e| matches!(e, VoiceEvent::UserAudio(_))).await;
        rig.server_tx
            .send(RealtimeEvent::ResponseStarted)
            .await
            .unwrap();
        rig.server_tx
            .send(RealtimeEvent::ResponseDone {
                status: ResponseStatus::Completed,
                usage: None,
            })
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert_eq!(rig.sink.lock().unwrap().pushed, 0, "not before the app has heard the turn");
        // What the user said made it stale.
        rig.control.send(VoiceControl::Unsay).unwrap();
        rig.control.send(VoiceControl::Say("Fresh.".into())).unwrap();
        rig.wait_pushed(48_000).await;
        rig.play_all();
        let e = rig
            .wait_for(|e| matches!(e, VoiceEvent::Speaking { .. }))
            .await;
        assert!(
            matches!(&e, VoiceEvent::Speaking { text, announcement: true } if text == "Fresh."),
            "{e:?}"
        );
        rig.wait_for(|e| matches!(e, VoiceEvent::ReplyFinished { announcement: true }))
            .await;
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert_eq!(rig.sink.lock().unwrap().pushed, 48_000);

        // Another turn; this time the announcement still stands.
        rig.control.send(VoiceControl::Say("Still true.".into())).unwrap();
        rig.wait_pushed(96_000).await;
        rig.play_all();
        rig.say(&tone(0.5, 0.3, 48_000));
        rig.wait_for(|e| matches!(e, VoiceEvent::UserSpeaking)).await;
        rig.control.send(VoiceControl::Say("Progress.".into())).unwrap();
        rig.say(&tone(0.4, 0.0, 48_000));
        rig.wait_for(|e| matches!(e, VoiceEvent::UserAudio(_))).await;
        rig.server_tx.send(RealtimeEvent::ResponseStarted).await.unwrap();
        rig.server_tx
            .send(RealtimeEvent::ResponseDone { status: ResponseStatus::Completed, usage: None })
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(60)).await;
        let before = rig.sink.lock().unwrap().pushed;
        rig.control.send(VoiceControl::Keep).unwrap();
        rig.wait_pushed(before + 48_000).await;
        rig.cancel.cancel();
    }

    #[tokio::test]
    async fn a_deferred_reply_waits_for_playback_and_yields_to_the_user() {
        let mut rig = Rig::start_tts();
        rig.user_turn().await;
        rig.server_tx
            .send(RealtimeEvent::ResponseStarted)
            .await
            .unwrap();
        rig.server_tx
            .send(RealtimeEvent::Text("Starting that. ".into()))
            .await
            .unwrap();
        rig.server_tx
            .send(RealtimeEvent::ResponseDone {
                status: ResponseStatus::Completed,
                usage: None,
            })
            .await
            .unwrap();
        rig.wait_pushed(48_000).await;
        rig.commands();
        rig.control.send(VoiceControl::Respond).unwrap();
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert!(rig.commands().is_empty(), "asked over the playing reply");
        rig.play_all();
        rig.wait_for(|e| matches!(e, VoiceEvent::ReplyFinished { .. }))
            .await;
        tokio::time::sleep(Duration::from_millis(60)).await;
        let cmds = rig.commands();
        assert!(matches!(cmds[..], [RealtimeCommand::Respond]), "{cmds:?}");

        // Once the user ends a turn, its reply covers the pending one.
        rig.server_tx
            .send(RealtimeEvent::ResponseStarted)
            .await
            .unwrap();
        rig.server_tx
            .send(RealtimeEvent::ResponseDone {
                status: ResponseStatus::Completed,
                usage: None,
            })
            .await
            .unwrap();
        rig.wait_for(|e| matches!(e, VoiceEvent::ReplyDone(_))).await;
        rig.say(&tone(0.2, 0.0, 48_000));
        rig.say(&tone(0.3, 0.3, 48_000));
        rig.wait_for(|e| matches!(e, VoiceEvent::UserSpeaking)).await;
        rig.control.send(VoiceControl::Respond).unwrap();
        tokio::time::sleep(Duration::from_millis(30)).await;
        rig.say(&tone(0.4, 0.0, 48_000));
        rig.wait_for(|e| matches!(e, VoiceEvent::UserTurnEnded { .. }))
            .await;
        rig.server_tx
            .send(RealtimeEvent::ResponseStarted)
            .await
            .unwrap();
        rig.server_tx
            .send(RealtimeEvent::Text("Sure. ".into()))
            .await
            .unwrap();
        rig.server_tx
            .send(RealtimeEvent::ResponseDone {
                status: ResponseStatus::Completed,
                usage: None,
            })
            .await
            .unwrap();
        rig.wait_pushed(96_000).await;
        rig.play_all();
        rig.wait_for(|e| matches!(e, VoiceEvent::ReplyFinished { .. }))
            .await;
        tokio::time::sleep(Duration::from_millis(60)).await;
        let cmds: Vec<_> = rig
            .commands()
            .into_iter()
            .filter(|c| !matches!(c, RealtimeCommand::Audio(_)))
            .collect();
        assert!(
            matches!(cmds[..], [RealtimeCommand::Commit, RealtimeCommand::Respond]),
            "{cmds:?}"
        );
        rig.cancel.cancel();
    }
}
