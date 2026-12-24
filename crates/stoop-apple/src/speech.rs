//! The voice and the ears that macOS has itself. They need nothing to be
//! downloaded, so they are there when nothing else is. The voice is a plain
//! one: it takes no manner.

use std::ptr::NonNull;
use std::sync::{Mutex, PoisonError, mpsc};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use block2::RcBlock;
use futures::StreamExt;
use futures::stream::BoxStream;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::{AnyThread, DefinedClass, define_class, msg_send};
use objc2_avf_audio::{
    AVAudioBuffer, AVAudioCommonFormat, AVAudioFormat, AVAudioPCMBuffer, AVSpeechBoundary, AVSpeechSynthesisVoice, AVSpeechSynthesizer,
    AVSpeechSynthesizerDelegate, AVSpeechUtterance,
};
use objc2_foundation::{NSArray, NSBundle, NSError, NSObject, NSObjectProtocol, NSString};
use objc2_speech::{
    SFSpeechAudioBufferRecognitionRequest, SFSpeechRecognitionResult, SFSpeechRecognizer, SFSpeechRecognizerAuthorizationStatus,
};
use stoop_core::model::{ModelError, ModelResult, Pcm, TextToSpeech, Transcribe, Voice};
use tokio::sync::{mpsc as channel, oneshot};
use tokio_util::sync::CancellationToken;

/// How long one sentence or one turn may take before it is given up.
const TOO_LONG: Duration = Duration::from_secs(30);
/// Looks this often whether the speech is still wanted.
const LOOK: Duration = Duration::from_millis(50);
/// Words of what was said before that the recogniser is given.
const HINTS: usize = 60;

/// The voice of macOS. Its sound comes by way of the main loop, so the
/// program must run one.
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemVoice;

/// The language of a text whose letters tell it; `None` for the rest, which
/// is read in the language of the Mac.
fn language(text: &str) -> Option<&'static str> {
    let any = |r: std::ops::RangeInclusive<char>| text.chars().any(|c| r.contains(&c));
    if any('\u{3040}'..='\u{30ff}') {
        Some("ja-JP")
    } else if any('\u{ac00}'..='\u{d7a3}') {
        Some("ko-KR")
    } else if any('\u{4e00}'..='\u{9fff}') {
        Some("zh-CN")
    } else if any('\u{0400}'..='\u{04ff}') {
        Some("ru-RU")
    } else {
        None
    }
}

/// The first channel of a buffer; empty at the end of the speech.
fn samples(buffer: &AVAudioBuffer) -> Option<Pcm> {
    let pcm = buffer.downcast_ref::<AVAudioPCMBuffer>()?;
    // SAFETY: `pcm` is valid for the length of the callback, and each channel
    // that its format has holds `frameLength` samples of that format.
    unsafe {
        let len = pcm.frameLength() as usize;
        let format = pcm.format();
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let sample_rate = format.sampleRate() as u32;
        let samples = match format.commonFormat() {
            AVAudioCommonFormat::PCMFormatFloat32 => {
                let channel = pcm.floatChannelData().as_ref()?;
                std::slice::from_raw_parts(channel.as_ptr(), len).to_vec()
            }
            AVAudioCommonFormat::PCMFormatInt16 => {
                let channel = pcm.int16ChannelData().as_ref()?;
                std::slice::from_raw_parts(channel.as_ptr(), len).iter().map(|&s| f32::from(s) / 32768.0).collect()
            }
            _ => return None,
        };
        Some(Pcm { sample_rate, samples })
    }
}

type Over = mpsc::Sender<ModelResult<()>>;

define_class!(
    // SAFETY: NSObject asks nothing of its subclasses, and this has no `Drop`.
    #[unsafe(super(NSObject))]
    #[ivars = Over]
    /// Is told when the speech is over.
    struct Listener;

    unsafe impl NSObjectProtocol for Listener {}

    unsafe impl AVSpeechSynthesizerDelegate for Listener {
        #[unsafe(method(speechSynthesizer:didFinishSpeechUtterance:))]
        fn finished(&self, _: &AVSpeechSynthesizer, _: &AVSpeechUtterance) {
            let _ = self.ivars().send(Ok(()));
        }
    }
);

impl Listener {
    fn new(over: Over) -> Retained<Self> {
        let this = Self::alloc().set_ivars(over);
        // SAFETY: `init` of NSObject.
        unsafe { msg_send![super(this), init] }
    }
}

/// Has a text spoken on a thread of its own, where the synthesiser lives.
fn say(text: &str, out: &channel::UnboundedSender<ModelResult<Pcm>>, cancel: &CancellationToken) {
    let (over, done) = mpsc::channel();
    let listener = Listener::new(over.clone());
    let sound = out.clone();
    let block = RcBlock::new(move |buffer: NonNull<AVAudioBuffer>| {
        // SAFETY: AVFAudio passes a valid buffer for the length of the call.
        match samples(unsafe { buffer.as_ref() }) {
            Some(p) if !p.samples.is_empty() => {
                let _ = sound.send(Ok(p));
            }
            // How some versions of macOS end it, and others not.
            Some(_) => {
                let _ = over.send(Ok(()));
            }
            None => {
                let _ = over.send(Err(ModelError::Protocol("the system voice speaks in an unknown format".into())));
            }
        }
    });
    // SAFETY: The synthesiser is made, used and dropped on this thread, and
    // it copies the block before the call returns. It does not retain the
    // listener, which is there until the end of this function.
    let synthesizer = unsafe {
        let synthesizer = AVSpeechSynthesizer::new();
        synthesizer.setDelegate(Some(ProtocolObject::from_ref(&*listener)));
        let utterance = AVSpeechUtterance::speechUtteranceWithString(&NSString::from_str(text));
        if let Some(l) = language(text) {
            utterance.setVoice(AVSpeechSynthesisVoice::voiceWithLanguage(Some(&NSString::from_str(l))).as_deref());
        }
        synthesizer.writeUtterance_toBufferCallback(&utterance, RcBlock::as_ptr(&block));
        synthesizer
    };
    let start = Instant::now();
    loop {
        match done.recv_timeout(LOOK) {
            Ok(Ok(())) => return,
            Ok(Err(e)) => {
                let _ = out.send(Err(e));
                return;
            }
            Err(_) if start.elapsed() > TOO_LONG => {
                let _ = out.send(Err(ModelError::Timeout));
                break;
            }
            Err(_) if cancel.is_cancelled() || out.is_closed() => break,
            Err(_) => {}
        }
    }
    // SAFETY: As above.
    unsafe { synthesizer.stopSpeakingAtBoundary(AVSpeechBoundary::Immediate) };
}

#[async_trait]
impl TextToSpeech for SystemVoice {
    async fn speak(&self, text: &str, _: &Voice, cancel: CancellationToken) -> ModelResult<BoxStream<'static, ModelResult<Pcm>>> {
        let (out, sound) = channel::unbounded_channel();
        let text = text.to_owned();
        std::thread::Builder::new()
            .name("system-voice".into())
            .spawn(move || say(&text, &out, &cancel))
            .map_err(|e| ModelError::Unreachable(e.to_string()))?;
        Ok(futures::stream::unfold(sound, |mut s| async move { Some((s.recv().await?, s)) }).boxed())
    }
}

/// The dictation of macOS, for the language of the Mac only. What is said
/// stays on the Mac.
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemEars;

/// Asks for the permission to recognise speech, once.
async fn allowed() -> ModelResult<()> {
    let refused = || ModelError::Unsupported("Speech Recognition is not allowed in System Settings > Privacy & Security".into());
    // macOS ends a program that asks without saying why.
    if NSBundle::mainBundle().objectForInfoDictionaryKey(&NSString::from_str("NSSpeechRecognitionUsageDescription")).is_none() {
        return Err(ModelError::Unsupported("only the Stoop app may use the dictation of macOS".into()));
    }
    // SAFETY: Has no preconditions.
    let status = unsafe { SFSpeechRecognizer::authorizationStatus() };
    if status != SFSpeechRecognizerAuthorizationStatus::NotDetermined {
        return if status == SFSpeechRecognizerAuthorizationStatus::Authorized { Ok(()) } else { Err(refused()) };
    }
    let (tell, told) = oneshot::channel();
    {
        let tell = Mutex::new(Some(tell));
        let block = RcBlock::new(move |s: SFSpeechRecognizerAuthorizationStatus| {
            if let Some(t) = tell.lock().unwrap_or_else(PoisonError::into_inner).take() {
                let _ = t.send(s == SFSpeechRecognizerAuthorizationStatus::Authorized);
            }
        });
        // SAFETY: The block is copied, and may be called on any thread.
        unsafe { SFSpeechRecognizer::requestAuthorization(&block) };
    }
    if told.await.unwrap_or(false) { Ok(()) } else { Err(refused()) }
}

fn request(samples: &[f32], before: &str) -> Option<Retained<SFSpeechAudioBufferRecognitionRequest>> {
    let len = u32::try_from(samples.len()).ok()?;
    // SAFETY: The buffer has one channel of `len` floats, which are written
    // before its length is set.
    unsafe {
        let format = AVAudioFormat::initStandardFormatWithSampleRate_channels(AVAudioFormat::alloc(), 16_000.0, 1)?;
        let buffer = AVAudioPCMBuffer::initWithPCMFormat_frameCapacity(AVAudioPCMBuffer::alloc(), &format, len)?;
        let channel = buffer.floatChannelData().as_ref()?;
        std::ptr::copy_nonoverlapping(samples.as_ptr(), channel.as_ptr(), samples.len());
        buffer.setFrameLength(len);
        let request = SFSpeechAudioBufferRecognitionRequest::new();
        request.setRequiresOnDeviceRecognition(true);
        request.setShouldReportPartialResults(false);
        request.setAddsPunctuation(true);
        let words: Vec<_> = before.split_whitespace().rev().take(HINTS).map(NSString::from_str).collect();
        request.setContextualStrings(&NSArray::from_retained_slice(&words));
        request.appendAudioPCMBuffer(&buffer);
        request.endAudio();
        Some(request)
    }
}

/// Begins to recognise. Nothing of it is held across an `await`.
fn begin(samples: &[f32], before: &str) -> ModelResult<oneshot::Receiver<ModelResult<String>>> {
    let (tell, told) = oneshot::channel();
    let tell = Mutex::new(Some(tell));
    let block = RcBlock::new(move |result: *mut SFSpeechRecognitionResult, error: *mut NSError| {
        // SAFETY: Speech passes null or an object that is valid for the call.
        let answer = unsafe {
            match (result.as_ref(), error.as_ref()) {
                (Some(r), _) if r.isFinal() => Ok(r.bestTranscription().formattedString().to_string()),
                // "No speech detected"
                (_, Some(e)) if e.code() == 1110 => Ok(String::new()),
                (_, Some(e)) => Err(ModelError::Protocol(e.localizedDescription().to_string())),
                _ => return,
            }
        };
        if let Some(t) = tell.lock().unwrap_or_else(PoisonError::into_inner).take() {
            let _ = t.send(answer);
        }
    });
    let request = request(samples, before).ok_or_else(|| ModelError::Protocol("no buffer for the speech".into()))?;
    // SAFETY: The recogniser retains the request and the block until it has
    // told the last of the results.
    unsafe {
        let recogniser = SFSpeechRecognizer::new();
        if !recogniser.supportsOnDeviceRecognition() {
            return Err(ModelError::Unsupported("macOS cannot recognise this language on this Mac".into()));
        }
        recogniser.recognitionTaskWithRequest_resultHandler(&request, &block);
    }
    Ok(told)
}

#[async_trait]
impl Transcribe for SystemEars {
    async fn transcribe(&self, samples: &[f32], before: &str) -> ModelResult<String> {
        allowed().await?;
        let told = begin(samples, before)?;
        match tokio::time::timeout(TOO_LONG, told).await {
            Ok(Ok(answer)) => answer,
            Ok(Err(_)) => Err(ModelError::Unreachable("the dictation of macOS stopped".into())),
            Err(_) => Err(ModelError::Timeout),
        }
    }
}

/// The languages of this Mac's user as macOS knows them, the first choice
/// first, such as `en-US`.
pub fn languages() -> Vec<String> {
    objc2_foundation::NSLocale::preferredLanguages().iter().map(|l| l.to_string()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letters_tell_the_language() {
        let told = ["明日の会議", "明天开会", "회의", "Встреча", "Bonjour"].map(language);
        assert_eq!(told, [Some("ja-JP"), Some("zh-CN"), Some("ko-KR"), Some("ru-RU"), None]);
    }
}
