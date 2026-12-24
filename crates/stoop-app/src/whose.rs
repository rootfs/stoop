//! Whose voice is it? The one who woke the assistant is who it listens to:
//! a television, or people talking to each other, are not. What is known of
//! their voice stays in memory, and is forgotten when it goes to sleep.

use std::sync::{Arc, Mutex, PoisonError};

use anyhow::{Context, Result};
pub use stoop_speech::Whose;
use stoop_speech::Strangers;
use stoop_speech::download::{SPEAKER_CAMPPLUS, ensure_model};
use stoop_speech::speaker::{SpeakerModel, Voice, Voices};

const RATE: f32 = 16_000.0;
/// Less speech than this does not tell one voice from another. It is taken for
/// the user's: "stop" has to work, whoever says it.
const LEAST: f32 = 0.8;
/// How much of the user has to be known before anyone is turned away.
const KNOWN: f32 = 1.5;
/// Seconds of their speech that count, so that it follows a voice that changes.
const MOST: f32 = 20.0;
/// How much closer than needed a turn must be to be learned from.
const SURE: f32 = 0.1;

/// How alike two voices have to be, by the seconds `known` of the user and
/// `said` now, and how alike the user's own turns `usually` are, which depends
/// on the microphone and the room. Chosen on public recordings of 30 English
/// and 18 Chinese speakers: with 8 s known and 1.5 s said, 2% of the user's
/// turns and 3% of strangers' are taken for the other's.
///
/// With a stranger `about`, it takes more. Someone turned away by mistake is
/// heard half a second later, when they have said more.
fn alike_enough(known: f32, said: f32, usually: Option<f32>, about: bool) -> f32 {
    let least: f32 = match (known, said) {
        (k, s) if k >= 8.0 && s >= 1.5 => usually.map_or(0.30, |u| (0.6 * u).max(0.30)),
        (k, s) if k >= 3.0 && s >= 1.5 => 0.25,
        // In a second there is little to go by: one in five strangers passes.
        (_, s) if s < 1.0 => usually.map_or(0.15, |u| (0.3 * u).max(0.15)),
        _ => 0.20,
    };
    if about { least + 0.08 } else { least }
}

/// What is known of the user's voice.
#[derive(Debug, Clone)]
struct User {
    voice: Voice,
    /// How many seconds of it that is.
    secs: f32,
    /// How alike their turns are.
    usually: Option<f32>,
}

pub struct Follower {
    voices: Arc<dyn Voices>,
    known: Mutex<Option<User>>,
}

impl std::fmt::Debug for Follower {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Follower").field("knows", &self.knows()).finish_non_exhaustive()
    }
}

impl Follower {
    pub fn new(voices: Arc<dyn Voices>) -> Self {
        Self { voices, known: Mutex::default() }
    }

    /// With the model that tells voices apart, fetched if it is not there.
    pub async fn load() -> Result<Self> {
        let path = ensure_model(&SPEAKER_CAMPPLUS, &crate::paths::model_cache()?).await.context("getting the voice model")?;
        let model = tokio::task::spawn_blocking(move || SpeakerModel::load(&path)).await?.context("loading the voice model")?;
        Ok(Self::new(Arc::new(model)))
    }

    fn knows(&self) -> f32 {
        self.known.lock().unwrap_or_else(PoisonError::into_inner).as_ref().map_or(0.0, |k| k.secs)
    }

    pub fn forget(&self) {
        *self.known.lock().unwrap_or_else(PoisonError::into_inner) = None;
    }

    /// Takes a few milliseconds. `about`: a stranger was heard not long ago.
    fn weigh(&self, speech: &[f32], about: bool) -> Whose {
        let said = speech.len() as f32 / RATE;
        let known = self.known.lock().unwrap_or_else(PoisonError::into_inner).clone();
        let Some(user) = known.filter(|k| k.secs >= KNOWN && said >= LEAST) else { return Whose::Unclear };
        let Some(v) = self.voices.voice(speech) else { return Whose::Unclear };
        let (like, needed) = (user.voice.like(&v), alike_enough(user.secs, said, user.usually, about));
        tracing::debug!(like, needed, known = user.secs, said, "voice");
        // In little speech, only what would do in more is proof.
        if like < needed {
            Whose::Stranger
        } else if like >= alike_enough(user.secs, said.max(1.5), user.usually, about) {
            Whose::User
        } else {
            Whose::Unclear
        }
    }

    /// The user said this. A turn that only just passes for theirs teaches
    /// nothing, or a stranger let in once would be let in for good.
    pub fn learn(&self, speech: &[f32]) {
        let said = speech.len() as f32 / RATE;
        let Some(v) = self.voices.voice(speech).filter(|_| said >= LEAST) else { return };
        let mut known = self.known.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(user) = known.as_mut() else {
            *known = Some(User { voice: v, secs: said, usually: None });
            return;
        };
        let like = user.voice.like(&v);
        if user.secs >= KNOWN && like < alike_enough(user.secs, said, user.usually, false) + SURE {
            return;
        }
        if user.secs >= KNOWN && said >= 1.5 {
            user.usually = Some(user.usually.map_or(like, |u| 0.7 * u + 0.3 * like));
        }
        if let Some(b) = Voice::blend([(&user.voice, user.secs.min(MOST - said).max(0.0)), (&v, said)]) {
            (user.voice, user.secs) = (b, (user.secs + said).min(MOST));
        }
    }

    /// Someone called it by name: from now on it listens to them.
    pub fn follow(&self, speech: &[f32]) {
        self.forget();
        self.learn(speech);
    }
}

impl Strangers for Follower {
    fn whose(&self, speech: &[f32], about: bool) -> Whose {
        self.weigh(speech, about)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The voice is written in the first two samples.
    struct Fake;
    impl Voices for Fake {
        fn voice(&self, x: &[f32]) -> Option<Voice> {
            Voice::of(vec![*x.first()?, *x.get(1)?])
        }
    }
    /// `secs` of a voice at `degrees`.
    fn says(degrees: f32, secs: f32) -> Vec<f32> {
        let mut x = vec![0.0; (secs * RATE) as usize];
        (x[0], x[1]) = (degrees.to_radians().cos(), degrees.to_radians().sin());
        x
    }
    fn follower() -> Follower {
        Follower::new(Arc::new(Fake))
    }

    #[test]
    fn it_listens_to_the_first_voice_and_not_to_others() {
        let l = follower();
        assert_eq!(l.whose(&says(0.0, 3.0), false), Whose::Unclear, "it knows nobody yet");
        l.learn(&says(0.0, 3.0));
        assert_eq!(l.whose(&says(20.0, 2.0), false), Whose::User);
        assert_eq!(l.whose(&says(90.0, 2.0), false), Whose::Stranger);
        l.forget();
        assert_eq!(l.whose(&says(90.0, 2.0), false), Whose::Unclear);
    }

    #[test]
    fn a_short_word_is_never_turned_away() {
        let l = follower();
        l.learn(&says(0.0, 10.0));
        assert_eq!(l.whose(&says(180.0, 0.6), false), Whose::Unclear, "\"stop\"");
    }

    #[test]
    fn a_second_that_is_only_somewhat_alike_proves_nothing() {
        let l = follower();
        l.learn(&says(0.0, 10.0));
        assert_eq!(l.whose(&says(75.0, 1.0), false), Whose::Unclear);
        assert_eq!(l.whose(&says(75.0, 2.0), false), Whose::Stranger);
        assert_eq!(l.whose(&says(20.0, 1.0), false), Whose::User);
    }

    #[test]
    fn a_word_or_two_is_too_little_to_turn_others_away() {
        let l = follower();
        l.learn(&says(0.0, 1.2));
        assert_eq!(l.whose(&says(90.0, 3.0), false), Whose::Unclear);
    }

    #[test]
    fn a_stranger_who_slips_in_does_not_take_over() {
        let l = follower();
        l.learn(&says(0.0, 10.0));
        // As close as it takes to pass, over and over.
        for _ in 0..50 {
            assert_eq!(l.whose(&says(71.0, 3.0), false), Whose::User);
            l.learn(&says(71.0, 3.0));
        }
        assert_eq!(l.whose(&says(90.0, 3.0), false), Whose::Stranger);
    }

    #[test]
    fn it_takes_more_while_a_stranger_is_about_and_from_a_voice_that_is_always_alike() {
        let l = follower();
        l.learn(&says(0.0, 10.0));
        assert_eq!((l.whose(&says(70.0, 2.0), false), l.whose(&says(70.0, 2.0), true)), (Whose::User, Whose::Stranger));
        for _ in 0..5 {
            l.learn(&says(5.0, 2.0));
        }
        assert_eq!(l.whose(&says(70.0, 2.0), false), Whose::Stranger);
    }

    #[test]
    fn who_calls_it_by_name_is_followed() {
        let l = follower();
        l.learn(&says(0.0, 10.0));
        l.follow(&says(90.0, 2.0));
        assert_eq!((l.whose(&says(90.0, 2.0), false), l.whose(&says(0.0, 2.0), false)), (Whose::User, Whose::Stranger));
    }
}
