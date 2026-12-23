//! BIOES label space and constrained Viterbi decoding for token classifiers.
//!
//! A port of the span decoder published with OpenAI Privacy Filter
//! (`opf/_core/decoding.py` and `opf/_core/spans.py`, Apache-2.0): per-token
//! log-probabilities are decoded into a label path that only uses legal BIOES
//! transitions, scored with start, transition and end terms plus the six
//! calibrated transition biases, then the path is cut into spans.

use std::collections::BTreeMap;

use stoop_core::safety::gate::{GuardError, GuardResult};

/// Score of an impossible transition, as in the reference decoder.
const NEG_INF: f32 = -1e9;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Tag {
    O,
    B,
    I,
    E,
    S,
}

/// The token label space: label id -> (boundary tag, span category).
#[derive(Debug, Clone)]
pub(crate) struct LabelSet {
    labels: Vec<(Tag, Option<usize>)>,
    categories: Vec<String>,
}

impl LabelSet {
    /// Builds the label set from a model's `id2label`. Ids must be exactly
    /// `0..n` with one background label `O`; every other label is
    /// `B-`, `I-`, `E-` or `S-` followed by a category name.
    pub(crate) fn from_id2label(id2label: &BTreeMap<usize, String>) -> GuardResult<Self> {
        let mut labels = Vec::with_capacity(id2label.len());
        let mut categories: Vec<String> = Vec::new();
        let mut background = 0;
        for (expected, (id, name)) in id2label.iter().enumerate() {
            if *id != expected {
                return Err(GuardError(format!(
                    "label ids are not contiguous at {expected}"
                )));
            }
            if name == "O" {
                background += 1;
                labels.push((Tag::O, None));
                continue;
            }
            let (tag, cat) = name
                .split_once('-')
                .ok_or_else(|| GuardError(format!("label {name:?} is not BIOES")))?;
            let tag = match tag {
                "B" => Tag::B,
                "I" => Tag::I,
                "E" => Tag::E,
                "S" => Tag::S,
                _ => return Err(GuardError(format!("label {name:?} is not BIOES"))),
            };
            if cat.is_empty() {
                return Err(GuardError(format!("label {name:?} has no category")));
            }
            let idx = match categories.iter().position(|c| c == cat) {
                Some(i) => i,
                None => {
                    categories.push(cat.to_owned());
                    categories.len() - 1
                }
            };
            labels.push((tag, Some(idx)));
        }
        if background != 1 {
            return Err(GuardError(
                "label set must contain exactly one background label \"O\"".into(),
            ));
        }
        Ok(Self { labels, categories })
    }

    pub(crate) fn len(&self) -> usize {
        self.labels.len()
    }

    pub(crate) fn categories(&self) -> &[String] {
        &self.categories
    }

    /// Label ids belonging to `category`, for summing its probability mass.
    pub(crate) fn ids_of(&self, category: usize) -> impl Iterator<Item = usize> + '_ {
        self.labels
            .iter()
            .enumerate()
            .filter(move |(_, l)| l.1 == Some(category))
            .map(|(i, _)| i)
    }
}

/// Transition biases of one Viterbi operating point.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Biases {
    pub background_stay: f32,
    pub background_to_start: f32,
    pub inside_to_continue: f32,
    pub inside_to_end: f32,
    pub end_to_background: f32,
    pub end_to_start: f32,
}

impl Biases {
    /// Parses `viterbi_calibration.json`, strictly: exactly the documented
    /// keys, all numeric.
    pub(crate) fn from_calibration_json(json: &str) -> GuardResult<Self> {
        fn exact<'a>(
            v: &'a serde_json::Value,
            keys: &[&str],
            what: &str,
        ) -> GuardResult<&'a serde_json::Map<String, serde_json::Value>> {
            let obj = v
                .as_object()
                .ok_or_else(|| GuardError(format!("{what} must be an object")))?;
            if obj.len() != keys.len() || !keys.iter().all(|k| obj.contains_key(*k)) {
                return Err(GuardError(format!("{what} must contain exactly {keys:?}")));
            }
            Ok(obj)
        }
        let v: serde_json::Value = serde_json::from_str(json)
            .map_err(|e| GuardError(format!("viterbi calibration: {e}")))?;
        let ops = exact(&v, &["operating_points"], "calibration")?;
        let default = exact(&ops["operating_points"], &["default"], "operating_points")?;
        let biases = exact(&default["default"], &["biases"], "operating_points.default")?;
        const KEYS: [&str; 6] = [
            "transition_bias_background_stay",
            "transition_bias_background_to_start",
            "transition_bias_inside_to_continue",
            "transition_bias_inside_to_end",
            "transition_bias_end_to_background",
            "transition_bias_end_to_start",
        ];
        let b = exact(&biases["biases"], &KEYS, "biases")?;
        let num = |k: &str| -> GuardResult<f32> {
            b[k].as_f64()
                .filter(|x| x.is_finite())
                .map(|x| x as f32)
                .ok_or_else(|| GuardError(format!("bias {k} must be a finite number")))
        };
        Ok(Self {
            background_stay: num(KEYS[0])?,
            background_to_start: num(KEYS[1])?,
            inside_to_continue: num(KEYS[2])?,
            inside_to_end: num(KEYS[3])?,
            end_to_background: num(KEYS[4])?,
            end_to_start: num(KEYS[5])?,
        })
    }
}

/// Precomputed start, end and transition scores for a label set.
#[derive(Debug, Clone)]
pub(crate) struct Viterbi {
    n: usize,
    start: Vec<f32>,
    end: Vec<f32>,
    trans: Vec<f32>,
}

impl Viterbi {
    pub(crate) fn new(set: &LabelSet, b: &Biases) -> Self {
        let n = set.len();
        let mut start = vec![NEG_INF; n];
        let mut end = vec![NEG_INF; n];
        let mut trans = vec![NEG_INF; n * n];
        for (i, &(tag, cat)) in set.labels.iter().enumerate() {
            if matches!(tag, Tag::O | Tag::B | Tag::S) {
                start[i] = 0.0;
            }
            if matches!(tag, Tag::O | Tag::E | Tag::S) {
                end[i] = 0.0;
            }
            for (j, &(ntag, ncat)) in set.labels.iter().enumerate() {
                let opens = matches!(ntag, Tag::O | Tag::B | Tag::S);
                let bias = match tag {
                    Tag::O if opens => Some(if ntag == Tag::O {
                        b.background_stay
                    } else {
                        b.background_to_start
                    }),
                    Tag::E | Tag::S if opens => Some(if ntag == Tag::O {
                        b.end_to_background
                    } else {
                        b.end_to_start
                    }),
                    Tag::B | Tag::I if cat == ncat && ntag == Tag::I => Some(b.inside_to_continue),
                    Tag::B | Tag::I if cat == ncat && ntag == Tag::E => Some(b.inside_to_end),
                    _ => None,
                };
                if let Some(bias) = bias {
                    trans[i * n + j] = bias;
                }
            }
        }
        Self {
            n,
            start,
            end,
            trans,
        }
    }

    /// Decodes `[seq_len, n]` row-major log-probabilities into label ids.
    pub(crate) fn decode(&self, logprobs: &[f32]) -> GuardResult<Vec<usize>> {
        let n = self.n;
        if n == 0 || !logprobs.len().is_multiple_of(n) {
            return Err(GuardError(
                "log-probability matrix has the wrong shape".into(),
            ));
        }
        if logprobs.iter().any(|x| x.is_nan()) {
            return Err(GuardError("model produced NaN scores".into()));
        }
        let len = logprobs.len() / n;
        if len == 0 {
            return Ok(Vec::new());
        }
        let mut scores: Vec<f32> = (0..n).map(|j| logprobs[j] + self.start[j]).collect();
        let mut back = vec![0usize; (len - 1) * n];
        let mut next = vec![0f32; n];
        for t in 1..len {
            for j in 0..n {
                let (mut best, mut arg) = (f32::NEG_INFINITY, 0);
                for (i, s) in scores.iter().enumerate() {
                    let v = s + self.trans[i * n + j];
                    if v > best {
                        best = v;
                        arg = i;
                    }
                }
                next[j] = best + logprobs[t * n + j];
                back[(t - 1) * n + j] = arg;
            }
            std::mem::swap(&mut scores, &mut next);
        }
        let mut last = 0;
        let mut best = f32::NEG_INFINITY;
        for (j, s) in scores.iter().enumerate() {
            let v = s + self.end[j];
            if v > best {
                best = v;
                last = j;
            }
        }
        let mut path = vec![0usize; len];
        path[len - 1] = last;
        for t in (0..len - 1).rev() {
            last = back[t * n + last];
            path[t] = last;
        }
        Ok(path)
    }
}

/// Cuts a label path into `(category, first_token, end_token_exclusive)`.
pub(crate) fn spans(path: &[usize], set: &LabelSet) -> Vec<(usize, usize, usize)> {
    let mut out = Vec::new();
    let mut open: Option<(usize, usize)> = None;
    for (t, &id) in path.iter().enumerate() {
        let Some(&(tag, cat)) = set.labels.get(id) else {
            if let Some((c, s)) = open.take() {
                out.push((c, s, t));
            }
            continue;
        };
        match (tag, cat) {
            (Tag::O, _) | (_, None) => {
                if let Some((c, s)) = open.take() {
                    out.push((c, s, t));
                }
            }
            (Tag::S, Some(c)) => {
                if let Some((oc, s)) = open.take() {
                    out.push((oc, s, t));
                }
                out.push((c, t, t + 1));
            }
            (Tag::B, Some(c)) => {
                if let Some((oc, s)) = open.replace((c, t)) {
                    out.push((oc, s, t));
                }
            }
            (Tag::I, Some(c)) => {
                if open.is_none_or(|(oc, _)| oc != c)
                    && let Some((oc, s)) = open.replace((c, t))
                {
                    out.push((oc, s, t));
                }
            }
            (Tag::E, Some(c)) => match open.take() {
                Some((oc, s)) if oc == c => out.push((c, s, t + 1)),
                prev => {
                    if let Some((oc, s)) = prev {
                        out.push((oc, s, t));
                    }
                    out.push((c, t, t + 1));
                }
            },
        }
    }
    if let Some((c, s)) = open {
        out.push((c, s, path.len()));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `O`, then B/I/E/S for "email" and for "phone".
    fn set() -> LabelSet {
        let names = [
            "O", "B-email", "I-email", "E-email", "S-email", "B-phone", "I-phone", "E-phone",
            "S-phone",
        ];
        let m: BTreeMap<usize, String> = names
            .iter()
            .enumerate()
            .map(|(i, s)| (i, (*s).to_owned()))
            .collect();
        LabelSet::from_id2label(&m).unwrap()
    }

    fn rows(probs: &[&[(usize, f32)]], n: usize) -> Vec<f32> {
        let mut out = Vec::new();
        for row in probs {
            let mut r = vec![1e-4f32; n];
            for &(i, p) in *row {
                r[i] = p;
            }
            let z: f32 = r.iter().sum();
            out.extend(r.iter().map(|p| (p / z).ln()));
        }
        out
    }

    #[test]
    fn label_set_rejects_malformed_maps() {
        let m = |v: &[(usize, &str)]| {
            v.iter()
                .map(|(i, s)| (*i, (*s).to_owned()))
                .collect::<BTreeMap<_, _>>()
        };
        assert!(LabelSet::from_id2label(&m(&[(0, "O"), (2, "B-x")])).is_err());
        assert!(LabelSet::from_id2label(&m(&[(0, "B-x"), (1, "E-x")])).is_err());
        assert!(LabelSet::from_id2label(&m(&[(0, "O"), (1, "X-x")])).is_err());
        assert!(LabelSet::from_id2label(&m(&[(0, "O"), (1, "O")])).is_err());
        let s = set();
        assert_eq!(s.categories(), ["email", "phone"]);
        assert_eq!(s.ids_of(1).collect::<Vec<_>>(), [5, 6, 7, 8]);
    }

    #[test]
    fn viterbi_repairs_an_illegal_argmax_path() {
        // Per-token argmax would be O, I-email, I-email, O: an inside tag
        // without a begin. The constrained path must open and close the span.
        let s = set();
        let lp = rows(
            &[
                &[(0, 0.9)],
                &[(2, 0.5), (1, 0.4)],
                &[(2, 0.5), (3, 0.45)],
                &[(0, 0.9)],
            ],
            s.len(),
        );
        let path = Viterbi::new(&s, &Biases::default()).decode(&lp).unwrap();
        assert_eq!(path, [0, 1, 3, 0]);
        assert_eq!(spans(&path, &s), [(0, 1, 3)]);
    }

    #[test]
    fn viterbi_never_mixes_categories_inside_a_span() {
        let s = set();
        // B-email then E-phone is illegal; the decoder must pick a legal pair.
        let lp = rows(&[&[(1, 0.6), (5, 0.35)], &[(7, 0.6), (3, 0.35)]], s.len());
        let path = Viterbi::new(&s, &Biases::default()).decode(&lp).unwrap();
        let (a, b) = (s.labels[path[0]], s.labels[path[1]]);
        assert!(
            a.1 == b.1 || a.0 == Tag::O || b.0 == Tag::O || matches!(a.0, Tag::S | Tag::E),
            "{path:?}"
        );
    }

    #[test]
    fn background_bias_moves_the_operating_point() {
        let s = set();
        let lp = rows(&[&[(0, 0.5), (4, 0.45)]], s.len());
        let v = Viterbi::new(&s, &Biases::default());
        assert_eq!(v.decode(&lp).unwrap(), [0]);
        let recall = Biases {
            background_to_start: 1.0,
            ..Biases::default()
        };
        let lp2 = rows(&[&[(0, 0.9)], &[(0, 0.5), (4, 0.45)]], s.len());
        assert_eq!(Viterbi::new(&s, &recall).decode(&lp2).unwrap(), [0, 4]);
    }

    #[test]
    fn nan_scores_are_an_error_not_an_empty_result() {
        let s = set();
        let mut lp = rows(&[&[(0, 0.9)]], s.len());
        lp[3] = f32::NAN;
        assert!(Viterbi::new(&s, &Biases::default()).decode(&lp).is_err());
        assert!(
            Viterbi::new(&s, &Biases::default())
                .decode(&lp[..5])
                .is_err()
        );
    }

    #[test]
    fn spans_follow_the_reference_cutting_rules() {
        let s = set();
        assert_eq!(spans(&[4, 0, 8], &s), [(0, 0, 1), (1, 2, 3)]);
        // A trailing open span is closed at the end of the sequence.
        assert_eq!(spans(&[0, 5, 6], &s), [(1, 1, 3)]);
        // A stray end tag becomes a single-token span.
        assert_eq!(spans(&[0, 7, 0], &s), [(1, 1, 2)]);
        // B directly after an open span closes the first one.
        assert_eq!(spans(&[1, 2, 5, 7], &s), [(0, 0, 2), (1, 2, 4)]);
    }

    #[test]
    fn calibration_parsing_is_strict() {
        let ok = r#"{"operating_points":{"default":{"biases":{
            "transition_bias_background_stay":0.0,"transition_bias_background_to_start":0.5,
            "transition_bias_end_to_background":0.0,"transition_bias_end_to_start":0.0,
            "transition_bias_inside_to_continue":0.0,"transition_bias_inside_to_end":-1}}}}"#;
        let b = Biases::from_calibration_json(ok).unwrap();
        assert_eq!((b.background_to_start, b.inside_to_end), (0.5, -1.0));
        assert!(Biases::from_calibration_json(&ok.replace("-1", "\"x\"")).is_err());
        assert!(
            Biases::from_calibration_json(&ok.replace("inside_to_end", "inside_to_stop")).is_err()
        );
        assert!(Biases::from_calibration_json(r#"{"operating_points":{}}"#).is_err());
    }
}
