//! Real-time pacing for a synthetic capture stream: frames are released at
//! the rate a microphone would deliver them, catching up after short timer
//! jitter but never bursting more than a bound after a long stall.

use std::time::Duration;

#[derive(Debug, Clone)]
pub struct Pacer {
    rate: u64,
    frame: u64,
    sent: u64,
    max_burst: u64,
}

impl Pacer {
    /// `frame` samples per frame at `rate` Hz.
    pub fn new(rate: u32, frame: usize, max_burst: u64) -> Self {
        Self { rate: u64::from(rate.max(1)), frame: (frame as u64).max(1), sent: 0, max_burst: max_burst.max(1) }
    }

    /// Frames to release now, `elapsed` after the stream started. After a
    /// stall longer than `max_burst` frames the backlog is skipped (time
    /// moves on; no audio is invented).
    pub fn due(&mut self, elapsed: Duration) -> u64 {
        let total = u64::try_from(elapsed.as_nanos() * u128::from(self.rate) / 1_000_000_000).unwrap_or(u64::MAX) / self.frame;
        if total <= self.sent {
            return 0;
        }
        let n = total - self.sent;
        self.sent = total;
        n.min(self.max_burst)
    }

    pub fn frames_sent(&self) -> u64 {
        self.sent
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn releases_frames_at_the_real_time_rate() {
        // 20 ms frames at 24 kHz.
        let mut p = Pacer::new(24_000, 480, 5);
        assert_eq!(p.due(Duration::from_millis(19)), 0);
        assert_eq!(p.due(Duration::from_millis(20)), 1);
        assert_eq!(p.due(Duration::from_millis(20)), 0);
        assert_eq!(p.due(Duration::from_millis(79)), 2);
        assert_eq!(p.due(Duration::from_secs(1)), 5);
        assert_eq!(p.frames_sent(), 50);
        // Over a long run the count matches wall time exactly.
        let mut p = Pacer::new(24_000, 480, 5);
        let total: u64 = (1..=1000).map(|i| p.due(Duration::from_micros(i * 10_003))).sum();
        assert_eq!(total, 10_003 * 1000 / 20_000);
    }

    #[test]
    fn a_stall_skips_the_backlog_beyond_the_burst() {
        let mut p = Pacer::new(16_000, 160, 3);
        assert_eq!(p.due(Duration::from_millis(30)), 3);
        assert_eq!(p.due(Duration::from_millis(500)), 3);
        // Time moved on: the next frame is due 10 ms later, not 47 frames.
        assert_eq!(p.due(Duration::from_millis(505)), 0);
        assert_eq!(p.due(Duration::from_millis(510)), 1);
    }
}
