//! The orb: slow colours in a ball of glass, which swell with the voices.

use objc2::rc::Retained;
use objc2::runtime::AnyObject;
use objc2_core_foundation::{CGFloat, CGPoint, CGRect, CGSize};
use objc2_core_graphics::CGColor;
use objc2_foundation::{NSArray, NSNumber, NSString};
use objc2_quartz_core::{CAGradientLayer, CALayer, CATransaction, CATransform3D, kCAGradientLayerRadial};

use super::state::Phase;

type Rgb = (f64, f64, f64);

/// The four colours of a phase, and how fast they go round (turns a second).
fn look(phase: Phase) -> ([Rgb; 4], f64) {
    const BLUE: Rgb = (0.20, 0.55, 1.00);
    const CYAN: Rgb = (0.30, 0.90, 1.00);
    const VIOLET: Rgb = (0.56, 0.36, 1.00);
    const PINK: Rgb = (1.00, 0.36, 0.72);
    const ORANGE: Rgb = (1.00, 0.60, 0.28);
    const MINT: Rgb = (0.30, 0.95, 0.70);
    const AMBER: Rgb = (1.00, 0.74, 0.20);
    const RED: Rgb = (1.00, 0.30, 0.28);
    const GREY: Rgb = (0.50, 0.53, 0.60);
    match phase {
        Phase::Off => ([GREY; 4], 0.0),
        // Dimmer and slower than when it listens, and the same colours.
        Phase::Asleep => ([BLUE, GREY, VIOLET, GREY], 0.03),
        Phase::Starting => ([BLUE, GREY, VIOLET, GREY], 0.35),
        Phase::Listening => ([BLUE, CYAN, VIOLET, PINK], 0.07),
        Phase::Hearing => ([CYAN, BLUE, PINK, VIOLET], 0.16),
        Phase::Thinking => ([VIOLET, PINK, BLUE, CYAN], 0.55),
        Phase::Speaking => ([PINK, ORANGE, VIOLET, CYAN], 0.18),
        Phase::Working => ([MINT, CYAN, BLUE, VIOLET], 0.38),
        Phase::Asking => ([AMBER, ORANGE, AMBER, PINK], 0.10),
        Phase::Failed => ([RED, ORANGE, RED, PINK], 0.03),
    }
}

pub fn rgba((r, g, b): Rgb, a: f64) -> objc2_core_foundation::CFRetained<CGColor> {
    CGColor::new_srgb(r, g, b, a)
}

/// Core Graphics colours, as the array that gradient layers want.
pub fn colours(list: &[(Rgb, f64)]) -> Retained<NSArray> {
    let objects: Vec<Retained<AnyObject>> = list
        .iter()
        .filter_map(|(c, a)| {
            let c = rgba(*c, *a);
            // SAFETY: a CGColor is an Objective-C object, as Core Animation
            // takes it to be, and it is retained here.
            unsafe { Retained::retain((&raw const *c).cast::<AnyObject>().cast_mut()) }
        })
        .collect();
    NSArray::from_retained_slice(&objects)
}

fn radial(size: CGFloat, centre: CGPoint, reach: CGFloat) -> Retained<CAGradientLayer> {
    let l = CAGradientLayer::new();
    // SAFETY: a constant string of Core Animation.
    l.setType(unsafe { kCAGradientLayerRadial });
    l.setFrame(CGRect { origin: CGPoint::ZERO, size: CGSize { width: size, height: size } });
    l.setStartPoint(centre);
    l.setEndPoint(CGPoint { x: centre.x + reach, y: centre.y + reach });
    l
}

pub struct Orb {
    pub layer: Retained<CALayer>,
    ball: Retained<CALayer>,
    blobs: Vec<Retained<CAGradientLayer>>,
    turn: [f64; 4],
    speed: f64,
    phase: Option<Phase>,
    level: f64,
}

pub const SIZE: CGFloat = 34.0;

impl Orb {
    pub fn new(scale: CGFloat) -> Self {
        let square = CGRect { origin: CGPoint::ZERO, size: CGSize { width: SIZE, height: SIZE } };
        let layer = CALayer::new();
        layer.setFrame(square);
        layer.setShadowOffset(CGSize { width: 0.0, height: 0.0 });
        layer.setShadowRadius(9.0);
        let ball = CALayer::new();
        ball.setFrame(square);
        ball.setCornerRadius(SIZE / 2.0);
        ball.setMasksToBounds(true);
        ball.setBackgroundColor(Some(&rgba((0.05, 0.06, 0.16), 1.0)));
        let mut blobs = Vec::new();
        for i in 0..4 {
            // Off the middle, so that turning moves the colour about.
            let at = [(0.30, 0.30), (0.70, 0.34), (0.66, 0.72), (0.28, 0.68)][i];
            let b = radial(SIZE, CGPoint { x: at.0, y: at.1 }, [0.52, 0.46, 0.50, 0.44][i]);
            b.setContentsScale(scale);
            // SAFETY: a filter by name, as Core Animation documents.
            unsafe { b.setCompositingFilter(Some(&NSString::from_str("screenBlendMode"))) };
            ball.addSublayer(&b);
            blobs.push(b);
        }
        let gloss = radial(SIZE, CGPoint { x: 0.36, y: 0.78 }, 0.42);
        // SAFETY: an array of CGColors, as documented.
        unsafe { gloss.setColors(Some(&colours(&[((1.0, 1.0, 1.0), 0.55), ((1.0, 1.0, 1.0), 0.0)]))) };
        ball.addSublayer(&gloss);
        ball.setBorderWidth(0.75);
        ball.setBorderColor(Some(&rgba((1.0, 1.0, 1.0), 0.28)));
        layer.addSublayer(&ball);
        Self { layer, ball, blobs, turn: [0.0, 0.4, 0.8, 0.2], speed: 0.0, phase: None, level: 0.0 }
    }

    /// Moves on by `dt` seconds. `level` is how loud the voice is that the
    /// orb follows.
    pub fn step(&mut self, phase: Phase, level: f64, dt: f64, still: bool) {
        let (cols, speed) = look(phase);
        if self.phase != Some(phase) {
            CATransaction::begin();
            CATransaction::setAnimationDuration(if self.phase.is_none() { 0.0 } else { 0.45 });
            for (b, c) in self.blobs.iter().zip(cols) {
                // SAFETY: an array of CGColors, as documented.
                unsafe { b.setColors(Some(&colours(&[(c, 0.95), (c, 0.45), (c, 0.0)]))) };
                b.setLocations(Some(&NSArray::from_retained_slice(&[NSNumber::new_f64(0.0), NSNumber::new_f64(0.45), NSNumber::new_f64(1.0)])));
            }
            self.layer.setShadowColor(Some(&rgba(cols[0], 1.0)));
            self.ball.setOpacity(match phase {
                Phase::Off => 0.6,
                Phase::Asleep => 0.75,
                _ => 1.0,
            });
            CATransaction::commit();
            self.phase = Some(phase);
        }
        // Up at once with a syllable, down gently after it.
        let rate = if level > self.level { 22.0 } else { 7.0 };
        self.level += (level - self.level) * (1.0 - (-rate * dt).exp());
        self.speed += (speed - self.speed) * (1.0 - (-4.0 * dt).exp());
        CATransaction::begin();
        CATransaction::setDisableActions(true);
        if !still {
            for (i, b) in self.blobs.iter().enumerate() {
                let way = [1.0, -0.7, 0.8, -1.1][i];
                self.turn[i] = (self.turn[i] + dt * way * (self.speed + 0.35 * self.level)).rem_euclid(1.0);
                b.setTransform(CATransform3D::new_rotation(self.turn[i] * std::f64::consts::TAU, 0.0, 0.0, 1.0));
            }
            let s = 0.90 + 0.22 * self.level;
            self.layer.setTransform(CATransform3D::new_scale(s, s, 1.0));
        }
        self.layer.setShadowOpacity(if matches!(phase, Phase::Off | Phase::Asleep) { 0.0 } else { (0.35 + 0.6 * self.level) as f32 });
        CATransaction::commit();
    }

    pub fn level(&self) -> f64 {
        self.level
    }
}
