//! Display geometry: target resolution, downscaling and drag paths. Pure logic.

use stoop_platform::{CaptureTarget, Display, Point, Rect};

/// Picks the display a capture target refers to.
///
/// `pointer` is the current pointer location and `front_window` the bounds of
/// the frontmost window, both in global points. Falls back to the main
/// display, then the first one.
pub(crate) fn resolve_target(
    displays: &[Display],
    target: CaptureTarget,
    pointer: Option<Point>,
    front_window: Option<Rect>,
) -> Option<&Display> {
    let fallback = || {
        displays
            .iter()
            .find(|d| d.main)
            .or_else(|| displays.first())
    };
    match target {
        CaptureTarget::Display(id) => displays.iter().find(|d| d.id == id),
        CaptureTarget::PointerDisplay => pointer
            .and_then(|p| display_at(displays, p))
            .or_else(fallback),
        CaptureTarget::FrontmostDisplay => front_window
            .and_then(|r| display_for_rect(displays, r))
            .or_else(fallback),
    }
}

pub(crate) fn display_at(displays: &[Display], p: Point) -> Option<&Display> {
    displays.iter().find(|d| d.frame.contains(p))
}

/// The display that holds the largest part of `r`.
pub(crate) fn display_for_rect(displays: &[Display], r: Rect) -> Option<&Display> {
    displays
        .iter()
        .filter_map(|d| d.frame.intersection(&r).map(|i| (d, i.area())))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(d, _)| d)
}

/// Output pixel size for a display of `points_w × points_h` points at
/// `scale` pixels per point, so the longer side is at most `max_side`
/// (0 = native). Never upscales; never returns a zero dimension.
pub(crate) fn output_size(points_w: f64, points_h: f64, scale: f64, max_side: u32) -> (u32, u32) {
    let scale = if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        1.0
    };
    let native_w = (points_w * scale).round().max(1.0);
    let native_h = (points_h * scale).round().max(1.0);
    let long = native_w.max(native_h);
    let factor = if max_side == 0 || long <= f64::from(max_side) {
        1.0
    } else {
        f64::from(max_side) / long
    };
    let clamp = |v: f64| (v * factor).round().clamp(1.0, f64::from(u32::MAX)) as u32;
    (clamp(native_w), clamp(native_h))
}

/// Image pixels per logical point for an image of `pixel_w` pixels covering
/// `points_w` points.
pub(crate) fn pixels_per_point(pixel_w: u32, points_w: f64) -> f64 {
    if points_w > 0.0 {
        f64::from(pixel_w) / points_w
    } else {
        1.0
    }
}

/// Intermediate pointer positions for a drag, excluding `from` and
/// including `to`.
pub(crate) fn drag_path(from: Point, to: Point, steps: usize) -> Vec<Point> {
    let steps = steps.max(1);
    (1..=steps)
        .map(|i| {
            let t = i as f64 / steps as f64;
            Point {
                x: from.x + (to.x - from.x) * t,
                y: from.y + (to.y - from.y) * t,
            }
        })
        .collect()
}

/// Splits a scroll distance into wheel events of at most `max_step` pixels.
pub(crate) fn scroll_steps(dx: f64, dy: f64, max_step: f64) -> Vec<(i32, i32)> {
    let longest = dx.abs().max(dy.abs());
    if !longest.is_finite() || longest < 0.5 {
        return Vec::new();
    }
    let n = (longest / max_step).ceil().max(1.0) as usize;
    let (sx, sy) = (dx / n as f64, dy / n as f64);
    let mut out = Vec::with_capacity(n);
    let (mut done_x, mut done_y) = (0i64, 0i64);
    for i in 1..=n {
        // Distribute rounding error so the total is exact.
        let tx = (sx * i as f64).round() as i64;
        let ty = (sy * i as f64).round() as i64;
        out.push(((tx - done_x) as i32, (ty - done_y) as i32));
        done_x = tx;
        done_y = ty;
    }
    out
}

pub(crate) fn is_finite_point(p: Point) -> bool {
    p.x.is_finite() && p.y.is_finite()
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn displays() -> Vec<Display> {
        vec![
            Display {
                id: 1,
                frame: Rect {
                    x: 0.0,
                    y: 0.0,
                    w: 1512.0,
                    h: 982.0,
                },
                scale: 2.0,
                main: true,
            },
            Display {
                id: 7,
                frame: Rect {
                    x: -1920.0,
                    y: -200.0,
                    w: 1920.0,
                    h: 1080.0,
                },
                scale: 1.0,
                main: false,
            },
        ]
    }

    #[test]
    fn resolves_targets() {
        let d = displays();
        let p = |x, y| Some(Point { x, y });
        assert_eq!(
            resolve_target(&d, CaptureTarget::Display(7), None, None)
                .unwrap()
                .id,
            7
        );
        assert!(resolve_target(&d, CaptureTarget::Display(3), None, None).is_none());
        assert_eq!(
            resolve_target(&d, CaptureTarget::PointerDisplay, p(-10.0, 5.0), None)
                .unwrap()
                .id,
            7
        );
        // Off-screen pointer falls back to the main display.
        assert_eq!(
            resolve_target(&d, CaptureTarget::PointerDisplay, p(9e6, 0.0), None)
                .unwrap()
                .id,
            1
        );
        let straddling = Rect {
            x: -300.0,
            y: 100.0,
            w: 1000.0,
            h: 400.0,
        };
        assert_eq!(
            resolve_target(&d, CaptureTarget::FrontmostDisplay, None, Some(straddling))
                .unwrap()
                .id,
            1
        );
        let mostly_left = Rect {
            x: -900.0,
            y: 100.0,
            w: 1000.0,
            h: 400.0,
        };
        assert_eq!(
            resolve_target(&d, CaptureTarget::FrontmostDisplay, None, Some(mostly_left))
                .unwrap()
                .id,
            7
        );
    }

    #[test]
    fn output_size_downscales_retina_and_never_upscales() {
        assert_eq!(output_size(1512.0, 982.0, 2.0, 1568), (1568, 1018));
        assert_eq!(output_size(1512.0, 982.0, 2.0, 0), (3024, 1964));
        assert_eq!(output_size(800.0, 600.0, 1.0, 4096), (800, 600));
        assert_eq!(output_size(600.0, 1200.0, 1.0, 300), (150, 300));
        assert_eq!(output_size(10.0, 10.0, f64::NAN, 0), (10, 10));
    }

    #[test]
    fn scale_maps_points_to_pixels() {
        let (w, _) = output_size(1512.0, 982.0, 2.0, 1568);
        let s = pixels_per_point(w, 1512.0);
        assert!((s - 1568.0 / 1512.0).abs() < 1e-12);
        assert_eq!(pixels_per_point(100, 0.0), 1.0);
    }

    #[test]
    fn drag_path_ends_at_target() {
        let path = drag_path(Point { x: 0.0, y: 0.0 }, Point { x: 10.0, y: -20.0 }, 4);
        assert_eq!(path.len(), 4);
        assert_eq!(path[0], Point { x: 2.5, y: -5.0 });
        assert_eq!(*path.last().unwrap(), Point { x: 10.0, y: -20.0 });
    }

    #[test]
    fn scroll_steps_sum_to_total() {
        let steps = scroll_steps(-35.0, 250.0, 100.0);
        assert_eq!(steps.len(), 3);
        assert_eq!(steps.iter().map(|s| s.0).sum::<i32>(), -35);
        assert_eq!(steps.iter().map(|s| s.1).sum::<i32>(), 250);
        assert!(steps.iter().all(|s| s.1.abs() <= 100));
        assert!(scroll_steps(0.1, 0.0, 100.0).is_empty());
        assert!(scroll_steps(f64::INFINITY, 0.0, 100.0).is_empty());
    }
}
