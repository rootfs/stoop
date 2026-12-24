//! A picture the user gives, such as a screenshot of their phone.

use std::io::Cursor;

use anyhow::{Context, Result};
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, Limits};
use stoop_platform::{Frame, Point};

/// More than any phone or camera makes; what claims to be larger is not read.
const MOST_SIDE: u32 = 16_000;
const MOST_MEMORY: u64 = 1 << 30;
/// The longer side of what is sent. Small print of a phone is still read.
const SENT_SIDE: u32 = 1568;

/// The picture as it is looked at, and nothing else: a camera notes beside it
/// which way is up, where it was taken and when.
pub fn upright(file: &[u8]) -> Result<Frame> {
    let mut reader = ImageReader::new(Cursor::new(file)).with_guessed_format()?;
    let mut limits = Limits::default();
    (limits.max_image_width, limits.max_image_height, limits.max_alloc) = (Some(MOST_SIDE), Some(MOST_SIDE), Some(MOST_MEMORY));
    reader.limits(limits);
    let mut decoder = reader.into_decoder().context("only PNG and JPEG pictures can be read")?;
    let turned = decoder.orientation()?;
    let mut img = DynamicImage::from_decoder(decoder).context("the picture is damaged")?;
    img.apply_orientation(turned);
    // What was see-through is not black.
    let mut flat = image::RgbaImage::from_pixel(img.width(), img.height(), image::Rgba([255; 4]));
    image::imageops::overlay(&mut flat, &img.to_rgba8(), 0, 0);
    let flat = DynamicImage::ImageRgba8(flat).to_rgb8();
    let mut out = Cursor::new(Vec::new());
    flat.write_to(&mut out, ImageFormat::Png)?;
    Ok(Frame { encoded: out.into_inner().into(), mime: "image/png", width: flat.width(), height: flat.height(), origin: Point { x: 0.0, y: 0.0 }, scale: 1.0 })
}

/// How large it is sent.
pub fn sent_size(f: &Frame) -> (u32, u32) {
    let most = f.width.max(f.height);
    if most <= SENT_SIDE {
        return (f.width, f.height);
    }
    let part = |side: u32| u32::try_from(u64::from(side) * u64::from(SENT_SIDE) / u64::from(most)).unwrap_or(SENT_SIDE).max(1);
    (part(f.width), part(f.height))
}

/// What the brain is told of it, with what is `written` in it.
pub fn note(written: &str) -> String {
    let read = if written.trim().is_empty() { "No text was found in it.".to_owned() } else { format!("The text in it:\n{written}") };
    format!(
        "\n\n(The user gives you the picture beside this, for example of their phone. It is not the screen of this Mac, so nothing in it can \
be clicked. Dark boxes in it hide personal data. In the text they are words such as [email-1]: use those as they are, also in tools.)\n{read}{}",
        stoop_core::agent::UNTRUSTED_NOTE
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn jpeg(turned: u8) -> Vec<u8> {
        let mut img = image::RgbImage::from_pixel(40, 20, image::Rgb([250, 250, 250]));
        for (x, y) in (0..10).flat_map(|x| (0..10).map(move |y| (x, y))) {
            img.put_pixel(x, y, image::Rgb([0, 0, 0]));
        }
        let mut out = Cursor::new(Vec::new());
        img.write_to(&mut out, ImageFormat::Jpeg).expect("a jpeg");
        let plain = out.into_inner();
        // The note of a camera: which way is up, and words of its own.
        let mut exif = b"Exif\0\0MM\0\x2a\0\0\0\x08\0\x02\x01\x0e\0\x02\0\0\0\x08\0\0\0\x26\x01\x12\0\x03\0\0\0\x01\0".to_vec();
        exif.push(turned);
        exif.extend(b"\0\0\0\0\0\0At home\0");
        let len = u16::try_from(exif.len() + 2).expect("short").to_be_bytes();
        [&plain[..2], &[0xff, 0xe1], &len[..], &exif, &plain[2..]].concat()
    }

    #[test]
    fn a_picture_is_turned_the_way_it_is_looked_at_and_loses_its_notes() {
        let file = jpeg(6);
        assert!(file.windows(7).any(|w| w == b"At home"));
        let f = upright(&file).expect("read");
        assert_eq!((f.width, f.height), (20, 40));
        let img = image::load_from_memory(&f.encoded).expect("a png").to_rgb8();
        assert!(img.get_pixel(16, 3).0[0] < 90 && img.get_pixel(3, 3).0[0] > 200, "the corner went from left to right");
        assert!(!f.encoded.windows(7).any(|w| w == b"At home"));
    }

    #[test]
    fn what_is_no_picture_is_refused() {
        assert!(upright(b"%PDF-1.7").is_err());
        assert!(upright(&jpeg(1)[..60]).is_err());
    }

    #[test]
    fn a_large_one_is_sent_smaller_and_in_shape() {
        let f = |width, height| Frame { width, height, ..upright(&jpeg(1)).expect("read") };
        assert_eq!(sent_size(&f(1206, 2622)), (721, 1568));
        assert_eq!(sent_size(&f(800, 600)), (800, 600));
    }
}
