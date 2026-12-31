//! Render the actual saved figure. Never infer plot data from the screen or CSV.
use crate::{
    analysis::{file_stem, unique},
    backend::{Progress, Staging},
};
use anyhow::{ensure, Context, Result};
use resvg::{tiny_skia, usvg};
use std::{
    fs::OpenOptions,
    io::{Read, Write},
    os::unix::fs::OpenOptionsExt,
    path::{Path, PathBuf},
};

const MAX_SOURCE: u64 = 16 * 1024 * 1024;
const MAX_SIDE: u32 = 4096;
const EXPORT_SIDE: u32 = 1920;

pub fn svg(path: &Path) -> bool {
    path.extension()
        .is_some_and(|s| s.eq_ignore_ascii_case("svg"))
}

pub fn supported(path: &Path) -> bool {
    svg(path)
        || path
            .extension()
            .is_some_and(|s| s.eq_ignore_ascii_case("png"))
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct View {
    level: usize,
    x: i8,
    y: i8,
}

impl View {
    const ZOOM: [u16; 5] = [100, 150, 200, 300, 400];

    pub fn percent(self) -> u16 {
        Self::ZOOM[self.level]
    }

    pub fn zoom(&mut self, by: isize) {
        self.level = self
            .level
            .saturating_add_signed(by)
            .min(Self::ZOOM.len() - 1);
        if self.level == 0 {
            *self = Self::default();
        }
    }

    pub fn pan(&mut self, dx: i8, dy: i8) {
        if self.level > 0 {
            self.x = (self.x + dx).clamp(-4, 4);
            self.y = (self.y + dy).clamp(-4, 4);
        }
    }
}

pub struct Raster {
    pub png: Vec<u8>,
    pub w: u32,
    pub h: u32,
}

fn read(path: &Path) -> Result<Vec<u8>> {
    // A path entered by hand can point to a pipe, device, or compressed file.
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK | libc::O_NOCTTY)
        .open(path)
        .with_context(|| format!("Cannot open {}", path.display()))?;
    let meta = file.metadata()?;
    ensure!(meta.is_file(), "Choose a regular image file.");
    ensure!(meta.len() <= MAX_SOURCE, "Figure exceeds 16 MiB.");
    let mut data = Vec::new();
    file.take(MAX_SOURCE + 1).read_to_end(&mut data)?;
    ensure!(data.len() as u64 <= MAX_SOURCE, "Figure exceeds 16 MiB.");
    Ok(data)
}

fn vector(data: &[u8]) -> Result<usvg::Tree> {
    // Matplotlib writes an SVG 1.1 doctype and outlines all label glyphs.
    // Require self-contained vector art so labels cannot silently disappear.
    let xml = std::str::from_utf8(data).context("Expected an uncompressed UTF-8 SVG.")?;
    ensure!(
        !xml.contains("<!ENTITY"),
        "SVG entity declarations are unsupported."
    );
    let doc = usvg::roxmltree::Document::parse_with_options(
        xml,
        usvg::roxmltree::ParsingOptions {
            allow_dtd: true,
            nodes_limit: 200_000,
        },
    )?;
    for node in doc.descendants().filter(|n| n.is_element()) {
        let name = node.tag_name().name();
        ensure!(
            name != "text",
            "This SVG uses fonts. Export labels as paths to keep them visible."
        );
        ensure!(
            !matches!(
                name,
                "image" | "script" | "foreignObject" | "filter" | "pattern"
            ),
            "Unsupported SVG element <{name}>. Choose a self-contained MOSAIC plot."
        );
    }
    let mut options = usvg::Options::default();
    options.image_href_resolver.resolve_string = Box::new(|_, _| None);
    options.image_href_resolver.resolve_data = Box::new(|_, _, _| None);
    let tree = usvg::Tree::from_xmltree(&doc, &options)?;
    ensure!(
        !tree.root().children().is_empty(),
        "The SVG has no visible paths."
    );
    Ok(tree)
}

fn bitmap(data: &[u8]) -> Result<tiny_skia::Pixmap> {
    // Bound the decoded dimensions before the decoder allocates its pixel buffer.
    ensure!(
        data.len() >= 33 && data.starts_with(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR"),
        "Invalid PNG header."
    );
    for dim in data[16..24].chunks_exact(4) {
        let value = u32::from_be_bytes(dim.try_into().unwrap());
        ensure!(
            (1..=MAX_SIDE).contains(&value),
            "PNG dimensions must be 1–4096 pixels."
        );
    }
    Ok(tiny_skia::Pixmap::decode_png(data)?)
}

pub enum Picture {
    Vector(Box<usvg::Tree>),
    Bitmap(tiny_skia::Pixmap),
}

impl Picture {
    pub fn load(path: &Path) -> Result<Self> {
        let data = read(path)?;
        if svg(path) {
            Ok(Self::Vector(Box::new(vector(&data)?)))
        } else {
            Ok(Self::Bitmap(bitmap(&data)?))
        }
    }

    pub fn render(&self, size: (u32, u32), view: View) -> Result<Raster> {
        let (width, height) = match self {
            Self::Vector(t) => (t.size().width(), t.size().height()),
            Self::Bitmap(p) => (p.width() as f32, p.height() as f32),
        };
        let (w, h) = (size.0.min(MAX_SIDE) as f32, size.1.min(MAX_SIDE) as f32);
        let scale = (w / width).min(h / height) * f32::from(view.percent()) / 100.;
        ensure!(scale.is_finite() && scale > 0., "Invalid image dimensions.");
        // Crop in the transform. Even 400% zoom needs only a viewport-sized bitmap.
        let axis = |source: f32, bound: f32, offset: i8| {
            let span = source * scale;
            let shift = -(span - bound).max(0.) * f32::from(offset + 4) / 8.;
            (span.min(bound).round().max(1.) as u32, shift)
        };
        let (w, x) = axis(width, w, view.x);
        let (h, y) = axis(height, h, view.y);
        let transform = tiny_skia::Transform::from_row(scale, 0., 0., scale, x, y);
        let mut output = tiny_skia::Pixmap::new(w, h).context("Cannot allocate image.")?;
        output.fill(tiny_skia::Color::WHITE);
        match self {
            Self::Vector(tree) => resvg::render(tree, transform, &mut output.as_mut()),
            Self::Bitmap(image) => {
                let paint = tiny_skia::PixmapPaint {
                    quality: tiny_skia::FilterQuality::Bilinear,
                    ..Default::default()
                };
                output.draw_pixmap(0, 0, image.as_ref(), &paint, transform, None);
            }
        }
        Ok(Raster {
            png: output.encode_png()?,
            w,
            h,
        })
    }
}

pub fn save_png(path: &Path, io: &Progress) -> Result<PathBuf> {
    ensure!(svg(path), "Choose a MOSAIC SVG to save as PNG.");
    let dir = path.parent().context("Missing plot folder.")?;
    let stem = unique(dir, &file_stem(path), &["png"]);
    let dest = dir.join(format!("{stem}.png"));
    let tmp = Staging::new(vec![dest.clone()])?;
    let picture = Picture::load(path)?.render((EXPORT_SIDE, EXPORT_SIDE), View::default())?;
    io.check()?;
    OpenOptions::new()
        .create_new(true)
        .write(true)
        .mode(0o600)
        .open(tmp.local(0))?
        .write_all(&picture.png)?;
    tmp.publish(io)?;
    Ok(dest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        fs,
        os::unix::fs::{symlink, PermissionsExt},
    };

    const SVG: &[u8] = br#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 12 6">
        <rect width="6" height="6" fill="red"/>
        <rect x="6" width="6" height="6" fill="blue"/>
    </svg>"#;

    #[test]
    fn zoom_crops_the_original_and_fit_restores_it() {
        let image = Picture::Vector(Box::new(vector(SVG).unwrap()));
        let mut view = View::default();
        let frame = || (240, 160);
        let first = image.render(frame(), view).unwrap();
        assert_eq!((first.w, first.h), (240, 120));
        for _ in 0..8 {
            view.zoom(1);
            view.pan(1, 1);
        }
        assert_eq!(view.percent(), 400);
        let crop = image.render(frame(), view).unwrap();
        assert_eq!((crop.w, crop.h), frame());
        let pixels = bitmap(&crop.png).unwrap();
        assert_eq!(pixels.pixel(12, 8).unwrap().blue(), 255);
        for _ in 0..12 {
            view.pan(-1, 0)
        }
        let left = bitmap(&image.render(frame(), view).unwrap().png).unwrap();
        assert_eq!(left.pixel(215, 90).unwrap().red(), 255);
        view.zoom(-10);
        assert_eq!(image.render(frame(), view).unwrap().png, first.png);
    }

    #[test]
    fn export_is_private_and_skips_files_and_dangling_links() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("τ.1.SvG");
        fs::write(&path, SVG).unwrap();
        let prior = path.with_extension("png");
        fs::write(&prior, b"already there").unwrap();
        symlink("absent", folder.path().join("τ.1-02.png")).unwrap();
        let png = save_png(&path, &Progress::default()).unwrap();
        assert_eq!(png, folder.path().join("τ.1-03.png"));
        assert_eq!(fs::metadata(&png).unwrap().permissions().mode() & 0o077, 0);
        assert_eq!(fs::read(&prior).unwrap(), b"already there");
        assert_eq!(fs::read(&path).unwrap(), SVG);
        let Picture::Bitmap(image) = Picture::load(&png).unwrap() else {
            panic!("expected bitmap")
        };
        assert_eq!((image.width(), image.height()), (1920, 960));
        assert!(!folder.path().join("absent").exists());
        assert_eq!(fs::read_dir(folder.path()).unwrap().count(), 4);
    }

    #[test]
    fn incomplete_unsafe_and_oversized_inputs_are_refused_before_publication() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("failed.svg");
        for extra in [
            "<text>THz</text>",
            "<image href='file:///tmp/example'/>",
            "<image href='data:image/svg+xml;base64,AAAA'/>",
            "<script/>",
            "<filter/>",
            "<foreignObject/>",
        ] {
            let bad = format!(
                r#"<svg xmlns="http://www.w3.org/2000/svg" width="20" height="10"><rect width="1" height="2"/>{extra}</svg>"#
            );
            fs::write(&path, bad).unwrap();
            assert!(save_png(&path, &Progress::default()).is_err());
            assert_eq!(fs::read_dir(folder.path()).unwrap().count(), 1);
        }
        assert!(vector(b"\x1f\x8b").is_err());
        assert!(vector(b"<!DOCTYPE svg [<!ENTITY name 'x'>]><svg/>").is_err());
        assert!(bitmap(b"PNG").is_err());
        assert!(
            bitmap(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR\xff\xff\xff\xff\0\0\0\x01xxxxxxxxx").is_err()
        );
        fs::File::create(&path)
            .unwrap()
            .set_len(MAX_SOURCE + 1)
            .unwrap();
        assert!(read(&path).is_err());
        assert!(read(folder.path()).is_err());
    }
}
