//! Kitty graphics protocol. Only use direct transmission after a positive query.
use anyhow::{ensure, Context, Result};
use base64::{engine::general_purpose::STANDARD, Engine};
use crossterm::terminal::window_size;
use ratatui::layout::Rect;
use resvg::{tiny_skia, usvg};
use std::{
    env, fs,
    io::{self, Write},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

fn cell_size() -> Option<(u32, u32)> {
    let size = window_size().ok()?;
    let (x, y) = (
        size.width.checked_div(size.columns)?,
        size.height.checked_div(size.rows)?,
    );
    (x > 1 && y > 1).then_some((x.into(), y.into()))
}
pub fn probe() -> bool {
    let term = env::var("TERM").unwrap_or_default();
    if env::var_os("TMUX").is_some()
        || env::var_os("STY").is_some()
        || term.starts_with("tmux")
        || term.starts_with("screen")
        || !(term == "xterm-kitty" || env::var_os("KITTY_WINDOW_ID").is_some())
        || cell_size().is_none()
    {
        return false;
    }
    let id = std::process::id();
    let mut out = io::stdout().lock();
    if write!(out, "\x1b_Gi={id},a=q,t=d,f=24,s=1,v=1;AAAA\x1b\\")
        .and_then(|_| out.flush())
        .is_err()
    {
        return false;
    }
    let expected = format!("\x1b_Gi={id};OK\x1b\\");
    let deadline = Instant::now() + Duration::from_millis(220);
    let mut reply = vec![];
    while Instant::now() < deadline && reply.len() < 256 {
        let mut fd = libc::pollfd {
            fd: 0,
            events: libc::POLLIN,
            revents: 0,
        };
        let timeout = deadline
            .saturating_duration_since(Instant::now())
            .as_millis() as i32;
        let mut byte = 0u8;
        // SAFETY: raw mode is active. Poll one initialized descriptor and read one byte.
        unsafe {
            if libc::poll(&mut fd, 1, timeout) <= 0
                || libc::read(0, (&mut byte as *mut u8).cast(), 1) != 1
            {
                break;
            }
        }
        reply.push(byte);
        if reply.ends_with(b"\x1b\\") {
            return reply == expected.as_bytes();
        }
    }
    false
}

struct Raster {
    payload: String,
    w: u32,
    h: u32,
}
fn render(data: &[u8], w: u32, h: u32) -> Result<Raster> {
    let mut options = usvg::Options::default();
    options.image_href_resolver.resolve_string = Box::new(|_, _| None);
    let tree = usvg::Tree::from_data(data, &options)?;
    let size = tree.size();
    let scale = (w.min(4096) as f32 / size.width()).min(h.min(4096) as f32 / size.height());
    let mut bitmap = tiny_skia::Pixmap::new(
        (size.width() * scale).round() as u32,
        (size.height() * scale).round() as u32,
    )
    .context("Empty SVG")?;
    resvg::render(
        &tree,
        tiny_skia::Transform::from_scale(scale, scale),
        &mut bitmap.as_mut(),
    );
    Ok(Raster {
        payload: STANDARD.encode(bitmap.encode_png()?),
        w: bitmap.width(),
        h: bitmap.height(),
    })
}

struct Cache {
    path: PathBuf,
    size: (u32, u32),
    raster: Raster,
}
#[derive(Default)]
pub struct Preview {
    cache: Option<Cache>,
    placed: Option<Rect>,
}
fn image_id() -> u32 {
    std::process::id() | 0x47000000
}
impl Preview {
    pub fn clear(&mut self) -> io::Result<()> {
        if self.placed.take().is_some() {
            let mut out = io::stdout().lock();
            write!(out, "\x1b_Ga=d,d=I,i={},q=2\x1b\\", image_id())?;
            out.flush()?;
        }
        Ok(())
    }
    pub fn update(&mut self, rect: Option<Rect>, file: Option<&Path>) -> Result<()> {
        let (Some(area), Some(path)) = (rect, file) else {
            return Ok(self.clear()?);
        };
        let (cw, ch) = cell_size().context("Unknown cell dimensions")?;
        let size = (area.width as u32 * cw, area.height as u32 * ch);
        if !self
            .cache
            .as_ref()
            .is_some_and(|c| c.path == path && c.size == size)
        {
            self.clear()?;
            let data = fs::read(path)?;
            // The wheel exports vector glyphs. Do not show a chart with missing labels.
            ensure!(
                !data.windows(5).any(|w| w == b"<text"),
                "SVG uses external fonts"
            );
            self.cache = Some(Cache {
                path: path.into(),
                size,
                raster: render(&data, size.0, size.1)?,
            });
        }
        if self.placed == Some(area) {
            return Ok(());
        }
        self.clear()?;
        let raster = &self.cache.as_ref().unwrap().raster;
        let x = 1 + area.x as u32 + size.0.saturating_sub(raster.w) / (2 * cw);
        let y = 1 + area.y as u32 + size.1.saturating_sub(raster.h) / (2 * ch);
        let mut out = io::stdout().lock();
        write!(out, "\x1b7\x1b[{y};{x}H")?;
        self.placed = Some(area);
        let mut chunks = raster.payload.as_bytes().chunks(4096).peekable();
        let mut opts = format!("a=T,f=100,t=d,i={},C=1,q=2,", image_id());
        while let Some(chunk) = chunks.next() {
            let more = u8::from(chunks.peek().is_some());
            write!(out, "\x1b_G{opts}m={more};")?;
            out.write_all(chunk)?;
            out.write_all(b"\x1b\\")?;
            opts.clear();
        }
        out.write_all(b"\x1b8")?;
        out.flush()?;
        Ok(())
    }
}
impl Drop for Preview {
    fn drop(&mut self) {
        let _ = self.clear();
    }
}
