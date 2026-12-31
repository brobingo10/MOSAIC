//! Kitty graphics protocol. Only use direct transmission after a positive query.
use crate::picture::{Picture, Raster, View};
use anyhow::Result;
use base64::{engine::general_purpose::STANDARD, Engine};
use crossterm::{cursor::Hide, execute, terminal::window_size};
use ratatui::layout::Rect;
use std::{
    env, fs,
    io::{self, Write},
    os::unix::fs::MetadataExt,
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

fn cell_reply(bytes: &[u8]) -> Option<(u32, u32)> {
    let reply = std::str::from_utf8(bytes).ok()?;
    let (height, width) = reply
        .split_once("\x1b[6;")?
        .1
        .split_once('t')?
        .0
        .split_once(';')?;
    let size = (width.parse().ok()?, height.parse().ok()?);
    ((2..=512).contains(&size.0) && (2..=512).contains(&size.1)).then_some(size)
}

pub fn remote() -> bool {
    ["SSH_CONNECTION", "SSH_TTY", "SSH_CLIENT"]
        .iter()
        .any(|s| env::var_os(s).is_some())
}

fn probe() -> Option<Preview> {
    let term = env::var("TERM").unwrap_or_default();
    if env::var_os("TMUX").is_some()
        || env::var_os("STY").is_some()
        || term.starts_with("tmux")
        || term.starts_with("screen")
    {
        return None;
    }
    let known = matches!(term.as_str(), "xterm-kitty" | "xterm-ghostty" | "wezterm")
        || env::var_os("KITTY_WINDOW_ID").is_some()
        || matches!(
            env::var("TERM_PROGRAM").as_deref(),
            Ok("WezTerm" | "ghostty")
        );
    // SSH may replace the client TERM and relay only rows and columns.
    if !(known || remote() && term == "xterm-256color") {
        return None;
    }
    let id = std::process::id();
    let mut out = io::stdout().lock();
    if cell_size().is_none() {
        write!(out, "\x1b[16t").ok()?;
    }
    write!(out, "\x1b_Gi={id},a=q,t=d,f=24,s=1,v=1;AAAA\x1b\\").ok()?;
    out.flush().ok()?;
    let expected = format!("\x1b_Gi={id};OK\x1b\\");
    // A newly launched emulator may still be initializing its window. A
    // positive reply ends the wait immediately. Keep generic SSH probes short.
    let deadline = Instant::now() + Duration::from_millis(if known { 1800 } else { 750 });
    let mut reply = vec![];
    while Instant::now() < deadline && reply.len() < 512 {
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
        if reply.ends_with(expected.as_bytes()) {
            return Some(Preview {
                queried_cell: cell_reply(&reply),
                cache: None,
                placed: None,
                refresh: None,
            });
        }
    }
    None
}

#[derive(PartialEq)]
struct Source {
    path: PathBuf,
    stamp: (u64, u64, i64, i64),
}

struct Cache {
    source: Source,
    picture: Picture,
    size: (u32, u32),
    view: View,
    raster: Raster,
}

pub struct Preview {
    queried_cell: Option<(u32, u32)>,
    cache: Option<Cache>,
    placed: Option<(Rect, u32)>,
    refresh: Option<Instant>,
}
fn delete(out: &mut impl Write, id: u32) -> io::Result<()> {
    write!(out, "\x1b_Ga=d,d=I,i={id},q=2\x1b\\")
}

impl Preview {
    pub fn detect(enabled: bool) -> Option<Self> {
        enabled.then(probe).flatten()
    }

    pub fn clear(&mut self) -> io::Result<()> {
        self.refresh = None;
        if let Some((_, id)) = self.placed.take() {
            let mut out = io::stdout().lock();
            delete(&mut out, id)?;
            out.flush()?;
        }
        Ok(())
    }

    pub fn refresh_if_due(&mut self) -> io::Result<()> {
        // Some Kitty clients acknowledge a large upload but leave the plot
        // blank until the next terminal write. Reassert the hidden cursor
        // once on a later tick, without blocking input or resending the PNG.
        if self.refresh.is_some_and(|due| Instant::now() >= due) {
            self.refresh = None;
            execute!(io::stdout(), Hide)?;
        }
        Ok(())
    }

    pub fn update(&mut self, rect: Option<Rect>, file: Option<&Path>, view: View) -> Result<()> {
        let (Some(area), Some(path)) = (rect, file) else {
            return Ok(self.clear()?);
        };
        let cell = cell_size().or(self.queried_cell);
        // With no pixel metrics, use a nominal resolution for rasterization
        // only. Ask the terminal to fit the PNG in a bounded cell rectangle.
        let (cw, ch) = cell.unwrap_or((12, 24));
        let size = (area.width as u32 * cw, area.height as u32 * ch);
        let meta = fs::metadata(path)?;
        let source = Source {
            path: path.to_owned(),
            stamp: (meta.ino(), meta.len(), meta.mtime(), meta.mtime_nsec()),
        };
        match &mut self.cache {
            Some(c) if c.source == source => {
                if c.size != size || c.view != view {
                    c.raster = c.picture.render(size, view)?;
                    c.size = size;
                    c.view = view;
                } else if self.placed.is_some_and(|(r, _)| r == area) {
                    return Ok(());
                }
            }
            _ => {
                let picture = Picture::load(path)?;
                let raster = picture.render(size, view)?;
                self.cache = Some(Cache {
                    source,
                    picture,
                    size,
                    view,
                    raster,
                });
            }
        }
        let raster = &self.cache.as_ref().unwrap().raster;
        let cols = raster.w.div_ceil(cw).min(area.width.into());
        let rows = raster.h.div_ceil(ch).min(area.height.into());
        let x = 1 + area.x as u32 + (area.width as u32 - cols) / 2;
        let y = 1 + area.y as u32 + (area.height as u32 - rows) / 2;
        // Alternate between two private IDs. A slow connection can keep
        // showing the old frame until the final chunk of the next one.
        let id = self
            .placed
            .map_or(std::process::id() | 0x47000000, |(_, id)| id ^ 0x01000000);
        let payload = STANDARD.encode(&raster.png);
        let mut chunks = payload.as_bytes().chunks(4096).peekable();
        let mut opts = format!("a=t,f=100,t=d,i={id},S={},", raster.png.len());
        let mut out = io::BufWriter::with_capacity(65536, io::stdout().lock());
        while let Some(chunk) = chunks.next() {
            let more = u8::from(chunks.peek().is_some());
            write!(out, "\x1b_G{opts}q=2,m={more};")?;
            out.write_all(chunk)?;
            out.write_all(b"\x1b\\")?;
            opts.clear();
        }
        // Explicitly place the complete image at the target cell. Do not
        // depend on the cursor or placement flags surviving a chunked upload.
        write!(out, "\x1b7\x1b[{y};{x}H\x1b_Ga=p,i={id},p=1,C=1,q=2")?;
        if cell.is_none() {
            write!(out, ",c={cols},r={rows}")?;
        }
        out.write_all(b"\x1b\\")?;
        if let Some((_, previous)) = self.placed {
            delete(&mut out, previous)?;
        }
        out.write_all(b"\x1b8")?;
        out.flush()?;
        self.placed = Some((area, id));
        self.refresh = Some(Instant::now() + Duration::from_millis(120));
        Ok(())
    }
}
impl Drop for Preview {
    fn drop(&mut self) {
        let _ = self.clear();
    }
}
