//! Every interactive row registers its hit area as it is painted.
mod phonons;
mod results;
mod setup;
use crate::{
    analysis::Mode,
    app::{
        Action::{self, *},
        App,
        Screen::*,
    },
    backend::clean,
    models::{list, text, CONFIG, HEAD, TEMPLATE, VARIANTS},
};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::{
    layout::Rect,
    style::{Color, Style, Stylize},
    Frame,
};
use std::{env, path::Path};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

#[derive(Debug, Default)]
pub struct Layout {
    hits: Vec<(Rect, Action, Option<usize>)>,
    keys: Vec<(Rect, Option<Action>, KeyEvent)>,
    pub too_small: bool,
    pub figure: Option<Rect>,
    pub scroll_limit: usize,
    pub rank_limit: Option<usize>,
}
impl Layout {
    pub fn click(&self, app: &mut App, x: u16, y: u16) {
        if let Some((_, focus, event)) = self
            .keys
            .iter()
            .rev()
            .find(|(rect, _, _)| rect.contains((x, y).into()))
        {
            if let Some(a) = focus {
                app.focus = *a;
            }
            app.key(*event);
        } else if let Some((a, i)) = self.target(x, y) {
            app.click(a, i);
        }
    }
    fn bind(&mut self, r: Rect, focus: Option<Action>, code: KeyCode) {
        self.keys
            .push((r, focus, KeyEvent::new(code, KeyModifiers::NONE)));
    }

    pub fn target(&self, x: u16, y: u16) -> Option<(Action, Option<usize>)> {
        self.hits
            .iter()
            .rev()
            .find(|(r, _, _)| r.contains((x, y).into()))
            .map(|(_, a, i)| (*a, *i))
    }
}

struct Theme {
    bg: Color,
    side: Color,
    bar: Color,
    line: Color,
    focus: Color,
    ink: Color,
    mint: Color,
    body: Color,
    muted: Color,
    blue: Color,
    amber: Color,
}
impl Theme {
    fn new() -> Self {
        let rgb = matches!(env::var("COLORTERM").as_deref(), Ok("truecolor" | "24bit"))
            || env::var("TERM").is_ok_and(|s| s == "xterm-kitty");
        let indexed = env::var("TERM").is_ok_and(|s| s.contains("256"));
        let color = |r, g, b, i, ansi| {
            if rgb {
                Color::Rgb(r, g, b)
            } else if indexed {
                Color::Indexed(i)
            } else {
                ansi
            }
        };
        Self {
            bg: color(15, 22, 30, 233, Color::Black),
            side: color(22, 33, 44, 234, Color::Black),
            bar: color(27, 41, 54, 235, Color::Black),
            line: color(52, 72, 88, 239, Color::DarkGray),
            focus: color(25, 62, 64, 23, Color::Blue),
            ink: color(7, 34, 35, 16, Color::Black),
            mint: color(119, 228, 196, 121, Color::LightCyan),
            body: color(236, 242, 246, 255, Color::White),
            muted: color(163, 184, 201, 250, Color::Gray),
            blue: color(143, 193, 255, 117, Color::LightBlue),
            amber: color(255, 200, 119, 222, Color::LightYellow),
        }
    }
}
fn width(s: &str) -> u16 {
    s.width().min(u16::MAX as usize) as u16
}
fn tail(s: &str, w: u16) -> String {
    if width(s) <= w {
        return s.into();
    }
    let mut remaining = w.saturating_sub(1) as usize;
    let mut start = s.len();
    for (i, c) in s.char_indices().rev() {
        let n = c.width().unwrap_or(0);
        if n > remaining {
            break;
        }
        remaining -= n;
        start = i;
    }
    format!("…{}", &s[start..])
}
fn wrap(s: &str, w: u16) -> Vec<String> {
    let mut lines = vec![];
    for line in s.lines() {
        let mut rest = line;
        while w > 1 && !rest.is_empty() {
            let mut n = 0;
            let mut cut = 0;
            let mut last = 0;
            for (i, c) in rest.char_indices() {
                n += c.width().unwrap_or(0);
                if n > w as usize {
                    break;
                }
                cut = i + c.len_utf8();
                if c == ' ' {
                    last = cut;
                }
            }
            if cut == rest.len() {
                break;
            }
            if last > cut / 2 {
                cut = last;
            }
            lines.push(rest[..cut].into());
            rest = &rest[cut..];
        }
        lines.push(rest.into());
    }
    lines
}
fn bytes(n: u64) -> String {
    let (mut v, mut i) = (n as f64, 0);
    while v >= 1024. && i < 4 {
        v /= 1024.;
        i += 1;
    }
    format!("{v:.1} {}", ["B", "KiB", "MiB", "GiB", "TiB"][i])
}
fn device(d: &str) -> &str {
    if d == "cpu" {
        "CPU"
    } else {
        d
    }
}
fn fallback<'a>(v: &'a str, default: &'a str) -> &'a str {
    if v.is_empty() {
        default
    } else {
        v
    }
}

struct Canvas<'a, 'b> {
    frame: &'a mut Frame<'b>,
    app: &'a App,
    layout: Layout,
    t: Theme,
    w: u16,
    h: u16,
    top: u16,
    bottom: u16,
    wide: bool,
}
pub fn draw(frame: &mut Frame, app: &App) -> Layout {
    let Rect {
        width: w,
        height: h,
        ..
    } = frame.area();
    let wide = w >= 102 && h >= 32;
    let mut c = Canvas {
        frame,
        app,
        layout: Layout::default(),
        t: Theme::new(),
        w,
        h,
        wide,
        top: if wide { 5 } else { 4 },
        bottom: h.saturating_sub(if wide {
            6
        } else if h >= 24 {
            5
        } else {
            4
        }),
    };
    c.fill(0, 0, w, h, c.t.bg);
    if w < 76 || h < 23 {
        c.layout.too_small = true;
        c.put(1, 1, "MOSAIC", c.t.mint);
        c.put(1, 3, "Resize to 76 × 23 or larger.", c.t.body);
        if app.work.is_some() {
            c.put(1, 5, "Job in progress. Resize to manage it.", c.t.muted);
        } else {
            c.put(1, 5, "q Quit", c.t.muted);
        }
        return c.layout;
    }
    if let Some(v) = app
        .viewer
        .as_ref()
        .filter(|_| app.panels.is_empty() && app.work.is_none())
    {
        c.viewer(v);
        return c.layout;
    }
    c.header();
    if !app.panels.is_empty() {
        c.layout.hits.clear();
        c.panel();
    } else if app.work.is_some() {
        c.layout.hits.clear();
        c.work();
    } else {
        match app.screen {
            Setup => c.setup(),
            Library | Models | Configure => c.models(),
            Forecast | Built => c.build(),
            Phonons | Advanced => c.phonons(),
            Figure | Samples => c.results(),
        }
        if app.editor.is_some() {
            c.layout.hits.clear();
            c.layout.keys.clear();
            c.layout.figure = None;
            c.editor();
        }
    }
    c.footer();
    c.layout
}

impl Canvas<'_, '_> {
    fn put(&mut self, x: u16, y: u16, s: &str, color: Color) {
        self.line(
            x,
            y,
            self.w.saturating_sub(x),
            s,
            Style::default().fg(color),
        );
    }
    fn line(&mut self, x: u16, y: u16, w: u16, s: &str, style: Style) {
        if x >= self.w || y >= self.h || w == 0 {
            return;
        }
        self.frame
            .buffer_mut()
            .set_stringn(x, y, clean(s), w.min(self.w - x) as usize, style);
    }
    fn fill(&mut self, x: u16, y: u16, w: u16, h: u16, color: Color) {
        let area = Rect::new(x, y, w, h).intersection(self.frame.area());
        for row in area.y..area.bottom() {
            self.frame.buffer_mut().set_stringn(
                area.x,
                row,
                " ".repeat(area.width as usize),
                area.width as usize,
                Style::reset().bg(color),
            );
        }
    }
    fn title(&mut self, x: u16, y: u16, w: u16, s: &str) {
        self.line(x, y, w, s, Style::default().fg(self.t.body).bold());
    }
    fn dim(&mut self, x: u16, y: u16, w: u16, s: &str) {
        self.line(x, y, w, s, Style::default().fg(self.t.muted));
    }
    fn right(&mut self, end: u16, y: u16, w: u16, s: &str, c: Color) {
        let v = tail(s, w);
        self.line(end.saturating_sub(width(&v)), y, w, &v, c.into());
    }
    fn rule(&mut self, x: u16, y: u16, w: u16) {
        self.put(x, y, &"─".repeat(w as usize), self.t.line);
    }
    fn split(&mut self, x: u16, side: bool) {
        if side {
            self.fill(0, 3, x, self.h - 6, self.t.side);
        }
        for y in 3..self.h - 3 {
            self.put(x, y, "│", self.t.line);
        }
    }
    fn hit(&mut self, x: u16, y: u16, w: u16, a: Action) {
        self.layout.hits.push((Rect::new(x, y, w, 1), a, None));
    }
    #[allow(clippy::too_many_arguments)]
    fn row(&mut self, x: u16, y: u16, w: u16, a: Action, index: usize, label: &str, extra: &str) {
        let current = match a {
            Files => self.app.picker.index,
            PickHead(_) => self.app.panels.last().unwrap().selected,
            _ => self.app.model_index,
        };
        let current = if self.app.editor.as_ref().is_some_and(|e| e.field == Filter) {
            0
        } else {
            current
        };
        let focus = self.app.current() == a && index == current;
        if focus {
            self.fill(x, y, w, 1, self.t.focus);
        }
        let color = if index == current {
            self.t.mint
        } else {
            self.t.body
        };
        let style = Style::default().fg(color);
        let ew = width(extra).min(w / 2);
        self.line(
            x,
            y,
            w - ew - 1,
            &format!("{} {label}", if focus { "›" } else { " " }),
            if focus { style.bold() } else { style },
        );
        self.right(
            x + w - 1,
            y,
            ew,
            extra,
            if focus { color } else { self.t.muted },
        );
        self.layout
            .hits
            .push((Rect::new(x, y, w, 1), a, Some(index)));
    }
    fn action(&mut self, x: u16, y: u16, w: u16, a: Action, key: &str, primary: bool) -> u16 {
        let selected = self.app.current() == a && !matches!(a, Files | Model);
        let lead = if selected { "›" } else { key };
        let label = format!("{lead} {} ", self.app.label(a));
        let n = width(&label).min(w);
        let style = if selected && primary {
            Style::default().fg(self.t.ink).bg(self.t.mint).bold()
        } else if selected {
            Style::default().fg(self.t.mint).bg(self.t.focus).bold()
        } else {
            Style::default().fg(if primary { self.t.body } else { self.t.mint })
        };
        self.line(x, y, n, &label, style);
        self.hit(x, y, n, a);
        n
    }
    #[allow(clippy::too_many_arguments)]
    fn field(
        &mut self,
        x: u16,
        y: u16,
        w: u16,
        col: u16,
        a: Action,
        label: &str,
        value: &str,
        choice: bool,
    ) {
        let active = self.app.current() == a;
        if active {
            self.fill(x, y, w, 1, self.t.focus);
            self.put(x, y, "›", self.t.mint);
        }
        self.line(
            x + 2,
            y,
            col - 2,
            label,
            if active {
                Style::default().fg(self.t.mint).bold()
            } else {
                self.t.muted.into()
            },
        );
        let extra = if choice { "  ‹ ›" } else { "" };
        let room = w.saturating_sub(col + width(extra));
        let value = if matches!(a, Device | BuildDevice) {
            let note = self
                .app
                .devices
                .description(value, self.app.device_atoms(a));
            let id = device(value);
            let left = room.saturating_sub(width(id) + 3);
            if note.is_empty() || left < 5 {
                id.into()
            } else {
                format!("{id} · {}", tail(note, left))
            }
        } else {
            tail(value, room)
        };
        self.line(
            x + col,
            y,
            w - col,
            &format!("{value}{extra}"),
            if active { self.t.mint } else { self.t.blue }.into(),
        );
        self.hit(x, y, w, a);
        if choice {
            let start = x + col + width(&value);
            self.layout
                .bind(Rect::new(start, y, 3, 1), Some(a), KeyCode::Left);
            self.layout
                .bind(Rect::new(start + 3, y, 3, 1), Some(a), KeyCode::Right);
            if matches!(a, Kind(_)) {
                self.layout
                    .bind(Rect::new(x, y, start - x, 1), Some(a), KeyCode::Right);
            }
        }
    }
    fn pair(&mut self, x: u16, y: u16, w: u16, col: u16, label: &str, value: &str) {
        self.dim(x, y, col - 1, label);
        self.line(
            x + col,
            y,
            w - col,
            &tail(value, w - col),
            self.t.body.into(),
        );
    }
    fn header(&mut self) {
        let app = self.app;
        self.fill(0, 0, self.w, 3, self.t.bar);
        self.line(
            2,
            1,
            10,
            "  MOSAIC  ",
            Style::default().fg(self.t.ink).bg(self.t.mint).bold(),
        );
        let tab = match app.screen {
            Phonons | Advanced => 1,
            Figure | Samples => 2,
            _ => 0,
        };
        for (i, (x, label, a)) in [
            (15, "1 Setup", SetupTab),
            (28, "2 Phonons", PhononsTab),
            (43, "3 Results", ResultsTab),
        ]
        .into_iter()
        .enumerate()
        {
            if i == tab {
                self.title(x, 1, 10, label);
                self.line(
                    x,
                    2,
                    10,
                    &"─".repeat(width(label) as usize),
                    self.t.mint.into(),
                );
            } else {
                self.dim(x, 1, 10, label);
            }
            self.hit(x, 1, width(label), a);
            self.hit(x, 2, width(label), a);
        }
        let path = &app.env.program;
        let name = path
            .parent()
            .filter(|p| p.ends_with("bin"))
            .and_then(Path::parent)
            .and_then(Path::file_name)
            .or_else(|| path.file_name())
            .unwrap_or_default()
            .to_string_lossy();
        let v = if self.wide && !app.version.is_empty() {
            format!("  ·  v{}", app.version)
        } else {
            String::new()
        };
        let label = format!(
            "{}  {name}{v}",
            if self.wide { "Environment" } else { "Env" }
        );
        self.right(self.w - 2, 1, self.w - 56, &label, self.t.muted);
        self.hit(54, 1, self.w - 54, Environment);
    }
    fn footer(&mut self) {
        let a = self.app;
        let y = self.h - 2;
        let mut x = 2;
        self.fill(0, y - 1, self.w, 3, self.t.bar);
        if !a.notice.is_empty() {
            self.line(2, y - 1, self.w - 4, &a.notice, self.t.amber.into());
        } else if a.editor.is_none()
            && a.panels.is_empty()
            && a.work.is_none()
            && matches!(a.screen, Figure | Samples)
            && a.run.is_some()
            && a.figure_file().is_some_and(crate::picture::svg)
        {
            let hints: &[(&str, char)] = if a.save_instead() {
                &[("n Save PNG", 'n')]
            } else if a.desktop {
                &[
                    ("o Open image", 'o'),
                    ("n Save PNG", 'n'),
                    ("x Desktop", 'x'),
                ]
            } else {
                &[("o Open image", 'o'), ("n Save PNG", 'n')]
            };
            let mut col = 2;
            for &(label, key) in hints {
                self.dim(col, y - 1, width(label), label);
                self.layout.bind(
                    Rect::new(col, y - 1, width(label), 1),
                    None,
                    KeyCode::Char(key),
                );
                col += width(label) + 4;
            }
        } else if a.editor.is_none()
            && matches!(a.current(), Device | BuildDevice)
            && a.panels.is_empty()
        {
            let tip = if a.devices.manual() {
                "Older MOSAIC version. Enter a device manually or upgrade to detect GPUs."
            } else if !a.can_switch(a.current()) {
                "Enter for device details · e to change the Python environment"
            } else {
                "← → to choose a device · e to change the Python environment"
            };
            self.dim(2, y - 1, self.w - 4, tip);
        }
        let mut items: Vec<(&str, String, Action)> = vec![];
        if a.editor.is_some() {
            items.push(("Enter", "Apply".into(), Back));
            items.push(("Esc", "Cancel edit".into(), Back));
            items.push(("Ctrl+U", "Clear".into(), Back));
            items.push(("← →", "Move cursor".into(), Back));
        } else {
            let act = a.current();
            items.push(("Enter", a.label(act), act));
            if matches!(act, PickHead(_)) {
                items.push(("↑↓", "Choose".into(), Back));
            } else if !a.panels.is_empty() {
                items.push(("↑↓", "Scroll".into(), Back));
                if a.panels.last().unwrap().choices.len() > 1 {
                    items.push(("← →", "Choose".into(), Back));
                }
            } else if a.screen == Samples && a.run.is_some() && a.work.is_none() {
                items.push(("← →", "Browse samples".into(), ViewSamples));
                items.push(("f", "View files".into(), ViewFiles));
            } else {
                if a.screen == Figure && !self.wide && a.work.is_none() {
                    items.push(("f", "View files".into(), ViewFiles));
                } else {
                    items.push(("Tab", "Next section".into(), act));
                }
                if self.wide && matches!(a.screen, Setup | Models) && a.work.is_none() {
                    items.push(("↑↓", "Browse".into(), act));
                }
            }
            items.push((
                "Esc",
                if a.work.is_some() && a.panels.is_empty() {
                    a.label(Cancel)
                } else {
                    "Back".into()
                },
                Back,
            ));
            if a.work.is_none() && a.panels.is_empty() {
                if self.wide && matches!(a.screen, Figure | Samples | Forecast | Built) {
                    items.push(("l", "View log".into(), Log));
                }
                items.push(("?", "Help".into(), Help));
                items.push(("q", "Quit".into(), Quit));
            }
        }
        for (key, label, act) in items {
            let w = width(key) + 1 + width(&label);
            if x + w > self.w {
                continue;
            }
            self.line(
                x,
                y,
                width(key),
                key,
                Style::default().fg(self.t.mint).bold(),
            );
            self.put(x + width(key) + 1, y, &label, self.t.body);
            let rect = Rect::new(x, y, w, 1);
            match key {
                "Tab" => self.layout.bind(rect, None, KeyCode::Tab),
                "Enter" => self.layout.bind(rect, None, KeyCode::Enter),
                "Esc" => self.layout.bind(rect, None, KeyCode::Esc),
                "Ctrl+U" => self.layout.keys.push((
                    rect,
                    None,
                    KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL),
                )),
                "↑↓" | "← →" => {
                    let (first, second) = if key == "↑↓" {
                        (KeyCode::Up, KeyCode::Down)
                    } else {
                        (KeyCode::Left, KeyCode::Right)
                    };
                    self.layout.bind(Rect::new(x, y, 1, 1), None, first);
                    self.layout
                        .bind(Rect::new(x + 1, y, w - 1, 1), None, second);
                }
                _ => self.hit(x, y, w, act),
            }
            x += w + if self.wide { 3 } else { 2 };
        }
    }

    fn editor(&mut self) {
        let a = self.app;
        let e = a.editor.as_ref().unwrap();
        let w = self.w - 6;
        let y = self.bottom - 5;
        self.fill(0, y - 1, self.w, 7, self.t.bar);
        self.title(3, y, w, &a.label(e.field));
        let hint = match e.field {
            Environment => "MOSAIC executable, Python interpreter or virtual environment folder",
            Device => "Enter cpu, auto or a CUDA device such as cuda:0.",
            BuildDevice => "Enter cpu or a CUDA device such as cuda:0.",
            BandPath => "Fractional q · LABEL:x,y,z   | marks a jump   ·   Type auto to reset",
            PathEntry if a.picker.structure => {
                "Paste the file path of one periodic structure, or enter a folder."
            }
            PathEntry => "Enter an IFC (.npz), plot (.svg or .png) or folder. Spaces are allowed.",
            Folder => "Enter a model folder. Leave blank to use the environment default.",
            GoTo => "One-based data row in the completed CSV",
            Filter => "Filter locally as you type. Clear to show all rows.",
            Stem => "Base name for the CSV and optional figure",
            Variant(CONFIG) => "Original constructor JSON. Clear to switch to a template.",
            Variant(TEMPLATE) => "Matching native model or unfrozen deployment.",
            Variant(HEAD) => "Leave blank to check the available heads when you load the model.",
            Variant(_) => "Leave blank for the model default.",
            _ => "Type to replace the selection. Use ← → to edit the existing text.",
        };
        self.dim(3, y + 1, w, hint);
        self.fill(3, y + 3, w, 1, self.t.bg);
        self.put(3, y + 3, "›", self.t.mint);
        let before = tail(&e.value[..e.cursor], w - 5);
        let cursor = 5 + width(&before);
        let style = if e.all {
            Style::default().fg(self.t.ink).bg(self.t.mint)
        } else {
            self.t.body.into()
        };
        self.line(
            5,
            y + 3,
            w - 3,
            &format!("{before}{}", &e.value[e.cursor..]),
            style,
        );
        self.frame.set_cursor_position((cursor, y + 3));
    }
    fn panel(&mut self) {
        let app = self.app;
        let p = app.panels.last().unwrap();
        let w = self.w - 6;
        self.line(
            3,
            self.top,
            w,
            &p.title,
            Style::default()
                .fg(if p.warning { self.t.amber } else { self.t.body })
                .bold(),
        );
        self.rule(3, self.top + 1, w);
        if matches!(app.current(), PickHead(_)) {
            let s = app.selection.as_ref().unwrap();
            let height = (self.bottom - self.top - 5) as usize;
            let offset = p
                .selected
                .saturating_sub(height / 2)
                .min(s.heads.len().saturating_sub(height));
            self.right(
                self.w - 3,
                self.top,
                18,
                &format!("{} / {}", p.selected + 1, s.heads.len()),
                self.t.muted,
            );
            self.dim(3, self.top + 2, w, &p.body);
            for (i, head) in s.heads.iter().enumerate().skip(offset).take(height) {
                let marker = if s.choices[HEAD] == *head {
                    "Selected"
                } else {
                    ""
                };
                self.row(
                    3,
                    self.top + 4 + (i - offset) as u16,
                    w,
                    PickHead(i),
                    i,
                    head,
                    marker,
                );
            }
            let selected = &s.heads[p.selected];
            if width(selected) + 12 > w {
                self.dim(3, self.bottom, w, &tail(selected, w));
            } else {
                self.dim(
                    3,
                    self.bottom,
                    w,
                    "This choice sets the energy, forces and force constants.",
                );
            }
            return;
        }
        let body = app
            .work
            .as_ref()
            .filter(|_| p.title == "MOSAIC log")
            .map(|w| w.job.io.log())
            .unwrap_or_else(|| p.body.clone());
        let lines = wrap(&body, w);
        let height = (self.bottom - self.top - 5) as usize;
        let limit = lines.len().saturating_sub(height);
        self.layout.scroll_limit = limit;
        let offset = p.scroll.min(limit);
        for (i, s) in lines.iter().skip(offset).take(height).enumerate() {
            self.line(3, self.top + 3 + i as u16, w, s, self.t.body.into());
        }
        if limit > 0 {
            self.right(
                self.w - 3,
                self.top,
                20,
                &format!("{}–{} / {}", offset + 1, offset + height, lines.len()),
                self.t.muted,
            );
        }
        let mut x = 3;
        for &a in &p.choices {
            if x >= self.w - 2 {
                break;
            }
            x += self.action(x, self.bottom, self.w - 2 - x, a, " ", true) + 1;
        }
    }
    fn work(&mut self) {
        let w = self.app.work.as_ref().unwrap();
        let y = self.top + 2;
        let stop = w.job.io.stopped();
        let title = if stop {
            "Cancelling…".into()
        } else {
            w.job.io.title()
        };
        self.title(4, y, self.w - 16, &title);
        self.right(
            self.w - 4,
            y,
            12,
            &format!("{:.1} s", w.job.started.elapsed().as_secs_f32()),
            self.t.mint,
        );
        self.rule(4, y + 2, self.w - 8);
        self.dim(
            4,
            y + 4,
            self.w - 8,
            &self.app.env.program.display().to_string(),
        );
        let log = w.job.io.log();
        for (i, s) in log
            .lines()
            .rev()
            .take(4)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .enumerate()
        {
            self.dim(4, y + 6 + i as u16, self.w - 8, s);
        }
        self.action(4, self.bottom, 24, Log, "l", false);
        if !stop {
            self.action(30, self.bottom, 36, Cancel, "c", true);
        }
    }
}
