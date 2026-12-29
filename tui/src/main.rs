mod analysis;
mod app;
mod backend;
mod graphics;
mod models;
mod picker;
mod ui;

use anyhow::{ensure, Result};
use app::{Action, App, Screen};
use backend::Backend;
use clap::Parser;
use crossterm::{
    cursor::Show,
    event::{
        self, DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture,
        Event, KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEventKind,
    },
    execute,
    terminal::{self, EnterAlternateScreen, LeaveAlternateScreen},
};
use ratatui::{backend::CrosstermBackend, Terminal};
use signal_hook::consts::{SIGHUP, SIGINT, SIGTERM};
use std::{
    io::{self, IsTerminal},
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Duration,
};

/// Explore saved interatomic force constants with MOSAIC 0.7.2.
#[derive(Parser)]
#[command(version)]
struct Options {
    /// Open a .npz IFC file or start in a folder.
    #[arg(conflicts_with_all=["example","structure"])]
    file: Option<PathBuf>,
    /// Prepare the included La₂IrPt example, then wait for Calculate bands.
    #[arg(long, conflicts_with = "structure")]
    example: bool,
    /// Start with one periodic structure selected.
    #[arg(long)]
    structure: Option<PathBuf>,
    /// Override the default environment with a MOSAIC executable.
    #[arg(long, conflicts_with = "python")]
    mosaic: Option<PathBuf>,
    /// Override the default environment with a Python interpreter.
    #[arg(long)]
    python: Option<PathBuf>,
    /// Model folder for explicit scans, ahead of MOSAIC_MODEL_DIR.
    #[arg(long)]
    model_dir: Option<PathBuf>,
    /// Where new files are saved.
    #[arg(long, default_value = "mosaic-results")]
    output_dir: PathBuf,
    /// Skip all graphics queries and show numeric samples.
    #[arg(long)]
    no_images: bool,
    /// Leave the mouse and text selection to the terminal.
    #[arg(long)]
    no_mouse: bool,
}

struct Restore;
impl Drop for Restore {
    fn drop(&mut self) {
        let _ = execute!(
            io::stdout(),
            DisableMouseCapture,
            DisableBracketedPaste,
            Show,
            LeaveAlternateScreen
        );
        let _ = terminal::disable_raw_mode();
    }
}

fn main() -> Result<()> {
    let opts = Options::parse();
    ensure!(
        io::stdin().is_terminal() && io::stdout().is_terminal(),
        "Run mosaic-tui in an interactive terminal."
    );
    let stop = Arc::new(AtomicBool::new(false));
    for s in [SIGINT, SIGTERM, SIGHUP] {
        signal_hook::flag::register(s, stop.clone())?;
    }
    terminal::enable_raw_mode()?;
    let _restore = Restore;
    execute!(io::stdout(), EnterAlternateScreen, EnableBracketedPaste)?;
    if !opts.no_mouse {
        execute!(io::stdout(), EnableMouseCapture)?;
    }
    let kitty = !opts.no_images && graphics::probe();
    let mut preview = graphics::Preview::default();
    let mut term = Terminal::new(CrosstermBackend::new(io::stdout()))?;
    term.clear()?;
    let backend = Backend {
        python: opts.python.is_some(),
        program: opts
            .python
            .or(opts.mosaic)
            .unwrap_or_else(|| "mosaic".into()),
    };
    let mut app = App::new(
        backend,
        picker::absolute(&opts.output_dir),
        opts.model_dir.as_deref().map(picker::absolute),
        kitty,
    )?;
    if opts.example {
        app.activate(Action::Example);
    } else if let Some(path) = opts.structure {
        app.open_path(path, true)?;
    } else if let Some(path) = opts.file {
        app.open_path(path, false)?;
    }
    let mut layout = ui::Layout::default();
    let mut dirty = true;
    while !app.quit && !stop.load(Ordering::Acquire) {
        if app.work.is_some() {
            app.tick();
            dirty = true;
        }
        if dirty {
            term.draw(|f| layout = ui::draw(f, &app))?;
            if let Some(limit) = layout.rank_limit {
                app.rank = app.rank.min(limit);
            }
            if let Some(p) = app.panels.last_mut() {
                p.scroll = p.scroll.min(layout.scroll_limit);
            }
            if let Err(e) = preview.update(
                layout.figure,
                app.run.as_ref().and_then(|r| r.plot.as_deref()),
            ) {
                preview.clear()?;
                app.kitty = false;
                app.screen = Screen::Samples;
                app.focus = Action::Precision;
                app.notice = format!("Files saved. Preview unavailable. {e}");
                continue;
            }
            dirty = false;
        }
        if !event::poll(Duration::from_millis(if app.work.is_some() {
            55
        } else {
            200
        }))? {
            continue;
        }
        match event::read()? {
            // Never activate an invisible control while below the minimum size.
            Event::Key(k) if layout.too_small => {
                if k.code == KeyCode::Char('q') && app.work.is_none() {
                    app.quit = true;
                }
            }
            Event::Key(k) => app.key(k),
            Event::Resize(_, _) => {
                preview.clear()?;
                term.clear()?;
            }
            _ if layout.too_small => continue,
            Event::Paste(s) => {
                if let Some(e) = app.editor.as_mut() {
                    e.insert(&s)
                }
            }
            Event::Mouse(m) => match m.kind {
                MouseEventKind::Down(MouseButton::Left) => {
                    layout.click(&mut app, m.column, m.row);
                }
                MouseEventKind::ScrollUp | MouseEventKind::ScrollDown => {
                    let up = m.kind == MouseEventKind::ScrollUp;
                    app.key(KeyEvent::new(
                        if up { KeyCode::Up } else { KeyCode::Down },
                        KeyModifiers::NONE,
                    ));
                }
                _ => continue,
            },
            _ => continue,
        }
        dirty = true;
    }
    Ok(())
}
