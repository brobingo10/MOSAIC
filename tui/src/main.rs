mod analysis;
mod app;
mod backend;
mod devices;
mod graphics;
mod models;
mod picker;
mod picture;
mod ui;

use anyhow::{ensure, Result};
use app::{Action, App};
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
        mpsc::{self, RecvTimeoutError},
        Arc,
    },
    thread,
    time::Duration,
};

/// Explore saved interatomic force constants with MOSAIC.
#[derive(Parser)]
#[command(version)]
struct Options {
    /// Open an IFC archive (.npz), a MOSAIC plot (.svg or .png), or a folder.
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
    // The bundled launcher supplies its interpreter without pinning a model runtime.
    #[arg(long, hide = true, conflicts_with_all=["python","mosaic"])]
    launcher_python: Option<PathBuf>,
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

fn input_events() -> io::Result<mpsc::Receiver<io::Result<Event>>> {
    // Crossterm 0.28 can stay inside read() on a disconnected Unix PTY,
    // even with a poll timeout. Keep cleanup and job cancellation independent
    // of that read. Bound queued input while the terminal receives an image.
    let (tx, rx) = mpsc::sync_channel(16);
    thread::Builder::new()
        .name("terminal input".into())
        .spawn(move || loop {
            let input = event::read();
            let failed = input.is_err();
            if tx.send(input).is_err() || failed {
                break;
            }
        })?;
    Ok(rx)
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
    let output: Box<dyn io::Write> = Box::new(io::stdout());
    let mut term = Terminal::new(CrosstermBackend::new(output))?;
    let result = run(opts, &stop, &mut term);
    if !io::stdout().is_terminal() {
        // Ratatui restores its cursor on drop and reports write errors to
        // stderr. Both streams can belong to the same disconnected PTY.
        *term.backend_mut() = CrosstermBackend::new(Box::new(io::sink()));
        return Ok(());
    }
    result
}

fn run(
    opts: Options,
    stop: &AtomicBool,
    term: &mut Terminal<impl ratatui::backend::Backend>,
) -> Result<()> {
    let mut preview = graphics::Preview::detect(!opts.no_images);
    term.clear()?;
    let automatic = opts.python.is_none()
        && opts.mosaic.is_none()
        && std::env::var("MOSAIC_ENV").as_deref() != Ok("current");
    let backend = Backend {
        driver: None,
        python: opts.python.is_some() || opts.launcher_python.is_some(),
        program: opts
            .python
            .or(opts.launcher_python)
            .or(opts.mosaic)
            .unwrap_or_else(|| "mosaic".into()),
    };
    let mut app = App::new(
        backend,
        picker::absolute(&opts.output_dir),
        opts.model_dir.as_deref().map(picker::absolute),
        preview.is_some(),
    )?;
    if automatic {
        app.launcher = Some(app.env.clone());
    }
    if opts.example {
        app.activate(Action::Example);
    } else if let Some(path) = opts.structure {
        app.open_path(path, true)?;
    } else if let Some(path) = opts.file {
        app.open_path(path, false)?;
    }
    let input = input_events()?;
    let mut layout = ui::Layout::default();
    let mut drawn = (0, 0);
    let mut dirty = true;
    while !app.quit && !stop.load(Ordering::Acquire) {
        if app.work.is_some() {
            app.tick();
            dirty = true;
        }
        if dirty {
            let frame = term.draw(|f| layout = ui::draw(f, &app))?;
            drawn = (frame.area.width, frame.area.height);
            if let Some(limit) = layout.rank_limit {
                app.rank = app.rank.min(limit);
            }
            if let Some(p) = app.panels.last_mut() {
                p.scroll = p.scroll.min(layout.scroll_limit);
            }
            if let Some(preview) = preview.as_mut() {
                let view = app.viewer.as_ref().map(|v| v.view).unwrap_or_default();
                if let Err(e) = preview.update(layout.figure, app.figure_file(), view) {
                    preview.clear()?;
                    app.image_failed(e);
                    continue;
                }
            }
            dirty = false;
        }
        if let Some(preview) = preview.as_mut() {
            preview.refresh_if_due()?;
        }
        let timeout = Duration::from_millis(if app.work.is_some() { 55 } else { 200 });
        let event = match input.recv_timeout(timeout) {
            Ok(event) => event?,
            Err(RecvTimeoutError::Disconnected) => break,
            Err(RecvTimeoutError::Timeout) if !io::stdin().is_terminal() => break,
            Err(RecvTimeoutError::Timeout) => {
                // Some launchers pass the PTY through but receive SIGWINCH
                // themselves. An idle viewer should still fit the new size.
                match terminal::size() {
                    Ok((cols, rows)) if (cols, rows) != drawn => Event::Resize(cols, rows),
                    _ => continue,
                }
            }
        };
        match event {
            // Never activate an invisible control while below the minimum size.
            Event::Key(k) if layout.too_small => {
                if k.code == KeyCode::Char('q') && app.work.is_none() {
                    app.quit = true;
                }
            }
            Event::Key(k) => app.key(k),
            Event::Resize(_, _) => {
                if let Some(preview) = preview.as_mut() {
                    preview.clear()?;
                }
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
