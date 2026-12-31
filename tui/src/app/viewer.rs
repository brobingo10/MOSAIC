//! A saved picture can be opened independently of a calculation or Python.
use super::{
    Action::{self, *},
    App, Done, Screen,
};
use crate::picture;
use anyhow::{ensure, Context, Result};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use std::{
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

pub struct Viewer {
    pub path: PathBuf,
    pub view: picture::View,
}

impl App {
    pub fn figure_file(&self) -> Option<&Path> {
        self.viewer
            .as_ref()
            .map(|v| v.path.as_path())
            .or_else(|| self.run.as_ref()?.plot.as_deref())
    }

    pub fn save_instead(&self) -> bool {
        !self.kitty
            && (self.remote || !self.desktop)
            && self.figure_file().is_some_and(picture::svg)
    }

    pub(super) fn view_image(&mut self, path: PathBuf) {
        self.viewer = Some(Viewer {
            path,
            view: picture::View::default(),
        });
    }

    pub(super) fn image_action(&mut self, action: Action) -> Result<()> {
        let path = self
            .figure_file()
            .context("No figure was exported.")?
            .to_owned();
        let action = if action == Open && self.save_instead() {
            SavePng
        } else {
            action
        };
        match action {
            Open if self.kitty && picture::supported(&path) => self.view_image(path),
            SavePng => {
                ensure!(picture::svg(&path), "Choose an SVG plot to export.");
                self.start(SavePng, "Saving full-size PNG", move |_, io| {
                    let dest = picture::save_png(&path, io)?;
                    Ok(Done::Png(path, dest))
                });
            }
            _ if !self.desktop => self.activate(ViewFiles),
            Open | Desktop if self.remote => self.panel(
                "Open on the remote host?",
                "This launches the server’s desktop viewer. To see the figure on your computer, copy the saved file.",
                vec![Back, ConfirmOpen, ViewFiles],
                true,
            ),
            _ => {
                self.start(Desktop, "Opening desktop viewer", move |_, io| {
                    io.open_desktop(&path)?;
                    Ok(Done::Viewer)
                });
            }
        }
        Ok(())
    }

    pub(super) fn image_key(&mut self, k: KeyEvent) {
        use KeyCode::*;
        let v = self.viewer.as_mut().unwrap();
        let svg = picture::svg(&v.path);
        if k.code == Enter {
            // Do not turn a held Enter from the picker into an export.
            let prev = self.last_enter.replace(Instant::now());
            if self.kitty || prev.is_some_and(|t| t.elapsed() < Duration::from_millis(550)) {
                return;
            }
        } else {
            self.last_enter = None;
        }
        match k.code {
            Esc => self.back(),
            Char('q') => self.quit = true,
            Char('c') if k.modifiers.contains(KeyModifiers::CONTROL) => self.quit = true,
            Char('o') if self.kitty => self.back(),
            Char('f') => self.activate(ViewFiles),
            Char('?') => self.activate(Help),
            Char('x') if self.desktop => self.activate(Desktop),
            Char('n') if svg => self.activate(SavePng),
            Enter | Char('o') if !self.kitty && svg => self.activate(SavePng),
            Enter | Char('o') if !self.kitty && self.desktop => self.activate(Desktop),
            _ if !self.kitty => {}
            Char('+' | '=') => v.view.zoom(1),
            Char('-' | '_') => v.view.zoom(-1),
            Char('0') | Home => v.view = picture::View::default(),
            Left => v.view.pan(-1, 0),
            Right => v.view.pan(1, 0),
            Up => v.view.pan(0, -1),
            Down => v.view.pan(0, 1),
            _ => {}
        }
    }

    pub(super) fn png_saved(&mut self, source: PathBuf, dest: PathBuf) {
        let title = if self.remote {
            "PNG saved on server"
        } else {
            "PNG saved"
        };
        let note = if self.remote {
            "Copy this PNG to your computer to open it in any image viewer."
        } else {
            "Open this PNG in any image viewer."
        };
        self.panel(
            title,
            format!("{}\n\n{note}", dest.display()),
            vec![Back],
            false,
        );
        self.last_png = Some((source, dest));
    }

    pub fn image_failed(&mut self, error: anyhow::Error) {
        let path = self
            .figure_file()
            .unwrap_or(Path::new(""))
            .display()
            .to_string();
        self.viewer = None;
        if self.screen == Screen::Figure {
            // Back must not automatically reopen the same broken preview.
            self.screen = Screen::Samples;
            self.focus = Precision;
            self.history.retain(|(page, _)| *page != Screen::Figure);
        }
        self.panel(
            "Cannot display image",
            format!("{error:#}\n\n{path}"),
            vec![Back],
            true,
        );
    }

    pub(super) fn image_job_failed(&mut self, action: Action, error: anyhow::Error) {
        let mut choices = vec![Back];
        let title = if action == SavePng {
            "Cannot save PNG"
        } else {
            if self.figure_file().is_some_and(picture::svg) {
                choices.push(SavePng);
            }
            "Cannot open desktop viewer"
        };
        choices.push(ViewFiles);
        let path = self.figure_file().unwrap_or(Path::new("")).display();
        self.panel(title, format!("{error:#}\n\n{path}"), choices, true);
    }
}
