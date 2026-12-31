use super::*;
use crate::analysis::Run;
use crate::{app::Viewer, picture};

fn rounded(value: &str, sign: bool) -> String {
    let x = value.parse::<f64>().unwrap();
    if sign {
        if x != 0. && x.abs() < 1e-5 {
            format!("{x:+.5e}")
        } else {
            format!("{x:+.6}")
        }
    } else if x.abs() < 0.0000005 {
        "0.000000".into()
    } else {
        format!("{x:.6}")
    }
}
fn warning(r: &Run) -> String {
    let mut notes = vec![];
    if r.source.example {
        notes.push("Unrelaxed La₂IrPt example");
    }
    if r.summary["path"]["is_supercell"] == true {
        notes.push("Folded branches");
    }
    if let Some(reason) = r.summary["execution"]["fallback_reason"].as_str() {
        notes.push(reason);
    }
    notes.join(" · ")
}
impl Canvas<'_, '_> {
    pub(super) fn viewer(&mut self, v: &Viewer) {
        let a = self.app;
        let is_svg = picture::svg(&v.path);
        let name = v.path.file_name().unwrap_or_default().to_string_lossy();
        self.fill(0, 0, self.w, 1, self.t.bar);
        self.line(2, 0, 6, "MOSAIC", Style::default().fg(self.t.mint).bold());
        self.line(
            10,
            0,
            self.w - 30,
            &tail(&name, self.w - 30),
            self.t.body.into(),
        );
        if a.kitty {
            let zoom = v.view.percent();
            let label = if zoom == 100 {
                "Fit".into()
            } else {
                format!("{zoom}%")
            };
            self.right(self.w - 2, 0, 16, &label, self.t.mint);
            self.layout.figure = Some(Rect::new(0, 1, self.w, self.h - 2));
        } else {
            let w = self.w - 8;
            self.title(4, 4, w, "Inline images unavailable");
            self.dim(
                4,
                6,
                w,
                "For inline images use Kitty outside tmux and omit --no-images.",
            );
            let tip = if is_svg {
                "Press n to save a PNG beside the SVG."
            } else if a.remote {
                "Copy this PNG to your computer to open it."
            } else {
                "Open the PNG in an image viewer."
            };
            self.line(4, 8, w, tip, self.t.mint.into());
            self.rule(4, 10, w);
            self.dim(4, 12, w, if a.remote { "File on server" } else { "File" });
            for (i, line) in wrap(&v.path.display().to_string(), w)
                .iter()
                .take((self.h - 16) as usize)
                .enumerate()
            {
                self.line(4, 13 + i as u16, w, line, self.t.body.into());
            }
        }
        let y = self.h - 1;
        self.fill(0, y, self.w, 1, self.t.bar);
        let mut x = 2;
        let mut items = vec![("Esc", "Back", KeyCode::Esc)];
        if a.kitty {
            items.extend([
                ("+", "Zoom in", KeyCode::Char('+')),
                ("−", "Zoom out", KeyCode::Char('-')),
                ("0", "Fit", KeyCode::Char('0')),
            ]);
        }
        if is_svg {
            items.push(("n", "Save PNG", KeyCode::Char('n')));
        }
        items.push(("f", "Files", KeyCode::Char('f')));
        if a.desktop {
            items.push(("x", "Desktop", KeyCode::Char('x')));
        }
        for (key, label, code) in items {
            let w = width(key) + width(label) + 1;
            self.line(
                x,
                y,
                width(key),
                key,
                Style::default().fg(self.t.mint).bold(),
            );
            self.put(x + width(key) + 1, y, label, self.t.body);
            self.layout.bind(Rect::new(x, y, w, 1), None, code);
            x += w + 2;
        }
        if a.kitty && x + 12 <= self.w {
            self.right(
                self.w - 2,
                y,
                self.w.saturating_sub(x + 2),
                "Arrows pan",
                self.t.muted,
            );
        }
    }
    pub(super) fn results(&mut self) {
        let a = self.app;
        let Some(r) = &a.run else {
            self.title(
                3,
                self.top,
                self.w - 6,
                "Calculate phonons to see a result here.",
            );
            self.action(3, self.top + 3, 24, PhononsTab, " ", true);
            self.action(30, self.top + 3, 26, Ifc, " ", true);
            return;
        };
        if a.screen == Figure && a.has_preview() {
            self.figure(r);
        } else {
            self.samples(r);
        }
    }
    fn figure(&mut self, r: &Run) {
        let a = self.app;
        let y = self.top - 1;
        let b = if self.wide && self.h == 32 {
            self.bottom + 1
        } else {
            self.bottom
        };
        let panel = if self.wide {
            (self.w / 3).clamp(36, 47)
        } else {
            32
        };
        let x = self.w - panel + 2;
        let w = panel - 4;
        self.split(x - 2, false);
        if let Some(why) = a.previous() {
            self.line(
                2,
                y,
                x - 6,
                &format!("Previous result · {why}"),
                Style::default().fg(self.t.amber).bold(),
            );
        } else {
            self.title(2, y, x - 6, "Phonon bands");
        }
        self.dim(2, y + 1, 8, "IFC file");
        self.right(
            x - 4,
            y + 1,
            x - 15,
            &r.source.file.display().to_string(),
            self.t.body,
        );
        let extra = if a.different_file() {
            self.dim(2, y + 2, 8, "Active");
            self.right(
                x - 4,
                y + 2,
                x - 15,
                &a.source.as_ref().unwrap().file.display().to_string(),
                self.t.body,
            );
            1
        } else {
            0
        };
        self.layout.figure = Some(Rect::new(2, y + 3 + extra, x - 6, self.h - y - 7 - extra));
        self.layout
            .bind(self.layout.figure.unwrap(), None, KeyCode::Char('o'));
        let s = &r.summary;
        self.title(x, y, w, "Band path");
        self.right(
            self.w - 2,
            y,
            w - 10,
            text(&s["path"], "convention"),
            self.t.blue,
        );
        self.dim(x, y + 1, w, r.settings.route());
        self.pair(
            x,
            y + 3,
            w,
            17,
            "Analysis device",
            device(text(&s["execution"], "selected_device")),
        );
        self.line(
            x,
            y + 4,
            w,
            &format!("{} q points · {} modes", r.rows.len(), r.modes()),
            self.t.body.into(),
        );
        self.line(
            x,
            y + 5,
            w,
            &format!("{} segments · {} jumps", s["segments"], s["breaks"]),
            self.t.body.into(),
        );
        let step = if self.wide { 2 } else { 1 };
        let mut row = y + 5 + step;
        self.dim(x, row, w, "Frequency range (THz)");
        self.title(
            x,
            row + 1,
            w,
            &format!(
                "{:+.4} to {:+.4}",
                s["frequency_min"].as_f64().unwrap_or_default(),
                s["frequency_max"].as_f64().unwrap_or_default()
            ),
        );
        row += 2;
        self.dim(x, row, w, "Negative frequencies");
        self.dim(x, row + 1, w, "indicate imaginary modes.");
        self.line(x, row + 2, w, &warning(r), self.t.amber.into());
        row += 3 + u16::from(self.wide);
        if self.wide {
            self.rule(x, row, w);
            row += 1;
        }
        self.line(
            x,
            row,
            w,
            if a.remote {
                "Files saved on server"
            } else {
                "Files saved"
            },
            Style::default().fg(self.t.mint).bold(),
        );
        self.hit(x, row, w, ViewFiles);
        for file in [r.plot.as_ref().unwrap(), &r.csv] {
            row += 1;
            self.line(
                x,
                row,
                w,
                &tail(&file.display().to_string(), w),
                self.t.body.into(),
            );
            self.hit(x, row, w, ViewFiles);
        }
        self.action(x, b - 2 * step, w, Open, "o", true);
        self.action(x, b - step, w, ViewSamples, "s", true);
        self.action(x, b, w, a.edit_action(), "p", true);
        if self.wide && b >= row + 7 {
            self.action(x, b - 6, w, ViewFiles, "f", false);
        }
    }
    fn samples(&mut self, r: &Run) {
        let a = self.app;
        let s = &r.summary;
        let exec = &s["execution"];
        let sample = &r.rows[a.row];
        let y = self.top - 1;
        let b = self.h - 4;
        let split = ((u32::from(self.w) * 54 / 100) as u16).max(41);
        let w = split - 4;
        let x = split + 3;
        let rw = self.w - x - 2;
        let wide = self.wide;
        self.split(split, true);
        let title = if r.bands() {
            "Band samples"
        } else {
            r.settings.mode.name()
        };
        self.title(2, y, w, title);
        self.right(
            split - 2,
            y,
            w - 14,
            &format!("Row {} of {}", a.row + 1, r.rows.len()),
            self.t.mint,
        );
        let mut t = y + 1;
        if let Some(why) = a.previous() {
            self.line(
                2,
                t,
                w,
                &format!("Previous result · {why}"),
                self.t.amber.into(),
            );
            t += 1;
        }
        self.pair(
            2,
            t,
            w,
            10,
            "IFC file",
            &r.source.file.display().to_string(),
        );
        t += 1;
        if a.different_file() {
            if let Some(active) = &a.source {
                self.pair(2, t, w, 10, "Active", &active.file.display().to_string());
                t += 1;
            }
        }
        self.pair(
            2,
            t,
            w,
            17,
            "Analysis device",
            device(text(exec, "selected_device")),
        );
        t += 1;
        if wide {
            self.pair(
                2,
                t,
                w,
                17,
                "Fourier / solver",
                &format!(
                    "{} / {} · batch {}",
                    text(exec, "fourier"),
                    text(exec, "eigensolver"),
                    exec["batch"]
                ),
            );
            t += 1;
            self.pair(2, t, w, 17, r.settings.mode.field(), r.settings.route());
            t += 1;
        }
        self.rule(2, t, w);
        t += 1;
        if r.bands() {
            let index = sample[0].parse::<usize>().unwrap() + 1;
            self.title(2, t, 18, &format!("Segment {index} of {}", s["segments"]));
            let label = if &sample[1] == "1" && a.row > 0 {
                format!("Jump from {} to {}", &r.rows[a.row - 1][2], &sample[2])
            } else {
                sample[2].to_string()
            };
            self.right(split - 2, t, w - 15, &label, self.t.body);
            t += 1;
            let distance = if a.exact {
                sample[3].to_string()
            } else {
                rounded(&sample[3], false)
            };
            self.pair(2, t, w, 10, "Distance", &format!("{distance} Å⁻¹"));
            t += 1;
        }
        if wide {
            t += 1;
        }
        self.dim(
            2,
            t,
            w,
            if a.exact {
                "Fractional q · Full precision"
            } else {
                "Fractional q · Rounded values"
            },
        );
        t += 1;
        let q = r.start() - 3;
        if a.exact {
            for (i, label) in ["qx", "qy", "qz"].into_iter().enumerate() {
                self.pair(2, t, w, 5, label, &sample[q + i]);
                t += 1;
            }
        } else {
            self.title(
                2,
                t,
                w,
                &(q..q + 3)
                    .map(|i| rounded(&sample[i], false))
                    .collect::<Vec<_>>()
                    .join("   "),
            );
            t += 1;
        }
        if wide {
            t += 1;
        }
        if t + 5 <= b || !a.exact {
            self.action(2, t, 15, GoTo, "g", false);
            self.action(19, t, w - 17, a.edit_action(), "p", false);
            t += 1;
        }
        if t + 5 <= b {
            self.rule(2, t, w);
            t += 1;
        }
        self.line(
            2,
            t,
            w,
            if a.remote {
                "Files saved on server"
            } else {
                "Files saved"
            },
            Style::default().fg(self.t.mint).bold(),
        );
        self.hit(2, t, w, ViewFiles);
        t += 1;
        for path in r.plot.iter().chain([&r.csv]) {
            self.line(
                2,
                t,
                w,
                &tail(&path.display().to_string(), w),
                self.t.body.into(),
            );
            self.hit(2, t, w, ViewFiles);
            t += 1;
        }
        if let Some(plot) = &r.plot {
            if picture::svg(plot) && !a.has_preview() && t < b {
                self.dim(2, t, w, "Inline images unavailable.");
                t += 1;
            }
            if t <= b {
                self.action(2, t, 17, Open, "o", false);
                if a.has_preview() {
                    self.action(20, t, w - 18, ViewFigure, "v", false);
                } else {
                    self.action(20, t, w - 18, ViewFiles, "f", false);
                }
            }
        }
        if wide && t + 1 < b {
            self.action(2, b - 1, w, Precision, " ", true);
        }
        let notes = warning(r);
        let end = if wide { b - 3 } else { b };
        let capacity = (end - y - 3 - u16::from(!notes.is_empty())) as usize;
        self.layout.rank_limit = Some(r.modes().saturating_sub(capacity));
        let offset = a.rank.min(r.modes().saturating_sub(capacity));
        self.dim(x, y, 14, "Rank");
        self.right(self.w - 2, y, rw - 6, "Frequency (THz)", self.t.muted);
        if r.modes() > capacity {
            self.dim(x + 5, y, rw - 21, "↑↓");
        }
        self.rule(x, y + 1, rw);
        for (j, i) in (offset..r.modes()).take(capacity).enumerate() {
            let val = &sample[r.start() + i];
            let freq = if a.exact {
                val.to_string()
            } else {
                rounded(val, true)
            };
            self.right(
                x + 3,
                y + 2 + j as u16,
                3,
                &(i + 1).to_string(),
                self.t.muted,
            );
            self.right(self.w - 2, y + 2 + j as u16, rw - 5, &freq, self.t.body);
        }
        if !notes.is_empty() {
            self.line(x, end - 2, rw, &notes, self.t.amber.into());
        }
        self.dim(x, end - 1, rw, "Negative frequencies indicate");
        self.dim(x, end, rw, "imaginary modes.");
        if wide {
            self.dim(x, b - 1, rw, "Ranks can change at a crossing.");
            self.dim(x, b, rw, "↑↓ Scroll ranks   ·   l View log");
        }
    }
}
