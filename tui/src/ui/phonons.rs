use super::*;
impl Canvas<'_, '_> {
    pub(super) fn phonons(&mut self) {
        let a = self.app;
        let s = &a.settings;
        let Some(src) = &a.source else {
            self.title(
                3,
                self.top,
                self.w - 6,
                "Open an IFC file in Setup to calculate phonons.",
            );
            self.action(3, self.top + 3, 24, Ifc, " ", true);
            self.action(30, self.top + 3, 26, Example, " ", true);
            return;
        };
        let file = src.file.display().to_string();
        let y = self.top;
        let b = self.bottom;
        let wide = self.wide;
        if a.screen == Advanced {
            self.title(3, y, 40, "Advanced settings");
            self.right(self.w - 3, y, self.w - 40, &file, self.t.muted);
            self.rule(3, y + 1, self.w - 6);
            let mut row = y + 3;
            for field in &a.sections()[0] {
                let (label, value, note) = match *field {
                    Symprec => (
                        "Symmetry tolerance (Å)",
                        s.symprec.as_str(),
                        "Used when generating an automatic band path.",
                    ),
                    Batch => (
                        "Maximum batch",
                        fallback(&s.batch, "Default"),
                        "Maximum number of waves per batch. Clear for the MOSAIC default.",
                    ),
                    Fourier => (
                        "Fourier location",
                        device(&s.fourier),
                        "CPU assembly can be paired with a CUDA solve.",
                    ),
                    _ => (
                        "Workspace (bytes)",
                        fallback(&s.workspace, "Default"),
                        "CUDA working buffers only. Total process memory may be larger.",
                    ),
                };
                self.field(
                    2,
                    row,
                    self.w - 5,
                    28,
                    *field,
                    label,
                    value,
                    *field == Fourier,
                );
                self.dim(4, row + 1, self.w - 7, note);
                row += if wide { 4 } else { 3 };
            }
            self.action(3, b, 22, Back, " ", true);
            return;
        }
        let x = if wide {
            (self.w / 3).clamp(33, 43) + 3
        } else {
            2
        };
        let w = self.w - x - 3;
        let col = 26;
        if wide {
            self.split(x - 3, true);
            self.title(3, y, x - 7, "Analysis type");
            for (i, m) in Mode::ALL.into_iter().enumerate() {
                let row = y + 3 + 4 * i as u16;
                let active = a.focus == Kind(m);
                if active {
                    self.fill(2, row, x - 7, 1, self.t.focus);
                    self.put(2, row, "›", self.t.mint);
                }
                self.line(
                    4,
                    row,
                    x - 8,
                    m.name(),
                    Style::default()
                        .fg(if m == s.mode || active {
                            self.t.mint
                        } else {
                            self.t.body
                        })
                        .bold(),
                );
                self.dim(
                    4,
                    row + 1,
                    x - 8,
                    [
                        "Frequencies along a path",
                        "Fractional coordinates",
                        "Regular grid · CPU only",
                    ][i],
                );
                self.hit(2, row, x - 7, Kind(m));
                self.hit(2, row + 1, x - 7, Kind(m));
            }
            self.rule(3, b - 6, x - 9);
            self.dim(3, b - 5, x - 9, "IFC file");
            self.title(3, b - 4, x - 9, &tail(&file, x - 9));
            self.dim(
                3,
                b - 2,
                x - 9,
                &format!(
                    "Build device {}",
                    device(src.device.as_deref().unwrap_or("unrecorded"))
                ),
            );
            self.action(3, b, x - 8, ViewFiles, "f", false);
        }
        self.title(x + 1, y, 24, s.mode.name());
        let tag = if src.example {
            "La₂IrPt  ·  Example"
        } else {
            "No model needed"
        };
        self.right(self.w - 3, y, w - 26, tag, self.t.muted);
        if !wide {
            self.pair(x + 1, y + 2, w - 1, col - 1, "IFC file", &file);
            self.rule(x + 1, y + 3, w - 1);
            let selected = if let Kind(m) = a.focus { m } else { s.mode };
            self.field(
                x,
                y + 4,
                w,
                col,
                Kind(selected),
                "Analysis type",
                selected.name(),
                true,
            );
        }
        let step = if wide && (self.h >= 32 || s.auto) {
            2
        } else {
            1
        };
        let mut row = y + if wide { 3 } else { 5 };
        match s.mode {
            Mode::Bands => {
                self.field(
                    x,
                    row,
                    w,
                    col,
                    BandPath,
                    "Band path",
                    if s.auto { "Automatic" } else { "Manual" },
                    true,
                );
                row += step;
                if !s.auto {
                    self.dim(x + 2, row, w - 2, &s.path);
                    self.hit(x, row, w, BandPath);
                    row += 1;
                    if wide {
                        self.dim(
                            x + 2,
                            row,
                            w - 2,
                            "Fractional q coordinates · | marks a jump",
                        );
                        row += 1;
                    }
                }
                self.field(
                    x,
                    row,
                    w,
                    col,
                    Intervals,
                    "Intervals per segment",
                    &s.intervals,
                    false,
                );
            }
            Mode::Point => self.field(x, row, w, col, Point, "Fractional q point", &s.q, false),
            Mode::Mesh => self.field(x, row, w, col, Mesh, "Mesh dimensions", &s.mesh, false),
        }
        row += step;
        if s.mode == Mode::Mesh {
            self.pair(
                x + 2,
                row,
                w - 2,
                col - 2,
                "Analysis device",
                "CPU only · FFT",
            );
        } else {
            self.field(
                x,
                row,
                w,
                col,
                Device,
                "Analysis device",
                &s.device,
                a.can_switch(Device),
            );
        }
        row += step;
        self.action(x, row, w, More, "+", false);
        row += step;
        self.rule(x + 1, row, w - 1);
        row += step;
        self.field(
            x,
            row,
            w,
            col,
            Output,
            "Save to folder",
            &a.output.display().to_string(),
            false,
        );
        row += step;
        self.field(
            x,
            row,
            w,
            col,
            Stem,
            "Frequencies (CSV)",
            &format!("{}.csv", a.stem),
            false,
        );
        if s.mode == Mode::Bands {
            row += step;
            let plot = s
                .extension()
                .map(|ext| format!("{}.{ext}", a.stem))
                .unwrap_or_else(|| "CSV only".into());
            self.field(x, row, w, col, Plot, "Figure", &plot, true);
        }
        let button = b.max(row + 1);
        let n = self.action(x, button, w, Calculate, " ", true);
        let hint = if !s.auto && s.mode == Mode::Bands && !wide {
            "Fractional q · | marks a jump"
        } else {
            "The IFC file stays unchanged."
        };
        if wide && row + 2 < button {
            self.dim(x + 1, button - 2, w - 1, hint);
        } else {
            self.dim(x + n + 3, button, w - n - 3, hint);
        }
    }
}
