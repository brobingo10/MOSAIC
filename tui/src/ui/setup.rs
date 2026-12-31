use super::*;
impl Canvas<'_, '_> {
    pub(super) fn setup(&mut self) {
        let a = self.app;
        let p = &a.picker;
        let (y, b) = (self.top, self.bottom);
        let step = if self.wide { 4 } else { 3 };
        let x = (self.w / 3).clamp(31, 42);
        self.split(x, true);
        self.title(
            2,
            y,
            x - 3,
            if self.wide {
                "How would you like to start?"
            } else {
                "Start here"
            },
        );
        for (i, (act, note)) in [
            (Ifc, "Interatomic force constants"),
            (Structure, "Build IFCs with a model"),
            (Example, "La₂IrPt · No model needed"),
        ]
        .into_iter()
        .enumerate()
        {
            let r = y + step - 1 + step * i as u16;
            self.action(2, r, x - 3, act, " ", true);
            self.dim(3, r + 1, x - 4, note);
            self.hit(2, r + 1, x - 3, act);
        }
        self.rule(2, b - 5, x - 4);
        self.dim(
            2,
            b - 4,
            x - 4,
            if a.env.python {
                "Python interpreter"
            } else {
                "MOSAIC executable"
            },
        );
        self.line(
            2,
            b - 3,
            x - 4,
            &tail(&a.env.program.display().to_string(), x - 4),
            self.t.body.into(),
        );
        self.action(2, b, x - 3, Environment, "e", false);
        let left = x + 3;
        let w = self.w - left - 3;
        self.title(
            left,
            y,
            w,
            if p.structure {
                "Choose a periodic structure"
            } else {
                "Choose an IFC file or plot"
            },
        );
        self.right(
            self.w - 3,
            y,
            12,
            if p.structure {
                "All files"
            } else {
                "npz svg png"
            },
            self.t.blue,
        );
        self.dim(
            left,
            y + 2,
            w - 17,
            &tail(&p.folder.display().to_string(), w - 17),
        );
        self.action(self.w - 18, y + 2, 17, Filter, "/", false);
        self.rule(left, y + 3, w);
        let items = p.visible(a.filter());
        if a.filter().is_empty() {
            self.dim(left + 1, y + 4, w, "File name");
        } else {
            self.dim(left + 1, y + 4, w - 6, &format!("Filter  {}", a.filter()));
        }
        self.right(self.w - 4, y + 4, 8, "Size", self.t.muted);
        let start = y + if self.wide { 6 } else { 5 };
        let sep = b - if self.wide { 7 } else { 4 };
        let spacing = if self.wide { 2 } else { 1 };
        let count = ((sep - start) / spacing).max(1) as usize;
        let index = if a.editor.as_ref().is_some_and(|e| e.field == Filter) {
            0
        } else {
            p.index
        };
        let offset = index
            .saturating_sub(count / 2)
            .min(items.len().saturating_sub(count));
        for (i, e) in items.iter().enumerate().skip(offset).take(count) {
            let label = if e.name == ".." {
                "Parent folder".into()
            } else if e.folder {
                "Folder".into()
            } else {
                bytes(e.bytes)
            };
            self.row(
                left - 1,
                start + spacing * (i - offset) as u16,
                w + 2,
                Files,
                i,
                &e.name,
                &label,
            );
        }
        if items.is_empty() {
            self.dim(left, start, w, "No matches. Clear the filter with /.");
        } else if !p.structure && !items.iter().any(|e| !e.folder) && items.len() < count {
            self.dim(
                left,
                start + spacing * items.len() as u16,
                w,
                "No IFCs or plots here. Try the example.",
            );
        }
        self.rule(left, sep, w);
        if let Some(e) = items.get(index) {
            self.dim(left, sep + 1, w, &tail(&e.path.display().to_string(), w));
        }
        if self.wide {
            self.dim(
                left,
                sep + 4,
                w,
                if p.structure {
                    "Next, select a folder of local models."
                } else if p
                    .current()
                    .is_some_and(|e| !e.folder && crate::picture::supported(&e.path))
                {
                    "Open this saved plot without recalculating."
                } else {
                    "Next, choose a phonon calculation. No model needed."
                },
            );
        }
        if !items.is_empty() {
            self.action(left - 1, b, w - 20, Files, " ", false);
        }
        self.action(self.w - 22, b, 22, PathEntry, "o", true);
    }
    pub(super) fn models(&mut self) {
        let app = self.app;
        let (y, b) = (self.top, self.bottom);
        let folder = app
            .folder
            .as_ref()
            .map(|p| p.display().to_string())
            .or_else(|| env::var("MOSAIC_MODEL_DIR").ok())
            .unwrap_or_else(|| "MOSAIC default".into());
        let cell = app.cell.as_ref().unwrap().display().to_string();
        if app.screen == Library {
            self.title(3, y, 40, "Local models");
            self.pair(3, y + 3, self.w - 6, 18, "Structure", &cell);
            self.pair(3, y + 5, self.w - 6, 18, "Model folder", &folder);
            self.rule(3, y + 7, self.w - 6);
            self.dim(
                3,
                y + 9,
                self.w - 6,
                "List models in this folder and subfolders without loading them.",
            );
            self.action(3, b - 2, 30, Folder, "d", true);
            if app.can_save_folder() {
                self.action(32, b - 2, 28, SaveFolder, "s", false);
            }
            self.action(3, b, 28, Scan, "r", true);
            self.action(32, b, 28, Environment, "e", false);
            return;
        }
        let split = ((u32::from(self.w) * 37 / 100) as u16).clamp(29, 48);
        let x = split + 2;
        let w = self.w - x - 2;
        let lw = split - 4;
        self.split(split, true);
        self.title(2, y, lw, "Local models");
        self.dim(2, y + 2, lw, &tail(&folder, lw));
        let model = if app.screen == Models {
            self.action(2, y + 4, lw, Filter, "/", false);
            let entries = app.models();
            self.right(
                split - 2,
                y,
                lw - 13,
                &entries.len().to_string(),
                self.t.muted,
            );
            if !app.filter().is_empty() {
                self.dim(2, y + 5, lw, &format!("Filter  {}", app.filter()));
            } else {
                self.rule(2, y + 5, lw);
            }
            let n = (b - y - 10).max(1) as usize;
            let index = if app.editor.as_ref().is_some_and(|e| e.field == Filter) {
                0
            } else {
                app.model_index
            };
            let start = index
                .saturating_sub(n / 2)
                .min(entries.len().saturating_sub(n));
            for (i, v) in entries.iter().enumerate().skip(start).take(n) {
                self.row(
                    1,
                    y + 6 + (i - start) as u16,
                    lw + 2,
                    Model,
                    i,
                    v["display_name"].as_str().unwrap_or(text(v, "model_id")),
                    "",
                );
            }
            self.action(2, b - 2, lw + 1, Scan, "r", false);
            entries.get(index).copied()
        } else {
            let s = app.selection.as_ref().unwrap();
            self.title(2, y + 4, lw, text(&s.model, "display_name"));
            self.pair(2, y + 6, lw, 9, "Family", text(&s.model, "family"));
            self.pair(2, y + 8, lw, 9, "Format", text(&s.model, "format"));
            self.action(2, b - 2, lw + 1, ModelInfo, "i", false);
            Some(&s.model)
        };
        self.action(2, b - 3, lw + 1, Folder, "d", false);
        self.action(2, b, lw + 1, Environment, "e", false);
        let Some(m) = model else {
            self.title(x, y, w, "No matching models");
            self.dim(x, y + 2, w, "Change the filter or choose another folder.");
            return;
        };
        let name = m["display_name"].as_str().unwrap_or(text(m, "model_id"));
        let source = if m["authorization"] == "catalogued" {
            "Model catalog"
        } else if m["sha256_kind"] == "bundle" {
            "Local bundle"
        } else {
            "Local file"
        };
        let file = m["paths"][0].as_str().unwrap_or(name);
        let architecture = text(m, "architecture");
        let needs_input = matches!(architecture, "required" | "unsupported");
        let compact = app.screen == Configure && needs_input;
        let step = if self.wide && self.h >= 34 && !compact {
            2
        } else {
            1
        };
        let col = if self.wide { 18 } else { 15 };
        let mut t = y + step + 1;
        self.title(
            x,
            y,
            w,
            if app.screen == Models {
                name
            } else {
                "Build settings"
            },
        );
        if !compact || self.wide {
            self.pair(x, t, w, col, "Structure", &cell);
            t += step;
            if app.screen == Configure {
                self.pair(x, t, w, col, "Model file", file);
                t += step;
            }
        }
        if app.screen == Models {
            self.pair(x, t, w, col, "Family", text(m, "family"));
            t += step;
            self.pair(x, t, w, col, "Format", text(m, "format"));
            t += step;
            self.pair(x, t, w, col, "Recognition", text(m, "recognition"));
            t += step;
        }
        let runtime = if app.screen == Models
            && app.automatic()
            && m["family"].is_string()
            && architecture != "unsupported"
        {
            "Auto · choose model to check".into()
        } else if m["runtime"] == "missing" {
            format!("Missing {}", list(m, "missing_dependencies"))
        } else if let Some(v) = m["packages"]["mace-torch"].as_str() {
            format!("mace-torch {v} installed")
        } else {
            text(m, "runtime").into()
        };
        if !compact || self.wide {
            self.pair(x, t, w, col, "Runtime", &runtime);
            t += step;
        }
        self.pair(x, t, w, col, "Source", source);
        t += step;
        if needs_input {
            self.pair(x, t, w, col, "Architecture", architecture);
            t += step;
        } else if app.screen == Models || self.wide {
            self.pair(x, t, w, col, "Compatibility", "Checked during planning");
            t += step;
        }
        self.rule(x, t, w);
        t += 1;
        if app.screen == Models {
            self.pair(x, t, w, col, "File", file);
            if needs_input && t + 2 < b {
                let message = if architecture == "unsupported" {
                    "Unsupported export · i for details"
                } else if m["format"] == "nequip-legacy-state"
                    || m["metadata"]["layout"] == "nequip-legacy-state"
                {
                    "Use a matching NequIP template · i for details"
                } else {
                    "Supply a JSON config or template."
                };
                self.line(x, t + 2, w, message, self.t.amber.into());
            } else if t + 3 < b {
                self.dim(x, t + 3, w, "Choose settings before loading weights.");
            }
            self.action(x, b, 21, Model, " ", false);
            self.action(x + 22, b, w - 22, ModelInfo, "i", false);
        } else {
            let s = app.selection.as_ref().unwrap();
            let head = s
                .head_index()
                .map(|i| format!("{}  {}/{}", s.heads[i], i + 1, s.heads.len()));
            let n = app.sections()[0].len() as u16 + u16::from(s.heads.len() == 1);
            let interval = if t + n * 2 <= b - 2 { 2 } else { 1 };
            for (i, (_, label)) in VARIANTS.iter().enumerate() {
                if i == HEAD && s.heads.len() == 1 {
                    self.pair(x, t, w, col, label, &s.heads[0]);
                    t += interval;
                    continue;
                }
                if s.supports(i) {
                    self.field(
                        x - 1,
                        t,
                        w + 1,
                        col + 1,
                        Variant(i),
                        label,
                        match i {
                            CONFIG | TEMPLATE => fallback(&s.choices[i], "Choose one file"),
                            HEAD if s.heads.len() > 1 => head.as_deref().unwrap_or("Select a head"),
                            HEAD => fallback(&s.choices[i], "Auto on load"),
                            _ => fallback(&s.choices[i], "Model default"),
                        },
                        i == HEAD && s.heads.len() > 1,
                    );
                    t += interval;
                }
            }
            self.field(
                x - 1,
                t,
                w + 1,
                col + 1,
                BuildDevice,
                "Build device",
                &s.device,
                app.can_switch(BuildDevice),
            );
            t += interval;
            self.field(
                x - 1,
                t,
                w + 1,
                col + 1,
                Acceleration,
                "Acceleration",
                if s.acceleration == "cuda" {
                    "CUDA kernels only"
                } else {
                    &s.acceleration
                },
                true,
            );
            t += interval;
            self.field(
                x - 1,
                t,
                w + 1,
                col + 1,
                Destination,
                "IFC file",
                &s.output.display().to_string(),
                false,
            );
            self.line(
                x,
                b - 2,
                w,
                "Loading a model can run code.",
                self.t.amber.into(),
            );
            if self.wide {
                self.dim(
                    x,
                    b - 1,
                    w,
                    "Planning checks the structure without building IFCs.",
                );
            }
            self.action(x, b, w, PlanBuild, " ", true);
        }
    }
    pub(super) fn build(&mut self) {
        let app = self.app;
        let plan = app.plan.as_ref().unwrap();
        let sel = &plan.selection;
        let p = &plan.report;
        let done = app.screen == Built;
        let v = if done { app.built.as_ref().unwrap() } else { p };
        let split = (self.w / 3).clamp(27, 42);
        let (y, b) = (self.top, self.bottom);
        let step = if self.wide { 2 } else { 1 };
        let x = split + 3;
        let w = self.w - x - 2;
        self.split(split, true);
        self.title(2, y, split - 4, "Build settings");
        let variants = if v["variant"].as_object().is_some_and(|o| !o.is_empty()) {
            v["variant"]
                .as_object()
                .unwrap()
                .iter()
                .map(|(k, v)| format!("{k} {}", v.as_str().unwrap_or("custom")))
                .collect::<Vec<_>>()
                .join(", ")
        } else {
            "Model default".to_string()
        };
        let mut t = y + step + 1;
        for (label, value) in [
            ("Structure", sel.cell.display().to_string()),
            ("Model", text(&sel.model, "display_name").to_string()),
            ("Variant", variants),
            ("Build device", device(&sel.device).into()),
            ("Acceleration", sel.acceleration.clone()),
        ] {
            self.dim(2, t, split - 4, label);
            self.line(
                2,
                t + 1,
                split - 4,
                &tail(&value, split - 4),
                self.t.body.into(),
            );
            t += step + 1;
        }
        self.action(2, b, split - 3, ViewFiles, "f", false);
        self.title(x, y, w, if done { "IFC file saved" } else { "Build plan" });
        if !done {
            self.right(self.w - 2, y, 20, "Ready to build", self.t.mint);
        }
        let mut row = y + step + 1;
        let col = 21;
        let kind = text(v, "execution_kind");
        self.pair(x, row, w, col, "Planned engine", text(p, "planned_engine"));
        row += step;
        if done {
            self.pair(x, row, w, col, "Actual engine", text(v, "actual_engine"));
            row += step;
            self.pair(
                x,
                row,
                w,
                col,
                "Build device used",
                device(text(v, "device")),
            );
            row += step;
            self.pair(
                x,
                row,
                w,
                col,
                "Translations",
                &v["diagnostics"]["translations"].to_string(),
            );
            row += step;
        } else {
            let execution = match kind {
                "ordinary_cuda" => "PyTorch on GPU",
                "specialized_cuda" => "Specialized CUDA",
                "cpu" => "CPU",
                other => other,
            };
            self.pair(x, row, w, col, "Execution", execution);
            row += step;
            self.pair(
                x,
                row,
                w,
                col,
                "Atoms / edges",
                &format!("{} / {}", v["atoms"], v["edges"]),
            );
            row += step;
        }
        if let Some(reason) = v["fallback_reason"]
            .as_str()
            .or_else(|| v["mace_fallback"].as_str())
        {
            // A kernel eligibility refusal can still leave the build on CUDA.
            let label = if kind == "ordinary_cuda" {
                "Optimization skipped"
            } else {
                "Fallback"
            };
            for s in wrap(&format!("{label} · {reason}"), w).iter().take(2) {
                self.line(x, row, w, s, self.t.amber.into());
                row += 1;
            }
        } else if let Some(method) = v["optimization"].as_str() {
            self.pair(x, row, w, col, "Optimization", method);
            row += 1;
        }
        self.rule(x, row, w);
        row += step;
        if !done {
            self.title(x, row, w, "Estimated memory");
            row += step;
            let mem = &v["memory"];
            for (label, key) in [
                ("Padded IFC table", "output_bytes"),
                ("GPU memory check", "admission_bytes"),
            ] {
                if let Some(amount) = mem[key].as_u64() {
                    self.pair(x, row, w, col, label, &bytes(amount));
                    row += 1;
                }
            }
            self.dim(x, row, w, "File size and peak memory use can differ.");
        } else if let Some(force) = v["diagnostics"]["fmax_eV_A"].as_f64() {
            self.pair(x, row, w, col, "Maximum force", &format!("{force:.4} eV/Å"));
        }
        self.dim(
            x,
            b - 3,
            w,
            if done { "Saved to" } else { "Save IFC file to" },
        );
        self.line(
            x,
            b - 2,
            w,
            &tail(&sel.output.display().to_string(), w),
            self.t.body.into(),
        );
        self.action(x, b, 21, if done { PhononsTab } else { Build }, " ", true);
        self.action(
            x + 22,
            b,
            w - 22,
            if done { Log } else { EditBuild },
            if done { "l" } else { "b" },
            false,
        );
    }
}
