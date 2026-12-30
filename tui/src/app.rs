use crate::{
    analysis::{self, file_stem, unique, Mode, Run, Settings, Source},
    backend::{Backend, Job, Progress, Refusal},
    models::{self, list, text, Plan, Selection, VARIANTS},
    picker::{absolute, Picker},
};
use anyhow::{bail, ensure, Context, Result};
use crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use serde_json::Value;
use std::{
    env,
    path::{Path, PathBuf},
    process::Command,
    time::{Duration, Instant},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Screen {
    Setup,
    Library,
    Models,
    Configure,
    Forecast,
    Built,
    Phonons,
    Advanced,
    Figure,
    Samples,
}
use Screen::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    SetupTab,
    PhononsTab,
    ResultsTab,
    Files,
    Ifc,
    Structure,
    Example,
    PathEntry,
    Filter,
    Environment,
    Folder,
    Scan,
    Model,
    ModelInfo,
    Variant(usize),
    Pin,
    BuildDevice,
    Acceleration,
    Destination,
    PlanBuild,
    EditBuild,
    Build,
    Kind(Mode),
    BandPath,
    Intervals,
    Point,
    Mesh,
    Device,
    More,
    Symprec,
    Batch,
    Fourier,
    Workspace,
    Output,
    Stem,
    Plot,
    Calculate,
    Precision,
    GoTo,
    EditResult,
    UseFile,
    ViewFiles,
    ViewSamples,
    ViewFigure,
    Open,
    ConfirmOpen,
    CsvOnly,
    Log,
    Help,
    Cancel,
    Keep,
    Stop,
    Back,
    Quit,
}
use Action::*;

pub struct Editor {
    pub field: Action,
    pub value: String,
    pub cursor: usize,
    pub all: bool,
}
impl Editor {
    fn new(field: Action, value: String) -> Self {
        Self {
            field,
            cursor: value.len(),
            value,
            all: true,
        }
    }
    pub fn insert(&mut self, s: &str) {
        if self.all {
            self.value.clear();
            self.cursor = 0;
            self.all = false;
        }
        let s: String = s.chars().filter(|c| !c.is_control()).collect();
        self.value.insert_str(self.cursor, &s);
        self.cursor += s.len();
    }
    fn key(&mut self, k: KeyEvent) {
        use KeyCode::*;
        let prev = self.value[..self.cursor]
            .char_indices()
            .next_back()
            .map(|(i, _)| i)
            .unwrap_or(0);
        let next = self.cursor
            + self.value[self.cursor..]
                .chars()
                .next()
                .map_or(0, char::len_utf8);
        match k.code {
            Char('a') if k.modifiers.contains(KeyModifiers::CONTROL) => {
                self.all = true;
                return;
            }
            Char('u') if k.modifiers.contains(KeyModifiers::CONTROL) => {
                self.all = true;
                self.insert("");
            }
            Char(c)
                if !k
                    .modifiers
                    .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) =>
            {
                self.insert(&c.to_string())
            }
            Backspace | Delete if self.all => self.insert(""),
            Backspace => {
                self.value.drain(prev..self.cursor);
                self.cursor = prev;
            }
            Delete => {
                self.value.drain(self.cursor..next);
            }
            Left => self.cursor = prev,
            Right => self.cursor = next,
            Home => self.cursor = 0,
            End => self.cursor = self.value.len(),
            _ => return,
        }
        self.all = false;
    }
}

pub struct Panel {
    pub title: String,
    pub body: String,
    pub choices: Vec<Action>,
    pub scroll: usize,
    pub selected: usize,
    pub warning: bool,
}

pub enum Done {
    Loaded(Source),
    Version(Backend, String),
    Inventory(PathBuf, Vec<Value>),
    Planned(Plan),
    Saved(Value),
    Result(Run),
    Viewer,
}
pub struct Work {
    pub job: Job<(Done, String)>,
    pub action: Action,
}
impl Work {
    pub fn what(&self) -> &'static str {
        match self.action {
            Calculate => "calculation",
            PlanBuild => "plan",
            Build => "build",
            Scan => "scan",
            Open => "viewer",
            _ => "request",
        }
    }
}

pub struct App {
    pub env: Backend,
    pub version: String,
    pub screen: Screen,
    pub focus: Action,
    history: Vec<(Screen, Action)>,
    pub picker: Picker,
    pub source: Option<Source>,
    pub settings: Settings,
    pub output: PathBuf,
    pub stem: String,
    pub cell: Option<PathBuf>,
    pub folder: Option<PathBuf>,
    pub entries: Vec<Value>,
    pub model_index: usize,
    pub model_filter: String,
    pub selection: Option<Selection>,
    pub plan: Option<Plan>,
    pub built: Option<Value>,
    pub run: Option<Run>,
    pub row: usize,
    pub rank: usize,
    pub exact: bool,
    pub kitty: bool,
    pub remote: bool,
    pub editor: Option<Editor>,
    pub panels: Vec<Panel>,
    pub work: Option<Work>,
    pub notice: String,
    pub last_log: String,
    plan_log: String,
    build_log: String,
    pub quit: bool,
    pub last_enter: Option<Instant>,
}

fn cycle(current: &str, values: &[&str], delta: i32) -> String {
    let i = values.iter().position(|v| *v == current).unwrap_or(0);
    values[(i as i32 + delta).rem_euclid(values.len() as i32) as usize].into()
}
fn move_index(i: &mut usize, len: usize, by: i32) {
    *i = i
        .saturating_add_signed(by as isize)
        .min(len.saturating_sub(1));
}
fn triple(value: &str, mesh: bool) -> Result<String> {
    let items: Vec<_> = value
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|s| !s.is_empty())
        .collect();
    if mesh {
        ensure!(
            items.len() == 3
                && items
                    .iter()
                    .all(|s| s.parse::<usize>().is_ok_and(|n| n > 0)),
            "Enter three positive mesh sizes, e.g. 8 8 8."
        );
    } else {
        ensure!(
            items.len() == 3
                && items
                    .iter()
                    .all(|s| s.parse::<f64>().is_ok_and(f64::is_finite)),
            "Enter three fractional coordinates, e.g. 0 .375 .3125."
        );
    }
    Ok(items.join(" "))
}

impl App {
    pub fn new(
        env: Backend,
        output: PathBuf,
        folder: Option<PathBuf>,
        kitty: bool,
    ) -> Result<Self> {
        let cwd = env::current_dir()?;
        let mut picker = Picker::new(cwd.clone());
        let focus = if picker.load(&cwd, false).unwrap_or(false) {
            Files
        } else {
            Example
        };
        Ok(Self {
            env,
            version: String::new(),
            screen: Setup,
            focus,
            history: vec![],
            picker,
            source: None,
            settings: Settings::default(),
            output,
            stem: "bands".into(),
            cell: None,
            folder,
            entries: vec![],
            model_index: 0,
            model_filter: String::new(),
            selection: None,
            plan: None,
            built: None,
            run: None,
            row: 0,
            rank: 0,
            exact: false,
            kitty,
            remote: ["SSH_CONNECTION", "SSH_TTY", "SSH_CLIENT"]
                .iter()
                .any(|s| env::var_os(s).is_some()),
            editor: None,
            panels: vec![],
            work: None,
            notice: String::new(),
            last_log: String::new(),
            plan_log: String::new(),
            build_log: String::new(),
            quit: false,
            last_enter: None,
        })
    }

    fn show(&mut self, page: Screen, focus: Action) {
        if self.screen != page {
            if self.history.len() >= 48 {
                self.history.remove(0);
            }
            self.history.push((self.screen, self.focus));
        }
        self.screen = page;
        self.focus = focus;
    }
    fn back(&mut self) {
        if self.panels.pop().is_some() {
            return;
        }
        if self.work.is_some() {
            self.activate(Cancel);
            return;
        }
        while let Some((page, focus)) = self.history.pop() {
            if (page == Forecast && self.plan.is_none())
                || (page == Built && self.built.is_none())
                || (page == Configure && (self.selection.is_none() || self.entries.is_empty()))
                || (page == Models && self.entries.is_empty())
                || (page == Figure && !self.has_preview())
            {
                continue;
            }
            self.screen = page;
            self.focus = focus;
            self.normalize_focus();
            return;
        }
        self.screen = Setup;
        self.focus = if self.picker.current().is_some() {
            Files
        } else {
            Example
        };
    }

    fn panel(&mut self, title: &str, body: impl Into<String>, choices: Vec<Action>, warning: bool) {
        self.panels.push(Panel {
            title: title.into(),
            body: body.into(),
            choices,
            selected: 0,
            scroll: 0,
            warning,
        });
    }
    pub fn current(&self) -> Action {
        self.panels
            .last()
            .map(|p| p.choices[p.selected])
            .unwrap_or(if self.work.is_some() {
                if self.focus == Log {
                    Log
                } else {
                    Cancel
                }
            } else {
                self.focus
            })
    }
    pub fn label(&self, a: Action) -> String {
        match a {
            SetupTab => "Go to Setup",
            PhononsTab => "Go to Phonons",
            ResultsTab => "Go to Results",
            Files if self.picker.current().is_none() => "Enter file path",
            Files if self.picker.current().is_some_and(|f| f.folder) => "Open folder",
            Files if self.picker.structure => "Choose structure",
            Files | Ifc => "Open IFC file",
            Structure => "Start from a structure",
            Example => "Try the example",
            PathEntry => "Enter file path",
            Filter if self.screen == Models => "Filter models",
            Filter => "Filter files",
            Environment => "Change environment",
            Folder => "Change model folder",
            Scan => "Scan model folder",
            Model => "Choose model",
            ModelInfo => "View model details",
            Variant(i) => return format!("Edit {}", VARIANTS[i].1.to_lowercase()),
            Pin => "Enter trusted SHA-256",
            BuildDevice => "Change build device",
            Acceleration => "Change acceleration",
            Destination => "Edit IFC file path",
            PlanBuild => "Load model and plan the build",
            EditBuild => "Edit build settings",
            Build => "Build IFCs",
            Kind(m) => return format!("Choose {}", m.name()),
            BandPath => "Edit band path",
            Intervals => "Edit intervals",
            Point => "Edit q point",
            Mesh => "Edit mesh",
            Device => "Change analysis device",
            More => "Advanced settings",
            Symprec => "Edit symmetry tolerance",
            Batch => "Edit batch size",
            Fourier => "Change Fourier location",
            Workspace => "Edit workspace",
            Output => "Edit output folder",
            Stem => "Edit file name",
            Plot => "Change figure format",
            Calculate => self.settings.mode.action(),
            Precision if self.exact => "Show rounded values",
            Precision => "Show full precision",
            GoTo => "Go to row",
            EditResult => self
                .run
                .as_ref()
                .map_or(self.settings.mode, |r| r.settings.mode)
                .edit(),
            UseFile => "Use this IFC file",
            ViewFiles => "View files",
            ViewSamples => "View samples",
            ViewFigure => "View figure",
            Open | ConfirmOpen => "Open figure",
            CsvOnly => "Switch to CSV only",
            Log => "View log",
            Help => "Help",
            Cancel | Stop => {
                return format!(
                    "Cancel {}",
                    self.work.as_ref().map_or("request", Work::what)
                )
            }
            Keep => "Keep running",
            Back => "Back",
            Quit => "Quit",
        }
        .into()
    }

    pub fn filter(&self) -> &str {
        if let Some(e) = self.editor.as_ref().filter(|e| e.field == Filter) {
            &e.value
        } else if self.screen == Models {
            &self.model_filter
        } else {
            &self.picker.filter
        }
    }
    pub fn models(&self) -> Vec<&Value> {
        let filter = self.filter().to_lowercase();
        self.entries
            .iter()
            .filter(|v| {
                filter.is_empty()
                    || ["display_name", "model_id", "family"]
                        .iter()
                        .any(|k| text(v, k).to_lowercase().contains(&filter))
                    || list(v, "paths").to_lowercase().contains(&filter)
            })
            .collect()
    }
    pub fn model(&self) -> Option<&Value> {
        self.models().get(self.model_index).copied()
    }
    pub fn has_preview(&self) -> bool {
        self.kitty
            && self
                .run
                .as_ref()
                .and_then(|r| r.plot.as_ref())
                .is_some_and(|p| p.extension().is_some_and(|e| e == "svg"))
    }
    pub fn different_file(&self) -> bool {
        self.run
            .as_ref()
            .is_some_and(|r| self.source.as_ref().map(|s| &s.file) != Some(&r.source.file))
    }
    pub fn previous(&self) -> Option<&'static str> {
        let run = self.run.as_ref()?;
        if self.different_file() {
            Some("IFC file changed")
        } else if run.settings.mode != self.settings.mode {
            Some("Analysis type changed")
        } else if run.settings.route() != self.settings.route() {
            Some(match run.settings.mode {
                Mode::Bands => "Band path changed",
                Mode::Point => "q point changed",
                Mode::Mesh => "Mesh changed",
            })
        } else if run.settings.args() != self.settings.args()
            || run.settings.extension() != self.settings.extension()
        {
            Some("Settings changed")
        } else if run.env != self.env {
            Some("Environment changed")
        } else {
            None
        }
    }
    pub fn edit_action(&self) -> Action {
        if self.different_file() {
            UseFile
        } else {
            EditResult
        }
    }
    pub fn sections(&self) -> Vec<Vec<Action>> {
        if let Some(panel) = self.panels.last() {
            return vec![panel.choices.clone()];
        }
        if self.work.is_some() {
            return vec![vec![Cancel, Log]];
        }
        let s = &self.settings;
        match self.screen {
            Setup => vec![
                vec![Ifc, Structure, Example, Environment],
                vec![Files, PathEntry, Filter],
            ],
            Library => vec![vec![Folder, Scan, Environment]],
            Models => vec![
                vec![Model],
                vec![ModelInfo, Filter, Folder, Scan, Environment],
            ],
            Configure => {
                let m = self.selection.as_ref().unwrap();
                let mut options = vec![];
                if m.private() {
                    options.push(Pin);
                }
                for i in 0..VARIANTS.len() {
                    if m.supports(i) {
                        options.push(Variant(i));
                    }
                }
                options.extend([BuildDevice, Acceleration, Destination]);
                vec![options, vec![PlanBuild, ModelInfo, Folder, Environment]]
            }
            Forecast => vec![vec![Build, EditBuild], vec![ViewFiles, Log]],
            Built => vec![vec![PhononsTab, ViewFiles, Log]],
            Phonons if self.source.is_none() => vec![vec![Ifc, Example]],
            Phonons => {
                let mut fields = match s.mode {
                    Mode::Bands => vec![BandPath, Intervals, Device],
                    Mode::Point => vec![Point, Device],
                    Mode::Mesh => vec![Mesh],
                };
                fields.push(More);
                let mut outputs = vec![Output, Stem];
                if s.mode == Mode::Bands {
                    outputs.push(Plot);
                }
                vec![
                    Mode::ALL.map(Kind).to_vec(),
                    fields,
                    outputs,
                    vec![Calculate],
                ]
            }
            Advanced => {
                let mut fields = vec![];
                if s.mode == Mode::Bands && s.auto {
                    fields.push(Symprec);
                }
                fields.push(Batch);
                if s.mode != Mode::Mesh {
                    fields.extend([Fourier, Workspace]);
                }
                vec![fields, vec![Back]]
            }
            Samples | Figure if self.run.is_none() => vec![vec![PhononsTab, Ifc]],
            Samples | Figure => {
                let mut actions = if self.screen == Figure {
                    vec![Open, ViewSamples]
                } else {
                    vec![Precision, GoTo]
                };
                if self.screen == Samples && self.has_preview() {
                    actions.push(ViewFigure);
                }
                if self.screen == Samples && self.run.as_ref().unwrap().plot.is_some() {
                    actions.push(Open);
                }
                vec![actions, vec![ViewFiles, self.edit_action(), Log]]
            }
        }
    }
    fn normalize_focus(&mut self) {
        let sections = self.sections();
        if !sections.iter().flatten().any(|a| *a == self.focus) {
            self.focus = sections[0][0];
        }
    }
    fn navigate(&mut self, delta: i32, tab: bool) {
        let sections = self.sections();
        if let Some(p) = self.panels.last_mut() {
            let n = p.choices.len() as i32;
            p.selected = (p.selected as i32 + delta).rem_euclid(n) as usize;
            return;
        }
        let focus = self.current();
        if !tab && focus == Files && self.work.is_none() {
            let n = self.picker.visible(&self.picker.filter).len();
            move_index(&mut self.picker.index, n, delta);
            return;
        }
        if !tab && focus == Model {
            let n = self.models().len();
            move_index(&mut self.model_index, n, delta);
            return;
        }
        if tab && self.work.is_some() {
            self.focus = if focus == Cancel { Log } else { Cancel };
            return;
        }
        if tab {
            let section = sections
                .iter()
                .position(|s| s.contains(&focus))
                .unwrap_or(0);
            let group =
                &sections[(section as i32 + delta).rem_euclid(sections.len() as i32) as usize];
            self.focus = if group.contains(&Kind(self.settings.mode)) {
                Kind(self.settings.mode)
            } else {
                group[0]
            };
        } else {
            let all: Vec<_> = sections.into_iter().flatten().collect();
            let i = all.iter().position(|a| *a == focus).unwrap_or(0);
            self.focus = all[(i as i32 + delta).rem_euclid(all.len() as i32) as usize];
        }
    }
    fn fresh_stem(&mut self) {
        if let Some(src) = &self.source {
            let name = file_stem(&src.file);
            let base = match self.settings.mode {
                Mode::Bands => name,
                Mode::Point => format!("{name}-q"),
                Mode::Mesh => format!("{name}-mesh"),
            };
            self.stem = unique(&self.output, &base, &["csv", "svg", "pdf"]);
        }
    }
    fn invalidate(&mut self) {
        if self.plan.take().is_some() {
            self.notice = "Build settings changed. Plan the build again.".into();
        }
        self.built = None;
    }
    fn start(
        &mut self,
        a: Action,
        title: &str,
        task: impl FnOnce(Backend, &Progress) -> Result<Done> + Send + 'static,
    ) {
        let env = self.env.clone();
        let version = self.version.clone();
        let job = Job::spawn(title, move |io| {
            let version = if version.is_empty() && !matches!(a, Environment | Open) {
                env.version(io)?
            } else {
                version
            };
            Ok((task(env, io)?, version))
        });
        self.work = Some(Work { job, action: a });
        self.notice.clear();
    }
    pub fn open_path(&mut self, path: PathBuf, structure: bool) -> Result<()> {
        let path = absolute(&path);
        if path.is_dir() {
            let files = self.picker.load(&path, structure)?;
            self.show(Setup, if files || structure { Files } else { Example });
        } else if structure {
            ensure!(path.is_file(), "Choose one periodic structure file.");
            if self.cell.as_ref() != Some(&path) {
                self.invalidate();
                self.cell = Some(path);
                self.selection = None;
            }
            self.show(
                Library,
                if self.folder.is_some() || env::var_os("MOSAIC_MODEL_DIR").is_some() {
                    Scan
                } else {
                    Folder
                },
            );
        } else {
            ensure!(
                path.extension()
                    .is_some_and(|s| s.eq_ignore_ascii_case("npz")),
                "Choose an IFC file ending in .npz."
            );
            self.start(Ifc, "Opening IFC file", move |env, io| {
                Ok(Done::Loaded(analysis::inspect(&env, io, &path)?))
            });
        }
        Ok(())
    }
    pub fn tick(&mut self) {
        if !self.work.as_ref().is_some_and(|w| w.job.finished()) {
            return;
        }
        let mut w = self.work.take().unwrap();
        let outcome = w.job.finish();
        self.panels.clear();
        self.last_log = w.job.io.log();
        if self.last_enter.is_some() {
            self.last_enter = Some(Instant::now());
        }
        let (done, version) = match outcome {
            Ok(pair) => pair,
            Err(_) if w.job.io.stopped() => {
                self.notice = format!(
                    "Cancelled {}. Existing files and the last result are kept.",
                    w.what()
                );
                self.normalize_focus();
                return;
            }
            Err(e) => {
                self.last_log.push_str(&format!("\n{e:#}"));
                self.failed(w.action, e);
                return;
            }
        };
        self.version = version;
        match done {
            Done::Loaded(src) => {
                self.source = Some(src);
                self.fresh_stem();
                self.show(Phonons, Calculate);
            }
            Done::Version(env, v) => {
                self.version = v;
                self.env = env;
                self.notice = "Environment changed. Your files and edits are kept.".into();
                self.invalidate();
                if matches!(self.screen, Library | Models | Configure | Forecast | Built) {
                    self.show(Library, Scan);
                    self.notice = "Build settings changed. Plan the build again.".into();
                }
                self.entries.clear();
            }
            Done::Inventory(folder, entries) => {
                self.invalidate();
                self.folder = Some(folder);
                self.entries = entries;
                self.model_filter.clear();
                self.model_index = 0;
                self.show(
                    Models,
                    if self.entries.is_empty() {
                        Folder
                    } else {
                        Model
                    },
                );
            }
            Done::Planned(p) => {
                self.plan_log = self.last_log.clone();
                self.plan = Some(p);
                self.built = None;
                self.show(Forecast, Build);
            }
            Done::Saved(report) => {
                self.build_log = self.last_log.clone();
                let path = self.selection.as_ref().unwrap().output.clone();
                self.source = Some(Source::read(path, false, &report));
                self.fresh_stem();
                self.built = Some(report);
                self.show(Built, PhononsTab);
                self.history.retain(|(page, _)| *page != Forecast);
            }
            Done::Result(run) => {
                self.run = Some(run);
                self.row = 0;
                self.rank = 0;
                self.exact = false;
                self.fresh_stem();
                self.results();
            }
            Done::Viewer => self.notice = "Figure sent to the local viewer.".into(),
        }
    }
    fn results(&mut self) {
        if self.has_preview() {
            self.show(Figure, Open);
        } else {
            self.show(
                Samples,
                if self.run.is_some() {
                    Precision
                } else {
                    PhononsTab
                },
            );
        }
    }
    fn failed(&mut self, a: Action, e: anyhow::Error) {
        let refusal = e.downcast_ref::<Refusal>();
        let code = refusal.map_or("", |r| r.code.as_str());
        let msg = refusal.map_or_else(|| e.to_string(), |r| r.message.clone());
        let lower = msg.to_lowercase();
        let build = matches!(a, PlanBuild | Build);
        let (body, fix) = if lower.contains("cannot launch")
            || lower.contains("expected mosaic")
            || a == Environment
        {
            (msg, Environment)
        } else if a == Ifc || code == "invalid_archive" {
            (
                "MOSAIC could not read this IFC file. Choose another .npz file.".into(),
                Ifc,
            )
        } else if code == "output_exists"
            || lower.contains("already exists")
            || lower.contains("cannot save")
        {
            (
                msg,
                if build {
                    Destination
                } else if a == Example {
                    Output
                } else {
                    Stem
                },
            )
        } else if code == "missing_dependency"
            && (lower.contains("seek") || lower.contains("spglib"))
        {
            ("Automatic band paths require SeeK-path and spglib. Enter a labeled band path or change the environment.".into(),BandPath)
        } else if code == "missing_dependency" && lower.contains("matplotlib") {
            (
                "Saving a figure requires Matplotlib. No files were saved.".into(),
                CsvOnly,
            )
        } else if matches!(code, "digest_mismatch" | "authorization_required")
            && lower.contains("--template-sha256")
        {
            (msg, Variant(models::TEMPLATE_PIN))
        } else if matches!(code, "digest_mismatch" | "authorization_required")
            || lower.contains("trusted sha-256")
        {
            (msg, Pin)
        } else if code == "architecture_required" {
            let edit = if self
                .selection
                .as_ref()
                .is_some_and(|s| s.supports(models::CONFIG))
            {
                Variant(models::CONFIG)
            } else if self
                .selection
                .as_ref()
                .is_some_and(|s| s.supports(models::TEMPLATE))
            {
                Variant(models::TEMPLATE)
            } else {
                ModelInfo
            };
            (msg, edit)
        } else if code == "unsupported_format" {
            (msg, ModelInfo)
        } else if matches!(code, "model_not_found" | "model_changed")
            || lower.contains("model changed")
        {
            (msg, Scan)
        } else if a == Scan {
            (msg, Folder)
        } else if build && code == "missing_dependency" {
            (msg, Environment)
        } else if build {
            let device = self
                .selection
                .as_ref()
                .map(|s| s.device.as_str())
                .unwrap_or_default();
            (
                if device.starts_with("cuda") {
                    format!("MOSAIC could not use {device}. {msg}")
                } else {
                    msg
                },
                EditBuild,
            )
        } else if a == Calculate
            && (self.settings.requested().starts_with("cuda")
                || matches!(
                    code,
                    "device_unavailable" | "memory_error" | "missing_dependency"
                ))
        {
            (
                format!("MOSAIC could not use {}. {msg}", self.settings.requested()),
                Device,
            )
        } else if a == Calculate && refusal.is_none() {
            (msg, Back)
        } else if a == Calculate {
            (
                msg,
                match self.settings.mode {
                    Mode::Bands => BandPath,
                    Mode::Point => Point,
                    Mode::Mesh => Mesh,
                },
            )
        } else {
            (msg, Back)
        };
        if a == Build {
            self.invalidate();
            self.show(Configure, PlanBuild);
        }
        if fix == EditBuild {
            self.focus = BuildDevice;
        } else if self.sections().iter().flatten().any(|k| *k == fix) {
            self.focus = fix;
        }
        let mut choices = vec![fix];
        if fix != Environment {
            choices.push(Environment);
        }
        choices.push(Log);
        self.panel("Request failed", body, choices, true);
    }

    fn begin_edit(&mut self, a: Action) {
        let s = &self.settings;
        let m = self.selection.as_ref();
        let value = match a {
            PathEntry => String::new(),
            Filter => self.filter().into(),
            Environment => self.env.program.display().to_string(),
            Folder => self
                .folder
                .as_ref()
                .map(|d| d.display().to_string())
                .or_else(|| env::var("MOSAIC_MODEL_DIR").ok())
                .unwrap_or_default(),
            Pin => m.unwrap().pin.clone(),
            Variant(i) => m.unwrap().choices[i].clone(),
            Destination => m.unwrap().output.display().to_string(),
            Stem => self.stem.clone(),
            Output => self.output.display().to_string(),
            BandPath => s.path.clone(),
            Intervals => s.intervals.clone(),
            Point => s.q.clone(),
            Mesh => s.mesh.clone(),
            Symprec => s.symprec.clone(),
            Batch => s.batch.clone(),
            Workspace => s.workspace.clone(),
            GoTo => (self.row + 1).to_string(),
            _ => return,
        };
        self.editor = Some(Editor::new(a, value));
    }
    fn apply(&mut self, a: Action, value: &str) -> Result<()> {
        let v = value.trim();
        let nonempty = || ensure_value(v);
        match a {
            Environment => {
                nonempty()?;
                let p = Path::new(v);
                let mut program = if p.components().count() > 1 {
                    absolute(p)
                } else {
                    p.into()
                };
                if program.is_dir() {
                    program = absolute(&program.join("bin/mosaic"));
                }
                let python = program
                    .file_name()
                    .is_some_and(|f| f.to_string_lossy().starts_with("python"));
                let backend = Backend { program, python };
                self.start(Environment, "Checking MOSAIC version", move |_, io| {
                    let version = backend.version(io)?;
                    Ok(Done::Version(backend, version))
                });
            }
            PathEntry => {
                nonempty()?;
                self.open_path(PathBuf::from(v), self.picker.structure)?;
            }
            Filter => {
                if self.screen == Models {
                    self.model_filter = v.into();
                    self.model_index = 0;
                    self.focus = Model;
                } else {
                    self.picker.filter = v.into();
                    self.picker.index = 0;
                    self.focus = Files;
                }
            }
            Folder => {
                let path = (!v.is_empty()).then(|| absolute(Path::new(v)));
                if let Some(p) = &path {
                    ensure!(p.is_dir(), "Choose an existing model folder.");
                }
                if path != self.folder {
                    self.invalidate();
                    self.entries.clear();
                    self.selection = None;
                    self.folder = path;
                }
                self.show(Library, Scan);
            }
            Variant(_) | Pin | Destination => {
                let m = self.selection.as_mut().unwrap();
                let old = m.clone();
                match a {
                    Variant(i @ (models::CONFIG | models::TEMPLATE)) => {
                        if !v.is_empty() {
                            ensure!(
                                Path::new(v).is_file(),
                                "Choose an existing architecture file."
                            );
                        }
                        if i == models::TEMPLATE && m.choices[i] != v {
                            m.choices[models::TEMPLATE_PIN].clear();
                        }
                        m.choices[i] = v.into();
                    }
                    Variant(models::TEMPLATE_PIN) => {
                        ensure!(
                            v.is_empty()
                                || (v.len() == 64 && v.bytes().all(|b| b.is_ascii_hexdigit())),
                            "Use the template provider’s 64 hexadecimal digits."
                        );
                        m.choices[models::TEMPLATE_PIN] = v.into();
                    }
                    Variant(i) => m.choices[i] = v.into(),
                    Pin => {
                        ensure!(
                            v.len() == 64 && v.bytes().all(|b| b.is_ascii_hexdigit()),
                            "Use the provider’s 64 hexadecimal digits."
                        );
                        m.pin = v.into();
                    }
                    Destination => {
                        ensure!(v.ends_with(".npz"), "Use a new file path ending in .npz.");
                        m.output = absolute(Path::new(v));
                    }
                    _ => unreachable!(),
                }
                if old != *m {
                    self.invalidate();
                }
                self.show(Configure, PlanBuild);
                if old != *self.selection.as_ref().unwrap() {
                    self.notice = "Build settings changed. Plan the build again.".into();
                }
            }
            Output => {
                nonempty()?;
                self.output = absolute(Path::new(v));
            }
            Stem => {
                let name = v.strip_suffix(".csv").unwrap_or(v);
                analysis::filename(name)?;
                self.stem = name.into();
            }
            BandPath => {
                nonempty()?;
                self.settings.auto = v.eq_ignore_ascii_case("auto");
                if !self.settings.auto {
                    self.settings.path = v.into();
                }
            }
            Point => self.settings.q = triple(v, false)?,
            Mesh => self.settings.mesh = triple(v, true)?,
            Intervals | Batch | Workspace => {
                ensure!(
                    (a != Intervals && v.is_empty()) || v.parse::<usize>().is_ok_and(|i| i > 0),
                    "Enter a positive integer."
                );
                match a {
                    Intervals => self.settings.intervals = v.into(),
                    Batch => self.settings.batch = v.into(),
                    _ => self.settings.workspace = v.into(),
                }
            }
            Symprec => {
                ensure!(
                    v.parse::<f64>().is_ok_and(|x| x.is_finite() && x > 0.),
                    "Use a positive symmetry tolerance in Å."
                );
                self.settings.symprec = v.into();
            }
            GoTo => {
                let n = self.run.as_ref().unwrap().rows.len();
                let r = v.parse::<usize>().unwrap_or(0);
                ensure!((1..=n).contains(&r), "Choose a row from 1 to {n}.");
                self.row = r - 1;
                self.focus = Precision;
            }
            _ => {}
        }
        if matches!(a, BandPath | Intervals | Mesh | Point | Stem | Output)
            && self.screen == Phonons
        {
            self.focus = Calculate;
        }
        Ok(())
    }

    fn choose_model(&mut self) -> Result<()> {
        let model = self
            .model()
            .context("No matching model. Change the filter or folder.")?
            .clone();
        if model["architecture"] == "unsupported"
            || (model["architecture"] == "required"
                && model["selection_flags"]
                    .as_array()
                    .is_none_or(|flags| !flags.iter().any(|v| v == "--template")))
        {
            self.panel(
                "Model export required",
                model["reason"]
                    .as_str()
                    .unwrap_or("Choose a supported model export."),
                vec![ModelInfo, Back],
                true,
            );
            return Ok(());
        }
        if model["runtime"] == "missing" {
            let detail = model["reason"]
                .as_str()
                .map(|s| format!("\n\n{s}"))
                .unwrap_or_default();
            self.panel(
                "Model runtime missing",
                format!(
                    "This model needs {}. Choose an environment that has it.{detail}",
                    list(&model, "missing_dependencies")
                ),
                vec![Environment, ModelInfo, Back],
                true,
            );
            return Ok(());
        }
        if !model["sha256"].is_string()
            || matches!(text(&model, "recognition"), "unrecognized" | "unreadable")
        {
            self.panel(
                "Cannot select this model",
                model["reason"]
                    .as_str()
                    .unwrap_or("Choose a readable model recognized by MOSAIC."),
                vec![ModelInfo, Back],
                true,
            );
            return Ok(());
        }
        let mut selection = Selection::new(
            self.cell.clone().unwrap(),
            self.folder.clone().unwrap(),
            model,
            self.output
                .join(format!("{}.npz", unique(&self.output, "fc", &["npz"]))),
        );
        if let Some(old) = &self.selection {
            if old.model["model_id"] == selection.model["model_id"]
                && old.model["sha256"] == selection.model["sha256"]
                && old.cell == selection.cell
                && old.folder == selection.folder
            {
                selection.pin = old.pin.clone();
                selection.device = old.device.clone();
                selection.choices = old.choices.clone();
                selection.acceleration = old.acceleration.clone();
                if !old.output.exists() {
                    selection.output = old.output.clone();
                }
            }
        }
        if self.selection.as_ref() != Some(&selection) {
            self.invalidate();
        }
        let focus = if selection.private() && selection.pin.is_empty() {
            Pin
        } else {
            PlanBuild
        };
        self.selection = Some(selection);
        self.show(Configure, focus);
        Ok(())
    }
    fn change(&mut self, a: Action, by: i32) {
        match a {
            Kind(m) => {
                let next = if by == 0 {
                    m
                } else {
                    Mode::ALL[(m as i32 + by).rem_euclid(3) as usize]
                };
                if self.settings.mode != next {
                    self.settings.mode = next;
                    self.fresh_stem();
                }
                self.focus = if by == 0 { Calculate } else { Kind(next) };
            }
            BandPath => self.settings.auto = !self.settings.auto,
            Plot => self.settings.plot = cycle(&self.settings.plot, &["svg", "pdf", ""], by),
            Device => {
                self.settings.device = cycle(
                    &self.settings.device,
                    &["cpu", "auto", "cuda:0", "cuda:1"],
                    by,
                )
            }
            Fourier => self.settings.fourier = cycle(&self.settings.fourier, &["auto", "cpu"], by),
            BuildDevice | Acceleration => {
                let m = self.selection.as_mut().unwrap();
                if a == BuildDevice {
                    m.device = cycle(&m.device, &["cpu", "cuda:0", "cuda:1"], by);
                } else {
                    m.acceleration = cycle(&m.acceleration, &["auto", "off", "cuda"], by);
                }
                self.invalidate();
            }
            _ => {}
        }
    }
    fn details(&self) -> String {
        let mut lines = vec![];
        if let Some(run) = self
            .run
            .as_ref()
            .filter(|_| matches!(self.screen, Samples | Figure))
        {
            lines.push(format!(
                "Source IFC file\n{}\n\nFrequencies (CSV)\n{}",
                run.source.file.display(),
                run.csv.display()
            ));
            if let Some(p) = &run.plot {
                lines.push(format!("Figure\n{}", p.display()));
            }
            if self.different_file() {
                if let Some(active) = &self.source {
                    lines.push(format!("Active IFC file\n{}", active.file.display()));
                }
            }
            lines.push(format!(
                "{} · {}\n{}\n\nMOSAIC program\n{}",
                run.settings.mode.name(),
                run.settings.mode.field(),
                run.settings.route(),
                run.env.program.display()
            ));
            lines.push(format!(
                "Build engine {} · Build device {}",
                run.source.engine.as_deref().unwrap_or("unrecorded"),
                run.source.device.as_deref().unwrap_or("unrecorded")
            ));
            lines.push(serde_json::to_string_pretty(&run.summary).unwrap());
        } else {
            if let Some(src) = &self.source {
                lines.push(format!(
                    "IFC file\n{}\nBuild engine {} · Build device {}",
                    src.file.display(),
                    src.engine.as_deref().unwrap_or("unrecorded"),
                    src.device.as_deref().unwrap_or("unrecorded")
                ));
            }
            if let Some(m) = &self.selection {
                lines.push(format!(
                    "Structure\n{}\n\nModel folder\n{}\n\nIFC destination\n{}",
                    m.cell.display(),
                    m.folder.display(),
                    m.output.display()
                ));
            }
            lines.push(format!(
                "MOSAIC program\n{}\n\nOutput folder\n{}",
                self.env.program.display(),
                self.output.display()
            ));
        }
        lines.join("\n\n")
    }

    pub fn activate(&mut self, a: Action) {
        if let Err(e) = self.try_action(a) {
            self.panel("Check the selection", e.to_string(), vec![Back], true);
        }
    }
    fn try_action(&mut self, a: Action) -> Result<()> {
        if a == Back {
            self.back();
            return Ok(());
        }
        if a == Log {
            let body = if let Some(w) = &self.work {
                w.job.io.log()
            } else if !self.panels.is_empty() {
                self.last_log.clone()
            } else {
                match self.screen {
                    Samples | Figure => self
                        .run
                        .as_ref()
                        .map_or_else(|| self.last_log.clone(), |r| r.log.clone()),
                    Forecast => self.plan_log.clone(),
                    Built => self.build_log.clone(),
                    _ => self.last_log.clone(),
                }
            };
            self.panel("MOSAIC log", body, vec![Back], false);
            return Ok(());
        }
        if a == Help {
            self.panel("Keyboard guide", HELP, vec![Back], false);
            return Ok(());
        }
        self.panels.clear();
        self.notice.clear();
        if let Some(w) = &self.work {
            const CANCEL_NOTE: &str = "Stopping discards unfinished outputs. Existing files and the last result are kept.";
            match a {
                Cancel | Quit if !w.job.io.stopped() => {
                    self.panel("Stop this job?", CANCEL_NOTE, vec![Keep, Stop], true)
                }
                Stop => w.job.cancel(),
                _ => {}
            }
            return Ok(());
        }
        const REMOTE_NOTE: &str =
            "This opens the server’s viewer. Copy the saved figure to view it on your computer.";
        match a {
            Quit => self.quit = true,
            SetupTab => self.show(
                Setup,
                if self.picker.current().is_some() {
                    Files
                } else {
                    Example
                },
            ),
            PhononsTab => self.show(
                Phonons,
                if self.source.is_some() {
                    Calculate
                } else {
                    Ifc
                },
            ),
            ResultsTab => self.results(),
            Ifc | Structure => {
                let folder = self.picker.folder.clone();
                self.picker.load(&folder, a == Structure)?;
                self.show(Setup, Files);
            }
            Files => {
                let Some(entry) = self.picker.current() else {
                    self.begin_edit(PathEntry);
                    return Ok(());
                };
                self.open_path(entry.path.clone(), self.picker.structure)?;
            }
            Example => {
                let file = self
                    .output
                    .join(format!("{}.npz", unique(&self.output, "demo", &["npz"])));
                self.start(Example, "Preparing La₂IrPt example", move |env, io| {
                    Ok(Done::Loaded(analysis::example(&env, io, file)?))
                });
            }
            Scan => {
                let folder = self.folder.clone();
                self.start(Scan, "Scanning local model folder", move |env, io| {
                    let (p, m) = models::scan(&env, io, folder)?;
                    Ok(Done::Inventory(p, m))
                });
            }
            Model => self.choose_model()?,
            ModelInfo => {
                let model = if self.screen == Models {
                    self.model()
                } else {
                    self.selection.as_ref().map(|s| &s.model)
                };
                self.panel(
                    "Model details · Scanned SHA-256 identifies the file only",
                    serde_json::to_string_pretty(model.context("Select a model first.")?)?,
                    vec![Back],
                    false,
                );
            }
            PlanBuild => {
                let s = self.selection.clone().unwrap();
                if s.private() && s.pin.is_empty() {
                    self.begin_edit(Pin);
                    return Ok(());
                }
                if s.model["architecture"] == "required"
                    && s.choices[models::CONFIG].is_empty()
                    && s.choices[models::TEMPLATE].is_empty()
                {
                    if s.supports(models::CONFIG) {
                        self.show(Configure, Variant(models::CONFIG));
                        self.notice =
                            "Choose the original JSON config or a matching template.".into();
                    } else {
                        self.show(Configure, Variant(models::TEMPLATE));
                        self.notice = "Choose the matching unfrozen deployment.".into();
                    }
                    return Ok(());
                }
                self.start(PlanBuild, "Checking build settings", move |env, io| {
                    Ok(Done::Planned(s.plan(env, io)?))
                });
            }
            EditBuild => self.show(Configure, BuildDevice),
            Build => {
                let p = self
                    .plan
                    .clone()
                    .context("Build settings changed. Plan the build again.")?;
                let s = self.selection.clone().unwrap();
                self.start(Build, "Rechecking the plan", move |env, io| {
                    Ok(Done::Saved(p.build(&env, &s, io)?))
                });
            }
            Kind(_) => self.change(a, 0),
            Device | BuildDevice | Acceleration | Fourier | Plot => self.change(a, 1),
            More => {
                self.show(Advanced, Batch);
                self.focus = self.sections()[0][0];
            }
            CsvOnly => {
                self.settings.plot.clear();
                self.show(Phonons, Calculate);
                self.notice = "CSV only. Calculate when ready.".into();
            }
            Calculate => {
                let src = self
                    .source
                    .clone()
                    .context("Open an IFC file in Setup first.")?;
                let (settings, folder, stem) = (
                    self.settings.clone(),
                    self.output.clone(),
                    self.stem.clone(),
                );
                self.start(Calculate, settings.mode.action(), move |env, io| {
                    Ok(Done::Result(Run::calculate(
                        env, io, src, settings, folder, stem,
                    )?))
                });
            }
            Precision => self.exact = !self.exact,
            UseFile => {
                let r = self.run.as_ref().unwrap();
                self.source = Some(r.source.clone());
                self.settings = r.settings.clone();
                self.fresh_stem();
                self.show(Phonons, Calculate);
            }
            EditResult => {
                if self.different_file() {
                    bail!("Select Use this IFC file before editing the previous result.");
                }
                let mode = self.run.as_ref().unwrap().settings.mode;
                if self.settings.mode != mode {
                    self.settings.mode = mode;
                    self.fresh_stem();
                }
                let field = match mode {
                    Mode::Bands => BandPath,
                    Mode::Point => Point,
                    Mode::Mesh => Mesh,
                };
                self.show(Phonons, field);
                self.begin_edit(field);
            }
            ViewFiles => self.panel(
                "File paths and execution details",
                self.details(),
                vec![Back],
                false,
            ),
            ViewSamples => self.show(Samples, Precision),
            ViewFigure => {
                if self.has_preview() {
                    self.show(Figure, Open);
                }
            }
            Open if self.remote => self.panel(
                "Open on the remote host?",
                REMOTE_NOTE,
                vec![Back, ConfirmOpen, ViewFiles],
                true,
            ),
            Open | ConfirmOpen => {
                let path = self
                    .run
                    .as_ref()
                    .and_then(|r| r.plot.clone())
                    .context("No figure was exported.")?;
                self.start(Open, "Opening figure", move |_, io| {
                    io.plain(
                        Command::new(if cfg!(target_os = "macos") {
                            "open"
                        } else {
                            "xdg-open"
                        })
                        .arg(path),
                    )?;
                    Ok(Done::Viewer)
                });
            }
            Keep | Stop | Cancel | Back | Log | Help => {}
            _ => self.begin_edit(a),
        }
        Ok(())
    }

    pub fn key(&mut self, k: KeyEvent) {
        use KeyCode::*;
        if k.kind == KeyEventKind::Release {
            return;
        }
        if k.kind == KeyEventKind::Repeat
            && !matches!(
                k.code,
                Up | Down | Right | Left | PageDown | PageUp | Backspace | Delete
            )
        {
            return;
        }
        self.notice.clear();
        if let Some(mut e) = self.editor.take() {
            match k.code {
                Esc => {}
                Enter => {
                    self.last_enter = Some(Instant::now());
                    if let Err(err) = self.apply(e.field, &e.value) {
                        self.notice = err.to_string();
                        self.editor = Some(e);
                    }
                }
                _ => {
                    e.key(k);
                    self.editor = Some(e);
                }
            }
            return;
        }
        if k.code == Enter {
            let focus = self.current();
            let since = self.last_enter.replace(Instant::now()).map(|t| t.elapsed());
            if matches!(
                focus,
                Build | PlanBuild | Calculate | Stop | Open | ConfirmOpen | Cancel
            ) && since.is_some_and(|d| d < Duration::from_millis(550))
            {
                self.notice = "Release Enter, then press again when ready.".into();
                return;
            }
            self.activate(focus);
            return;
        }
        self.last_enter = None;
        if k.code == Esc {
            self.back();
            return;
        }
        if k.code == Char('c') && k.modifiers.contains(KeyModifiers::CONTROL) || k.code == Char('q')
        {
            self.activate(Quit);
            return;
        }
        if let Some(p) = self.panels.last_mut() {
            match k.code {
                Up | PageUp | Down | PageDown => {
                    let by = match k.code {
                        Up => -1,
                        Down => 1,
                        PageUp => -10,
                        _ => 10,
                    };
                    p.scroll = p.scroll.saturating_add_signed(by);
                }
                Home => p.scroll = 0,
                End => p.scroll = usize::MAX,
                Left | BackTab => self.navigate(-1, true),
                Right | Tab => self.navigate(1, true),
                Char('l') if p.title != "MOSAIC log" => self.activate(Log),
                _ => {}
            }
            return;
        }
        if k.code == Tab || k.code == BackTab {
            self.navigate(
                if k.code == BackTab || k.modifiers.contains(KeyModifiers::SHIFT) {
                    -1
                } else {
                    1
                },
                true,
            );
            return;
        }
        if k.code == Char('l') {
            self.activate(Log);
            return;
        }
        if self.work.is_some() {
            match k.code {
                Up | Down | Right | Left => self.navigate(1, true),
                Char('c') => self.activate(Cancel),
                _ => {}
            }
            return;
        }
        let samples = self.screen == Samples && self.run.is_some();
        let results = matches!(self.screen, Figure | Samples) && self.run.is_some();
        let setup = self.screen == Setup;
        let models = matches!(self.screen, Models | Configure | Library);
        let action = match k.code {
            Char('1') => SetupTab,
            Char('2') => PhononsTab,
            Char('3') => ResultsTab,
            Char('?') => Help,
            Char('e') => Environment,
            Char('f') => ViewFiles,
            Char('o') if setup => PathEntry,
            Char('t') if setup => Example,
            Char('/') if setup || self.screen == Models => Filter,
            Char('b') if setup => Structure,
            Char('b') if self.screen == Forecast => EditBuild,
            Char('d') if models => Folder,
            Char('r') if models => Scan,
            Char('i') if matches!(self.screen, Models | Configure) => ModelInfo,
            Char('s') if results => ViewSamples,
            Char('v') if results && self.has_preview() => ViewFigure,
            Char('p') if results => self.edit_action(),
            Char('g') if samples => GoTo,
            Char('o') if results && self.run.as_ref().unwrap().plot.is_some() => Open,
            Char('p') if self.screen == Phonons && self.source.is_some() => {
                match self.settings.mode {
                    Mode::Bands => BandPath,
                    Mode::Point => Point,
                    Mode::Mesh => Mesh,
                }
            }
            Char('a') if self.screen == Phonons && self.source.is_some() => More,
            Left | Right => {
                let by = if k.code == Right { 1 } else { -1 };
                if samples {
                    move_index(&mut self.row, self.run.as_ref().unwrap().rows.len(), by);
                } else {
                    self.change(self.focus, by);
                }
                return;
            }
            Up | Down | PageUp | PageDown | Home | End => {
                let by = match k.code {
                    Up => -1,
                    Down => 1,
                    PageUp => -10,
                    PageDown => 10,
                    Home => -1000000,
                    _ => 1000000,
                };
                if samples {
                    move_index(&mut self.rank, self.run.as_ref().unwrap().modes(), by);
                } else if self.focus == Files || self.focus == Model {
                    self.navigate(by, false);
                } else {
                    self.navigate(by.signum(), false);
                }
                return;
            }
            _ => return,
        };
        self.activate(action);
    }

    pub fn click(&mut self, a: Action, index: Option<usize>) {
        if self.editor.is_some() {
            return;
        }
        if let Some(p) = self.panels.last() {
            if !p.choices.contains(&a) {
                return;
            }
        } else if self.work.is_some() {
            if !matches!(a, Log | Cancel) {
                return;
            }
        } else {
            if let Some(i) = index {
                if a == Files {
                    self.picker.index = i;
                }
                if a == Model {
                    self.model_index = i;
                }
            }
            if self.sections().iter().flatten().any(|x| *x == a) {
                self.focus = a;
            }
        }
        self.activate(a)
    }
}
fn ensure_value(v: &str) -> Result<()> {
    ensure!(!v.is_empty(), "Enter a value first.");
    Ok(())
}

const HELP: &str = "1  Setup       2  Phonons       3  Results
Tab / Shift-Tab    Next or previous section
↑ ↓    Browse rows      ← →    Change a choice
Enter    Activate the marked control      Esc    Back
e    Change environment      f    View files      l    View log
q    Quit      ?    Help

Setup
o    Enter file path     /    Filter      t    Try the example
b    Start from a structure      d    Change model folder
r    Scan folder again       i    View model details
Choosing a model opens settings. Only planning and building load it.

Phonons
p    Edit input      a    Advanced settings
Use ← → on Band path for Automatic or Manual. A | marks a jump.
Output names are fresh after each success. Existing files are protected.

Results
s    View samples     v    View figure when available     o    Open figure
g    Go to row     ← →    Browse samples     ↑ ↓    Scroll ranks
p    Edit the input or select the source IFC file
Frequencies are sorted at each q. A rank may change modes at a crossing.
Negative frequencies indicate imaginary modes. Check the structure and forces.

Editing
Type to replace the selected text. Use ← → or Home / End to edit it.
Ctrl+A    Select all      Ctrl+U    Clear      Enter    Apply      Esc    Cancel";

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui;
    use ratatui::{backend::TestBackend, Terminal};
    use serde_json::json;
    fn dummy() -> App {
        App::new(
            Backend {
                program: "mosaic".into(),
                python: false,
            },
            "output".into(),
            None,
            false,
        )
        .unwrap()
    }
    fn render(a: &App, cols: u16, rows: u16) -> (String, ui::Layout) {
        let mut term = Terminal::new(TestBackend::new(cols, rows)).unwrap();
        let mut layout = ui::Layout::default();
        term.draw(|f| layout = ui::draw(f, a)).unwrap();
        let lines = term
            .backend()
            .buffer()
            .content()
            .chunks(cols as usize)
            .map(|line| line.iter().map(|cell| cell.symbol()).collect::<String>())
            .collect::<Vec<_>>();
        (lines.join("\n"), layout)
    }
    fn key(a: &mut App, code: KeyCode) {
        a.key(KeyEvent::new(code, KeyModifiers::NONE));
    }
    fn result(raw: &str) -> Run {
        let mut summary = crate::backend::decode("bands", 0, raw).unwrap();
        summary["path"]["is_supercell"] = json!(true);
        let mut fields = vec!["0", "0", "Γ", "0", "0", "0", "0"];
        fields.extend(["-2.5624001e-13"; 24]);
        let build = crate::backend::decode(
            "build",
            0,
            include_str!("../tests/fixtures/cuda-build.json"),
        )
        .unwrap();
        Run {
            source: Source::read("/測定/old/fc.npz".into(), false, &build),
            env: dummy().env,
            settings: Settings::default(),
            csv: "/測定/old/dispersion.csv".into(),
            plot: Some("/測定/old/dispersion.svg".into()),
            summary,
            rows: vec![csv::StringRecord::from(fields)],
            log: "saved log".into(),
        }
    }

    #[test]
    fn compact_ranks_and_original_values() {
        let mut a = dummy();
        let r = result(include_str!("../tests/fixtures/cuda-saved-cpu.json"));
        a.source = Some(r.source.clone());
        a.run = Some(r);
        a.results();
        let (view, layout) = render(&a, 80, 24);
        assert!(
            view.contains("Rank")
                && view.contains("-2.56240e-13")
                && view.contains("Folded branches")
        );
        assert!(layout.rank_limit.unwrap() > 0);
        key(&mut a, KeyCode::End);
        key(&mut a, KeyCode::Enter);
        for (w, h) in [(80, 24), (112, 34), (102, 30), (76, 23)] {
            let (screen, _) = render(&a, w, h);
            assert!(
                screen.contains("24")
                    && screen.contains("-2.5624001e-13")
                    && screen.contains("Row 1 of 1")
                    && screen.contains("THz")
                    && screen.contains("Folded branches")
                    && screen.contains("Esc Back"),
                "{screen}"
            );
        }
        a.activate(ViewFiles);
        assert!(a
            .panels
            .last()
            .unwrap()
            .body
            .contains("Build device cuda:0"));
    }

    #[test]
    fn graphics_and_samples_do_not_start_jobs() {
        for (raw, fourier) in [
            (
                include_str!("../tests/fixtures/cuda-saved-host.json"),
                "numpy / warp",
            ),
            (
                include_str!("../tests/fixtures/cuda-saved-full.json"),
                "cuda / warp",
            ),
        ] {
            let mut a = dummy();
            let r = result(raw);
            a.source = Some(r.source.clone());
            a.run = Some(r);
            a.kitty = true;
            a.results();
            assert!(render(&a, 112, 34).1.figure.is_some());
            key(&mut a, KeyCode::Char('s'));
            let (screen, layout) = render(&a, 112, 34);
            assert!(screen.contains(fourier) && screen.contains("cuda:0"));
            assert!(layout.figure.is_none());
            key(&mut a, KeyCode::Char('v'));
            a.source = Some(Source::read("/other/fc.npz".into(), false, &Value::Null));
            let (screen, _) = render(&a, 112, 34);
            assert!(
                screen.contains("Previous result")
                    && screen.contains("/other/fc.npz")
                    && screen.contains("/old/fc.npz")
            );
            assert_eq!(a.edit_action(), UseFile);
            assert!(a.work.is_none());
        }
    }
    #[test]
    fn editor_and_mouse_navigation() {
        let mut a = dummy();
        a.source = Some(Source::read(
            "/folder with spaces/fc.npz".into(),
            false,
            &Value::Null,
        ));
        a.activate(PhononsTab);
        for (w, h) in [(112, 34), (80, 24), (102, 30), (76, 23)] {
            let (view, _) = render(&a, w, h);
            assert!(view.contains("Enter Calculate bands") && view.contains("fc.npz"));
        }
        let layout = render(&a, 80, 24).1;
        layout.click(&mut a, 44, 8);
        assert_eq!(a.settings.mode, Mode::Point);
        let layout = render(&a, 80, 24).1;
        layout.click(&mut a, 43, 8);
        assert_eq!(a.settings.mode, Mode::Bands);
        let layout = render(&a, 80, 24).1;
        let (act, i) = layout.target(30, 9).unwrap();
        assert_eq!(act, BandPath);
        a.click(act, i);
        for c in "q/?123 한글".chars() {
            key(&mut a, KeyCode::Char(c));
        }
        assert_eq!(a.editor.as_ref().unwrap().value, "q/?123 한글");
        key(&mut a, KeyCode::Esc);
        assert!(a.settings.auto && !a.quit && a.panels.is_empty());
        a.activate(Kind(Mode::Mesh));
        a.settings.device = "cuda:0".into();
        assert_eq!(a.settings.requested(), "cpu");
        assert!(!a.settings.args().contains(&"cuda:0".to_string()));
        assert!(a.work.is_none());
    }
    #[test]
    fn distinct_recovery_actions() {
        for (op, raw, action) in [
            (
                "bands",
                include_str!("../tests/fixtures/no-path.json"),
                BandPath,
            ),
            (
                "phonons",
                include_str!("../tests/fixtures/no-torch.json"),
                Device,
            ),
            (
                "phonons",
                include_str!("../tests/fixtures/archive-q.json"),
                Ifc,
            ),
            (
                "phonons",
                include_str!("../tests/fixtures/collision.json"),
                Stem,
            ),
            (
                "bands",
                include_str!("../tests/fixtures/cuda-budget-error.json"),
                Device,
            ),
            (
                "phonons",
                include_str!("../tests/fixtures/unavailable-console.json"),
                Device,
            ),
        ] {
            let mut a = dummy();
            a.failed(Calculate, crate::backend::decode(op, 2, raw).unwrap_err());
            assert_eq!(a.current(), action);
            assert!(a.work.is_none());
        }
    }
    #[test]
    fn architecture_settings_fit_and_do_not_load() {
        for (family, flags, field) in [
            (
                "mace",
                json!(["--head", "--config", "--template", "--template-sha256"]),
                models::CONFIG,
            ),
            (
                "nequip",
                json!([
                    "--model-key",
                    "--species-map",
                    "--template",
                    "--template-sha256"
                ]),
                models::TEMPLATE,
            ),
        ] {
            let mut a = dummy();
            a.cell = Some("Si.extxyz".into());
            a.folder = Some("local fits".into());
            a.entries = vec![json!({
                "runtime":"installed","architecture":"required","recognition":"weights",
                "display_name":"user fit", "family":family, "model_id":"test", "authorization":"required",
                "sha256":"a".repeat(64), "selection_flags":flags
            })];
            a.show(Models, Model);
            assert!(render(&a, 80, 24).0.contains("Architecture"));
            a.activate(Model);
            a.selection.as_mut().unwrap().pin = "a".repeat(64);
            a.activate(PlanBuild);
            assert_eq!(a.focus, Variant(field));
            assert!(a.work.is_none());
            for (w, h) in [(76, 23), (80, 24), (102, 30), (112, 34)] {
                let view = render(&a, w, h).0;
                assert_eq!(view.contains("JSON config"), family == "mace");
                for label in [
                    "Template",
                    "Build device",
                    "Acceleration",
                    "IFC file",
                    "Trusted pin",
                ] {
                    assert!(view.contains(label), "{label} missing in {w} x {h}\n{view}");
                }
            }
            a.apply(
                Variant(models::TEMPLATE),
                concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"),
            )
            .unwrap();
            for (w, h) in [(76, 23), (80, 24), (102, 30), (112, 34)] {
                let view = render(&a, w, h).0;
                assert!(
                    view.contains("Template pin")
                        && !view.contains("JSON config")
                        && view.contains("IFC file")
                        && view.contains("Loading a model can run code"),
                    "{view}"
                );
            }
            a.apply(Variant(models::TEMPLATE_PIN), &"a".repeat(64))
                .unwrap();
            a.apply(Variant(models::TEMPLATE), "").unwrap();
            assert!(a.selection.as_ref().unwrap().choices[models::TEMPLATE_PIN].is_empty());
            assert!(a.work.is_none());
        }
    }

    #[test]
    fn unsupported_format_explains_export_before_missing_packages() {
        let mut a = dummy();
        a.entries = vec![json!({"runtime":"missing","architecture":"unsupported",
            "reason":"Requires a differentiable energy export","family":"nequip"})];
        a.show(Models, Model);
        a.activate(Model);
        assert_eq!(a.current(), ModelInfo);
        assert!(a.panels[0].body.contains("differentiable energy"));
        assert!(a.work.is_none() && a.selection.is_none());
    }
    #[test]
    fn models_and_pin_prompt_do_not_load() {
        let mut a = dummy();
        a.cell = Some("La.extxyz".into());
        a.folder = Some("chosen folder".into());
        a.entries = vec![crate::backend::decode(
            "models info",
            0,
            include_str!("../tests/fixtures/models-info.json"),
        )
        .unwrap()["entry"]
            .clone()];
        a.entries[0]["runtime"] = json!("missing");
        a.entries[0]["missing_dependencies"] = json!(["mace-torch"]);
        a.show(Models, Model);
        a.activate(Model);
        assert_eq!(a.current(), Environment);
        assert!(a.panels[0].body.contains("mace-torch"));
        a.back();
        a.entries[0]["runtime"] = json!("installed");
        a.entries[0]["authorization"] = json!("required");
        a.activate(Model);
        assert_eq!(a.focus, Pin);
        a.activate(PlanBuild);
        assert_eq!(a.editor.as_ref().unwrap().value, "");
        assert!(a.work.is_none());
        key(&mut a, KeyCode::Esc);
        assert!(render(&a, 80, 24)
            .0
            .contains("Loading a model can run code"));
    }
}
