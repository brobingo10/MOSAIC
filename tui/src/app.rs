mod viewer;
use crate::{
    analysis::{self, file_stem, unique, Mode, Run, Settings, Source},
    backend::{Backend, Job, Progress, Refusal},
    devices::Devices,
    graphics,
    models::{self, list, text, Plan, Selection, HEAD, VARIANTS},
    picker::{absolute, Picker},
    picture,
};
use anyhow::{bail, ensure, Context, Result};
use crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use serde_json::Value;
use std::{
    env,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};
pub use viewer::Viewer;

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
    SaveFolder,
    CreateEnv,
    Scan,
    Model,
    ModelInfo,
    Variant(usize),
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
    SavePng,
    Desktop,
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
    Version(Backend, String, Devices, bool),
    Runtime(Backend, Option<Devices>, Value, String),
    SetupNeeded(String, String),
    FolderSaved(bool),
    Inventory(PathBuf, Vec<Value>),
    Planned(Plan),
    Saved(Value),
    Result(Run),
    Png(PathBuf, PathBuf),
    Viewer,
}
pub struct Work {
    pub job: Job<(Done, String, Option<Devices>)>,
    pub action: Action,
}
impl Work {
    pub fn what(&self) -> &'static str {
        match self.action {
            Calculate => "calculation",
            PlanBuild => "plan",
            Build => "build",
            Scan => "scan",
            CreateEnv => "environment setup",
            Desktop => "viewer",
            SavePng => "PNG export",
            _ => "request",
        }
    }
}

pub struct App {
    pub env: Backend,
    pub launcher: Option<Backend>,
    pub runtime_label: String,
    manual: bool,
    pub version: String,
    pub devices: Devices,
    analysis_preference: Option<String>,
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
    pub desktop: bool,
    pub viewer: Option<Viewer>,
    last_png: Option<(PathBuf, PathBuf)>,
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
            launcher: None,
            runtime_label: String::new(),
            manual: false,
            version: String::new(),
            devices: Devices::default(),
            analysis_preference: None,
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
            remote: graphics::remote(),
            desktop: cfg!(target_os = "macos")
                || ["DISPLAY", "WAYLAND_DISPLAY"]
                    .iter()
                    .any(|s| env::var_os(s).is_some_and(|v| !v.is_empty())),
            viewer: None,
            last_png: None,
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
        if self.viewer.take().is_some() {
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
            Files
                if self
                    .picker
                    .current()
                    .is_some_and(|f| picture::supported(&f.path)) =>
            {
                "Open image"
            }
            Files | Ifc => "Open IFC file",
            Structure => "Start from a structure",
            Example => "Try the example",
            PathEntry => "Enter file path",
            Filter if self.screen == Models => "Filter models",
            Filter => "Filter files",
            Environment => "Change environment",
            Folder => "Change model folder",
            SaveFolder => "Save as default",
            CreateEnv => "Set up and use",
            Scan if self.screen == Models => "Rescan folder",
            Scan => "Scan model folder",
            Model => "Choose model",
            ModelInfo => "View model details",
            Variant(HEAD) if self.selection.as_ref().is_some_and(|s| s.heads.len() > 1) => {
                "Next energy head"
            }
            Variant(i) => return format!("Edit {}", VARIANTS[i].1.to_lowercase()),
            BuildDevice | Device if self.devices.manual() => "Enter device",
            BuildDevice | Device if !self.can_switch(a) => "View device details",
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
            Open if self.has_preview() => "Open image",
            Open if self.save_instead() => "Save PNG",
            Open if !self.desktop => "View files",
            Open => "Open figure",
            SavePng => "Save PNG",
            Desktop => "Open on desktop",
            ConfirmOpen => "Open on host",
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
                .is_some_and(|p| picture::supported(p))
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
            Library => {
                let mut actions = vec![Folder, Scan, Environment];
                if self.can_save_folder() {
                    actions.push(SaveFolder);
                }
                vec![actions]
            }
            Models => vec![
                vec![Model],
                vec![ModelInfo, Filter, Folder, Scan, Environment],
            ],
            Configure => {
                let m = self.selection.as_ref().unwrap();
                let mut options = vec![];
                for i in 0..VARIANTS.len() {
                    if m.supports(i) && !(i == HEAD && m.heads.len() == 1) {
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
                if s.mode != Mode::Mesh && s.device != "cpu" {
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
    pub fn device_atoms(&self, a: Action) -> Option<u64> {
        if a == Device {
            self.source.as_ref().map(|s| s.atoms)
        } else {
            None
        }
    }
    pub fn can_switch(&self, a: Action) -> bool {
        self.devices.choices(self.device_atoms(a)).len() > 1
    }
    fn sync_analysis_device(&mut self) {
        let atoms = self.device_atoms(Device);
        self.settings.device = self
            .analysis_preference
            .as_deref()
            .filter(|id| self.devices.manual() || self.devices.choices(atoms).contains(id))
            .unwrap_or_else(|| self.devices.default_for(atoms))
            .into();
    }
    fn set_devices(&mut self, devices: Devices, changed_env: bool) {
        self.devices = devices;
        if changed_env {
            self.analysis_preference = None;
        }
        self.sync_analysis_device();
        if let Some(m) = &mut self.selection {
            if changed_env
                || (!self.devices.manual()
                    && !self.devices.choices(None).contains(&m.device.as_str()))
            {
                m.device = self.devices.default_for(None).into();
                m.acceleration = "auto".into();
                self.invalidate();
            }
        }
    }
    fn start(
        &mut self,
        a: Action,
        title: &str,
        task: impl FnOnce(Backend, &Progress) -> Result<Done> + Send + 'static,
    ) {
        let env = self.env.clone();
        let version = self.version.clone();
        let auto = self.launcher.is_some() && !self.manual;
        let unchecked = self.devices.unchecked();
        let job = Job::spawn(title, move |io| {
            let first = version.is_empty() && !matches!(a, Environment | Desktop | SavePng);
            let version = if first { env.version(io)? } else { version };
            // On the library screen, defer PyTorch until a model is chosen.
            let deferred = auto && matches!(a, Scan | SaveFolder | Model | CreateEnv);
            let devices = (!deferred
                && (first || a == Scan || (unchecked && matches!(a, Ifc | Example | Calculate))))
            .then(|| env.devices(&version, io))
            .transpose()?;
            Ok((task(env, io)?, version, devices))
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
        } else if picture::supported(&path) {
            ensure!(path.is_file(), "Choose an existing SVG or PNG file.");
            self.view_image(path);
        } else {
            ensure!(
                path.extension()
                    .is_some_and(|s| s.eq_ignore_ascii_case("npz")),
                "Choose a .npz IFC file, .svg plot or .png image."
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
        if matches!(w.action, SavePng | Desktop) {
            self.normalize_focus();
        }
        if self.last_enter.is_some() {
            self.last_enter = Some(Instant::now());
        }
        let (done, version, devices) = match outcome {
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
        if let Some(devices) = devices {
            self.set_devices(devices, false);
        }
        match done {
            Done::Loaded(src) => {
                self.source = Some(src);
                self.sync_analysis_device();
                self.fresh_stem();
                self.show(Phonons, Calculate);
            }
            Done::FolderSaved(overridden) => {
                self.focus = Scan;
                self.notice = if overridden {
                    "Default saved. MOSAIC_MODEL_DIR still takes priority."
                } else {
                    "Default model folder saved."
                }
                .into();
            }
            Done::SetupNeeded(family, torch) => {
                let build = match torch.as_str() {
                    "cu128" => "CUDA 12.8",
                    "cpu" => "CPU",
                    _ => "default",
                };
                self.panel(
                    &format!("Set up {family}?"),
                    format!("Install {family} and PyTorch ({build}) in a separate environment. MOSAIC will reuse it next time.\n\nThe download can take several GB. Weights stay on disk until you plan a build."),
                    vec![CreateEnv, Environment, Back],
                    false,
                );
            }
            Done::Runtime(env, devices, model, label) => {
                self.runtime_label = label;
                if let Some(devices) = devices {
                    let changed = self.env != env;
                    if changed {
                        self.invalidate();
                    }
                    self.env = env;
                    self.set_devices(devices, changed);
                }
                self.select_model(model);
                self.notice = "Environment selected automatically.".into();
            }
            Done::Version(env, v, devices, manual) => {
                self.runtime_label.clear();
                self.manual = manual;
                self.version = v;
                self.env = env;
                self.set_devices(devices, true);
                self.notice = "Environment changed. Your files and edits are kept.".into();
                self.invalidate();
                if matches!(self.screen, Library | Models | Configure | Forecast | Built) {
                    self.show(Library, Scan);
                    self.notice = "Build settings changed. Plan the build again.".into();
                }
                self.entries.clear();
                self.normalize_focus();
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
                self.sync_analysis_device();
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
            Done::Png(source, dest) => self.png_saved(source, dest),
            Done::Viewer => self.notice = "Figure sent to the desktop viewer.".into(),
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
        if matches!(a, SavePng | Desktop) {
            self.image_job_failed(a, e);
            return;
        }
        let refusal = e.downcast_ref::<Refusal>();
        let code = refusal.map_or("", |r| r.code.as_str());
        let msg = refusal.map_or_else(|| e.to_string(), |r| r.message.clone());
        let lower = msg.to_lowercase();
        let build = matches!(a, PlanBuild | Build);
        // Some weight-only files get their head names from a user-supplied
        // architecture. Only an explicit load can supply those choices.
        if build
            && code == "invalid_argument"
            && refusal.is_some_and(|r| {
                self.selection
                    .as_mut()
                    .is_some_and(|s| s.runtime_heads(&r.heads))
            })
        {
            self.invalidate();
            self.show_build_settings();
            if self.focus == PlanBuild {
                self.notice = "Using the model's only energy head. Plan the build again.".into();
            }
            return;
        }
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
        } else if build && matches!(code, "digest_mismatch" | "authorization_required") {
            if lower.contains("template") {
                (
                    "Cannot verify the selected template. Choose it again and replan.".into(),
                    Variant(models::TEMPLATE),
                )
            } else {
                (
                    "Cannot verify the selected model. Scan the folder and choose it again.".into(),
                    Scan,
                )
            }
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
        } else if matches!(a, Scan | SaveFolder) {
            (msg, Folder)
        } else if build && code == "missing_dependency" {
            (msg, Environment)
        } else if build
            && code == "ineligible"
            && self
                .selection
                .as_ref()
                .is_some_and(|s| s.acceleration == "cuda")
        {
            (
                format!("Specialized CUDA kernels are unavailable. Set Acceleration to auto to allow ordinary GPU execution.\n\n{msg}"),
                Acceleration,
            )
        } else if build && lower.starts_with("choose ") && code == "invalid_argument" {
            let variant = ["mace head", "sevennet modal", "nequip model_key"]
                .iter()
                .position(|label| lower.contains(label))
                .filter(|&i| self.selection.as_ref().is_some_and(|s| s.supports(i)));
            (msg, variant.map_or(EditBuild, Variant))
        } else if build {
            let device = self
                .selection
                .as_ref()
                .map(|s| s.device.as_str())
                .unwrap_or_default();
            (
                if device.starts_with("cuda")
                    && (lower.contains("cuda") || code == "device_unavailable")
                {
                    format!("MOSAIC could not use {device}. {msg}")
                } else {
                    msg
                },
                EditBuild,
            )
        } else if a == Calculate
            && ((self.settings.requested().starts_with("cuda") && lower.contains("cuda"))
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
            Environment if self.automatic() => "auto".into(),
            Environment => self.env.program.display().to_string(),
            BuildDevice => m.unwrap().device.clone(),
            Device => s.device.clone(),
            Folder => self
                .folder
                .as_ref()
                .map(|d| d.display().to_string())
                .or_else(|| env::var("MOSAIC_MODEL_DIR").ok())
                .unwrap_or_default(),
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
                let manual = v != "auto";
                let backend = if manual {
                    Backend {
                        program,
                        python,
                        driver: None,
                    }
                } else {
                    self.launcher.clone().context(
                        "Restart MOSAIC without --python or --mosaic to use automatic selection.",
                    )?
                };
                self.start(Environment, "Checking MOSAIC version", move |_, io| {
                    let version = backend.version(io)?;
                    let devices = backend.devices(&version, io)?;
                    Ok(Done::Version(backend, version, devices, manual))
                });
            }
            Device | BuildDevice if self.devices.manual() => {
                ensure!(
                    v == "cpu" || Devices::valid_id(v) || (a == Device && v == "auto"),
                    "Enter cpu or a CUDA device such as cuda:0."
                );
                if a == Device {
                    self.analysis_preference = Some(v.into());
                    self.sync_analysis_device();
                } else {
                    self.set_build_device(v.into());
                }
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
            Variant(_) | Destination => {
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
                        if m.choices[i] != v {
                            m.reset_heads();
                            m.choices[i] = v.into();
                        }
                    }
                    Variant(i) => m.choices[i] = v.into(),
                    Destination => {
                        ensure!(v.ends_with(".npz"), "Use a new file path ending in .npz.");
                        m.output = absolute(Path::new(v));
                    }
                    _ => unreachable!(),
                }
                let changed = old != *m;
                if changed {
                    self.invalidate();
                }
                self.show_build_settings();
                if changed && self.focus == PlanBuild {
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

    pub fn automatic(&self) -> bool {
        self.launcher.is_some() && !self.manual && self.version == env!("CARGO_PKG_VERSION")
    }
    pub fn can_save_folder(&self) -> bool {
        self.folder.is_some()
            && (self.launcher.is_some() || self.version == env!("CARGO_PKG_VERSION"))
    }
    fn find_runtime(&mut self, mut model: Value, create: bool) -> Result<()> {
        let launcher = self
            .launcher
            .clone()
            .context("Select an environment with e.")?;
        let family = if model["extras"][0] == "allegro" {
            "allegro"
        } else {
            model["family"].as_str().context("Missing model family")?
        }
        .to_owned();
        ensure!(
            family.bytes().all(|b| b.is_ascii_lowercase()),
            "Invalid family"
        );
        let mut args = vec![family.clone()];
        if text(&model, "format").starts_with("safetensors") {
            args.push("--weights".into());
        }
        if create {
            args.push("--create".into());
        }
        let (action, title) = if create {
            (CreateEnv, "Installing model packages · l for log")
        } else {
            (Model, "Finding a model environment")
        };
        let unchecked = self.devices.unchecked();
        self.start(action, title, move |active, io| {
            let info = launcher.json(io, "env", args)?;
            let label = info["label"].as_str().unwrap_or(&family).to_owned();
            if info["source"] == "missing" && !create {
                return Ok(Done::SetupNeeded(label, text(&info, "torch").into()));
            }
            let target = if info["source"] == "current" {
                launcher
            } else {
                Backend {
                    program: info["python"]
                        .as_str()
                        .context("Missing Python interpreter")?
                        .into(),
                    driver: Some(
                        info["driver"]
                            .as_str()
                            .context("Missing MOSAIC launcher")?
                            .into(),
                    ),
                    python: true,
                }
            };
            // Preserve the exact inventory identity. Only package metadata
            // differs across interpreters. Plan and build recheck the files.
            for (key, value) in model["packages"]
                .as_object_mut()
                .context("Missing package list")?
            {
                ensure!(info["packages"][key.as_str()].is_string(), "Missing {key}");
                *value = info["packages"][key.as_str()].clone();
            }
            model["runtime"] = "installed".into();
            model["missing_dependencies"] = Value::Array(vec![]);
            let devices = (unchecked || target != active)
                .then(|| target.devices(env!("CARGO_PKG_VERSION"), io))
                .transpose()?;
            Ok(Done::Runtime(target, devices, model, label))
        });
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
        if self.automatic() && model["family"].is_string() {
            return self.find_runtime(model, false);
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
        self.select_model(model);
        Ok(())
    }
    fn select_model(&mut self, model: Value) {
        let mut selection = Selection::new(
            self.cell.clone().unwrap(),
            self.folder.clone().unwrap(),
            model,
            self.output
                .join(format!("{}.npz", unique(&self.output, "fc", &["npz"]))),
        );
        selection.device = self.devices.default_for(None).into();
        if let Some(old) = &self.selection {
            if old.model["model_id"] == selection.model["model_id"]
                && old.model["sha256"] == selection.model["sha256"]
                && old.cell == selection.cell
                && old.folder == selection.folder
            {
                selection.device = old.device.clone();
                selection.choices = old.choices.clone();
                if old.model["metadata"]["heads"] == selection.model["metadata"]["heads"] {
                    selection.heads = old.heads.clone();
                } else {
                    selection.choices[HEAD].clear();
                }
                selection.acceleration = old.acceleration.clone();
                if !old.output.exists() {
                    selection.output = old.output.clone();
                }
            }
        }
        if self.selection.as_ref() != Some(&selection) {
            self.invalidate();
        }
        self.selection = Some(selection);
        self.show_build_settings();
    }
    fn show_build_settings(&mut self) {
        let focus = if self.selection.as_ref().unwrap().needs_head() {
            Variant(HEAD)
        } else {
            PlanBuild
        };
        self.show(Configure, focus);
    }

    fn set_head(&mut self, i: usize) {
        let s = self.selection.as_mut().unwrap();
        if s.choices[HEAD] != s.heads[i] {
            s.choices[HEAD] = s.heads[i].clone();
            self.invalidate();
        }
    }
    fn set_build_device(&mut self, id: String) {
        let m = self.selection.as_mut().unwrap();
        if m.device == id {
            return;
        }
        m.device = id;
        if m.device == "cpu" && m.acceleration == "cuda" {
            m.acceleration = "auto".into();
        }
        self.invalidate();
    }
    fn change(&mut self, a: Action, by: i32) {
        match a {
            Variant(HEAD) => {
                let s = self.selection.as_ref().unwrap();
                let n = s.heads.len() as i32;
                if n > 1 {
                    let from = s
                        .head_index()
                        .map_or(if by < 0 { 0 } else { -1 }, |i| i as i32);
                    self.set_head((from + by).rem_euclid(n) as usize);
                }
            }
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
            Device | BuildDevice if !self.can_switch(a) => {
                self.notice = if self.devices.manual() {
                    "Older MOSAIC version. Press Enter to type a device.".into()
                } else {
                    "Only CPU is available here. Press Enter for details.".into()
                };
            }
            Device => {
                let choices = self.devices.choices(self.device_atoms(a));
                self.settings.device = cycle(&self.settings.device, &choices, by);
                self.analysis_preference = Some(self.settings.device.clone());
            }
            Fourier => self.settings.fourier = cycle(&self.settings.fourier, &["auto", "cpu"], by),
            BuildDevice => {
                let m = self.selection.as_ref().unwrap();
                self.set_build_device(cycle(&m.device, &self.devices.choices(None), by));
            }
            Acceleration => {
                let m = self.selection.as_mut().unwrap();
                let choices: &[&str] = if m.device == "cpu" {
                    &["auto", "off"]
                } else {
                    &["auto", "off", "cuda"]
                };
                m.acceleration = cycle(&m.acceleration, choices, by);
                self.invalidate();
            }
            _ => {}
        }
    }
    fn details(&self) -> String {
        let mut lines = vec![];
        if let Some((source, png)) = &self.last_png {
            if self.figure_file() == Some(source)
                && (self.viewer.is_some() || matches!(self.screen, Samples | Figure))
            {
                lines.push(format!("PNG image\n{}", png.display()));
            }
        }
        if let Some(v) = &self.viewer {
            lines.push(format!("Figure\n{}", v.path.display()));
            return lines.join("\n\n");
        }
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
            let report = match self.screen {
                Forecast => self.plan.as_ref().map(|plan| &plan.report),
                Built => self.built.as_ref(),
                _ => None,
            };
            if let Some(report) = report.filter(|r| r["optimization"].is_string()) {
                lines.push(serde_json::to_string_pretty(report).unwrap());
            }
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
            SaveFolder => {
                let folder = self
                    .folder
                    .clone()
                    .context("Choose a model folder first.")?;
                let launcher = self.launcher.clone().unwrap_or_else(|| self.env.clone());
                self.start(SaveFolder, "Saving model folder", move |_, io| {
                    let info = launcher.json(io, "setup", [folder.as_os_str()])?;
                    Ok(Done::FolderSaved(
                        info["model_dir"] != info["saved_model_dir"],
                    ))
                });
            }
            CreateEnv => {
                let model = self.model().context("Choose a model first.")?.clone();
                self.find_runtime(model, true)?;
            }
            Model => self.choose_model()?,
            ModelInfo => {
                let model = if self.screen == Models {
                    self.model()
                } else {
                    self.selection.as_ref().map(|s| &s.model)
                };
                self.panel(
                    "Model details",
                    serde_json::to_string_pretty(model.context("Select a model first.")?)?,
                    vec![Back],
                    false,
                );
            }
            Variant(HEAD) if self.selection.as_ref().unwrap().heads.len() > 1 => {
                self.change(a, 1);
            }
            PlanBuild => {
                let s = self.selection.as_ref().unwrap();
                if s.needs_head() {
                    self.show(Configure, Variant(HEAD));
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
                let s = s.clone();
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
            Device | BuildDevice if self.devices.manual() => self.begin_edit(a),
            Device | BuildDevice if !self.can_switch(a) => {
                self.panel(
                    "Device details",
                    self.devices.explanation(self.device_atoms(a)),
                    vec![Back, Environment],
                    false,
                );
            }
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
                self.analysis_preference = Some(self.settings.device.clone());
                self.sync_analysis_device();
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
            Open | SavePng | Desktop | ConfirmOpen => self.image_action(a)?,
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
        if self.viewer.is_some() && self.work.is_none() && self.panels.is_empty() {
            self.image_key(k);
            return;
        }
        if k.code == Enter {
            let focus = self.current();
            let since = self.last_enter.replace(Instant::now()).map(|t| t.elapsed());
            if matches!(
                focus,
                Build
                    | PlanBuild
                    | Calculate
                    | Stop
                    | Open
                    | Desktop
                    | SavePng
                    | ConfirmOpen
                    | Cancel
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
                Char('e') if p.choices.contains(&Environment) => self.activate(Environment),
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
            Char('s') if self.screen == Library && self.can_save_folder() => SaveFolder,
            Char('i') if matches!(self.screen, Models | Configure) => ModelInfo,
            Char('s') if results => ViewSamples,
            Char('v') if results && self.has_preview() => ViewFigure,
            Char('p') if results => self.edit_action(),
            Char('g') if samples => GoTo,
            Char('o') if results && self.run.as_ref().unwrap().plot.is_some() => Open,
            Char('n') if results && self.figure_file().is_some_and(picture::svg) => SavePng,
            Char('x') if results && self.desktop && self.figure_file().is_some() => Desktop,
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
                } else if self.focus == Variant(HEAD)
                    && !matches!(k.code, Up | Down)
                    && self.selection.as_ref().unwrap().heads.len() > 1
                {
                    let s = self.selection.as_ref().unwrap();
                    let mut i = s.head_index().unwrap_or(0);
                    move_index(&mut i, s.heads.len(), by);
                    self.set_head(i);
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
s    Save default folder on the folder screen
Choosing a model opens settings. Only planning and building load it.

Phonons
p    Edit input      a    Advanced settings
Use ← → on Band path for Automatic or Manual. A | marks a jump.
Output names are fresh after each success. Existing files are protected.

Results
s    View samples     v    View figure     o    Open image or save PNG
n    Save the whole SVG as PNG     x    Open on desktop when available
+ / -    Zoom      Arrows    Pan      0    Fit      Esc    Close image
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
                driver: None,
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
    fn full_screen_is_an_overlay_and_can_be_opened_with_the_mouse() {
        let mut a = dummy();
        let r = result(include_str!("../tests/fixtures/cuda-saved-cpu.json"));
        a.source = Some(r.source.clone());
        a.run = Some(r);
        a.kitty = true;
        a.remote = true;
        a.results();
        let (text, panel) = render(&a, 80, 24);
        assert!(text.contains("Open image"));
        let side = panel.figure.unwrap();
        panel.click(&mut a, side.x + 1, side.y + 1);
        let (text, layout) = render(&a, 80, 24);
        assert!(text.contains("Zoom in") && text.contains("Save PNG"));
        assert!(layout.figure.unwrap().area() > side.area());
        assert!(a.work.is_none() && a.panels.is_empty());
        key(&mut a, KeyCode::Char('+'));
        assert!(render(&a, 76, 23).0.contains("150%"));
        key(&mut a, KeyCode::Char('f'));
        assert!(render(&a, 80, 24).1.figure.is_none());
        key(&mut a, KeyCode::Esc);
        assert_eq!(a.viewer.as_ref().unwrap().view.percent(), 150);
        layout.click(&mut a, 3, 23);
        assert_eq!(a.screen, Figure);
        assert!(a.viewer.is_none());
        key(&mut a, KeyCode::Char('s'));
        a.exact = true;
        a.rank = 5;
        let before = render(&a, 80, 24).0;
        key(&mut a, KeyCode::Char('o'));
        key(&mut a, KeyCode::Esc);
        assert_eq!(before, render(&a, 80, 24).0);
        assert_eq!(a.rank, 5);
        assert!(a.exact && a.work.is_none());
    }

    #[test]
    fn direct_plot_from_setup_and_recovery_after_bad_input() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("broken.svg");
        std::fs::write(&file, b"truncated").unwrap();
        let mut a = dummy();
        a.kitty = true;
        a.open_path(dir.path().into(), false).unwrap();
        assert_eq!(a.label(Files), "Open image");
        a.activate(Files);
        assert_eq!(a.figure_file(), Some(file.as_path()));
        assert!(a.work.is_none() && a.run.is_none());
        a.image_failed(anyhow::anyhow!("Invalid SVG"));
        assert!(a.viewer.is_none() && a.kitty);
        key(&mut a, KeyCode::Esc);
        assert_eq!(a.screen, Setup);
        assert_eq!(a.picker.current().unwrap().path, file);
        assert!(a.work.is_none());
    }

    #[test]
    fn text_mode_uses_png_for_svg_and_files_for_pdf() {
        let mut a = dummy();
        a.remote = true;
        a.desktop = false;
        let r = result(include_str!("../tests/fixtures/cuda-saved-cpu.json"));
        a.source = Some(r.source.clone());
        a.run = Some(r);
        a.results();
        assert_eq!(a.screen, Samples);
        assert_eq!(a.label(Open), "Save PNG");
        a.run.as_mut().unwrap().plot = Some("dispersion.pdf".into());
        assert_eq!(a.label(Open), "View files");
        key(&mut a, KeyCode::Char('n'));
        assert!(a.panels.is_empty() && a.work.is_none());
        key(&mut a, KeyCode::Char('o'));
        assert!(a.panels.last().unwrap().body.contains("dispersion.pdf"));
        assert!(a.work.is_none());
        a.desktop = true;
        a.activate(Desktop);
        assert_eq!(a.current(), Back);
        assert!(a.panels.last().unwrap().choices.contains(&ConfirmOpen));
        assert!(a.work.is_none());
    }

    #[test]
    fn a_broken_result_image_keeps_samples_and_does_not_trap_back_navigation() {
        let mut a = dummy();
        a.kitty = true;
        let r = result(include_str!("../tests/fixtures/cuda-saved-cpu.json"));
        a.source = Some(r.source.clone());
        a.run = Some(r);
        a.results();
        a.image_failed(anyhow::anyhow!("File was removed"));
        key(&mut a, KeyCode::Esc);
        assert_eq!(a.screen, Samples);
        assert!(render(&a, 80, 24).0.contains("Row 1 of 1"));
        key(&mut a, KeyCode::Esc);
        assert_eq!(a.screen, Setup);
        assert!(a.kitty);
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
    fn inventory(count: usize) -> Devices {
        let gpus = (0..count).map(|i| json!({
            "device":format!("cuda:{i}"), "name":format!("Research GPU {i}"), "max_phonon_atoms":85
        })).collect::<Vec<_>>();
        Devices::read(&json!({
            "default": if count == 0 {"cpu"} else {"cuda:0"},
            "status": if count == 0 {"cpu_only"} else {"available"},
            "reason": if count == 0 {"This environment has CPU-only PyTorch."} else {""},
            "cuda": gpus,
            "python": "/lab/bin/python"
        }))
        .unwrap()
    }
    #[test]
    fn choose_a_saved_head_in_build_settings_without_loading() {
        let mut a = dummy();
        a.cell = Some("atoms".into());
        a.folder = Some("fits".into());
        a.entries = vec![json!({
            "runtime":"installed", "recognition":"recognized", "family":"mace",
            "model_id":"fit", "display_name":"Test fit", "sha256":"b".repeat(64),
            "selection_flags":["--head"], "metadata":{"heads":["pt_head","Default","my fit"]}
        })];
        a.show(Models, Model);
        a.choose_model().unwrap();
        assert_eq!(a.screen, Configure);
        assert_eq!(a.current(), Variant(HEAD));
        assert!(a.panels.is_empty() && a.selection.as_ref().unwrap().needs_head());
        for (w, h) in [(76, 23), (80, 24), (112, 34)] {
            let view = render(&a, w, h).0;
            for label in [
                "Build settings",
                "Energy head",
                "Select a head",
                "Load model and plan",
            ] {
                assert!(view.contains(label), "{view}");
            }
        }
        key(&mut a, KeyCode::Tab);
        assert_eq!(a.current(), PlanBuild);
        key(&mut a, KeyCode::Enter);
        assert_eq!(a.current(), Variant(HEAD));
        assert!(a.panels.is_empty() && a.work.is_none() && a.editor.is_none());
        assert!(a.selection.as_ref().unwrap().choices[HEAD].is_empty());

        key(&mut a, KeyCode::Right);
        assert_eq!(a.selection.as_ref().unwrap().choices[HEAD], "pt_head");
        key(&mut a, KeyCode::Enter);
        assert_eq!(a.selection.as_ref().unwrap().choices[HEAD], "Default");
        assert_eq!(a.current(), Variant(HEAD));
        let (view, layout) = render(&a, 80, 24);
        let (row, field) = view
            .lines()
            .enumerate()
            .find(|(_, line)| line.contains("Energy head"))
            .unwrap();
        assert!(field.contains("Default") && field.contains("2/3"));
        let left = field.chars().position(|c| c == '‹').unwrap();
        layout.click(&mut a, left as u16, row as u16);
        assert_eq!(a.selection.as_ref().unwrap().choices[HEAD], "pt_head");
        key(&mut a, KeyCode::Left);
        assert_eq!(a.selection.as_ref().unwrap().choices[HEAD], "my fit");
        key(&mut a, KeyCode::Down);
        assert_eq!(a.current(), BuildDevice);
        key(&mut a, KeyCode::Tab);
        assert_eq!(a.current(), PlanBuild);
        assert!(a.panels.is_empty() && a.work.is_none() && a.editor.is_none());
        key(&mut a, KeyCode::Esc);
        assert_eq!(a.screen, Models);
    }
    #[test]
    fn single_and_late_head_choices() {
        let mut a = dummy();
        a.cell = Some("atoms".into());
        a.folder = Some("fits".into());
        a.entries = vec![json!({
            "runtime":"installed", "recognition":"recognized", "family":"mace",
            "model_id":"fit", "sha256":"a".repeat(64), "selection_flags":["--head"],
            "metadata":{"heads":["Only"]}
        })];
        a.show(Models, Model);
        a.choose_model().unwrap();
        assert_eq!(a.current(), PlanBuild);
        assert!(!a.sections()[0].contains(&Variant(HEAD)));
        assert!(render(&a, 80, 24).0.contains("Only"));

        a.entries[0]["metadata"] = json!({});
        a.entries[0]["model_id"] = json!("other");
        a.show(Models, Model);
        a.choose_model().unwrap();
        let error = json!({"schema":"mosaic.cli/1","command":"plan","ok":false,"result":null,
            "error":{"code":"invalid_argument","message":"choose","hint":"--head",
                "heads":(0..45).map(|i| format!("readout {i}")).collect::<Vec<_>>()}});
        a.failed(
            PlanBuild,
            crate::backend::decode("plan", 2, &error.to_string()).unwrap_err(),
        );
        assert_eq!(a.current(), Variant(HEAD));
        assert!(a.panels.is_empty() && a.selection.as_ref().unwrap().needs_head());
        key(&mut a, KeyCode::End);
        let view = render(&a, 80, 24).0;
        assert!(view.contains("Build settings") && view.contains("readout 44"));
        assert_eq!(a.selection.as_ref().unwrap().choices[HEAD], "readout 44");
        key(&mut a, KeyCode::PageUp);
        assert_eq!(a.selection.as_ref().unwrap().choices[HEAD], "readout 34");
        key(&mut a, KeyCode::Home);
        assert_eq!(a.selection.as_ref().unwrap().choices[HEAD], "readout 0");
        key(&mut a, KeyCode::Tab);
        assert_eq!(a.current(), PlanBuild);
    }
    #[test]
    fn a_required_head_is_not_a_cuda_error() {
        let mut a = dummy();
        a.set_devices(inventory(1), true);
        a.cell = Some("cell.cif".into());
        a.folder = Some("fits".into());
        a.entries = vec![json!({
            "runtime":"installed","recognition":"recognized","family":"mace",
            "model_id":"fit","sha256":"a".repeat(64),"selection_flags":["--head"]
        })];
        a.show(Models, Model);
        a.choose_model().unwrap();
        a.failed(
            PlanBuild,
            Refusal {
                code: "invalid_argument".into(),
                message: "choose exactly one MACE head from ['A', 'B']".into(),
                hint: String::new(),
                heads: Value::Null,
            }
            .into(),
        );
        assert_eq!(a.current(), Variant(0));
        assert!(!a.panels.last().unwrap().body.contains("cuda:0"));
        a.back();
        a.change(Acceleration, -1);
        a.failed(
            PlanBuild,
            Refusal {
                code: "ineligible".into(),
                message: "unqualified GPU architecture or CUDA runtime".into(),
                hint: String::new(),
                heads: Value::Null,
            }
            .into(),
        );
        assert_eq!(a.current(), Acceleration);
        assert!(a
            .panels
            .last()
            .unwrap()
            .body
            .contains("ordinary GPU execution"));
        a.activate(Acceleration);
        assert_eq!(a.selection.as_ref().unwrap().device, "cuda:0");
        assert_eq!(a.selection.as_ref().unwrap().acceleration, "auto");
        assert!(a.work.is_none());
    }
    #[test]
    fn only_detected_devices_can_be_selected() {
        for count in [0, 1, 2, 4] {
            let mut a = dummy();
            a.set_devices(inventory(count), true);
            a.cell = Some("cell.cif".into());
            a.folder = Some("fits".into());
            a.entries = vec![json!({
                "runtime":"installed", "recognition":"recognized", "family":"mace",
                "display_name":"my fit", "model_id":"fit", "sha256":"a".repeat(64),
                "selection_flags":["--head"]
            })];
            a.show(Models, Model);
            a.choose_model().unwrap();
            let preferred = if count == 0 { "cpu" } else { "cuda:0" };
            assert_eq!(a.selection.as_ref().unwrap().device, preferred);
            let draft = render(&a, 80, 24).0;
            assert!(
                draft.contains(if count == 0 {
                    "CPU-only PyTorch"
                } else {
                    "cuda:0"
                }),
                "{draft}"
            );
            for _ in 0..count + 1 {
                let id = a.selection.as_ref().unwrap().device.clone();
                if id == "cpu" {
                    a.change(Acceleration, -1);
                    assert_ne!(a.selection.as_ref().unwrap().acceleration, "cuda");
                } else {
                    assert!(id[5..].parse::<usize>().unwrap() < count);
                }
                a.change(BuildDevice, 1);
            }
            assert_eq!(a.selection.as_ref().unwrap().device, preferred);
            if count == 0 {
                a.activate(BuildDevice);
                assert!(a.panels.last().unwrap().body.contains("/lab/bin/python"));
                a.back();
            }
            a.source = Some(Source::read("test.npz".into(), false, &json!({"atoms": 2})));
            a.sync_analysis_device();
            a.show(Phonons, Device);
            assert_eq!(a.settings.device, preferred);
            assert_eq!(a.can_switch(Device), count > 0);
            let mut seen = vec![];
            for _ in 0..if count == 0 { 1 } else { count + 2 } {
                seen.push(a.settings.device.clone());
                a.change(Device, 1);
            }
            assert_eq!(a.settings.device, preferred);
            seen.sort();
            seen.dedup();
            assert_eq!(seen.len(), if count == 0 { 1 } else { count + 2 });
            assert!(seen.contains(&"cpu".to_string()));
            for i in 0..count {
                assert!(seen.contains(&format!("cuda:{i}")));
            }
        }
    }
    #[test]
    fn refresh_respects_manual_cpu_and_environment_changes_clear_stale_devices() {
        let mut a = dummy();
        a.source = Some(Source::read("tiny.npz".into(), false, &json!({"atoms":1})));
        a.set_devices(inventory(2), true);
        assert_eq!(a.settings.device, "cuda:0");
        a.change(Device, 1);
        assert_eq!(a.settings.device, "cuda:1");
        a.change(Device, 1);
        assert_eq!(a.settings.device, "cpu");
        a.set_devices(inventory(2), false);
        assert_eq!(a.settings.device, "cpu");
        a.set_devices(inventory(2), true);
        a.change(Device, 1);
        assert_eq!(a.settings.device, "cuda:1");
        a.set_devices(inventory(1), true);
        assert_eq!(a.settings.device, "cuda:0");
        a.set_devices(inventory(0), true);
        assert_eq!(a.settings.device, "cpu");
        a.source = Some(Source::read(
            "big.npz".into(),
            false,
            &json!({"diagnostics":{"atoms":86}}),
        ));
        a.set_devices(inventory(1), true);
        assert_eq!(a.settings.device, "cpu");
        assert!(a.can_switch(BuildDevice));
        assert!(!a.can_switch(Device));
        a.activate(Device);
        assert!(a.panels.last().unwrap().body.contains("86 atoms"));
    }
    #[test]
    fn malformed_inventories_are_rejected() {
        for id in ["cuda:1 --invalid", "cpu", "cuda:-1", "cuda:01"] {
            let row = json!({"device":id,"name":"GPU","max_phonon_atoms":85});
            assert!(
                Devices::read(&json!({"status":"available","default":id,"cuda":[row]})).is_err()
            );
        }
        assert!(
            Devices::read(&json!({"status":"available","default":"cuda:0","cuda":[]})).is_err()
        );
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
            a.activate(PlanBuild);
            assert_eq!(a.focus, Variant(field));
            assert!(a.work.is_none());
            for (w, h) in [(76, 23), (80, 24), (102, 30), (112, 34)] {
                let view = render(&a, w, h).0;
                assert_eq!(view.contains("JSON config"), family == "mace");
                for label in ["Template", "Build device", "Acceleration", "IFC file"] {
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
                    !view.contains("Template pin")
                        && !view.contains("SHA-256")
                        && !view.contains("JSON config")
                        && view.contains("IFC file")
                        && view.contains("Loading a model can run code"),
                    "{view}"
                );
            }
            a.apply(Variant(models::TEMPLATE), "").unwrap();
            assert!(a.selection.as_ref().unwrap().choices[models::TEMPLATE].is_empty());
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
    fn automatic_setup_waits_for_an_explicit_choice() {
        let mut a = dummy();
        a.launcher = Some(a.env.clone());
        a.version = env!("CARGO_PKG_VERSION").into();
        a.cell = Some("cell.extxyz".into());
        a.folder = Some("my models".into());
        a.show(Library, Scan);
        assert!(a.sections()[0].contains(&SaveFolder));
        a.show(Models, Model);
        a.start(Model, "Looking for an environment", |_, _| {
            Ok(Done::SetupNeeded("MACE".into(), "cpu".into()))
        });
        while !a.work.as_ref().unwrap().job.finished() {
            std::thread::yield_now();
        }
        a.tick();
        assert_eq!(a.current(), CreateEnv);
        let (screen, _) = render(&a, 80, 24);
        assert!(screen.contains("Set up MACE?") && screen.contains("Set up and use"));
        a.activate(Back);
        assert!(a.work.is_none() && a.selection.is_none() && a.devices.unchecked());
        a.manual = true;
        assert!(!a.automatic());
    }

    #[test]
    fn choosing_a_local_fit_goes_straight_to_plan_without_loading() {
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
        assert_eq!(a.focus, PlanBuild);
        assert!(a.work.is_none() && a.editor.is_none());
        // A double Enter while choosing must never accidentally execute a file.
        a.last_enter = Some(Instant::now());
        key(&mut a, KeyCode::Enter);
        assert!(a.work.is_none());
        for (w, h) in [(80, 24), (112, 34)] {
            let view = render(&a, w, h).0;
            assert!(view.contains("Loading a model can run code"));
            assert!(!view.contains("SHA-256") && !view.contains("Trusted pin"));
            assert!(view.contains("Load model and plan"));
        }
    }
}
