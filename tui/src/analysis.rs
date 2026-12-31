use crate::backend::{Backend, Progress, Staging};
use anyhow::{ensure, Context, Result};
use csv::StringRecord;
use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
};

pub const MANUAL: &str = "GAMMA:0,0,0 X:.5,0,0 | Y:0,.5,-.5 GAMMA:0,0,0";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Source {
    pub file: PathBuf,
    pub example: bool,
    pub atoms: u64,
    pub engine: Option<String>,
    pub device: Option<String>,
}
impl Source {
    pub fn read(file: PathBuf, example: bool, report: &Value) -> Self {
        let metadata = report.get("metadata").unwrap_or(report);
        Self {
            file,
            example,
            atoms: report["atoms"]
                .as_u64()
                .or(report["diagnostics"]["atoms"].as_u64())
                .unwrap_or(1),
            engine: metadata["engine"]
                .as_str()
                .or(metadata["actual_engine"].as_str())
                .map(String::from),
            device: metadata["device"].as_str().map(String::from),
        }
    }
}
pub fn path_str(p: &Path) -> Result<&str> {
    p.to_str().context("MOSAIC needs a UTF-8 file path")
}
pub fn example(env: &Backend, io: &Progress, file: PathBuf) -> Result<Source> {
    let tmp = Staging::new(vec![file.clone()])?;
    let stdout = io.plain(env.command().arg("example").arg(tmp.local(0)))?;
    ensure!(
        stdout.contains(path_str(&tmp.local(0))?),
        "Unexpected response to example"
    );
    let mut src = inspect(env, io, &tmp.local(0))?;
    tmp.publish(io)?;
    src.file = file;
    src.example = true;
    Ok(src)
}
pub fn inspect(env: &Backend, io: &Progress, file: &Path) -> Result<Source> {
    ensure!(file.is_file(), "Choose an existing .npz file.");
    io.stage("Reading IFC file");
    let report: Value = serde_json::from_str(
        &io.plain(env.command().arg("inspect").arg(file))
            .context("MOSAIC could not read this IFC file. Choose another .npz file.")?,
    )?;
    ensure!(report.is_object(), "Unexpected IFC inspection response");
    Ok(Source::read(file.into(), false, &report))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Bands,
    Point,
    Mesh,
}
impl Mode {
    pub const ALL: [Mode; 3] = [Self::Bands, Self::Point, Self::Mesh];
    pub fn name(self) -> &'static str {
        match self {
            Self::Bands => "Phonon bands",
            Self::Point => "Single q point",
            Self::Mesh => "q-point mesh",
        }
    }
    pub fn action(self) -> &'static str {
        match self {
            Self::Bands => "Calculate bands",
            Self::Point => "Calculate frequencies",
            Self::Mesh => "Calculate mesh frequencies",
        }
    }
    pub fn edit(self) -> &'static str {
        match self {
            Self::Bands => "Edit band path",
            Self::Point => "Edit q point",
            Self::Mesh => "Edit mesh",
        }
    }
    pub fn field(self) -> &'static str {
        match self {
            Self::Bands => "Band path",
            Self::Point => "Fractional q point",
            Self::Mesh => "Mesh dimensions",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Settings {
    pub mode: Mode,
    pub auto: bool,
    pub path: String,
    pub intervals: String,
    pub symprec: String,
    pub q: String,
    pub mesh: String,
    pub device: String,
    pub fourier: String,
    pub batch: String,
    pub workspace: String,
    pub plot: String,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            mode: Mode::Bands,
            auto: true,
            path: MANUAL.into(),
            intervals: "40".into(),
            symprec: "1e-5".into(),
            q: "0 .375 .3125".into(),
            mesh: "8 8 8".into(),
            device: "cpu".into(),
            fourier: "auto".into(),
            batch: String::new(),
            workspace: String::new(),
            plot: "svg".into(),
        }
    }
}
impl Settings {
    pub fn route(&self) -> &str {
        match self.mode {
            Mode::Bands if self.auto => "Automatic",
            Mode::Bands => &self.path,
            Mode::Point => &self.q,
            Mode::Mesh => &self.mesh,
        }
    }
    pub fn extension(&self) -> Option<&str> {
        (self.mode == Mode::Bands && !self.plot.is_empty()).then_some(self.plot.as_str())
    }
    pub fn requested(&self) -> &str {
        if self.mode == Mode::Mesh {
            "cpu"
        } else {
            &self.device
        }
    }
    pub fn args(&self) -> Vec<String> {
        let mut args = Vec::new();
        if self.mode == Mode::Bands {
            let path = if self.auto { "auto" } else { &self.path };
            args.extend([
                "--path".into(),
                path.into(),
                "--intervals".into(),
                self.intervals.clone(),
            ]);
            if self.auto {
                args.extend(["--symprec".into(), self.symprec.clone()]);
            }
        } else {
            args.push(
                if self.mode == Mode::Point {
                    "--q"
                } else {
                    "--mesh"
                }
                .into(),
            );
            args.extend(self.route().split_whitespace().map(String::from));
        }
        args.extend(["--device".into(), self.requested().into()]);
        if !self.batch.is_empty() {
            args.extend(["--batch".into(), self.batch.clone()]);
        }
        if self.mode != Mode::Mesh {
            args.extend(["--fourier".into(), self.fourier.clone()]);
            if !self.workspace.is_empty() {
                args.extend(["--workspace-bytes".into(), self.workspace.clone()]);
            }
        }
        args
    }
}

pub fn file_stem(path: &Path) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("fc")
        .into()
}
pub fn unique(dir: &Path, base: &str, extensions: &[&str]) -> String {
    for n in 1.. {
        let stem = if n == 1 {
            base.to_string()
        } else {
            format!("{base}-{n:02}")
        };
        if extensions
            .iter()
            .all(|ext| fs::symlink_metadata(dir.join(format!("{stem}.{ext}"))).is_err())
        {
            return stem;
        }
    }
    unreachable!()
}
pub fn filename(value: &str) -> Result<()> {
    ensure!(
        !value.trim().is_empty()
            && value != "."
            && value != ".."
            && !value.contains('/')
            && !value.contains(char::is_control),
        "Enter a file name without a folder."
    );
    Ok(())
}

#[derive(Debug)]
pub struct Run {
    pub source: Source,
    pub settings: Settings,
    pub env: Backend,
    pub summary: Value,
    pub csv: PathBuf,
    pub plot: Option<PathBuf>,
    pub rows: Vec<StringRecord>,
    pub log: String,
}
impl Run {
    pub fn calculate(
        env: Backend,
        io: &Progress,
        source: Source,
        settings: Settings,
        folder: PathBuf,
        stem: String,
    ) -> Result<Self> {
        filename(&stem)?;
        let bands = settings.mode == Mode::Bands;
        let csv = folder.join(format!("{stem}.csv"));
        let plot = settings
            .extension()
            .map(|ext| folder.join(format!("{stem}.{ext}")));
        let tmp = Staging::new(std::iter::once(csv.clone()).chain(plot.clone()).collect())?;
        let mut args = vec![path_str(&source.file)?.to_string()];
        args.extend(settings.args());
        args.extend(["-o".to_string(), path_str(&tmp.local(0))?.to_string()]);
        if plot.is_some() {
            args.extend(["--plot".to_string(), path_str(&tmp.local(1))?.to_string()]);
        }
        io.stage(settings.mode.action());
        let mut summary = env.json(io, if bands { "bands" } else { "phonons" }, args)?;
        ensure!(
            summary["ifc"] == path_str(&source.file)? && summary["csv"] == path_str(&tmp.local(0))?,
            "Unexpected analysis files"
        );
        if plot.is_some() {
            ensure!(
                summary["plot"] == path_str(&tmp.local(1))?,
                "Unexpected figure file"
            );
        }
        let device = summary["execution"]["selected_device"]
            .as_str()
            .context("Missing analysis device")?;
        ensure!(
            settings.requested() == "auto" || settings.requested() == device,
            "MOSAIC returned a different analysis device"
        );
        io.stage("Checking saved samples");
        let rows = read_samples(&tmp.local(0), bands, &summary, io)?;
        // Preserve the final paths, independent of any subsequent edits.
        summary["csv"] = path_str(&csv)?.into();
        if let Some(p) = &plot {
            summary["plot"] = path_str(p)?.into();
        }
        io.note(&serde_json::to_string_pretty(&summary)?);
        tmp.publish(io)?;
        Ok(Self {
            source,
            settings,
            env,
            summary,
            csv,
            plot,
            rows,
            log: io.log(),
        })
    }
    pub fn bands(&self) -> bool {
        self.settings.mode == Mode::Bands
    }
    pub fn start(&self) -> usize {
        if self.bands() {
            7
        } else {
            3
        }
    }
    pub fn modes(&self) -> usize {
        self.rows[0].len() - self.start()
    }
}
pub fn read_samples(
    file: &Path,
    bands: bool,
    summary: &Value,
    io: &Progress,
) -> Result<Vec<StringRecord>> {
    let mut reader = csv::Reader::from_path(file)?;
    let h = reader.headers()?;
    let mut columns = if bands {
        vec!["segment", "break_before", "label", "distance_A^-1"]
    } else {
        vec![]
    };
    columns.extend(["qx", "qy", "qz"]);
    let start = columns.len();
    let modes = summary["modes"].as_u64().context("Missing mode count")? as usize;
    ensure!(
        modes > 0
            && h.len().checked_sub(start) == Some(modes)
            && h.iter().take(start).eq(columns)
            && (0..modes).all(|i| h[start + i] == format!("nu_{}_THz", i + 1))
            && summary["units"]["frequency"] == "THz",
        "Unexpected frequency CSV header or units"
    );
    let mut rows = Vec::new();
    let mut jumps = 0u64;
    let mut segments = 0u64;
    for record in reader.records() {
        io.check()?;
        let row = record?;
        if bands {
            let segment = row[0].parse::<u64>()?;
            if segment == segments {
                segments += 1;
            }
            ensure!(
                segment.checked_add(1) == Some(segments) && matches!(&row[1], "0" | "1"),
                "Unexpected segment data"
            );
            jumps += u64::from(&row[1] == "1");
        }
        ensure!(
            row.iter()
                .skip(if bands { 3 } else { 0 })
                .all(|s| s.parse::<f64>().is_ok_and(f64::is_finite)),
            "Invalid numeric sample at row {}",
            rows.len() + 1
        );
        rows.push(row);
    }
    ensure!(
        !rows.is_empty()
            && summary["points"] == rows.len()
            && (!bands || (summary["segments"] == segments && summary["breaks"] == jumps)),
        "Incomplete CSV or inconsistent segment counts"
    );
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires MOSAIC_TEST_BIN with automatic paths and plotting"]
    fn actual_install() {
        let bin = std::env::var_os("MOSAIC_TEST_BIN").expect("Set MOSAIC_TEST_BIN");
        let env = Backend {
            program: bin.into(),
            python: false,
            driver: None,
        };
        let d = tempfile::Builder::new()
            .prefix("test with spaces ")
            .tempdir()
            .unwrap();
        let io = Progress::default();
        env.version(&io).unwrap();
        let source = example(&env, &io, d.path().join("my IFC.npz")).unwrap();
        let run = Run::calculate(
            env,
            &io,
            source,
            Settings::default(),
            d.path().into(),
            "my bands".into(),
        )
        .unwrap();
        assert_eq!((run.rows.len(), run.modes()), (287, 12));
        assert_eq!(run.summary["segments"], 7);
        assert_eq!(run.summary["breaks"], 3);
        let (x, y) = (&run.rows[40], &run.rows[41]);
        assert_eq!((&x[2], &y[2], &y[1]), ("X", "Y", "1"));
        assert_eq!(&x[3], &y[3]);
        assert_ne!(&x[4], &y[4]);
        assert!(fs::read_to_string(run.plot.unwrap())
            .unwrap()
            .contains("<svg"));
        if let Ok(reference) = std::env::var("MOSAIC_TEST_CSV") {
            assert!(fs::read(run.csv).unwrap() == fs::read(reference).unwrap());
        }
    }
}

#[cfg(test)]
mod sample_tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn signed_and_repeated_endpoints() {
        let mut sheet =
            String::from("segment,break_before,label,distance_A^-1,qx,qy,qz,nu_1_THz\n");
        sheet.push_str(
            "0,0,X,1,.5,0,0,-1e-16\n1,1,Y,1,0,.5,0,+1e-20\n1,0,G,2,0,0,0,0\n2,0,G,2,0,0,0,0\n",
        );
        let path = tempfile::NamedTempFile::new().unwrap();
        fs::write(path.path(), sheet).unwrap();
        let mut report =
            json!({"units":{"frequency":"THz"},"modes":1,"segments":3,"breaks":1,"points":4});
        let rows = read_samples(path.path(), true, &report, &Progress::default()).unwrap();
        assert_eq!((&rows[0][7], &rows[1][7]), ("-1e-16", "+1e-20"));
        assert_eq!((&rows[2][2], &rows[3][2]), ("G", "G"));
        report["points"] = json!(5);
        assert!(read_samples(path.path(), true, &report, &Progress::default()).is_err());
    }
    #[test]
    fn manual_path_is_one_argument() {
        let settings = Settings {
            auto: false,
            ..Settings::default()
        };
        assert_eq!(settings.args()[1], MANUAL);
        assert!(settings.args()[1].contains('|'));
    }
}
