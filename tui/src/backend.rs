//! The only boundary to the installed MOSAIC program. All calls run on a worker.
use anyhow::{anyhow, bail, ensure, Context, Result};
use serde_json::Value;
use std::{
    ffi::OsStr,
    fs,
    io::{self, Read},
    os::fd::AsRawFd,
    os::unix::{
        fs::{MetadataExt, PermissionsExt},
        process::CommandExt,
    },
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};
use tempfile::TempDir;

#[derive(Debug, Clone, PartialEq)]
pub struct Backend {
    pub program: PathBuf,
    pub python: bool,
    pub driver: Option<PathBuf>,
}

// Older environments with the same CLI schema remain usable. The selected
// Python installation supplies the model formats and settings it supports.
const COMPATIBLE: &[&str] = &[
    env!("CARGO_PKG_VERSION"),
    "1.0.3",
    "1.0.2",
    "1.0.1",
    "1.0.0+local.1",
    "1.0.0",
    "0.7.6+local.1",
    "0.7.6",
    "0.7.5+local.4",
    "0.7.5+local.3",
    "0.7.5+local.2",
    "0.7.5+local.1",
    "0.7.5",
    "0.7.4",
    "0.7.3",
    "0.7.2",
    "0.7.2rc2",
];

impl Backend {
    pub fn command(&self) -> Command {
        let mut cmd = Command::new(&self.program);
        // The TUI binds the plan, device menu and build to one interpreter.
        cmd.env("MOSAIC_ENV", "current");
        if let Some(driver) = &self.driver {
            cmd.args(["-I", "-B"]).arg(driver);
        } else if self.python {
            // A file named mosaic.py next to the user's IFC must not shadow
            // the package in the selected interpreter (MOSAIC uses Python 3.11+).
            cmd.args(["-P", "-m", "mosaic"]);
        }
        cmd
    }

    pub fn version(&self, io: &Progress) -> Result<String> {
        let value = io.plain(self.command().arg("--version"))?;
        let version = value.trim();
        ensure!(
            COMPATIBLE.contains(&version),
            "Expected one of these MOSAIC versions ({}). Received {version:.64}",
            COMPATIBLE.join(", ")
        );
        Ok(version.into())
    }

    pub fn json(
        &self,
        io: &Progress,
        op: &str,
        args: impl IntoIterator<Item = impl AsRef<OsStr>>,
    ) -> Result<Value> {
        let mut cmd = self.command();
        cmd.args(op.split_ascii_whitespace())
            .args(args)
            .arg("--json");
        let (status, stdout) = io.capture(&mut cmd)?;
        let result = decode(op, status, &stdout);
        if result.is_err() {
            io.note(&format!("Exit {status}\n{stdout}"));
        }
        result
    }
}

#[derive(Debug)]
pub struct Refusal {
    pub code: String,
    pub message: String,
    pub hint: String,
    pub heads: Value,
}
impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}\n{}\n{}", self.message, self.hint, self.code)
    }
}
impl std::error::Error for Refusal {}

// Released 1.0.0 CLIs only report available heads in the error from a
// requested load. Accept a complete list of plain quoted names. Never
// interpret Python escapes or take a partial match from a diagnostic.
fn legacy_heads(message: &str) -> Option<Value> {
    let mut rest = message
        .strip_prefix("choose exactly one MACE head from [")?
        .strip_suffix(']')?;
    let mut heads = Vec::new();
    loop {
        let quote = rest.chars().next()?;
        if !matches!(quote, '\'' | '"') || heads.len() >= 256 {
            return None;
        }
        let (name, suffix) = rest[1..].split_once(quote)?;
        if name.contains('\\') || name.len() > 2048 {
            return None;
        }
        heads.push(Value::String(name.into()));
        if suffix.is_empty() {
            return Some(Value::Array(heads));
        }
        rest = suffix.strip_prefix(", ")?;
    }
}

pub fn decode(op: &str, status: i32, stdout: &str) -> Result<Value> {
    let mut doc: Value = serde_json::from_str(stdout).with_context(|| {
        format!("{op} exited with status {status} without a valid JSON response")
    })?;
    ensure!(
        doc["schema"] == "mosaic.cli/1" && doc["command"] == op,
        "Unexpected MOSAIC schema or command for {op}"
    );
    let err = &doc["error"];
    if status == 0
        && doc["ok"] == true
        && doc["result"].is_object()
        && doc.get("error") == Some(&Value::Null)
    {
        return Ok(doc["result"].take());
    }
    if status == 2 && doc["ok"] == false && doc.get("result") == Some(&Value::Null) {
        if let (Some(code), Some(message), Some(hint)) = (
            err["code"].as_str(),
            err["message"].as_str(),
            err["hint"].as_str(),
        ) {
            return Err(Refusal {
                code: code.into(),
                message: message.into(),
                hint: hint.into(),
                heads: match err.get("heads") {
                    Some(heads) => heads.clone(),
                    None if matches!(op, "plan" | "build") && code == "invalid_argument" => {
                        legacy_heads(message).unwrap_or(Value::Null)
                    }
                    None => Value::Null,
                },
            }
            .into());
        }
    }
    bail!("Inconsistent {op} response (exit {status}). See the log.")
}

// Strip control codes even inside values returned by the JSON decoder.
pub fn clean(text: &str) -> String {
    text.chars()
        .map(|c| {
            if c.is_control() || matches!(c,'\u{202a}'..='\u{202e}'|'\u{2066}'..='\u{2069}') {
                '�'
            } else {
                c
            }
        })
        .collect()
}

#[derive(Default)]
pub struct Progress {
    stopped: AtomicBool,
    log: Mutex<Vec<u8>>,
    stage: Mutex<String>,
}
impl Progress {
    pub fn stage(&self, stage: &str) {
        *self.stage.lock().unwrap() = stage.to_string();
    }
    pub fn title(&self) -> String {
        self.stage.lock().unwrap().clone()
    }
    pub fn stopped(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
    }
    pub fn check(&self) -> Result<()> {
        ensure!(!self.stopped(), "Cancelled");
        Ok(())
    }
    pub fn log(&self) -> String {
        String::from_utf8_lossy(&self.log.lock().unwrap()).to_string()
    }
    pub fn note(&self, s: &str) {
        self.append(format!("{s}\n").as_bytes());
    }
    fn append(&self, bytes: &[u8]) {
        let mut log = self.log.lock().unwrap();
        log.extend_from_slice(bytes);
        let excess = log.len().saturating_sub(65536);
        if excess > 0 {
            log.drain(..excess);
        }
    }
    pub fn plain(&self, command: &mut Command) -> Result<String> {
        let (status, text) = self.capture(command)?;
        self.note(&text);
        ensure!(
            status == 0,
            "MOSAIC exited with status {status}. View the log for details."
        );
        Ok(text)
    }
    pub fn open_desktop(&self, path: &Path) -> Result<()> {
        let mut cmd = if cfg!(target_os = "macos") {
            Command::new("open")
        } else if std::env::var_os("PATH").is_some_and(|path| {
            std::env::split_paths(&path).any(|dir| dir.join("xdg-open").is_file())
        }) {
            Command::new("xdg-open")
        } else {
            let mut gio = Command::new("gio");
            gio.arg("open");
            gio
        };
        let (status, text) = self.capture(cmd.arg(path))?;
        self.note(&text);
        ensure!(
            status == 0,
            "The desktop viewer could not open this file (exit {status})."
        );
        Ok(())
    }
    fn capture(&self, cmd: &mut Command) -> Result<(i32, String)> {
        self.check()?;
        self.note(&format!("\n{cmd:?}"));
        let mut child = cmd
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .process_group(0)
            .spawn()
            .map_err(|err| {
                let program = cmd.get_program();
                if program == "mosaic" && err.kind() == io::ErrorKind::NotFound {
                    anyhow!("Cannot launch mosaic. It is missing from PATH. Choose the Python environment where you installed mosaic-ifc.")
                } else {
                    anyhow!("Cannot launch {}. {err}", program.to_string_lossy())
                }
            })?;
        let result = self.collect(&mut child);
        if result.is_err() && child.try_wait().ok().flatten().is_none() {
            signal_group(&child, libc::SIGKILL);
            let _ = child.wait();
        }
        result
    }

    // Drain both pipes in bounded turns so a noisy backend cannot block cancellation.
    fn collect(&self, child: &mut Child) -> Result<(i32, String)> {
        let mut out = child.stdout.take().unwrap();
        let mut err = child.stderr.take().unwrap();
        for fd in [out.as_raw_fd(), err.as_raw_fd()] {
            // SAFETY: these descriptors are held exclusively by this worker.
            if unsafe { libc::fcntl(fd, libc::F_SETFL, libc::O_NONBLOCK) } < 0 {
                return Err(io::Error::last_os_error().into());
            }
        }
        let mut buf = [0u8; 16384];
        let mut stdout = Vec::new();
        let mut stopping = None;
        let mut status = None;
        loop {
            let mut read_any = false;
            for stream in 0..2 {
                let pipe: &mut dyn Read = if stream == 0 { &mut out } else { &mut err };
                match pipe.read(&mut buf) {
                    Ok(0) => {}
                    Ok(n) => {
                        read_any = true;
                        if stream == 0 {
                            ensure!(
                                stdout.len() + n <= 16 * 1024 * 1024,
                                "MOSAIC response exceeded 16 MiB"
                            );
                            stdout.extend_from_slice(&buf[..n]);
                        } else {
                            self.append(&buf[..n]);
                        }
                    }
                    Err(e)
                        if matches!(
                            e.kind(),
                            io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
                        ) => {}
                    Err(e) => return Err(e.into()),
                }
            }
            if let Some(exit) = status {
                if !read_any {
                    self.check()?;
                    let exit: std::process::ExitStatus = exit;
                    let code = exit
                        .code()
                        .ok_or_else(|| anyhow!("MOSAIC terminated by signal ({exit})"))?;
                    return Ok((
                        code,
                        String::from_utf8(stdout).context("Non-UTF-8 MOSAIC response")?,
                    ));
                }
            } else {
                if self.stopped() {
                    let since = stopping.get_or_insert_with(|| {
                        signal_group(child, libc::SIGTERM);
                        Instant::now()
                    });
                    if since.elapsed() >= Duration::from_millis(700) {
                        signal_group(child, libc::SIGKILL);
                    }
                }
                status = child.try_wait()?;
                if !read_any && status.is_none() {
                    thread::sleep(Duration::from_millis(15));
                }
            }
        }
    }
}
fn signal_group(child: &Child, signal: i32) {
    // SAFETY: a new process group was created at spawn. The child is still owned.
    unsafe {
        libc::kill(-(child.id() as i32), signal);
    }
}

pub struct Job<T> {
    pub io: Arc<Progress>,
    pub started: Instant,
    thread: Option<JoinHandle<Result<T>>>,
}
impl<T: Send + 'static> Job<T> {
    pub fn spawn(title: &str, task: impl FnOnce(&Progress) -> Result<T> + Send + 'static) -> Self {
        let io = Arc::new(Progress::default());
        io.stage(title);
        let worker = io.clone();
        let thread = thread::spawn(move || task(&worker));
        Self {
            io,
            started: Instant::now(),
            thread: Some(thread),
        }
    }
    pub fn finished(&self) -> bool {
        self.thread.as_ref().unwrap().is_finished()
    }
    pub fn finish(&mut self) -> Result<T> {
        self.thread
            .take()
            .unwrap()
            .join()
            .map_err(|_| anyhow!("Background worker failed"))?
    }
    pub fn cancel(&self) {
        self.io.stopped.store(true, Ordering::Release);
    }
}
impl<T> Drop for Job<T> {
    fn drop(&mut self) {
        if let Some(thread) = self.thread.take() {
            self.io.stopped.store(true, Ordering::Release);
            let _ = thread.join();
        }
    }
}

/// Files stay in a private sibling directory until the child and validation succeed.
pub struct Staging {
    dir: TempDir,
    files: Vec<PathBuf>,
}
pub fn vacant(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.into()),
        Ok(_) => bail!("{} already exists. Choose a new file name.", path.display()),
    }
}
impl Staging {
    pub fn new(files: Vec<PathBuf>) -> Result<Self> {
        for path in &files {
            vacant(path)?;
        }
        let parent = files[0].parent().context("Choose an output directory")?;
        fs::create_dir_all(parent)
            .with_context(|| format!("Cannot create {}", parent.display()))?;
        let dir = tempfile::Builder::new()
            .prefix(".mosaic-")
            .permissions(fs::Permissions::from_mode(0o700))
            .tempdir_in(parent)?;
        Ok(Self { dir, files })
    }
    pub fn local(&self, i: usize) -> PathBuf {
        self.dir.path().join(self.files[i].file_name().unwrap())
    }
    pub fn publish(&self, io: &Progress) -> Result<()> {
        for i in 0..self.files.len() {
            let meta = fs::symlink_metadata(self.local(i))
                .context("MOSAIC did not produce the requested file")?;
            ensure!(
                meta.is_file() && meta.len() > 0,
                "MOSAIC produced an empty or invalid file"
            );
        }
        io.check()?;
        for (i, path) in self.files.iter().enumerate() {
            // A hard link is atomic and never replaces a competing file or symlink.
            if let Err(e) = fs::hard_link(self.local(i), path) {
                for (j, p) in self.files[..i].iter().enumerate() {
                    if let (Ok(a), Ok(b)) =
                        (fs::symlink_metadata(self.local(j)), fs::symlink_metadata(p))
                    {
                        if (a.dev(), a.ino()) == (b.dev(), b.ino()) {
                            let _ = fs::remove_file(p);
                        }
                    }
                }
                return Err(e).with_context(|| {
                    format!(
                        "Cannot save {}. Choose another destination.",
                        path.display()
                    )
                });
            }
            io.note(&format!("Saved {}", path.display()));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn keeps_previous_cli_environments_available() {
        for version in [
            "1.0.3",
            "1.0.2",
            "1.0.1",
            "1.0.0+local.1",
            "1.0.0",
            "0.7.6+local.1",
            "0.7.6",
            "0.7.5+local.4",
            "0.7.5",
            "0.7.4",
            "0.7.3",
            "0.7.2",
            "0.7.2rc2",
        ] {
            assert!(COMPATIBLE.contains(&version));
        }
        assert!(!COMPATIBLE.contains(&"0.7.1"));
    }

    #[test]
    fn released_head_refusal_is_data_only() {
        let response = serde_json::json!({
            "schema":"mosaic.cli/1", "command":"plan", "ok":false, "result":null,
            "error":{"code":"invalid_argument", "hint":"See 'mosaic plan --help'.",
                "message":"choose exactly one MACE head from ['pt_head', 'Default']"}
        });
        let error = decode("plan", 2, &response.to_string()).unwrap_err();
        assert_eq!(
            error.downcast_ref::<Refusal>().unwrap().heads,
            serde_json::json!(["pt_head", "Default"])
        );
        assert_eq!(
            legacy_heads("choose exactly one MACE head from ['A, B', \"O'Brien\"]"),
            Some(serde_json::json!(["A, B", "O'Brien"]))
        );
        for malformed in ["['a', other()]", "['a'] more", "['a', 'b'", "['a\\nb']"] {
            assert!(
                legacy_heads(&format!("choose exactly one MACE head from {malformed}")).is_none()
            );
        }
    }
    #[test]
    fn release_contract() {
        for file in fs::read_dir("tests/fixtures").unwrap() {
            let path = file.unwrap().path();
            if path.extension().is_none_or(|e| e != "json") {
                continue;
            }
            let raw = fs::read_to_string(&path).unwrap();
            let doc: Value = serde_json::from_str(&raw).unwrap();
            let op = doc["command"].as_str().unwrap();
            let exit = if doc["ok"] == true { 0 } else { 2 };
            let out = decode(op, exit, &raw);
            if exit == 0 {
                assert_eq!(out.unwrap(), doc["result"]);
            } else {
                let e = out.unwrap_err().downcast::<Refusal>().unwrap();
                assert_eq!(doc["error"]["code"], e.code);
                assert_eq!(doc["error"]["hint"], e.hint);
            }
            assert!(decode(op, 1, &raw).is_err());
            assert!(decode("other", exit, &raw).is_err());
            assert!(decode(op, exit, &raw.replace("cli/1", "cli/2")).is_err());
            assert!(decode(op, exit, &format!("{raw}{{}}")).is_err());
        }
    }
    #[test]
    fn rejects_malformed_success() {
        let body = include_str!("../tests/fixtures/plan.json");
        for field in ["schema", "ok", "error", "result", "command"] {
            let mut response: Value = serde_json::from_str(body).unwrap();
            response.as_object_mut().unwrap().remove(field);
            assert!(decode("plan", 0, &response.to_string()).is_err());
        }
        assert_eq!(clean("visible\x1b[H\r\n"), "visible�[H��");
    }
    #[test]
    fn atomic_no_replace_and_private_staging() {
        let d = tempfile::tempdir().unwrap();
        let files = vec![d.path().join("a.csv"), d.path().join("a.svg")];
        let tmp = Staging::new(files.clone()).unwrap();
        assert_eq!(tmp.dir.path().metadata().unwrap().mode() & 0o077, 0);
        fs::write(tmp.local(0), "data").unwrap();
        fs::write(tmp.local(1), "plot").unwrap();
        fs::write(&files[1], "other program").unwrap();
        assert!(tmp.publish(&Progress::default()).is_err());
        assert!(!files[0].exists());
        assert_eq!(fs::read_to_string(&files[1]).unwrap(), "other program");
        std::os::unix::fs::symlink("missing", &files[0]).unwrap();
        assert!(vacant(&files[0]).is_err());
    }
}
