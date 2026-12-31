//! Model inventory is data. Only explicit plan/build requests may load weights.
use crate::{
    analysis::path_str,
    backend::{vacant, Backend, Progress, Staging},
};
use anyhow::{ensure, Context, Result};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io,
    path::{Path, PathBuf},
};

pub fn text<'a>(v: &'a Value, key: &str) -> &'a str {
    v[key].as_str().unwrap_or("unrecorded")
}
pub fn list(v: &Value, key: &str) -> String {
    v[key]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect::<Vec<_>>()
        .join(", ")
}
pub fn scan(
    env: &Backend,
    io: &Progress,
    folder: Option<PathBuf>,
) -> Result<(PathBuf, Vec<Value>)> {
    let mut args = Vec::new();
    if let Some(p) = folder {
        args.extend(["--model-dir".into(), p.into_os_string()]);
    }
    let mut report = env.json(io, "models list", args)?;
    let folder = report["model_dir"]
        .as_str()
        .context("Missing model directory")?
        .into();
    let entries = std::mem::take(
        report["entries"]
            .as_array_mut()
            .context("Missing model inventory")?,
    );
    ensure!(
        entries.iter().all(|e| e["model_id"].is_string()),
        "Invalid inventory entry"
    );
    Ok((folder, entries))
}

pub const HEAD: usize = 0;
pub const CONFIG: usize = 4;
pub const TEMPLATE: usize = 5;
pub const VARIANTS: [(&str, &str); 6] = [
    ("--head", "Energy head"),
    ("--modal", "Modality"),
    ("--model-key", "Model key"),
    ("--species-map", "Species map"),
    ("--config", "JSON config"),
    ("--template", "Template"),
];

// Never turn a malformed or partial list into a different set of choices.
fn head_names(value: &Value) -> Vec<String> {
    let Some(names) = value.as_array().filter(|a| a.len() <= 256) else {
        return vec![];
    };
    let mut heads = Vec::with_capacity(names.len());
    for name in names {
        let Some(name) = name.as_str() else {
            return vec![];
        };
        if name.trim().is_empty()
            || name.chars().count() > 512
            || crate::backend::clean(name) != name
            || heads.iter().any(|h| h == name)
        {
            return vec![];
        }
        heads.push(name.to_owned());
    }
    heads
}

// These belong to one explicit plan. No user preferences or permissions
// are saved, and the selected inputs are checked again before building.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Inputs {
    cell: String,
    config: Option<String>,
    template: Option<String>,
}

fn file_digest(path: &Path) -> Result<String> {
    let mut file = File::open(path).with_context(|| format!("Cannot read {}", path.display()))?;
    ensure!(
        file.metadata()?.is_file(),
        "Expected a file at {}",
        path.display()
    );
    let mut hash = Sha256::new();
    io::copy(&mut file, &mut hash)?;
    Ok(format!("{:x}", hash.finalize()))
}

#[derive(Debug, Clone, PartialEq)]
pub struct Selection {
    pub cell: PathBuf,
    pub folder: PathBuf,
    pub model: Value,
    pub device: String,
    pub acceleration: String,
    pub choices: [String; VARIANTS.len()],
    pub heads: Vec<String>,
    pub output: PathBuf,
}
impl Selection {
    pub fn new(cell: PathBuf, folder: PathBuf, model: Value, output: PathBuf) -> Self {
        let mut selection = Self {
            cell,
            folder,
            model,
            device: "cpu".into(),
            acceleration: "auto".into(),
            choices: Default::default(),
            heads: Vec::new(),
            output,
        };
        selection.reset_heads();
        selection
    }
    pub fn reset_heads(&mut self) {
        if self.supports(HEAD) {
            self.heads = head_names(&self.model["metadata"]["heads"]);
            self.choices[HEAD].clear();
        }
    }
    pub fn runtime_heads(&mut self, value: &Value) -> bool {
        let names = head_names(value);
        if !self.supports(HEAD) || names.is_empty() {
            return false;
        }
        self.heads = names;
        self.choices[HEAD].clear();
        true
    }
    pub fn head_index(&self) -> Option<usize> {
        self.heads.iter().position(|h| h == &self.choices[HEAD])
    }
    pub fn needs_head(&self) -> bool {
        self.heads.len() > 1 && self.head_index().is_none()
    }
    pub fn supports(&self, i: usize) -> bool {
        match i {
            HEAD if self.model["family"] != "mace" => return false,
            CONFIG if !self.choices[TEMPLATE].is_empty() => return false,
            TEMPLATE if !self.choices[CONFIG].is_empty() => return false,
            _ => {}
        }
        self.model["selection_flags"]
            .as_array()
            .is_some_and(|flags| flags.iter().any(|v| *v == VARIANTS[i].0))
    }
    fn selector(&self) -> Result<Vec<String>> {
        Ok(vec![
            "--model".into(),
            text(&self.model, "model_id").into(),
            "--model-dir".into(),
            path_str(&self.folder)?.into(),
        ])
    }
    fn options(&self, inputs: &Inputs) -> Result<Vec<String>> {
        ensure!(!self.needs_head(), "Choose a MACE energy head first.");
        let mut args = self.selector()?;
        args.extend([
            "--device".into(),
            self.device.clone(),
            "--acceleration".into(),
            self.acceleration.clone(),
        ]);
        // The user requested Load or Build for this selection. Bind that
        // request to the exact contents, including on older CLI versions.
        // Never pass a blanket trust override or authorize anything on scan.
        if self.model["authorization"] != "catalogued" {
            let digest = text(&self.model, "sha256");
            ensure!(
                digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit()),
                "Cannot identify the selected model. Scan the folder again."
            );
            args.extend(["--sha256".into(), digest.to_owned()]);
        }
        if self.model["architecture"] == "required" {
            ensure!(
                self.choices[CONFIG].is_empty() != self.choices[TEMPLATE].is_empty(),
                "Supply the original JSON config or a matching template."
            );
        }
        if let Some(template) = &inputs.template {
            args.push(format!("--template-sha256={template}"));
        }
        for (i, value) in self.choices.iter().enumerate() {
            if self.supports(i) && !value.is_empty() {
                args.push(format!("{}={value}", VARIANTS[i].0));
            }
        }
        Ok(args)
    }
    fn inputs(&self) -> Result<Inputs> {
        let optional = |idx| {
            (self.supports(idx) && !self.choices[idx].is_empty())
                .then(|| file_digest(Path::new(&self.choices[idx])))
                .transpose()
        };
        Ok(Inputs {
            cell: file_digest(&self.cell)?,
            config: optional(CONFIG)?,
            template: optional(TEMPLATE)?,
        })
    }
    fn verify(&self, env: &Backend, io: &Progress) -> Result<Inputs> {
        io.stage("Rechecking structure and model identity");
        let info = env.json(io, "models info", self.selector()?.into_iter().skip(1))?;
        let entry = &info["entry"];
        ensure!(
            self.model["sha256"].is_string()
                && [
                    "model_id",
                    "sha256",
                    "sha256_kind",
                    "authorization",
                    "family",
                    "format",
                    "architecture",
                    "selection_flags",
                    "packages"
                ]
                .iter()
                .all(|k| entry[*k] == self.model[*k]),
            "Model changed. Scan the folder and plan the build again."
        );
        self.inputs()
    }
    fn check_report(&self, v: &Value, engine: &str) -> Result<()> {
        ensure!(
            v["model_id"] == self.model["model_id"]
                && v["sha256"] == self.model["sha256"]
                && v[engine].is_string(),
            "Unexpected model identity or missing engine. Plan the build again."
        );
        ensure!(
            v["device"] == self.device,
            "Unexpected build device. Check the log."
        );
        if self.supports(HEAD) && !self.choices[HEAD].is_empty() {
            ensure!(
                v["variant"]["head"] == self.choices[HEAD],
                "Unexpected MACE energy head. Plan the build again."
            );
        }
        Ok(())
    }
    pub fn plan(self, env: Backend, io: &Progress) -> Result<Plan> {
        vacant(&self.output)?;
        let inputs = self.verify(&env, io)?;
        let mut args = vec![path_str(&self.cell)?.to_string()];
        args.extend(self.options(&inputs)?);
        io.stage("Loading model and planning the build");
        let report = env.json(io, "plan", args)?;
        io.note(&serde_json::to_string_pretty(&report)?);
        self.check_report(&report, "planned_engine")?;
        Ok(Plan {
            selection: self,
            env,
            inputs,
            report,
        })
    }
}
#[derive(Debug, Clone)]
pub struct Plan {
    pub selection: Selection,
    pub env: Backend,
    inputs: Inputs,
    pub report: Value,
}
impl Plan {
    pub fn build(&self, env: &Backend, selection: &Selection, io: &Progress) -> Result<Value> {
        let s = &self.selection;
        ensure!(
            env == &self.env && selection == s,
            "Build settings changed. Plan the build again."
        );
        let tmp = Staging::new(vec![s.output.clone()])?;
        ensure!(
            self.inputs == s.verify(env, io)?,
            "Structure changed or architecture file changed. Plan the build again."
        );
        let mut args = vec![
            path_str(&s.cell)?.to_string(),
            path_str(&tmp.local(0))?.to_string(),
        ];
        args.extend(s.options(&self.inputs)?);
        io.stage("Building IFCs");
        let mut v = env.json(io, "build", args)?;
        s.check_report(&v, "actual_engine")?;
        ensure!(
            v["output"] == path_str(&tmp.local(0))? && v["variant"] == self.report["variant"],
            "Unexpected output or model variant. Plan the build again."
        );
        v["output"] = path_str(&s.output)?.into();
        io.note(&serde_json::to_string_pretty(&v)?);
        tmp.publish(io)?;
        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn example() -> Selection {
        let e = crate::backend::decode(
            "models info",
            0,
            include_str!("../tests/fixtures/models-info.json"),
        )
        .unwrap();
        Selection::new(
            "periodic cell".into(),
            "folder with spaces".into(),
            e["entry"].clone(),
            "fc.npz".into(),
        )
    }

    fn inputs() -> Inputs {
        Inputs {
            cell: "cell".into(),
            config: None,
            template: None,
        }
    }

    #[test]
    fn local_model_load_uses_exact_selection_without_user_input() {
        let mut s = example();
        assert!(!s
            .options(&inputs())
            .unwrap()
            .iter()
            .any(|k| k == "--sha256"));
        for auth in ["required", "sha256_required"] {
            s.model["authorization"] = json!(auth);
            s.model["sha256"] = json!("e".repeat(64));
            let options = s.options(&inputs()).unwrap();
            assert!(options
                .windows(2)
                .any(|pair| pair[0] == "--sha256" && pair[1] == "e".repeat(64)));
            assert!(!options.iter().any(|k| k.starts_with("--trust")));
        }
        for bad in [
            json!(null),
            json!(""),
            json!("a".repeat(63)),
            json!("g".repeat(64)),
        ] {
            s.model["sha256"] = bad;
            assert!(s.options(&inputs()).is_err());
        }
    }

    #[test]
    fn template_identity_is_automatic_and_bound_to_the_plan() {
        let mut s = example();
        let dir = tempfile::tempdir().unwrap();
        s.cell = dir.path().join("cell");
        std::fs::write(&s.cell, "atoms").unwrap();
        s.model["authorization"] = json!("required");
        s.model["architecture"] = json!("required");
        s.model["selection_flags"] = json!(["--config", "--template", "--template-sha256"]);
        assert!(s.options(&s.inputs().unwrap()).is_err());
        let config = dir.path().join("args.json");
        std::fs::write(&config, "{}").unwrap();
        s.choices[CONFIG] = config.display().to_string();
        assert!(!s.supports(TEMPLATE));
        let args = s.options(&s.inputs().unwrap()).unwrap();
        assert!(args.contains(&format!("--config={}", config.display())));
        assert!(!args.iter().any(|a| a.starts_with("--template")));
        let template = dir.path().join("user fit");
        std::fs::write(&template, "first deployment").unwrap();
        s.choices[TEMPLATE] = template.display().to_string();
        assert!(s.options(&s.inputs().unwrap()).is_err());
        s.choices[CONFIG].clear();
        let selected = s.inputs().unwrap();
        let args = s.options(&selected).unwrap();
        assert!(args.contains(&format!("--template={}", template.display())));
        let expected = format!("{:x}", Sha256::digest(b"first deployment"));
        assert!(args.contains(&format!("--template-sha256={expected}")));
        assert!(!args.iter().any(|a| a.starts_with("--trust")));
        std::fs::write(&template, "replacement").unwrap();
        assert_ne!(s.inputs().unwrap(), selected);
        assert_eq!(s.options(&selected).unwrap(), args);
    }

    #[test]
    fn variants_and_gpu_forecast() {
        let mut s = example();
        s.device = "cuda:0".into();
        s.choices[0] = "head two | other".into();
        s.choices[1] = "ignored".into();
        let args = s.options(&inputs()).unwrap();
        assert!(args.contains(&"--head=head two | other".into()));
        assert!(!args.iter().any(|x| x.contains("ignored")));
        let p = crate::backend::decode("plan", 0, include_str!("../tests/fixtures/cuda-plan.json"))
            .unwrap();
        let mut b = crate::backend::decode(
            "build",
            0,
            include_str!("../tests/fixtures/cuda-build.json"),
        )
        .unwrap();
        assert_eq!(p["memory"]["admission_bytes"], 144284057);
        assert_eq!(p["memory"]["output_bytes"], 86400);
        assert!(s.check_report(&p, "planned_engine").is_err());
        s.choices[HEAD] = p["variant"]["head"].as_str().unwrap().into();
        assert!(s.check_report(&p, "planned_engine").is_ok());
        assert!(s.check_report(&p, "actual_engine").is_err());
        assert!(s.check_report(&b, "actual_engine").is_ok());
        b["sha256"] = json!("other");
        assert!(s.check_report(&b, "actual_engine").is_err());
    }
}
