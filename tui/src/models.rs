//! Model inventory is data. Only explicit plan/build requests may load weights.
use crate::{
    analysis::path_str,
    backend::{vacant, Backend, Progress, Staging},
};
use anyhow::{ensure, Context, Result};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{fs::File, io, path::PathBuf};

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

pub const CONFIG: usize = 4;
pub const TEMPLATE: usize = 5;
pub const TEMPLATE_PIN: usize = 6;
pub const VARIANTS: [(&str, &str); 7] = [
    ("--head", "Energy head"),
    ("--modal", "Modality"),
    ("--model-key", "Model key"),
    ("--species-map", "Species map"),
    ("--config", "JSON config"),
    ("--template", "Template"),
    ("--template-sha256", "Template pin"),
];

#[derive(Debug, Clone, PartialEq)]
pub struct Selection {
    pub cell: PathBuf,
    pub folder: PathBuf,
    pub model: Value,
    pub device: String,
    pub acceleration: String,
    pub pin: String,
    pub choices: [String; VARIANTS.len()],
    pub output: PathBuf,
}
impl Selection {
    pub fn new(cell: PathBuf, folder: PathBuf, model: Value, output: PathBuf) -> Self {
        Self {
            cell,
            folder,
            model,
            device: "cpu".into(),
            acceleration: "auto".into(),
            pin: String::new(),
            choices: Default::default(),
            output,
        }
    }
    pub fn private(&self) -> bool {
        self.model["authorization"] != "catalogued"
    }
    pub fn supports(&self, i: usize) -> bool {
        match i {
            CONFIG if !self.choices[TEMPLATE].is_empty() => return false,
            TEMPLATE if !self.choices[CONFIG].is_empty() => return false,
            TEMPLATE_PIN if self.choices[TEMPLATE].is_empty() => return false,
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
    fn options(&self) -> Result<Vec<String>> {
        let mut args = self.selector()?;
        args.extend([
            "--device".into(),
            self.device.clone(),
            "--acceleration".into(),
            self.acceleration.clone(),
        ]);
        if self.private() {
            ensure!(
                self.pin.len() == 64 && self.pin.bytes().all(|b| b.is_ascii_hexdigit()),
                "Enter the SHA-256 supplied independently by the model provider."
            );
            ensure!(
                self.model["sha256"]
                    .as_str()
                    .is_some_and(|digest| digest.eq_ignore_ascii_case(&self.pin)),
                "The trusted SHA-256 differs from the model. Verify it with the provider."
            );
            args.extend(["--sha256".into(), self.pin.clone()]);
        }
        if self.model["architecture"] == "required" {
            ensure!(
                self.choices[CONFIG].is_empty() != self.choices[TEMPLATE].is_empty(),
                "Supply the original JSON config or a matching template."
            );
        }
        let pin = &self.choices[TEMPLATE_PIN];
        if !pin.is_empty() {
            ensure!(
                self.supports(TEMPLATE_PIN)
                    && pin.len() == 64
                    && pin.bytes().all(|b| b.is_ascii_hexdigit()),
                "Use the template provider’s independent SHA-256."
            );
        }
        for (i, value) in self.choices.iter().enumerate() {
            if self.supports(i) && !value.is_empty() {
                args.push(format!("{}={value}", VARIANTS[i].0));
            }
        }
        Ok(args)
    }
    fn verify(&self, env: &Backend, io: &Progress) -> Result<Vec<u8>> {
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
        let mut hash = Sha256::new();
        io::copy(&mut File::open(&self.cell)?, &mut hash)?;
        // Keep a separate content boundary for each constructor input.
        // The backend still authorizes the model and template independently.
        for i in [CONFIG, TEMPLATE] {
            if self.supports(i) && !self.choices[i].is_empty() {
                let mut data = Sha256::new();
                io::copy(&mut File::open(&self.choices[i])?, &mut data)?;
                hash.update(data.finalize());
            }
        }
        Ok(hash.finalize().to_vec())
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
        Ok(())
    }
    pub fn plan(self, env: Backend, io: &Progress) -> Result<Plan> {
        let mut args = vec![path_str(&self.cell)?.to_string()];
        args.extend(self.options()?);
        vacant(&self.output)?;
        let digest = self.verify(&env, io)?;
        io.stage("Loading model and planning the build");
        let report = env.json(io, "plan", args)?;
        io.note(&serde_json::to_string_pretty(&report)?);
        self.check_report(&report, "planned_engine")?;
        Ok(Plan {
            selection: self,
            env,
            digest,
            report,
        })
    }
}
#[derive(Debug, Clone)]
pub struct Plan {
    pub selection: Selection,
    pub env: Backend,
    digest: Vec<u8>,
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
            self.digest == s.verify(env, io)?,
            "Structure changed or architecture file changed. Plan the build again."
        );
        let mut args = vec![
            path_str(&s.cell)?.to_string(),
            path_str(&tmp.local(0))?.to_string(),
        ];
        args.extend(s.options()?);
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

    #[test]
    fn no_implicit_permission() {
        let mut s = example();
        assert!(!s.options().unwrap().iter().any(|k| k == "--sha256"));
        s.model["authorization"] = json!("required");
        assert!(s.pin.is_empty() && s.options().is_err());
        s.pin = "0".repeat(64);
        assert!(s.options().is_err());
        // Only a deliberate value in the provider input can authorize a private model.
        s.model["sha256"] = json!("e".repeat(64));
        s.pin = "e".repeat(64);
        let options = s.options().unwrap();
        assert_eq!(options.last(), Some(&s.pin));
        assert!(!options.iter().any(|k| k.starts_with("--trust")));
    }
    #[test]
    fn weights_need_one_explicit_architecture_and_separate_pin() {
        let mut s = example();
        s.model["authorization"] = json!("required");
        s.model["architecture"] = json!("required");
        s.model["selection_flags"] = json!(["--config", "--template", "--template-sha256"]);
        s.pin = text(&s.model, "sha256").to_string();
        assert!(s.options().is_err());
        assert!(!s.supports(TEMPLATE_PIN));
        s.choices[CONFIG] = "original fit/args.json".into();
        assert!(!s.supports(TEMPLATE));
        assert!(s
            .options()
            .unwrap()
            .contains(&"--config=original fit/args.json".into()));
        s.choices[TEMPLATE] = "model dir/user fit".into();
        assert!(s.options().is_err());
        s.choices[CONFIG].clear();
        assert!(!s.supports(CONFIG) && s.supports(TEMPLATE_PIN));
        let args = s.options().unwrap();
        assert!(!args.iter().any(|a| a.starts_with("--template-sha256")));
        s.choices[TEMPLATE_PIN] = "wrong".into();
        assert!(s.options().is_err());
        s.choices[TEMPLATE_PIN] = "a".repeat(64);
        let args = s.options().unwrap();
        assert!(args.contains(&"--template=model dir/user fit".into()));
        assert!(args.contains(&format!("--template-sha256={}", "a".repeat(64))));
        assert!(!args.iter().any(|a| a.starts_with("--trust")));
    }
    #[test]
    fn variants_and_gpu_forecast() {
        let mut s = example();
        s.device = "cuda:0".into();
        s.choices[0] = "head two | other".into();
        s.choices[1] = "ignored".into();
        let args = s.options().unwrap();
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
        assert!(s.check_report(&p, "planned_engine").is_ok());
        assert!(s.check_report(&p, "actual_engine").is_err());
        assert!(s.check_report(&b, "actual_engine").is_ok());
        b["sha256"] = json!("other");
        assert!(s.check_report(&b, "actual_engine").is_err());
    }
}
