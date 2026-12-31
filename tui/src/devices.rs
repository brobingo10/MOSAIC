//! The selected MOSAIC interpreter owns device discovery and solver limits.
use crate::backend::{clean, Backend, Progress};
use anyhow::{ensure, Context, Result};
use serde_json::Value;

#[derive(Debug, Clone)]
struct Gpu {
    id: String,
    name: String,
    max_atoms: u64,
}

#[derive(Debug, Clone, Default)]
pub struct Devices {
    gpus: Vec<Gpu>,
    status: String,
    preferred: String,
    details: String,
}

impl Backend {
    pub fn devices(&self, version: &str, io: &Progress) -> Result<Devices> {
        if version != env!("CARGO_PKG_VERSION")
            && !matches!(version, "1.0.1" | "1.0.2" | "1.0.3")
            && version != "1.0.0+local.1"
            && version != "1.0.0"
            && version != "0.7.6+local.1"
            && version != "0.7.6"
            && !matches!(version, "0.7.5+local.2" | "0.7.5+local.3" | "0.7.5+local.4")
        {
            // Older CLIs have no inventory. Keep manual device selection, but
            // never guess which GPUs belong to another interpreter.
            return Ok(Devices {
                status: "legacy".into(),
                ..Devices::default()
            });
        }
        let title = io.title();
        io.stage("Checking available devices");
        let probe = self
            .json(io, "devices", std::iter::empty::<&str>())
            .and_then(|v| Devices::read(&v));
        io.stage(&title);
        io.check()?;
        Ok(probe.unwrap_or_else(|e| {
            io.note(&format!("Device check failed. {e:#}"));
            Devices {
                status: "error".into(),
                details: format!("Device check failed. {e:#}"),
                ..Devices::default()
            }
        }))
    }
}

impl Devices {
    pub fn read(v: &Value) -> Result<Self> {
        let mut gpus: Vec<Gpu> = vec![];
        let status = v["status"].as_str().context("Missing device status")?;
        for row in v["cuda"].as_array().context("Missing CUDA inventory")? {
            let id = row["device"].as_str().context("Missing CUDA device")?;
            ensure!(
                Self::valid_id(id) && !gpus.iter().any(|gpu| gpu.id == id),
                "Invalid CUDA device list"
            );
            gpus.push(Gpu {
                id: id.into(),
                name: clean(row["name"].as_str().context("Missing GPU name")?),
                max_atoms: row["max_phonon_atoms"]
                    .as_u64()
                    .context("Missing solver limit")?,
            });
        }
        let preferred = v["default"].as_str().context("Missing preferred device")?;
        ensure!(
            if gpus.is_empty() {
                preferred == "cpu" && status != "available"
            } else {
                status == "available" && gpus.iter().any(|g| g.id == preferred)
            },
            "Inconsistent device inventory"
        );
        let mut details = clean(v["reason"].as_str().unwrap_or_default());
        if let Some(path) = v["python"].as_str() {
            details.push_str(&format!("\n\nPython   {}", clean(path)));
        }
        if let Some(torch) = v["torch_version"].as_str() {
            details.push_str(&format!("\nPyTorch  {}", clean(torch)));
        }
        if let Some(cuda) = v["cuda_version"].as_str() {
            details.push_str(&format!("\nCUDA     {}", clean(cuda)));
        }
        Ok(Self {
            gpus,
            status: status.into(),
            preferred: preferred.into(),
            details,
        })
    }

    pub fn valid_id(id: &str) -> bool {
        id.strip_prefix("cuda:")
            .and_then(|s| s.parse::<u32>().ok())
            .is_some_and(|n| id == format!("cuda:{n}"))
    }

    pub fn unchecked(&self) -> bool {
        self.status.is_empty()
    }

    pub fn manual(&self) -> bool {
        self.status == "legacy"
    }

    // None = model construction. Some = phonons with this many atoms.
    pub fn choices(&self, atoms: Option<u64>) -> Vec<&str> {
        let mut choices = vec!["cpu"];
        let eligible = self
            .gpus
            .iter()
            .filter(|g| atoms.is_none_or(|n| n <= g.max_atoms));
        if atoms.is_some() && eligible.clone().next().is_some() {
            choices.push("auto");
        }
        choices.extend(eligible.map(|g| g.id.as_str()));
        choices
    }

    pub fn default_for(&self, atoms: Option<u64>) -> &str {
        let choices = self.choices(atoms);
        if choices.contains(&self.preferred.as_str()) {
            return &self.preferred;
        }
        choices
            .into_iter()
            .find(|id| id.starts_with("cuda:"))
            .unwrap_or("cpu")
    }

    pub fn description(&self, id: &str, atoms: Option<u64>) -> &str {
        if let Some(gpu) = self.gpus.iter().find(|gpu| gpu.id == id) {
            return &gpu.name;
        }
        if id == "auto" {
            return "workload dependent";
        }
        if self.manual() {
            return "manual entry";
        }
        if self.choices(atoms).len() > 1 {
            return "";
        }
        match self.status.as_str() {
            "missing_torch" => "PyTorch missing",
            "cpu_only" => "CPU-only PyTorch",
            "hidden" => "GPUs hidden",
            "incompatible" => "GPU unsupported by PyTorch",
            "rocm" => "ROCm PyTorch",
            "non_cuda" => "NVIDIA CUDA required",
            "unavailable" => "no visible GPU",
            "error" => "device check failed",
            "available" => "CUDA solver limit",
            _ => "",
        }
    }

    pub fn explanation(&self, atoms: Option<u64>) -> String {
        let mut message = String::new();
        if let Some(n) = atoms {
            if let Some(limit) = self.gpus.iter().map(|g| g.max_atoms).max() {
                if limit == 0 {
                    message.push_str("The CUDA solver cannot use the visible GPU hardware.\n");
                } else if n > limit {
                    message.push_str(&format!(
                        "This archive has {n} atoms. The CUDA solver supports up to {limit}.\n"
                    ));
                }
            }
        }
        message.push_str(&self.details);
        message.push_str("\n\nPress e to choose a different MOSAIC environment.");
        message
    }
}
