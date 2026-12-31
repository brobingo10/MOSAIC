use crate::picture;
use anyhow::{Context, Result};
use std::{
    env, fs,
    path::{Path, PathBuf},
};

pub fn absolute(p: &Path) -> PathBuf {
    let expanded = if let (Ok(sub), Some(home)) = (p.strip_prefix("~"), env::var_os("HOME")) {
        PathBuf::from(home).join(sub)
    } else {
        p.into()
    };
    std::path::absolute(&expanded).unwrap_or(expanded)
}

#[derive(Debug)]
pub struct Entry {
    pub path: PathBuf,
    pub name: String,
    pub folder: bool,
    pub bytes: u64,
}

pub struct Picker {
    pub folder: PathBuf,
    pub structure: bool,
    pub entries: Vec<Entry>,
    pub filter: String,
    pub index: usize,
}
impl Picker {
    pub fn new(folder: PathBuf) -> Self {
        Self {
            folder,
            structure: false,
            entries: vec![],
            filter: String::new(),
            index: 0,
        }
    }
    pub fn load(&mut self, folder: &Path, structure: bool) -> Result<bool> {
        let dir = folder.canonicalize().context("Cannot open this folder")?;
        let mut entries = vec![];
        for entry in fs::read_dir(&dir)?.flatten() {
            let path = entry.path();
            let Ok(data) = path.metadata() else { continue };
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with('.')
                || !(data.is_dir()
                    || data.is_file()
                        && (structure
                            || name.to_lowercase().ends_with(".npz")
                            || picture::supported(&path)))
            {
                continue;
            }
            entries.push(Entry {
                path,
                name,
                folder: data.is_dir(),
                bytes: data.len(),
            });
        }
        // Keep IFCs first when a folder contains both archives and saved figures.
        entries.sort_by_cached_key(|f| {
            (
                !f.folder,
                !structure && !f.folder && picture::supported(&f.path),
                f.name.to_lowercase(),
            )
        });
        if let Some(p) = dir.parent() {
            entries.insert(
                0,
                Entry {
                    path: p.into(),
                    name: "..".into(),
                    folder: true,
                    bytes: 0,
                },
            );
        }
        let first = entries.iter().position(|e| !e.folder);
        self.folder = dir;
        self.structure = structure;
        self.entries = entries;
        self.filter.clear();
        self.index = first.unwrap_or(0);
        Ok(first.is_some())
    }
    pub fn visible(&self, filter: &str) -> Vec<&Entry> {
        let query = filter.to_lowercase();
        self.entries
            .iter()
            .filter(|f| query.is_empty() || f.name.to_lowercase().contains(&query))
            .collect()
    }
    pub fn current(&self) -> Option<&Entry> {
        self.visible(&self.filter).get(self.index).copied()
    }
}
