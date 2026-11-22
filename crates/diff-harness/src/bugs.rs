// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Parser and validator enforcing that every intentional C-vs-Rust divergence
//! is registered with a valid `BUG-*` entry in `BUGS.md`.

use std::collections::BTreeSet;
use std::fmt::Debug;
use std::path::Path;

/// Record describing an intentional safe divergence from upstream C behavior.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KnownDivergence<'a> {
    /// Identifier matching a `### BUG-...` entry in `BUGS.md`.
    pub bug_id: &'a str,
    /// Brief description of the guarded discrepancy.
    pub summary: &'a str,
}

fn is_valid_bug_id(token: &str) -> bool {
    let Some(rest) = token.strip_prefix("BUG-") else {
        return false;
    };
    let Some((cat, num)) = rest.split_once('-') else {
        return false;
    };
    matches!(cat, "LIBTIFF" | "CODEC" | "GEOTIFF" | "SPEC")
        && num.len() == 3
        && num.bytes().all(|b| b.is_ascii_digit())
}

/// Registry of all `BUG-*` entries parsed from `BUGS.md`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BugRegistry {
    ids: BTreeSet<String>,
}

impl BugRegistry {
    /// Parse valid `### BUG-{LIBTIFF|CODEC|GEOTIFF|SPEC}-NNN` headings outside Markdown code fences.
    #[must_use]
    pub fn from_markdown(markdown: &str) -> Self {
        let mut ids = BTreeSet::new();
        let mut in_fence = false;
        for line in markdown.lines() {
            let trimmed = line.trim_start();
            if trimmed.starts_with("```") {
                in_fence = !in_fence;
                continue;
            }
            if in_fence {
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix("### ") {
                let token = rest.split_whitespace().next().unwrap_or("");
                if is_valid_bug_id(token) {
                    ids.insert(token.to_owned());
                }
            }
        }
        Self { ids }
    }

    /// Load and parse `BUGS.md` from the workspace root directory.
    pub fn load_from_workspace(root: &Path) -> Result<Self, std::io::Error> {
        let text = std::fs::read_to_string(root.join("BUGS.md"))?;
        Ok(Self::from_markdown(&text))
    }

    /// Return `true` if `bug_id` is registered in `BUGS.md`.
    #[must_use]
    pub fn contains(&self, bug_id: &str) -> bool {
        self.ids.contains(bug_id)
    }

    /// Assert that `div.bug_id` exists in `BUGS.md`, returning `Err` if unlogged.
    pub fn verify_divergence(&self, div: &KnownDivergence<'_>) -> Result<(), String> {
        if self.contains(div.bug_id) {
            Ok(())
        } else {
            Err(format!(
                "unlogged divergence `{}` (`{}`): missing entry in BUGS.md",
                div.bug_id, div.summary
            ))
        }
    }

    /// Assert `actual == expected`, or require an explicitly registered [`KnownDivergence`].
    pub fn assert_or_divergent<T: PartialEq + Debug>(
        &self,
        actual: &T,
        expected: &T,
        divergence: Option<&KnownDivergence<'_>>,
    ) -> Result<(), String> {
        if actual == expected {
            return Ok(());
        }
        let Some(div) = divergence else {
            return Err(format!(
                "unlogged C-vs-Rust mismatch: actual={actual:?} != expected={expected:?}"
            ));
        };
        self.verify_divergence(div)
    }
}
