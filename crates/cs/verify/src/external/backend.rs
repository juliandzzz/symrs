//! SMT-LIB transport. Only the replay layer may promote the returned text.

use std::path::PathBuf;
use std::process::Command;
use std::time::Duration;

use symrs::math::solving::linear_program::solver_process::{self, ProcessError};

use crate::certificates::ProofCertificate;

/// Untrusted stdout and optional SymRS proof data supplied by a custom oracle.
#[derive(Debug, Default)]
pub struct ExternalSmtReply {
    pub stdout: String,
    pub diagnostics: String,
    pub proof: Option<Box<ProofCertificate>>,
}

/// Sends a standalone SMT-LIB script to an oracle. In-process implementations
/// must cooperate with cancellation and honor `timeout` when blocking.
pub trait ExternalSmtBackend: Send + Sync {
    fn name(&self) -> &str;
    fn query(&self, script: &str, timeout: Duration) -> Result<ExternalSmtReply, ProcessError>;
}

/// `Z3Backend::default()` searches PATH; pass a path explicitly with `Z3Backend(path)`.
#[derive(Clone, Debug)]
pub struct Z3Backend(pub PathBuf);

impl Default for Z3Backend {
    fn default() -> Self {
        Self("z3".into())
    }
}

impl ExternalSmtBackend for Z3Backend {
    fn name(&self) -> &str {
        "z3"
    }

    fn query(&self, script: &str, timeout: Duration) -> Result<ExternalSmtReply, ProcessError> {
        invoke(
            Command::new(&self.0).args(["-smt2", "-in"]),
            script,
            timeout,
        )
    }
}

/// `Cvc5Backend::default()` searches PATH; pass a path explicitly with `Cvc5Backend(path)`.
#[derive(Clone, Debug)]
pub struct Cvc5Backend(pub PathBuf);

impl Default for Cvc5Backend {
    fn default() -> Self {
        Self("cvc5".into())
    }
}

impl ExternalSmtBackend for Cvc5Backend {
    fn name(&self) -> &str {
        "cvc5"
    }

    fn query(&self, script: &str, timeout: Duration) -> Result<ExternalSmtReply, ProcessError> {
        invoke(
            Command::new(&self.0).args(["--lang", "smt2"]),
            script,
            timeout,
        )
    }
}

fn invoke(
    command: &mut Command,
    script: &str,
    timeout: Duration,
) -> Result<ExternalSmtReply, ProcessError> {
    let output = solver_process::run(command, script.as_bytes(), timeout)?;
    let stdout = String::from_utf8(output.stdout).map_err(std::io::Error::other)?;
    let diagnostics = format!(
        "{}: {}",
        output.status,
        String::from_utf8_lossy(&output.stderr).trim()
    );
    Ok(ExternalSmtReply {
        stdout,
        diagnostics,
        proof: None,
    })
}
