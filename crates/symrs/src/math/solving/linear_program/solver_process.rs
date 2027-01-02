//! Deadline-aware execution shared by external mathematical solver adapters.

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum ProcessError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("external solver exceeded its deadline")]
    Timeout,
    #[error("external solver I/O: {0}")]
    Io(#[from] io::Error),
}

/// Runs a solver with redirected standard streams and reaps it on every exit.
/// On Unix, each solver gets its own process group. Workers that stay in that
/// group are terminated even if their wrapper exits first.
/// The adapter interprets exit status (e.g. Z3 exits nonzero after UNSAT + get-model).
///
/// # Errors
/// Returns cancellation, expiration of the per-call timeout, or process/file I/O errors.
pub fn run(command: &mut Command, input: &[u8], timeout: Duration) -> Result<Output, ProcessError> {
    let started = Instant::now();
    let remaining = || {
        symrs_core::check_cancelled_now()?;
        timeout
            .checked_sub(started.elapsed())
            .filter(|d| !d.is_zero())
            .ok_or(ProcessError::Timeout)
    };
    remaining()?;
    // Files avoid blocking on a full pipe (or on descriptors inherited by a grandchild).
    let workspace = Workspace::new()?;
    let stdin = workspace.path().join("stdin");
    let stdout = workspace.path().join("stdout");
    let stderr = workspace.path().join("stderr");
    let mut writer = File::create_new(&stdin)?;
    for chunk in input.chunks(64 * 1024) {
        remaining()?;
        writer.write_all(chunk)?;
    }
    drop(writer);
    remaining()?;
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(command, 0);
    let result = command
        .stdin(File::open(stdin)?)
        .stdout(File::create_new(&stdout)?)
        .stderr(File::create_new(&stderr)?)
        .spawn();
    command
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    let mut child = Running(result?);
    let status = loop {
        let wait = remaining()?;
        if let Some(status) = child.0.try_wait()? {
            break status;
        }
        std::thread::sleep(wait.min(Duration::from_millis(2)));
    };
    // Stop any remaining writers before reading the redirected files.
    drop(child);
    let read = |path| -> Result<Vec<u8>, ProcessError> {
        let mut reader = File::open(path)?;
        let mut bytes = Vec::new();
        let mut buffer = [0; 16 * 1024];
        loop {
            remaining()?;
            let n = reader.read(&mut buffer)?;
            if n == 0 {
                return Ok(bytes);
            }
            bytes.try_reserve(n).map_err(io::Error::other)?;
            bytes.extend_from_slice(&buffer[..n]);
        }
    };
    Ok(Output {
        status,
        stdout: read(stdout)?,
        stderr: read(stderr)?,
    })
}

/// Private per-invocation directory for solvers that require named files.
#[derive(Debug)]
pub struct Workspace(PathBuf);

impl Workspace {
    pub fn new() -> io::Result<Self> {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let builder = {
            #[cfg(unix)]
            {
                let mut builder = fs::DirBuilder::new();
                std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
                builder
            }
            #[cfg(not(unix))]
            {
                fs::DirBuilder::new()
            }
        };
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("symrs-solver-{}-{id}", std::process::id()));
        builder.create(&path)?;
        Ok(Self(path))
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct Running(Child);

impl Drop for Running {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            use std::ffi::c_int;

            const SIGKILL: c_int = 9;
            // SAFETY: POSIX kill takes two integers and has no pointer preconditions.
            unsafe extern "C" {
                safe fn kill(pid: c_int, signal: c_int) -> c_int;
            }

            // A negative PID targets the private group, including workers left
            // behind by a wrapper that has already exited. Never signal -1.
            if let Ok(group) = c_int::try_from(self.0.id())
                && group > 1
            {
                kill(-group, SIGKILL);
            }
        }
        // Also handle non-Unix children and a failed group signal. Child caches
        // the exit status if try_wait already reaped the wrapper.
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
