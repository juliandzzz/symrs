use std::ffi::OsString;
use std::fs::{File, OpenOptions, remove_file, rename};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::Result;
use crate::wire::{HEADER_LEN, MAX_PAYLOAD, WireReader, WireWriter};

const CHECKPOINT_KIND: u16 = 0x100;
static TEMP_ID: AtomicU64 = AtomicU64::new(0);

/// A single, checksummed checkpoint file. Save replaces the previous record atomically.
pub struct CheckpointStore {
    path: PathBuf,
}

impl CheckpointStore {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    /// Sync a temporary sibling before publishing it, then sync the directory on Unix.
    ///
    /// # Errors
    /// Returns an error if the record exceeds the frame limit or cannot be
    /// written, published, or synced. A directory sync failure can occur
    /// after the replacement is visible.
    pub fn save(&self, bytes: &[u8]) -> Result<()> {
        let mut writer = WireWriter::new(CHECKPOINT_KIND);
        writer.put_bytes(bytes)?;
        let (temporary, mut file) = self.create_temporary()?;
        let written = file
            .write_all(&writer.finish())
            .and_then(|()| file.sync_all());
        drop(file);
        if let Err(error) = written.and_then(|()| rename(&temporary, &self.path)) {
            let _ = remove_file(&temporary);
            return Err(error.into());
        }
        self.sync_directory()?;
        Ok(())
    }

    /// Read and validate the last published record, ignoring temporary siblings.
    ///
    /// # Errors
    /// Returns an error if the record is missing, unreadable, or corrupt.
    pub fn load(&self) -> Result<Vec<u8>> {
        let mut frame = Vec::new();
        File::open(&self.path)?
            .take((HEADER_LEN + MAX_PAYLOAD + 1) as u64)
            .read_to_end(&mut frame)?;
        let mut reader = WireReader::new(CHECKPOINT_KIND, &frame)?;
        let bytes = reader.get_bytes()?;
        reader.finish()?;
        Ok(bytes.to_vec())
    }

    pub fn exists(&self) -> Result<bool> {
        Ok(self.path.try_exists()?)
    }

    /// Remove the published record (a missing checkpoint is already removed).
    pub fn remove(&self) -> Result<()> {
        match remove_file(&self.path) {
            Ok(()) => self.sync_directory()?,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
        Ok(())
    }

    fn create_temporary(&self) -> io::Result<(PathBuf, File)> {
        let filename = self.path.file_name().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "checkpoint path must name a file",
            )
        })?;
        loop {
            let id = TEMP_ID.fetch_add(1, Ordering::Relaxed);
            let mut basename = OsString::from(".");
            basename.push(filename);
            basename.push(format!(".tmp-{}-{id}", std::process::id()));
            let path = self.directory().join(basename);
            match OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(file) => return Ok((path, file)),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(error),
            }
        }
    }

    fn sync_directory(&self) -> io::Result<()> {
        #[cfg(unix)]
        File::open(self.directory())?.sync_all()?;
        Ok(())
    }

    fn directory(&self) -> &Path {
        self.path
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
    }
}
