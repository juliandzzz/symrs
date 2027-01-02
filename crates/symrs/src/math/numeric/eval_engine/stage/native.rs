//! Compile the same loop with the native evaluator toolchain. The mapped
//! library outlives every call; the private build directory does not.

use super::super::native::compile_shared_object;
use super::{StageProgram, check_buffers, emit::Target};
use std::ffi::{CString, c_char, c_int, c_void};
use std::fs;
use std::os::unix::{ffi::OsStrExt, fs::DirBuilderExt};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

type Kernel = unsafe extern "C" fn(*const f64, *mut f64, usize, usize) -> c_int;

/// An immutable, reentrant native stage map, compiled with the host C compiler.
pub struct NativeStage {
    _library: Library,
    kernel: Kernel,
    input_len: usize,
    output_len: usize,
    stages: usize,
}

impl StageProgram {
    /// Requires a trusted host C compiler (`CC`, default `cc`) and loader.
    pub fn native(&self) -> Result<NativeStage, String> {
        self.native_with_optimization(3)
    }

    /// Select the C compiler optimization level for deployment or benchmarking.
    /// Pass the same level when comparing different loop layouts.
    pub fn native_with_optimization(&self, level: u8) -> Result<NativeStage, String> {
        let source = self.source("symrs_stage", Target::C, true)?;
        let dir = BuildDir::new()?;
        let c = dir.0.join("stage.c");
        let so = dir.0.join("stage.so");
        fs::write(&c, source).map_err(|e| e.to_string())?;
        compile_shared_object(&c, &so, level)?;
        let path = CString::new(so.as_os_str().as_bytes()).map_err(|e| e.to_string())?;
        // SAFETY: this NUL-terminated path names only the generated shared object.
        let handle = unsafe { dlopen(path.as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            return Err("failed to load compiled stage library".into());
        }
        let library = Library(handle);
        // SAFETY: the live handle and static name refer to the entry point emitted above.
        let symbol = unsafe { dlsym(handle, c"symrs_stage".as_ptr()) };
        if symbol.is_null() {
            return Err("missing native stage entry point".into());
        }
        // SAFETY: POSIX dlsym permits this conversion; the ranged C signature
        // is exactly Kernel, and NativeStage retains the handle until drop.
        let kernel = unsafe { std::mem::transmute::<*mut c_void, Kernel>(symbol) };
        Ok(NativeStage {
            _library: library,
            kernel,
            input_len: self.input_len,
            output_len: self.output_len,
            stages: self.stages,
        })
    }
}

impl NativeStage {
    /// Evaluate into caller storage. Discard output on cancellation/domain error.
    pub fn evaluate(&self, input: &[f64], output: &mut [f64]) -> Result<(), String> {
        check_buffers(self.input_len, self.output_len, input, output)?;
        if self.output_len == 0 {
            return Ok(());
        }
        let mut start = 0;
        while start < self.stages {
            symrs_core::check_cancelled_now().map_err(|e| e.to_string())?;
            let end = start + (self.stages - start).min(super::super::batch::MAX_TILE_POINTS);
            // SAFETY: checked, non-aliasing slices cover every affine load and
            // store in [start,end); the library is pinned by this borrow.
            let status = unsafe { (self.kernel)(input.as_ptr(), output.as_mut_ptr(), start, end) };
            if status != 0 {
                return Err(format!("invalid scalar or domain in stages {start}..{end}"));
            }
            start = end;
        }
        Ok(())
    }
}

struct Library(*mut c_void);
// SAFETY: the handle is opaque, owned, and only closed after the last borrow.
unsafe impl Send for Library {}
// SAFETY: the generated function is reentrant; there is no mutable global state.
unsafe impl Sync for Library {}

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: each successful dlopen supplies one owned handle.
        unsafe {
            dlclose(self.0);
        }
    }
}

const RTLD_NOW: c_int = 2;
#[cfg_attr(target_os = "linux", link(name = "dl"))]
unsafe extern "C" {
    fn dlopen(path: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

pub(super) struct BuildDir(pub(super) PathBuf);

impl BuildDir {
    pub(super) fn new() -> Result<Self, String> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("symrs-stage-{}-{id}", std::process::id()));
        fs::DirBuilder::new()
            .mode(0o700)
            .create(&path)
            .map_err(|e| e.to_string())?;
        Ok(Self(path))
    }
}

impl Drop for BuildDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
