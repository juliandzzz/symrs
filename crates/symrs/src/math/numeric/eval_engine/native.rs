//! Native C99 toolchain and synchronous parallel chunk scheduler.

use rayon::prelude::*;
use std::path::Path;
use std::process::Command;

pub fn compile_shared_object(c_path: &Path, so_path: &Path, opt_level: u8) -> Result<(), String> {
    let compiler = std::env::var("CC").unwrap_or_else(|_| "cc".to_owned());
    let compile = |native| {
        let mut command = Command::new(&compiler);
        command.args(["-std=c99", "-ffp-contract=off", "-shared", "-fPIC"]);
        command.arg(format!("-O{opt_level}"));
        if native {
            command.arg("-march=native");
        }
        command
            .arg("-o")
            .arg(so_path)
            .arg(c_path)
            .arg("-lm")
            .output()
            .map_err(|error| format!("failed to invoke the C compiler {compiler}: {error}"))
    };
    let native = opt_level >= 2;
    let mut output = compile(native)?;
    if native && !output.status.success() {
        output = compile(false)?;
    }
    if !output.status.success() {
        return Err(format!(
            "C compilation failed with status {}\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    Ok(())
}

type NativeChunk = unsafe extern "C" fn(*const f64, *mut f64, usize, usize, *mut usize) -> i32;

/// Returns zero on success, a positive guard index on domain failure, or -1
/// on cancellation. In either failure case `first_invalid` identifies the first
/// failed point or the start of the first cancelled tile.
///
/// # Safety
/// The generated kernel supplies a synchronous, thread-safe chunk function.
/// The caller pins disjoint buffers for `count` rows of that kernel and a
/// writable error index (or null) until this call returns. Only the assigned output
/// interval may be written by a chunk. No Python API may be used by workers.
pub unsafe extern "C" fn dispatch(
    inputs: *const f64,
    outputs: *mut f64,
    count: usize,
    first_invalid: *mut usize,
    run: NativeChunk,
) -> i32 {
    let active = symrs_core::ActiveCancellation::snapshot();
    let chunk = super::batch::chunk_size(count);
    let input_addr = inputs.expose_provenance();
    let output_addr = outputs.expose_provenance();
    let failure = (0..count.div_ceil(chunk))
        .into_par_iter()
        .find_map_first(|index| {
            active.enter(|| {
                let start = index * chunk;
                if symrs_core::check_cancelled_now().is_err() {
                    return Some((start, -1));
                }
                let mut invalid = 0;
                // SAFETY: dispatch owns both buffers until this join; disjoint
                // point intervals are interpreted with the compiled row strides.
                let status = unsafe {
                    run(
                        std::ptr::with_exposed_provenance(input_addr),
                        std::ptr::with_exposed_provenance_mut(output_addr),
                        start,
                        chunk.min(count - start),
                        &mut invalid,
                    )
                };
                (status != 0).then_some((start + invalid, status))
            })
        });
    if let Some((point, status)) = failure {
        if !first_invalid.is_null() {
            // SAFETY: only the caller writes the optional index, after joining.
            unsafe { *first_invalid = point };
        }
        status
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_dispatch_stops_after_a_cancelled_tile() {
        unsafe extern "C" fn cancel(
            _: *const f64,
            _: *mut f64,
            _: usize,
            _: usize,
            _: *mut usize,
        ) -> i32 {
            if let Some(token) = symrs_core::cancel::current_token() {
                token.cancel();
            }
            0
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let token = symrs_core::CancellationToken::new();
        let mut first = usize::MAX;
        let status = pool.install(|| {
            symrs_core::with_cancellation(&token, || {
                // SAFETY: the test kernel accesses no buffers and first lives through dispatch.
                unsafe {
                    dispatch(
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        16_387,
                        &mut first,
                        cancel,
                    )
                }
            })
        });
        assert_eq!(status, -1);
        assert!((1..16_387).contains(&first));
    }

    #[test]
    fn native_dispatch_returns_the_first_failure_across_chunks() {
        unsafe extern "C" fn check(
            _: *const f64,
            _: *mut f64,
            start: usize,
            count: usize,
            invalid: *mut usize,
        ) -> i32 {
            for (point, guard) in [(6_069, 2), (12_289, 1)] {
                if (start..start + count).contains(&point) {
                    // SAFETY: the dispatcher passes a live per-chunk index.
                    unsafe { *invalid = point - start };
                    return guard;
                }
            }
            0
        }

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let mut first = usize::MAX;
        let status = pool.install(|| {
            // SAFETY: the test kernel has zero inputs and outputs, and first
            // remains writable until the synchronous dispatch completes.
            unsafe {
                dispatch(
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    16_387,
                    &mut first,
                    check,
                )
            }
        });
        assert_eq!((status, first), (2, 6_069));
    }
}
