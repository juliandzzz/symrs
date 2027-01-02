//! Binary64 NumPy I/O without scalar boxing under the Python 3.9 limited ABI.

use std::marker::PhantomData;
use std::ops::RangeInclusive;

use num_complex::Complex64;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyModule, PyString};

pub(super) fn loaded_numpy(py: Python<'_>) -> PyResult<Option<Bound<'_, PyModule>>> {
    let name = PyString::intern(py, "numpy");
    // SAFETY: name is a live string; PyImport_GetModule returns a new reference
    // or NULL without importing the module.
    let module =
        unsafe { Bound::from_owned_ptr_or_opt(py, pyo3::ffi::PyImport_GetModule(name.as_ptr())) };
    match module {
        Some(module) => Ok(module.cast_into::<PyModule>().ok()),
        None => PyErr::take(py).map_or(Ok(None), Err),
    }
}

pub(super) struct NumericArray<'py, T> {
    bytes: Bound<'py, PyBytes>,
    shape: Vec<usize>,
    scalar: PhantomData<T>,
}

impl<'py, T: ArrayScalar> NumericArray<'py, T> {
    pub(super) fn read(
        points: &Bound<'py, PyAny>,
        numpy: &Bound<'py, PyModule>,
        ranks: RangeInclusive<usize>,
    ) -> PyResult<Option<Self>> {
        if !points.get_type().is(numpy.getattr("ndarray")?) {
            return Ok(None);
        }
        let shape: Vec<usize> = points.getattr("shape")?.extract()?;
        if !ranks.contains(&shape.len()) {
            return Ok(None);
        }
        let dtype = points.getattr("dtype")?;
        let kind = dtype.getattr("kind")?.extract::<char>()? as u8;
        let itemsize: usize = dtype.getattr("itemsize")?.extract()?;
        if !T::accepts(kind, itemsize) {
            return Ok(None);
        }
        let contiguous;
        let source =
            if kind == T::KIND && itemsize == T::SIZE && dtype.getattr("isnative")?.is_truthy()? {
                points
            } else {
                contiguous = numpy
                    .getattr("ascontiguousarray")?
                    .call1((points, T::DTYPE))?;
                &contiguous
            };
        // The limited ABI before 3.11 has no PyBuffer. An immutable C-order
        // snapshot also avoids borrowing user-owned writable storage while detached.
        let bytes = source.call_method0("tobytes")?.cast_into::<PyBytes>()?;
        Ok(Some(Self {
            bytes,
            shape,
            scalar: PhantomData,
        }))
    }

    pub(super) fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub(super) fn as_bytes(&self) -> &[u8] {
        self.bytes.as_bytes()
    }

    pub(super) fn to_vec(&self) -> Vec<T> {
        self.as_bytes().chunks_exact(T::SIZE).map(T::read).collect()
    }
}

pub(super) fn output<'py, T: ArrayScalar>(
    numpy: &Bound<'py, PyModule>,
    values: &[T],
    count: usize,
    width: usize,
) -> PyResult<Py<PyAny>> {
    let bytes = PyBytes::new_with(numpy.py(), size_of_val(values), |bytes| {
        for (destination, value) in bytes.chunks_exact_mut(T::SIZE).zip(values) {
            value.write(destination);
        }
        Ok(())
    })?;
    Ok(numpy
        .getattr("frombuffer")?
        .call1((bytes, T::DTYPE))?
        .call_method1("reshape", (count, width))?
        .call_method0("copy")?
        .unbind())
}

pub(super) trait ArrayScalar: Copy {
    const DTYPE: &'static str;
    const KIND: u8;
    const SIZE: usize;

    fn accepts(kind: u8, size: usize) -> bool;
    fn read(bytes: &[u8]) -> Self;
    fn write(self, bytes: &mut [u8]);
}

impl ArrayScalar for f64 {
    const DTYPE: &'static str = "float64";
    const KIND: u8 = b'f';
    const SIZE: usize = size_of::<Self>();

    fn accepts(kind: u8, size: usize) -> bool {
        kind == Self::KIND && size == Self::SIZE
    }

    fn read(bytes: &[u8]) -> Self {
        Self::from_ne_bytes(bytes.try_into().expect("binary64 width"))
    }

    fn write(self, bytes: &mut [u8]) {
        bytes.copy_from_slice(&self.to_ne_bytes());
    }
}

impl ArrayScalar for Complex64 {
    const DTYPE: &'static str = "complex128";
    const KIND: u8 = b'c';
    const SIZE: usize = 2 * f64::SIZE;

    fn accepts(kind: u8, size: usize) -> bool {
        f64::accepts(kind, size) || kind == Self::KIND && size == Self::SIZE
    }

    fn read(bytes: &[u8]) -> Self {
        let (real, imaginary) = bytes.split_at(f64::SIZE);
        Self::new(f64::read(real), f64::read(imaginary))
    }

    fn write(self, bytes: &mut [u8]) {
        let (real, imaginary) = bytes.split_at_mut(f64::SIZE);
        self.re.write(real);
        self.im.write(imaginary);
    }
}
