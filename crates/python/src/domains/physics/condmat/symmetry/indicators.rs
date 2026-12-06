//! Symmetry indicators, EBR compatibility, and Fu-Kane invariants.

use num_bigint::{BigInt, BigUint};
use pyo3::prelude::*;
use symrs_condmat::symmetry::indicators as ind;

use crate::display::html::{card, table};
use crate::support::symrs_error;

/// Registers the indicator and compatibility-table types.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyParity>()?;
    module.add_class::<PyRotationEigenvalues>()?;
    module.add_class::<PyCompatibilityTable>()?;
    module.add_function(wrap_pyfunction!(fu_kane_2d, module)?)?;
    module.add_function(wrap_pyfunction!(fu_kane_3d, module)?)
}

/// Inversion eigenvalue of one state in an occupied Kramers pair.
#[pyclass(
    eq,
    eq_int,
    from_py_object,
    frozen,
    name = "Parity",
    module = "symrs.condmat.symmetry"
)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PyParity {
    Even,
    Odd,
}

impl From<PyParity> for ind::Parity {
    fn from(value: PyParity) -> Self {
        match value {
            PyParity::Even => Self::Even,
            PyParity::Odd => Self::Odd,
        }
    }
}

/// Rotation eigenvalue labels at inequivalent little-group momenta.
#[pyclass(
    frozen,
    eq,
    name = "RotationEigenvalues",
    module = "symrs.condmat.symmetry"
)]
#[derive(Clone, PartialEq, Eq)]
struct PyRotationEigenvalues(Spectrum);

#[derive(Clone, PartialEq, Eq)]
enum Spectrum {
    C2([Vec<u8>; 4]),
    C3([Vec<u8>; 3]),
    C4([Vec<u8>; 3]),
    C6([Vec<u8>; 3]),
}

#[pymethods]
impl PyRotationEigenvalues {
    /// Gamma, X, Y, M labels (all C2); each nested sequence has one u8 per band.
    #[staticmethod]
    fn c2(points: [Vec<u8>; 4]) -> Self {
        Self(Spectrum::C2(points))
    }

    /// Gamma, K, K' labels (all C3); each nested sequence has one u8 per band.
    #[staticmethod]
    fn c3(points: [Vec<u8>; 3]) -> Self {
        Self(Spectrum::C3(points))
    }

    /// Gamma and M (C4), X (C2) labels; each nested sequence has one u8 per band.
    #[staticmethod]
    fn c4(points: [Vec<u8>; 3]) -> Self {
        Self(Spectrum::C4(points))
    }

    /// Gamma (C6), K (C3), M (C2) labels; each nested sequence has one u8 per band.
    #[staticmethod]
    fn c6(points: [Vec<u8>; 3]) -> Self {
        Self(Spectrum::C6(points))
    }

    /// Returns C modulo n, equivalently exp(2πi C/n), for a gapped Cn-symmetric insulator.
    fn chern_residue(&self, py: Python<'_>, spinful: bool) -> PyResult<u8> {
        py.detach(|| {
            let spectrum = match &self.0 {
                Spectrum::C2([a, b, c, d]) => ind::RotationEigenvalues::C2([
                    a.as_slice(),
                    b.as_slice(),
                    c.as_slice(),
                    d.as_slice(),
                ]),
                Spectrum::C3([a, b, c]) => {
                    ind::RotationEigenvalues::C3([a.as_slice(), b.as_slice(), c.as_slice()])
                }
                Spectrum::C4([a, b, c]) => {
                    ind::RotationEigenvalues::C4([a.as_slice(), b.as_slice(), c.as_slice()])
                }
                Spectrum::C6([a, b, c]) => {
                    ind::RotationEigenvalues::C6([a.as_slice(), b.as_slice(), c.as_slice()])
                }
            };
            spectrum.chern_residue(spinful)
        })
        .map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        let (order, points): (_, &[Vec<u8>]) = match &self.0 {
            Spectrum::C2(points) => (2, points),
            Spectrum::C3(points) => (3, points),
            Spectrum::C4(points) => (4, points),
            Spectrum::C6(points) => (6, points),
        };
        let rows: Vec<_> = points
            .iter()
            .enumerate()
            .map(|(point, powers)| {
                vec![
                    point.to_string(),
                    powers
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join(", "),
                ]
            })
            .collect();
        card(
            "Rotation eigenvalues",
            "Rotation powers in input momentum-point order",
            &[("Rotation order", order.to_string())],
        ) + &table(&["Point index", "Eigenvalue powers"], &rows)
    }

    fn __repr__(&self) -> String {
        let order = match self.0 {
            Spectrum::C2(_) => 2,
            Spectrum::C3(_) => 3,
            Spectrum::C4(_) => 4,
            Spectrum::C6(_) => 6,
        };
        format!("RotationEigenvalues(C{order})")
    }
}

/// Branching constraints and elementary band representations (EBRs) in one
/// irrep ordering. The constructor validates every supplied EBR generator.
#[pyclass(frozen, name = "CompatibilityTable", module = "symrs.condmat.symmetry")]
struct PyCompatibilityTable {
    table: ind::CompatibilityTable,
    irreps: usize,
    generators: usize,
}

#[pymethods]
impl PyCompatibilityTable {
    /// relations are signed integer rows; generators are nonnegative EBR
    /// columns. Both are sequences of length-irreps sequences.
    #[new]
    fn new(
        py: Python<'_>,
        irreps: usize,
        relations: Vec<Vec<BigInt>>,
        generators: Vec<Vec<BigUint>>,
    ) -> PyResult<Self> {
        let count = generators.len();
        let table = py
            .detach(|| ind::CompatibilityTable::new(irreps, relations, generators))
            .map_err(symrs_error)?;
        Ok(Self {
            table,
            irreps,
            generators: count,
        })
    }

    /// Checks every supplied endpoint-to-line compatibility relation.
    fn is_compatible(&self, py: Python<'_>, bands: Vec<BigUint>) -> PyResult<bool> {
        py.detach(|| self.table.is_compatible(&bands))
            .map_err(symrs_error)
    }

    /// Checks a proposed nonnegative EBR decomposition, not merely dimensions.
    fn verifies_decomposition(
        &self,
        py: Python<'_>,
        bands: Vec<BigUint>,
        copies: Vec<BigUint>,
    ) -> PyResult<bool> {
        py.detach(|| self.table.verifies_decomposition(&bands, &copies))
            .map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        card(
            "Band compatibility table",
            "Symmetry-representation relations",
            &[
                ("Irreducible representations", self.irreps.to_string()),
                ("Induced generators", self.generators.to_string()),
            ],
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "CompatibilityTable(irreps={}, generators={})",
            self.irreps, self.generators,
        )
    }
}

/// Fu-Kane invariant from four TRIM; each nested sequence holds one Parity per
/// occupied Kramers pair.
#[pyfunction]
fn fu_kane_2d(parities: [Vec<PyParity>; 4]) -> PyResult<u8> {
    let [a, b, c, d] =
        parities.map(|row| row.into_iter().map(ind::Parity::from).collect::<Vec<_>>());
    ind::fu_kane_2d([a.as_slice(), b.as_slice(), c.as_slice(), d.as_slice()]).map_err(symrs_error)
}

/// Returns (nu0, nu1, nu2, nu3) from eight TRIM; TRIM index is n1 + 2 n2 + 4 n3.
#[pyfunction]
fn fu_kane_3d(parities: [Vec<PyParity>; 8]) -> PyResult<(u8, u8, u8, u8)> {
    let [a, b, c, d, e, f, g, h] =
        parities.map(|row| row.into_iter().map(ind::Parity::from).collect::<Vec<_>>());
    let bits = ind::fu_kane_3d([
        a.as_slice(),
        b.as_slice(),
        c.as_slice(),
        d.as_slice(),
        e.as_slice(),
        f.as_slice(),
        g.as_slice(),
        h.as_slice(),
    ])
    .map_err(symrs_error)?;
    Ok((bits[0], bits[1], bits[2], bits[3]))
}
