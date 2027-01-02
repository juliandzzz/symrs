//! Internal coordinates and oriented Z-matrix charts.

use pyo3::prelude::*;
use symrs_amo_optics::amo::vibrational::geometry::{
    Cartesian, InternalCoordinate as NativeCoordinate, ZMatrix as NativeZMatrix, ZReference, ZRow,
};

use crate::coerce::{Scalar, wrap_exprs};
use crate::core::PyExpr;
use crate::display::html;
use crate::support::symrs_error;

type CartesianInput = [Scalar; 3];
type CartesianOutput = (PyExpr, PyExpr, PyExpr);
type ZRowInput = (Vec<usize>, Vec<Scalar>);
type ZRowOutput = (Vec<usize>, Vec<PyExpr>);

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<InternalCoordinate>()?;
    module.add_class::<ZMatrix>()
}

/// A bond, angle, signed torsion, or transverse linear bend on zero-based atom indices.
#[pyclass(frozen, module = "symrs.amo_optics.vibrational")]
pub(super) struct InternalCoordinate(pub(super) NativeCoordinate);

#[pymethods]
impl InternalCoordinate {
    #[staticmethod]
    fn bond(i: usize, j: usize) -> Self {
        Self(NativeCoordinate::Bond([i, j]))
    }

    /// Unsigned angle i-j-k in radians, with vertex j.
    #[staticmethod]
    fn angle(i: usize, j: usize, k: usize) -> Self {
        Self(NativeCoordinate::Angle([i, j, k]))
    }

    /// Principal signed torsion i-j-k-l in (-π, π].
    #[staticmethod]
    fn torsion(i: usize, j: usize, k: usize, l: usize) -> Self {
        Self(NativeCoordinate::Torsion([i, j, k, l]))
    }

    /// Signed bend component along a fixed transverse direction.
    #[staticmethod]
    fn linear_bend(i: usize, j: usize, k: usize, direction: CartesianInput) -> Self {
        Self(NativeCoordinate::LinearBend {
            atoms: [i, j, k],
            direction: direction.map(|component| component.0),
        })
    }

    #[getter]
    fn kind(&self) -> &'static str {
        match &self.0 {
            NativeCoordinate::Bond(_) => "bond",
            NativeCoordinate::Angle(_) => "angle",
            NativeCoordinate::Torsion(_) => "torsion",
            NativeCoordinate::LinearBend { .. } => "linear_bend",
        }
    }

    #[getter]
    fn atoms(&self) -> Vec<usize> {
        match &self.0 {
            NativeCoordinate::Bond(atoms) => atoms.to_vec(),
            NativeCoordinate::Angle(atoms) | NativeCoordinate::LinearBend { atoms, .. } => {
                atoms.to_vec()
            }
            NativeCoordinate::Torsion(atoms) => atoms.to_vec(),
        }
    }

    #[getter]
    fn direction(&self) -> Option<CartesianOutput> {
        match &self.0 {
            NativeCoordinate::LinearBend { direction, .. } => {
                Some(cartesian_output(direction.clone()))
            }
            _ => None,
        }
    }

    /// Evaluate the coordinate exactly with any unresolved domain conditions.
    fn evaluate(&self, py: Python<'_>, positions: Vec<CartesianInput>) -> PyResult<PyExpr> {
        py.detach(|| self.0.evaluate(&cartesian(positions)))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        let mut rows = vec![("Atoms", format!("{:?}", self.atoms()))];
        if let NativeCoordinate::LinearBend {
            direction: [x, y, z],
            ..
        } = &self.0
        {
            rows.push(("Direction", format!("({x}, {y}, {z})")));
        }
        html::card("Internal coordinate", self.kind(), &rows)
    }

    fn __repr__(&self) -> String {
        format!(
            "InternalCoordinate(kind={:?}, atoms={:?})",
            self.kind(),
            self.atoms()
        )
    }
}

/// A noncollinear Z-matrix chart: each row is (earlier atom indices, exact values).
/// Values appear in length, angle, torsion order, with angles in radians.
#[pyclass(frozen, module = "symrs.amo_optics.vibrational")]
struct ZMatrix(NativeZMatrix);

#[pymethods]
impl ZMatrix {
    #[new]
    fn new(py: Python<'_>, rows: Vec<ZRowInput>) -> PyResult<Self> {
        py.detach(|| {
            let rows = rows.into_iter().map(z_row).collect::<PyResult<_>>()?;
            NativeZMatrix::new(rows).map(Self).map_err(symrs_error)
        })
    }

    /// Extract the exact Z-matrix on the given chart, without guessing references.
    #[staticmethod]
    fn from_cartesian(
        py: Python<'_>,
        positions: Vec<CartesianInput>,
        references: Vec<Vec<usize>>,
    ) -> PyResult<Self> {
        py.detach(|| {
            let references = references
                .iter()
                .map(|row| reference(row))
                .collect::<PyResult<Vec<_>>>()?;
            NativeZMatrix::from_cartesian(&cartesian(positions), &references)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    #[getter]
    fn rows(&self) -> Vec<ZRowOutput> {
        self.0
            .rows()
            .iter()
            .map(|row| {
                let (references, values) = row_parts(row);
                (references.to_vec(), wrap_exprs(values.into_iter().cloned()))
            })
            .collect()
    }

    /// Realize the chart with origin, +x, and the positive-y half-plane as anchors.
    fn to_cartesian(&self, py: Python<'_>) -> PyResult<Vec<CartesianOutput>> {
        py.detach(|| self.0.to_cartesian())
            .map(|positions| positions.into_iter().map(cartesian_output).collect())
            .map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        let rows = self
            .0
            .rows()
            .iter()
            .enumerate()
            .map(|(i, row)| {
                let (references, values) = row_parts(row);
                let mut cells = vec![i.to_string(), format!("{references:?}")];
                cells.extend(values.into_iter().map(ToString::to_string));
                cells.resize(5, String::new());
                cells
            })
            .collect::<Vec<_>>();
        html::details(
            "Z-matrix (angles in radians)",
            &html::table(&["Atom", "References", "Length", "Angle", "Torsion"], &rows),
        )
    }

    fn __repr__(&self) -> String {
        format!("ZMatrix(atoms={})", self.0.rows().len())
    }
}

pub(super) fn cartesian(positions: Vec<CartesianInput>) -> Vec<Cartesian> {
    positions
        .into_iter()
        .map(|point| point.map(|component| component.0))
        .collect()
}

fn cartesian_output([x, y, z]: Cartesian) -> CartesianOutput {
    (
        PyExpr::from_expr(x),
        PyExpr::from_expr(y),
        PyExpr::from_expr(z),
    )
}

fn reference(indices: &[usize]) -> PyResult<ZReference> {
    Ok(match *indices {
        [] => ZReference::Origin,
        [j] => ZReference::Bond(j),
        [j, k] => ZReference::Angle([j, k]),
        [j, k, l] => ZReference::Torsion([j, k, l]),
        _ => return Err(symrs_error("a Z-matrix row takes at most three references")),
    })
}

fn z_row((indices, values): ZRowInput) -> PyResult<ZRow> {
    Ok(match (reference(&indices)?, values.as_slice()) {
        (ZReference::Origin, []) => ZRow::Origin,
        (ZReference::Bond(atom), [length]) => ZRow::Bond {
            atom,
            length: length.0.clone(),
        },
        (ZReference::Angle(atoms), [length, angle]) => ZRow::Angle {
            atoms,
            length: length.0.clone(),
            angle: angle.0.clone(),
        },
        (ZReference::Torsion(atoms), [length, angle, torsion]) => ZRow::Torsion {
            atoms,
            length: length.0.clone(),
            angle: angle.0.clone(),
            torsion: torsion.0.clone(),
        },
        _ => {
            return Err(symrs_error(
                "a Z-matrix row needs one value for each reference",
            ));
        }
    })
}

fn row_parts(row: &ZRow) -> (&[usize], Vec<&symrs::Expr>) {
    match row {
        ZRow::Origin => (&[], vec![]),
        ZRow::Bond { atom, length } => (std::slice::from_ref(atom), vec![length]),
        ZRow::Angle {
            atoms,
            length,
            angle,
        } => (atoms, vec![length, angle]),
        ZRow::Torsion {
            atoms,
            length,
            angle,
            torsion,
        } => (atoms, vec![length, angle, torsion]),
    }
}
