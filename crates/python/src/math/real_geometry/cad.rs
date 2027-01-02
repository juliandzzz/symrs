//! Python bindings for cylindrical decomposition and univariate sign queries.

use std::{cmp::Ordering, sync::Arc};

use pyo3::prelude::*;
use symrs::real_geometry::{
    CadLimits,
    cad::{CadCell, CadCellKind, CadTree, cylindrical_algebraic_decomposition},
    sturm_habicht,
};

use super::{
    RealGeometryLimits, build_cad_limits,
    sample::{Sample, sample_table, wrap_sample},
};
use crate::{
    coerce as exact,
    core::PyExpr,
    display::{html, svg},
    support::symrs_error,
};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyCadTree>()?;
    module.add_class::<PyCadCell>()?;
    module.add_function(wrap_pyfunction!(sturm_habicht_count, module)?)?;
    module.add_function(wrap_pyfunction!(tarski_query, module)?)?;
    module.add_function(wrap_pyfunction!(cad, module)?)
}

/// A sign-invariant cylindrical tree with exact real algebraic sample points.
#[pyclass(frozen, name = "CadTree", module = "symrs.real_geometry")]
struct PyCadTree(Arc<CadTree>);

#[pymethods]
impl PyCadTree {
    fn _repr_html_(&self) -> String {
        let mut counts = vec![0usize; self.0.variable_order().len() + 1];
        let mut stack = vec![(self.0.root(), 0)];
        while let Some((cell, depth)) = stack.pop() {
            counts[depth] += 1;
            stack.extend(cell.children().iter().map(|child| (child, depth + 1)));
        }
        let rows = self
            .0
            .variable_order()
            .iter()
            .zip(&counts[1..])
            .enumerate()
            .map(|(i, (variable, count))| {
                vec![
                    (i + 1).to_string(),
                    variable.name().to_owned(),
                    count.to_string(),
                ]
            })
            .collect::<Vec<_>>();
        let summary = html::card(
            "Cylindrical algebraic decomposition",
            "Sign-invariant CAD tree",
            &[
                ("Coordinate levels", rows.len().to_string()),
                (
                    "Cells including root",
                    counts.iter().sum::<usize>().to_string(),
                ),
            ],
        );
        format!(
            "{summary}{}",
            html::table(&["Depth", "Variable", "Cells"], &rows)
        )
    }

    fn _repr_svg_(&self) -> Option<String> {
        let mut nodes = Vec::new();
        let mut work = vec![(self.0.root(), None)];
        while let Some((cell, parent)) = work.pop() {
            if nodes.len() + work.len() + cell.children().len() >= 64 {
                return None;
            }
            let index = nodes.len();
            nodes.push((
                format!("{} (dim {})", cad_kind(cell.kind()), cell.dimension()),
                parent,
            ));
            work.extend(
                cell.children()
                    .iter()
                    .rev()
                    .map(|child| (child, Some(index))),
            );
        }
        Some(svg::tree_svg("CAD tree", &nodes))
    }

    /// Variables in the given base-to-fiber order.
    #[getter]
    fn variable_order(&self) -> Vec<String> {
        self.0
            .variable_order()
            .iter()
            .map(|symbol| symbol.name().to_owned())
            .collect()
    }

    /// The root over zero coordinates.
    #[getter]
    fn root(&self) -> PyCadCell {
        PyCadCell {
            tree: Arc::clone(&self.0),
            path: Vec::new(),
        }
    }

    /// Enumerate cells at a coordinate depth in left-to-right stack order.
    fn cells_at(&self, py: Python<'_>, depth: usize) -> Vec<PyCadCell> {
        if depth > self.0.variable_order().len() {
            return Vec::new();
        }
        py.detach(|| {
            let mut cells = vec![self.root()];
            for _ in 0..depth {
                cells = cells.iter().flat_map(PyCadCell::children).collect();
            }
            cells
        })
    }
}

/// One connected cell of a cylindrical decomposition.
#[pyclass(frozen, name = "CadCell", module = "symrs.real_geometry")]
struct PyCadCell {
    tree: Arc<CadTree>,
    path: Vec<usize>,
}

#[pymethods]
impl PyCadCell {
    fn _repr_html_(&self) -> String {
        let cell = self.cell();
        let signs = cell
            .sign_table()
            .iter()
            .map(|sign| match sign {
                Some(Ordering::Less) => "−",
                Some(Ordering::Equal) => "0",
                Some(Ordering::Greater) => "+",
                None => "unknown",
            })
            .collect::<Vec<_>>()
            .join(", ");
        let card = html::card(
            "CAD cell",
            cad_kind(cell.kind()),
            &[
                ("Dimension", cell.dimension().to_string()),
                ("Children", cell.children().len().to_string()),
                ("Signs in input order", signs),
            ],
        );
        if cell.sample().is_empty() {
            card
        } else {
            format!("{card}{}", sample_table(cell.sample()))
        }
    }

    /// Whether this cell is a root, section, or sector.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.cell().kind() {
            CadCellKind::Root => "root",
            CadCellKind::Section => "section",
            CadCellKind::Sector => "sector",
        }
    }

    /// Geometric dimension, the number of sectors on the path from the root.
    #[getter]
    fn dimension(&self) -> usize {
        self.cell().dimension()
    }

    /// Certified sample coordinates in cylindrical order.
    #[getter]
    fn sample(&self) -> Sample {
        wrap_sample(self.cell().sample())
    }

    /// Signs (-1, 0, +1) of input polynomials, with None for unavailable signs.
    #[getter]
    fn signs(&self) -> Vec<Option<i8>> {
        self.cell()
            .sign_table()
            .iter()
            .map(|sign| {
                sign.map(|sign| match sign {
                    Ordering::Less => -1,
                    Ordering::Equal => 0,
                    Ordering::Greater => 1,
                })
            })
            .collect()
    }

    /// The cells of the next stack, from left to right.
    #[getter]
    fn children(&self) -> Vec<Self> {
        (0..self.cell().children().len())
            .map(|index| {
                let mut path = self.path.clone();
                path.push(index);
                Self {
                    tree: Arc::clone(&self.tree),
                    path,
                }
            })
            .collect()
    }
}

/// Count distinct real roots of a nonzero polynomial in the given open interval.
/// Omitted bounds count to infinity on their respective sides.
#[pyfunction(signature = (polynomial, variable, *, lower=None, upper=None))]
fn sturm_habicht_count(
    py: Python<'_>,
    polynomial: &Bound<'_, PyAny>,
    variable: &Bound<'_, PyAny>,
    lower: Option<&Bound<'_, PyAny>>,
    upper: Option<&Bound<'_, PyAny>>,
) -> PyResult<usize> {
    let polynomial = exact::polynomial(polynomial)?;
    let variable = PyExpr::coerce_symbol(variable)?;
    let lower = lower.map(exact::rational).transpose()?;
    let upper = upper.map(exact::rational).transpose()?;
    py.detach(move || {
        sturm_habicht::count_real_roots_in_open_interval(
            &polynomial,
            &variable,
            lower,
            upper,
            CadLimits::default(),
        )
    })
    .map_err(symrs_error)
}

/// Count positive query signs minus negative signs at distinct real roots of polynomial.
#[pyfunction]
fn tarski_query(
    py: Python<'_>,
    polynomial: &Bound<'_, PyAny>,
    query: &Bound<'_, PyAny>,
    variable: &Bound<'_, PyAny>,
) -> PyResult<i64> {
    let polynomial = exact::polynomial(polynomial)?;
    let query = exact::polynomial(query)?;
    let variable = PyExpr::coerce_symbol(variable)?;
    py.detach(|| sturm_habicht::tarski_query(&polynomial, &query, &variable, CadLimits::default()))
        .map_err(symrs_error)
}

/// Compute a sign-invariant cylindrical decomposition in the given base-to-fiber order.
#[pyfunction]
#[pyo3(signature = (polynomials, variable_order, *, max_cells=None, max_steps=None, max_sylvester_dimension=None, limits=None))]
fn cad(
    py: Python<'_>,
    polynomials: &Bound<'_, PyAny>,
    variable_order: &Bound<'_, PyAny>,
    max_cells: Option<usize>,
    max_steps: Option<usize>,
    max_sylvester_dimension: Option<usize>,
    limits: Option<&RealGeometryLimits>,
) -> PyResult<PyCadTree> {
    let polynomials = exact::polynomials(polynomials)?;
    let variable_order = exact::symbols(variable_order)?;
    let limits = build_cad_limits(max_cells, max_steps, max_sylvester_dimension, limits);
    py.detach(|| cylindrical_algebraic_decomposition(&polynomials, &variable_order, limits))
        .map(|tree| PyCadTree(Arc::new(tree)))
        .map_err(symrs_error)
}

impl PyCadCell {
    fn cell(&self) -> &CadCell {
        self.path
            .iter()
            .fold(self.tree.root(), |cell, &index| &cell.children()[index])
    }
}

fn cad_kind(kind: CadCellKind) -> &'static str {
    match kind {
        CadCellKind::Root => "Root",
        CadCellKind::Section => "Section",
        CadCellKind::Sector => "Sector",
    }
}
