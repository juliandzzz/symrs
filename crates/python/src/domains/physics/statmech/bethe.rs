//! Coordinate solutions, Bethe strings, and finite spin-chain spectra.

use std::num::NonZeroU32;

use num_bigint::BigInt;
use pyo3::prelude::*;
use symrs_algebra::AlgebraicNumber;
use symrs_statmech::integrable::bethe;

use super::fractions;
use crate::coerce::{Scalar, expressions, fraction, rational, scalars};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex, rational_latex};
use crate::display::html::card;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<BetheRatio>()?;
    module.add_class::<BetheEquations>()?;
    module.add_class::<BetheString>()?;
    module.add_class::<TwoMagnonBoundState>()?;
    module.add_class::<Momentum>()?;
    module.add_class::<BetheFamily>()?;
    module.add_class::<BetheWave>()?;
    module.add_class::<GapSector>()?;
    module.add_class::<FieldElement>()?;
    module.add_function(wrap_pyfunction!(two_body_scattering, module)?)?;
    module.add_function(wrap_pyfunction!(periodic_equations, module)?)?;
    module.add_function(wrap_pyfunction!(regular_energy, module)?)?;
    module.add_function(wrap_pyfunction!(xxx_rapidity_momentum, module)?)?;
    module.add_function(wrap_pyfunction!(xxz_rapidity_momentum, module)?)?;
    module.add_function(wrap_pyfunction!(xxx_string, module)?)?;
    module.add_function(wrap_pyfunction!(xxz_string, module)?)?;
    module.add_function(wrap_pyfunction!(xxx_string_scattering, module)?)?;
    module.add_function(wrap_pyfunction!(xxz_string_scattering, module)?)?;
    module.add_function(wrap_pyfunction!(two_magnon_bound_state, module)?)?;
    module.add_function(wrap_pyfunction!(small_chain_solutions, module)?)?;
    module.add_function(wrap_pyfunction!(exact_diagonalization, module)?)?;
    module.add_function(wrap_pyfunction!(six_site_gap_matching, module)?)
}

/// A ratio with its denominator kept separate to expose the pole locus.
#[pyclass(frozen, module = "symrs.statmech.integrable")]
struct BetheRatio(bethe::BetheRatio);

#[pymethods]
impl BetheRatio {
    #[getter]
    fn numerator(&self) -> PyExpr {
        PyExpr::from_expr(self.0.numerator().clone())
    }
    #[getter]
    fn denominator(&self) -> PyExpr {
        PyExpr::from_expr(self.0.denominator().clone())
    }
    fn value(&self) -> PyResult<PyExpr> {
        self.0.value().map(PyExpr::from_expr).map_err(symrs_error)
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\frac{{{}}}{{{}}}",
            latex(self.0.numerator()),
            latex(self.0.denominator())
        ))
    }

    fn __repr__(&self) -> String {
        format!(
            "BetheRatio({}, {})",
            self.0.numerator(),
            self.0.denominator()
        )
    }
}

/// Cleared periodic equations and the nonzero factors required for regular solutions.
#[pyclass(frozen, module = "symrs.statmech.integrable")]
struct BetheEquations(bethe::BetheEquations);

#[pymethods]
impl BetheEquations {
    #[getter]
    fn residuals(&self) -> Vec<PyExpr> {
        expressions(self.0.residuals().iter().cloned())
    }
    #[getter]
    fn nonzero_factors(&self) -> Vec<PyExpr> {
        expressions(self.0.nonzero_factors().iter().cloned())
    }
    fn _repr_html_(&self) -> String {
        card(
            "Bethe equations",
            "Exact residual system",
            &[
                ("Residual equations", self.0.residuals().len().to_string()),
                (
                    "Nonzero factors",
                    self.0.nonzero_factors().len().to_string(),
                ),
            ],
        )
    }

    fn __repr__(&self) -> String {
        format!("BetheEquations(count={})", self.0.residuals().len())
    }
}

#[pyclass(frozen, module = "symrs.statmech.integrable")]
struct BetheString(bethe::BetheString);

#[pymethods]
impl BetheString {
    #[getter]
    fn rapidities(&self) -> Vec<PyExpr> {
        expressions(self.0.rapidities().iter().cloned())
    }
    #[getter]
    fn momentum(&self) -> BetheRatio {
        BetheRatio(self.0.momentum().clone())
    }
    #[getter]
    fn energy(&self) -> BetheRatio {
        BetheRatio(self.0.energy().clone())
    }
    fn _repr_latex_(&self) -> String {
        let rapidities = self
            .0
            .rapidities()
            .iter()
            .map(latex)
            .collect::<Vec<_>>()
            .join(", ");
        inline_math(&format!(r"\left({}\right)", rapidities))
    }

    fn __repr__(&self) -> String {
        format!("BetheString(length={})", self.0.rapidities().len())
    }
}

#[pyclass(frozen, module = "symrs.statmech.integrable")]
struct TwoMagnonBoundState(bethe::TwoMagnonBoundState);

#[pymethods]
impl TwoMagnonBoundState {
    #[getter]
    fn energy(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.energy())
    }
    #[getter]
    fn decay_ratio_squared(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.decay_ratio_squared())
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\begin{{aligned}}E &={}\\ \text{{Squared decay ratio}} &={}\end{{aligned}}",
            rational_latex(self.0.energy()),
            rational_latex(self.0.decay_ratio_squared())
        ))
    }

    fn __repr__(&self) -> String {
        format!("TwoMagnonBoundState(energy={})", self.0.energy())
    }
}

#[pyclass(frozen, eq, module = "symrs.statmech.integrable")]
#[derive(PartialEq, Eq)]
struct Momentum(bethe::Momentum);

#[pymethods]
impl Momentum {
    #[getter]
    fn mode(&self) -> usize {
        self.0.mode()
    }
    #[getter]
    fn sites(&self) -> usize {
        self.0.sites()
    }
    #[getter]
    fn phase(&self) -> PyExpr {
        PyExpr::from_expr(self.0.phase())
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"k=\frac{{2\pi\,{}}}{{{}}}",
            self.0.mode(),
            self.0.sites()
        ))
    }

    fn __repr__(&self) -> String {
        format!("Momentum(mode={}, sites={})", self.mode(), self.sites())
    }
}

/// A seed wave with one energy per root of its monic polynomial.
#[pyclass(frozen, module = "symrs.statmech.integrable")]
struct BetheFamily(bethe::BetheFamily);

#[pymethods]
impl BetheFamily {
    #[getter]
    fn momentum(&self) -> Momentum {
        Momentum(self.0.momentum())
    }
    #[getter]
    fn energy_polynomial(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.energy_polynomial())
    }
    #[getter]
    fn wave(&self) -> BetheWave {
        BetheWave(self.0.wave().clone())
    }
    #[getter]
    fn lowering(&self) -> usize {
        self.0.lowering()
    }
    #[getter]
    fn is_spin_flipped(&self) -> bool {
        self.0.is_spin_flipped()
    }
    fn _repr_html_(&self) -> String {
        card(
            "Bethe eigenfamily",
            "Spin-chain momentum sector",
            &[
                ("Momentum mode", self.0.momentum().mode().to_string()),
                ("Sites", self.0.momentum().sites().to_string()),
                ("Lowering applications", self.0.lowering().to_string()),
                ("Spin flipped", self.0.is_spin_flipped().to_string()),
            ],
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "BetheFamily(momentum={}, wave={:?})",
            self.momentum().__repr__(),
            self.wave().kind()
        )
    }
}

/// Exact seed data before global spin lowering or flip.
#[pyclass(frozen, module = "symrs.statmech.integrable")]
struct BetheWave(bethe::BetheWave);

#[pymethods]
impl BetheWave {
    #[getter]
    fn kind(&self) -> &'static str {
        match &self.0 {
            bethe::BetheWave::Vacuum => "vacuum",
            bethe::BetheWave::PlaneWave => "plane_wave",
            bethe::BetheWave::RelativePair(_) => "relative_pair",
            bethe::BetheWave::CompactPair { .. } => "compact_pair",
            bethe::BetheWave::BaxterCubic { .. } => "baxter_cubic",
            bethe::BetheWave::SingularXxxTriple => "singular_xxx_triple",
            bethe::BetheWave::FreeFermionTriple { .. } => "free_fermion_triple",
            bethe::BetheWave::GapTriple { .. } => "gap_triple",
            _ => "unknown",
        }
    }

    /// Ascending energy-polynomial coefficients per separation for a relative pair.
    #[getter]
    fn relative_polynomials(&self, py: Python<'_>) -> PyResult<Option<Vec<Vec<Py<PyAny>>>>> {
        match &self.0 {
            bethe::BetheWave::RelativePair(values) => values
                .iter()
                .map(|row| fractions(py, row))
                .collect::<PyResult<_>>()
                .map(Some),
            _ => Ok(None),
        }
    }
    #[getter]
    fn compact_separation(&self) -> Option<usize> {
        match self.0 {
            bethe::BetheWave::CompactPair { separation } => Some(separation),
            _ => None,
        }
    }
    /// Linear and constant terms of the monic depressed Baxter cubic.
    #[getter]
    fn baxter_coefficients(&self) -> Option<(FieldElement, FieldElement)> {
        match &self.0 {
            bethe::BetheWave::BaxterCubic { linear, constant } => {
                Some((FieldElement(linear.clone()), FieldElement(constant.clone())))
            }
            _ => None,
        }
    }
    #[getter]
    fn fermion_modes(&self) -> Option<(usize, usize, usize)> {
        match self.0 {
            bethe::BetheWave::FreeFermionTriple { modes: [a, b, c] } => Some((a, b, c)),
            _ => None,
        }
    }
    /// Ordered representatives (a,b,c) of the cyclic gap orbits, for a gap triple.
    #[getter]
    fn gap_basis(&self) -> Option<Vec<(usize, usize, usize)>> {
        match &self.0 {
            bethe::BetheWave::GapTriple { gaps, .. } => {
                Some(gaps.iter().map(|&[a, b, c]| (a, b, c)).collect())
            }
            _ => None,
        }
    }
    /// Ascending energy-polynomial coefficients per representative gap triple.
    /// The field generator is embedded as exp(i*pi/3), independently of the mode.
    #[getter]
    fn gap_polynomials(&self) -> Option<Vec<Vec<FieldElement>>> {
        match &self.0 {
            bethe::BetheWave::GapTriple { polynomials, .. } => Some(
                polynomials
                    .iter()
                    .map(|row| row.iter().cloned().map(FieldElement).collect())
                    .collect(),
            ),
            _ => None,
        }
    }
    fn _repr_html_(&self) -> String {
        card(
            "Bethe wavefunction",
            "Wavefunction construction",
            &[("Kind", self.kind().to_owned())],
        )
    }

    fn __repr__(&self) -> String {
        format!("BetheWave(kind={:?})", self.kind())
    }
}

/// Momentum block in the six-site, three-magnon gap coordinates.
#[pyclass(frozen, module = "symrs.statmech.integrable")]
struct GapSector(bethe::GapSector);

#[pymethods]
impl GapSector {
    #[getter]
    fn momentum(&self) -> Momentum {
        Momentum(self.0.momentum())
    }
    #[getter]
    fn gap_basis(&self) -> Vec<(usize, usize, usize)> {
        self.0
            .gap_basis()
            .iter()
            .map(|&[a, b, c]| (a, b, c))
            .collect()
    }
    #[getter]
    fn matching_matrix(&self) -> Vec<Vec<FieldElement>> {
        self.0
            .matching_matrix()
            .iter()
            .map(|row| row.iter().cloned().map(FieldElement).collect())
            .collect()
    }
    #[getter]
    fn energy_polynomial(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.energy_polynomial())
    }
    fn _repr_html_(&self) -> String {
        card(
            "Bethe gap sector",
            "Ordered three-magnon gap basis",
            &[
                ("Momentum mode", self.0.momentum().mode().to_string()),
                ("Basis size", self.0.gap_basis().len().to_string()),
            ],
        )
    }

    fn __repr__(&self) -> String {
        format!("GapSector(momentum={})", self.momentum().__repr__())
    }
}

/// An exact number-field element in the power basis of the field generator.
#[pyclass(frozen, module = "symrs.statmech.integrable")]
struct FieldElement(AlgebraicNumber);

#[pymethods]
impl FieldElement {
    #[getter]
    fn defining_polynomial(&self) -> Vec<BigInt> {
        self.0.field().defining_polynomial().to_vec()
    }
    #[getter]
    fn coefficients(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.coefficients())
    }
    fn _repr_html_(&self) -> String {
        card(
            "Algebraic field element",
            "Coefficients in ascending powers of the field generator",
            &[
                ("Field degree", self.0.field().degree().to_string()),
                (
                    "Coefficients",
                    self.0
                        .coefficients()
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join(", "),
                ),
            ],
        )
    }

    fn __repr__(&self) -> String {
        format!("FieldElement(degree={})", self.0.field().degree())
    }
}

#[pyfunction]
fn two_body_scattering(delta: Scalar, left: Scalar, right: Scalar) -> BetheRatio {
    BetheRatio(bethe::two_body_scattering(&delta.0, &left.0, &right.0))
}

#[pyfunction]
fn periodic_equations(
    py: Python<'_>,
    sites: usize,
    delta: Scalar,
    momenta: Vec<Scalar>,
) -> PyResult<BetheEquations> {
    py.detach(|| {
        bethe::periodic_equations(sites, &delta.0, &scalars(momenta))
            .map(BetheEquations)
            .map_err(symrs_error)
    })
}

#[pyfunction]
fn regular_energy(py: Python<'_>, delta: Scalar, momenta: Vec<Scalar>) -> PyResult<PyExpr> {
    py.detach(|| {
        bethe::regular_energy(&delta.0, &scalars(momenta))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    })
}

#[pyfunction]
fn xxx_rapidity_momentum(x: Scalar) -> BetheRatio {
    BetheRatio(bethe::xxx_rapidity_momentum(&x.0))
}

#[pyfunction]
fn xxz_rapidity_momentum(t: Scalar, q: Scalar) -> PyResult<BetheRatio> {
    bethe::xxz_rapidity_momentum(&t.0, &q.0)
        .map(BetheRatio)
        .map_err(symrs_error)
}

#[pyfunction]
fn xxx_string(py: Python<'_>, center: Scalar, length: u32) -> PyResult<BetheString> {
    let length = positive_length(length)?;
    Ok(py.detach(|| BetheString(bethe::xxx_string(&center.0, length))))
}

#[pyfunction]
fn xxz_string(py: Python<'_>, center: Scalar, q: Scalar, length: u32) -> PyResult<BetheString> {
    let length = positive_length(length)?;
    py.detach(|| {
        bethe::xxz_string(&center.0, &q.0, length)
            .map(BetheString)
            .map_err(symrs_error)
    })
}

#[pyfunction]
fn xxx_string_scattering(
    py: Python<'_>,
    difference: Scalar,
    n: u32,
    m: u32,
) -> PyResult<BetheRatio> {
    let (n, m) = (positive_length(n)?, positive_length(m)?);
    Ok(py.detach(|| BetheRatio(bethe::xxx_string_scattering(&difference.0, n, m))))
}

#[pyfunction]
fn xxz_string_scattering(
    py: Python<'_>,
    left: Scalar,
    right: Scalar,
    q: Scalar,
    n: u32,
    m: u32,
) -> PyResult<BetheRatio> {
    let (n, m) = (positive_length(n)?, positive_length(m)?);
    py.detach(|| {
        bethe::xxz_string_scattering(&left.0, &right.0, &q.0, n, m)
            .map(BetheRatio)
            .map_err(symrs_error)
    })
}

#[pyfunction]
fn two_magnon_bound_state(
    cos_k: &Bound<'_, PyAny>,
    delta: &Bound<'_, PyAny>,
) -> PyResult<Option<TwoMagnonBoundState>> {
    bethe::two_magnon_bound_state(&rational(cos_k)?, &rational(delta)?)
        .map(|state| state.map(TwoMagnonBoundState))
        .map_err(symrs_error)
}

/// Complete four- or six-site coordinate-wave basis at rational XXZ anisotropy.
/// For the interacting six-site three-magnon sector away from XXX, waves use
/// cyclic gap amplitudes; this does not enumerate individual Bethe rapidities.
#[pyfunction]
fn small_chain_solutions(
    py: Python<'_>,
    sites: usize,
    magnons: usize,
    delta: &Bound<'_, PyAny>,
) -> PyResult<Vec<BetheFamily>> {
    let delta = rational(delta)?;
    let families = py
        .detach(|| bethe::small_chain_solutions(sites, magnons, &delta))
        .map_err(symrs_error)?;
    Ok(families.into_iter().map(BetheFamily).collect())
}

/// Monic spin-sector characteristic polynomial, in ascending energy order.
#[pyfunction]
fn exact_diagonalization(
    py: Python<'_>,
    sites: usize,
    magnons: usize,
    delta: &Bound<'_, PyAny>,
) -> PyResult<Vec<Py<PyAny>>> {
    let delta = rational(delta)?;
    let polynomial = py
        .detach(|| bethe::exact_diagonalization(sites, magnons, &delta))
        .map_err(symrs_error)?;
    fractions(py, &polynomial)
}

#[pyfunction]
fn six_site_gap_matching(py: Python<'_>, delta: &Bound<'_, PyAny>) -> PyResult<Vec<GapSector>> {
    let delta = rational(delta)?;
    let sectors = py
        .detach(|| bethe::six_site_gap_matching(&delta))
        .map_err(symrs_error)?;
    Ok(sectors.into_iter().map(GapSector).collect())
}

fn positive_length(length: u32) -> PyResult<NonZeroU32> {
    NonZeroU32::new(length).ok_or_else(|| symrs_error("string lengths must be positive"))
}
