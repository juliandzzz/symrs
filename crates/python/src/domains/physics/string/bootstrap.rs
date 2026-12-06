//! Exact conformal blocks, crossing data, and Fefferman–Graham holography.

use num_rational::BigRational;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs_algebra::high_precision::BinaryPrecision;
use symrs_string::bootstrap::blocks::{
    self, CrossingDerivative as NativeCrossingDerivative, CrossingParity,
    CrossingTable as NativeCrossingTable, RadialExpansion,
};
use symrs_string::bootstrap::gap;
use symrs_string::bootstrap::holography as h;

use crate::coerce::{fraction, rational};
use crate::core::float::decimal_string;
use crate::core::latex::{bmatrix, inline_math, rational_latex};
use crate::display::html::{card, details, table};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<ConformalBlock>()?;
    module.add_class::<CrossingDerivative>()?;
    module.add_class::<CrossingTable>()?;
    module.add_class::<BoundaryCurvature>()?;
    module.add_class::<FourthOrderData>()?;
    module.add_class::<EinsteinAnomaly>()?;
    module.add_function(wrap_pyfunction!(chiral_series, module)?)?;
    module.add_function(wrap_pyfunction!(casimir_eigenvalue, module)?)?;
    module.add_function(wrap_pyfunction!(conformal_block_2d, module)?)?;
    module.add_function(wrap_pyfunction!(conformal_block_4d, module)?)?;
    module.add_function(wrap_pyfunction!(radial_block, module)?)?;
    module.add_function(wrap_pyfunction!(crossing_derivatives_1d, module)?)?;
    module.add_function(wrap_pyfunction!(certify_1d_gap_bound, module)?)?;
    module.add_function(wrap_pyfunction!(fefferman_graham_g2, module)?)?;
    module.add_function(wrap_pyfunction!(holographic_weyl_anomaly_4d, module)?)
}

/// Exact radial expansion of an identical-scalar conformal block.
#[pyclass(frozen, name = "ConformalBlock", module = "symrs.string.bootstrap")]
#[derive(Clone)]
struct ConformalBlock(RadialExpansion);

#[pymethods]
impl ConformalBlock {
    /// Maximum descendant level, including identically zero odd levels.
    #[getter]
    fn order(&self) -> usize {
        self.0.order()
    }

    /// Coefficients in ascending powers of `w`; total degree is `spin + level`.
    fn homogeneous_level(&self, py: Python<'_>, level: usize) -> PyResult<Option<Vec<Py<PyAny>>>> {
        self.0
            .homogeneous_level(level)
            .map(|values| rationals(py, values))
            .transpose()
    }

    /// Check `(D - C/2) G = O(r^(delta + order + 1))` exactly.
    fn verifies_casimir(&self) -> bool {
        self.0.verifies_casimir()
    }

    /// Evaluate `G(r, eta) / (4 r)^delta` exactly at rational coordinates.
    fn evaluate_normalized(
        &self,
        py: Python<'_>,
        r: &Bound<'_, PyAny>,
        eta: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let r = rational(r)?;
        let eta = rational(eta)?;
        let block = &self.0;
        let value = py
            .detach(move || block.evaluate_normalized(&r, &eta))
            .map_err(symrs_error)?;
        fraction(py, &value)
    }

    /// Evaluate the truncated block at a specified binary working precision.
    #[pyo3(signature = (r, eta, precision_bits = 200))]
    fn evaluate(
        &self,
        py: Python<'_>,
        r: &Bound<'_, PyAny>,
        eta: &Bound<'_, PyAny>,
        precision_bits: u32,
    ) -> PyResult<String> {
        let r = rational(r)?;
        let eta = rational(eta)?;
        let precision = BinaryPrecision::new(precision_bits).map_err(symrs_error)?;
        let block = &self.0;
        let value = py
            .detach(move || block.evaluate(&r, &eta, precision))
            .map_err(symrs_error)?;
        Ok(decimal_string(
            &value.to_rational(),
            precision_bits as usize,
        ))
    }

    fn _repr_html_(&self) -> String {
        card(
            "Conformal block",
            "Exact radial expansion",
            &[("Maximum radial order", self.0.order().to_string())],
        )
    }
}

/// An exact mixed derivative at the crossing-symmetric point.
#[pyclass(
    frozen,
    eq,
    name = "CrossingDerivative",
    module = "symrs.string.bootstrap"
)]
#[derive(Clone, PartialEq)]
struct CrossingDerivative(NativeCrossingDerivative);

#[pymethods]
impl CrossingDerivative {
    /// Indices of the mixed derivative.
    #[getter]
    fn order(&self) -> (usize, usize) {
        self.0.order()
    }

    /// Coefficients in the chiral boundary basis, with `2^(-2 phi)` removed.
    #[getter]
    fn coefficients(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        rationals(py, self.0.coefficients())
    }

    fn _repr_latex_(&self) -> String {
        let (m, n) = self.0.order();
        let row = bmatrix([self.0.coefficients().iter().map(rational_latex)]);
        inline_math(&format!(r#"\text{{Derivative }}({m},{n}):\quad {row}"#))
    }
}

/// Exact symbolic crossing derivatives and their chiral parameters.
#[pyclass(frozen, eq, name = "CrossingTable", module = "symrs.string.bootstrap")]
#[derive(Clone, PartialEq)]
struct CrossingTable(NativeCrossingTable);

#[pymethods]
impl CrossingTable {
    #[getter]
    fn chiral_parameters(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let (a, b) = self.0.chiral_parameters();
        Ok((fraction(py, a)?, fraction(py, b)?))
    }

    #[getter]
    fn entries(&self) -> Vec<CrossingDerivative> {
        self.0
            .entries()
            .iter()
            .cloned()
            .map(CrossingDerivative)
            .collect()
    }

    /// Evaluate all entries using chiral series truncated at `order`.
    #[pyo3(signature = (order, precision_bits = 200))]
    fn evaluate(&self, py: Python<'_>, order: usize, precision_bits: u32) -> PyResult<Vec<String>> {
        let precision = BinaryPrecision::new(precision_bits).map_err(symrs_error)?;
        let table = &self.0;
        let values = py
            .detach(move || table.evaluate(order, precision))
            .map_err(symrs_error)?;
        Ok(values
            .iter()
            .map(|value| decimal_string(&value.to_rational(), precision_bits as usize))
            .collect())
    }

    fn _repr_html_(&self) -> String {
        let (a, b) = self.0.chiral_parameters();
        let entries = self.0.entries();
        let summary = card(
            "Crossing derivatives",
            "Exact coefficients at the crossing-symmetric point",
            &[
                ("Chiral parameter a", inline_math(&rational_latex(a))),
                ("Chiral parameter b", inline_math(&rational_latex(b))),
                ("Derivatives", entries.len().to_string()),
            ],
        );
        let rows: Vec<_> = entries
            .iter()
            .take(12)
            .map(|entry| {
                let (m, n) = entry.order();
                let mut row = vec![m.to_string(), n.to_string()];
                row.extend(
                    entry
                        .coefficients()
                        .iter()
                        .map(|value| inline_math(&rational_latex(value))),
                );
                row
            })
            .collect();
        summary
            + &details(
                &format!("Coefficient rows ({} of {})", rows.len(), entries.len()),
                &table(&["m", "n", "kₐ kᵦ", "kₐ kᵦ′", "kₐ′ kᵦ", "kₐ′ kᵦ′"], &rows),
            )
    }
}

/// Exact pointwise boundary data for the Fefferman–Graham expansion.
#[pyclass(
    frozen,
    eq,
    name = "BoundaryCurvature",
    module = "symrs.string.bootstrap"
)]
#[derive(Clone, PartialEq)]
struct BoundaryCurvature {
    inner: h::BoundaryCurvature,
    dimension: usize,
}

#[pymethods]
impl BoundaryCurvature {
    #[new]
    fn new(
        py: Python<'_>,
        dimension: usize,
        metric: &Bound<'_, PyAny>,
        ricci: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let metric = rational_values(metric)?;
        let ricci = rational_values(ricci)?;
        let inner = py
            .detach(move || h::BoundaryCurvature::new(dimension, metric, ricci))
            .map_err(symrs_error)?;
        Ok(Self { inner, dimension })
    }

    #[getter]
    fn dimension(&self) -> usize {
        self.dimension
    }

    #[getter]
    fn scalar_curvature(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.inner.scalar_curvature())
    }

    #[getter]
    fn ricci_square(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.inner.ricci_square())
    }

    #[getter]
    fn second_order_trace(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.inner.second_order_trace())
    }

    /// Solve the order-zero tangential Einstein equation for `g2`.
    fn second_order(&self, py: Python<'_>) -> PyResult<Vec<Vec<Py<PyAny>>>> {
        let values = self.inner.second_order().map_err(symrs_error)?;
        matrix(py, self.dimension, &values)
    }

    /// Solve the Einstein equations for the locally determined `g4` data.
    fn fourth_order(
        &self,
        py: Python<'_>,
        ricci_gradient: &Bound<'_, PyAny>,
        ricci_hessian: &Bound<'_, PyAny>,
    ) -> PyResult<FourthOrderData> {
        let gradient = rational_values(ricci_gradient)?;
        let hessian = rational_values(ricci_hessian)?;
        let curvature = &self.inner;
        let data = py
            .detach(move || curvature.fourth_order(&gradient, &hessian))
            .map_err(symrs_error)?;
        Ok(FourthOrderData(data))
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r#"\begin{{aligned}}d&={}\\R&={}\\R_{{ij}}R^{{ij}}&={}\\\operatorname{{tr}} g_{{(2)}}&={}\end{{aligned}}"#,
            self.dimension,
            rational_latex(&self.inner.scalar_curvature()),
            rational_latex(&self.inner.ricci_square()),
            rational_latex(&self.inner.second_order_trace())
        ))
    }
}

/// The locally fixed Fefferman–Graham data at boundary dimension four.
#[pyclass(
    frozen,
    eq,
    name = "FourthOrderData",
    module = "symrs.string.bootstrap"
)]
#[derive(Clone, PartialEq)]
struct FourthOrderData(h::FourthOrderData);

#[pymethods]
impl FourthOrderData {
    /// Complete `g4` from normalizable stress data satisfying its constraints.
    fn normalizable_coefficient(
        &self,
        py: Python<'_>,
        stress: &Bound<'_, PyAny>,
        stress_gradient: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let stress = rational_values(stress)?;
        let gradient = rational_values(stress_gradient)?;
        let data = &self.0;
        let values = py
            .detach(move || data.normalizable_coefficient(&stress, &gradient))
            .map_err(symrs_error)?;
        rationals(py, &values)
    }

    #[getter]
    fn trace(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.trace())
    }

    #[getter]
    fn divergence(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        rationals(py, self.0.divergence())
    }

    #[getter]
    fn logarithmic_obstruction(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        rationals(py, self.0.logarithmic_obstruction())
    }

    #[getter]
    fn stress_shift(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        rationals(py, self.0.stress_shift())
    }

    #[getter]
    fn stress_trace(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.stress_trace())
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r#"\begin{{aligned}}\operatorname{{tr}}g_{{(4)}}&={}\\\text{{Stress trace}}&={}\end{{aligned}}"#,
            rational_latex(self.0.trace()),
            rational_latex(self.0.stress_trace())
        ))
    }
}

/// Exact pure-Einstein holographic central charges.
#[pyclass(
    frozen,
    eq,
    name = "EinsteinAnomaly",
    module = "symrs.string.bootstrap"
)]
#[derive(Clone, PartialEq)]
struct EinsteinAnomaly(h::EinsteinAnomaly);

#[pymethods]
impl EinsteinAnomaly {
    /// `None` for either coupling selects the unit value.
    #[new]
    #[pyo3(signature = (ads_radius = None, newton = None))]
    fn new(
        ads_radius: Option<&Bound<'_, PyAny>>,
        newton: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let ads_radius = optional_rational(ads_radius)?;
        let newton = optional_rational(newton)?;
        h::EinsteinAnomaly::new(&ads_radius, &newton)
            .map(Self)
            .map_err(symrs_error)
    }

    /// The 2D Brown–Henneaux central charge `c = 3 l / (2 G_N)`.
    #[getter]
    fn brown_henneaux(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.brown_henneaux())
    }

    /// Shared 4D central charge in units of `pi`: `a/pi = c/pi = l^3 / (8 G_N)`.
    #[getter]
    fn a_equals_c_over_pi(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.a_equals_c_over_pi())
    }

    /// `pi <T^i_i>` in the 2D trace convention.
    fn two_dimensional_trace_times_pi(
        &self,
        py: Python<'_>,
        scalar: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let scalar = rational(scalar)?;
        fraction(py, &self.0.two_dimensional_trace_times_pi(&scalar))
    }

    /// `pi <T^i_i>` for the standard 4D Weyl anomaly with `a = c`.
    fn four_dimensional_trace_times_pi(
        &self,
        py: Python<'_>,
        ricci_square: &Bound<'_, PyAny>,
        scalar: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let ricci_square = rational(ricci_square)?;
        let scalar = rational(scalar)?;
        fraction(
            py,
            &self
                .0
                .four_dimensional_trace_times_pi(&ricci_square, &scalar),
        )
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r#"\begin{{aligned}}c_{{2d}}&={}\\a_{{4d}}/\pi=c_{{4d}}/\pi&={}\end{{aligned}}"#,
            rational_latex(self.0.brown_henneaux()),
            rational_latex(self.0.a_equals_c_over_pi())
        ))
    }
}

#[pyfunction]
fn chiral_series(
    py: Python<'_>,
    beta: &Bound<'_, PyAny>,
    order: usize,
) -> PyResult<Vec<Py<PyAny>>> {
    let beta = rational(beta)?;
    let series = py
        .detach(|| blocks::chiral_series(&beta, order))
        .map_err(symrs_error)?;
    rationals(py, &series)
}

#[pyfunction]
fn casimir_eigenvalue(
    py: Python<'_>,
    dimension: u32,
    delta: &Bound<'_, PyAny>,
    spin: usize,
) -> PyResult<Py<PyAny>> {
    let delta = rational(delta)?;
    let value = py.detach(|| blocks::casimir_eigenvalue(dimension, &delta, spin));
    fraction(py, &value)
}

#[pyfunction]
fn conformal_block_2d(
    py: Python<'_>,
    delta: &Bound<'_, PyAny>,
    spin: usize,
    order: usize,
) -> PyResult<ConformalBlock> {
    let delta = rational(delta)?;
    let block = py
        .detach(|| RadialExpansion::from_dolan_osborn(2, &delta, spin, order))
        .map_err(symrs_error)?;
    Ok(ConformalBlock(block))
}

#[pyfunction]
fn conformal_block_4d(
    py: Python<'_>,
    delta: &Bound<'_, PyAny>,
    spin: usize,
    order: usize,
) -> PyResult<ConformalBlock> {
    let delta = rational(delta)?;
    let block = py
        .detach(|| RadialExpansion::from_dolan_osborn(4, &delta, spin, order))
        .map_err(symrs_error)?;
    Ok(ConformalBlock(block))
}

#[pyfunction]
fn radial_block(
    py: Python<'_>,
    dimension: u32,
    delta: &Bound<'_, PyAny>,
    spin: usize,
    order: usize,
) -> PyResult<ConformalBlock> {
    let delta = rational(delta)?;
    let block = py
        .detach(|| RadialExpansion::from_casimir(dimension, &delta, spin, order))
        .map_err(symrs_error)?;
    Ok(ConformalBlock(block))
}

#[pyfunction]
#[pyo3(signature = (delta, phi, order, parity = "antisymmetric"))]
fn crossing_derivatives_1d(
    py: Python<'_>,
    delta: &Bound<'_, PyAny>,
    phi: &Bound<'_, PyAny>,
    order: usize,
    parity: &str,
) -> PyResult<CrossingTable> {
    let delta = rational(delta)?;
    let phi = rational(phi)?;
    let parity = crossing_parity(parity)?;
    let table = py
        .detach(|| NativeCrossingTable::one_dimensional(&delta, &phi, order, parity))
        .map_err(symrs_error)?;
    Ok(CrossingTable(table))
}

#[pyfunction]
fn certify_1d_gap_bound(py: Python<'_>) -> PyResult<Py<PyAny>> {
    let certificate = py
        .detach(gap::certify_one_dimensional_gap)
        .map_err(symrs_error)?;
    fraction(py, certificate.excluded_gap())
}

#[pyfunction]
fn fefferman_graham_g2(
    py: Python<'_>,
    dimension: usize,
    metric: &Bound<'_, PyAny>,
    ricci: &Bound<'_, PyAny>,
) -> PyResult<Vec<Vec<Py<PyAny>>>> {
    let metric = rational_values(metric)?;
    let ricci = rational_values(ricci)?;
    let values = py
        .detach(move || {
            h::BoundaryCurvature::new(dimension, metric, ricci)
                .and_then(|curvature| curvature.second_order())
        })
        .map_err(symrs_error)?;
    matrix(py, dimension, &values)
}

#[pyfunction]
#[pyo3(signature = (ricci_square, scalar, ads_radius = None, newton = None))]
fn holographic_weyl_anomaly_4d(
    py: Python<'_>,
    ricci_square: &Bound<'_, PyAny>,
    scalar: &Bound<'_, PyAny>,
    ads_radius: Option<&Bound<'_, PyAny>>,
    newton: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let ricci_square = rational(ricci_square)?;
    let scalar = rational(scalar)?;
    let ads_radius = optional_rational(ads_radius)?;
    let newton = optional_rational(newton)?;
    let anomaly = h::EinsteinAnomaly::new(&ads_radius, &newton).map_err(symrs_error)?;
    fraction(
        py,
        &anomaly.four_dimensional_trace_times_pi(&ricci_square, &scalar),
    )
}

fn crossing_parity(parity: &str) -> PyResult<CrossingParity> {
    match parity {
        "antisymmetric" => Ok(CrossingParity::Antisymmetric),
        "symmetric" => Ok(CrossingParity::Symmetric),
        other => Err(PyValueError::new_err(format!(
            "parity must be 'antisymmetric' or 'symmetric', got {other:?}"
        ))),
    }
}

fn optional_rational(value: Option<&Bound<'_, PyAny>>) -> PyResult<BigRational> {
    match value {
        Some(value) => rational(value),
        None => Ok(BigRational::from_integer(1.into())),
    }
}

fn rationals(py: Python<'_>, values: &[BigRational]) -> PyResult<Vec<Py<PyAny>>> {
    values.iter().map(|value| fraction(py, value)).collect()
}

fn rational_values(value: &Bound<'_, PyAny>) -> PyResult<Vec<BigRational>> {
    crate::coerce::items(value)?
        .map(|item| rational(&item?))
        .collect()
}

fn matrix(
    py: Python<'_>,
    dimension: usize,
    values: &[BigRational],
) -> PyResult<Vec<Vec<Py<PyAny>>>> {
    values
        .chunks(dimension)
        .map(|row| rationals(py, row))
        .collect()
}
