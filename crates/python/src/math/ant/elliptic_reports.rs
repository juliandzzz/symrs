//! Python reports for certified elliptic L-function and Mordell–Weil computations.

use num_bigint::BigUint;
use num_rational::BigRational;
use num_traits::ToPrimitive;
use pyo3::prelude::*;
use symrs_algebra::high_precision::HighPrecisionReal;
use symrs_ant::elliptic::l_function::{AnalyticRankReport, BsdReport, LFunctionResult};
use symrs_ant::elliptic::mordell_weil::MordellWeilBasis;

use super::{AffinePoint, output_affine_point, rational_latex};
use crate::coerce::fraction;
use crate::display::html;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyLFunctionResult>()?;
    module.add_class::<PyAnalyticRankReport>()?;
    module.add_class::<PyBsdReport>()?;
    module.add_class::<PyMordellWeilBasis>()
}

#[pyclass(name = "LFunctionResult", module = "symrs.ant", frozen)]
pub(super) struct PyLFunctionResult(pub(super) LFunctionResult);

#[pymethods]
impl PyLFunctionResult {
    #[getter]
    fn value(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.value.to_rational())
    }

    #[getter]
    fn error_bound(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.error_bound)
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Elliptic L-function",
            "Certified enclosure",
            &[
                ("Value", real_display(&self.0.value)),
                ("Absolute error ≤", rational_display(&self.0.error_bound)),
            ],
        )
    }

    fn _repr_latex_(&self) -> String {
        format!(
            r"${}\;\pm\;{}$",
            rational_latex(&self.0.value.to_rational()),
            rational_latex(&self.0.error_bound)
        )
    }
}

#[pyclass(name = "AnalyticRankReport", module = "symrs.ant", frozen)]
pub(super) struct PyAnalyticRankReport(pub(super) AnalyticRankReport);

#[pymethods]
impl PyAnalyticRankReport {
    #[getter]
    fn rank(&self) -> Option<usize> {
        self.0.rank
    }

    #[getter]
    fn estimated_rank(&self) -> Option<usize> {
        self.0.estimated_rank
    }

    #[getter]
    fn root_number(&self) -> i8 {
        self.0.root_number
    }

    #[getter]
    fn derivatives(&self) -> Vec<PyLFunctionResult> {
        self.0
            .derivatives
            .iter()
            .cloned()
            .map(PyLFunctionResult)
            .collect()
    }

    fn _repr_html_(&self) -> String {
        let title = html::card(
            "Analytic rank",
            "Central Taylor expansion",
            &[
                ("Rank", rank_display(self.0.rank)),
                ("Root number", self.0.root_number.to_string()),
            ],
        );
        let rows: Vec<_> = self
            .0
            .derivatives
            .iter()
            .enumerate()
            .map(|(i, r)| {
                vec![
                    i.to_string(),
                    real_display(&r.value),
                    rational_display(&r.error_bound),
                ]
            })
            .collect();
        title
            + &html::details(
                "Derivative enclosures",
                &html::table(&["Order", "Value", "Absolute error ≤"], &rows),
            )
    }

    fn _repr_latex_(&self) -> String {
        format!(
            r"$r_{{\rm an}}={},\quad w_E={}$",
            self.0.rank.map_or_else(|| "?".into(), |r| r.to_string()),
            self.0.root_number
        )
    }
}

#[pyclass(name = "BsdReport", module = "symrs.ant", frozen)]
pub(super) struct PyBsdReport(pub(super) BsdReport);

#[pymethods]
impl PyBsdReport {
    #[getter]
    fn real_period(&self) -> PyLFunctionResult {
        PyLFunctionResult(self.0.real_period.clone())
    }

    #[getter]
    fn tamagawa_product(&self) -> BigUint {
        self.0.tamagawa_product.clone()
    }

    #[getter]
    fn torsion_order(&self) -> usize {
        self.0.torsion_order
    }

    #[getter]
    fn analytic_rank(&self) -> PyAnalyticRankReport {
        PyAnalyticRankReport(self.0.analytic_rank.clone())
    }

    #[getter]
    fn leading_coefficient(&self) -> Option<PyLFunctionResult> {
        self.0.leading_coefficient.clone().map(PyLFunctionResult)
    }

    #[getter]
    fn regulator(&self) -> Option<PyLFunctionResult> {
        self.0.regulator.clone().map(PyLFunctionResult)
    }

    #[getter]
    fn predicted_sha(&self) -> Option<PyLFunctionResult> {
        self.0.predicted_sha.clone().map(PyLFunctionResult)
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Birch and Swinnerton-Dyer",
            "Conditional numerical comparison",
            &[
                ("Analytic rank", rank_display(self.0.analytic_rank.rank)),
                ("Real period", real_display(&self.0.real_period.value)),
                ("Tamagawa product", self.0.tamagawa_product.to_string()),
                ("Torsion order", self.0.torsion_order.to_string()),
                (
                    "Predicted |Sha|",
                    self.0
                        .predicted_sha
                        .as_ref()
                        .map_or_else(|| "not computed".into(), |r| real_display(&r.value)),
                ),
            ],
        )
    }

    fn _repr_latex_(&self) -> String {
        format!(
            r"$\Omega_E\approx {},\quad \prod_p c_p = {},\quad |E(\mathbf Q)_{{\rm tors}}|={}$",
            real_display(&self.0.real_period.value),
            self.0.tamagawa_product,
            self.0.torsion_order
        )
    }
}

#[pyclass(name = "MordellWeilBasis", module = "symrs.ant", frozen)]
pub(super) struct PyMordellWeilBasis(pub(super) MordellWeilBasis);

#[pymethods]
impl PyMordellWeilBasis {
    #[getter]
    fn torsion_generators(&self, py: Python<'_>) -> PyResult<Vec<AffinePoint>> {
        self.0
            .torsion_generators
            .iter()
            .map(|p| output_affine_point(py, p))
            .collect()
    }

    #[getter]
    fn free_generators(&self, py: Python<'_>) -> PyResult<Vec<AffinePoint>> {
        self.0
            .free_generators
            .iter()
            .map(|p| output_affine_point(py, p))
            .collect()
    }

    #[getter]
    fn regulator(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.regulator.to_rational())
    }

    #[getter]
    fn regulator_error_bound(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.regulator_error_bound)
    }

    #[getter]
    fn rank_lower_bound(&self) -> u32 {
        self.0.rank_lower_bound
    }

    #[getter]
    fn rank_upper_bound(&self) -> Option<u32> {
        self.0.rank_upper_bound
    }

    #[getter]
    fn is_rank_certified(&self) -> bool {
        self.0.is_rank_certified()
    }

    #[getter]
    fn saturation_index_bound(&self) -> Option<u32> {
        self.0.saturation_index_bound
    }

    #[getter]
    fn is_saturated(&self) -> bool {
        self.0.is_saturated()
    }

    #[getter]
    fn saturation_primes_checked(&self) -> Vec<u32> {
        self.0.saturation_primes_checked.clone()
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Mordell–Weil subgroup",
            if self.0.is_rank_certified() {
                "Certified rank"
            } else {
                "Rank bounds"
            },
            &[
                ("Lower bound", self.0.rank_lower_bound.to_string()),
                (
                    "Upper bound",
                    self.0
                        .rank_upper_bound
                        .map_or_else(|| "unknown".into(), |r| r.to_string()),
                ),
                ("Regulator", real_display(&self.0.regulator)),
                (
                    "Primes certified saturated",
                    format!("{:?}", self.0.saturation_primes_checked),
                ),
            ],
        )
    }

    fn _repr_latex_(&self) -> String {
        let hi = self
            .0
            .rank_upper_bound
            .map_or_else(String::new, |r| format!(r"\le {r}"));
        format!(
            r"${}\le \operatorname{{rank}} E(\mathbf Q){}$, $R\approx {}$",
            self.0.rank_lower_bound,
            hi,
            real_display(&self.0.regulator)
        )
    }
}

fn real_display(x: &HighPrecisionReal) -> String {
    x.to_f64()
        .map_or_else(|| x.to_string(), |v| format!("{v:.12}"))
}

fn rational_display(x: &BigRational) -> String {
    x.to_f64()
        .map_or_else(|| x.to_string(), |v| format!("{v:.3e}"))
}

fn rank_display(rank: Option<usize>) -> String {
    rank.map_or_else(|| "unresolved".into(), |r| r.to_string())
}
