//! Rational elliptic curves and certified arithmetic reports.

use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;
use num_traits::{One, Zero};
use pyo3::prelude::*;
use symrs_ant::AntError;
use symrs_ant::elliptic::l_function::{EllipticLFunctionExt, LFunctionLimits};
use symrs_ant::elliptic::mordell_weil::{MordellWeilExt, MordellWeilLimits};
use symrs_ant::elliptic::{
    CurveArithmeticLimits, DescentClass, DescentClassStatus, DescentObstruction, HeightLimits,
    MinimalModel, PointCountLimits, RationalPoint, TorsionLimits, TorsionSubgroup,
    TwoIsogenyDescent, TwoIsogenyDescentLimits, WeierstrassCurve,
};

use super::elliptic_reports::{
    PyAnalyticRankReport, PyBsdReport, PyLFunctionResult, PyMordellWeilBasis,
};
use super::{Point, output_point, polynomial_latex};
use crate::coerce::{StrictRational, fraction, fractions};
use crate::display::html;
use crate::support::PyErrorMapping;

type DescentEntry = (
    BigInt,
    &'static str,
    Option<(u32, u32, BigUint)>,
    Option<(BigUint, BigUint)>,
);

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyEllipticCurveQ>()?;
    module.add_class::<PyTorsionSubgroup>()?;
    module.add_class::<PyMordellWeilResult>()
}

/// The nonsingular rational equation y² + a₁xy + a₃y = x³ + a₂x² + a₄x + a₆.
#[pyclass(name = "EllipticCurveQ", module = "symrs.ant", frozen)]
struct PyEllipticCurveQ(WeierstrassCurve);

#[pymethods]
impl PyEllipticCurveQ {
    #[new]
    fn new(coefficients: Vec<StrictRational>) -> PyResult<Self> {
        let [a1, a2, a3, a4, a6]: [StrictRational; 5] = coefficients.try_into().map_err(|_| {
            PyErrorMapping::into_py_err(AntError::InvalidInput(
                "expected five Weierstrass coefficients",
            ))
        })?;
        WeierstrassCurve::new([a1.0, a2.0, a3.0, a4.0, a6.0])
            .map(Self)
            .map_err(PyErrorMapping::into_py_err)
    }

    #[getter]
    fn coefficients(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.coefficients().iter())
    }

    #[getter]
    fn discriminant(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.invariants().discriminant)
    }

    #[getter]
    fn j_invariant(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.j_invariant())
    }

    fn minimal_model(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| MinimalModel::new(&self.0).map(|model| Self(model.curve().clone())))
            .map_err(PyErrorMapping::into_py_err)
    }

    fn conductor(&self, py: Python<'_>) -> PyResult<BigUint> {
        py.detach(|| MinimalModel::new(&self.0)?.conductor())
            .map_err(PyErrorMapping::into_py_err)
    }

    fn contains(&self, point: Option<(StrictRational, StrictRational)>) -> bool {
        self.0.contains(&input_point(point))
    }

    fn add(
        &self,
        py: Python<'_>,
        left: Option<(StrictRational, StrictRational)>,
        right: Option<(StrictRational, StrictRational)>,
    ) -> PyResult<Point> {
        let point = py
            .detach(|| self.0.add(&input_point(left), &input_point(right)))
            .map_err(PyErrorMapping::into_py_err)?;
        output_point(py, &point)
    }

    fn multiply(
        &self,
        py: Python<'_>,
        point: Option<(StrictRational, StrictRational)>,
        scalar: BigInt,
    ) -> PyResult<Point> {
        let point = py
            .detach(|| {
                self.0.multiply(
                    &input_point(point),
                    &scalar,
                    CurveArithmeticLimits::default(),
                )
            })
            .map_err(PyErrorMapping::into_py_err)?;
        output_point(py, &point)
    }

    fn torsion_subgroup(&self, py: Python<'_>) -> PyResult<PyTorsionSubgroup> {
        py.detach(|| {
            self.0
                .torsion_subgroup(TorsionLimits::default())
                .map(PyTorsionSubgroup)
        })
        .map_err(PyErrorMapping::into_py_err)
    }

    #[pyo3(signature = (point, *, doublings = 8))]
    fn canonical_height(
        &self,
        py: Python<'_>,
        point: Option<(StrictRational, StrictRational)>,
        doublings: u32,
    ) -> PyResult<(f64, f64)> {
        py.detach(|| {
            self.0.canonical_height(
                &input_point(point),
                HeightLimits::default().with_doublings(doublings),
            )
        })
        .map(|report| (report.value, report.truncation_error_bound))
        .map_err(PyErrorMapping::into_py_err)
    }

    fn two_isogeny_descent(&self, py: Python<'_>) -> PyResult<PyMordellWeilResult> {
        py.detach(|| {
            self.0
                .two_isogeny_descent(TwoIsogenyDescentLimits::default())
                .map(PyMordellWeilResult)
        })
        .map_err(PyErrorMapping::into_py_err)
    }

    /// Encloses L(E,s) at a real rational argument (default 1).
    #[pyo3(signature = (s = None, *, working_bits = 56, max_terms = 16_384))]
    fn l_value(
        &self,
        py: Python<'_>,
        s: Option<StrictRational>,
        working_bits: u32,
        max_terms: usize,
    ) -> PyResult<PyLFunctionResult> {
        let s = s.map_or_else(BigRational::one, |s| s.0);
        py.detach(|| self.0.l_value(&s, l_limits(working_bits, max_terms)))
            .map(PyLFunctionResult)
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Encloses the ordinary central derivative, without division by order factorial.
    #[pyo3(signature = (order = 1, *, working_bits = 56, max_terms = 16_384))]
    fn l_derivative_at_one(
        &self,
        py: Python<'_>,
        order: usize,
        working_bits: u32,
        max_terms: usize,
    ) -> PyResult<PyLFunctionResult> {
        let limits = l_limits(working_bits, max_terms).with_max_derivative_order(order);
        py.detach(|| self.0.l_derivative_at_one(order, limits))
            .map(PyLFunctionResult)
            .map_err(PyErrorMapping::into_py_err)
    }

    #[pyo3(signature = (*, working_bits = 56, max_terms = 16_384, max_order = 4))]
    fn analytic_rank(
        &self,
        py: Python<'_>,
        working_bits: u32,
        max_terms: usize,
        max_order: usize,
    ) -> PyResult<PyAnalyticRankReport> {
        let limits = l_limits(working_bits, max_terms).with_max_derivative_order(max_order);
        py.detach(|| self.0.analytic_rank(limits))
            .map(PyAnalyticRankReport)
            .map_err(PyErrorMapping::into_py_err)
    }

    #[pyo3(signature = (generators = None, *, working_bits = 56, max_terms = 16_384, max_order = 4))]
    fn bsd_invariants(
        &self,
        py: Python<'_>,
        generators: Option<Vec<(StrictRational, StrictRational)>>,
        working_bits: u32,
        max_terms: usize,
        max_order: usize,
    ) -> PyResult<PyBsdReport> {
        let limits = l_limits(working_bits, max_terms).with_max_derivative_order(max_order);
        py.detach(|| {
            let points = generators.map(|points| {
                points
                    .into_iter()
                    .map(|p| input_point(Some(p)))
                    .collect::<Vec<_>>()
            });
            self.0.bsd_invariants(points.as_deref(), limits)
        })
        .map(PyBsdReport)
        .map_err(PyErrorMapping::into_py_err)
    }

    #[pyo3(signature = (*, max_height = 32, max_prime_saturation = 13, working_bits = 56))]
    fn mordell_weil_basis(
        &self,
        py: Python<'_>,
        max_height: u32,
        max_prime_saturation: u32,
        working_bits: u32,
    ) -> PyResult<PyMordellWeilBasis> {
        let limits = MordellWeilLimits::default()
            .with_max_height(max_height)
            .with_max_prime_saturation(max_prime_saturation)
            .with_working_bits(working_bits);
        py.detach(|| self.0.mordell_weil_basis(limits))
            .map(PyMordellWeilBasis)
            .map_err(PyErrorMapping::into_py_err)
    }

    fn count_points(&self, py: Python<'_>, prime: u64) -> PyResult<u128> {
        py.detach(|| self.0.count_points(prime, PointCountLimits::default()))
            .map_err(PyErrorMapping::into_py_err)
    }

    fn a_p(&self, py: Python<'_>, prime: u64) -> PyResult<i128> {
        py.detach(|| self.0.frobenius_trace(prime, PointCountLimits::default()))
            .map_err(PyErrorMapping::into_py_err)
    }

    fn _repr_latex_(&self) -> String {
        let [a1, a2, a3, a4, a6] = self.0.coefficients();
        let lhs = if a1.is_zero() && a3.is_zero() {
            "y^2".into()
        } else {
            format!(
                "y^2+({})y",
                polynomial_latex(&[a3.clone(), a1.clone()], "x")
            )
        };
        let rhs = polynomial_latex(
            &[a6.clone(), a4.clone(), a2.clone(), BigRational::one()],
            "x",
        );
        format!("${lhs}={rhs}$")
    }
}

/// The finite group of rational torsion points.
#[pyclass(name = "TorsionSubgroup", module = "symrs.ant", frozen)]
struct PyTorsionSubgroup(TorsionSubgroup);

#[pymethods]
impl PyTorsionSubgroup {
    #[getter]
    fn points(&self, py: Python<'_>) -> PyResult<Vec<Point>> {
        self.0
            .points()
            .iter()
            .map(|p| output_point(py, p))
            .collect()
    }

    #[getter]
    fn invariant_factors(&self) -> Vec<usize> {
        self.0.invariant_factors().to_vec()
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Rational torsion subgroup",
            "Exact",
            &[
                ("Order", self.0.points().len().to_string()),
                (
                    "Invariant factors",
                    format!("{:?}", self.0.invariant_factors()),
                ),
            ],
        )
    }
}

/// Certified rank bounds and witnesses or local obstructions from two-isogeny descent.
#[pyclass(name = "MordellWeilResult", module = "symrs.ant", frozen)]
struct PyMordellWeilResult(TwoIsogenyDescent);

#[pymethods]
impl PyMordellWeilResult {
    #[getter]
    fn rank_bounds(&self) -> (u32, u32) {
        (self.0.rank_lower_bound(), self.0.rank_upper_bound())
    }

    #[getter]
    fn exact_rank(&self) -> Option<u32> {
        self.0.exact_rank()
    }

    #[getter]
    fn curve_classes(&self) -> Vec<DescentEntry> {
        descent_entries(self.0.curve_classes())
    }

    #[getter]
    fn isogenous_classes(&self) -> Vec<DescentEntry> {
        descent_entries(self.0.isogenous_classes())
    }

    fn _repr_html_(&self) -> String {
        let (lower, upper) = self.rank_bounds();
        html::card(
            "Mordell–Weil rank",
            "Two-isogeny descent",
            &[
                ("Lower bound", lower.to_string()),
                ("Upper bound", upper.to_string()),
                (
                    "Candidate classes",
                    format!(
                        "{} + {}",
                        self.0.curve_classes().len(),
                        self.0.isogenous_classes().len()
                    ),
                ),
            ],
        )
    }
}

fn l_limits(working_bits: u32, max_terms: usize) -> LFunctionLimits {
    LFunctionLimits::default()
        .with_working_bits(working_bits)
        .with_max_terms(max_terms)
}

fn input_point(point: Option<(StrictRational, StrictRational)>) -> RationalPoint {
    match point {
        Some((x, y)) => RationalPoint::Affine { x: x.0, y: y.0 },
        None => RationalPoint::Infinity,
    }
}

fn descent_entries(classes: &[DescentClass]) -> Vec<DescentEntry> {
    classes
        .iter()
        .map(|entry| {
            let (status, witness, obstruction) = match &entry.status {
                DescentClassStatus::Witness { u, v, w } => {
                    ("witness", Some((*u, *v, w.clone())), None)
                }
                DescentClassStatus::Generated => ("generated", None, None),
                DescentClassStatus::Obstructed(DescentObstruction::Real) => {
                    ("real_obstruction", None, None)
                }
                DescentClassStatus::Obstructed(DescentObstruction::PrimePower {
                    prime,
                    modulus,
                }) => (
                    "local_obstruction",
                    None,
                    Some((prime.clone(), modulus.clone())),
                ),
                DescentClassStatus::Unresolved => ("unresolved", None, None),
            };
            (entry.square_class.clone(), status, witness, obstruction)
        })
        .collect()
}
