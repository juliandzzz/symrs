//! Rational elliptic curves and certified arithmetic reports.

use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use pyo3::prelude::*;
use symrs_algebra::ntheory::factor_int;
use symrs_ant::AntError;
use symrs_ant::elliptic::{
    CurveArithmeticLimits, DescentClass, DescentClassStatus, DescentObstruction, HeightLimits,
    MinimalModel, PointCountLimits, RationalPoint, TorsionLimits, TorsionSubgroup,
    TwoIsogenyDescent, TwoIsogenyDescentLimits, WeierstrassCurve,
};

use super::{Rational, ant_error, polynomial_latex};
use crate::coerce::fraction;
use crate::display::html;

type Point = Option<(Py<PyAny>, Py<PyAny>)>;
type DescentEntry = (
    BigInt,
    &'static str,
    Option<(u32, u32, BigUint)>,
    Option<(u64, u32)>,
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
    fn new(coefficients: Vec<Rational>) -> PyResult<Self> {
        let [a1, a2, a3, a4, a6]: [Rational; 5] = coefficients.try_into().map_err(|_| {
            ant_error(AntError::InvalidInput(
                "expected five Weierstrass coefficients",
            ))
        })?;
        WeierstrassCurve::new([a1.0, a2.0, a3.0, a4.0, a6.0])
            .map(Self)
            .map_err(ant_error)
    }

    #[getter]
    fn coefficients(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        self.0
            .coefficients()
            .iter()
            .map(|value| fraction(py, value))
            .collect()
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
            .map_err(ant_error)
    }

    fn conductor(&self, py: Python<'_>) -> PyResult<BigUint> {
        py.detach(|| {
            let model = MinimalModel::new(&self.0)?;
            let curve = model.curve();
            let discriminant = curve.invariants().discriminant.numer().magnitude();
            if discriminant.bits() > 64 {
                return Err(AntError::ResourceLimit(
                    "conductor requires a word-sized minimal discriminant",
                ));
            }
            factor_int(discriminant)
                .into_keys()
                .try_fold(BigUint::one(), |n, prime| {
                    let p = prime
                        .to_u64()
                        .expect("factors of a word-sized integer fit a word");
                    let power = u32::try_from(curve.tate_reduction(p)?.conductor_exponent)
                        .expect("bounded by discriminant valuation");
                    Ok(n * prime.pow(power))
                })
        })
        .map_err(ant_error)
    }

    fn contains(&self, point: Option<(Rational, Rational)>) -> bool {
        self.0.contains(&input_point(point))
    }

    fn add(
        &self,
        py: Python<'_>,
        left: Option<(Rational, Rational)>,
        right: Option<(Rational, Rational)>,
    ) -> PyResult<Point> {
        let point = py
            .detach(|| self.0.add(&input_point(left), &input_point(right)))
            .map_err(ant_error)?;
        output_point(py, &point)
    }

    fn multiply(
        &self,
        py: Python<'_>,
        point: Option<(Rational, Rational)>,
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
            .map_err(ant_error)?;
        output_point(py, &point)
    }

    fn torsion_subgroup(&self, py: Python<'_>) -> PyResult<PyTorsionSubgroup> {
        py.detach(|| {
            self.0
                .torsion_subgroup(TorsionLimits::default())
                .map(PyTorsionSubgroup)
        })
        .map_err(ant_error)
    }

    #[pyo3(signature = (point, *, doublings = 8))]
    fn canonical_height(
        &self,
        py: Python<'_>,
        point: Option<(Rational, Rational)>,
        doublings: u32,
    ) -> PyResult<(f64, f64)> {
        py.detach(|| {
            self.0.canonical_height(
                &input_point(point),
                HeightLimits::default().with_doublings(doublings),
            )
        })
        .map(|report| (report.value, report.truncation_error_bound))
        .map_err(ant_error)
    }

    fn two_isogeny_descent(&self, py: Python<'_>) -> PyResult<PyMordellWeilResult> {
        py.detach(|| {
            self.0
                .two_isogeny_descent(TwoIsogenyDescentLimits::default())
                .map(PyMordellWeilResult)
        })
        .map_err(ant_error)
    }

    fn count_points(&self, py: Python<'_>, prime: u64) -> PyResult<u128> {
        py.detach(|| self.0.count_points(prime, PointCountLimits::default()))
            .map_err(ant_error)
    }

    fn a_p(&self, py: Python<'_>, prime: u64) -> PyResult<i128> {
        py.detach(|| self.0.frobenius_trace(prime, PointCountLimits::default()))
            .map_err(ant_error)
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

fn input_point(point: Option<(Rational, Rational)>) -> RationalPoint {
    match point {
        Some((x, y)) => RationalPoint::Affine { x: x.0, y: y.0 },
        None => RationalPoint::Infinity,
    }
}

fn output_point(py: Python<'_>, point: &RationalPoint) -> PyResult<Point> {
    match point {
        RationalPoint::Affine { x, y } => Ok(Some((fraction(py, x)?, fraction(py, y)?))),
        RationalPoint::Infinity => Ok(None),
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
                }) => ("local_obstruction", None, Some((*prime, *modulus))),
                DescentClassStatus::Unresolved => ("unresolved", None, None),
            };
            (entry.square_class.clone(), status, witness, obstruction)
        })
        .collect()
}
