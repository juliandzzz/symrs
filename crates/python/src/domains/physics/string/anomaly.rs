//! Exact Green–Schwarz anomaly polynomials and certificates.

use std::num::NonZeroU32;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use symrs_string::anomaly as a;

use crate::coerce::{fraction, rational};
use crate::core::latex::{bmatrix, inline_math, rational_latex};
use crate::display::html::card;
use crate::support::symrs_error;

type Term<'py> = (Bound<'py, PyTuple>, Py<PyAny>);

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<GaugeFactor>()?;
    module.add_class::<Invariant>()?;
    module.add_class::<CharacteristicPolynomial>()?;
    module.add_class::<Hypermultiplet>()?;
    module.add_class::<GreenSchwarz10d>()?;
    module.add_class::<TypeIibAnomaly>()?;
    module.add_class::<GreenSchwarz6d>()?;
    module.add_function(wrap_pyfunction!(a_hat, module)?)?;
    module.add_function(wrap_pyfunction!(l_genus, module)?)?;
    module.add_function(wrap_pyfunction!(curvature_trace, module)?)?;
    module.add_function(wrap_pyfunction!(ch, module)?)?;
    module.add_function(wrap_pyfunction!(anomaly_polynomial_10d, module)?)?;
    module.add_function(wrap_pyfunction!(certify_green_schwarz_10d, module)?)?;
    module.add_function(wrap_pyfunction!(type_iib_anomaly, module)?)?;
    module.add_function(wrap_pyfunction!(type_iib_anomaly_vanishes, module)?)?;
    module.add_function(wrap_pyfunction!(anomaly_polynomial_6d, module)?)?;
    module.add_function(wrap_pyfunction!(gravitational_count_defect_6d, module)?)?;
    module.add_function(wrap_pyfunction!(certify_green_schwarz_6d, module)?)
}

/// A compact gauge Lie algebra factor, not a choice of global gauge group.
#[pyclass(frozen, eq, name = "GaugeFactor", module = "symrs.string.anomaly")]
#[derive(Clone, PartialEq)]
struct GaugeFactor(a::GaugeFactor);

#[pymethods]
impl GaugeFactor {
    /// Orthogonal factor `SO(n)` with the vector of dimension `n >= 3`.
    #[staticmethod]
    fn so(n: u32) -> Self {
        Self(a::GaugeFactor::So(n))
    }

    /// Special unitary factor `SU(n)` with the fundamental of dimension `n >= 2`.
    #[staticmethod]
    fn su(n: u32) -> Self {
        Self(a::GaugeFactor::Su(n))
    }

    /// Symplectic factor `Sp(rank)` with the fundamental of dimension `2 * rank`.
    #[staticmethod]
    fn sp(rank: u32) -> Self {
        Self(a::GaugeFactor::Sp(rank))
    }

    #[staticmethod]
    fn e6() -> Self {
        Self(a::GaugeFactor::E6)
    }

    #[staticmethod]
    fn e7() -> Self {
        Self(a::GaugeFactor::E7)
    }

    #[staticmethod]
    fn e8() -> Self {
        Self(a::GaugeFactor::E8)
    }

    /// Abelian factor; its curvature is the unit-charge two-form.
    #[staticmethod]
    fn u1() -> Self {
        Self(a::GaugeFactor::U1)
    }

    fn __repr__(&self) -> String {
        match self.0 {
            a::GaugeFactor::So(n) => format!("GaugeFactor.so({n})"),
            a::GaugeFactor::Su(n) => format!("GaugeFactor.su({n})"),
            a::GaugeFactor::Sp(rank) => format!("GaugeFactor.sp({rank})"),
            a::GaugeFactor::E6 => "GaugeFactor.e6()".to_owned(),
            a::GaugeFactor::E7 => "GaugeFactor.e7()".to_owned(),
            a::GaugeFactor::E8 => "GaugeFactor.e8()".to_owned(),
            a::GaugeFactor::U1 => "GaugeFactor.u1()".to_owned(),
        }
    }

    fn _repr_latex_(&self) -> String {
        let body = match self.0 {
            a::GaugeFactor::So(n) => format!(r"\mathrm{{SO}}({n})"),
            a::GaugeFactor::Su(n) => format!(r"\mathrm{{SU}}({n})"),
            a::GaugeFactor::Sp(rank) => format!(r"\mathrm{{Sp}}({rank})"),
            a::GaugeFactor::E6 => "E_6".to_owned(),
            a::GaugeFactor::E7 => "E_7".to_owned(),
            a::GaugeFactor::E8 => "E_8".to_owned(),
            a::GaugeFactor::U1 => r"\mathrm{U}(1)".to_owned(),
        };
        inline_math(&body)
    }
}

/// A formal generator of the anomaly polynomial ring.
#[pyclass(frozen, eq, name = "Invariant", module = "symrs.string.anomaly")]
#[derive(Clone, Copy, PartialEq)]
struct Invariant(a::Invariant);

#[pymethods]
impl Invariant {
    /// First Pontryagin generator, of form degree four.
    #[staticmethod]
    fn p1() -> Self {
        Self(a::Invariant::P1)
    }

    /// Second Pontryagin generator, of form degree eight.
    #[staticmethod]
    fn p2() -> Self {
        Self(a::Invariant::P2)
    }

    /// Third Pontryagin generator, of form degree twelve.
    #[staticmethod]
    fn p3() -> Self {
        Self(a::Invariant::P3)
    }

    /// Reference trace `Tr F^power` of the zero-based gauge factor.
    #[staticmethod]
    fn gauge_trace(factor: usize, power: u8) -> PyResult<Self> {
        Ok(Self(a::Invariant::GaugeTrace {
            factor,
            power: trace_power(power)?,
        }))
    }

    /// Oriented Euler generator of an `SO(2 * rank)` factor.
    #[staticmethod]
    fn gauge_euler(factor: usize, rank: u8) -> PyResult<Self> {
        let rank = match rank {
            2 => a::EulerRank::Two,
            3 => a::EulerRank::Three,
            4 => a::EulerRank::Four,
            _ => {
                return Err(PyValueError::new_err("gauge_euler rank must be 2, 3, or 4"));
            }
        };
        Ok(Self(a::Invariant::GaugeEuler { factor, rank }))
    }

    /// Form degree of the generator.
    #[getter]
    fn degree(&self) -> u8 {
        self.0.degree()
    }

    fn __repr__(&self) -> String {
        match self.0 {
            a::Invariant::P1 => "Invariant.p1()".to_owned(),
            a::Invariant::P2 => "Invariant.p2()".to_owned(),
            a::Invariant::P3 => "Invariant.p3()".to_owned(),
            a::Invariant::GaugeTrace { factor, power } => {
                format!("Invariant.gauge_trace({factor}, {})", power as u8)
            }
            a::Invariant::GaugeEuler { factor, rank } => {
                format!("Invariant.gauge_euler({factor}, {})", rank as u8)
            }
        }
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&invariant_latex(self.0))
    }
}

/// Sparse polynomial over the rationals in the anomaly generators.
#[pyclass(
    frozen,
    eq,
    name = "CharacteristicPolynomial",
    module = "symrs.string.anomaly"
)]
#[derive(Clone, PartialEq)]
struct CharacteristicPolynomial(a::CharacteristicPolynomial);

#[pymethods]
impl CharacteristicPolynomial {
    /// The zero polynomial.
    #[new]
    fn new() -> Self {
        Self(a::CharacteristicPolynomial::default())
    }

    /// A constant polynomial.
    #[staticmethod]
    fn constant(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(a::CharacteristicPolynomial::constant(rational(
            value,
        )?)))
    }

    /// The polynomial given by a single generator.
    #[staticmethod]
    fn invariant(invariant: PyRef<'_, Invariant>) -> Self {
        Self(a::CharacteristicPolynomial::invariant(invariant.0))
    }

    #[getter]
    fn is_zero(&self) -> bool {
        self.0.is_zero()
    }

    /// Nonzero `(monomial, coefficient)` pairs in canonical monomial order.
    #[getter]
    fn terms<'py>(&self, py: Python<'py>) -> PyResult<Vec<Term<'py>>> {
        self.0
            .terms()
            .map(|(monomial, coefficient)| {
                let generators = monomial
                    .iter()
                    .map(|invariant| Py::new(py, Invariant(*invariant)))
                    .collect::<PyResult<Vec<_>>>()?;
                Ok((PyTuple::new(py, generators)?, fraction(py, coefficient)?))
            })
            .collect()
    }

    /// Exact coefficient of a monomial, independent of generator order.
    fn coefficient(
        &self,
        py: Python<'_>,
        monomial: Vec<PyRef<'_, Invariant>>,
    ) -> PyResult<Py<PyAny>> {
        let monomial: Vec<_> = monomial.iter().map(|invariant| invariant.0).collect();
        fraction(py, &self.0.coefficient(&monomial))
    }

    /// The homogeneous component of the requested form degree.
    fn homogeneous_part(&self, degree: u8) -> Self {
        Self(self.0.homogeneous_part(degree))
    }

    /// Multiply every coefficient by an exact scalar.
    fn scale(&self, value: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(self.0.scale(&rational(value)?)))
    }

    fn __add__(&self, other: &CharacteristicPolynomial) -> Self {
        Self(&self.0 + &other.0)
    }

    fn __sub__(&self, other: &CharacteristicPolynomial) -> Self {
        Self(&self.0 - &other.0)
    }

    fn __mul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(polynomial) = other.extract::<PyRef<'_, Self>>() {
            return Ok(Self(&self.0 * &polynomial.0));
        }
        Ok(Self(self.0.scale(&rational(other)?)))
    }

    fn __repr__(&self) -> String {
        format!("CharacteristicPolynomial({} terms)", self.0.terms().count())
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&anomaly_poly_latex(&self.0))
    }
}

/// Hypermultiplets in one representation of the full gauge algebra.
#[pyclass(frozen, eq, name = "Hypermultiplet", module = "symrs.string.anomaly")]
#[derive(Clone, PartialEq)]
struct Hypermultiplet {
    inner: a::Hypermultiplet,
    dimension: u32,
    half_hypers: u32,
    trace2: a::CharacteristicPolynomial,
    trace4: a::CharacteristicPolynomial,
}

#[pymethods]
impl Hypermultiplet {
    /// `trace2` and `trace4` are traces over the entire representation.
    #[new]
    fn new(
        dimension: u32,
        half_hypers: u32,
        trace2: PyRef<'_, CharacteristicPolynomial>,
        trace4: PyRef<'_, CharacteristicPolynomial>,
    ) -> PyResult<Self> {
        let dimension = NonZeroU32::new(dimension)
            .ok_or_else(|| PyValueError::new_err("dimension must be positive"))?;
        let half_hypers = NonZeroU32::new(half_hypers)
            .ok_or_else(|| PyValueError::new_err("half_hypers must be positive"))?;
        let inner =
            a::Hypermultiplet::new(dimension, half_hypers, trace2.0.clone(), trace4.0.clone())
                .map_err(symrs_error)?;
        Ok(Self {
            inner,
            dimension: dimension.get(),
            half_hypers: half_hypers.get(),
            trace2: trace2.0.clone(),
            trace4: trace4.0.clone(),
        })
    }

    #[getter]
    fn dimension(&self) -> u32 {
        self.dimension
    }

    #[getter]
    fn half_hypers(&self) -> u32 {
        self.half_hypers
    }

    #[getter]
    fn trace2(&self) -> CharacteristicPolynomial {
        CharacteristicPolynomial(self.trace2.clone())
    }

    #[getter]
    fn trace4(&self) -> CharacteristicPolynomial {
        CharacteristicPolynomial(self.trace4.clone())
    }

    fn _repr_html_(&self) -> String {
        card(
            "Six-dimensional hypermultiplet",
            "Matter contribution to the local anomaly",
            &[
                ("Representation dimension", self.dimension.to_string()),
                ("Half-hypermultiplets", self.half_hypers.to_string()),
                (
                    "Quadratic trace",
                    inline_math(&anomaly_poly_latex(&self.trace2)),
                ),
                (
                    "Quartic trace",
                    inline_math(&anomaly_poly_latex(&self.trace4)),
                ),
            ],
        )
    }
}

/// Certificate of a local ten-dimensional Green–Schwarz factorization.
#[pyclass(frozen, eq, name = "GreenSchwarz10d", module = "symrs.string.anomaly")]
#[derive(Clone, PartialEq)]
struct GreenSchwarz10d(a::GreenSchwarz10d);

#[pymethods]
impl GreenSchwarz10d {
    #[getter]
    fn x4(&self) -> CharacteristicPolynomial {
        CharacteristicPolynomial(self.0.x4().clone())
    }

    #[getter]
    fn x8(&self) -> CharacteristicPolynomial {
        CharacteristicPolynomial(self.0.x8().clone())
    }

    fn _repr_html_(&self) -> String {
        card(
            "Ten-dimensional Green–Schwarz factorization",
            "Verified local polynomial identity; not a global anomaly check",
            &[
                ("Identity", inline_math(r"I_{12}=X_4 X_8")),
                (
                    "Degree-four factor",
                    inline_math(&anomaly_poly_latex(self.0.x4())),
                ),
                (
                    "Degree-eight factor",
                    inline_math(&anomaly_poly_latex(self.0.x8())),
                ),
            ],
        )
    }
}

/// Individual form-degree-twelve indices in type IIB.
#[pyclass(frozen, eq, name = "TypeIibAnomaly", module = "symrs.string.anomaly")]
#[derive(Clone, PartialEq)]
struct TypeIibAnomaly(a::TypeIibAnomaly);

#[pymethods]
impl TypeIibAnomaly {
    #[getter]
    fn gravitini(&self) -> CharacteristicPolynomial {
        CharacteristicPolynomial(self.0.gravitini.clone())
    }

    #[getter]
    fn dilatini(&self) -> CharacteristicPolynomial {
        CharacteristicPolynomial(self.0.dilatini.clone())
    }

    #[getter]
    fn self_dual(&self) -> CharacteristicPolynomial {
        CharacteristicPolynomial(self.0.self_dual.clone())
    }

    #[getter]
    fn total(&self) -> CharacteristicPolynomial {
        CharacteristicPolynomial(self.0.total())
    }

    fn _repr_html_(&self) -> String {
        card(
            "Type IIB local gravitational anomaly",
            "Form-degree-twelve indices with chiral signs",
            &[
                (
                    "Gravitini",
                    inline_math(&anomaly_poly_latex(&self.0.gravitini)),
                ),
                (
                    "Dilatini",
                    inline_math(&anomaly_poly_latex(&self.0.dilatini)),
                ),
                (
                    "Self-dual field",
                    inline_math(&anomaly_poly_latex(&self.0.self_dual)),
                ),
                ("Total", inline_math(&anomaly_poly_latex(&self.0.total()))),
            ],
        )
    }
}

/// Verified local six-dimensional Green–Schwarz tensor factorization.
#[pyclass(frozen, eq, name = "GreenSchwarz6d", module = "symrs.string.anomaly")]
#[derive(Clone, PartialEq)]
struct GreenSchwarz6d(a::GreenSchwarz6d);

#[pymethods]
impl GreenSchwarz6d {
    #[getter]
    fn four_forms(&self) -> Vec<CharacteristicPolynomial> {
        self.0
            .four_forms()
            .iter()
            .cloned()
            .map(CharacteristicPolynomial)
            .collect()
    }

    #[getter]
    fn pairing(&self, py: Python<'_>) -> PyResult<Vec<Vec<Py<PyAny>>>> {
        rational_matrix(py, self.0.pairing())
    }

    fn _repr_html_(&self) -> String {
        card(
            "Six-dimensional Green–Schwarz factorization",
            "Verified local polynomial identity; not a global anomaly check",
            &[
                (
                    "Identity",
                    inline_math(r"I_8=\frac{1}{2}\Omega_{ij}X_4^iX_4^j"),
                ),
                ("Four-form factors", self.0.four_forms().len().to_string()),
                (
                    "Pairing Ω",
                    inline_math(&bmatrix(
                        self.0
                            .pairing()
                            .iter()
                            .map(|row| row.iter().map(rational_latex)),
                    )),
                ),
            ],
        )
    }
}

#[pyfunction]
fn a_hat() -> CharacteristicPolynomial {
    CharacteristicPolynomial(a::a_hat())
}

#[pyfunction]
fn l_genus() -> CharacteristicPolynomial {
    CharacteristicPolynomial(a::l_genus())
}

#[pyfunction]
fn curvature_trace(power: u8) -> PyResult<CharacteristicPolynomial> {
    Ok(CharacteristicPolynomial(a::curvature_trace(trace_power(
        power,
    )?)))
}

#[pyfunction]
fn ch(
    py: Python<'_>,
    dimension: BigInt,
    traces: Vec<PyRef<'_, CharacteristicPolynomial>>,
) -> PyResult<CharacteristicPolynomial> {
    let traces: Vec<_> = traces.iter().map(|trace| trace.0.clone()).collect();
    let polynomial = py
        .detach(|| a::ch(&dimension, &traces))
        .map_err(symrs_error)?;
    Ok(CharacteristicPolynomial(polynomial))
}

#[pyfunction]
fn anomaly_polynomial_10d(
    py: Python<'_>,
    factors: Vec<PyRef<'_, GaugeFactor>>,
) -> PyResult<CharacteristicPolynomial> {
    let gauge = gauge_algebra(&factors)?;
    Ok(CharacteristicPolynomial(
        py.detach(|| a::anomaly_polynomial_10d(&gauge)),
    ))
}

#[pyfunction]
fn certify_green_schwarz_10d(
    py: Python<'_>,
    factors: Vec<PyRef<'_, GaugeFactor>>,
) -> PyResult<GreenSchwarz10d> {
    let gauge = gauge_algebra(&factors)?;
    let certificate = py
        .detach(|| a::certify_green_schwarz_10d(&gauge))
        .map_err(symrs_error)?;
    Ok(GreenSchwarz10d(certificate))
}

#[pyfunction]
fn type_iib_anomaly(py: Python<'_>) -> TypeIibAnomaly {
    TypeIibAnomaly(py.detach(a::type_iib_anomaly))
}

#[pyfunction]
fn type_iib_anomaly_vanishes(py: Python<'_>) -> bool {
    py.detach(|| a::type_iib_anomaly().total().is_zero())
}

#[pyfunction]
fn anomaly_polynomial_6d(
    py: Python<'_>,
    factors: Vec<PyRef<'_, GaugeFactor>>,
    tensors: u32,
    hypers: Vec<PyRef<'_, Hypermultiplet>>,
) -> PyResult<CharacteristicPolynomial> {
    let gauge = gauge_algebra(&factors)?;
    let hypers = native_hypers(&hypers);
    let polynomial = py
        .detach(|| a::anomaly_polynomial_6d(&gauge, tensors, &hypers))
        .map_err(symrs_error)?;
    Ok(CharacteristicPolynomial(polynomial))
}

#[pyfunction]
fn gravitational_count_defect_6d(
    py: Python<'_>,
    factors: Vec<PyRef<'_, GaugeFactor>>,
    tensors: u32,
    hypers: Vec<PyRef<'_, Hypermultiplet>>,
) -> PyResult<Py<PyAny>> {
    let gauge = gauge_algebra(&factors)?;
    let hypers = native_hypers(&hypers);
    let defect = py.detach(|| a::gravitational_count_defect_6d(&gauge, tensors, &hypers));
    fraction(py, &defect)
}

#[pyfunction]
fn certify_green_schwarz_6d(
    py: Python<'_>,
    factors: Vec<PyRef<'_, GaugeFactor>>,
    tensors: u32,
    hypers: Vec<PyRef<'_, Hypermultiplet>>,
    four_forms: Vec<PyRef<'_, CharacteristicPolynomial>>,
    pairing: &Bound<'_, PyAny>,
) -> PyResult<GreenSchwarz6d> {
    let gauge = gauge_algebra(&factors)?;
    let hypers = native_hypers(&hypers);
    let four_forms: Vec<_> = four_forms.iter().map(|form| form.0.clone()).collect();
    let pairing = rational_rows(pairing)?;
    let certificate = py
        .detach(|| a::certify_green_schwarz_6d(&gauge, tensors, &hypers, &four_forms, &pairing))
        .map_err(symrs_error)?;
    Ok(GreenSchwarz6d(certificate))
}

fn gauge_algebra(factors: &[PyRef<'_, GaugeFactor>]) -> PyResult<a::GaugeAlgebra> {
    a::GaugeAlgebra::new(factors.iter().map(|factor| factor.0).collect::<Vec<_>>())
        .map_err(symrs_error)
}

fn native_hypers(hypers: &[PyRef<'_, Hypermultiplet>]) -> Vec<a::Hypermultiplet> {
    hypers.iter().map(|hyper| hyper.inner.clone()).collect()
}

fn trace_power(power: u8) -> PyResult<a::TracePower> {
    match power {
        1 => Ok(a::TracePower::One),
        2 => Ok(a::TracePower::Two),
        3 => Ok(a::TracePower::Three),
        4 => Ok(a::TracePower::Four),
        5 => Ok(a::TracePower::Five),
        6 => Ok(a::TracePower::Six),
        _ => Err(PyValueError::new_err(
            "trace power must be an integer from 1 through 6",
        )),
    }
}

fn rational_values(value: &Bound<'_, PyAny>) -> PyResult<Vec<BigRational>> {
    crate::coerce::items(value)?
        .map(|item| rational(&item?))
        .collect()
}

fn rational_rows(value: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<BigRational>>> {
    crate::coerce::items(value)?
        .map(|row| rational_values(&row?))
        .collect()
}

fn rational_matrix(py: Python<'_>, matrix: &[Vec<BigRational>]) -> PyResult<Vec<Vec<Py<PyAny>>>> {
    matrix
        .iter()
        .map(|row| row.iter().map(|value| fraction(py, value)).collect())
        .collect()
}

fn anomaly_poly_latex(poly: &a::CharacteristicPolynomial) -> String {
    let mut body = String::new();
    for (i, (monomial, coefficient)) in poly.terms().enumerate() {
        if i == 12 {
            body.push_str(r"+\cdots");
            break;
        }
        let magnitude = if coefficient.is_negative() {
            body.push('-');
            -coefficient
        } else {
            if i != 0 {
                body.push('+');
            }
            coefficient.clone()
        };
        if monomial.is_empty() || !magnitude.is_one() {
            body.push_str(&rational_latex(&magnitude));
        }
        body.extend(monomial.iter().map(|&invariant| invariant_latex(invariant)));
    }
    if body.is_empty() {
        "0".to_owned()
    } else {
        body
    }
}

fn invariant_latex(invariant: a::Invariant) -> String {
    match invariant {
        a::Invariant::P1 => "p_1".to_owned(),
        a::Invariant::P2 => "p_2".to_owned(),
        a::Invariant::P3 => "p_3".to_owned(),
        a::Invariant::GaugeTrace { factor, power } => {
            format!(r"\operatorname{{Tr}} F_{{{factor}}}^{{{}}}", power as u8)
        }
        a::Invariant::GaugeEuler { factor, rank } => {
            format!(r"\operatorname{{Pf}}_{{{}}}(F_{{{factor}}})", rank as u8)
        }
    }
}
