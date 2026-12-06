//! Exact string amplitudes, multiple zeta values, modular forms, and MGF cusp Laurent parts.

use std::fmt::Write;

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyModule, PyTuple};
use symrs::Expr;
use symrs_string::amplitudes::chy::{ChyEliminant, ChyKinematics};
use symrs_string::amplitudes::form_factors::{self, FormFactorSeries};
use symrs_string::amplitudes::klt::{Mandelstam, MomentumKernel};
use symrs_string::amplitudes::modular::graphs::{self, CuspLaurent};
use symrs_string::amplitudes::modular::{ModularForm, QSeries};
use symrs_string::amplitudes::mzv::motivic;
use symrs_string::amplitudes::mzv::{Mzv, MzvGenerator, MzvPolynomial};

use crate::coerce;
use crate::core::PyExpr;
use crate::core::latex::{bmatrix, inline_math, latex, rational_latex};
use crate::support::symrs_error;

/// Registers the amplitudes submodule on the string module.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyFormFactorSeries>()?;
    module.add_class::<PyQSeries>()?;
    module.add_class::<PyCuspLaurent>()?;
    module.add_class::<PyChyKinematics>()?;
    module.add_class::<PyChyEliminant>()?;
    module.add_function(wrap_pyfunction!(veneziano, module)?)?;
    module.add_function(wrap_pyfunction!(virasoro_shapiro, module)?)?;
    module.add_function(wrap_pyfunction!(klt_kernel, module)?)?;
    module.add_function(wrap_pyfunction!(mzv_reduce, module)?)?;
    module.add_function(wrap_pyfunction!(mzv_single_valued, module)?)?;
    module.add_function(wrap_pyfunction!(eisenstein_qseries, module)?)?;
    module.add_function(wrap_pyfunction!(dedekind_eta, module)?)?;
    module.add_function(wrap_pyfunction!(modular_discriminant, module)?)?;
    module.add_function(wrap_pyfunction!(j_invariant, module)?)?;
    module.add_function(wrap_pyfunction!(jacobi_theta, module)?)?;
    module.add_function(wrap_pyfunction!(mgf_cusp_laurent, module)?)?;
    module.add_function(wrap_pyfunction!(mgf_c111, module)?)?;
    module.add_function(wrap_pyfunction!(mgf_c211, module)?)?;
    Ok(())
}

/// Coefficients in `Q[s,t,zeta(2),zeta(3),...]` through a truncation order.
#[pyclass(frozen, eq, name = "FormFactorSeries", module = "symrs.string")]
#[derive(Eq, PartialEq)]
struct PyFormFactorSeries(FormFactorSeries);

#[pymethods]
impl PyFormFactorSeries {
    /// Exact `(s_power, t_power, sorted zeta indices, coefficient)` terms; None outside the truncation.
    fn terms(&self, py: Python<'_>, order: u32) -> PyResult<Option<Vec<FormFactorTerm>>> {
        let Some(terms) = self.0.terms(order) else {
            return Ok(None);
        };
        terms
            .map(|(s_power, t_power, zetas, coefficient)| {
                Ok((
                    s_power,
                    t_power,
                    PyTuple::new(py, zetas.iter().copied())?.unbind().into_any(),
                    coerce::fraction(py, coefficient)?,
                ))
            })
            .collect::<PyResult<Vec<_>>>()
            .map(Some)
    }

    /// The canonical expression in symbols `s`, `t` and the function `zeta`.
    fn coefficient(&self, py: Python<'_>, order: u32) -> PyResult<Option<PyExpr>> {
        Ok(py
            .detach(|| self.0.coefficient(order))
            .map(PyExpr::from_expr))
    }

    /// Apply the depth-one single-valued map, fixing `s` and `t`.
    fn single_valued(&self, py: Python<'_>) -> Self {
        Self(py.detach(|| self.0.single_valued()))
    }

    fn _repr_latex_(&self) -> String {
        const MAX_DISPLAYED_ORDER: u32 = 4;
        let rows: Vec<_> = (0..=MAX_DISPLAYED_ORDER)
            .map_while(|order| self.0.coefficient(order).map(|value| (order, value)))
            .filter(|(_, value)| !value.is_zero())
            .map(|(order, value)| format!(r#"[(\alpha')^{{{order}}}] F &= {}"#, latex(&value)))
            .collect();
        let preview = if self.0.terms(MAX_DISPLAYED_ORDER + 1).is_some() {
            r"\\ \vdots"
        } else {
            ""
        };
        inline_math(&format!(
            r#"\begin{{aligned}}{}{preview}\end{{aligned}}"#,
            rows.join(r#"\\"#)
        ))
    }
}

type FormFactorTerm = (u32, u32, Py<PyAny>, Py<PyAny>);
type CuspLaurentTerm = (i64, Py<PyAny>, Py<PyAny>);

/// Taylor expansion of the Veneziano disk form factor through `order`.
#[pyfunction]
fn veneziano(py: Python<'_>, order: u32) -> PyFormFactorSeries {
    PyFormFactorSeries(py.detach(|| form_factors::veneziano(order)))
}

/// Taylor expansion of the Virasoro-Shapiro sphere form factor through `order`.
#[pyfunction]
fn virasoro_shapiro(py: Python<'_>, order: u32) -> PyFormFactorSeries {
    PyFormFactorSeries(py.detach(|| form_factors::virasoro_shapiro(order)))
}

/// The exact field-theory momentum kernel for two orderings of the non-pivot legs.
///
/// `kinematics` is the full square massless Mandelstam matrix `s_ij = 2 p_i . p_j`.
#[pyfunction]
#[pyo3(signature = (left, right, kinematics, *, pivot = 0))]
fn klt_kernel(
    py: Python<'_>,
    left: Vec<usize>,
    right: Vec<usize>,
    kinematics: &Bound<'_, PyAny>,
    pivot: usize,
) -> PyResult<Py<PyAny>> {
    let rows = rational_matrix(kinematics)?;
    let leg_count = rows.len();
    let value = py
        .detach(move || {
            let kinematics = Mandelstam::new(rows)?;
            MomentumKernel::new(leg_count, pivot, &left, &right)?.evaluate(&kinematics)
        })
        .map_err(symrs_error)?;
    coerce::fraction(py, &value)
}

/// Reduce an admissible MZV to `zeta(2), zeta(3), zeta(5), zeta(7), zeta(9), zeta(3,5), zeta(3,7)`.
#[pyfunction]
fn mzv_reduce(py: Python<'_>, indices: Vec<u32>) -> PyResult<PyExpr> {
    let polynomial = py
        .detach(move || Mzv::new(indices)?.reduce())
        .map_err(symrs_error)?;
    Ok(PyExpr::from_expr(polynomial_expr(&polynomial)))
}

/// Brown's single-valued image of a reduced MZV in the odd f-word basis.
#[pyfunction]
fn mzv_single_valued(py: Python<'_>, indices: Vec<u32>) -> PyResult<Vec<(Py<PyAny>, Py<PyAny>)>> {
    let reduced = py
        .detach(move || Mzv::new(indices)?.reduce())
        .map_err(symrs_error)?;
    let alphabet = py
        .detach(move || motivic::phi(&reduced))
        .map_err(symrs_error)?;
    let single_valued = py.detach(move || alphabet.single_valued());
    single_valued
        .terms()
        .map(|(word, coefficient)| {
            debug_assert_eq!(word.f2_power(), 0);
            Ok((
                PyTuple::new(py, word.odd_letters().iter().copied())?
                    .unbind()
                    .into_any(),
                coerce::fraction(py, coefficient)?,
            ))
        })
        .collect()
}

/// Exact Fourier expansion of an Eisenstein series at exclusive cutoff `order + 1`.
#[pyfunction]
fn eisenstein_qseries(py: Python<'_>, weight: u32, order: i64) -> PyResult<PyQSeries> {
    let form = match weight {
        2 => ModularForm::E2,
        4 => ModularForm::E4,
        6 => ModularForm::E6,
        8 => ModularForm::E8,
        10 => ModularForm::E10,
        _ => {
            return Err(PyValueError::new_err(
                "Eisenstein weight must be one of 2, 4, 6, 8, or 10",
            ));
        }
    };
    q_series(py, form, order)
}

/// Dedekind eta `q^(1/24) prod (1 - q^n)` through Fourier index `order`.
#[pyfunction]
fn dedekind_eta(py: Python<'_>, order: i64) -> PyResult<PyQSeries> {
    q_series(py, ModularForm::Eta, order)
}

/// Modular discriminant `Delta = eta^24` through Fourier index `order`.
#[pyfunction]
fn modular_discriminant(py: Python<'_>, order: i64) -> PyResult<PyQSeries> {
    q_series(py, ModularForm::Delta, order)
}

/// Klein's modular invariant `j = E4^3 / Delta` through Fourier index `order`.
#[pyfunction]
fn j_invariant(py: Python<'_>, order: i64) -> PyResult<PyQSeries> {
    q_series(py, ModularForm::J, order)
}

/// Jacobi theta constant `theta_2`, `theta_3`, or `theta_4` through Fourier index `order`.
#[pyfunction]
fn jacobi_theta(py: Python<'_>, index: u32, order: i64) -> PyResult<PyQSeries> {
    let form = match index {
        2 => ModularForm::Theta2,
        3 => ModularForm::Theta3,
        4 => ModularForm::Theta4,
        _ => {
            return Err(PyValueError::new_err(
                "Jacobi theta index must be 2, 3, or 4",
            ));
        }
    };
    q_series(py, form, order)
}

/// Exact Laurent series known at every `q^(index/24)` below its cutoff.
#[pyclass(frozen, eq, name = "QSeries", module = "symrs.string")]
#[derive(Eq, PartialEq)]
struct PyQSeries(QSeries);

#[pymethods]
impl PyQSeries {
    /// The first Fourier index whose coefficient is unknown.
    #[getter]
    fn cutoff(&self) -> i64 {
        self.0.cutoff()
    }

    /// Nonzero `(q^(index/24), Fraction)` terms in ascending index order.
    fn terms(&self, py: Python<'_>) -> PyResult<Vec<(i64, Py<PyAny>)>> {
        self.0
            .terms()
            .map(|(index, coefficient)| Ok((index, coerce::fraction(py, coefficient)?)))
            .collect()
    }

    /// A known coefficient, zero for an absent term, or None at or beyond the cutoff.
    fn coefficient(&self, py: Python<'_>, index: i64) -> PyResult<Option<Py<PyAny>>> {
        self.0
            .coefficient(index)
            .map(|coefficient| coerce::fraction(py, &coefficient))
            .transpose()
    }

    /// The first known nonzero Fourier index, if any.
    #[getter]
    fn valuation(&self) -> Option<i64> {
        self.0.valuation()
    }

    fn _repr_latex_(&self) -> String {
        let terms = self
            .0
            .terms()
            .map(|(index, coefficient)| (power_latex("q", &fourier_power(index)), coefficient));
        let mut body = laurent_preview(terms);
        if !body.is_empty() {
            body.push('+');
        }
        let cutoff = if self.0.cutoff() == 0 {
            "1".to_owned()
        } else {
            power_latex("q", &fourier_power(self.0.cutoff()))
        };
        inline_math(&format!(r#"{body}\mathcal{{O}}\!\left({cutoff}\right)"#))
    }
}

/// A finite Laurent polynomial in `y = pi Im(tau)` times formal odd zeta values.
#[pyclass(frozen, eq, name = "CuspLaurent", module = "symrs.string")]
#[derive(Eq, PartialEq)]
struct PyCuspLaurent(CuspLaurent);

#[pymethods]
impl PyCuspLaurent {
    /// Nonzero `(power of y, sorted zeta factors, Fraction)` terms in canonical order.
    fn terms(&self, py: Python<'_>) -> PyResult<Vec<CuspLaurentTerm>> {
        self.0
            .terms()
            .map(|(power, zetas, coefficient)| {
                Ok((
                    power,
                    PyTuple::new(py, zetas.iter().copied())?.unbind().into_any(),
                    coerce::fraction(py, coefficient)?,
                ))
            })
            .collect()
    }

    /// Apply `Delta = y^2 d^2/dy^2`.
    fn laplacian(&self, py: Python<'_>) -> Self {
        Self(py.detach(|| self.0.laplacian()))
    }

    /// Multiply every coefficient by an exact rational scalar.
    fn scale(&self, py: Python<'_>, scalar: &Bound<'_, PyAny>) -> PyResult<Self> {
        let scalar = coerce::rational(scalar)?;
        Ok(Self(py.detach(move || self.0.scale(&scalar))))
    }

    /// Add two Laurent polynomials term by term.
    fn __add__(&self, py: Python<'_>, other: &Self) -> Self {
        Self(py.detach(|| self.0.add(&other.0)))
    }

    /// Subtract another Laurent polynomial term by term.
    fn __sub__(&self, py: Python<'_>, other: &Self) -> Self {
        Self(py.detach(|| self.0.subtract(&other.0)))
    }

    /// Multiply two Laurent polynomials, collecting like terms.
    fn __mul__(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.multiply(&other.0))
            .map(Self)
            .map_err(symrs_error)
    }

    fn _repr_latex_(&self) -> String {
        let terms = self.0.terms().map(|(power, zetas, coefficient)| {
            let mut monomial = power_latex("y", &BigRational::from_integer(power.into()));
            for zeta in zetas {
                write!(monomial, r"\zeta({zeta})").unwrap();
            }
            (monomial, coefficient)
        });
        let body = laurent_preview(terms);
        let body = if body.is_empty() { "0" } else { &body };
        inline_math(&format!(r#"{body},\quad y=\pi\operatorname{{Im}}\tau"#))
    }
}

/// Exact four- or five-point CHY kinematics in the fixed puncture gauge.
///
/// Legs are zero-indexed and `z[0] = ∞`, `z[1] = 0`, `z[n-1] = 1` are fixed.
#[pyclass(frozen, name = "ChyKinematics", module = "symrs.string.amplitudes")]
struct PyChyKinematics(Mandelstam);

#[pymethods]
impl PyChyKinematics {
    /// Validate a massless Mandelstam matrix with zero diagonal and row sums.
    #[new]
    fn new(kinematics: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mandelstam = Mandelstam::new(rational_matrix(kinematics)?).map_err(symrs_error)?;
        ChyKinematics::new(&mandelstam).map_err(symrs_error)?;
        Ok(Self(mandelstam))
    }

    /// Evaluate `E_i = Σ_{j≠i, j≠0} s_ij / (z_i − z_j)` at the free punctures.
    fn scattering_equations(
        &self,
        py: Python<'_>,
        free: Vec<Bound<'_, PyAny>>,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let free = rational_values(&free)?;
        let equations = py
            .detach(|| ChyKinematics::new(&self.0)?.scattering_equations(&free))
            .map_err(symrs_error)?;
        fractions(py, &equations)
    }

    /// Monic eliminant whose rational roots are the candidate punctures.
    fn eliminant(&self, py: Python<'_>) -> PyResult<PyChyEliminant> {
        py.detach(|| ChyKinematics::new(&self.0)?.eliminant())
            .map(PyChyEliminant)
            .map_err(symrs_error)
    }

    /// Distinct rational solutions in ascending parameter order.
    fn rational_solutions(&self, py: Python<'_>) -> PyResult<Vec<Vec<Py<PyAny>>>> {
        let solutions = py
            .detach(|| ChyKinematics::new(&self.0)?.rational_solutions())
            .map_err(symrs_error)?;
        solutions.iter().map(|row| fractions(py, row)).collect()
    }

    /// Determinant of the free-puncture Jacobian at the supplied punctures.
    fn jacobian_determinant(
        &self,
        py: Python<'_>,
        free: Vec<Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let free = rational_values(&free)?;
        let value = py
            .detach(|| ChyKinematics::new(&self.0)?.jacobian_determinant(&free))
            .map_err(symrs_error)?;
        coerce::fraction(py, &value)
    }

    /// Local double-partial residue of two Parke–Taylor orderings.
    fn double_partial_residue(
        &self,
        py: Python<'_>,
        free: Vec<Bound<'_, PyAny>>,
        left: Vec<usize>,
        right: Vec<usize>,
    ) -> PyResult<Py<PyAny>> {
        let free = rational_values(&free)?;
        let value = py
            .detach(|| ChyKinematics::new(&self.0)?.double_partial_residue(&free, &left, &right))
            .map_err(symrs_error)?;
        coerce::fraction(py, &value)
    }

    /// Sum the simple residues over all solutions of the scattering equations.
    fn total_double_partial_residue(
        &self,
        py: Python<'_>,
        left: Vec<usize>,
        right: Vec<usize>,
    ) -> PyResult<Py<PyAny>> {
        let value = py
            .detach(|| ChyKinematics::new(&self.0)?.total_double_partial_residue(&left, &right))
            .map_err(symrs_error)?;
        coerce::fraction(py, &value)
    }

    fn __repr__(&self) -> String {
        format!("ChyKinematics(legs={})", self.0.leg_count())
    }

    fn _repr_latex_(&self) -> String {
        let legs = self.0.leg_count();
        let mut rows = Vec::with_capacity(legs);
        for left in 0..legs {
            let mut row = Vec::with_capacity(legs);
            for right in 0..legs {
                row.push(rational_latex(
                    self.0
                        .invariant(left, right)
                        .expect("validated square kinematics"),
                ));
            }
            rows.push(row);
        }
        inline_math(&format!("s_{{ij}}={}", bmatrix(rows)))
    }
}

/// Monic eliminant for the CHY scattering equations.
#[pyclass(frozen, name = "ChyEliminant", module = "symrs.string.amplitudes")]
#[derive(Clone)]
struct PyChyEliminant(ChyEliminant);

#[pymethods]
impl PyChyEliminant {
    /// Coefficients in ascending degree.
    #[getter]
    fn coefficients(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.coefficients())
    }

    /// Index of the free puncture eliminated by the scalar polynomial.
    #[getter]
    fn parameter_puncture(&self) -> usize {
        self.0.parameter_puncture()
    }

    /// Affine recovery `[intercept, slope]` for the other free puncture.
    #[getter]
    fn affine_recovery(&self, py: Python<'_>) -> PyResult<Option<Vec<Py<PyAny>>>> {
        self.0
            .affine_recovery()
            .map(|recovery| fractions(py, recovery))
            .transpose()
    }

    fn __repr__(&self) -> String {
        format!(
            "ChyEliminant(coefficients={:?}, parameter_puncture={})",
            self.0.coefficients(),
            self.0.parameter_puncture()
        )
    }

    fn _repr_latex_(&self) -> String {
        let parameter = Expr::symbol(format!("z_{}", self.0.parameter_puncture()));
        let terms = self
            .0
            .coefficients()
            .iter()
            .enumerate()
            .map(|(degree, coefficient)| {
                let coefficient = Expr::from_normalized_rational(coefficient.clone());
                if degree == 0 {
                    coefficient
                } else {
                    let power = Expr::pow(parameter.clone(), degree)
                        .expect("positive integer power of a symbol");
                    Expr::mul([coefficient, power])
                }
            });
        inline_math(&format!("{}=0", latex(&Expr::add(terms))))
    }
}

/// Cusp Laurent part of the nonholomorphic Eisenstein series `E_weight`.
#[pyfunction]
fn mgf_cusp_laurent(py: Python<'_>, weight: u32) -> PyResult<PyCuspLaurent> {
    py.detach(move || graphs::eisenstein_laurent(weight))
        .map(PyCuspLaurent)
        .map_err(symrs_error)
}

/// Cusp Laurent part of the two-loop modular graph form `C_{1,1,1}`.
#[pyfunction]
fn mgf_c111(py: Python<'_>) -> PyCuspLaurent {
    PyCuspLaurent(py.detach(graphs::c111_laurent))
}

/// Cusp Laurent part of the two-loop modular graph form `C_{2,1,1}`.
#[pyfunction]
fn mgf_c211(py: Python<'_>) -> PyCuspLaurent {
    PyCuspLaurent(py.detach(graphs::c211_laurent))
}

fn q_series(py: Python<'_>, form: ModularForm, order: i64) -> PyResult<PyQSeries> {
    let cutoff = order
        .checked_add(1)
        .ok_or_else(|| PyOverflowError::new_err("Fourier order is too large"))?;
    py.detach(move || form.q_series(cutoff))
        .map(PyQSeries)
        .map_err(symrs_error)
}

fn rational_matrix(value: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<BigRational>>> {
    coerce::items(value)?
        .map(|row| {
            let row = row?;
            coerce::items(&row)?
                .map(|entry| coerce::rational(&entry?))
                .collect()
        })
        .collect()
}

fn rational_values(values: &[Bound<'_, PyAny>]) -> PyResult<Vec<BigRational>> {
    values.iter().map(coerce::rational).collect()
}

fn fractions(py: Python<'_>, values: &[BigRational]) -> PyResult<Vec<Py<PyAny>>> {
    values
        .iter()
        .map(|value| coerce::fraction(py, value))
        .collect()
}

fn polynomial_expr(polynomial: &MzvPolynomial) -> Expr {
    polynomial
        .terms()
        .iter()
        .map(|(monomial, coefficient)| {
            let powers = monomial.powers().map(|(generator, exponent)| {
                Expr::pow(generator_expr(generator), exponent)
                    .expect("a positive integer power is defined")
            });
            std::iter::once(Expr::from_normalized_rational(coefficient.clone()))
                .chain(powers)
                .product::<Expr>()
        })
        .sum()
}

fn generator_expr(generator: MzvGenerator) -> Expr {
    let indices: &[u32] = match generator {
        MzvGenerator::Z2 => &[2],
        MzvGenerator::Z3 => &[3],
        MzvGenerator::Z5 => &[5],
        MzvGenerator::Z7 => &[7],
        MzvGenerator::Z9 => &[9],
        MzvGenerator::Z35 => &[3, 5],
        MzvGenerator::Z37 => &[3, 7],
    };
    Expr::apply("zeta", indices.iter().map(|&index| Expr::integer(index)))
}

fn fourier_power(index: i64) -> BigRational {
    BigRational::new(index.into(), 24.into())
}

fn power_latex(base: &str, power: &BigRational) -> String {
    if power.is_zero() {
        String::new()
    } else if power.is_one() {
        base.to_owned()
    } else {
        format!("{base}^{{{}}}", rational_latex(power))
    }
}

fn laurent_preview<'a>(terms: impl Iterator<Item = (String, &'a BigRational)>) -> String {
    let mut body = String::new();
    for (i, (monomial, coefficient)) in terms.enumerate() {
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
        body.push_str(&monomial);
    }
    body
}
