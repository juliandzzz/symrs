//! Exact polynomial ideals, their invariants, and syzygies.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use pyo3::exceptions::PyNotImplementedError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use symrs::math::GroebnerLimits;
use symrs::{Polynomial, Symbol};
use symrs_algebra::commutative::{
    self as algebra, GradedBettiTable, HilbertLimits, HilbertPolynomial, HilbertSeries,
    PrimaryComponent, ResolutionDifferential, SchreyerResolution, SyzygyLimits,
};
use symrs_algebra::groebner::ParametricIdeal;
use symrs_algebra::ideals::{ModuleIdealError, ModuleIdealLimits, PolynomialIdeal};

use crate::algebra::poly::{coefficient_parameters, groebner_limits, parse_monomial_order};
use crate::coerce as exact;
use crate::core::PyExpr;
use crate::support::symrs_error;

mod algebraic;
mod noncommutative;
use algebraic::AlgebraicIdeal;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyPolynomialIdeal>()?;
    module.add_class::<PyHilbertSeries>()?;
    module.add_class::<PyHilbertPolynomial>()?;
    module.add_class::<PyPrimaryComponent>()?;
    module.add_class::<PySchreyerResolution>()?;
    module.add_class::<PyResolutionDifferential>()?;
    module.add_class::<PyGradedBettiTable>()?;
    module.add_function(wrap_pyfunction!(ideal_quotient, module)?)?;
    module.add_function(wrap_pyfunction!(ideal_saturation, module)?)?;
    module.add_function(wrap_pyfunction!(ideal_saturation_ideal, module)?)?;
    module.add_function(wrap_pyfunction!(eliminate_variables, module)?)?;
    module.add_function(wrap_pyfunction!(radical_contains, module)?)?;
    module.add_function(wrap_pyfunction!(zero_dimensional_radical, module)?)?;
    module.add_function(wrap_pyfunction!(hilbert_series, module)?)?;
    module.add_function(wrap_pyfunction!(hilbert_polynomial, module)?)?;
    module.add_function(wrap_pyfunction!(affine_hilbert_polynomial, module)?)?;
    module.add_function(wrap_pyfunction!(krull_dimension, module)?)?;
    module.add_function(wrap_pyfunction!(primary_decomposition, module)?)?;
    module.add_function(wrap_pyfunction!(associated_primes, module)?)?;
    module.add_function(wrap_pyfunction!(minimal_primes, module)?)?;
    module.add_function(wrap_pyfunction!(
        zero_dimensional_primary_decomposition,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(multivariate_syzygy_generators, module)?)?;
    module.add_function(wrap_pyfunction!(schreyer_resolution, module)?)?;
    module.add_function(wrap_pyfunction!(graded_betti_table, module)?)?;
    noncommutative::register(module)
}

/// An ideal in a declared polynomial ring over QQ or QQ(parameters).
#[pyclass(frozen, name = "PolynomialIdeal", module = "symrs.commutative")]
pub(crate) struct PyPolynomialIdeal(Ideal);

#[derive(Clone)]
enum Ideal {
    Rational(PolynomialIdeal),
    Parametric(ParametricIdeal),
    Algebraic(AlgebraicIdeal),
}

impl PyPolynomialIdeal {
    pub(crate) fn from_ideal(ideal: PolynomialIdeal) -> Self {
        Self(Ideal::Rational(ideal))
    }

    pub(crate) fn inner(&self) -> PyResult<&PolynomialIdeal> {
        match &self.0 {
            Ideal::Rational(ideal) => Ok(ideal),
            Ideal::Parametric(_) | Ideal::Algebraic(_) => Err(PyNotImplementedError::new_err(
                "maximum likelihood degree requires coefficients in QQ",
            )),
        }
    }

    fn parametric(ideal: ParametricIdeal) -> Self {
        Self(Ideal::Parametric(ideal))
    }

    fn algebraic(ideal: AlgebraicIdeal) -> Self {
        Self(Ideal::Algebraic(ideal))
    }

    fn limits(&self, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<GroebnerLimits> {
        let defaults = match &self.0 {
            Ideal::Rational(ideal) => ideal.groebner_limits(),
            Ideal::Parametric(ideal) => ideal.groebner_limits(),
            Ideal::Algebraic(ideal) => ideal.groebner_limits(),
        };
        groebner_limits(defaults, kwargs)
    }

    fn series(
        &self,
        py: Python<'_>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<HilbertSeries> {
        let limits = HilbertLimits::default().with_groebner(self.limits(kwargs)?);
        py.detach(|| match &self.0 {
            Ideal::Rational(ideal) => ideal
                .hilbert_series_with_limits(limits)
                .map_err(symrs_error),
            Ideal::Parametric(ideal) => ideal
                .hilbert_series_with_limits(limits)
                .map_err(symrs_error),
            Ideal::Algebraic(_) => Err(PyNotImplementedError::new_err(
                "Hilbert series requires coefficients in QQ or QQ(parameters)",
            )),
        })
    }

    fn combine<E: std::fmt::Display>(
        &self,
        other: &Self,
        rational: impl FnOnce(&PolynomialIdeal, &PolynomialIdeal) -> Result<PolynomialIdeal, E>,
        parametric: impl FnOnce(
            &ParametricIdeal,
            &ParametricIdeal,
        ) -> Result<ParametricIdeal, algebra::CommutativeAlgebraError>,
    ) -> PyResult<Self> {
        match (&self.0, &other.0) {
            (Ideal::Rational(a), Ideal::Rational(b)) => {
                rational(a, b).map(Self::from_ideal).map_err(symrs_error)
            }
            (Ideal::Parametric(a), Ideal::Parametric(b)) => {
                parametric(a, b).map(Self::parametric).map_err(symrs_error)
            }
            _ => Err(symrs_error(ModuleIdealError::RingMismatch)),
        }
    }
}

#[pymethods]
impl PyPolynomialIdeal {
    #[new]
    #[pyo3(signature = (generators, variables, *, parameters=None, domain=None, **limits),
        text_signature = "(generators, variables, *, parameters=None, domain=None, max_basis_terms=None, max_matrix_terms=None, max_critical_pairs=None, max_steps=None, max_coefficient_bits=None)")]
    fn new(
        py: Python<'_>,
        generators: &Bound<'_, PyAny>,
        variables: &Bound<'_, PyAny>,
        parameters: Option<&Bound<'_, PyAny>>,
        domain: Option<&str>,
        limits: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let limits = groebner_limits(GroebnerLimits::default(), limits)?;
        let parameters = coefficient_parameters(parameters, domain)?;
        let variables = exact::symbols(variables)?;
        if !parameters.is_empty() {
            let generators = exact::exprs(generators)?;
            return py
                .detach(|| {
                    PolynomialIdeal::over_parameters(&generators, &variables, &parameters, limits)
                })
                .map(Self::parametric)
                .map_err(symrs_error);
        }
        let raw_exprs = exact::exprs(generators)?;
        let rational_polys: Result<Vec<Polynomial>, _> =
            raw_exprs.iter().map(Polynomial::from_expr).collect();
        match rational_polys {
            Ok(generators) => {
                let limits = ModuleIdealLimits::default().with_groebner(limits);
                py.detach(move || PolynomialIdeal::new_with_limits(generators, variables, limits))
                    .map(Self::from_ideal)
                    .map_err(symrs_error)
            }
            Err(_) => py
                .detach(|| AlgebraicIdeal::new(&raw_exprs, &variables, limits))
                .map(Self::algebraic)
                .map_err(symrs_error),
        }
    }

    /// Declared variables, in canonical lexicographic order.
    #[getter]
    fn variables(&self) -> Vec<String> {
        variable_names(match &self.0 {
            Ideal::Rational(ideal) => ideal.variables(),
            Ideal::Parametric(ideal) => ideal.variables(),
            Ideal::Algebraic(ideal) => ideal.variables(),
        })
    }

    /// Symbols inverted in the coefficient field.
    #[getter]
    fn parameters(&self) -> Vec<String> {
        match &self.0 {
            Ideal::Rational(_) => Vec::new(),
            Ideal::Parametric(ideal) => variable_names(ideal.parameters()),
            Ideal::Algebraic(_) => Vec::new(),
        }
    }

    /// The canonical reduced Groebner basis (grevlex over QQ; lex over parameters or extensions).
    #[getter]
    fn generators(&self) -> PyResult<Vec<PyExpr>> {
        match &self.0 {
            Ideal::Rational(ideal) => Ok(polynomial_exprs(&ideal.generators())),
            Ideal::Parametric(ideal) => ideal
                .generators()
                .map(exact::expressions)
                .map_err(symrs_error),
            Ideal::Algebraic(ideal) => Ok(exact::expressions(ideal.generators().to_vec())),
        }
    }

    #[getter]
    fn is_unit_ideal(&self) -> bool {
        match &self.0 {
            Ideal::Rational(ideal) => ideal.is_unit_ideal(),
            Ideal::Parametric(ideal) => ideal.is_unit_ideal(),
            Ideal::Algebraic(ideal) => ideal.is_unit_ideal(),
        }
    }

    #[getter]
    fn is_zero(&self) -> bool {
        match &self.0 {
            Ideal::Rational(ideal) => ideal.is_zero(),
            Ideal::Parametric(ideal) => ideal.is_zero(),
            Ideal::Algebraic(ideal) => ideal.is_zero(),
        }
    }

    /// Reduce a polynomial modulo this ideal's stored reduced Groebner basis.
    fn normal_form(&self, py: Python<'_>, polynomial: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        let expression = exact::expr(polynomial)?;
        py.detach(|| match &self.0 {
            Ideal::Rational(ideal) => {
                let polynomial = Polynomial::from_expr(&expression).map_err(symrs_error)?;
                ideal
                    .normal_form(&polynomial)
                    .map(|p| p.to_expr())
                    .map_err(symrs_error)
            }
            Ideal::Parametric(ideal) => ideal.normal_form(&expression).map_err(symrs_error),
            Ideal::Algebraic(ideal) => ideal.normal_form(&expression).map_err(symrs_error),
        })
        .map(PyExpr::from_expr)
    }

    /// Test exact membership in the ideal.
    fn contains(&self, py: Python<'_>, polynomial: &Bound<'_, PyAny>) -> PyResult<bool> {
        match &self.0 {
            Ideal::Rational(ideal) => {
                let polynomial = exact::polynomial(polynomial)?;
                py.detach(|| ideal.contains(&polynomial))
                    .map_err(symrs_error)
            }
            Ideal::Parametric(ideal) => {
                let expression = exact::expr(polynomial)?;
                py.detach(|| ideal.normal_form(&expression).map(|e| e.is_zero()))
                    .map_err(symrs_error)
            }
            Ideal::Algebraic(ideal) => {
                let expression = exact::expr(polynomial)?;
                py.detach(|| ideal.normal_form(&expression).map(|e| e.is_zero()))
                    .map_err(symrs_error)
            }
        }
    }

    /// Test equality of ideals in the same declared ring.
    fn equals(&self, other: &Self) -> PyResult<bool> {
        match (&self.0, &other.0) {
            (Ideal::Rational(a), Ideal::Rational(b)) => a.equals(b).map_err(symrs_error),
            (Ideal::Parametric(a), Ideal::Parametric(b))
                if a.variables() == b.variables() && a.parameters() == b.parameters() =>
            {
                Ok(a.same_basis(b))
            }
            (Ideal::Algebraic(a), Ideal::Algebraic(b)) if a.variables() == b.variables() => {
                Ok(a.same_basis(b))
            }
            _ => Err(symrs_error(ModuleIdealError::RingMismatch)),
        }
    }

    /// Return the reduced Gröbner basis in the specified monomial order.
    #[pyo3(signature = (order = "lex", **limits),
        text_signature = "($self, order='lex', *, max_basis_terms=None, max_matrix_terms=None, max_critical_pairs=None, max_steps=None, max_coefficient_bits=None)")]
    fn groebner_basis(
        &self,
        py: Python<'_>,
        order: &str,
        limits: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Vec<PyExpr>> {
        let order = parse_monomial_order(order)?;
        let limits = self.limits(limits)?;
        py.detach(|| match &self.0 {
            Ideal::Rational(ideal) => ideal
                .groebner_basis_with_limits(order, limits)
                .map(|basis| {
                    let mut polynomials = Vec::with_capacity(basis.len());
                    basis.for_each_polynomial(|p| polynomials.push(PyExpr::from_expr(p.to_expr())));
                    polynomials
                })
                .map_err(symrs_error),
            Ideal::Parametric(ideal) => ideal
                .groebner_basis_with_limits(order, limits)
                .and_then(|basis| basis.generators())
                .map(exact::expressions)
                .map_err(symrs_error),
            Ideal::Algebraic(ideal) => ideal
                .groebner_basis_with_limits(order, limits)
                .map(exact::expressions)
                .map_err(symrs_error),
        })
    }

    fn sum(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| match (&self.0, &other.0) {
            (Ideal::Algebraic(a), Ideal::Algebraic(b)) => {
                a.sum(b).map(Self::algebraic).map_err(symrs_error)
            }
            _ => self.combine(other, PolynomialIdeal::sum, ParametricIdeal::sum),
        })
    }

    fn __add__(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        self.sum(py, other)
    }

    fn intersection(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| {
            self.combine(
                other,
                PolynomialIdeal::intersection,
                ParametricIdeal::intersection,
            )
        })
    }

    fn __and__(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        self.intersection(py, other)
    }

    fn quotient(&self, py: Python<'_>, divisor: &Self) -> PyResult<Self> {
        py.detach(|| {
            self.combine(
                divisor,
                PolynomialIdeal::quotient,
                ParametricIdeal::quotient,
            )
        })
    }

    fn __truediv__(&self, py: Python<'_>, divisor: &Self) -> PyResult<Self> {
        self.quotient(py, divisor)
    }

    fn saturate_ideal(&self, py: Python<'_>, divisor: &Self) -> PyResult<Self> {
        py.detach(|| {
            self.combine(
                divisor,
                PolynomialIdeal::saturate_ideal,
                ParametricIdeal::saturate_ideal,
            )
        })
    }

    fn saturate(&self, py: Python<'_>, factor: &Bound<'_, PyAny>) -> PyResult<Self> {
        match &self.0 {
            Ideal::Rational(ideal) => {
                let factor = exact::polynomial(factor)?;
                py.detach(|| ideal.saturate(&factor))
                    .map(Self::from_ideal)
                    .map_err(symrs_error)
            }
            Ideal::Parametric(ideal) => {
                let factor = exact::expr(factor)?;
                py.detach(|| ideal.saturate(&factor))
                    .map(Self::parametric)
                    .map_err(symrs_error)
            }
            Ideal::Algebraic(_) => Err(PyNotImplementedError::new_err(
                "saturation requires coefficients in QQ or QQ(parameters)",
            )),
        }
    }

    fn eliminate(&self, py: Python<'_>, variables: &Bound<'_, PyAny>) -> PyResult<Self> {
        let variables = exact::symbols(variables)?;
        py.detach(|| match &self.0 {
            Ideal::Rational(ideal) => ideal.eliminate(&variables).map(Self::from_ideal),
            Ideal::Parametric(ideal) => ideal.eliminate(&variables).map(Self::parametric),
            Ideal::Algebraic(ideal) => ideal.eliminate(&variables).map(Self::algebraic),
        })
        .map_err(symrs_error)
    }

    fn radical_contains(&self, py: Python<'_>, polynomial: &Bound<'_, PyAny>) -> PyResult<bool> {
        Ok(self.saturate(py, polynomial)?.is_unit_ideal())
    }

    /// Contract by clearing denominators and saturating in QQ[parameters, variables].
    fn contraction(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| match &self.0 {
            Ideal::Rational(ideal) => Ok(Self::from_ideal(ideal.clone())),
            Ideal::Parametric(ideal) => ideal
                .contraction()
                .map(Self::from_ideal)
                .map_err(symrs_error),
            Ideal::Algebraic(_) => Err(PyNotImplementedError::new_err(
                "contraction requires coefficients in QQ or QQ(parameters)",
            )),
        })
    }

    /// Compute the radical of a finite quotient over the coefficient field.
    fn zero_dimensional_radical(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| match &self.0 {
            Ideal::Rational(ideal) => algebra::zero_dimensional_radical(ideal)
                .map(Self::from_ideal)
                .map_err(symrs_error),
            Ideal::Parametric(ideal) => ideal
                .zero_dimensional_radical()
                .map(Self::parametric)
                .map_err(symrs_error),
            Ideal::Algebraic(_) => Err(PyNotImplementedError::new_err(
                "radical requires coefficients in QQ or QQ(parameters)",
            )),
        })
    }

    fn radical(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| match &self.0 {
            Ideal::Rational(ideal) => ideal.radical().map(Self::from_ideal).map_err(symrs_error),
            Ideal::Parametric(ideal) => ideal.radical().map(Self::parametric).map_err(symrs_error),
            Ideal::Algebraic(_) => Err(PyNotImplementedError::new_err(
                "radical requires coefficients in QQ or QQ(parameters)",
            )),
        })
    }

    #[pyo3(signature = (**limits),
        text_signature = "($self, *, max_basis_terms=None, max_matrix_terms=None, max_critical_pairs=None, max_steps=None, max_coefficient_bits=None)")]
    fn hilbert_series(
        &self,
        py: Python<'_>,
        limits: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyHilbertSeries> {
        self.series(py, limits).map(PyHilbertSeries)
    }

    fn hilbert_polynomial(&self, py: Python<'_>) -> PyResult<PyHilbertPolynomial> {
        Ok(PyHilbertPolynomial(
            self.series(py, None)?.hilbert_polynomial(),
        ))
    }

    fn affine_hilbert_polynomial(&self, py: Python<'_>) -> PyResult<PyHilbertPolynomial> {
        Ok(PyHilbertPolynomial(
            self.series(py, None)?.affine_hilbert_polynomial(),
        ))
    }

    #[pyo3(signature = (*, max_pairs=None, max_work=None, max_differentials=None, max_coefficient_bits=None))]
    fn schreyer_resolution(
        &self,
        py: Python<'_>,
        max_pairs: Option<usize>,
        max_work: Option<usize>,
        max_differentials: Option<usize>,
        max_coefficient_bits: Option<u64>,
    ) -> PyResult<PySchreyerResolution> {
        let limits = syzygy_limits(max_pairs, max_work, max_differentials, max_coefficient_bits);
        py.detach(|| match &self.0 {
            Ideal::Rational(ideal) => ideal
                .schreyer_resolution_with_limits(limits)
                .map(PySchreyerResolution)
                .map_err(symrs_error),
            Ideal::Parametric(ideal) => ideal
                .schreyer_resolution_with_limits(limits)
                .map(PySchreyerResolution)
                .map_err(symrs_error),
            Ideal::Algebraic(_) => Err(PyNotImplementedError::new_err(
                "Schreyer resolution requires coefficients in QQ or QQ(parameters)",
            )),
        })
    }

    #[pyo3(signature = (*, max_pairs=None, max_work=None, max_differentials=None, max_coefficient_bits=None))]
    fn betti_table(
        &self,
        py: Python<'_>,
        max_pairs: Option<usize>,
        max_work: Option<usize>,
        max_differentials: Option<usize>,
        max_coefficient_bits: Option<u64>,
    ) -> PyResult<PyGradedBettiTable> {
        let limits = syzygy_limits(max_pairs, max_work, max_differentials, max_coefficient_bits);
        py.detach(|| match &self.0 {
            Ideal::Rational(ideal) => ideal
                .betti_table_with_limits(limits)
                .map(PyGradedBettiTable)
                .map_err(symrs_error),
            Ideal::Parametric(ideal) => ideal
                .betti_table_with_limits(limits)
                .map(PyGradedBettiTable)
                .map_err(symrs_error),
            Ideal::Algebraic(_) => Err(PyNotImplementedError::new_err(
                "Betti tables require coefficients in QQ or QQ(parameters)",
            )),
        })
    }

    fn krull_dimension(&self, py: Python<'_>) -> PyResult<Option<usize>> {
        match &self.0 {
            Ideal::Rational(ideal) => py.detach(|| ideal.krull_dimension()).map_err(symrs_error),
            Ideal::Parametric(_) => Ok(self.series(py, None)?.krull_dimension()),
            Ideal::Algebraic(_) => Err(PyNotImplementedError::new_err(
                "Krull dimension requires coefficients in QQ or QQ(parameters)",
            )),
        }
    }

    fn primary_decomposition(&self, py: Python<'_>) -> PyResult<Vec<PyPrimaryComponent>> {
        py.detach(|| match &self.0 {
            Ideal::Rational(ideal) => ideal
                .primary_decomposition()
                .map(|pairs| components(pairs, Ideal::Rational))
                .map_err(symrs_error),
            Ideal::Parametric(ideal) => ideal
                .primary_decomposition()
                .map(|pairs| components(pairs, Ideal::Parametric))
                .map_err(symrs_error),
            Ideal::Algebraic(_) => Err(PyNotImplementedError::new_err(
                "primary decomposition requires coefficients in QQ or QQ(parameters)",
            )),
        })
    }

    fn zero_dimensional_primary_decomposition(
        &self,
        py: Python<'_>,
    ) -> PyResult<Vec<PyPrimaryComponent>> {
        py.detach(|| match &self.0 {
            Ideal::Rational(ideal) => algebra::zero_dimensional_primary_decomposition(ideal)
                .map(|pairs| components(pairs, Ideal::Rational))
                .map_err(symrs_error),
            Ideal::Parametric(ideal) => ideal
                .zero_dimensional_primary_decomposition()
                .map(|pairs| components(pairs, Ideal::Parametric))
                .map_err(symrs_error),
            Ideal::Algebraic(_) => Err(PyNotImplementedError::new_err(
                "primary decomposition requires coefficients in QQ or QQ(parameters)",
            )),
        })
    }

    fn associated_primes(&self, py: Python<'_>) -> PyResult<Vec<Self>> {
        py.detach(|| match &self.0 {
            Ideal::Rational(ideal) => ideal
                .associated_primes()
                .map(|primes| primes.into_iter().map(Self::from_ideal).collect())
                .map_err(symrs_error),
            Ideal::Parametric(ideal) => ideal
                .associated_primes()
                .map(|primes| primes.into_iter().map(Self::parametric).collect())
                .map_err(symrs_error),
            Ideal::Algebraic(_) => Err(PyNotImplementedError::new_err(
                "associated primes require coefficients in QQ or QQ(parameters)",
            )),
        })
    }

    fn minimal_primes(&self, py: Python<'_>) -> PyResult<Vec<Self>> {
        py.detach(|| match &self.0 {
            Ideal::Rational(ideal) => ideal
                .minimal_primes()
                .map(|primes| primes.into_iter().map(Self::from_ideal).collect())
                .map_err(symrs_error),
            Ideal::Parametric(ideal) => ideal
                .minimal_primes()
                .map(|primes| primes.into_iter().map(Self::parametric).collect())
                .map_err(symrs_error),
            Ideal::Algebraic(_) => Err(PyNotImplementedError::new_err(
                "minimal primes require coefficients in QQ or QQ(parameters)",
            )),
        })
    }

    /// Compute syzygies in coordinates of the ideal's stored canonical generators.
    #[pyo3(signature = (*, max_pairs=None, max_work=None, max_differentials=None, max_coefficient_bits=None))]
    fn syzygies(
        &self,
        py: Python<'_>,
        max_pairs: Option<usize>,
        max_work: Option<usize>,
        max_differentials: Option<usize>,
        max_coefficient_bits: Option<u64>,
    ) -> PyResult<Vec<Vec<PyExpr>>> {
        let limits = syzygy_limits(max_pairs, max_work, max_differentials, max_coefficient_bits);
        py.detach(|| match &self.0 {
            Ideal::Rational(ideal) => ideal
                .syzygies_with_limits(limits)
                .map(|vectors| syzygy_exprs(&vectors))
                .map_err(symrs_error),
            Ideal::Parametric(ideal) => ideal
                .syzygies_with_limits(limits)
                .map(|vectors| syzygy_exprs(&vectors))
                .map_err(symrs_error),
            Ideal::Algebraic(_) => Err(PyNotImplementedError::new_err(
                "syzygies require coefficients in QQ or QQ(parameters)",
            )),
        })
    }
}

/// The total-degree Hilbert series P(t)/(1-t)^n of a quotient.
#[pyclass(frozen, name = "HilbertSeries", module = "symrs.commutative")]
struct PyHilbertSeries(HilbertSeries);

#[pymethods]
impl PyHilbertSeries {
    /// Coefficients of P(t), in ascending degree.
    #[getter]
    fn numerator(&self) -> Vec<BigInt> {
        self.0.numerator().to_vec()
    }

    /// The exponent n of the ambient denominator.
    #[getter]
    fn denominator_exponent(&self) -> usize {
        self.0.denominator_exponent()
    }

    /// The pole order at t=1, or None for the zero quotient.
    #[getter]
    fn krull_dimension(&self) -> Option<usize> {
        self.0.krull_dimension()
    }

    /// Multiplicity of the quotient, or zero for the zero quotient.
    #[getter]
    fn degree(&self) -> BigInt {
        self.0.degree()
    }
}

/// An eventual dimension polynomial, with exact rational coefficients.
#[pyclass(frozen, name = "HilbertPolynomial", module = "symrs.commutative")]
struct PyHilbertPolynomial(HilbertPolynomial);

#[pymethods]
impl PyHilbertPolynomial {
    /// Power-basis coefficients in ascending degree; empty for the zero polynomial.
    #[getter]
    fn coefficients(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        exact::fractions(py, self.0.coefficients().iter())
    }

    /// Evaluate the polynomial at an integer degree (not necessarily in its stable range).
    fn evaluate(&self, py: Python<'_>, degree: BigInt) -> PyResult<Py<PyAny>> {
        let value = py.detach(|| self.0.evaluate(&degree));
        exact::fraction(py, &value)
    }
}

/// A primary ideal and its associated prime in the same declared ring.
#[pyclass(frozen, name = "PrimaryComponent", module = "symrs.commutative")]
struct PyPrimaryComponent {
    primary: Ideal,
    associated_prime: Ideal,
}

fn components<I>(pairs: Vec<PrimaryComponent<I>>, wrap: fn(I) -> Ideal) -> Vec<PyPrimaryComponent> {
    pairs
        .into_iter()
        .map(|pair| {
            let (primary, associated_prime) = pair.into_pair();
            PyPrimaryComponent {
                primary: wrap(primary),
                associated_prime: wrap(associated_prime),
            }
        })
        .collect()
}

#[pymethods]
impl PyPrimaryComponent {
    #[getter]
    fn primary(&self) -> PyPolynomialIdeal {
        PyPolynomialIdeal(self.primary.clone())
    }

    #[getter]
    fn associated_prime(&self) -> PyPolynomialIdeal {
        PyPolynomialIdeal(self.associated_prime.clone())
    }
}

/// A free resolution of an ideal quotient, not necessarily minimal.
#[pyclass(frozen, name = "SchreyerResolution", module = "symrs.commutative")]
struct PySchreyerResolution(SchreyerResolution);

#[pymethods]
impl PySchreyerResolution {
    #[getter]
    fn variables(&self) -> Vec<String> {
        variable_names(self.0.variables())
    }

    /// Coefficient-field parameters, of degree zero.
    #[getter]
    fn parameters(&self) -> Vec<String> {
        variable_names(self.0.parameters())
    }

    /// Differentials d1, d2, ...; the first is a Groebner presentation.
    #[getter]
    fn differentials(&self) -> Vec<PyResolutionDifferential> {
        self.0
            .differentials()
            .iter()
            .cloned()
            .map(PyResolutionDifferential)
            .collect()
    }

    /// Free-generator degrees in F0, F1, ... for homogeneous input, otherwise None.
    #[getter]
    fn shifts(&self) -> Option<Vec<Vec<u64>>> {
        self.0.shifts().map(<[_]>::to_vec)
    }

    /// Minimal graded Betti numbers for homogeneous input, otherwise None.
    #[getter]
    fn betti_table(&self) -> Option<PyGradedBettiTable> {
        self.0.betti_table().cloned().map(PyGradedBettiTable)
    }
}

/// A differential matrix between two free polynomial modules.
#[pyclass(frozen, name = "ResolutionDifferential", module = "symrs.commutative")]
struct PyResolutionDifferential(ResolutionDifferential);

#[pymethods]
impl PyResolutionDifferential {
    /// Number of rows and columns, including for empty matrices.
    #[getter]
    fn shape(&self) -> (usize, usize) {
        (self.0.row_count(), self.0.column_count())
    }

    /// Matrix columns in source free-generator order.
    #[getter]
    fn columns(&self) -> Vec<Vec<PyExpr>> {
        self.0
            .columns()
            .iter()
            .map(|column| polynomial_exprs(column))
            .collect()
    }
}

/// Minimal graded Betti numbers of a polynomial-ring quotient.
#[pyclass(frozen, name = "GradedBettiTable", module = "symrs.commutative")]
struct PyGradedBettiTable(GradedBettiTable);

#[pymethods]
impl PyGradedBettiTable {
    /// Largest homological degree with a nonzero entry; None for the zero quotient.
    #[getter]
    fn projective_dimension(&self) -> Option<usize> {
        self.0.projective_dimension()
    }

    /// Return the Betti number at (homological_degree, internal_degree).
    fn get(&self, homological_degree: usize, internal_degree: u64) -> usize {
        self.0.get(homological_degree, internal_degree)
    }

    /// Return the nonzero Betti numbers at this homological degree by internal degree.
    fn column(&self, homological_degree: usize) -> Option<BTreeMap<u64, usize>> {
        self.0.column(homological_degree).cloned()
    }
}

/// Compute the ideal quotient I:J in the common declared ring.
#[pyfunction]
fn ideal_quotient(
    py: Python<'_>,
    ideal: &PyPolynomialIdeal,
    divisor: &PyPolynomialIdeal,
) -> PyResult<PyPolynomialIdeal> {
    ideal.quotient(py, divisor)
}

/// Compute the saturation of I by all powers of a polynomial.
#[pyfunction]
fn ideal_saturation(
    py: Python<'_>,
    ideal: &PyPolynomialIdeal,
    factor: &Bound<'_, PyAny>,
) -> PyResult<PyPolynomialIdeal> {
    ideal.saturate(py, factor)
}

/// Compute the saturation of I by all powers of an ideal J in the same ring.
#[pyfunction]
fn ideal_saturation_ideal(
    py: Python<'_>,
    ideal: &PyPolynomialIdeal,
    divisor: &PyPolynomialIdeal,
) -> PyResult<PyPolynomialIdeal> {
    ideal.saturate_ideal(py, divisor)
}

/// Contract an ideal to the ring on the complement of the eliminated variables.
#[pyfunction]
fn eliminate_variables(
    py: Python<'_>,
    ideal: &PyPolynomialIdeal,
    eliminated: &Bound<'_, PyAny>,
) -> PyResult<PyPolynomialIdeal> {
    ideal.eliminate(py, eliminated)
}

/// Test membership in the algebraic radical of an ideal (not the real radical).
#[pyfunction]
fn radical_contains(
    py: Python<'_>,
    ideal: &PyPolynomialIdeal,
    polynomial: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    ideal.radical_contains(py, polynomial)
}

/// Compute the radical of an ideal with zero-dimensional quotient.
#[pyfunction]
fn zero_dimensional_radical(
    py: Python<'_>,
    ideal: &PyPolynomialIdeal,
) -> PyResult<PyPolynomialIdeal> {
    ideal.zero_dimensional_radical(py)
}

/// Compute the Hilbert series of the associated graded quotient by total degree.
#[pyfunction]
#[pyo3(signature = (ideal, **limits), text_signature = "(ideal, *, max_basis_terms=None, max_matrix_terms=None, max_critical_pairs=None, max_steps=None, max_coefficient_bits=None)")]
fn hilbert_series(
    py: Python<'_>,
    ideal: &PyPolynomialIdeal,
    limits: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyHilbertSeries> {
    ideal.hilbert_series(py, limits)
}

/// Compute the eventual dimension of each degree-d graded piece.
#[pyfunction]
fn hilbert_polynomial(py: Python<'_>, ideal: &PyPolynomialIdeal) -> PyResult<PyHilbertPolynomial> {
    ideal.hilbert_polynomial(py)
}

/// Compute the eventual dimension of the degree-at-most-d affine filtered quotient.
#[pyfunction]
fn affine_hilbert_polynomial(
    py: Python<'_>,
    ideal: &PyPolynomialIdeal,
) -> PyResult<PyHilbertPolynomial> {
    ideal.affine_hilbert_polynomial(py)
}

/// Return the Krull dimension of the quotient, or None for the zero quotient.
#[pyfunction]
fn krull_dimension(py: Python<'_>, ideal: &PyPolynomialIdeal) -> PyResult<Option<usize>> {
    ideal.krull_dimension(py)
}

/// Compute a bounded Gianni-Trager-Zacharias primary decomposition.
#[pyfunction]
fn primary_decomposition(
    py: Python<'_>,
    ideal: &PyPolynomialIdeal,
) -> PyResult<Vec<PyPrimaryComponent>> {
    ideal.primary_decomposition(py)
}

/// Associated primes of the ideal, including embedded primes.
#[pyfunction]
fn associated_primes(
    py: Python<'_>,
    ideal: &PyPolynomialIdeal,
) -> PyResult<Vec<PyPolynomialIdeal>> {
    ideal.associated_primes(py)
}

/// Inclusion-minimal associated primes of the ideal.
#[pyfunction]
fn minimal_primes(py: Python<'_>, ideal: &PyPolynomialIdeal) -> PyResult<Vec<PyPolynomialIdeal>> {
    ideal.minimal_primes(py)
}

/// Compute primary components and their associated primes for a zero-dimensional quotient.
#[pyfunction]
fn zero_dimensional_primary_decomposition(
    py: Python<'_>,
    ideal: &PyPolynomialIdeal,
) -> PyResult<Vec<PyPrimaryComponent>> {
    ideal.zero_dimensional_primary_decomposition(py)
}

/// Generate the full module of syzygies, with one coordinate per input generator.
#[pyfunction]
#[pyo3(signature = (generators, variables, *, parameters=None, domain=None, max_pairs=None, max_work=None, max_differentials=None, max_coefficient_bits=None))]
#[expect(clippy::too_many_arguments, reason = "PyO3 keyword arguments")]
fn multivariate_syzygy_generators(
    py: Python<'_>,
    generators: &Bound<'_, PyAny>,
    variables: &Bound<'_, PyAny>,
    parameters: Option<&Bound<'_, PyAny>>,
    domain: Option<&str>,
    max_pairs: Option<usize>,
    max_work: Option<usize>,
    max_differentials: Option<usize>,
    max_coefficient_bits: Option<u64>,
) -> PyResult<Vec<Vec<PyExpr>>> {
    let variables = exact::symbols(variables)?;
    let parameters = coefficient_parameters(parameters, domain)?;
    let limits = syzygy_limits(max_pairs, max_work, max_differentials, max_coefficient_bits);
    let result = if parameters.is_empty() {
        let generators = exact::polynomials(generators)?;
        py.detach(|| {
            algebra::multivariate_syzygy_generators_with_limits(&generators, &variables, limits)
        })
    } else {
        let generators = exact::exprs(generators)?;
        py.detach(|| {
            algebra::parametric_syzygy_generators_with_limits(
                &generators,
                &variables,
                &parameters,
                limits,
            )
        })
    };
    result
        .map(|vectors| syzygy_exprs(&vectors))
        .map_err(symrs_error)
}

/// Compute a Schreyer resolution of the polynomial-ring quotient.
#[pyfunction]
#[pyo3(signature = (generators, variables, *, parameters=None, domain=None, max_pairs=None, max_work=None, max_differentials=None, max_coefficient_bits=None))]
#[expect(clippy::too_many_arguments, reason = "PyO3 keyword arguments")]
fn schreyer_resolution(
    py: Python<'_>,
    generators: &Bound<'_, PyAny>,
    variables: &Bound<'_, PyAny>,
    parameters: Option<&Bound<'_, PyAny>>,
    domain: Option<&str>,
    max_pairs: Option<usize>,
    max_work: Option<usize>,
    max_differentials: Option<usize>,
    max_coefficient_bits: Option<u64>,
) -> PyResult<PySchreyerResolution> {
    let variables = exact::symbols(variables)?;
    let parameters = coefficient_parameters(parameters, domain)?;
    let limits = syzygy_limits(max_pairs, max_work, max_differentials, max_coefficient_bits);
    let result = if parameters.is_empty() {
        let generators = exact::polynomials(generators)?;
        py.detach(|| algebra::schreyer_resolution_with_limits(&generators, &variables, limits))
    } else {
        let generators = exact::exprs(generators)?;
        py.detach(|| {
            algebra::parametric_schreyer_resolution_with_limits(
                &generators,
                &variables,
                &parameters,
                limits,
            )
        })
    };
    result.map(PySchreyerResolution).map_err(symrs_error)
}

/// Compute the minimal graded Betti table, with degree zero for parameters.
#[pyfunction]
#[pyo3(signature = (generators, variables, *, parameters=None, domain=None, max_pairs=None, max_work=None, max_differentials=None, max_coefficient_bits=None))]
#[expect(clippy::too_many_arguments, reason = "PyO3 keyword arguments")]
fn graded_betti_table(
    py: Python<'_>,
    generators: &Bound<'_, PyAny>,
    variables: &Bound<'_, PyAny>,
    parameters: Option<&Bound<'_, PyAny>>,
    domain: Option<&str>,
    max_pairs: Option<usize>,
    max_work: Option<usize>,
    max_differentials: Option<usize>,
    max_coefficient_bits: Option<u64>,
) -> PyResult<PyGradedBettiTable> {
    let variables = exact::symbols(variables)?;
    let parameters = coefficient_parameters(parameters, domain)?;
    let limits = syzygy_limits(max_pairs, max_work, max_differentials, max_coefficient_bits);
    let result = if parameters.is_empty() {
        let generators = exact::polynomials(generators)?;
        py.detach(|| algebra::graded_betti_table_with_limits(&generators, &variables, limits))
    } else {
        let generators = exact::exprs(generators)?;
        py.detach(|| {
            algebra::parametric_graded_betti_table_with_limits(
                &generators,
                &variables,
                &parameters,
                limits,
            )
        })
    };
    result.map(PyGradedBettiTable).map_err(symrs_error)
}

fn syzygy_limits(
    max_pairs: Option<usize>,
    max_work: Option<usize>,
    max_differentials: Option<usize>,
    max_coefficient_bits: Option<u64>,
) -> SyzygyLimits {
    let mut limits = SyzygyLimits::default();
    if let Some(pairs) = max_pairs {
        limits = limits.with_pairs(pairs);
    }
    if let Some(work) = max_work {
        limits = limits.with_work(work);
    }
    if let Some(differentials) = max_differentials {
        limits = limits.with_differentials(differentials);
    }
    if let Some(bits) = max_coefficient_bits {
        limits = limits.with_max_coefficient_bits(bits);
    }
    limits
}

fn variable_names(variables: &[Symbol]) -> Vec<String> {
    variables
        .iter()
        .map(|variable| variable.name().to_owned())
        .collect()
}

fn polynomial_exprs(polynomials: &[Polynomial]) -> Vec<PyExpr> {
    exact::wrap_exprs(polynomials.iter().map(Polynomial::to_expr))
}

fn syzygy_exprs(vectors: &[Vec<Polynomial>]) -> Vec<Vec<PyExpr>> {
    vectors
        .iter()
        .map(|vector| polynomial_exprs(vector))
        .collect()
}
