//! Gröbner bases with squarefree masks or sparse exponent vectors.

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use symrs_algebra::modular::finite_field::PrimeField;
use symrs_crypto::boolean_gb::{
    BooleanGroebnerBasis, BooleanPoly, FqGroebnerBasis, FqPolynomial, GroebnerError, GroebnerLimits,
};

use crate::core::latex::inline_math;
use crate::support::symrs_error;

pub(super) const DEFAULT_GROEBNER_WORK: usize = 1_000_000;

type Terms = Vec<(Vec<u64>, u64)>;

/// A basis of a Boolean ideal; the equations x_i² = x_i are implicit.
#[pyclass(frozen, name = "BooleanGroebnerBasis", module = "symrs.crypto")]
pub(super) struct PyBooleanGroebnerBasis {
    basis: BooleanGroebnerBasis,
    variables: usize,
}

/// A basis over F_p in graded reverse lexicographic monomial order.
#[pyclass(frozen, name = "FqGroebnerBasis", module = "symrs.crypto")]
pub(super) struct PyFqGroebnerBasis {
    basis: FqGroebnerBasis,
    field: PrimeField,
    variables: usize,
}

#[pymethods]
impl PyBooleanGroebnerBasis {
    /// Each generator is a sequence of masks: bit i denotes x_i, and mask 0 denotes 1.
    #[new]
    #[pyo3(signature = (variables, generators, *, max_work=DEFAULT_GROEBNER_WORK))]
    fn new(
        py: Python<'_>,
        variables: usize,
        generators: Vec<Vec<u64>>,
        max_work: usize,
    ) -> PyResult<Self> {
        let basis = py
            .detach(|| {
                let generators = generators
                    .iter()
                    .map(|masks| BooleanPoly::from_monomials(variables, masks))
                    .collect::<Result<Vec<_>, _>>()?;
                BooleanGroebnerBasis::compute(variables, &generators, GroebnerLimits::new(max_work))
            })
            .map_err(groebner_error)?;
        Ok(Self { basis, variables })
    }

    /// The basis rows as masks, excluding the implicit Boolean equations.
    #[getter]
    fn polynomials(&self, py: Python<'_>) -> Vec<Vec<u64>> {
        py.detach(|| self.basis.polynomials().iter().map(boolean_masks).collect())
    }

    /// Return whether the ideal contains one.
    #[getter]
    fn is_unit(&self) -> bool {
        self.basis.is_unit()
    }

    fn _repr_latex_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let polynomials = self.basis.polynomials().iter().map(|poly| {
                poly.monomials()
                    .map(|mask| {
                        let powers = (0..u64::BITS)
                            .filter_map(|i| (mask & (1_u64 << i) != 0).then_some((i as usize, 1)));
                        term_latex(1, powers)
                    })
                    .collect::<Vec<_>>()
                    .join(" + ")
            });
            let basis = basis_latex(polynomials);
            inline_math(&format!(
                r"{basis}\quad (x_i^2 = x_i,\ x_i \in \mathbb{{F}}_2)"
            ))
        })
    }

    /// Return the normal form of a polynomial supplied as monomial masks.
    #[pyo3(signature = (masks, *, max_work=DEFAULT_GROEBNER_WORK))]
    fn reduce(&self, py: Python<'_>, masks: Vec<u64>, max_work: usize) -> PyResult<Vec<u64>> {
        py.detach(|| {
            let polynomial = BooleanPoly::from_monomials(self.variables, &masks)?;
            let normal = self
                .basis
                .reduce(&polynomial, GroebnerLimits::new(max_work))?;
            Ok(boolean_masks(&normal))
        })
        .map_err(groebner_error)
    }
}

#[pymethods]
impl PyFqGroebnerBasis {
    /// Each generator is a sequence of (exponent_vector, unsigned_coefficient) pairs.
    #[new]
    #[pyo3(signature = (characteristic, variables, generators, *, max_work=DEFAULT_GROEBNER_WORK))]
    fn new(
        py: Python<'_>,
        characteristic: u64,
        variables: usize,
        generators: Vec<Terms>,
        max_work: usize,
    ) -> PyResult<Self> {
        let field = PrimeField::new(characteristic).map_err(symrs_error)?;
        let basis = py
            .detach(move || {
                let generators = generators
                    .into_iter()
                    .map(|terms| FqPolynomial::new(field, variables, terms))
                    .collect::<Result<Vec<_>, _>>()?;
                FqGroebnerBasis::compute(
                    field,
                    variables,
                    &generators,
                    GroebnerLimits::new(max_work),
                )
            })
            .map_err(groebner_error)?;
        Ok(Self {
            basis,
            field,
            variables,
        })
    }

    /// Monic basis rows, each in descending monomial order.
    #[getter]
    fn polynomials(&self, py: Python<'_>) -> Vec<Terms> {
        py.detach(|| self.basis.polynomials().map(fq_terms).collect())
    }

    /// Return whether the ideal contains one.
    #[getter]
    fn is_unit(&self) -> bool {
        self.basis.is_unit()
    }

    fn _repr_latex_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let polynomials = self.basis.polynomials().map(|poly| {
                poly.terms()
                    .map(|(powers, coefficient)| {
                        term_latex(coefficient, powers.iter().copied().enumerate())
                    })
                    .collect::<Vec<_>>()
                    .join(" + ")
            });
            let basis = basis_latex(polynomials);
            let p = self.field.characteristic();
            inline_math(&format!(
                r"{basis}\quad (\text{{over }}\mathbb{{F}}_{{{p}}})"
            ))
        })
    }

    /// Return the normal form; this ring does not include field equations x_i^p = x_i.
    #[pyo3(signature = (terms, *, max_work=DEFAULT_GROEBNER_WORK))]
    fn reduce(&self, py: Python<'_>, terms: Terms, max_work: usize) -> PyResult<Terms> {
        py.detach(move || {
            let polynomial = FqPolynomial::new(self.field, self.variables, terms)?;
            let normal = self
                .basis
                .reduce(&polynomial, GroebnerLimits::new(max_work))?;
            Ok(fq_terms(&normal))
        })
        .map_err(groebner_error)
    }
}

pub(super) fn groebner_error(error: GroebnerError) -> PyErr {
    match error {
        GroebnerError::WorkLimit { .. } => PyRuntimeError::new_err(error.to_string()),
        _ => symrs_error(error),
    }
}

fn boolean_masks(poly: &BooleanPoly) -> Vec<u64> {
    poly.monomials().collect()
}

fn fq_terms(poly: &FqPolynomial) -> Terms {
    poly.terms()
        .map(|(powers, coefficient)| (powers.to_vec(), coefficient))
        .collect()
}

fn basis_latex(polynomials: impl Iterator<Item = String>) -> String {
    let polynomials = polynomials.collect::<Vec<_>>();
    if polynomials.is_empty() {
        r"\varnothing".to_owned()
    } else {
        format!(r"\left\{{{}\right\}}", polynomials.join(",\\; "))
    }
}

fn term_latex(coefficient: u64, powers: impl Iterator<Item = (usize, u64)>) -> String {
    let monomial = powers
        .filter_map(|(i, exponent)| match exponent {
            0 => None,
            1 => Some(format!(r"x_{{{i}}}")),
            _ => Some(format!(r"x_{{{i}}}^{{{exponent}}}")),
        })
        .collect::<Vec<_>>()
        .join("");
    if monomial.is_empty() {
        coefficient.to_string()
    } else if coefficient == 1 {
        monomial
    } else {
        format!("{coefficient}{monomial}")
    }
}
