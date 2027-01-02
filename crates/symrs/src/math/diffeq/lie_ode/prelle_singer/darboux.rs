//! Eliminate unknown cofactors via the extactic determinant of the polynomial space.

use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::linear::{CanonicalRing, DenseMatrix, ExactDivRing, exact_field, fraction_free};
use symrs_algebra::multivariate_factorization::{
    MultivariateFactorizationLimits, MultivariateFactorizationOutcome,
    factor_multivariate_polynomial_with_limits,
};
use symrs_algebra::{Polynomial, RationalFunctionMatrix};
use symrs_core::check_cancelled;

use super::super::*;

/// An irreducible invariant curve with `D(polynomial) = cofactor * polynomial`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DarbouxPolynomial {
    pub polynomial: Expr,
    pub cofactor: Expr,
}

/// A vanishing extactic determinant signals infinitely many invariant curves.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DarbouxSearch {
    Finite(Vec<DarbouxPolynomial>),
    RationalFirstIntegral(Expr),
}

pub(super) struct VectorField<'a> {
    pub x: &'a Symbol,
    pub y: &'a Symbol,
    n: Expr,
    m: Expr,
    degree: usize,
    omega: &'a Expr,
}

impl<'a> VectorField<'a> {
    pub fn new(omega: &'a Expr, x: &'a Symbol, y: &'a Symbol) -> Result<Self, LieOdeError> {
        validate_symbols(&[x, y])?;
        check_cancelled()?;
        let rhs = RationalFunction::from_expr_algebraic(omega)?;
        let (n, m) = (rhs.denominator(), rhs.numerator());
        if n.variables()
            .iter()
            .chain(m.variables())
            .any(|s| s != x && s != y)
        {
            return Err(LieOdeError::NonRationalCoefficients);
        }
        let degree = total_degree(n, x, y).max(total_degree(m, x, y));
        Ok(Self {
            x,
            y,
            n: n.to_expr(),
            m: m.to_expr(),
            degree,
            omega,
        })
    }

    pub fn divergence(&self) -> Result<Polynomial, LieOdeError> {
        Ok(Polynomial::from_expr(&Expr::add([
            differentiate(&self.n, self.x)?,
            differentiate(&self.m, self.y)?,
        ]))?)
    }

    pub fn integrate(&self, multiplier: Expr) -> Result<LieFirstIntegral, LieOdeError> {
        first_order::from_integrating_factor(self.omega, self.x, self.y, &self.n * multiplier)
    }

    pub fn cofactor_basis(&self) -> Result<Vec<Expr>, LieOdeError> {
        monomials(self.x, self.y, self.degree.saturating_sub(1))
    }

    pub fn search(&self, degree: usize, include_norms: bool) -> Result<DarbouxSearch, LieOdeError> {
        let wronskian = self.extactic_matrix(degree)?;
        let determinant = fraction_free::determinant(&CanonicalRing, &wronskian)?
            .ok_or(LieOdeError::VerificationFailed("square extactic matrix"))?;
        if determinant.is_zero() {
            return self.rational_integral(wronskian);
        }
        // Each invariant factor divides this determinant: take a basis with
        // that factor as its first member; every entry in column one vanishes
        // modulo the factor. The converse needs an exact divisibility test.
        let factors = factor_multivariate_polynomial_with_limits(
            &determinant,
            MultivariateFactorizationLimits::unbounded(),
        )?;
        let MultivariateFactorizationOutcome::Complete(factors) = factors else {
            return Err(LieOdeError::ResourceLimit);
        };
        let mut curves = Vec::new();
        for factor in factors.factors() {
            check_cancelled()?;
            let f = factor.polynomial();
            if !include_norms && total_degree(f, self.x, self.y) > degree {
                continue;
            }
            let polynomial = f.to_expr();
            let df = Polynomial::from_expr(&self.apply(&polynomial)?)?;
            let Some(k) = CanonicalRing.div_exact(&df, f)? else {
                continue;
            };
            if k.mul(f)? != df || total_degree(&k, self.x, self.y) > self.degree.saturating_sub(1) {
                return Err(LieOdeError::VerificationFailed("Darboux cofactor"));
            }
            curves.push(DarbouxPolynomial {
                polynomial,
                cofactor: k.to_expr(),
            });
        }
        Ok(DarbouxSearch::Finite(curves))
    }

    // An inverse integrating factor is itself a Darboux polynomial with
    // known cofactor div D. Before constructing larger extactic matrices,
    // try the linear system D(V) - V div D = 0 on the same polynomial space.
    pub fn inverse_factor(
        &self,
        degree: usize,
        divergence: &Polynomial,
    ) -> Result<Option<Expr>, LieOdeError> {
        let basis = monomials(self.x, self.y, degree)?;
        let div = divergence.to_expr();
        let mut columns = Vec::new();
        for b in &basis {
            check_cancelled()?;
            columns.push(Polynomial::from_expr(&(self.apply(b)? - b * &div))?);
        }
        let Some(kernel) = relations(&columns)?.into_iter().next() else {
            return Ok(None);
        };
        let v = Expr::add(
            basis
                .into_iter()
                .zip(kernel)
                .filter(|(_, c)| !c.is_zero())
                .map(|(b, c)| b * Expr::from_normalized_rational(c)),
        );
        certify_equal(self.apply(&v)?, &v * div, "inverse integrating factor")?;
        Ok(Some(Expr::pow(v, -1)?))
    }

    pub fn apply(&self, f: &Expr) -> Result<Expr, LieOdeError> {
        Ok(derivative(
            f,
            [(self.n.clone(), self.x), (self.m.clone(), self.y)],
        )?)
    }

    fn extactic_matrix(&self, degree: usize) -> Result<DenseMatrix<Polynomial>, LieOdeError> {
        let mut row = monomials(self.x, self.y, degree)?;
        let size = row.len();
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(size.checked_mul(size).ok_or(LieOdeError::ResourceLimit)?)
            .map_err(|_| LieOdeError::ResourceLimit)?;
        for order in 0..size {
            check_cancelled()?;
            for value in &mut row {
                let polynomial = Polynomial::from_expr(value)?;
                if order + 1 < size {
                    *value = self.apply(&polynomial.to_expr())?;
                }
                entries.push(polynomial);
            }
        }
        DenseMatrix::new(size, size, entries).map_err(|_| LieOdeError::ResourceLimit)
    }

    fn rational_integral(
        &self,
        matrix: DenseMatrix<Polynomial>,
    ) -> Result<DarbouxSearch, LieOdeError> {
        // The kernel is D-stable (the first dependent derivative row closes
        // the row span). In reduced column form its pivot rows are constant,
        // so differentiating any basis column gives the zero column.
        let entries = matrix
            .as_slice()
            .iter()
            .cloned()
            .map(RationalFunction::from_polynomial)
            .collect();
        let kernel = RationalFunctionMatrix::new(matrix.rows(), matrix.cols(), entries)?
            .nullspace_basis()?;
        for value in kernel.entries() {
            check_cancelled()?;
            if value.as_rational().is_some() {
                continue;
            }
            let h = value.to_expr()?;
            certify_equal(self.apply(&h)?, Expr::integer(0), "rational first integral")?;
            return Ok(DarbouxSearch::RationalFirstIntegral(
                h.with_conditions(self.omega.domain_conditions().iter().cloned()),
            ));
        }
        Err(LieOdeError::VerificationFailed(
            "nonconstant extactic kernel",
        ))
    }
}

pub(super) fn total_degree(p: &Polynomial, x: &Symbol, y: &Symbol) -> usize {
    p.terms()
        .map(|(powers, _)| {
            p.variables()
                .iter()
                .zip(powers)
                .filter(|(s, _)| *s == x || *s == y)
                .map(|(_, e)| *e as usize)
                .sum()
        })
        .max()
        .unwrap_or(0)
}

pub(super) fn monomials(x: &Symbol, y: &Symbol, degree: usize) -> Result<Vec<Expr>, LieOdeError> {
    let count = degree
        .checked_add(2)
        .and_then(|n| n.checked_mul(n - 1))
        .ok_or(LieOdeError::ResourceLimit)?
        / 2;
    let mut basis = Vec::new();
    basis
        .try_reserve_exact(count)
        .map_err(|_| LieOdeError::ResourceLimit)?;
    for d in 0..=degree {
        check_cancelled()?;
        for j in 0..=d {
            basis.push(
                Expr::mul([Expr::pow(sym(x), d - j)?, Expr::pow(sym(y), j)?]).without_conditions(),
            );
        }
    }
    Ok(basis)
}

/// Right kernel of the monomial coefficient matrix. Symbol names, not the
/// local variable positions of each polynomial, identify common rows.
pub(super) fn relations(columns: &[Polynomial]) -> Result<Vec<Vec<BigRational>>, LieOdeError> {
    let mut rows = BTreeMap::new();
    for (j, p) in columns.iter().enumerate() {
        check_cancelled()?;
        for (powers, c) in p.terms() {
            let key: Vec<_> = p
                .variables()
                .iter()
                .zip(powers)
                .filter(|(_, e)| **e != 0)
                .collect();
            let row = rows
                .entry(key)
                .or_insert_with(|| vec![BigRational::zero(); columns.len()]);
            row[j] = c.clone();
        }
    }
    let matrix = DenseMatrix::new(
        rows.len(),
        columns.len(),
        rows.into_values().flatten().collect(),
    )
    .map_err(|_| LieOdeError::ResourceLimit)?;
    Ok(exact_field::nullspace(&matrix)?)
}
