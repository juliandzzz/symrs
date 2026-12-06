//! Certified finite test sets and specialization guards.

use std::collections::HashMap;
use std::collections::hash_map::Entry;

use symrs::math::real_geometry::formula::{RealFormula, RelationOp};
use symrs::{Polynomial, Symbol};
use symrs_algebra::multivariate_factorization::{
    MultivariateFactorizationOutcome, factor_multivariate_polynomial_with_limits,
};

use super::polynomials::{Work, coefficients, degree_and_column, polynomial_cost};
use super::{Result, VsError};

#[derive(Default)]
pub(super) struct TestSet<'a> {
    atoms: HashMap<&'a Polynomial, Vec<Polynomial>>,
    roots: Vec<Root>,
}

impl<'a> TestSet<'a> {
    pub(super) fn insert(
        &mut self,
        polynomial: &'a Polynomial,
        variable: &Symbol,
        work: &mut Work,
    ) -> Result<()> {
        work.polynomial(polynomial)?;
        let Entry::Vacant(entry) = self.atoms.entry(polynomial) else {
            return Ok(());
        };
        let (degree, column) = degree_and_column(polynomial, variable);
        if degree > 3 {
            return Err(VsError::UnsupportedDegree { degree });
        }
        let parts = coefficients(polynomial, degree, column, work)?;
        if degree == 3 {
            cubic_roots(polynomial, variable, &mut self.roots, work)?;
        } else {
            low_degree_roots(&parts, &mut self.roots, work)?;
        }
        entry.insert(parts);
        Ok(())
    }

    pub(super) fn coefficients(&self, polynomial: &Polynomial) -> &[Polynomial] {
        &self.atoms[polynomial]
    }

    pub(super) fn points(&self) -> impl Iterator<Item = TestPoint<'_>> {
        std::iter::once(TestPoint::NegativeInfinity).chain(
            self.roots
                .iter()
                .flat_map(|root| [TestPoint::At(root), TestPoint::RightOf(root)]),
        )
    }
}

#[derive(Clone, Copy)]
pub(super) enum TestPoint<'a> {
    NegativeInfinity,
    At(&'a Root),
    RightOf(&'a Root),
}

impl<'a> TestPoint<'a> {
    pub(super) fn root(self) -> Option<&'a Root> {
        match self {
            Self::NegativeInfinity => None,
            Self::At(root) | Self::RightOf(root) => Some(root),
        }
    }
}

/// The guarded quotient `(numerator ± sqrt(discriminant)) / denominator`.
pub(super) struct Root {
    pub(super) numerator: Polynomial,
    pub(super) denominator: Polynomial,
    pub(super) radical: Option<Radical>,
    pub(super) guard: RealFormula,
    pub(super) guard_cost: usize,
}

pub(super) struct Radical {
    pub(super) discriminant: Polynomial,
    pub(super) branch: Branch,
}

#[derive(Clone, Copy)]
pub(super) enum Branch {
    Plus,
    Minus,
}

fn low_degree_roots(parts: &[Polynomial], roots: &mut Vec<Root>, work: &mut Work) -> Result<()> {
    match parts {
        [_] => {}
        [c, b] => add_linear(c, b, RealFormula::True, 1, roots, work)?,
        [c, b, a] => {
            let vanishes = work.compare(a, RelationOp::Eq)?;
            add_linear(c, b, vanishes, polynomial_cost(a), roots, work)?;
            add_quadratic(c, b, a, roots, work)?;
        }
        _ => unreachable!("at most quadratic factor"),
    }
    Ok(())
}

fn add_linear(
    constant: &Polynomial,
    leading: &Polynomial,
    prefix: RealFormula,
    prefix_cost: usize,
    roots: &mut Vec<Root>,
    work: &mut Work,
) -> Result<()> {
    if matches!(prefix, RealFormula::False) || leading.is_zero() {
        return Ok(());
    }
    let guard = RealFormula::and_all([prefix, work.compare(leading, RelationOp::Ne)?]);
    work.charge(polynomial_cost(constant).saturating_add(polynomial_cost(leading)))?;
    roots.push(Root {
        numerator: -constant,
        denominator: leading.clone(),
        radical: None,
        guard,
        guard_cost: prefix_cost.saturating_add(polynomial_cost(leading)),
    });
    Ok(())
}

fn add_quadratic(
    c: &Polynomial,
    b: &Polynomial,
    a: &Polynomial,
    roots: &mut Vec<Root>,
    work: &mut Work,
) -> Result<()> {
    let ac = work.mul(a, c)?;
    let four_ac = work.scale(&ac, 4)?;
    let b_squared = work.mul(b, b)?;
    let discriminant = work.sub(&b_squared, &four_ac)?;
    let denominator = work.scale(a, 2)?;
    let guard_cost = polynomial_cost(a).saturating_add(polynomial_cost(&discriminant));
    // The plus branch includes the double root; the minus branch excludes it.
    for (branch, relation) in [
        (Branch::Plus, RelationOp::Ge),
        (Branch::Minus, RelationOp::Gt),
    ] {
        let real = work.compare(&discriminant, relation)?;
        if matches!(real, RealFormula::False) {
            continue;
        }
        let guard = RealFormula::and_all([work.compare(a, RelationOp::Ne)?, real]);
        work.charge(
            polynomial_cost(b)
                .saturating_add(polynomial_cost(&denominator))
                .saturating_add(polynomial_cost(&discriminant)),
        )?;
        roots.push(Root {
            numerator: -b,
            denominator: denominator.clone(),
            radical: Some(Radical {
                discriminant: discriminant.clone(),
                branch,
            }),
            guard,
            guard_cost,
        });
    }
    Ok(())
}

fn cubic_roots(
    polynomial: &Polynomial,
    variable: &Symbol,
    roots: &mut Vec<Root>,
    work: &mut Work,
) -> Result<()> {
    use MultivariateFactorizationOutcome::*;
    let factors =
        match factor_multivariate_polynomial_with_limits(polynomial, work.limits.factorization)? {
            Complete(factors) => factors,
            ResourceExhausted(limit) => {
                return Err(VsError::FactorizationLimit {
                    resource: limit.resource,
                    limit: limit.limit,
                });
            }
            Zero => unreachable!("a cubic is nonzero"),
        };
    for factor in factors.factors() {
        let factor = factor.polynomial();
        work.polynomial(factor)?;
        let (degree, column) = degree_and_column(factor, variable);
        if degree > 2 {
            return Err(VsError::IrreducibleCubic);
        }
        if degree != 0 {
            let parts = coefficients(factor, degree, column, work)?;
            low_degree_roots(&parts, roots, work)?;
        }
    }
    Ok(())
}
