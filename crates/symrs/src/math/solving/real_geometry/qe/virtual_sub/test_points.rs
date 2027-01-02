//! Finite sections and the adjacent open sectors of a real fiber.
use super::{VsError, VsLimits, roots::Root};
use crate::math::solving::real_geometry::formula::{Matrix, RelationOp};
use crate::math::solving::real_geometry::limits::{GeometryError, Work};
use crate::math::solving::real_geometry::polynomials::{coefficients, degree};
use crate::{Polynomial, Symbol};
use std::collections::{BTreeMap, HashMap, hash_map::Entry};
use symrs_algebra::multivariate_factorization::{
    MultivariateFactorizationOutcome, factor_multivariate_polynomial_with_limits,
};

#[derive(Default)]
pub(super) struct TestSet<'a> {
    atoms: HashMap<&'a Polynomial, BTreeMap<u32, Polynomial>>,
    sections: Vec<Section>,
}
struct Section {
    root: Root,
    guard: Matrix,
}

#[derive(Clone, Copy)]
pub(super) enum TestPoint<'a> {
    NegativeInfinity,
    At(&'a Root, bool),
    RightOf(&'a Root, bool),
}

impl<'a> TestSet<'a> {
    pub(super) fn cache(
        &mut self,
        polynomial: &'a Polynomial,
        variable: &Symbol,
        work: &mut Work,
    ) -> Result<bool, GeometryError> {
        work.step(polynomial.term_count().max(1))?;
        let Entry::Vacant(entry) = self.atoms.entry(polynomial) else {
            return Ok(false);
        };
        work.validate_polynomial(polynomial)?;
        entry.insert(coefficients(polynomial, variable));
        Ok(true)
    }

    pub(super) fn insert_low_degree(
        &mut self,
        polynomial: &'a Polynomial,
        variable: &Symbol,
        work: &mut Work,
    ) -> Result<(), GeometryError> {
        if self.cache(polynomial, variable, work)? {
            add_sections(&self.atoms[polynomial], &mut self.sections, work)?;
        }
        Ok(())
    }

    pub(super) fn insert(
        &mut self,
        polynomial: &'a Polynomial,
        variable: &Symbol,
        limits: VsLimits,
        work: &mut Work,
    ) -> super::Result<()> {
        if !self.cache(polynomial, variable, work)? {
            return Ok(());
        }
        let parts = &self.atoms[polynomial];
        match parts.last_key_value().map_or(0, |(&d, _)| d) {
            0..=2 => add_sections(parts, &mut self.sections, work)?,
            3 => self.cubic_roots(polynomial, variable, limits, work)?,
            degree => return Err(VsError::UnsupportedDegree { degree }),
        }
        Ok(())
    }

    pub(super) fn coefficients(&self, polynomial: &Polynomial) -> &BTreeMap<u32, Polynomial> {
        &self.atoms[polynomial]
    }

    pub(super) fn points(&self) -> impl Iterator<Item = (TestPoint<'_>, Option<&Matrix>)> {
        std::iter::once((TestPoint::NegativeInfinity, None)).chain(self.sections.iter().flat_map(
            |section| {
                section.root.branches().iter().flat_map(move |&minus| {
                    [
                        TestPoint::At(&section.root, minus),
                        TestPoint::RightOf(&section.root, minus),
                    ]
                    .map(|point| (point, Some(&section.guard)))
                })
            },
        ))
    }

    fn cubic_roots(
        &mut self,
        polynomial: &Polynomial,
        variable: &Symbol,
        limits: VsLimits,
        work: &mut Work,
    ) -> super::Result<()> {
        use MultivariateFactorizationOutcome::*;
        let factors =
            match factor_multivariate_polynomial_with_limits(polynomial, limits.factorization)? {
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
            work.step(factor.term_count())?;
            work.validate_polynomial(factor)?;
            if degree(factor, variable) > 2 {
                return Err(VsError::IrreducibleCubic);
            }
            add_sections(&coefficients(factor, variable), &mut self.sections, work)?;
        }
        Ok(())
    }
}

fn add_sections(
    parts: &BTreeMap<u32, Polynomial>,
    sections: &mut Vec<Section>,
    work: &mut Work,
) -> Result<(), GeometryError> {
    use RelationOp::{Eq, Ge, Ne};
    let zero = Polynomial::zero();
    let c = parts.get(&0).unwrap_or(&zero);
    let b = parts.get(&1).unwrap_or(&zero);
    let a = parts.get(&2).unwrap_or(&zero);
    if !b.is_zero() {
        let guard = Matrix::and_all([Matrix::atom(a.clone(), Eq), Matrix::atom(b.clone(), Ne)]);
        if !matches!(guard, Matrix::Constant(false)) {
            sections.push(Section {
                root: Root::linear(b, c),
                guard,
            });
        }
    }
    if !a.is_zero() {
        let root = Root::quadratic(a, b, c, work)?;
        let rad = root.radicand.as_ref().expect("quadratic root");
        let guard = Matrix::and_all([Matrix::atom(a.clone(), Ne), Matrix::atom(rad.clone(), Ge)]);
        if !matches!(guard, Matrix::Constant(false)) {
            sections.push(Section { root, guard });
        }
    }
    Ok(())
}
