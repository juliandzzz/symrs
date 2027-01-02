//! Saturation in the principal ideal ring (Q[a]/m)[t] for irreducible m.

use std::collections::BTreeMap;

use num_traits::Zero;
use symrs_core::check_cancelled;

use super::error::CommutativeAlgebraError as Error;
use crate::ideal::ideals::{GradedIdeal, ModuleIdealLimits};
use crate::parametric::sparse::{join_variable, split_variable};
use crate::polynomial::canonical_support;
use crate::{
    AlgExtElem, AlgebraicExtension, Expr, ExtensionError, FactorizationLimits, GroebnerBasis,
    GroebnerLimits, Polynomial, PolynomialConversionError, PolynomialError, Symbol, UniPolynomial,
};

pub(super) fn saturate_over_field(
    ideal: &GradedIdeal,
    factor: &Polynomial,
    limits: ModuleIdealLimits,
) -> Result<Option<GradedIdeal>, Error> {
    let mut candidates = Vec::new();
    for alpha in ideal.coordinate_symbols() {
        check_cancelled()?;
        if let Some(modulus) = coefficient_ideal(ideal, alpha, limits.groebner)?
            && let Some(m) = modulus.univariate_eliminant(alpha)
        {
            let degree = m.terms().next_back().expect("nonzero modulus").0[0];
            // A multiple of a of degree > 1 is reducible, even if very sparse.
            if degree == 1 || m.terms().next().is_some_and(|(powers, _)| powers[0] == 0) {
                candidates.push((degree, alpha, modulus));
            }
        }
    }
    // A pure t-polynomial may itself have very high degree. Try the smallest
    // extension first, before allocating any dense power basis.
    candidates.sort_by_key(|&(degree, _, _)| degree);
    for (_, alpha, modulus) in candidates {
        check_cancelled()?;
        let m = modulus
            .principal_generator()
            .expect("nonzero coefficient ideal");
        let Some(field) = certified_field(m, alpha, limits.groebner)? else {
            continue;
        };
        let f = modulus.normal_form(factor)?;
        if f.is_zero() {
            return Ok(Some(ideal.derive([Polynomial::one()], limits)?));
        }
        let mut images = Vec::new();
        for generator in ideal.presentation() {
            check_cancelled()?;
            let image = modulus.normal_form(generator)?;
            if !image.is_zero() {
                images.push(image);
            }
        }
        if images.is_empty() {
            return Ok(Some(ideal.derive([m.clone()], limits)?));
        }
        let mut variables = images
            .iter()
            .chain([&f])
            .flat_map(Polynomial::variables)
            .filter(|&v| v != alpha);
        let Some(t) = variables.next() else {
            // A nonzero generator in the coefficient field is invertible.
            return Ok(Some(ideal.derive([Polynomial::one()], limits)?));
        };
        if variables.any(|v| v != t) {
            continue;
        }
        let mut work = FieldWork {
            limits: limits.groebner,
            steps: 0,
        };
        let mut g = Sparse::default();
        for image in &images {
            let next = Sparse::lift(image, t, alpha, &field)?;
            g = work.gcd(g, next)?;
        }
        let f = Sparse::lift(&f, t, alpha, &field)?;
        let residual = work.strip(g, f)?;
        if residual.degree() == Some(0) {
            return Ok(Some(ideal.derive([Polynomial::one()], limits)?));
        }
        return Ok(Some(
            ideal.derive([m.clone(), residual.lower(t, alpha)?], limits)?,
        ));
    }
    Ok(None)
}

fn certified_field(
    m: &Polynomial,
    alpha: &Symbol,
    limits: GroebnerLimits,
) -> Result<Option<AlgebraicExtension>, Error> {
    let dense = match UniPolynomial::from_polynomial(m, alpha, usize::MAX) {
        Ok(value) => value,
        Err(PolynomialConversionError::DegreeLimit { .. }) => return Ok(None),
        Err(PolynomialConversionError::VariableMismatch(_)) => {
            return Err(Error::Invariant("coefficient ideal is not univariate"));
        }
    };
    let certification =
        FactorizationLimits::unbounded().with_max_coefficient_bits(limits.max_coefficient_bits);
    match AlgebraicExtension::new_with_limits(
        dense.into_coefficients(),
        Expr::symbol(alpha.name()),
        certification,
    ) {
        Ok(field) => Ok(Some(field)),
        Err(ExtensionError::ReducibleMinimalPolynomial) => Ok(None),
        Err(error) => Err(error.into()),
    }
}

// A univariate row of the reduced basis already generates the contraction:
// every leading monomial dividing a pure power must itself be a pure power.
// Otherwise take the monic GCD of the univariate inputs in Q[a].
fn coefficient_ideal(
    ideal: &GradedIdeal,
    alpha: &Symbol,
    limits: GroebnerLimits,
) -> Result<Option<GroebnerBasis>, Error> {
    let mut rows = Vec::new();
    if let Some(eliminant) = ideal.univariate_eliminant(alpha) {
        rows.push(eliminant);
    } else {
        for p in ideal.presentation() {
            check_cancelled()?;
            if !p.is_zero() && UniPolynomial::sparse_degree(p, alpha).is_ok() {
                rows.push(canonical_support(p.clone()));
            }
        }
    }
    if rows.is_empty() {
        return Ok(None);
    }
    Ok(Some(GroebnerBasis::compute_with_limits(rows, limits)?))
}

// Use sparse powers even for the intermediate square, whose degree can be
// twice an input u32 degree. Count rational coordinates, not just t-powers.
#[derive(Clone, Default)]
struct Sparse {
    terms: BTreeMap<u64, AlgExtElem>,
    coordinates: usize,
}

impl Sparse {
    fn lift(
        p: &Polynomial,
        t: &Symbol,
        alpha: &Symbol,
        field: &AlgebraicExtension,
    ) -> Result<Self, Error> {
        let mut terms = BTreeMap::new();
        for (power, c) in split_variable::<u64>(p, t)? {
            check_cancelled()?;
            let reduced = UniPolynomial::from_polynomial(&c, alpha, field.degree() - 1)
                .map_err(|_| Error::Invariant("unreduced number-field coefficient"))?;
            terms.insert(power, field.from_coefficients(reduced.into_coefficients()));
        }
        Ok(Self {
            terms,
            coordinates: p.term_count(),
        })
    }

    fn lower(self, t: &Symbol, alpha: &Symbol) -> Result<Polynomial, Error> {
        let mut coefficients = BTreeMap::new();
        for (power, c) in self.terms {
            check_cancelled()?;
            let power = u32::try_from(power).map_err(|_| PolynomialError::ExponentOverflow)?;
            coefficients.insert(power, c.power_basis().to_polynomial(alpha));
        }
        Ok(join_variable(coefficients, t)?)
    }

    fn degree(&self) -> Option<u64> {
        self.terms.last_key_value().map(|(&degree, _)| degree)
    }

    fn monic(self, limits: GroebnerLimits) -> Result<Self, Error> {
        let Some((_, leading)) = self.terms.last_key_value() else {
            return Ok(self);
        };
        if leading.is_one() {
            return Ok(self);
        }
        let inverse = leading.inverse()?;
        check_bits(&inverse, limits)?;
        let mut result = Self::default();
        for (power, c) in self.terms {
            result.accumulate(power, c.mul(&inverse)?, limits)?;
        }
        Ok(result)
    }

    fn accumulate(
        &mut self,
        degree: u64,
        mut c: AlgExtElem,
        limits: GroebnerLimits,
    ) -> Result<(), Error> {
        check_cancelled()?;
        check_bits(&c, limits)?;
        if let Some(old) = self.terms.remove(&degree) {
            self.coordinates -= weight(&old);
            c = old.add(&c)?;
            check_bits(&c, limits)?;
        }
        if !c.is_zero() {
            let limit = limits.max_terms_per_polynomial;
            self.coordinates = self
                .coordinates
                .checked_add(weight(&c))
                .filter(|&n| n <= limit)
                .ok_or(Error::Limit {
                    resource: "field saturation terms",
                    limit,
                })?;
            self.terms.insert(degree, c);
        }
        Ok(())
    }
}

fn weight(c: &AlgExtElem) -> usize {
    c.power_basis()
        .coefficients()
        .iter()
        .filter(|v| !v.is_zero())
        .count()
}

fn check_bits(c: &AlgExtElem, limits: GroebnerLimits) -> Result<(), Error> {
    if c.coefficient_bits() > limits.max_coefficient_bits {
        return Err(Error::Limit {
            resource: "field saturation coefficient bits",
            limit: usize::try_from(limits.max_coefficient_bits).unwrap_or(usize::MAX),
        });
    }
    Ok(())
}

struct FieldWork {
    limits: GroebnerLimits,
    steps: usize,
}

impl FieldWork {
    fn strip(&mut self, mut residual: Sparse, factor: Sparse) -> Result<Sparse, Error> {
        let mut common = self.gcd(residual.clone(), factor)?;
        while common.degree() > Some(0) {
            check_cancelled()?;
            let mut quotient = Sparse::default();
            let remainder = self.divide_monic(residual, &common, Some(&mut quotient))?;
            if !remainder.terms.is_empty() {
                return Err(ExtensionError::InexactDivision.into());
            }
            residual = quotient;
            if residual.degree() == Some(0) {
                break;
            }
            // Double the multiplicity removed at each step.
            let mut square = Sparse::default();
            for (&i, a) in &common.terms {
                for (&j, b) in &common.terms {
                    square.accumulate(i + j, a.mul(b)?, self.limits)?;
                }
            }
            common = self.gcd(residual.clone(), square)?;
        }
        Ok(residual)
    }

    fn gcd(&mut self, mut a: Sparse, mut b: Sparse) -> Result<Sparse, Error> {
        while !b.terms.is_empty() {
            check_cancelled()?;
            // A monomial only shares the order at zero. Avoid reducing a huge
            // power one degree at a time against a low-degree polynomial.
            if b.terms.len() == 1 || a.terms.len() == 1 {
                let (&order, c) = b.terms.first_key_value().expect("nonzero polynomial");
                let power = a
                    .terms
                    .first_key_value()
                    .map_or(order, |(&i, _)| i.min(order));
                return Ok(Sparse {
                    terms: BTreeMap::from([(power, c.field().one())]),
                    coordinates: 1,
                });
            }
            b = b.monic(self.limits)?;
            let remainder = self.divide_monic(a, &b, None)?;
            (a, b) = (b, remainder);
        }
        Ok(a)
    }

    fn divide_monic(
        &mut self,
        mut dividend: Sparse,
        divisor: &Sparse,
        mut quotient: Option<&mut Sparse>,
    ) -> Result<Sparse, Error> {
        let degree = divisor.degree().expect("nonzero monic divisor");
        while dividend.degree() >= Some(degree) {
            check_cancelled()?;
            if self.steps == self.limits.max_reduction_steps {
                return Err(Error::Limit {
                    resource: "field saturation reduction steps",
                    limit: self.steps,
                });
            }
            self.steps += 1;
            let (power, lead) = dividend.terms.pop_last().expect("nonempty dividend");
            dividend.coordinates -= weight(&lead);
            let shift = power - degree;
            for (&exponent, c) in divisor.terms.range(..degree) {
                dividend.accumulate(shift + exponent, lead.mul(c)?.neg(), self.limits)?;
            }
            if let Some(q) = &mut quotient {
                q.accumulate(shift, lead, self.limits)?;
            }
        }
        Ok(dividend)
    }
}
