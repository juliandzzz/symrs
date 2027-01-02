//! Direct BKK certificates for triangular systems.

use symrs_algebra::ball::{ComplexBall, RealBall, certify_polynomial_roots};
use symrs_algebra::{Polynomial, UniPolynomial};
use symrs_core::{Symbol, check_cancelled};

use super::super::polynomial_solver::triangular::{Pivot, polynomial_order};
use super::{CertifiedRoot, HomotopyError, HomotopyLimits, OrderedSystem, Result};

impl OrderedSystem {
    pub(super) fn triangular_roots(
        &self,
        polynomials: &[Polynomial],
        variables: &[Symbol],
        limits: HomotopyLimits,
    ) -> Result<Option<Vec<CertifiedRoot>>> {
        let Some(pivots) = polynomial_order(polynomials, variables)? else {
            return Ok(None);
        };
        // Each Newton polytope lies in the span of the first i axes in pivot
        // order. Projecting out the first axis successively multiplies mixed
        // volume by the width along each new axis. Require zero lower degrees.
        for pivot in &pivots {
            check_cancelled()?;
            let support = &self.supports[pivot.row];
            if !support.iter().any(|point| point[pivot.column] == 0) {
                return Ok(None);
            }
            // General higher-degree isolation needs exact rational coefficients;
            // linear and quadratic formulas also enclose interval coefficients.
            if pivot.degree > 2
                && UniPolynomial::sparse_degree(&polynomials[pivot.row], &variables[pivot.column])
                    .is_err()
            {
                return Ok(None);
            }
        }
        let count = pivots
            .iter()
            .try_fold(1usize, |n, pivot| {
                n.checked_mul(pivot.degree as usize)
                    .filter(|&n| n <= limits.max_paths)
            })
            .ok_or(HomotopyError::ResourceLimit("paths"))?;
        let precision = limits.precision();
        let mut points = vec![vec![ComplexBall::zero(precision); variables.len()]];
        for pivot in pivots {
            check_cancelled()?;
            let mut next = Vec::new();
            next.try_reserve_exact(points.len() * pivot.degree as usize)
                .map_err(|_| HomotopyError::ResourceLimit("root allocation"))?;
            let independent = if pivot.degree > 2 {
                let polynomial = UniPolynomial::from_polynomial(
                    &polynomials[pivot.row],
                    &variables[pivot.column],
                    usize::MAX,
                )
                .map_err(|_| HomotopyError::ResourceLimit("univariate polynomial"))?;
                Some(certify_polynomial_roots(&polynomial, precision)?)
            } else {
                None
            };
            for mut point in points {
                check_cancelled()?;
                let mut roots = match &independent {
                    Some(roots) => roots.clone(),
                    None => self.low_degree_roots(&pivot, &point)?,
                };
                // Disjoint siblings separate all descendant tuples; attaining
                // each fiber degree also proves a nonsingular triangular Jacobian.
                if roots.len() != pivot.degree as usize
                    || roots.iter().any(ComplexBall::contains_zero)
                {
                    return Err(HomotopyError::Ball(
                        symrs_algebra::ball::Error::NoCertificate,
                    ));
                }
                let last = roots.pop().expect("positive pivot degree");
                for root in roots {
                    check_cancelled()?;
                    point[pivot.column] = root;
                    next.push(point.clone());
                }
                point[pivot.column] = last;
                next.push(point);
            }
            points = next;
        }
        debug_assert_eq!(points.len(), count);
        Ok(Some(points.into_iter().map(CertifiedRoot).collect()))
    }

    fn low_degree_roots(&self, pivot: &Pivot, point: &[ComplexBall]) -> Result<Vec<ComplexBall>> {
        let precision = point[pivot.column].precision();
        let support = &self.supports[pivot.row];
        let coefficients = &self.coefficients[pivot.row];
        // Normalize before interval evaluation: small common rational factors
        // should not round the leading coefficient across zero.
        let leading = support
            .iter()
            .position(|powers| powers[pivot.column] == pivot.degree)
            .expect("constant nonzero initial");
        let mut lower = [ComplexBall::zero(precision), ComplexBall::zero(precision)];
        for (powers, coefficient) in support.iter().zip(coefficients) {
            check_cancelled()?;
            let degree = powers[pivot.column];
            if degree == pivot.degree {
                continue;
            }
            let coefficient = coefficient / &coefficients[leading];
            let mut term = ComplexBall::from_real(RealBall::from_rational(&coefficient, precision));
            for (i, &exponent) in powers.iter().enumerate() {
                if i != pivot.column && exponent != 0 {
                    term = term.mul(&point[i].checked_pow_u32(exponent)?);
                }
            }
            let c = &mut lower[degree as usize];
            *c = c.add(&term);
        }
        let [c, b] = lower;
        if pivot.degree == 1 {
            return Ok(vec![c.neg()]);
        }
        let center = b.neg().div(&ComplexBall::from_real(RealBall::from_integer(
            2, precision,
        )))?;
        let delta = center.square().sub(&c).sqrt();
        let roots = vec![center.sub(&delta), center.add(&delta)];
        if !roots[0].disjoint(&roots[1]) {
            return Err(HomotopyError::OverlappingRoots);
        }
        Ok(roots)
    }
}
