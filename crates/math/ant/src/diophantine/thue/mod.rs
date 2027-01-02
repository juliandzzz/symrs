mod linear_form;
mod reduction;
mod units;

use std::collections::BTreeSet;

use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs_algebra::ball::ComplexBall;
use symrs_algebra::high_precision::BinaryPrecision;

use crate::number_field::{NumberField, units::UnitGroupLimits};
use crate::{AntError, Result};

use crate::number_field::embeddings::Embeddings;
use linear_form::ReductionGeometry;
use units::UnitSystem;

/// Work bounds for the certified Thue solver.
#[derive(Clone, Copy, Debug)]
pub struct ThueLimits {
    precision_bits: u32,
    max_unit_candidates: usize,
    unit_group_limits: UnitGroupLimits,
    max_norm_candidates: usize,
    max_solution_candidates: usize,
}

impl Default for ThueLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl ThueLimits {
    /// Removes candidate budgets, retaining the default working precision.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            precision_bits: 896,
            max_unit_candidates: usize::MAX,
            unit_group_limits: UnitGroupLimits::unbounded(),
            max_norm_candidates: usize::MAX,
            max_solution_candidates: usize::MAX,
        }
    }

    /// Sets the precision of the real and complex embedding arithmetic.
    #[must_use]
    pub const fn with_precision_bits(mut self, bits: u32) -> Self {
        self.precision_bits = bits;
        self
    }

    /// Caps the norm tests when looking for independent units.
    #[must_use]
    pub const fn with_max_unit_candidates(mut self, count: usize) -> Self {
        self.max_unit_candidates = count;
        self
    }

    /// Sets the unit-group budget in signatures with an implemented exact unit basis.
    #[must_use]
    pub const fn with_unit_group_limits(mut self, limits: UnitGroupLimits) -> Self {
        self.unit_group_limits = limits;
        self
    }

    /// Caps the candidate count for the balanced norm equation.
    #[must_use]
    pub const fn with_max_norm_candidates(mut self, count: usize) -> Self {
        self.max_norm_candidates = count;
        self
    }

    /// Caps the number of denominators and coordinate pairs tested.
    #[must_use]
    pub const fn with_max_solution_candidates(mut self, count: usize) -> Self {
        self.max_solution_candidates = count;
        self
    }
}

/// Finds every integral solution to `Σ coefficients[i] x^i y^(d−i) = m`.
/// The degree must be at least three, and `F(x, 1)` must be irreducible over Q.
pub fn solve_thue(coefficients: &[BigInt], m: &BigInt) -> Result<Vec<(BigInt, BigInt)>> {
    solve_thue_with_limits(coefficients, m, ThueLimits::default())
}

/// Certified Thue solver with explicit computational limits. After unimodular
/// reduction, definite forms use exact real-root bounds. Otherwise it solves a norm
/// equation, covers its unit cosets by a bounded balanced box, applies
/// Baker–Wüstholz and exact LLL, then verifies each recovered pair in integers.
/// Failure to certify a complete search returns an error, not partial solutions.
pub fn solve_thue_with_limits(
    coefficients: &[BigInt],
    m: &BigInt,
    limits: ThueLimits,
) -> Result<Vec<(BigInt, BigInt)>> {
    reduction::solve(coefficients, m, limits)
}

struct NormEquation {
    leading: BigInt,
    target: BigInt,
    field: NumberField,
}

impl NormEquation {
    fn new(coefficients: &[BigInt], m: &BigInt) -> Result<Self> {
        let (leading, lower) = coefficients.split_last().expect("validated degree");
        // For θ with monic polynomial a^(d−1)F(t/a, 1),
        // N(a x − θ y) = a^(d−1) F(x,y).
        let mut power = BigInt::one();
        let mut monic = vec![BigInt::one(); coefficients.len()];
        for (scaled, coefficient) in monic[..lower.len()].iter_mut().zip(lower).rev() {
            *scaled = coefficient * &power;
            power *= leading;
        }
        let field = NumberField::new(monic)?;
        Ok(Self {
            leading: leading.clone(),
            target: m * (power / leading),
            field,
        })
    }

    fn solve(&self, limits: ThueLimits) -> Result<Vec<(BigInt, BigInt)>> {
        if self.target.is_zero() {
            return Ok(vec![(BigInt::zero(), BigInt::zero())]);
        }
        let embeddings =
            Embeddings::new(&self.field, BinaryPrecision::new(limits.precision_bits)?)?;
        let roots = embeddings.roots()?;
        let norm = self.target.abs();
        let geometry = ReductionGeometry::new(&roots, &norm)?;
        let units = UnitSystem::find(&self.field, &embeddings, limits)?;
        let representatives =
            units.representatives(&self.field, &embeddings, &norm, limits.max_norm_candidates)?;
        let bound = geometry.bound(&embeddings, &units, &representatives)?;
        self.enumerate(
            &roots,
            &bound,
            &geometry.closest_numerator(),
            limits.max_solution_candidates,
        )
    }

    fn enumerate(
        &self,
        roots: &[ComplexBall],
        y_limit: &BigInt,
        error_numerator: &BigInt,
        mut budget: usize,
    ) -> Result<Vec<(BigInt, BigInt)>> {
        let limit = y_limit
            .to_u64()
            .filter(|&v| u128::from(v) * 2 <= budget as u128)
            .ok_or(AntError::ResourceLimit("Thue reduced denominator bound"))?;
        let degree = u32::try_from(self.field.degree()).expect("bounded field degree");
        let mut solutions = BTreeSet::new();
        let trivial = self.target.abs().nth_root(degree);
        self.check_x(&trivial, &BigInt::zero(), &mut solutions);
        self.check_x(&-trivial, &BigInt::zero(), &mut solutions);
        let uniform = BigRational::from_integer(self.target.abs().nth_root(degree) + 1_u32);
        for positive_y in 1..=limit {
            symrs_core::check_cancelled()?;
            budget = budget
                .checked_sub(1)
                .ok_or(AntError::ResourceLimit("Thue solution candidates"))?;
            let positive_y = BigInt::from(positive_y);
            let error = BigRational::new(error_numerator.clone(), positive_y.pow(degree - 1))
                .min(uniform.clone());
            for root in roots {
                if root.imaginary().abs().lower() * &positive_y > error {
                    continue;
                }
                let mut x = (root.real().lower() * &positive_y - &error)
                    .ceil()
                    .to_integer();
                let hi = (root.real().upper() * &positive_y + &error)
                    .floor()
                    .to_integer();
                while x <= hi {
                    symrs_core::check_cancelled()?;
                    budget = budget
                        .checked_sub(1)
                        .ok_or(AntError::ResourceLimit("Thue solution candidates"))?;
                    self.check_x(&x, &positive_y, &mut solutions);
                    self.check_x(&(-&x), &(-&positive_y), &mut solutions);
                    x += 1_u32;
                }
            }
        }
        Ok(solutions.into_iter().collect())
    }

    fn check_x(&self, scaled_x: &BigInt, y: &BigInt, solutions: &mut BTreeSet<(BigInt, BigInt)>) {
        let (x, remainder) = scaled_x.div_rem(&self.leading);
        if !remainder.is_zero() {
            return;
        }
        let mut y_power = BigInt::one();
        let value =
            self.field
                .polynomial()
                .iter()
                .rev()
                .fold(BigInt::zero(), |state, coefficient| {
                    let next = scaled_x * state + coefficient * &y_power;
                    y_power *= y;
                    next
                });
        if value == self.target {
            solutions.insert((x, y.clone()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thue_complex_cubic() {
        let f = [-2, 0, 0, 1].map(BigInt::from);
        let solutions = solve_thue(&f, &1.into()).unwrap();
        assert_eq!(solutions, integer_pairs([(-1, -1), (1, 0)]));
    }

    #[test]
    fn thue_real_cubics() {
        let f = [-1, -3, 0, 1].map(BigInt::from);
        let s = solve_thue(&f, &1.into()).unwrap();
        assert_eq!(
            s,
            integer_pairs([(-3, 2), (-1, 1), (0, -1), (1, -3), (1, 0), (2, 1)])
        );
        let g = [-1, -2, 1, 1].map(BigInt::from);
        let s = solve_thue(&g, &1.into()).unwrap();
        assert_eq!(
            s,
            integer_pairs([
                (-9, 5),
                (-1, -1),
                (-1, 1),
                (-1, 2),
                (0, -1),
                (1, 0),
                (2, -1),
                (4, -9),
                (5, 4)
            ])
        );
    }

    #[test]
    fn thue_nonmonic_and_totally_imaginary() {
        let f = [-1, 0, 0, 2].map(BigInt::from);
        assert_eq!(
            solve_thue(&f, &1.into()).unwrap(),
            integer_pairs([(0, -1), (1, 1)])
        );
        let g = [1, 0, 0, 0, 1].map(BigInt::from);
        let limits = ThueLimits::default()
            .with_precision_bits(80)
            .with_max_unit_candidates(0);
        assert_eq!(
            solve_thue_with_limits(&g, &1.into(), limits).unwrap(),
            integer_pairs([(-1, 0), (0, -1), (0, 1), (1, 0)])
        );
    }

    fn integer_pairs<const N: usize>(pairs: [(i64, i64); N]) -> [(BigInt, BigInt); N] {
        pairs.map(|(x, y)| (x.into(), y.into()))
    }

    #[test]
    fn thue_rejects_reducibility_even_at_zero() {
        let f = [-1, 0, 0, 1].map(BigInt::from);
        assert!(matches!(
            solve_thue(&f, &BigInt::zero()),
            Err(AntError::InvalidInput(_))
        ));
    }
}
