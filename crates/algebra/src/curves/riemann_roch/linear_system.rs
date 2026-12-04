use std::collections::{BTreeMap, BTreeSet};

use num_rational::BigRational;
use num_traits::One;

use super::coordinates::{Coordinates, Exponents};

use super::model::{Branch, RiemannRochCurve, degree_cap};
use super::nullspace::{check_shape, solve};
use super::place::{Divisor, Place};
use crate::RationalFunction;
use crate::curves::CurveError;
use crate::rational::univariate::UniPolynomial;

impl RiemannRochCurve {
    /// Computes a deterministic Q-basis of `L(D)` as ambient rational
    /// function representatives modulo the defining equation.
    pub fn riemann_roch(&self, divisor: &Divisor) -> Result<Vec<RationalFunction>, CurveError> {
        let fibers = self.complete_support(divisor)?;
        let den_degree: i128 = fibers.iter().map(|fiber| fiber.exponent).sum();
        let q = self
            .infinity_branches()
            .iter()
            .map(|branch| {
                let d = i128::from(divisor.coefficient(&branch.place));
                let e = branch.ramification as i128;
                -(-d).div_euclid(e)
            })
            .max()
            .expect("a projective curve meets the infinity line");
        // Pole clearing gives a regular affine numerator. The infinity bound
        // then places it in H⁰(O(den_degree + q)), or its weighted analogue.
        let degree = den_degree + q;
        if degree < 0 {
            return Ok(Vec::new());
        }
        let cap = degree_cap(self.limits) as i128;
        if degree > cap || den_degree > cap {
            return Err(CurveError::LimitExceeded(
                "Riemann–Roch numerator or denominator degree",
            ));
        }
        let degree = degree as usize;
        let monomials = self.monomials(degree)?;
        let mut rows = Vec::new();
        for fiber in &fibers {
            for branch in &fiber.branches {
                let order = fiber.exponent * branch.ramification as i128
                    - i128::from(divisor.coefficient(&branch.place));
                self.constrain(&mut rows, &monomials, degree, &branch.place, order)?;
            }
        }
        for branch in self.infinity_branches() {
            let order =
                q * branch.ramification as i128 - i128::from(divisor.coefficient(&branch.place));
            self.constrain(&mut rows, &monomials, degree, &branch.place, order)?;
        }
        let denominator = common_denominator(&fibers, &self.slope);
        solve(monomials.len(), rows, self.limits.max_matrix_entries)?
            .into_iter()
            .map(|vector| {
                let numerator = Coordinates::new(monomials.iter().copied().zip(vector));
                self.ratio(&numerator, &denominator)
            })
            .collect()
    }

    fn complete_support(&self, divisor: &Divisor) -> Result<Vec<Fiber>, CurveError> {
        let mut unknown: BTreeSet<_> = divisor.terms().map(|(place, _)| place).collect();
        let mut exponents = BTreeMap::<_, i128>::new();
        for (place, coefficient) in divisor.terms() {
            if let Some(value) = place.projection_value() {
                let exponent = exponents.entry(value.clone()).or_default();
                *exponent = (*exponent).max(i128::from(coefficient));
            }
        }
        for fiber in self.node_fibers().collect::<BTreeSet<_>>() {
            // One extra zero at each node forces the pole-cleared numerator into
            // the conductor, even when the original function has a nodal pole.
            *exponents.entry(fiber).or_default() += 1;
        }
        let mut fibers = Vec::new();
        for (value, exponent) in exponents {
            let branches = self.finite_branches(&value)?;
            for branch in &branches {
                unknown.remove(&branch.place);
            }
            fibers.push(Fiber {
                value,
                exponent,
                branches,
            });
        }
        for branch in self.infinity_branches() {
            unknown.remove(&branch.place);
        }
        if !unknown.is_empty() {
            return Err(CurveError::InvalidInput(
                "divisor contains a place not on this curve model",
            ));
        }
        Ok(fibers)
    }

    fn constrain(
        &self,
        rows: &mut Vec<Vec<BigRational>>,
        monomials: &[Exponents],
        degree: usize,
        place: &Place,
        order: i128,
    ) -> Result<(), CurveError> {
        debug_assert!(order >= 0);
        if order == 0 {
            return Ok(());
        }
        if order > self.limits.max_jet_order as i128 {
            return Err(CurveError::LimitExceeded("Riemann–Roch jet order"));
        }
        let order = order as usize;
        let residue_degree = place.degree();
        let height = rows
            .len()
            .saturating_add(order.saturating_mul(residue_degree));
        check_shape(monomials.len(), height, self.limits.max_matrix_entries)?;
        let columns = self.local_chart(place).columns(monomials, degree, order)?;
        for n in 0..order {
            for k in 0..residue_degree {
                rows.push(
                    columns
                        .iter()
                        .map(|column| column[n].coefficient(k))
                        .collect(),
                );
            }
        }
        Ok(())
    }
}

#[derive(Debug)]
struct Fiber {
    value: BigRational,
    exponent: i128,
    branches: Vec<Branch>,
}

fn common_denominator(fibers: &[Fiber], slope: &BigRational) -> Coordinates {
    let denominator: UniPolynomial = fibers
        .iter()
        .flat_map(|fiber| {
            let factor = UniPolynomial::from_coefficients([-&fiber.value, BigRational::one()]);
            std::iter::repeat_n(factor, fiber.exponent as usize)
        })
        .product();
    Coordinates::new(
        denominator
            .coefficients()
            .iter()
            .cloned()
            .enumerate()
            .map(|(i, coefficient)| ([i, 0], coefficient)),
    )
    .shear(slope)
}
