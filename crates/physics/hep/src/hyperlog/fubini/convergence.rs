//! Bounded absolute-convergence certificates on positive projective Hepp sectors.

use num_bigint::{BigInt, Sign};
use num_traits::{Signed, Zero};
use symrs_algebra::Polynomial;
use symrs_core::Symbol;

use crate::graph::SymanzikPolynomials;

const MAX_PARAMETERS: usize = 6;
const MAX_TERMS_PER_FACTOR: usize = 256;
const MAX_MONOMIAL_TUPLES: usize = 500_000;

/// The homogeneous power product is absolutely integrable in every positive chart.
pub(in crate::hyperlog) struct PositiveSectorCertificate(());

impl SymanzikPolynomials {
    pub(super) fn certify_positive_sectors(
        &self,
        exponents: &[BigInt; 2],
    ) -> Option<PositiveSectorCertificate> {
        let parameters = self.parameters();
        if !(1..=MAX_PARAMETERS).contains(&parameters.len()) {
            return None;
        }
        certify(
            [self.u(), self.f()],
            &parameters.collect::<Vec<_>>(),
            exponents,
        )
    }
}

fn certify(
    components: [&Polynomial; 2],
    parameters: &[&Symbol],
    exponents: &[BigInt; 2],
) -> Option<PositiveSectorCertificate> {
    let factors = components
        .into_iter()
        .zip(exponents)
        .filter(|(_, exponent)| !exponent.is_zero())
        .map(|(polynomial, exponent)| PositiveFactor::new(polynomial, parameters, exponent))
        .collect::<Option<Vec<_>>>()?;
    let projective_degree = factors
        .iter()
        .map(|factor| factor.exponent * factor.degree)
        .sum::<BigInt>();
    if projective_degree != -BigInt::from(parameters.len()) {
        return None;
    }

    let mut order = (0..parameters.len()).collect::<Vec<_>>();
    let mut tuples_left = MAX_MONOMIAL_TUPLES;
    every_sector(&mut order, 0, &mut |sector| {
        sector_is_integrable(sector, &factors, &mut tuples_left)
    })
    .then_some(PositiveSectorCertificate(()))
}

struct PositiveFactor<'a> {
    monomials: Vec<Vec<u32>>,
    degree: u64,
    exponent: &'a BigInt,
}

impl<'a> PositiveFactor<'a> {
    fn new(polynomial: &Polynomial, parameters: &[&Symbol], exponent: &'a BigInt) -> Option<Self> {
        if polynomial.term_count() > MAX_TERMS_PER_FACTOR {
            return None;
        }
        let slots = polynomial
            .variables()
            .iter()
            .map(|variable| {
                parameters
                    .iter()
                    .position(|&parameter| parameter == variable)
            })
            .collect::<Vec<_>>();
        let mut monomials = Vec::new();
        let mut degree = None;
        for (powers, coefficient) in polynomial.terms() {
            if !coefficient.is_positive() {
                return None;
            }
            let mut parameter_powers = vec![0; parameters.len()];
            for (&power, slot) in powers.iter().zip(&slots) {
                if power > 0 {
                    parameter_powers[(*slot)?] = power;
                }
            }
            let total = parameter_powers.iter().copied().map(u64::from).sum();
            if degree.is_some_and(|expected| expected != total) {
                return None;
            }
            degree = Some(total);
            monomials.push(parameter_powers);
        }
        Some(Self {
            monomials,
            degree: degree?,
            exponent,
        })
    }
}

fn every_sector(
    order: &mut [usize],
    fixed: usize,
    check: &mut impl FnMut(&[usize]) -> bool,
) -> bool {
    if fixed == order.len() {
        return check(order);
    }
    for next in fixed..order.len() {
        order.swap(fixed, next);
        let passes = every_sector(order, fixed + 1, check);
        order.swap(fixed, next);
        if !passes {
            return false;
        }
    }
    true
}

fn sector_is_integrable(
    order: &[usize],
    factors: &[PositiveFactor<'_>],
    tuples_left: &mut usize,
) -> bool {
    // Set x[order[0]] = 1 and x[order[j]] = t[1]⋯t[j], with 0 < t[j] < 1.
    // A suffix of length r contributes t[j]^(r−1) to the Jacobian. Every
    // numerator monomial is bounded above by the product of suffix minima,
    // whereas a denominator lower bound uses one actual monomial throughout.
    let tails = order.len() - 1;
    let mut limits = (1..=tails).rev().map(BigInt::from).collect::<Vec<_>>();
    let mut denominators: Vec<Vec<Vec<BigInt>>> = Vec::new();
    for factor in factors {
        let profiles = factor
            .monomials
            .iter()
            .map(|powers| suffix_degrees(powers, order));
        match factor.exponent.sign() {
            Sign::Plus => {
                let minima = profiles
                    .reduce(|mut minima, profile| {
                        for (minimum, degree) in minima.iter_mut().zip(profile) {
                            *minimum = (*minimum).min(degree);
                        }
                        minima
                    })
                    .expect("a positive factor has nonempty support");
                for (limit, minimum) in limits.iter_mut().zip(minima) {
                    *limit += factor.exponent * minimum;
                }
            }
            Sign::Minus => {
                let power = -factor.exponent;
                denominators.push(
                    profiles
                        .map(|profile| profile.into_iter().map(|degree| &power * degree).collect())
                        .collect(),
                );
            }
            Sign::NoSign => unreachable!("zero powers are omitted"),
        }
    }

    let unit = [vec![BigInt::zero(); tails]];
    let u_profiles = denominators.first().map_or(unit.as_slice(), Vec::as_slice);
    let f_profiles = denominators.get(1).map_or(unit.as_slice(), Vec::as_slice);
    for u_profile in u_profiles {
        for f_profile in f_profiles {
            let Some(remaining) = tuples_left.checked_sub(1) else {
                return false;
            };
            *tuples_left = remaining;
            if u_profile
                .iter()
                .zip(f_profile)
                .zip(&limits)
                .all(|((u, f), limit)| u + f < *limit)
            {
                return true;
            }
        }
    }
    false
}

fn suffix_degrees(powers: &[u32], order: &[usize]) -> Vec<u64> {
    let mut degrees = vec![0; order.len() - 1];
    let mut suffix = 0;
    for (degree, &variable) in degrees.iter_mut().zip(&order[1..]).rev() {
        suffix += u64::from(powers[variable]);
        *degree = suffix;
    }
    degrees
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::FeynmanGraph;
    use symrs_core::Expr;

    use crate::hyperlog::fubini::{graph_period_convergence, symbolic_cut_invariant};

    #[test]
    fn certifies_massless_and_massive_euclidean_kites() {
        let exponents = [-1, -1].map(BigInt::from);
        for mass in [0, 1, 3] {
            let kite = FeynmanGraph::massive_kite(Expr::integer(mass), Expr::integer(-2));
            let symanzik = kite.symanzik(symbolic_cut_invariant).unwrap();
            assert!(graph_period_convergence(&symanzik, &exponents).is_some());
        }
    }

    #[test]
    fn does_not_certify_log_divergence_or_symbolic_and_wrong_sign_coefficients() {
        let sunrise = FeynmanGraph::massless_sunrise(Expr::integer(-1));
        let symanzik = sunrise.symanzik(symbolic_cut_invariant).unwrap();
        assert!(graph_period_convergence(&symanzik, &[0, -1].map(BigInt::from)).is_none());
        for invariant in [Expr::symbol("s"), Expr::integer(2)] {
            let kite = FeynmanGraph::massive_kite(Expr::integer(0), invariant);
            let symanzik = kite.symanzik(symbolic_cut_invariant).unwrap();
            assert!(graph_period_convergence(&symanzik, &[-1, -1].map(BigInt::from)).is_none());
        }
    }

    #[test]
    fn only_a_homogeneous_bound_in_every_sector_is_accepted() {
        let [x, y] = ["x", "y"].map(Expr::symbol);
        let numerator = Expr::mul([x.clone(), y.clone()]);
        let denominator = Expr::mul([numerator.clone(), Expr::pow(Expr::add([x, y]), 2).unwrap()]);
        let [u, f] = [numerator, denominator].map(|p| Polynomial::from_expr(&p).unwrap());
        let [x, y] = ["x", "y"].map(Symbol::new);
        assert!(certify([&u, &f], &[&x, &y], &[1, -1].map(BigInt::from)).is_some());
        assert!(certify([&u, &f], &[&x, &y], &[0, -1].map(BigInt::from)).is_none());
    }
}
