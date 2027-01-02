//! Absolute-convergence certificates for homogeneous positive graph kernels.

use num_bigint::{BigInt, Sign};
use num_traits::{Signed, Zero};
use symrs_algebra::Polynomial;
use symrs_core::{Cancelled, Symbol};

use crate::graph::SymanzikPolynomials;

/// Work limits for the independent endpoint proof, not for order search or integration.
/// Exhaustion leaves the original series divergence unresolved.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HyperlogLimits {
    max_convergence_parameters: usize,
    max_convergence_states: usize,
    max_factor_terms: usize,
}

impl Default for HyperlogLimits {
    fn default() -> Self {
        Self {
            max_convergence_parameters: 16,
            max_convergence_states: 500_000,
            max_factor_terms: 256,
        }
    }
}

impl HyperlogLimits {
    /// Removes proof-work budgets. Subset indices and allocations must still fit.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_convergence_parameters: usize::MAX,
            max_convergence_states: usize::MAX,
            max_factor_terms: usize::MAX,
        }
    }

    /// Number of Schwinger parameters before gauge fixing (default 16).
    #[must_use]
    pub const fn with_max_convergence_parameters(mut self, count: usize) -> Self {
        self.max_convergence_parameters = count;
        self
    }

    /// Number of subset ranks for residues, or candidate monomial tuples for mixed kernels.
    #[must_use]
    pub const fn with_max_convergence_states(mut self, count: usize) -> Self {
        self.max_convergence_states = count;
        self
    }

    /// Maximum support per active factor in the mixed-kernel sector proof.
    #[must_use]
    pub const fn with_max_factor_terms(mut self, count: usize) -> Self {
        self.max_factor_terms = count;
        self
    }
}

/// The homogeneous power product is absolutely integrable in every positive chart.
pub(super) struct PositiveSectorCertificate(());

impl SymanzikPolynomials {
    /// Proves absolute convergence of the specified numeric projective kernel.
    /// `None` leaves convergence unknown; it is not evidence of divergence.
    pub(super) fn graph_period_convergence(
        &self,
        exponents: &[BigInt; 2],
        limits: HyperlogLimits,
    ) -> Result<Option<PositiveSectorCertificate>, Cancelled> {
        symrs_core::check_cancelled()?;
        let parameters = self.parameters();
        if !(1..=limits.max_convergence_parameters).contains(&parameters.len()) {
            return Ok(None);
        }
        if exponents[1].is_zero() {
            return self.certify_residue(&exponents[0], limits.max_convergence_states);
        }
        certify(
            [self.u(), self.f()],
            &parameters.collect::<Vec<_>>(),
            exponents,
            limits,
        )
    }

    /// In each ordered sector, greedy basis selection minimizes the U-degree on
    /// *all* nested suffixes simultaneously: U has the cographic matroid bases as
    /// support. For U^(-k), n = k deg U, the Jacobian test for suffix E \ S is
    /// therefore k rank(S) > |S|, for every nonempty proper subset S of E.
    fn certify_residue(
        &self,
        exponent: &BigInt,
        max_states: usize,
    ) -> Result<Option<PositiveSectorCertificate>, Cancelled> {
        let (Ok(n), Ok(k)) = (
            u32::try_from(self.parameters().len()),
            u32::try_from(-exponent),
        ) else {
            return Ok(None);
        };
        let Some(states) = 1usize.checked_shl(n) else {
            return Ok(None);
        };
        if states > max_states || k == 0 || !n.is_multiple_of(k) {
            return Ok(None);
        }
        let u = self.u();
        let Some(slots) = u
            .variables()
            .iter()
            .map(|variable| {
                self.parameters()
                    .position(|parameter| parameter == variable)
            })
            .collect::<Option<Vec<_>>>()
        else {
            return Ok(None);
        };
        let mut rank = Vec::new();
        if !crate::fits_dense_buffer::<u32>(&[states]) || rank.try_reserve_exact(states).is_err() {
            return Ok(None);
        }
        rank.resize(states, 0u32);
        for (powers, _) in u.terms() {
            symrs_core::check_cancelled()?;
            let mut basis = 0usize;
            for (&power, &slot) in powers.iter().zip(&slots) {
                if power != 0 {
                    basis |= 1 << slot;
                }
            }
            rank[basis] = basis.count_ones();
        }
        // Max-plus subset transform: rank(S) = max_B (|B| - |B \ S|).
        // Each bit costs one when dropping a basis element and zero when adding.
        for bit in 0..n {
            let step = 1 << bit;
            for block in rank.chunks_exact_mut(2 * step) {
                let (without, with) = block.split_at_mut(step);
                for (lo, hi) in without.iter_mut().zip(with) {
                    symrs_core::check_cancelled()?;
                    *lo = (*lo).max(hi.saturating_sub(1));
                    *hi = (*hi).max(*lo);
                }
            }
        }
        if rank[states - 1] != n / k {
            return Ok(None);
        }
        for (mask, &value) in rank[1..states - 1].iter().enumerate() {
            symrs_core::check_cancelled()?;
            if k * value <= (mask + 1).count_ones() {
                return Ok(None);
            }
        }
        Ok(Some(PositiveSectorCertificate(())))
    }
}

fn certify(
    components: [&Polynomial; 2],
    parameters: &[&Symbol],
    exponents: &[BigInt; 2],
    limits: HyperlogLimits,
) -> Result<Option<PositiveSectorCertificate>, Cancelled> {
    // Every order consumes at least one tuple. Reject impossible budgets before permuting.
    let mut capacity = limits.max_convergence_states;
    for width in 1..=parameters.len() {
        capacity /= width;
        if capacity == 0 {
            return Ok(None);
        }
    }
    let Some(factors) = components
        .into_iter()
        .zip(exponents)
        .filter(|(_, exponent)| !exponent.is_zero())
        .map(|(polynomial, exponent)| {
            PositiveFactor::new(polynomial, parameters, exponent, limits.max_factor_terms)
        })
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(None);
    };
    let projective_degree = factors
        .iter()
        .map(|factor| factor.exponent * factor.degree)
        .sum::<BigInt>();
    if projective_degree != -BigInt::from(parameters.len()) {
        return Ok(None);
    }

    let mut order = (0..parameters.len()).collect::<Vec<_>>();
    let mut tuples_left = limits.max_convergence_states;
    let passed = every_sector(&mut order, 0, &mut |sector| {
        sector_is_integrable(sector, &factors, &mut tuples_left)
    })?;
    Ok(passed.then_some(PositiveSectorCertificate(())))
}

struct PositiveFactor<'a> {
    monomials: Vec<Vec<u32>>,
    degree: u64,
    exponent: &'a BigInt,
}

impl<'a> PositiveFactor<'a> {
    fn new(
        polynomial: &Polynomial,
        parameters: &[&Symbol],
        exponent: &'a BigInt,
        max_terms: usize,
    ) -> Option<Self> {
        if polynomial.term_count() > max_terms {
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
    check: &mut impl FnMut(&[usize]) -> Result<bool, Cancelled>,
) -> Result<bool, Cancelled> {
    if fixed == order.len() {
        return check(order);
    }
    for next in fixed..order.len() {
        order.swap(fixed, next);
        let passes = every_sector(order, fixed + 1, check)?;
        order.swap(fixed, next);
        if !passes {
            return Ok(false);
        }
    }
    Ok(true)
}

fn sector_is_integrable(
    order: &[usize],
    factors: &[PositiveFactor<'_>],
    tuples_left: &mut usize,
) -> Result<bool, Cancelled> {
    symrs_core::check_cancelled()?;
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
            symrs_core::check_cancelled()?;
            let Some(remaining) = tuples_left.checked_sub(1) else {
                return Ok(false);
            };
            *tuples_left = remaining;
            if u_profile
                .iter()
                .zip(f_profile)
                .zip(&limits)
                .all(|((u, f), limit)| u + f < *limit)
            {
                return Ok(true);
            }
        }
    }
    Ok(false)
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
    use crate::hyperlog::fubini::symbolic_cut_invariant;
    use symrs_core::Expr;

    #[test]
    fn certifies_massless_and_massive_euclidean_kites() {
        let exponents = [-1, -1].map(BigInt::from);
        for mass in [0, 1, 3] {
            let kite = FeynmanGraph::massive_kite(Expr::integer(mass), Expr::integer(-2));
            let symanzik = kite.symanzik(symbolic_cut_invariant).unwrap();
            assert!(
                symanzik
                    .graph_period_convergence(&exponents, HyperlogLimits::default())
                    .unwrap()
                    .is_some()
            );
        }
    }

    #[test]
    fn does_not_certify_log_divergence_or_symbolic_and_wrong_sign_coefficients() {
        let sunrise = FeynmanGraph::massless_sunrise(Expr::integer(-1));
        let symanzik = sunrise.symanzik(symbolic_cut_invariant).unwrap();
        assert!(
            symanzik
                .graph_period_convergence(&[0, -1].map(BigInt::from), HyperlogLimits::default())
                .unwrap()
                .is_none()
        );
        for invariant in [Expr::symbol("s"), Expr::integer(2)] {
            let kite = FeynmanGraph::massive_kite(Expr::integer(0), invariant);
            let symanzik = kite.symanzik(symbolic_cut_invariant).unwrap();
            assert!(
                symanzik
                    .graph_period_convergence(
                        &[-1, -1].map(BigInt::from),
                        HyperlogLimits::default()
                    )
                    .unwrap()
                    .is_none()
            );
        }
    }

    #[test]
    fn only_a_homogeneous_bound_in_every_sector_is_accepted() {
        let [x, y] = ["x", "y"].map(Expr::symbol);
        let numerator = Expr::mul([x.clone(), y.clone()]);
        let denominator = Expr::mul([numerator.clone(), Expr::pow(Expr::add([x, y]), 2).unwrap()]);
        let [u, f] = [numerator, denominator].map(|p| Polynomial::from_expr(&p).unwrap());
        let [x, y] = ["x", "y"].map(Symbol::new);
        assert!(
            certify(
                [&u, &f],
                &[&x, &y],
                &[1, -1].map(BigInt::from),
                HyperlogLimits::default()
            )
            .unwrap()
            .is_some()
        );
        assert!(
            certify(
                [&u, &f],
                &[&x, &y],
                &[0, -1].map(BigInt::from),
                HyperlogLimits::default()
            )
            .unwrap()
            .is_none()
        );
    }
}
