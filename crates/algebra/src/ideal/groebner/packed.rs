use std::cmp::Ordering;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use super::{
    GroebnerBasisError, GroebnerLimits, GroebnerResource, GroebnerStats, MonomialOrder,
    resource_error,
};
use crate::{Monomial, PackedMonomial, Polynomial, PolynomialError, Symbol};

type Terms = Vec<(PackedMonomial, BigInt)>;

/// A primitive integer representative of a monic basis element.
#[derive(Clone, PartialEq, Eq)]
pub(super) struct BasisRow {
    terms: Terms,
    sugar: u64,
    order: MonomialOrder,
}

/// An exact polynomial with a common positive denominator, not necessarily reduced.
pub(super) struct ScaledRow {
    terms: Terms,
    denominator: BigInt,
    sugar: u64,
    order: MonomialOrder,
}

impl BasisRow {
    // The total degree in the homogenized computation orders pairs without
    // changing the lexicographic reduction order (the sugar strategy).
    pub(super) fn pair_sugar(&self, other: &Self, lcm: &PackedMonomial) -> u64 {
        let degree = lcm.total_degree();
        (self
            .sugar
            .saturating_add(degree - self.leading_monomial().total_degree()))
        .max(
            other
                .sugar
                .saturating_add(degree - other.leading_monomial().total_degree()),
        )
    }
    pub(super) fn leading_monomial(&self) -> &PackedMonomial {
        &self.terms.last().expect("nonzero basis row").0
    }

    pub(super) fn term_count(&self) -> usize {
        self.terms.len()
    }

    pub(super) fn is_constant(&self) -> bool {
        self.leading_monomial().exponents().all(|e| e == 0)
    }

    pub(super) fn monic(&self) -> ScaledRow {
        ScaledRow {
            terms: self.terms.clone(),
            denominator: self.leading_coefficient().clone(),
            sugar: self.sugar,
            order: self.order,
        }
    }

    pub(super) fn check_monic(
        &self,
        limits: &GroebnerLimits,
        stats: &mut GroebnerStats,
    ) -> Result<(), GroebnerBasisError> {
        check_scaled(&self.terms, self.leading_coefficient(), limits, stats)
    }

    pub(super) fn s_polynomial(
        &self,
        other: &Self,
        lcm: &PackedMonomial,
        limits: &GroebnerLimits,
        stats: &mut GroebnerStats,
    ) -> Result<ScaledRow, GroebnerBasisError> {
        let left_lc = self.leading_coefficient();
        let right_lc = other.leading_coefficient();
        let (left_scale, right_scale) = coprime_parts(right_lc, left_lc);
        let left = self.shifted(lcm, &left_scale)?;
        let denominator = scale(left_lc, &left_scale);
        check_scaled(&left, &denominator, limits, stats)?;
        let right = other.shifted(lcm, &right_scale)?;
        check_scaled(&right, &denominator, limits, stats)?;
        let terms = subtract(left, right, self.order);
        check_scaled(&terms, &denominator, limits, stats)?;
        let sugar = self.pair_sugar(other, lcm);
        Ok(ScaledRow {
            terms,
            denominator,
            sugar,
            order: self.order,
        })
    }

    fn leading_coefficient(&self) -> &BigInt {
        &self.terms.last().expect("nonzero basis row").1
    }

    fn shifted(&self, leading: &PackedMonomial, scalar: &BigInt) -> Result<Terms, PolynomialError> {
        let shift = leading
            .div_exact(self.leading_monomial())
            .expect("target monomial is a multiple of the leading monomial");
        self.shifted_by(&shift, scalar)
    }

    fn shifted_by(
        &self,
        shift: &PackedMonomial,
        scalar: &BigInt,
    ) -> Result<Terms, PolynomialError> {
        self.terms
            .iter()
            .map(|(monomial, coefficient)| {
                let monomial = monomial
                    .mul(shift)
                    .ok_or(PolynomialError::ExponentOverflow)?;
                Ok((monomial, scale(coefficient, scalar)))
            })
            .collect()
    }
}

impl ScaledRow {
    pub(super) fn from_polynomial(
        polynomial: &Polynomial,
        variables: &[Symbol],
        order: MonomialOrder,
    ) -> Self {
        let positions = polynomial
            .variables()
            .iter()
            .map(|symbol| {
                variables
                    .binary_search(symbol)
                    .expect("aligned ring contains all source symbols")
            })
            .collect::<Vec<_>>();
        let denominator = polynomial
            .terms()
            .fold(BigInt::one(), |common, (_, coefficient)| {
                let denominator = coefficient.denom();
                if denominator.is_one() {
                    common
                } else {
                    let gcd = gcd(&common, denominator);
                    (common / gcd) * denominator
                }
            });
        let mut aligned = vec![0; variables.len()];
        let mut terms: Terms = polynomial
            .terms()
            .map(|(exponents, coefficient)| {
                for (&index, &exponent) in positions.iter().zip(exponents) {
                    aligned[index] = exponent;
                }
                let coefficient = if denominator.is_one() {
                    coefficient.numer().clone()
                } else {
                    coefficient.numer() * (&denominator / coefficient.denom())
                };
                (PackedMonomial::new(&aligned), coefficient)
            })
            .collect();
        if order != MonomialOrder::Lex || !positions.is_sorted() {
            terms.sort_unstable_by(|a, b| order.compare(&a.0, &b.0));
        }
        let sugar = terms
            .iter()
            .map(|(m, _)| m.total_degree())
            .max()
            .unwrap_or(0);
        Self {
            terms,
            denominator,
            sugar,
            order,
        }
    }

    pub(super) fn into_basis(mut self) -> Option<BasisRow> {
        let (_, lc) = self.terms.last()?;
        let mut content = lc.abs();
        for (_, c) in self.terms.iter().rev().skip(1) {
            if content.is_one() {
                break;
            }
            content = gcd(&content, c);
        }
        if lc.is_negative() {
            content = -content;
        }
        divide_terms(&mut self.terms, &content);
        Some(BasisRow {
            terms: self.terms,
            sugar: self.sugar,
            order: self.order,
        })
    }

    pub(super) fn monomial(monomial: PackedMonomial, order: MonomialOrder) -> Self {
        Self {
            sugar: monomial.total_degree(),
            terms: vec![(monomial, BigInt::one())],
            denominator: BigInt::one(),
            order,
        }
    }

    pub(super) fn into_rational_terms(self) -> impl Iterator<Item = (PackedMonomial, BigRational)> {
        self.terms.into_iter().map(move |(m, c)| {
            let coefficient = if self.denominator.is_one() {
                BigRational::from_integer(c)
            } else {
                BigRational::new(c, self.denominator.clone())
            };
            (m, coefficient)
        })
    }

    pub(super) fn into_polynomial(self, variables: &[Symbol]) -> Polynomial {
        Polynomial {
            variables: variables.to_vec(),
            terms: self
                .into_rational_terms()
                .map(|(m, c)| (Monomial(m.exponents().collect()), c))
                .collect(),
        }
    }

    pub(super) fn verify_monic_leading(
        &self,
        leading: &PackedMonomial,
    ) -> Result<(), GroebnerBasisError> {
        let (actual, coefficient) =
            self.terms
                .last()
                .ok_or(GroebnerBasisError::InvariantViolation(
                    "minimal basis element reduced to zero",
                ))?;
        if actual != leading || coefficient != &self.denominator {
            return Err(GroebnerBasisError::InvariantViolation(
                "reduced basis changed a minimal leading term",
            ));
        }
        Ok(())
    }

    pub(super) fn reduce<'a>(
        mut self,
        basis: impl Iterator<Item = &'a BasisRow> + Clone,
        limits: &GroebnerLimits,
        stats: &mut GroebnerStats,
    ) -> Result<Self, GroebnerBasisError> {
        let mut remainder = Vec::new();
        check_scaled(&self.terms, &self.denominator, limits, stats)?;
        while let Some((monomial, coefficient)) = self.terms.last() {
            let reducer = basis
                .clone()
                .filter_map(|row| {
                    let shift = monomial.div_exact(row.leading_monomial())?;
                    let sugar = row.sugar.saturating_add(shift.total_degree());
                    Some((row, shift, sugar))
                })
                .min_by_key(|(row, _, sugar)| (*sugar, row.term_count()));
            record_step(stats, limits, reducer.is_some())?;
            if let Some((reducer, shift, sugar)) = reducer {
                self.sugar = self.sugar.max(sugar);
                // Cancel rational leading terms by integer cross-scaling. A common
                // denominator also scales terms already moved into the remainder.
                let (factor, multiple_factor) =
                    coprime_parts(reducer.leading_coefficient(), coefficient);
                self.denominator = scale(&self.denominator, &factor);
                let multiple = reducer.shifted_by(&shift, &multiple_factor)?;
                check_scaled(&multiple, &self.denominator, limits, stats)?;
                scale_terms(&mut self.terms, &factor);
                scale_terms(&mut remainder, &factor);
                self.terms = subtract(self.terms, multiple, self.order);
                self.cancel_common_denominator(&mut remainder);
                check_scaled(&self.terms, &self.denominator, limits, stats)?;
            } else {
                remainder.push(self.terms.pop().expect("checked nonempty"));
                check_term_count(remainder.len(), limits, stats)?;
            }
        }
        remainder.reverse();
        Ok(Self {
            terms: remainder,
            denominator: self.denominator,
            sugar: self.sugar,
            order: self.order,
        })
    }

    fn cancel_common_denominator(&mut self, remainder: &mut Terms) {
        if self.denominator.is_one() {
            return;
        }
        let mut common = self.denominator.clone();
        for (_, coefficient) in self.terms.iter().rev().chain(remainder.iter()) {
            if common.is_one() {
                return;
            }
            common = gcd(&common, coefficient);
        }
        if !common.is_one() {
            self.denominator /= &common;
            divide_terms(&mut self.terms, &common);
            divide_terms(remainder, &common);
        }
    }
}

fn subtract(left: Terms, right: Terms, order: MonomialOrder) -> Terms {
    let mut result = Vec::with_capacity(left.len().max(right.len()));
    let mut left = left.into_iter().peekable();
    let mut right = right.into_iter().peekable();
    while let (Some((a, _)), Some((b, _))) = (left.peek(), right.peek()) {
        match order.compare(a, b) {
            Ordering::Less => result.extend(left.next()),
            Ordering::Greater => {
                let (m, c) = right.next().expect("peeked right term");
                result.push((m, -c));
            }
            Ordering::Equal => {
                let (m, a) = left.next().expect("peeked left term");
                let (_, b) = right.next().expect("peeked right term");
                let c = a - b;
                if !c.is_zero() {
                    result.push((m, c));
                }
            }
        }
    }
    result.extend(left);
    result.extend(right.map(|(m, c)| (m, -c)));
    result
}

fn scale(c: &BigInt, factor: &BigInt) -> BigInt {
    if factor.is_one() {
        c.clone()
    } else {
        c * factor
    }
}

fn scale_terms(terms: &mut Terms, factor: &BigInt) {
    if !factor.is_one() {
        for (_, c) in terms {
            *c *= factor;
        }
    }
}

fn divide_terms(terms: &mut Terms, divisor: &BigInt) {
    if !divisor.is_one() {
        for (_, c) in terms {
            *c /= divisor;
        }
    }
}

fn coprime_parts(left: &BigInt, right: &BigInt) -> (BigInt, BigInt) {
    let common = gcd(left, right);
    if common.is_one() {
        (left.clone(), right.clone())
    } else {
        (left / &common, right / common)
    }
}

fn gcd(left: &BigInt, right: &BigInt) -> BigInt {
    if left.is_one() || right.is_one() {
        return BigInt::one();
    }
    let (mut a, mut b) = (left.magnitude().clone(), right.magnitude().clone());
    while !b.is_zero() {
        let r = a % &b;
        (a, b) = (b, r);
    }
    BigInt::from(a)
}

pub(super) fn check_term_count(
    terms: usize,
    limits: &GroebnerLimits,
    stats: &mut GroebnerStats,
) -> Result<(), GroebnerBasisError> {
    if terms > limits.max_terms_per_polynomial {
        return Err(resource_error(
            GroebnerResource::PolynomialTerms,
            limits.max_terms_per_polynomial,
        ));
    }
    stats.max_intermediate_terms = stats.max_intermediate_terms.max(terms);
    Ok(())
}

pub(super) fn record_bits(
    bits: u64,
    limits: &GroebnerLimits,
    stats: &mut GroebnerStats,
) -> Result<(), GroebnerBasisError> {
    stats.max_coefficient_bits = stats.max_coefficient_bits.max(bits);
    if bits > limits.max_coefficient_bits {
        return Err(GroebnerBasisError::ResourceLimit {
            resource: GroebnerResource::CoefficientBits,
            limit: limits.max_coefficient_bits,
        });
    }
    Ok(())
}

fn check_scaled(
    terms: &Terms,
    denominator: &BigInt,
    limits: &GroebnerLimits,
    stats: &mut GroebnerStats,
) -> Result<(), GroebnerBasisError> {
    check_term_count(terms.len(), limits, stats)?;
    let denominator_bits = denominator.bits();
    let mut peak = stats.max_coefficient_bits;
    for (_, c) in terms {
        let upper = c.bits().max(denominator_bits);
        if upper <= peak {
            continue;
        }
        // Exact statistics and limits use reduced rational bit lengths, not
        // the size of the shared integer representation.
        let common = gcd(c, denominator);
        let bits = if common.is_one() {
            upper
        } else {
            (c / &common).bits().max((denominator / common).bits())
        };
        peak = peak.max(bits);
    }
    record_bits(peak, limits, stats)
}

pub(super) fn record_step(
    stats: &mut GroebnerStats,
    limits: &GroebnerLimits,
    cancelled: bool,
) -> Result<(), GroebnerBasisError> {
    let next = stats.reduction_steps.checked_add(1).ok_or_else(|| {
        resource_error(GroebnerResource::ReductionSteps, limits.max_reduction_steps)
    })?;
    if next > limits.max_reduction_steps {
        return Err(resource_error(
            GroebnerResource::ReductionSteps,
            limits.max_reduction_steps,
        ));
    }
    stats.reduction_steps = next;
    if cancelled {
        stats.polynomial_reductions += 1;
    }
    Ok(())
}
