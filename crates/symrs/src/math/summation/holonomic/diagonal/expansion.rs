//! Direct diagonal prefixes by sparse formal division, independent of the annihilator.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::integer_lcm;

use crate::{Polynomial, Symbol};

use super::super::support::{check_storage, limit as check_limit};
use super::{HolonomicError, HolonomicLimits, Rat};

pub(super) fn coefficients(
    f: &Rat,
    variables: &[Symbol],
    count: usize,
    limits: HolonomicLimits,
) -> Result<Vec<BigRational>, HolonomicError> {
    limits.check_terms(count)?;
    if count == 0 {
        return Ok(Vec::new());
    }
    let constant = super::constant_term(f.denominator());
    if constant.is_zero() {
        return Err(HolonomicError::NonOrdinaryPoint);
    }
    // If two axes always have equal exponents, replace their product by
    // one variable. Projection is injective on the whole generated support.
    let mut signatures = std::collections::HashSet::new();
    let axes: Vec<_> = variables
        .iter()
        .filter(|v| {
            let mut signature = Vec::new();
            for p in [f.numerator(), f.denominator()] {
                let column = p.variables().iter().position(|x| x == *v);
                signature.extend(p.terms().map(|(e, _)| column.map_or(0, |i| e[i])));
            }
            signatures.insert(signature)
        })
        .cloned()
        .collect();
    let variables = axes.as_slice();
    let cells = variables
        .iter()
        .try_fold(1usize, |n, _| n.checked_mul(count))
        .ok_or(HolonomicError::SizeOverflow)?;
    // The series has no matrix. Budget sparse stencil visits and resident
    // integers separately, in units of the caller’s symbolic matrix budget.
    check_limit(
        "diagonal series work",
        cells.saturating_mul(f.denominator().term_count()) as u64,
        2048u64.saturating_mul(limits.matrix_entries() as u64),
    )?;

    // After division by Q(0), let k and d clear P and Q respectively.
    // Then k F(d x) has integral coefficients: every nonconstant term of
    // Q(d x) absorbs at least one d. Only diagonal entries need reduction.
    let (d, mut steps) = integer_terms(f.denominator(), variables, count, &constant, limits)?;
    steps.retain(|term| term.offset != 0);
    let window = steps.iter().map(|term| term.offset).max().unwrap_or(1);
    check_limit(
        "diagonal window entries",
        window as u64,
        8u64.saturating_mul(limits.matrix_entries() as u64),
    )?;
    check_storage::<BigInt>(window)?;
    let (k, mut input) = integer_terms(f.numerator(), variables, count, &constant, limits)?;
    let max_degree = variables
        .len()
        .checked_mul(count - 1)
        .ok_or(HolonomicError::SizeOverflow)?;
    let powers = dilation_powers(&d, max_degree, limits)?;
    for term in &mut input {
        let degree = term.degree();
        term.coefficient *= &powers[degree];
    }
    for term in &mut steps {
        let degree = term.degree();
        term.coefficient *= -&powers[degree - 1];
    }

    input.sort_unstable_by_key(|term| term.offset);
    let mut input = input.into_iter().peekable();
    let mut diagonal = Vec::with_capacity(count);
    let stride = variables.iter().fold(0, |s, _| s * count + 1);
    let mut index = vec![0; variables.len()];
    let mut ring = vec![BigInt::zero(); window];
    for position in 0..cells {
        crate::check_cancelled()?;
        let mut value = input
            .next_if(|term| term.offset == position)
            .map_or_else(BigInt::zero, |term| term.coefficient);
        for step in &steps {
            step.accumulate(&index, position, &ring, &mut value);
        }
        check_limit("coefficient bits", value.bits(), limits.coefficient_bits())?;
        if position.is_multiple_of(stride) {
            let scale = &k * &powers[variables.len() * diagonal.len()];
            let coefficient = BigRational::new(value.clone(), scale);
            limits.check_rational(&coefficient)?;
            diagonal.push(coefficient);
        }
        // The largest flat shift may read this very slot for the last time.
        ring[position % window] = value;
        for digit in &mut index {
            *digit += 1;
            if *digit != count {
                break;
            }
            *digit = 0;
        }
    }
    Ok(diagonal)
}

struct Term {
    offset: usize,
    powers: Vec<(usize, usize)>,
    coefficient: BigInt,
}

impl Term {
    fn degree(&self) -> usize {
        self.powers.iter().map(|&(_, exponent)| exponent).sum()
    }

    fn accumulate(&self, index: &[usize], position: usize, ring: &[BigInt], value: &mut BigInt) {
        if self
            .powers
            .iter()
            .any(|&(axis, exponent)| index[axis] < exponent)
        {
            return;
        }
        let previous = &ring[(position - self.offset) % ring.len()];
        if self.coefficient.is_one() {
            *value += previous;
        } else {
            *value += &self.coefficient * previous;
        }
    }
}

fn integer_terms(
    polynomial: &Polynomial,
    variables: &[Symbol],
    count: usize,
    constant: &BigRational,
    limits: HolonomicLimits,
) -> Result<(BigInt, Vec<Term>), HolonomicError> {
    let axes = polynomial
        .variables()
        .iter()
        .map(|symbol| variables.iter().position(|v| v == symbol))
        .collect::<Vec<_>>();
    let mut scale = BigInt::one();
    let mut terms = Vec::new();
    for (exponents, coefficient) in polynomial.terms() {
        crate::check_cancelled()?;
        if exponents.iter().any(|&e| e as usize >= count) {
            continue;
        }
        let normalized = coefficient / constant;
        scale = integer_lcm(&scale, normalized.denom());
        check_limit(
            "diagonal scaling bits",
            scale.bits(),
            limits.coefficient_bits(),
        )?;
        terms.push((exponents, normalized));
    }
    let integral = terms
        .into_iter()
        .map(|(exponents, c)| {
            let powers: Vec<_> = axes
                .iter()
                .zip(exponents)
                .filter_map(|(&axis, &e)| (e != 0).then_some((axis?, e as usize)))
                .collect();
            let offset = powers
                .iter()
                .map(|&(axis, e)| e * count.pow(axis as u32))
                .sum();
            let coefficient = c.numer() * (&scale / c.denom());
            Term {
                offset,
                powers,
                coefficient,
            }
        })
        .collect();
    Ok((scale, integral))
}

fn dilation_powers(
    d: &BigInt,
    max_degree: usize,
    limits: HolonomicLimits,
) -> Result<Vec<BigInt>, HolonomicError> {
    check_storage::<BigInt>(max_degree.saturating_add(1))?;
    let mut powers = Vec::with_capacity(max_degree + 1);
    powers.push(BigInt::one());
    for j in 0..max_degree {
        crate::check_cancelled()?;
        let power = &powers[j] * d;
        check_limit(
            "diagonal scaling bits",
            power.bits(),
            limits.coefficient_bits(),
        )?;
        powers.push(power);
    }
    Ok(powers)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rational(n: i64, d: i64) -> BigRational {
        BigRational::new(n.into(), d.into())
    }

    #[test]
    fn fractional_numerator_and_nonunit_denominator_constant() {
        let [x, y] = ["x", "y"].map(Symbol::new);
        let numerator = Rat::from_rational(rational(1, 3))
            .add(
                &Rat::variable(y.clone())
                    .mul(&Rat::from_rational(rational(1, 5)))
                    .unwrap(),
            )
            .unwrap();
        let denominator = Rat::from_rational(rational(2, 1))
            .sub(&Rat::variable(x.clone()))
            .unwrap()
            .sub(
                &Rat::variable(y.clone())
                    .mul(&Rat::from_rational(rational(1, 2)))
                    .unwrap(),
            )
            .unwrap();
        let f = numerator.div(&denominator).unwrap();
        assert_eq!(
            coefficients(&f, &[y, x], 5, HolonomicLimits::default()).unwrap(),
            [(1, 6), (11, 120), (11, 320), (11, 768), (77, 12288)].map(|(n, d)| rational(n, d))
        );
    }

    #[test]
    fn mixed_shifts_wrap_only_after_the_last_read() {
        let variables = ["x", "y"].map(Symbol::new);
        let [x, y] = variables.clone().map(Rat::variable);
        let xy = x.mul(&y).unwrap();
        let f = Rat::from_rational(rational(2, 1))
            .sub(&xy)
            .unwrap()
            .sub(&xy.pow(2).unwrap())
            .unwrap()
            .reciprocal()
            .unwrap();
        assert_eq!(
            coefficients(&f, &variables, 8, HolonomicLimits::default()).unwrap(),
            [
                (1, 2),
                (1, 4),
                (3, 8),
                (5, 16),
                (11, 32),
                (21, 64),
                (43, 128),
                (85, 256)
            ]
            .map(|(n, d)| rational(n, d))
        );
    }

    fn multinomial_series(variables: &[Symbol]) -> Rat {
        variables
            .iter()
            .fold(Rat::one(), |q, x| q.sub(&Rat::variable(x.clone())).unwrap())
            .reciprocal()
            .unwrap()
    }

    #[test]
    fn multinomial_prefixes_fit_the_default_window() {
        let symbols = ["a", "b", "c", "d", "e"].map(Symbol::new);
        for (m, count) in [(4, 14), (5, 15)] {
            let variables = &symbols[..m];
            let f = multinomial_series(variables);
            let values = coefficients(&f, variables, count, HolonomicLimits::default()).unwrap();
            let factorial = |n: usize| (1..=n).map(BigInt::from).product::<BigInt>();
            let expected: Vec<_> = (0..count)
                .map(|n| BigRational::new(factorial(m * n), factorial(n).pow(m as u32)))
                .collect();
            assert_eq!(values, expected);
        }
    }

    #[test]
    fn unbounded_diagonal_detects_flattened_index_overflow() {
        let variables = ["a", "b", "c", "d", "e"].map(Symbol::new);
        let f = multinomial_series(&variables);
        assert!(matches!(
            coefficients(&f, &variables, 65_536, HolonomicLimits::unbounded()),
            Err(HolonomicError::SizeOverflow)
        ));
    }

    #[test]
    fn prefix_work_window_and_coefficient_limits_are_distinct() {
        let variables = ["a", "b", "c", "d", "e"].map(Symbol::new);
        let f = multinomial_series(&variables);
        let limits = HolonomicLimits::default();
        assert!(coefficients(&f, &variables, 0, limits).unwrap().is_empty());
        for (count, budget, expected) in [
            (5, limits.with_terms(4), "series coefficients"),
            (
                512,
                limits.with_matrix_entries(1_048_576),
                "diagonal series work",
            ),
            (4, limits.with_matrix_entries(16), "diagonal window entries"),
            (2, limits.with_coefficient_bits(6), "coefficient bits"),
        ] {
            assert!(matches!(coefficients(&f, &variables, count, budget),
                Err(HolonomicError::ResourceLimit { resource, .. }) if resource == expected));
        }
    }
}
