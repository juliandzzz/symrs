use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::PolynomialError;
use crate::ideal::ideals::{LexIdeal, ModuleIdealLimits, PolynomialIdeal};

use super::error::CommutativeAlgebraError as Error;
use super::operations::saturate_lex;
use super::ring::{exponents, extend, polynomial};

/// Bounds the homogenization, monomial pivot, and independent-set searches.
#[derive(Clone, Copy, Debug)]
pub struct HilbertLimits {
    module: ModuleIdealLimits,
    max_states: usize,
    max_numerator_degree: usize,
    max_depth: usize,
}

impl HilbertLimits {
    /// Configures the Gröbner limits, search states, dense numerator degree, and recursion depth.
    pub const fn new(
        module: ModuleIdealLimits,
        max_states: usize,
        max_numerator_degree: usize,
        max_depth: usize,
    ) -> Self {
        Self {
            module,
            max_states,
            max_numerator_degree,
            max_depth,
        }
    }
}

impl Default for HilbertLimits {
    fn default() -> Self {
        Self::new(ModuleIdealLimits::default(), 8_192, 2_048, 128)
    }
}

/// Total-degree Hilbert series of Q[x]/I: P(t)/(1-t)^n, with n the ambient dimension.
/// For a nonhomogeneous ideal this is the series of the associated graded quotient.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HilbertSeries {
    numerator: Vec<BigInt>,
    ambient_dimension: usize,
    reduced_numerator: Vec<BigInt>,
    dimension: Option<usize>,
}

impl HilbertSeries {
    /// Coefficients of P(t), in ascending order, over the ambient denominator.
    pub fn numerator(&self) -> &[BigInt] {
        &self.numerator
    }

    /// Exponent n of the ambient denominator (1-t)^n.
    pub fn denominator_exponent(&self) -> usize {
        self.ambient_dimension
    }

    /// Pole order at t=1, or `None` for the zero quotient (unit ideal).
    pub fn krull_dimension(&self) -> Option<usize> {
        self.dimension
    }

    /// Multiplicity (the affine degree), or zero for the zero quotient.
    pub fn degree(&self) -> BigInt {
        self.reduced_numerator.iter().sum()
    }

    /// Eventual dimension of each degree-d graded piece (the projective convention).
    pub fn hilbert_polynomial(&self) -> HilbertPolynomial {
        self.eventual_polynomial(0)
    }

    /// Eventual dimension of the degree-at-most-d affine filtered quotient.
    pub fn affine_hilbert_polynomial(&self) -> HilbertPolynomial {
        self.eventual_polynomial(1)
    }

    fn eventual_polynomial(&self, cumulative: usize) -> HilbertPolynomial {
        let mut coefficients = Vec::new();
        if let Some(order) = self
            .dimension
            .map(|dimension| dimension + cumulative)
            .filter(|&order| order != 0)
        {
            coefficients.resize(order, BigRational::zero());
            for (shift, multiplier) in self
                .reduced_numerator
                .iter()
                .enumerate()
                .filter(|(_, c)| !c.is_zero())
            {
                for (sum, coeff) in coefficients
                    .iter_mut()
                    .zip(shifted_binomial(shift, order - 1))
                {
                    *sum += coeff * multiplier;
                }
            }
        }
        trim(&mut coefficients);
        HilbertPolynomial { coefficients }
    }
}

/// An eventual dimension polynomial, represented exactly over Q.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HilbertPolynomial {
    coefficients: Vec<BigRational>,
}

impl HilbertPolynomial {
    /// Exact power-basis coefficients in ascending order; empty for the zero polynomial.
    pub fn coefficients(&self) -> &[BigRational] {
        &self.coefficients
    }

    /// Evaluates the polynomial at degree d, whether or not d is in the stable range.
    pub fn evaluate(&self, degree: &BigInt) -> BigRational {
        self.coefficients
            .iter()
            .rev()
            .fold(BigRational::zero(), |value, c| value * degree + c)
    }
}

impl PolynomialIdeal {
    /// Computes the exact filtered Hilbert series of the quotient ring.
    pub fn hilbert_series(&self) -> Result<HilbertSeries, Error> {
        self.hilbert_series_with_limits(HilbertLimits::default())
    }

    /// Computes the Hilbert series with explicit resource limits.
    pub fn hilbert_series_with_limits(
        &self,
        limits: HilbertLimits,
    ) -> Result<HilbertSeries, Error> {
        hilbert_series_lex(self.lex(), limits)
    }

    /// Computes the eventual Hilbert polynomial for exact graded dimensions.
    pub fn hilbert_polynomial(&self) -> Result<HilbertPolynomial, Error> {
        Ok(self.hilbert_series()?.hilbert_polynomial())
    }

    /// Computes the eventual Hilbert polynomial for cumulative dimensions.
    pub fn affine_hilbert_polynomial(&self) -> Result<HilbertPolynomial, Error> {
        Ok(self.hilbert_series()?.affine_hilbert_polynomial())
    }

    /// Computes the dimension of the quotient, or `None` for the unit ideal.
    pub fn krull_dimension(&self) -> Result<Option<usize>, Error> {
        self.krull_dimension_with_limits(HilbertLimits::default())
    }

    /// Computes the quotient dimension with explicit resource limits.
    pub fn krull_dimension_with_limits(
        &self,
        limits: HilbertLimits,
    ) -> Result<Option<usize>, Error> {
        dimension_lex(self.lex(), limits)
    }
}

/// Computes Krull dimension via maximal strongly independent variable sets of the leading ideal.
pub fn krull_dimension(ideal: &PolynomialIdeal) -> Result<Option<usize>, Error> {
    ideal.krull_dimension()
}

/// Searches for the smallest variable set hitting every leading-monomial support.
pub fn krull_dimension_with_limits(
    ideal: &PolynomialIdeal,
    limits: HilbertLimits,
) -> Result<Option<usize>, Error> {
    ideal.krull_dimension_with_limits(limits)
}

/// Computes the exact Hilbert numerator by monomial-ideal pivoting.
pub fn hilbert_series(ideal: &PolynomialIdeal) -> Result<HilbertSeries, Error> {
    ideal.hilbert_series()
}

/// Computes the exact filtered Hilbert series, homogenizing nonhomogeneous ideals first.
pub fn hilbert_series_with_limits(
    ideal: &PolynomialIdeal,
    limits: HilbertLimits,
) -> Result<HilbertSeries, Error> {
    ideal.hilbert_series_with_limits(limits)
}

/// Computes the projective (exact degree) Hilbert polynomial.
pub fn hilbert_polynomial(ideal: &PolynomialIdeal) -> Result<HilbertPolynomial, Error> {
    ideal.hilbert_polynomial()
}

/// Computes the affine (cumulative degree) Hilbert polynomial.
pub fn affine_hilbert_polynomial(ideal: &PolynomialIdeal) -> Result<HilbertPolynomial, Error> {
    ideal.affine_hilbert_polynomial()
}

fn dimension_lex(ideal: &LexIdeal, limits: HilbertLimits) -> Result<Option<usize>, Error> {
    if ideal.is_unit_ideal() {
        return Ok(None);
    }
    let supports = ideal
        .initial_monomials()
        .into_iter()
        .map(|powers| {
            powers
                .into_iter()
                .enumerate()
                .filter_map(|(i, e)| (e != 0).then_some(i))
                .collect()
        })
        .collect();
    let mut budget = SearchBudget::new(limits);
    let codimension = cover(
        &minimal_supports(supports),
        &mut BTreeMap::new(),
        &mut budget,
        0,
    )?;
    Ok(Some(ideal.ambient_dimension() - codimension))
}

fn hilbert_series_lex(ideal: &LexIdeal, limits: HilbertLimits) -> Result<HilbertSeries, Error> {
    let monomials = hilbert_leading(ideal, limits.module)?;
    let mut search = NumeratorSearch {
        memo: BTreeMap::new(),
        budget: SearchBudget::new(limits),
    };
    let numerator = search.compute(minimal_monomials(monomials), 0)?;
    let ambient_dimension = ideal.ambient_dimension();
    let mut reduced_numerator = numerator.clone();
    let dimension = if numerator.is_empty() {
        None
    } else {
        let mut order = ambient_dimension;
        while reduced_numerator.iter().sum::<BigInt>().is_zero() {
            order = order.checked_sub(1).ok_or(Error::Invariant(
                "Hilbert numerator vanishes past ambient order",
            ))?;
            let mut prefix = BigInt::zero();
            for coeff in &mut reduced_numerator {
                prefix += &*coeff;
                *coeff = prefix.clone();
            }
            trim(&mut reduced_numerator);
        }
        Some(order)
    };
    Ok(HilbertSeries {
        numerator,
        ambient_dimension,
        reduced_numerator,
        dimension,
    })
}

fn hilbert_leading(ideal: &LexIdeal, limits: ModuleIdealLimits) -> Result<Vec<Vec<u32>>, Error> {
    let input = ideal.generators();
    if input.iter().all(|p| {
        let mut degrees = p.terms().map(|(powers, _)| total_degree(powers));
        degrees
            .next()
            .is_none_or(|first| degrees.all(|d| d == first))
    }) {
        return Ok(ideal.initial_monomials());
    }
    let (h, extended) = extend(ideal.variables());
    let slot = extended.binary_search(&h).expect("new variable is present");
    let rows = input
        .iter()
        .map(|p| {
            let degree = p
                .terms()
                .map(|(powers, _)| total_degree(powers))
                .max()
                .unwrap_or(0);
            let terms = p
                .terms()
                .map(|(powers, coeff)| {
                    let mut aligned = exponents(p.variables(), powers, &extended);
                    aligned[slot] = u32::try_from(degree - total_degree(powers))
                        .map_err(|_| PolynomialError::ExponentOverflow)?;
                    Ok((aligned, coeff.clone()))
                })
                .collect::<Result<Vec<_>, PolynomialError>>()?;
            polynomial(&extended, terms)
        })
        .collect::<Result<Vec<_>, Error>>()?;
    let homogeneous = LexIdeal::new_with_limits(rows, extended, limits)?;
    let h = polynomial(&[h], [(vec![1], BigRational::one())])?;
    // The true homogenization is saturated in h, so quotienting by h multiplies
    // its series by 1-t without changing the ambient numerator.
    Ok(saturate_lex(&homogeneous, &h, limits)?.initial_monomials())
}

fn shifted_binomial(shift: usize, lower: usize) -> Vec<BigRational> {
    let mut result = vec![BigRational::one()];
    for factor in 1..=lower {
        let constant = BigInt::from(factor) - BigInt::from(shift);
        let divisor = BigInt::from(factor);
        let mut next = vec![BigRational::zero(); result.len() + 1];
        for (i, coefficient) in result.iter().enumerate() {
            next[i] += coefficient * &constant / &divisor;
            next[i + 1] += coefficient / &divisor;
        }
        result = next;
    }
    result
}

fn minimal_supports(mut supports: Vec<Vec<usize>>) -> Vec<Vec<usize>> {
    supports.sort_unstable_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
    let mut minimal = Vec::<Vec<usize>>::new();
    for support in supports {
        if !minimal
            .iter()
            .any(|a| a.iter().all(|index| support.binary_search(index).is_ok()))
        {
            minimal.push(support);
        }
    }
    minimal
}

fn cover(
    supports: &[Vec<usize>],
    memo: &mut BTreeMap<Vec<Vec<usize>>, usize>,
    budget: &mut SearchBudget,
    depth: usize,
) -> Result<usize, Error> {
    if let Some(cached) = memo.get(supports) {
        return Ok(*cached);
    }
    let Some(edge) = supports.first() else {
        return Ok(0);
    };
    budget.charge(depth)?;
    let mut best = usize::MAX;
    for index in edge {
        let uncovered: Vec<_> = supports
            .iter()
            .filter(|s| s.binary_search(index).is_err())
            .cloned()
            .collect();
        best = best.min(1 + cover(&uncovered, memo, budget, depth + 1)?);
    }
    memo.insert(supports.to_vec(), best);
    Ok(best)
}

#[derive(Debug)]
struct SearchBudget {
    limits: HilbertLimits,
    used: usize,
}

impl SearchBudget {
    fn new(limits: HilbertLimits) -> Self {
        Self { limits, used: 0 }
    }

    fn charge(&mut self, depth: usize) -> Result<(), Error> {
        if self.used >= self.limits.max_states {
            return Err(Error::Limit {
                resource: "Hilbert search states",
                limit: self.limits.max_states,
            });
        }
        if depth > self.limits.max_depth {
            return Err(Error::Limit {
                resource: "Hilbert search depth",
                limit: self.limits.max_depth,
            });
        }
        self.used += 1;
        Ok(())
    }
}

type MonomialIdeal = Vec<Vec<u32>>;

struct NumeratorSearch {
    memo: BTreeMap<MonomialIdeal, Vec<BigInt>>,
    budget: SearchBudget,
}

impl NumeratorSearch {
    fn compute(&mut self, monomials: MonomialIdeal, depth: usize) -> Result<Vec<BigInt>, Error> {
        if let Some(numerator) = self.memo.get(&monomials) {
            return Ok(numerator.clone());
        }
        self.budget.charge(depth)?;
        if monomials.first().is_some_and(|m| m.iter().all(|&e| e == 0)) {
            return Ok(Vec::new());
        }
        let limit = self.budget.limits.max_numerator_degree;
        let numerator = if let Some(pivot) = find_pivot(&monomials) {
            let shift = bounded_degree(&pivot, limit)?;
            let colon: Vec<_> = monomials
                .iter()
                .map(|m| {
                    m.iter()
                        .zip(&pivot)
                        .map(|(&e, &p)| e.saturating_sub(p))
                        .collect()
                })
                .collect();
            let mut sum = monomials.clone();
            sum.push(pivot);
            let mut result = self.compute(minimal_monomials(sum), depth + 1)?;
            let tail = self.compute(minimal_monomials(colon), depth + 1)?;
            shifted_add(&mut result, tail, shift, limit)?;
            result
        } else {
            let mut result = vec![BigInt::one()];
            for m in &monomials {
                let tail = result.iter().map(|c| -c).collect();
                shifted_add(&mut result, tail, bounded_degree(m, limit)?, limit)?;
            }
            result
        };
        self.memo.insert(monomials, numerator.clone());
        Ok(numerator)
    }
}

fn find_pivot(monomials: &[Vec<u32>]) -> Option<Vec<u32>> {
    let mut previous: Vec<Option<&Vec<u32>>> = vec![None; monomials.first()?.len()];
    for monomial in monomials {
        for (index, &exponent) in monomial.iter().enumerate() {
            if exponent != 0
                && let Some(other) = previous[index].replace(monomial)
            {
                return Some(
                    monomial
                        .iter()
                        .zip(other)
                        .map(|(&a, &b)| a.min(b))
                        .collect(),
                );
            }
        }
    }
    None
}

fn minimal_monomials(mut monomials: MonomialIdeal) -> MonomialIdeal {
    monomials.sort_unstable();
    let mut minimal: MonomialIdeal = Vec::new();
    for m in monomials {
        if !minimal
            .iter()
            .any(|a| a.iter().zip(&m).all(|(&x, &y)| x <= y))
        {
            minimal.push(m);
        }
    }
    minimal
}

fn total_degree(powers: &[u32]) -> u64 {
    powers.iter().map(|&power| u64::from(power)).sum()
}

fn bounded_degree(powers: &[u32], limit: usize) -> Result<usize, Error> {
    usize::try_from(total_degree(powers))
        .ok()
        .filter(|&degree| degree <= limit)
        .ok_or(Error::Limit {
            resource: "Hilbert numerator degree",
            limit,
        })
}

fn shifted_add(
    target: &mut Vec<BigInt>,
    tail: Vec<BigInt>,
    shift: usize,
    limit: usize,
) -> Result<(), Error> {
    if tail.is_empty() {
        return Ok(());
    }
    let len = tail
        .len()
        .checked_add(shift)
        .filter(|&len| len - 1 <= limit)
        .ok_or(Error::Limit {
            resource: "Hilbert numerator degree",
            limit,
        })?;
    target.resize(target.len().max(len), BigInt::zero());
    for (out, add) in target[shift..].iter_mut().zip(tail) {
        *out += add;
    }
    trim(target);
    Ok(())
}

fn trim<T: Zero>(coeffs: &mut Vec<T>) {
    while coeffs.last().is_some_and(Zero::is_zero) {
        coeffs.pop();
    }
}
