//! Sparse Laurent polynomials. Only unconditional zeros are removed from the support.

use std::collections::{BTreeMap, btree_map::Entry};
use std::convert::Infallible;
use std::fmt;
use std::ops::{Add, AddAssign, Div, Mul, Sub};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_core::{Cancelled, Expr, ExprError, check_cancelled, expand};
use thiserror::Error;

/// Sparse storage also usable with run-time exponent vectors and positive
/// coefficients (e.g. cluster seeds). The caller fixes the coordinate order.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct SparseLaurent<P, C>(BTreeMap<P, C>);

/// Laurent polynomials in a fixed number of variables. Arbitrary-precision
/// exponents keep negative shifts and the bar involution exact at any weight.
pub type LaurentPoly<const N: usize, C = BigInt> = SparseLaurent<[BigInt; N], C>;
pub type UniLaurentPoly<C = BigInt> = LaurentPoly<1, C>;

/// Lower and upper exponent vectors for a nonempty support.
pub type DegreeBounds<const N: usize> = ([BigInt; N], [BigInt; N]);

#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum LaurentError {
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
    #[error(transparent)]
    Coefficient(#[from] ExprError),
    #[error("Laurent exponent overflow")]
    ExponentOverflow,
    #[error("incompatible Laurent ranks {left} and {right}")]
    RankMismatch { left: usize, right: usize },
    #[error("negative power of zero at coordinate {0}")]
    Pole(usize),
    #[error("division by the zero Laurent polynomial")]
    ZeroDivisor,
    #[error("not divisible in the Laurent polynomial ring")]
    InexactDivision,
}

/// Ordered exponent vectors with checked, componentwise group operations.
/// The order must be translation invariant. Dynamic vectors have fixed rank
/// within one polynomial; operations on unequal ranks fail rather than zip short.
pub trait ExponentGroup: Ord + Clone {
    fn checked_add(&self, rhs: &Self) -> Result<Self, LaurentError>;
    fn checked_sub(&self, rhs: &Self) -> Result<Self, LaurentError>;
    fn checked_neg(&self) -> Result<Self, LaurentError>;
}

/// Optional caller budget. Kernels always poll cancellation independently.
pub trait LaurentMeter<C> {
    type Error: From<LaurentError>;

    /// Charge coefficient products before computing them.
    fn charge(&mut self, _work: usize) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Inspect each nonzero partial coefficient and its current support size.
    fn check(&mut self, _terms: usize, _coefficient: &C) -> Result<(), Self::Error> {
        Ok(())
    }
}

/// No work, support, or coefficient cap.
#[derive(Clone, Copy, Debug, Default)]
pub struct CancelOnly;

impl<C> LaurentMeter<C> for CancelOnly {
    type Error = LaurentError;
}

impl<P, C> Default for SparseLaurent<P, C> {
    fn default() -> Self {
        Self(BTreeMap::new())
    }
}

impl<P: Ord, C> SparseLaurent<P, C> {
    /// Immutable ordered support, including the original domain-specific key type.
    pub fn as_map(&self) -> &BTreeMap<P, C> {
        &self.0
    }

    pub fn terms(&self) -> impl ExactSizeIterator<Item = (&P, &C)> + DoubleEndedIterator {
        self.0.iter()
    }

    /// Least supported power in the exponent order; `None` for zero.
    pub fn valuation(&self) -> Option<&P> {
        self.0.first_key_value().map(|(p, _)| p)
    }

    pub fn is_zero(&self) -> bool {
        self.0.is_empty()
    }
}

impl<P: Ord, C: AddAssign> SparseLaurent<P, C> {
    fn accumulate(
        &mut self,
        powers: P,
        coefficient: C,
        is_zero: impl Fn(&C) -> bool,
    ) -> Option<(usize, &C)> {
        if is_zero(&coefficient) {
            return None;
        }
        let count = self.0.len();
        match self.0.entry(powers) {
            Entry::Vacant(slot) => Some((count + 1, slot.insert(coefficient))),
            Entry::Occupied(mut slot) => {
                *slot.get_mut() += coefficient;
                if is_zero(slot.get()) {
                    slot.remove();
                    None
                } else {
                    Some((count, slot.into_mut()))
                }
            }
        }
    }
}

impl<P: Ord, C: Zero + AddAssign> SparseLaurent<P, C> {
    pub fn from_terms(terms: impl IntoIterator<Item = (P, C)>) -> Result<Self, Cancelled> {
        let mut result = Self::default();
        for (powers, coefficient) in terms {
            check_cancelled()?;
            result.add_term(powers, coefficient);
        }
        Ok(result)
    }

    pub fn monomial(powers: P, coefficient: C) -> Self {
        let mut result = Self::default();
        result.add_term(powers, coefficient);
        result
    }

    pub fn add_term(&mut self, powers: P, coefficient: C) {
        let Ok(()) = self.try_add_term(powers, coefficient, |_, _| Ok::<_, Infallible>(()));
    }

    /// Check the resulting support size and coefficient after each nonzero update.
    /// An error aborts the calculation; the accumulator need not be rolled back.
    pub fn try_add_term<E>(
        &mut self,
        powers: P,
        coefficient: C,
        check: impl FnOnce(usize, &C) -> Result<(), E>,
    ) -> Result<(), E> {
        if let Some((count, c)) = self.accumulate(powers, coefficient, Zero::is_zero) {
            check(count, c)?;
        }
        Ok(())
    }

    /// Fused sparse convolution. The outer hook charges one row before any of
    /// its terms are formed; the inner hook can bound each partial coefficient.
    pub fn try_add_product<A: Ord, B: Ord, E>(
        &mut self,
        left: &SparseLaurent<A, C>,
        right: &SparseLaurent<B, C>,
        mut row: impl FnMut(usize) -> Result<(), E>,
        powers: impl Fn(&A, &B) -> Result<P, E>,
        multiply: impl Fn(&C, &C) -> C,
        mut check: impl FnMut(usize, &C) -> Result<(), E>,
    ) -> Result<(), E> {
        for (a, x) in left.terms() {
            row(right.0.len())?;
            for (b, y) in right.terms() {
                self.try_add_term(powers(a, b)?, multiply(x, y), &mut check)?;
            }
        }
        Ok(())
    }

    /// Add a product with a custom law on exponents (e.g. concatenation
    /// when the two factors use disjoint coordinates).
    pub fn add_product_by<A: Ord, B: Ord>(
        &mut self,
        left: &SparseLaurent<A, C>,
        right: &SparseLaurent<B, C>,
        powers: impl Fn(&A, &B) -> P,
    ) where
        for<'a, 'b> &'a C: Mul<&'b C, Output = C>,
    {
        let Ok(()) = self.try_add_product(
            left,
            right,
            |_| Ok::<_, Infallible>(()),
            |a, b| Ok(powers(a, b)),
            |x, y| x * y,
            |_, _| Ok(()),
        );
    }

    /// Exact long division for signed or positive coefficients. `shift` computes
    /// the quotient exponent and must enforce the coordinatewise valuation floor.
    /// `None` denotes a zero divisor, inexact coefficient or unsigned underflow.
    pub fn try_divide_exact<E: From<Cancelled>>(
        mut self,
        divisor: &Self,
        mut shift: impl FnMut(&P, &P) -> Result<P, E>,
        sum: impl Fn(&P, &P) -> Result<P, E>,
        mut check: impl FnMut(usize, &C) -> Result<(), E>,
    ) -> Result<Option<Self>, E>
    where
        C: num_traits::CheckedSub + PartialEq,
        for<'a, 'b> &'a C: Div<&'b C, Output = C> + Mul<&'b C, Output = C>,
    {
        let Some((head, leading)) = divisor.0.last_key_value() else {
            return Ok(None);
        };
        let mut quotient = Self::default();
        while let Some((powers, coefficient)) = self.0.pop_last() {
            check_cancelled()?;
            let exponent = shift(&powers, head)?;
            let scale = &coefficient / leading;
            if &scale * leading != coefficient || sum(&exponent, head)? != powers {
                return Ok(None);
            }
            // The leading monomial has already been removed. Every other
            // product must strictly decrease the current leading power.
            for (p, c) in divisor.terms().take(divisor.0.len() - 1) {
                check_cancelled()?;
                let key = sum(&exponent, p)?;
                if key >= powers {
                    return Ok(None);
                }
                let entry = self.0.entry(key);
                let previous = match &entry {
                    Entry::Occupied(slot) => slot.get(),
                    Entry::Vacant(_) => &C::zero(),
                };
                let Some(next) = previous.checked_sub(&(&scale * c)) else {
                    return Ok(None);
                };
                if next.is_zero() {
                    if let Entry::Occupied(slot) = entry {
                        slot.remove();
                    }
                } else {
                    entry.insert_entry(next);
                }
            }
            quotient.try_add_term(exponent, scale, &mut check)?;
        }
        Ok(Some(quotient))
    }

    pub fn coefficient(&self, powers: &P) -> C
    where
        C: Clone,
    {
        self.0.get(powers).cloned().unwrap_or_else(C::zero)
    }
}

impl<P: Ord, C: Zero + AddAssign> SparseLaurent<P, C>
where
    for<'a, 'b> &'a C: Mul<&'b C, Output = C>,
{
    /// Full convolution with a fallible monomial law, e.g. adding a power
    /// and merging a multiset of formal factors. No group inverse is required.
    pub fn multiply_by<M: LaurentMeter<C>>(
        &self,
        rhs: &Self,
        meter: &mut M,
        power: impl Fn(&P, &P) -> Result<P, M::Error>,
    ) -> Result<Self, M::Error> {
        self.convolve(rhs, meter, |a, b| power(a, b).map(Some))
    }

    /// Full convolution with checked group addition and a caller-supplied budget.
    pub fn multiply_metered<M: LaurentMeter<C>>(
        &self,
        rhs: &Self,
        meter: &mut M,
    ) -> Result<Self, M::Error>
    where
        P: ExponentGroup,
    {
        self.multiply_by(rhs, meter, |a, b| a.checked_add(b).map_err(Into::into))
    }

    /// Multiply scalar series through an inclusive absolute power. `None`
    /// retains the full product. Truncate only *after* adding signed powers:
    /// a high term can combine with a pole to give a low term.
    pub fn multiply_truncated<M: LaurentMeter<C>>(
        &self,
        rhs: &Self,
        through: Option<P>,
        meter: &mut M,
    ) -> Result<Self, M::Error>
    where
        P: ExponentGroup + Copy + Into<i128>,
    {
        let Some(limit) = through else {
            return self.multiply_metered(rhs, meter);
        };
        self.convolve(rhs, meter, |a, b| {
            let left: i128 = (*a).into();
            let total = left
                .checked_add((*b).into())
                .ok_or(LaurentError::ExponentOverflow)?;
            if total > limit.into() {
                return Ok(None);
            }
            Ok(Some(a.checked_add(b)?))
        })
    }

    // A missing exponent ends the ordered row. Do not charge or form discarded products.
    fn convolve<M: LaurentMeter<C>>(
        &self,
        rhs: &Self,
        meter: &mut M,
        power: impl Fn(&P, &P) -> Result<Option<P>, M::Error>,
    ) -> Result<Self, M::Error> {
        let mut result = Self::default();
        for (a, x) in self.terms() {
            check_cancelled().map_err(LaurentError::from)?;
            for (index, (b, y)) in rhs.terms().enumerate() {
                check_cancelled().map_err(LaurentError::from)?;
                let Some(p) = power(a, b)? else {
                    // With an ordered cutoff, all later rows then also start above it.
                    if index == 0 {
                        return Ok(result);
                    }
                    break;
                };
                meter.charge(1)?;
                if let Some((count, c)) = result.accumulate(p, x * y, Zero::is_zero) {
                    meter.check(count, c)?;
                }
            }
        }
        Ok(result)
    }
}

impl<P: ExponentGroup + Copy + Into<i128> + TryFrom<i128>> SparseLaurent<P, BigRational> {
    /// Formal reciprocal through an inclusive absolute power, treating omitted
    /// input coefficients as zero. For valuation `v`, terms through `through + 2v`
    /// of the input suffice. A nonzero monomial needs no tail expansion.
    pub fn inverse_truncated<M: LaurentMeter<BigRational>>(
        &self,
        through: P,
        meter: &mut M,
    ) -> Result<Self, M::Error> {
        let zero = P::try_from(0).map_err(|_| LaurentError::ExponentOverflow)?;
        Self::monomial(zero, BigRational::one()).divide_truncated(self, through, meter)
    }

    /// Formal quotient through an inclusive absolute power. Omitted input terms
    /// count as zero. Only nonzero residuals schedule further products, so an
    /// exact short quotient does not require expanding the divisor’s reciprocal.
    pub fn divide_truncated<M: LaurentMeter<BigRational>>(
        &self,
        divisor: &Self,
        through: P,
        meter: &mut M,
    ) -> Result<Self, M::Error> {
        self.divide_series(divisor, Some(through.into()), meter)
    }

    /// Divide finite Laurent polynomials, rejecting a nonterminating expansion
    /// with [`LaurentError::InexactDivision`] rather than truncating it.
    pub fn divide_exact_series<M: LaurentMeter<BigRational>>(
        &self,
        divisor: &Self,
        meter: &mut M,
    ) -> Result<Self, M::Error> {
        self.divide_series(divisor, None, meter)
    }

    fn divide_series<M: LaurentMeter<BigRational>>(
        &self,
        divisor: &Self,
        through: Option<i128>,
        meter: &mut M,
    ) -> Result<Self, M::Error> {
        check_cancelled().map_err(LaurentError::from)?;
        let (&valuation, leading) = divisor
            .0
            .first_key_value()
            .ok_or(LaurentError::ZeroDivisor)?;
        // An exact quotient has degree deg(self) - deg(divisor). Residuals
        // above that degree must *cancel*, not simply be cut off.
        let exact_degree = match (through, self.0.last_key_value(), divisor.0.last_key_value()) {
            (None, Some((&a, _)), Some((&b, _))) => Some(
                a.into()
                    .checked_sub(b.into())
                    .ok_or(LaurentError::ExponentOverflow)?,
            ),
            _ => None,
        };
        let mut quotient = Self::default();
        let mut pending = SparseLaurent::<i128, BigRational>::default();
        for (&p, c) in self.terms() {
            check_cancelled().map_err(LaurentError::from)?;
            let degree: i128 = p.into();
            let power = degree
                .checked_sub(valuation.into())
                .ok_or(LaurentError::ExponentOverflow)?;
            if through.is_some_and(|stop| power > stop) {
                break;
            }
            let normalized = c / leading;
            meter.check(pending.0.len() + 1, &normalized)?;
            pending.0.insert(power, normalized);
        }
        while let Some((power, coefficient)) = pending.0.pop_first() {
            check_cancelled().map_err(LaurentError::from)?;
            if exact_degree.is_some_and(|maximum| power > maximum) {
                return Err(LaurentError::InexactDivision.into());
            }
            let key = P::try_from(power).map_err(|_| LaurentError::ExponentOverflow)?;
            meter.check(quotient.0.len() + 1, &coefficient)?;
            for (&p, c) in divisor.terms().skip(1) {
                check_cancelled().map_err(LaurentError::from)?;
                let degree: i128 = p.into();
                let next = degree
                    .checked_sub(valuation.into())
                    .and_then(|gap| power.checked_add(gap))
                    .ok_or(LaurentError::ExponentOverflow)?;
                if through.is_some_and(|stop| next > stop) {
                    break;
                }
                meter.charge(1)?;
                pending.try_add_term(next, -(&coefficient * c) / leading, |count, value| {
                    meter.check(count, value)
                })?;
            }
            quotient.0.insert(key, coefficient);
        }
        Ok(quotient)
    }
}

impl<P: Ord> SparseLaurent<P, Expr> {
    /// Expand symbolic coefficients before merging. A guarded zero is still
    /// part of the support because dropping it would enlarge the domain.
    pub fn from_expanded_terms(
        terms: impl IntoIterator<Item = (P, Expr)>,
    ) -> Result<Self, LaurentError> {
        let mut result = Self::default();
        for (p, c) in terms {
            check_cancelled()?;
            result.add_expanded_term(p, expand(&c)?);
        }
        Ok(result)
    }

    /// Accumulate an already expanded coefficient without losing domain guards.
    pub fn add_expanded_term(&mut self, power: P, coefficient: Expr) {
        let _ = self.accumulate(power, coefficient, unguarded_zero);
    }

    /// Expand every product before summation so symbolic cancellations are exact.
    pub fn multiply_expanded<M: LaurentMeter<Expr>>(
        &self,
        rhs: &Self,
        meter: &mut M,
    ) -> Result<Self, M::Error>
    where
        P: ExponentGroup,
    {
        check_cancelled().map_err(LaurentError::from)?;
        let left: Vec<_> = self.terms().collect();
        let right: Vec<_> = rhs.terms().collect();
        let pairs = super::ordered::product_pairs(
            &left,
            &right,
            |a, b| a.0.checked_add(b.0),
            || LaurentError::ExponentOverflow,
        );
        let mut result = Self::default();
        for pair in pairs {
            check_cancelled().map_err(LaurentError::from)?;
            let (power, &(_, x), &(_, y)) = pair?;
            meter.charge(1)?;
            let coefficient = expand(&(x * y)).map_err(LaurentError::from)?;
            if let Some((count, c)) = result.accumulate(power, coefficient, unguarded_zero) {
                meter.check(count, c)?;
            }
        }
        Ok(result)
    }
}

fn unguarded_zero(c: &Expr) -> bool {
    c.is_zero() && c.domain_conditions().is_empty()
}

impl<P: Ord, C: Zero + AddAssign> FromIterator<(P, C)> for SparseLaurent<P, C> {
    fn from_iter<T: IntoIterator<Item = (P, C)>>(terms: T) -> Self {
        let mut result = Self::default();
        for (p, c) in terms {
            result.add_term(p, c);
        }
        result
    }
}

impl ExponentGroup for i32 {
    fn checked_add(&self, rhs: &Self) -> Result<Self, LaurentError> {
        (*self)
            .checked_add(*rhs)
            .ok_or(LaurentError::ExponentOverflow)
    }
    fn checked_sub(&self, rhs: &Self) -> Result<Self, LaurentError> {
        (*self)
            .checked_sub(*rhs)
            .ok_or(LaurentError::ExponentOverflow)
    }
    fn checked_neg(&self) -> Result<Self, LaurentError> {
        (*self).checked_neg().ok_or(LaurentError::ExponentOverflow)
    }
}

impl ExponentGroup for i64 {
    fn checked_add(&self, rhs: &Self) -> Result<Self, LaurentError> {
        (*self)
            .checked_add(*rhs)
            .ok_or(LaurentError::ExponentOverflow)
    }
    fn checked_sub(&self, rhs: &Self) -> Result<Self, LaurentError> {
        (*self)
            .checked_sub(*rhs)
            .ok_or(LaurentError::ExponentOverflow)
    }
    fn checked_neg(&self) -> Result<Self, LaurentError> {
        (*self).checked_neg().ok_or(LaurentError::ExponentOverflow)
    }
}

impl<const N: usize> ExponentGroup for [BigInt; N] {
    fn checked_add(&self, rhs: &Self) -> Result<Self, LaurentError> {
        Ok(sum(self, rhs))
    }
    fn checked_sub(&self, rhs: &Self) -> Result<Self, LaurentError> {
        Ok(difference(self, rhs))
    }
    fn checked_neg(&self) -> Result<Self, LaurentError> {
        Ok(self.each_ref().map(std::ops::Neg::neg))
    }
}

impl<const N: usize> ExponentGroup for [i64; N] {
    fn checked_add(&self, rhs: &Self) -> Result<Self, LaurentError> {
        combine_coordinates(*self, rhs, ExponentGroup::checked_add)
    }
    fn checked_sub(&self, rhs: &Self) -> Result<Self, LaurentError> {
        combine_coordinates(*self, rhs, ExponentGroup::checked_sub)
    }
    fn checked_neg(&self) -> Result<Self, LaurentError> {
        combine_coordinates([0; N], self, ExponentGroup::checked_sub)
    }
}

impl ExponentGroup for Box<[i32]> {
    fn checked_add(&self, rhs: &Self) -> Result<Self, LaurentError> {
        combine_coordinates(self.clone(), rhs, ExponentGroup::checked_add)
    }
    fn checked_sub(&self, rhs: &Self) -> Result<Self, LaurentError> {
        combine_coordinates(self.clone(), rhs, ExponentGroup::checked_sub)
    }
    fn checked_neg(&self) -> Result<Self, LaurentError> {
        combine_coordinates(
            vec![0; self.len()].into_boxed_slice(),
            self,
            ExponentGroup::checked_sub,
        )
    }
}

fn combine_coordinates<P: AsMut<[I]>, I>(
    mut left: P,
    right: &[I],
    op: impl Fn(&I, &I) -> Result<I, LaurentError>,
) -> Result<P, LaurentError> {
    let coordinates = left.as_mut();
    if coordinates.len() != right.len() {
        return Err(LaurentError::RankMismatch {
            left: coordinates.len(),
            right: right.len(),
        });
    }
    for (x, y) in coordinates.iter_mut().zip(right) {
        check_cancelled()?;
        *x = op(x, y)?;
    }
    Ok(left)
}

impl<P, C> IntoIterator for SparseLaurent<P, C> {
    type Item = (P, C);
    type IntoIter = std::collections::btree_map::IntoIter<P, C>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

impl<const N: usize, P: Ord, C: Zero + AddAssign> SparseLaurent<[P; N], C> {
    pub fn one() -> Self
    where
        P: Zero,
        C: One,
    {
        Self::monomial(std::array::from_fn(|_| P::zero()), C::one())
    }

    pub fn map_exponents(&self, map: impl Fn(&P) -> P) -> Self
    where
        C: Clone,
    {
        self.terms()
            .map(|(p, c)| (p.each_ref().map(&map), c.clone()))
            .collect()
    }
}

impl<const N: usize, P: Ord, C: Zero + AddAssign> SparseLaurent<[P; N], C>
where
    for<'a, 'b> &'a P: Add<&'b P, Output = P>,
    for<'a, 'b> &'a C: Mul<&'b C, Output = C>,
{
    pub fn try_multiply<E>(
        &self,
        rhs: &Self,
        mut poll: impl FnMut() -> Result<(), E>,
    ) -> Result<Self, E> {
        let mut result = Self::default();
        result.try_add_product(
            self,
            rhs,
            |_| poll(),
            |a, b| Ok(std::array::from_fn(|i| &a[i] + &b[i])),
            |x, y| x * y,
            |_, _| Ok(()),
        )?;
        Ok(result)
    }

    pub fn multiply(&self, rhs: &Self) -> Self {
        let Ok(product) = self.try_multiply(rhs, || Ok::<_, Infallible>(()));
        product
    }
}

impl<C: Zero + AddAssign> UniLaurentPoly<C> {
    pub fn univariate<E: Into<BigInt>>(
        terms: impl IntoIterator<Item = (E, C)>,
    ) -> Result<Self, Cancelled> {
        Self::from_terms(terms.into_iter().map(|(e, c)| ([e.into()], c)))
    }
}

impl<const N: usize, C: Clone + Zero + AddAssign> LaurentPoly<N, C> {
    /// Coordinatewise minima and maxima of the nonzero support.
    pub fn degree_bounds(&self) -> Result<Option<DegreeBounds<N>>, Cancelled> {
        let mut powers = self.0.keys();
        let Some(first) = powers.next() else {
            return Ok(None);
        };
        let (mut lower, mut upper) = (first.clone(), first.clone());
        for p in powers {
            check_cancelled()?;
            for i in 0..N {
                if p[i] < lower[i] {
                    lower[i].clone_from(&p[i]);
                }
                if p[i] > upper[i] {
                    upper[i].clone_from(&p[i]);
                }
            }
        }
        Ok(Some((lower, upper)))
    }

    /// Multiply by a unit monomial.
    pub fn shift(&self, offset: &[BigInt; N]) -> Result<Self, Cancelled> {
        Self::from_terms(self.terms().map(|(p, c)| (sum(p, offset), c.clone())))
    }

    /// Invert all variables, fixing the coefficients.
    pub fn bar(&self) -> Result<Self, Cancelled> {
        Self::from_terms(
            self.terms()
                .map(|(p, c)| (std::array::from_fn(|i| -&p[i]), c.clone())),
        )
    }

    /// Exact specialization; a pole is not an implicit zero.
    pub fn evaluate(&self, values: &[BigRational; N]) -> Result<BigRational, LaurentError>
    where
        C: Into<BigRational>,
    {
        let mut result = BigRational::zero();
        for (powers, coefficient) in self.terms() {
            check_cancelled()?;
            let mut term: BigRational = coefficient.clone().into();
            for (i, (point, exponent)) in values.iter().zip(powers).enumerate() {
                if point.is_zero() && exponent.is_negative() {
                    return Err(LaurentError::Pole(i));
                }
                term *= power(point, exponent)?;
            }
            result += term;
        }
        Ok(result)
    }
}

impl<const N: usize> LaurentPoly<N> {
    /// Exact lexicographic division. For a product, each coordinatewise
    /// minimum is additive, giving a lower bound even for Laurent powers.
    pub fn divide_exact(&self, divisor: &Self) -> Result<Self, LaurentError> {
        if divisor.is_zero() {
            return Err(LaurentError::ZeroDivisor);
        }
        let Some((lower, _)) = self.degree_bounds()? else {
            return Ok(Self::default());
        };
        let (minimum, _) = divisor.degree_bounds()?.expect("nonempty divisor");
        let floor = difference(&lower, &minimum);
        self.clone()
            .try_divide_exact(
                divisor,
                |powers, head| {
                    let shift = difference(powers, head);
                    if shift.iter().zip(&floor).any(|(e, bound)| e < bound) {
                        return Err(LaurentError::InexactDivision);
                    }
                    Ok(shift)
                },
                |a, b| Ok(sum(a, b)),
                |_, _| Ok(()),
            )?
            .ok_or(LaurentError::InexactDivision)
    }
}

impl<P: Clone + Ord, C: Clone + Zero + AddAssign> Add for &SparseLaurent<P, C> {
    type Output = Result<SparseLaurent<P, C>, Cancelled>;

    fn add(self, rhs: Self) -> Self::Output {
        SparseLaurent::from_terms(
            self.terms()
                .chain(rhs.terms())
                .map(|(p, c)| (p.clone(), c.clone())),
        )
    }
}

impl<P: Clone + Ord, C: Clone + Zero + AddAssign + std::ops::Neg<Output = C>> Sub
    for &SparseLaurent<P, C>
{
    type Output = Result<SparseLaurent<P, C>, Cancelled>;

    fn sub(self, rhs: Self) -> Self::Output {
        let mut result = self.clone();
        for (p, c) in rhs.terms() {
            check_cancelled()?;
            result.add_term(p.clone(), -c.clone());
        }
        Ok(result)
    }
}

impl<const N: usize, C: Clone + Zero + AddAssign> Mul for &LaurentPoly<N, C>
where
    for<'a> C: Mul<&'a C, Output = C>,
{
    type Output = Result<LaurentPoly<N, C>, Cancelled>;

    fn mul(self, rhs: Self) -> Self::Output {
        let mut result = LaurentPoly::default();
        result.try_add_product(
            self,
            rhs,
            |_| check_cancelled(),
            |a, b| {
                check_cancelled()?;
                Ok(sum(a, b))
            },
            |x, y| x.clone() * y,
            |_, _| Ok(()),
        )?;
        Ok(result)
    }
}

impl<const N: usize> fmt::Display for LaurentPoly<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_zero() {
            return f.write_str("0");
        }
        for (k, (powers, coefficient)) in self.terms().rev().enumerate() {
            match (k == 0, coefficient.is_negative()) {
                (true, false) => {}
                (true, true) => f.write_str("-")?,
                (false, true) => f.write_str(" - ")?,
                (false, false) => f.write_str(" + ")?,
            }
            let magnitude = coefficient.magnitude();
            let mut printed = !magnitude.is_one() || powers.iter().all(Zero::is_zero);
            if printed {
                write!(f, "{magnitude}")?;
            }
            for (i, exponent) in powers.iter().enumerate() {
                if exponent.is_zero() {
                    continue;
                }
                if printed {
                    f.write_str("*")?;
                }
                f.write_str("x")?;
                if N != 1 {
                    write!(f, "{}", i + 1)?;
                }
                if !exponent.is_one() {
                    write!(f, "^{exponent}")?;
                }
                printed = true;
            }
        }
        Ok(())
    }
}

fn sum<const N: usize>(a: &[BigInt; N], b: &[BigInt; N]) -> [BigInt; N] {
    std::array::from_fn(|i| &a[i] + &b[i])
}

fn difference<const N: usize>(a: &[BigInt; N], b: &[BigInt; N]) -> [BigInt; N] {
    std::array::from_fn(|i| &a[i] - &b[i])
}

fn power(point: &BigRational, exponent: &BigInt) -> Result<BigRational, Cancelled> {
    let factor = if exponent.is_negative() {
        point.recip()
    } else {
        point.clone()
    };
    let mut value = BigRational::one();
    let e = exponent.magnitude();
    for bit in (0..e.bits()).rev() {
        check_cancelled()?;
        value = &value * &value;
        if e.bit(bit) {
            value *= &factor;
        }
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_groups_reject_overflow_and_mismatched_dynamic_ranks() {
        assert_eq!(
            ExponentGroup::checked_neg(&i32::MIN),
            Err(LaurentError::ExponentOverflow)
        );
        assert_eq!(
            ExponentGroup::checked_sub(&i64::MIN, &1),
            Err(LaurentError::ExponentOverflow)
        );
        assert_eq!(
            [2_i64, i64::MAX].checked_add(&[1, 1]),
            Err(LaurentError::ExponentOverflow)
        );
        let wide = [BigInt::from(i64::MIN)];
        assert_eq!(wide.checked_neg().unwrap(), [BigInt::one() << 63]);
        let a: Box<[i32]> = vec![2, -3].into();
        let b: Box<[i32]> = vec![-1].into();
        assert_eq!(
            a.checked_add(&b),
            Err(LaurentError::RankMismatch { left: 2, right: 1 })
        );
        assert_eq!(
            a.checked_add(&a.checked_neg().unwrap()).unwrap().as_ref(),
            &[0, 0]
        );
    }

    #[test]
    fn cutoff_keeps_pole_cross_terms_and_charges_only_retained_products() {
        struct Budget(usize);
        impl LaurentMeter<BigInt> for Budget {
            type Error = LaurentError;
            fn charge(&mut self, work: usize) -> Result<(), LaurentError> {
                self.0 += work;
                Ok(())
            }
        }
        let a = SparseLaurent::from_terms([(-4_i64, BigInt::one()), (i64::MAX, BigInt::one())])
            .unwrap();
        let b = SparseLaurent::from_terms([(4_i64, BigInt::one()), (8, BigInt::one())]).unwrap();
        let mut budget = Budget(0);
        let product = a.multiply_truncated(&b, Some(0), &mut budget).unwrap();
        assert_eq!(product, SparseLaurent::monomial(0, BigInt::one()));
        assert_eq!(budget.0, 1);
        assert_eq!(
            a.multiply_truncated(&b, None, &mut CancelOnly),
            Err(LaurentError::ExponentOverflow)
        );
        assert_eq!(std::mem::size_of::<CancelOnly>(), 0);
    }

    #[test]
    fn direct_division_cancels_dense_tails_and_preserves_signed_orders() {
        let one = BigRational::one();
        let f = SparseLaurent::from_terms([(-3_i64, one.clone()), (-2, -one.clone())]).unwrap();
        assert_eq!(
            f.divide_truncated(&f, 1_000_000_000, &mut CancelOnly)
                .unwrap(),
            SparseLaurent::monomial(0, one.clone())
        );
        let g = SparseLaurent::monomial(-5, one.clone());
        assert_eq!(
            g.divide_truncated(&f, 0, &mut CancelOnly).unwrap(),
            SparseLaurent::from_terms([(-2, one.clone()), (-1, one.clone()), (0, one)]).unwrap()
        );
        assert_eq!(
            g.divide_truncated(&SparseLaurent::default(), 0, &mut CancelOnly),
            Err(LaurentError::ZeroDivisor)
        );
    }

    #[test]
    fn exact_series_division_rejects_an_uncancelled_tail() {
        let one = BigRational::one();
        let divisor = SparseLaurent::from_terms([(-1_i64, one.clone()), (0, one.clone())]).unwrap();
        let numerator = SparseLaurent::from_terms([(0, one.clone()), (2, -one.clone())]).unwrap();
        let quotient = numerator
            .divide_exact_series(&divisor, &mut CancelOnly)
            .unwrap();
        assert_eq!(
            quotient,
            SparseLaurent::from_terms([(1, one.clone()), (2, -one.clone())]).unwrap()
        );
        assert_eq!(
            SparseLaurent::monomial(0, one).divide_exact_series(&divisor, &mut CancelOnly),
            Err(LaurentError::InexactDivision)
        );
        assert!(
            SparseLaurent::default()
                .divide_exact_series(&divisor, &mut CancelOnly)
                .unwrap()
                .is_zero()
        );
    }

    #[test]
    fn reciprocal_tracks_absolute_order_and_skips_sparse_gaps() {
        let one = BigRational::one();
        let f =
            SparseLaurent::from_terms([(-2_i32, one.clone()), (-1, one.clone()), (0, one.clone())])
                .unwrap();
        assert!(f.inverse_truncated(1, &mut CancelOnly).unwrap().is_zero());
        let g = f.inverse_truncated(20, &mut CancelOnly).unwrap();
        assert_eq!(g.valuation(), Some(&2));
        assert_eq!(g.coefficient(&4), BigRational::zero());
        assert_eq!(
            f.multiply_truncated(&g, Some(18), &mut CancelOnly).unwrap(),
            SparseLaurent::monomial(0, one.clone())
        );
        let gap = 1_000_000_000_i64;
        let sparse =
            SparseLaurent::from_terms([(gap, one.clone()), (2 * gap, -one.clone())]).unwrap();
        let inverse = sparse.inverse_truncated(gap, &mut CancelOnly).unwrap();
        assert_eq!(
            inverse,
            SparseLaurent::from_terms([(-gap, one.clone()), (0, one.clone()), (gap, one)]).unwrap()
        );
        assert_eq!(
            SparseLaurent::<i64, BigRational>::default().inverse_truncated(1, &mut CancelOnly),
            Err(LaurentError::ZeroDivisor)
        );
    }

    #[test]
    fn custom_monomial_product_collects_equal_factor_multisets() {
        let f = SparseLaurent::from_terms([
            ((-1_i64, vec![3_u64]), BigRational::one()),
            ((2, vec![5]), BigRational::one()),
        ])
        .unwrap();
        let square = f
            .multiply_by(&f, &mut CancelOnly, |(p, x), (q, y)| {
                let power = ExponentGroup::checked_add(p, q)?;
                let mut factors: Vec<_> = x.iter().chain(y).copied().collect();
                factors.sort_unstable();
                Ok((power, factors))
            })
            .unwrap();
        assert_eq!(square.terms().len(), 3);
        assert_eq!(
            square.coefficient(&(1, vec![3, 5])),
            BigRational::from_integer(2.into())
        );
    }

    #[test]
    fn symbolic_products_expand_and_preserve_guarded_zeros() {
        let x = Expr::symbol("x");
        let left = SparseLaurent::from_expanded_terms([(-1_i32, &x + 1)]).unwrap();
        let right = SparseLaurent::from_expanded_terms([(1_i32, &x - 1)]).unwrap();
        let mut product = left.multiply_expanded(&right, &mut CancelOnly).unwrap();
        product.add_expanded_term(0, 1 - &x * &x);
        assert!(product.is_zero());
        product.add_expanded_term(0, x.div(&x).unwrap() - 1);
        let zero = &product.as_map()[&0];
        assert!(zero.is_zero());
        assert!(!zero.domain_conditions().is_empty());
    }

    #[test]
    fn series_kernels_poll_cancellation() {
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        let f = SparseLaurent::monomial(1_i64, BigRational::one());
        symrs_core::with_cancellation(&token, || {
            assert!(matches!(
                f.multiply_metered(&f, &mut CancelOnly),
                Err(LaurentError::Cancelled(_))
            ));
            assert!(matches!(
                f.inverse_truncated(3, &mut CancelOnly),
                Err(LaurentError::Cancelled(_))
            ));
        });
    }

    #[test]
    fn positive_division_rejects_negative_remainders() {
        use num_bigint::BigUint;
        let unit = BigUint::one();
        let divisor: SparseLaurent<_, _> = [(0_i32, unit.clone()), (1, unit.clone())]
            .into_iter()
            .collect();
        let divide = |p: SparseLaurent<i32, BigUint>| {
            p.try_divide_exact(
                &divisor,
                |a, b| Ok::<_, Cancelled>(a - b),
                |a, b| Ok(a + b),
                |_, _| Ok(()),
            )
            .unwrap()
        };
        assert_eq!(divide(SparseLaurent::monomial(2, unit.clone())), None);
        let dividend = [(-2, unit.clone()), (-1, unit.clone())]
            .into_iter()
            .collect();
        assert_eq!(divide(dividend), Some(SparseLaurent::monomial(-2, unit)));
    }

    #[test]
    fn univariate_cancellation_and_bar_involution() {
        let p = UniLaurentPoly::<BigInt>::univariate([
            (1, 1.into()),
            (-1, (-1).into()),
            (3, 5.into()),
            (3, (-5).into()),
        ])
        .unwrap();
        assert_eq!(
            p.as_map(),
            &BTreeMap::from([([1.into()], 1.into()), ([(-1).into()], (-1).into())])
        );
        let bar = p.bar().unwrap();
        assert_eq!(bar.bar().unwrap(), p);
        assert!((&p + &bar).unwrap().is_zero());
        assert_eq!(
            (&p * &bar).unwrap().as_map(),
            &BTreeMap::from([
                ([2.into()], (-1).into()),
                ([0.into()], 2.into()),
                ([(-2).into()], (-1).into())
            ])
        );
        assert_eq!(
            p.evaluate(&[BigRational::from_integer(2.into())]).unwrap(),
            BigRational::new(3.into(), 2.into())
        );
        assert_eq!(
            p.evaluate(&[BigRational::zero()]),
            Err(LaurentError::Pole(0))
        );
    }

    #[test]
    fn multivariate_shift_division_and_sparse_support() {
        let f = LaurentPoly::<2>::from_terms([
            ([2.into(), (-3).into()], 2.into()),
            ([0.into(), 1.into()], 1.into()),
        ])
        .unwrap();
        let g = f.shift(&[(-5).into(), 4.into()]).unwrap();
        assert_eq!(
            g.as_map(),
            &BTreeMap::from([
                ([(-3).into(), 1.into()], 2.into()),
                ([(-5).into(), 5.into()], 1.into())
            ])
        );
        assert_eq!(
            g.degree_bounds().unwrap(),
            Some(([(-5).into(), 1.into()], [(-3).into(), 5.into()]))
        );
        let product = (&g * &f).unwrap();
        assert_eq!(product.divide_exact(&f).unwrap(), g);
        assert_eq!(f.divide_exact(&product), Err(LaurentError::InexactDivision));
        assert!((&g - &g).unwrap().is_zero());
        let wide = UniLaurentPoly::monomial([i64::MIN.into()], BigInt::one());
        assert_eq!(
            wide.bar().unwrap().coefficient(&[BigInt::one() << 63]),
            BigInt::one()
        );
        let positive = SparseLaurent::<Box<[i32]>, num_bigint::BigUint>::from_terms([
            (vec![1, 0, -1].into(), 2u32.into()),
            (vec![1, 0, -1].into(), 3u32.into()),
        ])
        .unwrap();
        assert_eq!(positive.terms().next().unwrap().1, &5u32.into());
    }

    #[test]
    fn dense_windows_shift_across_zero_and_cancel_exactly() {
        for n in [32, 128, 512] {
            let f = UniLaurentPoly::univariate((0..n).map(|k| (k, BigInt::one()))).unwrap();
            let conjugate = f.bar().unwrap();
            let timer = std::time::Instant::now();
            let product = (&f * &conjugate).unwrap();
            eprintln!("Laurent terms {n}: {:?}", timer.elapsed());
            assert_eq!(product.terms().len(), 2 * n - 1);
            assert_eq!(product.coefficient(&[0.into()]), BigInt::from(n));
            assert_eq!(product.bar().unwrap(), product);
        }
    }
}
