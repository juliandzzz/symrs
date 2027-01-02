use std::cmp::Ordering;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use super::{
    GroebnerBasisError, GroebnerLimits, GroebnerResource, GroebnerStats, MonomialOrder, RowOrder,
    resource_error,
};
use crate::{Monomial, PackedMonomial, Polynomial, PolynomialError, Symbol};

type Terms = Vec<(PackedMonomial, BigInt)>;

/// A primitive integer representative of a monic basis element.
#[derive(Clone, PartialEq, Eq)]
pub(super) struct BasisRow {
    terms: Terms,
    sugar: u64,
    order: RowOrder,
}

/// An exact polynomial with a common positive denominator, not necessarily reduced.
pub(super) struct ScaledRow {
    terms: Terms,
    denominator: BigInt,
    sugar: u64,
    order: RowOrder,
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

    pub(super) fn leading_coefficient(&self) -> &BigInt {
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
        order: impl Into<RowOrder>,
    ) -> Self {
        let order = order.into();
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
                if denominator.is_one() || denominator == &common {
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
        if order.primary != MonomialOrder::Lex || !positions.is_sorted() {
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

    pub(super) fn into_integers(self) -> (BigInt, Terms) {
        (self.denominator, self.terms)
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
        let bounded_terms = limits.max_terms_per_polynomial < usize::MAX;
        let bounded_bits = limits.max_coefficient_bits < u64::MAX;
        let mut buckets = Geobucket::from_terms(self.terms, self.order);
        let mut non_unit_steps: u32 = 0;
        while let Some((monomial, coefficient)) = buckets.pop_leading() {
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
                let (factor, multiple_factor) =
                    coprime_parts(reducer.leading_coefficient(), &coefficient);
                if !factor.is_one() {
                    self.denominator = scale(&self.denominator, &factor);
                    buckets.scale_all(&factor);
                    scale_terms(&mut remainder, &factor);
                    non_unit_steps += 1;
                }
                let multiple = reducer.shifted_by(&shift, &multiple_factor)?;
                if bounded_bits || bounded_terms {
                    check_scaled(&multiple, &self.denominator, limits, stats)?;
                }
                // Drop the cancelled leading term of `multiple` directly (since `pop_leading`
                // already removed `monomial`, subtracting the remaining tail cancels it).
                buckets.subtract_tail(&multiple, &monomial);
                if !self.denominator.is_one()
                    && (bounded_bits || non_unit_steps >= 64 || self.denominator.bits() > 256)
                {
                    buckets.cancel_common_denominator(&mut self.denominator, &mut remainder);
                    non_unit_steps = 0;
                }
                if bounded_terms && buckets.total_terms > limits.max_terms_per_polynomial {
                    buckets.collapse();
                    check_term_count(buckets.total_terms, limits, stats)?;
                }
                if bounded_bits {
                    buckets.check_bits(&self.denominator, limits, stats)?;
                }
            } else {
                remainder.push((monomial, coefficient));
                check_term_count(remainder.len(), limits, stats)?;
            }
        }
        remainder.reverse();
        let mut result = Self {
            terms: remainder,
            denominator: self.denominator,
            sugar: self.sugar,
            order: self.order,
        };
        result.cancel_common_denominator_final();
        check_scaled(&result.terms, &result.denominator, limits, stats)?;
        Ok(result)
    }

    fn cancel_common_denominator_final(&mut self) {
        if self.denominator.is_one() {
            return;
        }
        let mut common = self.denominator.clone();
        for (_, coefficient) in &self.terms {
            if common.is_one() {
                return;
            }
            common = gcd(&common, coefficient);
        }
        if !common.is_one() {
            self.denominator /= &common;
            divide_terms(&mut self.terms, &common);
        }
    }
}

/// Monomial entry with cached total degree for O(1) graded-order comparisons.
struct BucketEntry {
    monomial: PackedMonomial,
    degree: u64,
    coeff: BigInt,
}

struct Bucket {
    terms: Vec<BucketEntry>,
    scale: BigInt,
}

/// Yan's geobucket structure for amortized O(k log N) sparse polynomial reduction.
struct Geobucket {
    buckets: Vec<Bucket>,
    order: RowOrder,
    total_terms: usize,
}

impl Geobucket {
    fn from_terms(terms: Terms, order: RowOrder) -> Self {
        let entries: Vec<BucketEntry> = terms
            .into_iter()
            .map(|(monomial, coeff)| {
                let degree = order.degree(&monomial);
                BucketEntry {
                    monomial,
                    degree,
                    coeff,
                }
            })
            .collect();
        let total_terms = entries.len();
        if total_terms == 0 {
            return Self {
                buckets: Vec::new(),
                order,
                total_terms: 0,
            };
        }
        let idx = bucket_index(total_terms);
        let mut buckets: Vec<Bucket> = (0..=idx)
            .map(|_| Bucket {
                terms: Vec::new(),
                scale: BigInt::one(),
            })
            .collect();
        buckets[idx].terms = entries;
        Self {
            buckets,
            order,
            total_terms,
        }
    }

    fn scale_all(&mut self, factor: &BigInt) {
        for bucket in &mut self.buckets {
            if !bucket.terms.is_empty() {
                bucket.scale *= factor;
            }
        }
    }

    fn subtract_tail(
        &mut self,
        multiple: &[(PackedMonomial, BigInt)],
        cancelled_lm: &PackedMonomial,
    ) {
        let entries: Vec<BucketEntry> = multiple
            .iter()
            .filter(|(m, _)| m != cancelled_lm)
            .map(|(m, c)| BucketEntry {
                degree: self.order.degree(m),
                monomial: m.clone(),
                coeff: -c.clone(),
            })
            .collect();
        if entries.is_empty() {
            return;
        }
        self.insert_entries(entries);
    }

    fn insert_entries(&mut self, mut incoming: Vec<BucketEntry>) {
        let mut idx = bucket_index(incoming.len());
        while self.buckets.len() <= idx {
            self.buckets.push(Bucket {
                terms: Vec::new(),
                scale: BigInt::one(),
            });
        }
        loop {
            let bucket = &mut self.buckets[idx];
            let old_len = bucket.terms.len();
            let existing = std::mem::take(&mut bucket.terms);
            let existing_scale = std::mem::replace(&mut bucket.scale, BigInt::one());
            let merged = merge_add_entries(existing, &existing_scale, incoming, self.order);
            self.total_terms = self.total_terms - old_len + merged.len();
            if merged.len() <= bucket_capacity(idx) {
                self.buckets[idx].terms = merged;
                return;
            }
            incoming = merged;
            idx += 1;
            if self.buckets.len() <= idx {
                self.buckets.push(Bucket {
                    terms: Vec::new(),
                    scale: BigInt::one(),
                });
            }
        }
    }

    fn pop_leading(&mut self) -> Option<(PackedMonomial, BigInt)> {
        loop {
            let mut best: Option<(usize, &PackedMonomial, u64)> = None;
            for (i, bucket) in self.buckets.iter().enumerate() {
                if let Some(last) = bucket.terms.last() {
                    let is_greater = match best {
                        None => true,
                        Some((_, bm, bd)) => {
                            self.order
                                .compare_cached(&last.monomial, last.degree, bm, bd)
                                == Ordering::Greater
                        }
                    };
                    if is_greater {
                        best = Some((i, &last.monomial, last.degree));
                    }
                }
            }
            let (first_idx, _, _) = best?;
            let target = self.buckets[first_idx]
                .terms
                .last()
                .expect("checked")
                .monomial
                .clone();
            let mut sum = BigInt::zero();
            for bucket in &mut self.buckets {
                if let Some(entry) = bucket.terms.pop_if(|e| e.monomial == target) {
                    self.total_terms -= 1;
                    if bucket.scale.is_one() {
                        sum += entry.coeff;
                    } else {
                        sum += entry.coeff * &bucket.scale;
                    }
                }
            }
            if !sum.is_zero() {
                return Some((target, sum));
            }
        }
    }

    fn collapse(&mut self) {
        let mut acc: Vec<BucketEntry> = Vec::new();
        for bucket in &mut self.buckets {
            if bucket.terms.is_empty() {
                continue;
            }
            let existing = std::mem::take(&mut bucket.terms);
            let bscale = std::mem::replace(&mut bucket.scale, BigInt::one());
            let mut scaled = existing;
            if !bscale.is_one() {
                for e in &mut scaled {
                    e.coeff *= &bscale;
                }
            }
            acc = merge_add_entries(acc, &BigInt::one(), scaled, self.order);
        }
        self.total_terms = acc.len();
        if acc.is_empty() {
            return;
        }
        let idx = bucket_index(acc.len());
        while self.buckets.len() <= idx {
            self.buckets.push(Bucket {
                terms: Vec::new(),
                scale: BigInt::one(),
            });
        }
        self.buckets[idx].terms = acc;
    }

    fn cancel_common_denominator(&mut self, denominator: &mut BigInt, remainder: &mut Terms) {
        if denominator.is_one() {
            return;
        }
        let mut common = denominator.clone();
        for (_, c) in remainder.iter() {
            if common.is_one() {
                return;
            }
            common = gcd(&common, c);
        }
        for bucket in &self.buckets {
            if bucket.terms.is_empty() {
                continue;
            }
            let g_scale = gcd(&common, &bucket.scale);
            if g_scale == common {
                continue;
            }
            let rem_common = &common / &g_scale;
            let mut bucket_gcd = rem_common;
            for e in &bucket.terms {
                if bucket_gcd.is_one() {
                    break;
                }
                bucket_gcd = gcd(&bucket_gcd, &e.coeff);
            }
            common = g_scale * bucket_gcd;
            if common.is_one() {
                return;
            }
        }
        if !common.is_one() {
            *denominator /= &common;
            divide_terms(remainder, &common);
            for bucket in &mut self.buckets {
                if bucket.terms.is_empty() {
                    continue;
                }
                let g_scale = gcd(&common, &bucket.scale);
                if !g_scale.is_one() {
                    bucket.scale /= &g_scale;
                }
                let term_div = &common / &g_scale;
                if !term_div.is_one() {
                    for e in &mut bucket.terms {
                        e.coeff /= &term_div;
                    }
                }
            }
        }
    }

    fn check_bits(
        &self,
        denominator: &BigInt,
        limits: &GroebnerLimits,
        stats: &mut GroebnerStats,
    ) -> Result<(), GroebnerBasisError> {
        let denom_bits = denominator.bits();
        let mut peak = stats.max_coefficient_bits;
        for bucket in &self.buckets {
            for e in &bucket.terms {
                let scaled = if bucket.scale.is_one() {
                    e.coeff.clone()
                } else {
                    &e.coeff * &bucket.scale
                };
                let upper = scaled.bits().max(denom_bits);
                if upper <= peak {
                    continue;
                }
                let common = gcd(&scaled, denominator);
                let bits = if common.is_one() {
                    upper
                } else {
                    (scaled / &common).bits().max((denominator / common).bits())
                };
                peak = peak.max(bits);
            }
        }
        record_bits(peak, limits, stats)
    }
}

fn bucket_capacity(index: usize) -> usize {
    4usize.saturating_pow((index as u32).saturating_add(1))
}

fn bucket_index(len: usize) -> usize {
    let mut idx = 0usize;
    while bucket_capacity(idx) < len {
        idx += 1;
    }
    idx
}

fn merge_add_entries(
    left: Vec<BucketEntry>,
    left_scale: &BigInt,
    right: Vec<BucketEntry>,
    order: RowOrder,
) -> Vec<BucketEntry> {
    let unit_scale = left_scale.is_one();
    if left.is_empty() {
        return right;
    }
    if right.is_empty() {
        if unit_scale {
            return left;
        }
        return left
            .into_iter()
            .map(|mut e| {
                e.coeff *= left_scale;
                e
            })
            .collect();
    }
    let mut out = Vec::with_capacity(left.len() + right.len());
    let mut li = left.into_iter().peekable();
    let mut ri = right.into_iter().peekable();
    while let (Some(a), Some(b)) = (li.peek(), ri.peek()) {
        match order.compare_cached(&a.monomial, a.degree, &b.monomial, b.degree) {
            Ordering::Less => {
                let mut e = li.next().expect("peeked");
                if !unit_scale {
                    e.coeff *= left_scale;
                }
                out.push(e);
            }
            Ordering::Greater => out.push(ri.next().expect("peeked")),
            Ordering::Equal => {
                let mut a = li.next().expect("peeked");
                let b = ri.next().expect("peeked");
                if !unit_scale {
                    a.coeff *= left_scale;
                }
                a.coeff += b.coeff;
                if !a.coeff.is_zero() {
                    out.push(a);
                }
            }
        }
    }
    for mut e in li {
        if !unit_scale {
            e.coeff *= left_scale;
        }
        out.push(e);
    }
    out.extend(ri);
    out
}

fn subtract(left: Terms, right: Terms, order: RowOrder) -> Terms {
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

pub(super) fn gcd(left: &BigInt, right: &BigInt) -> BigInt {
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

pub(super) fn check_scaled<M>(
    terms: &[(M, BigInt)],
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
    symrs_core::check_cancelled()?;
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
