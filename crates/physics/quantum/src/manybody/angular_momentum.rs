//! Exact Condon–Shortley angular-momentum coupling coefficients.

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs::math::PredicateDecision;
use symrs::{Assumptions, Predicate};
use symrs_core::{BudgetExceeded, Expr, ExprError, ExprView, WorkGuard, check_cancelled, expand};
use thiserror::Error;

/// An SU(2) angular momentum, represented by the nonnegative integer 2j.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Spin(i64);

/// Resource limits for the exact Racah sums and their factorials.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AngularLimits {
    max_factorial: usize,
    steps: usize,
}

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum AngularError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("angular-momentum arithmetic exceeds addressable storage or exponent range")]
    ArithmeticOverflow,
    #[error("twice the spin must be nonnegative")]
    NegativeSpin,
    #[error("factorial argument {requested} exceeds the limit of {maximum}")]
    FactorialLimit { requested: i128, maximum: usize },
    #[error("angular-momentum calculation exhausted its step budget")]
    StepLimit,
    #[error("symbolic coupling requires bounded affine inputs, j₂ = 1/2, and J = j₁ ± 1/2")]
    UnsupportedSymbolicCoupling,
    #[error("symbolic spin-half coupling requires provably admissible integer projections")]
    UncertifiedSymbolicProjection,
    #[error(transparent)]
    Expression(#[from] ExprError),
}

impl Spin {
    pub const fn new(twice_j: i64) -> Result<Self, AngularError> {
        if twice_j >= 0 {
            Ok(Self(twice_j))
        } else {
            Err(AngularError::NegativeSpin)
        }
    }

    pub const fn twice_j(self) -> i64 {
        self.0
    }
}

impl AngularLimits {
    /// Steps count Racah summands and prime-exponent updates for square roots of factorial products.
    #[must_use]
    pub const fn new(max_factorial: usize, steps: usize) -> Self {
        Self {
            max_factorial,
            steps,
        }
    }

    #[must_use]
    pub const fn unbounded() -> Self {
        Self::new(usize::MAX, usize::MAX)
    }

    #[must_use]
    pub const fn with_max_factorial(mut self, max_factorial: usize) -> Self {
        self.max_factorial = max_factorial;
        self
    }

    #[must_use]
    pub const fn with_steps(mut self, steps: usize) -> Self {
        self.steps = steps;
        self
    }
}

impl Default for AngularLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

/// Returns ⎛j₁ j₂ j₃; m₁ m₂ m₃⎞ with the three magnetic projections given as 2m.
/// Magnetic or triangle selection-rule violations give exact zero.
pub fn wigner_3j(
    spins: [Spin; 3],
    twice_m: [i64; 3],
    limits: AngularLimits,
) -> Result<Expr, AngularError> {
    three_j(
        spins.map(widen),
        twice_m.map(i128::from),
        &mut Arithmetic::new(limits),
    )?
    .into_expr()
}

/// Returns ⟨j₁ m₁; j₂ m₂ | J M⟩ in the Condon–Shortley convention.
/// The arrays contain (j₁, j₂, J) and (2m₁, 2m₂, 2M), respectively.
pub fn clebsch_gordan(
    spins: [Spin; 3],
    twice_m: [i64; 3],
    limits: AngularLimits,
) -> Result<Expr, AngularError> {
    let j = spins.map(widen);
    let [m1, m2, m] = twice_m.map(i128::from);
    let mut exact = Arithmetic::new(limits);
    let mut result = three_j(j, [m1, m2, -m], &mut exact)?;
    if !result.outside.is_zero() {
        let norm = exact.sqrt_factorials(&[(j[2] + 1, 1), (j[2], -1)])?;
        result = result.multiply(norm);
        result.outside *= phase((j[0] - j[1] + m) / 2);
    }
    result.into_expr()
}

/// Couples a symbolic first spin to spin 1/2 using the closed-form coefficients.
/// Inputs are doubled affine expressions. `is_integer` must certify the integer
/// constraints of the supplied domain; `assumptions` certify the bounds.
///
/// # Errors
/// Rejects unsupported spin combinations or unknown projection selection rules.
pub fn clebsch_gordan_spin_half(
    twice_j: &[Expr; 3],
    twice_m: &[Expr; 3],
    assumptions: &Assumptions,
    is_integer: impl Fn(&Expr) -> bool,
) -> Result<Expr, AngularError> {
    let inputs = twice_j.iter().chain(twice_m);
    if !inputs.clone().all(is_bounded_affine) {
        return Err(AngularError::UnsupportedSymbolicCoupling);
    }
    let [n, half, total_j] = twice_j.each_ref().map(Expr::without_conditions);
    let [m, sign, total_m] = twice_m.each_ref().map(Expr::without_conditions);
    let offset = expand(&difference(total_j, n.clone()))?;
    let upper = offset.as_rational() == Some(&BigRational::one());
    if half.as_rational() != Some(&BigRational::one())
        || (!upper && offset.as_rational() != Some(&-BigRational::one()))
    {
        return Err(AngularError::UnsupportedSymbolicCoupling);
    }
    let raises = sign.as_rational() == Some(&BigRational::one());
    if !raises && sign.as_rational() != Some(&-BigRational::one()) {
        return Err(AngularError::UncertifiedSymbolicProjection);
    }
    let half = Expr::rational(1, 2)?;
    let population = |sum| expand(&Expr::mul([half.clone(), sum]));
    let up = population(Expr::add([n.clone(), m.clone()]))?;
    let down = population(difference(n.clone(), m.clone()))?;
    for population in [&up, &down] {
        if !is_integer(population) || !certifies_nonnegative_integer(population, assumptions) {
            return Err(AngularError::UncertifiedSymbolicProjection);
        }
    }
    if !upper && assumptions.decide(&Predicate::positive(n.clone())) != PredicateDecision::True {
        return Err(AngularError::UncertifiedSymbolicProjection);
    }
    let conditions = || {
        inputs
            .clone()
            .flat_map(|input| input.domain_conditions().iter().cloned())
    };
    let projection = Expr::add([m, sign]);
    match assumptions.decide(&Predicate::equal(projection, total_m)) {
        PredicateDecision::False => return Ok(Expr::integer(0).with_conditions(conditions())),
        PredicateDecision::Unknown => return Err(AngularError::UncertifiedSymbolicProjection),
        PredicateDecision::True => {}
    }
    let numerator = if upper == raises { up } else { down };
    let one = Expr::integer(1);
    let numerator = if upper {
        Expr::add([numerator, one.clone()])
    } else {
        numerator
    };
    let reciprocal = Expr::pow(Expr::add([n, one]), -1)?;
    let magnitude = Expr::pow_rational(
        Expr::mul([numerator, reciprocal]),
        BigRational::new(1.into(), 2.into()),
    )?;
    let coefficient = if !upper && raises {
        Expr::mul([Expr::integer(-1), magnitude])
    } else {
        magnitude
    };
    Ok(coefficient.with_conditions(conditions()))
}

fn is_bounded_affine(value: &Expr) -> bool {
    fn affine_term(value: &Expr) -> bool {
        match value.view() {
            ExprView::Rational(_) | ExprView::Symbol(_) => true,
            ExprView::Mul([first, second]) => {
                (first.as_rational().is_some() && second.as_symbol().is_some())
                    || (second.as_rational().is_some() && first.as_symbol().is_some())
            }
            _ => false,
        }
    }
    value.estimated_size_bytes() <= 8192
        && value.node_count() <= 128
        && match value.view() {
            ExprView::Add(terms) => terms.iter().all(affine_term),
            _ => affine_term(value),
        }
}

fn certifies_nonnegative_integer(value: &Expr, assumptions: &Assumptions) -> bool {
    assumptions.decide(&Predicate::positive(Expr::add([
        value.clone(),
        Expr::integer(1),
    ]))) == PredicateDecision::True
}

fn difference(left: Expr, right: Expr) -> Expr {
    Expr::add([left, Expr::mul([Expr::integer(-1), right])])
}

/// Returns a Wigner 6j symbol from its two rows via the Racah formula.
pub fn wigner_6j(rows: [[Spin; 3]; 2], limits: AngularLimits) -> Result<Expr, AngularError> {
    six_j(rows.map(|row| row.map(widen)), &mut Arithmetic::new(limits))?.into_expr()
}

/// Returns a Wigner 9j symbol from its three rows via the triple-6j sum.
pub fn wigner_9j(rows: [[Spin; 3]; 3], limits: AngularLimits) -> Result<Expr, AngularError> {
    let [[a, b, c], [d, e, f], [g, h, i]] = rows.map(|row| row.map(widen));
    let triangles = [
        [a, b, c],
        [d, e, f],
        [g, h, i],
        [a, d, g],
        [b, e, h],
        [c, f, i],
    ];
    if triangles.into_iter().any(|row| triangle(row).is_none()) {
        return Ok(Expr::integer(0));
    }
    let channels = [(a, i), (d, h), (b, f)];
    let lower = channels
        .iter()
        .map(|(x, y)| (x - y).abs())
        .max()
        .expect("three channels");
    let upper = channels
        .iter()
        .map(|(x, y)| x + y)
        .min()
        .expect("three channels");
    let mut exact = Arithmetic::new(limits);
    let mut coefficients = BTreeMap::<_, BigRational>::new();
    // The six external triangles imply equal parities for the three channels.
    for x in (lower..=upper).step_by(2) {
        exact.step()?;
        let first = six_j([[a, d, g], [h, i, x]], &mut exact)?;
        if first.outside.is_zero() {
            continue;
        }
        let second = six_j([[b, e, h], [d, x, f]], &mut exact)?;
        if second.outside.is_zero() {
            continue;
        }
        let third = six_j([[c, f, i], [x, a, b]], &mut exact)?;
        let product = first.multiply(second).multiply(third);
        *coefficients.entry(product.square_free).or_default() +=
            product.outside * (phase(x) * BigInt::from(x + 1));
    }
    let terms = coefficients
        .into_iter()
        .map(|(square_free, outside)| {
            Radical {
                square_free,
                outside,
            }
            .into_expr()
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Expr::add(terms))
}

fn three_j(j: [i128; 3], m: [i128; 3], exact: &mut Arithmetic) -> Result<Radical, AngularError> {
    let Some(delta) = triangle(j) else {
        return Ok(Radical::zero());
    };
    if m.iter().sum::<i128>() != 0
        || j.iter()
            .zip(m)
            .any(|(&j, m)| m.abs() > j || (j - m) % 2 != 0)
    {
        return Ok(Radical::zero());
    }
    let [j1, j2, j3] = j;
    let [m1, m2, m3] = m;
    let [a, b, c, d, e] =
        [j1 + j2 - j3, j1 - m1, j2 + m2, j3 - j2 + m1, j3 - j1 - m2].map(|x| x / 2);
    let mut sum = BigRational::zero();
    for z in 0.max(-d).max(-e)..=a.min(b).min(c) {
        exact.step()?;
        let denominator = exact.factorial_product([z, a - z, b - z, c - z, d + z, e + z])?;
        sum += BigRational::new(phase(z), denominator);
    }
    if sum.is_zero() {
        return Ok(Radical::zero());
    }
    let factors: Vec<_> = delta
        .into_iter()
        .chain(
            j.into_iter()
                .zip(m)
                .flat_map(|(j, m)| [((j + m) / 2, 1), ((j - m) / 2, 1)]),
        )
        .collect();
    let mut result = exact.sqrt_factorials(&factors)?;
    result.outside *= sum * phase((j1 - j2 - m3) / 2);
    Ok(result)
}

fn six_j(
    [[a, b, c], [d, e, f]]: [[i128; 3]; 2],
    exact: &mut Arithmetic,
) -> Result<Radical, AngularError> {
    let triplets = [[a, b, c], [a, e, f], [d, b, f], [d, e, c]];
    let mut factors = Vec::new();
    for triplet in triplets {
        let Some(delta) = triangle(triplet) else {
            return Ok(Radical::zero());
        };
        factors.extend(delta);
    }
    let lower = triplets.map(|row| row.iter().sum::<i128>() / 2);
    let upper = [a + b + d + e, a + c + d + f, b + c + e + f].map(|q| q / 2);
    let mut sum = BigRational::zero();
    for z in lower.into_iter().max().expect("four lower bounds")
        ..=upper.into_iter().min().expect("three upper bounds")
    {
        exact.step()?;
        let numerator = exact.factorial(z + 1)? * phase(z);
        let denominator = exact
            .factorial_product(lower.map(|t| z - t).into_iter().chain(upper.map(|q| q - z)))?;
        sum += BigRational::new(numerator, denominator);
    }
    if sum.is_zero() {
        return Ok(Radical::zero());
    }
    let mut result = exact.sqrt_factorials(&factors)?;
    result.outside *= sum;
    Ok(result)
}

fn widen(spin: Spin) -> i128 {
    i128::from(spin.twice_j())
}

fn triangle([a, b, c]: [i128; 3]) -> Option<[(i128, i32); 4]> {
    let sum = a + b + c;
    if sum % 2 != 0 || c < (a - b).abs() || c > a + b {
        return None;
    }
    Some([
        ((sum / 2) - a, 1),
        ((sum / 2) - b, 1),
        ((sum / 2) - c, 1),
        ((sum / 2) + 1, -1),
    ])
}

fn phase(exponent: i128) -> BigInt {
    BigInt::from(if exponent % 2 == 0 { 1 } else { -1 })
}

struct Radical {
    outside: BigRational,
    square_free: BTreeSet<usize>,
}

impl Radical {
    fn zero() -> Self {
        Self {
            outside: BigRational::zero(),
            square_free: BTreeSet::new(),
        }
    }

    fn multiply(mut self, other: Self) -> Self {
        self.outside *= other.outside;
        for prime in other.square_free {
            if !self.square_free.insert(prime) {
                self.square_free.remove(&prime);
                self.outside *= BigInt::from(prime);
            }
        }
        self
    }

    fn into_expr(self) -> Result<Expr, AngularError> {
        if self.square_free.is_empty() || self.outside.is_zero() {
            return Ok(Expr::from_normalized_rational(self.outside));
        }
        let radicand: BigInt = self.square_free.into_iter().map(BigInt::from).product();
        let root = Expr::pow_rational(
            Expr::integer(radicand),
            BigRational::new(1.into(), 2.into()),
        )?;
        Ok(Expr::mul([
            Expr::from_normalized_rational(self.outside),
            root,
        ]))
    }
}

struct Arithmetic {
    factorials: Vec<BigInt>,
    primes: Vec<usize>,
    sieve_bound: usize,
    cap: usize,
    steps: WorkGuard,
}

impl Arithmetic {
    fn new(limits: AngularLimits) -> Self {
        Self {
            factorials: vec![BigInt::one()],
            primes: Vec::new(),
            sieve_bound: 1,
            cap: limits.max_factorial,
            steps: WorkGuard::with_limit(Some(limits.steps)),
        }
    }

    fn step(&mut self) -> Result<(), AngularError> {
        self.steps.tick().map_err(|error| match error {
            BudgetExceeded::Cancelled(reason) => AngularError::Cancelled(reason),
            BudgetExceeded::Exhausted { .. } | BudgetExceeded::Overflow => AngularError::StepLimit,
        })
    }

    fn argument(&self, n: i128) -> Result<usize, AngularError> {
        usize::try_from(n)
            .ok()
            .filter(|&n| n <= self.cap)
            .ok_or(AngularError::FactorialLimit {
                requested: n,
                maximum: self.cap,
            })
    }

    fn factorial(&mut self, n: i128) -> Result<&BigInt, AngularError> {
        let n = self.argument(n)?;
        let size = n.checked_add(1).ok_or(AngularError::ArithmeticOverflow)?;
        self.factorials
            .try_reserve(size.saturating_sub(self.factorials.len()))
            .map_err(|_| AngularError::ArithmeticOverflow)?;
        while self.factorials.len() <= n {
            check_cancelled()?;
            let next = &self.factorials[self.factorials.len() - 1] * self.factorials.len();
            self.factorials.push(next);
        }
        Ok(&self.factorials[n])
    }

    fn factorial_product(
        &mut self,
        ns: impl IntoIterator<Item = i128>,
    ) -> Result<BigInt, AngularError> {
        let mut result = BigInt::one();
        for n in ns {
            result *= self.factorial(n)?;
        }
        Ok(result)
    }

    fn sqrt_factorials(&mut self, factors: &[(i128, i32)]) -> Result<Radical, AngularError> {
        let factors = factors
            .iter()
            .map(|&(n, sign)| Ok((self.argument(n)?, sign)))
            .collect::<Result<Vec<_>, AngularError>>()?;
        let max = factors.iter().map(|f| f.0).max().unwrap_or(0);
        if max > self.sieve_bound {
            let bound = max.max(self.sieve_bound.saturating_mul(2));
            self.primes = primes_up_to(bound)?;
            self.sieve_bound = bound;
        }
        let mut result = Radical {
            outside: BigRational::one(),
            square_free: BTreeSet::new(),
        };
        for i in 0..self.primes.partition_point(|&p| p <= max) {
            self.step()?;
            let p = self.primes[i];
            let exponent: i128 = factors
                .iter()
                .map(|&(n, sign)| factorial_valuation(n, p) * i128::from(sign))
                .sum();
            let half = exponent.div_euclid(2);
            let power =
                u32::try_from(half.unsigned_abs()).map_err(|_| AngularError::ArithmeticOverflow)?;
            let outside = BigInt::from(p).pow(power);
            if half < 0 {
                result.outside /= outside;
            } else {
                result.outside *= outside;
            }
            if exponent.rem_euclid(2) == 1 {
                result.square_free.insert(p);
            }
        }
        Ok(result)
    }
}

fn factorial_valuation(mut n: usize, p: usize) -> i128 {
    let mut e = 0;
    while n >= p {
        n /= p;
        e += n as i128;
    }
    e
}

fn primes_up_to(cap: usize) -> Result<Vec<usize>, AngularError> {
    let size = cap.checked_add(1).ok_or(AngularError::ArithmeticOverflow)?;
    let mut composite = Vec::new();
    composite
        .try_reserve_exact(size)
        .map_err(|_| AngularError::ArithmeticOverflow)?;
    composite.resize(size, false);
    let mut primes = Vec::new();
    for p in 2..=cap {
        check_cancelled()?;
        if composite[p] {
            continue;
        }
        primes
            .try_reserve(1)
            .map_err(|_| AngularError::ArithmeticOverflow)?;
        primes.push(p);
        if p <= cap / p {
            for multiple in (p * p..=cap).step_by(p) {
                composite[multiple] = true;
            }
        }
    }
    Ok(primes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs_core::ExprView;

    const LIMITS: AngularLimits = AngularLimits::new(64, 10_000);

    fn spin(j: i64) -> Spin {
        Spin::new(j).unwrap()
    }

    fn rational(n: i64, d: i64) -> Expr {
        Expr::rational(n, d).unwrap()
    }

    fn radical(n: i64, d: i64, radicand: i64) -> Expr {
        Expr::mul([
            rational(n, d),
            Expr::pow_rational(
                Expr::integer(radicand),
                BigRational::new(1.into(), 2.into()),
            )
            .unwrap(),
        ])
    }

    #[test]
    fn exact_three_j_and_clebsch_gordan_include_condon_shortley_signs() {
        let singlet = [1, 1, 0].map(spin);
        let triplet = [1, 1, 2].map(spin);
        assert_eq!(
            wigner_3j(singlet, [1, -1, 0], LIMITS).unwrap(),
            radical(1, 2, 2)
        );
        assert_eq!(
            wigner_3j(singlet, [-1, 1, 0], LIMITS).unwrap(),
            radical(-1, 2, 2)
        );
        assert_eq!(
            wigner_3j(triplet, [1, 1, -2], LIMITS).unwrap(),
            radical(-1, 3, 3)
        );
        assert_eq!(
            clebsch_gordan(triplet, [1, 1, 2], LIMITS).unwrap(),
            Expr::integer(1)
        );
        assert_eq!(
            clebsch_gordan(triplet, [1, -1, 0], LIMITS).unwrap(),
            radical(1, 2, 2)
        );
        assert_eq!(
            wigner_3j([2, 2, 2].map(spin), [0, 0, 0], LIMITS).unwrap(),
            Expr::integer(0)
        );
    }

    #[test]
    fn symbolic_spin_half_matches_numeric_coefficients_in_both_multiplets() {
        let n = Expr::symbol("n");
        let m = Expr::add([n.clone(), Expr::integer(-2)]);
        let mut assumptions = Assumptions::new();
        assumptions
            .assume(Predicate::positive(n.clone()), true)
            .unwrap();
        for offset in [1, -1] {
            for sigma in [1, -1] {
                let total_j = Expr::add([n.clone(), Expr::integer(offset)]);
                let total_m = Expr::add([m.clone(), Expr::integer(sigma)]);
                let symbolic = clebsch_gordan_spin_half(
                    &[n.clone(), Expr::integer(1), total_j],
                    &[m.clone(), Expr::integer(sigma), total_m],
                    &assumptions,
                    |value| {
                        *value == Expr::integer(1)
                            || *value == Expr::add([n.clone(), Expr::integer(-1)])
                    },
                )
                .unwrap();
                for j in 1..=4 {
                    let result = symrs_core::substitute(
                        &symbolic,
                        &std::collections::HashMap::from([(n.clone(), Expr::integer(j))]),
                    )
                    .unwrap();
                    let numeric = clebsch_gordan(
                        [j, 1, j + offset].map(spin),
                        [j - 2, sigma, j - 2 + sigma],
                        LIMITS,
                    )
                    .unwrap();
                    assert_eq!(squared_coefficient(&result), squared_coefficient(&numeric),);
                    assert_eq!(
                        symrs::math::is_exact_negative(&result),
                        symrs::math::is_exact_negative(&numeric),
                    );
                }
            }
        }
    }

    fn squared_coefficient(value: &Expr) -> BigRational {
        match value.view() {
            ExprView::Rational(rational) => rational * rational,
            ExprView::RationalPow { base, exponent } => {
                assert_eq!(exponent, &BigRational::new(1.into(), 2.into()));
                base.as_rational().unwrap().clone()
            }
            ExprView::Mul(factors) => factors.iter().map(squared_coefficient).product(),
            _ => panic!("expected a specialized square-root coefficient: {value}"),
        }
    }

    #[test]
    fn coupling_table_has_orthonormal_rows_and_columns() {
        let uncoupled: Vec<_> = [-1, 1]
            .into_iter()
            .flat_map(|m1| [-2, 0, 2].into_iter().map(move |m2| (m1, m2)))
            .collect();
        let coupled: Vec<_> = [1, 3]
            .into_iter()
            .flat_map(|j| (-j..=j).step_by(2).map(move |m| (j, m)))
            .collect();
        let transform: Vec<Vec<_>> = uncoupled
            .iter()
            .map(|&(m1, m2)| {
                coupled
                    .iter()
                    .map(|&(j, m)| {
                        clebsch_gordan([1, 2, j].map(spin), [m1, m2, m], LIMITS).unwrap()
                    })
                    .collect()
            })
            .collect();
        for a in 0..6 {
            for b in 0..6 {
                let rows = Expr::add(
                    (0..6).map(|k| Expr::mul([transform[a][k].clone(), transform[b][k].clone()])),
                );
                let columns = Expr::add(
                    (0..6).map(|k| Expr::mul([transform[k][a].clone(), transform[k][b].clone()])),
                );
                assert_eq!(
                    exact_value(&rows),
                    exact_value(&Expr::integer(i64::from(a == b))),
                    "row dot product ({a}, {b})"
                );
                assert_eq!(
                    exact_value(&columns),
                    exact_value(&Expr::integer(i64::from(a == b))),
                    "column dot product ({a}, {b})"
                );
            }
        }
    }

    #[test]
    fn textbook_six_and_nine_j_values_and_symmetries() {
        let six = |a: [[i64; 3]; 2]| wigner_6j(a.map(|r| r.map(spin)), LIMITS).unwrap();
        let nine = |a: [[i64; 3]; 3]| wigner_9j(a.map(|r| r.map(spin)), LIMITS).unwrap();
        assert_eq!(six([[1, 1, 0], [1, 1, 0]]), rational(-1, 2));
        assert_eq!(six([[1, 1, 2], [1, 1, 2]]), rational(1, 6));
        assert_eq!(six([[2, 1, 1], [1, 1, 2]]), six([[1, 2, 1], [1, 1, 2]]));
        assert_eq!(nine([[0; 3]; 3]), Expr::integer(1));
        assert_eq!(nine([[2; 3]; 3]), Expr::integer(0));
        assert_eq!(nine([[1, 1, 0], [1, 1, 0], [0, 0, 0]]), rational(1, 2));
        let original = [[1, 1, 2], [1, 1, 0], [2, 0, 2]];
        assert_eq!(nine(original), rational(1, 6));
        assert_eq!(
            nine([original[1], original[0], original[2]]),
            Expr::mul([Expr::integer(-1), nine(original)])
        );
        let transpose = std::array::from_fn(|r| std::array::from_fn(|c| original[c][r]));
        assert_eq!(nine(transpose), nine(original));
    }

    #[test]
    fn biedenharn_elliott_pentagon_identity() {
        let six = |a: [[i64; 3]; 2]| wigner_6j(a.map(|r| r.map(spin)), LIMITS).unwrap();
        for ([a, b, c, d, e, f, p, q, r], channels) in [
            ([2; 9], vec![0, 2, 4]),
            ([1, 3, 1, 3, 3, 3, 2, 2, 2], vec![2, 4]),
        ] {
            let lhs = Expr::add(channels.into_iter().map(|x| {
                let sign = phase(i128::from((a + b + c + d + e + f + p + q + r + x) / 2));
                Expr::mul([
                    Expr::integer(sign * BigInt::from(x + 1)),
                    six([[a, b, x], [c, d, p]]),
                    six([[c, d, x], [e, f, q]]),
                    six([[e, f, x], [b, a, r]]),
                ])
            }));
            let rhs = Expr::mul([six([[p, q, r], [e, a, d]]), six([[p, q, r], [f, b, c]])]);
            assert_ne!(rhs, Expr::integer(0));
            assert_eq!(exact_value(&lhs), exact_value(&rhs));
        }
    }

    #[test]
    fn coupling_beyond_the_old_factorial_ceiling_is_exact() {
        const LARGE: AngularLimits = AngularLimits::unbounded()
            .with_max_factorial(4097)
            .with_steps(2_000);
        let spins = [spin(4096), spin(0), spin(4096)];
        let projections = [4096, 0, 4096];
        assert_eq!(
            clebsch_gordan(spins, projections, LARGE).unwrap(),
            Expr::integer(1)
        );
        assert!(matches!(
            clebsch_gordan(spins, projections, LARGE.with_max_factorial(4096)),
            Err(AngularError::FactorialLimit {
                requested: 4097,
                maximum: 4096
            })
        ));
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        let stopped = symrs_core::with_cancellation(&token, || {
            clebsch_gordan(spins, projections, AngularLimits::default())
        });
        assert!(matches!(stopped, Err(AngularError::Cancelled(_))));
    }

    #[test]
    fn limits_and_selection_rules_are_distinct() {
        assert_eq!(Spin::new(-1), Err(AngularError::NegativeSpin));
        let huge = spin(i64::MAX);
        assert_eq!(
            wigner_3j([huge, huge, huge], [0, 0, i64::MIN], LIMITS).unwrap(),
            Expr::integer(0)
        );
        assert!(matches!(
            wigner_6j([[spin(100); 3]; 2], LIMITS),
            Err(AngularError::FactorialLimit { .. })
        ));
        assert_eq!(
            wigner_9j([[spin(1), spin(1), spin(0)]; 3], LIMITS).unwrap(),
            Expr::integer(0)
        );
        assert_eq!(
            wigner_6j([[spin(0); 3]; 2], AngularLimits::new(1, 0)),
            Err(AngularError::StepLimit)
        );
    }

    // Independent oracle for products of the returned square-free radicals.
    fn exact_value(expr: &Expr) -> BTreeMap<BigInt, BigRational> {
        let mut value = BTreeMap::new();
        match expr.view() {
            ExprView::Rational(q) => {
                value.insert(BigInt::one(), q.clone());
            }
            ExprView::RationalPow { base, exponent } => {
                assert_eq!(exponent, &BigRational::new(1.into(), 2.into()));
                let ExprView::Rational(rad) = base.view() else {
                    panic!("expected a rational radicand")
                };
                assert!(rad.is_integer());
                value.insert(rad.to_integer(), BigRational::one());
            }
            ExprView::Add(terms) => {
                for (base, c) in terms.iter().flat_map(exact_value) {
                    *value.entry(base).or_default() += c;
                }
            }
            ExprView::Mul(factors) => {
                value.insert(BigInt::one(), BigRational::one());
                for factor in factors {
                    let sub = exact_value(factor);
                    let mut product = BTreeMap::<_, BigRational>::new();
                    for (a, x) in value {
                        for (b, y) in &sub {
                            let (mut d, mut r) = (a.clone(), b.clone());
                            while !r.is_zero() {
                                (d, r) = (r.clone(), d % r);
                            }
                            *product.entry((&a / &d) * (b / &d)).or_default() += (&x * y) * d;
                        }
                    }
                    value = product;
                }
            }
            _ => panic!("unexpected angular-momentum expression {expr:?}"),
        }
        value.retain(|_, c| !c.is_zero());
        value
    }
}
