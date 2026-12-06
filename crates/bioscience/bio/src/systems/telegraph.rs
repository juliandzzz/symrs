//! Exact stationary law of a two-state switching immigration–death process.
//!
//! State 0 switches to state 1 at rate `p`; state 1 switches back at rate `q`.
//! Immigration increases the count by one at rate `lambda` only in state 1.
//! Each individual leaves at rate `delta` in either state. The rate domain is
//! real `p, q, delta > 0` and `lambda >= 0` (including a point mass at zero
//! when `lambda = 0`). Write `a = p/delta`, `b = q/delta`, and
//! `r = lambda/delta`. The stationary count is Poisson conditional on its
//! intensity `L = r X`, with `X ~ Beta(a,b)`.
//!
//! With `M(a;c;x) = 1F1(a;c;x)` in the power-series convention, the PGF is
//! `M(a;a+b;r(z-1))`, not `M(a;a+b;r(1-z))`. The order-`n` derivative
//! shifts both parameters by `+n`; setting `z = 0` gives the PMF with
//! argument `-r` and the factorial-moment prefactor divided by `n!`.
//! SymRS represents general `M` values as unevaluated `HypergeometricPFQ` heads.
//!
//! If `F_k` is the count factorial moment and `A_k` restricts it to state 1,
//! stationarity gives `delta F_(k+1) = lambda A_k` and
//! `(p+q+k delta) A_k = (p+k delta) F_k`, with `F_0 = 1`. These equations
//! give the coefficients in the PGF series about `z = 1`.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs::math::{HypergeometricError, hypergeometric_pfq};
use symrs::{DomainCondition, Expr, exp};
use symrs_stats::{Distribution, ProbabilityError};
use thiserror::Error;

use crate::ScalarDomain;

/// A stationary telegraph count law with exact rates.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Telegraph {
    active_shape: Expr,
    shape_sum: Expr,
    mixing_variance: Expr,
    scale: Expr,
    rate_conditions: Vec<DomainCondition>,
}

/// The two contributions to total variance under the conditional Poisson law.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VarianceSplit {
    mean_conditional_variance: Expr,
    variance_conditional_mean: Expr,
}

/// Errors in constructing or representing a stationary telegraph law.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum TelegraphError {
    /// The named rate is exactly known to be outside its required real domain.
    #[error("{0} is outside the stationary telegraph rate domain")]
    InvalidRate(&'static str),
    /// The hypergeometric expression could not be represented by SymRS.
    #[error(transparent)]
    Hypergeometric(#[from] HypergeometricError),
    /// The stationary beta mixing law could not be constructed.
    #[error(transparent)]
    MixingLaw(#[from] ProbabilityError),
    /// Variance divided by the mean is undefined for the zero-count law.
    #[error("Fano factor is undefined when the stationary mean is zero")]
    ZeroMean,
}

impl Telegraph {
    /// Constructs the law from switch-on `p`, switch-off `q`, immigration
    /// `lambda`, and per-individual removal `delta`, in that order.
    ///
    /// Symbolic rates carry real positivity (`p`, `q`, `delta`) or real
    /// nonnegativity (`lambda`) assumptions on every returned expression.
    ///
    /// # Errors
    /// Returns [`TelegraphError::InvalidRate`] for an out-of-domain rational
    /// rate or an exactly nonreal Gaussian rational rate.
    /// Also rejects exactly invalid normalized beta shapes, including a
    /// symbolic rate combination whose sum cancels to zero.
    pub fn new(p: Expr, q: Expr, lambda: Expr, delta: Expr) -> Result<Self, TelegraphError> {
        let p = ScalarDomain::Positive
            .restrict(&p)
            .ok_or(TelegraphError::InvalidRate("p"))?;
        let q = ScalarDomain::Positive
            .restrict(&q)
            .ok_or(TelegraphError::InvalidRate("q"))?;
        let lambda = ScalarDomain::Nonnegative
            .restrict(&lambda)
            .ok_or(TelegraphError::InvalidRate("lambda"))?;
        let delta = ScalarDomain::Positive
            .restrict(&delta)
            .ok_or(TelegraphError::InvalidRate("delta"))?;
        let rate_conditions = [&p, &q, &lambda, &delta]
            .into_iter()
            .flat_map(|rate| rate.domain_conditions().iter().cloned())
            .collect();
        let inv_delta = positive_reciprocal(delta);
        let active_shape = Expr::mul([p, inv_delta.clone()]);
        let inactive_shape = Expr::mul([q, inv_delta.clone()]);
        let shape_sum = ScalarDomain::Positive
            .restrict(&Expr::add([active_shape.clone(), inactive_shape.clone()]))
            .ok_or(TelegraphError::InvalidRate("scaled switching-rate sum"))?;
        let mixing_variance =
            Distribution::beta(active_shape.clone(), inactive_shape)?.variance()?;
        Ok(Self {
            active_shape,
            shape_sum,
            mixing_variance,
            scale: Expr::mul([lambda, inv_delta]),
            rate_conditions,
        })
    }

    /// Returns `E[z^N]`, exactly one at `z = 1`.
    ///
    /// # Errors
    /// Returns a hypergeometric error if the CAS expression exceeds its resource limits.
    pub fn pgf(&self, z: &Expr) -> Result<Expr, TelegraphError> {
        let displacement = Expr::add([z.clone(), Expr::integer(-1)]);
        let argument = Expr::mul([self.scale.clone(), displacement]);
        self.kummer(0, argument)
    }

    /// Returns the stationary probability at the nonnegative integer `count`.
    /// This performs finite exact arithmetic with no fixed count limit;
    /// resource use grows with `count`.
    ///
    /// # Errors
    /// Returns a hypergeometric error if the CAS expression exceeds its resource limits.
    pub fn pmf(&self, count: usize) -> Result<Expr, TelegraphError> {
        if self.scale.is_zero() {
            return Ok(self.with_rate_domain(Expr::integer(u8::from(count == 0))));
        }
        let argument = Expr::mul([Expr::integer(-1), self.scale.clone()]);
        let kummer = self.kummer(count, argument)?;
        let weight = self.factorial_moment(count);
        let factorial: BigInt = (1..=count).map(BigInt::from).product();
        let inverse_factorial = positive_reciprocal(Expr::integer(factorial));
        Ok(Expr::mul([weight, inverse_factorial, kummer]))
    }

    /// Returns the falling factorial moment `E[N(N-1)...(N-order+1)]`.
    /// Order zero returns one, including for a count identically zero.
    /// This performs `order` exact recurrence steps for nonzero immigration.
    pub fn factorial_moment(&self, order: usize) -> Expr {
        let value = if self.scale.is_zero() {
            Expr::integer(u8::from(order == 0))
        } else {
            self.factorial_moments(order)
                .last()
                .expect("the sequence includes the order-zero moment")
        };
        self.with_rate_domain(value)
    }

    /// Returns `E[N^order]` via exact Stirling numbers of the second kind.
    /// Order zero returns one; the coefficient recurrence takes quadratic
    /// time and linear auxiliary storage in `order`.
    ///
    /// # Panics
    /// Panics if the exact coefficient vector cannot fit within the platform’s
    /// maximum vector capacity.
    pub fn raw_moment(&self, order: usize) -> Expr {
        if self.scale.is_zero() {
            return self.with_rate_domain(Expr::integer(u8::from(order == 0)));
        }
        let coefficients = stirling_row(order);
        self.with_rate_domain(Expr::add(
            self.factorial_moments(order)
                .zip(coefficients)
                .map(|(moment, coefficient)| Expr::mul([moment, Expr::integer(coefficient)])),
        ))
    }

    /// Splits `Var(N)` into `E[Var(N|L)] = E[L]` and `Var(E[N|L]) = Var(L)`.
    pub fn variance_split(&self) -> VarianceSplit {
        let variance_conditional_mean = Expr::mul([
            self.scale.clone(),
            self.scale.clone(),
            self.mixing_variance.clone(),
        ]);
        VarianceSplit {
            mean_conditional_variance: self.factorial_moment(1),
            variance_conditional_mean: self.with_rate_domain(variance_conditional_mean),
        }
    }

    /// Returns `Var(N) / E[N]`. With positive immigration this equals
    /// `1 + r b / ((a+b)(a+b+1))`. A symbolic mean carries a nonzero guard.
    ///
    /// # Errors
    /// Returns [`TelegraphError::ZeroMean`] when the count has zero mean.
    pub fn fano_factor(&self) -> Result<Expr, TelegraphError> {
        let split = self.variance_split();
        if split.mean_conditional_variance.is_zero() {
            return Err(TelegraphError::ZeroMean);
        }
        let excess = Expr::mul([
            split.variance_conditional_mean,
            positive_reciprocal(split.mean_conditional_variance),
        ]);
        Ok(Expr::add([Expr::integer(1), excess]))
    }

    /// Exact shifted Kummer value. For a positive integer active shape with inactive
    /// shape one, `M(n+1; n+2; z)` is elementary; the rewrite is used only for an
    /// exact nonzero rational argument, so the symbolic zero-argument branch keeps its
    /// removable value one and the rewrite never makes the function partial.
    fn kummer(&self, count: usize, argument: Expr) -> Result<Expr, TelegraphError> {
        if !argument.is_zero()
            && argument.as_rational().is_some_and(|value| !value.is_zero())
            && let Some(order) = self.elementary_kummer_order(count)
        {
            return Ok(self.with_rate_domain(elementary_kummer(order, argument)));
        }
        self.shifted_kummer(count, argument)
    }

    fn elementary_kummer_order(&self, count: usize) -> Option<usize> {
        let active = self.active_shape.as_rational()?;
        if !active.is_positive() || !active.is_integer() {
            return None;
        }
        let inactive = Expr::add([
            self.shape_sum.clone(),
            Expr::mul([Expr::integer(-1), self.active_shape.clone()]),
        ]);
        let one = BigRational::new(1.into(), 1.into());
        if inactive.as_rational()? != &one {
            return None;
        }
        let order = active.to_integer() + BigInt::from(count);
        let order = usize::try_from(order).ok()?;
        (order <= MAX_ELEMENTARY_ORDER).then_some(order)
    }

    fn shifted_kummer(&self, shift: usize, argument: Expr) -> Result<Expr, TelegraphError> {
        let value = if argument.is_zero() {
            Expr::integer(1).with_conditions(argument.domain_conditions().iter().cloned())
        } else {
            let shift = Expr::integer(shift);
            hypergeometric_pfq(
                &[Expr::add([self.active_shape.clone(), shift.clone()])],
                &[Expr::add([self.shape_sum.clone(), shift])],
                argument,
            )?
        };
        Ok(self.with_rate_domain(value))
    }

    fn factorial_moments(&self, order: usize) -> impl Iterator<Item = Expr> + '_ {
        let shape_sum = self.shape_sum.clone();
        let mut moment = Expr::integer(1);
        std::iter::once(moment.clone()).chain((0..order).map(move |j| {
            let offset = Expr::integer(j);
            moment = Expr::mul([
                moment.clone(),
                self.scale.clone(),
                Expr::add([self.active_shape.clone(), offset.clone()]),
                positive_reciprocal(Expr::add([shape_sum.clone(), offset])),
            ]);
            moment.clone()
        }))
    }

    fn with_rate_domain(&self, value: Expr) -> Expr {
        value.with_conditions(self.rate_conditions.iter().cloned())
    }
}

impl VarianceSplit {
    /// Mean conditional variance, `E[Var(N|L)]`.
    pub fn mean_conditional_variance(&self) -> &Expr {
        &self.mean_conditional_variance
    }

    /// Variance of the conditional mean, `Var(E[N|L])`.
    pub fn variance_conditional_mean(&self) -> &Expr {
        &self.variance_conditional_mean
    }

    /// Total stationary variance, the sum of the two contributions.
    pub fn total(&self) -> Expr {
        Expr::add([
            self.mean_conditional_variance.clone(),
            self.variance_conditional_mean.clone(),
        ])
    }
}

const MAX_ELEMENTARY_ORDER: usize = 256;

/// `M(n+1; n+2; z) = (n+1)! (-z)^-(n+1) (1 - exp(z) sum_{k=0}^n (-z)^k/k!)`.
fn elementary_kummer(order: usize, argument: Expr) -> Expr {
    let negative = Expr::mul([Expr::integer(-1), argument.clone()]);
    let mut terms = Vec::with_capacity(order);
    terms.push(Expr::integer(1));
    let mut inverse_factorial = BigRational::new(1.into(), 1.into());
    for degree in 1..order {
        inverse_factorial /= BigInt::from(degree);
        let power = Expr::pow(negative.clone(), BigInt::from(degree))
            .expect("a positive integer power of a symbolic argument is defined");
        terms.push(Expr::mul([
            Expr::from_normalized_rational(inverse_factorial.clone()),
            power,
        ]));
    }
    let numerator = Expr::add([
        Expr::integer(1),
        Expr::mul([Expr::integer(-1), exp(argument), Expr::add(terms)]),
    ]);
    let factorial: BigInt = (1..=order).map(BigInt::from).product();
    let power = Expr::pow(negative, -BigInt::from(order))
        .expect("a certified nonzero argument has an inexact reciprocal");
    Expr::mul([Expr::integer(factorial), numerator, power])
}

fn positive_reciprocal(value: Expr) -> Expr {
    Expr::pow(value, -1).expect("validated stationary parameters give positive denominators")
}

fn stirling_row(order: usize) -> Vec<BigInt> {
    let mut row = vec![BigInt::from(1)];
    for n in 1..=order {
        row.push(BigInt::from(1));
        for j in (1..n).rev() {
            row[j] = &row[j] * j + &row[j - 1];
        }
        row[0] = BigInt::from(0);
    }
    row
}

#[cfg(test)]
mod tests {
    use num_rational::BigRational;
    use num_traits::{One, Zero};
    use symrs::math::RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE;
    use symrs::{ExactConstant, ExprView, REAL_POSITIVE_DOMAIN_PREDICATE};

    use super::*;

    #[test]
    fn unit_shape_pmf_uses_the_exponential_form_and_remains_a_probability_law() {
        let law = Telegraph::new(
            Expr::integer(1),
            Expr::integer(1),
            Expr::integer(1),
            Expr::integer(1),
        )
        .unwrap();
        let zero = law.pmf(0).unwrap();
        assert!(!zero.to_string().contains("HypergeometricPFQ"));
        let evaluate = |value: &Expr| {
            symrs::math::numeric::eval::evaluate_real_binary64(
                value,
                &std::collections::BTreeMap::new(),
            )
            .unwrap()
        };
        assert!((evaluate(&zero) - (1.0 - (-1.0f64).exp())).abs() < 1e-15);
        assert_eq!(law.pgf(&Expr::integer(1)).unwrap(), Expr::integer(1));
        assert_eq!(law.pgf(&Expr::integer(0)).unwrap(), zero);
        let total: f64 = (0..40)
            .map(|count| evaluate(&law.pmf(count).unwrap()))
            .sum();
        assert!((total - 1.0).abs() < 1e-12, "total {total}");
    }

    type Rates = [BigRational; 4];

    #[test]
    fn factorial_and_raw_moments_satisfy_distinct_generator_recurrences() {
        for rates in fixtures() {
            let law = law(&rates);
            let factorial = generator_factorial_moments(&rates, 12);
            let raw_moments = generator_raw_moments(&rates, 12);
            for (order, (factorial, raw)) in factorial.iter().zip(&raw_moments).enumerate() {
                assert_eq!(law.factorial_moment(order).as_rational(), Some(factorial));
                assert_eq!(law.raw_moment(order).as_rational(), Some(raw));
            }
        }
    }

    #[test]
    fn pgf_head_coefficients_match_the_joint_generator_about_one() {
        const DEGREE: usize = 14;
        for rates in fixtures() {
            let law = law(&rates);
            let moments = generator_factorial_moments(&rates, DEGREE);
            for z in [rat(-1, 2), rat(0, 1), rat(3, 2), rat(5, 1)] {
                let pgf = law.pgf(&Expr::from_normalized_rational(z.clone())).unwrap();
                let coefficients = kummer_coefficients(&pgf, DEGREE);
                let offset = z - BigRational::one();
                let mut weight = BigRational::one();
                for (j, (coefficient, moment)) in coefficients.iter().zip(&moments).enumerate() {
                    if j != 0 {
                        weight *= &offset / BigInt::from(j);
                    }
                    assert_eq!(*coefficient, moment * &weight, "degree {j}");
                }
            }
            assert_eq!(law.pgf(&Expr::integer(1)).unwrap(), Expr::integer(1));
            assert_eq!(law.pgf(&Expr::integer(0)).unwrap(), law.pmf(0).unwrap());
        }
    }

    #[test]
    fn shifted_mass_matches_independent_coefficient_extraction() {
        const DEGREE: usize = 16;
        for rates in fixtures() {
            let law = law(&rates);
            let moments = generator_factorial_moments(&rates, DEGREE);
            let mut factorial = BigInt::one();
            // Formal t rescales immigration. At degree m in t, the PGF in z is
            // F_m (z-1)^m / m!, whose z^n coefficient follows by the binomial theorem.
            let pgf_coefficients: Vec<_> = moments
                .into_iter()
                .enumerate()
                .map(|(m, moment)| {
                    if m != 0 {
                        factorial *= m;
                    }
                    moment / &factorial
                })
                .collect();
            for n in 0..=8 {
                let pmf = law.pmf(n).unwrap();
                let (prefactor, kummer) = mass_factors(&pmf);
                for (j, coefficient) in kummer_coefficients(kummer, DEGREE - n).iter().enumerate() {
                    let m = n + j;
                    let sign = if j.is_multiple_of(2) { 1 } else { -1 };
                    let expected = &pgf_coefficients[m] * (binomial(m, n) * sign);
                    assert_eq!(&prefactor * coefficient, expected, "count {n}, degree {m}");
                }
            }
        }
    }

    #[test]
    fn variance_split_and_fano_factor_match_joint_generator_moments() {
        for rates in fixtures() {
            let law = law(&rates);
            let split = law.variance_split();
            let factorial = generator_factorial_moments(&rates, 2);
            let raw_moments = generator_raw_moments(&rates, 2);
            let mixed_variance = &factorial[2] - factorial[1].pow(2);
            let total_variance = &raw_moments[2] - raw_moments[1].pow(2);
            let fano = &total_variance / &raw_moments[1];
            assert_eq!(
                split.mean_conditional_variance().as_rational(),
                Some(&factorial[1])
            );
            assert_eq!(
                split.variance_conditional_mean().as_rational(),
                Some(&mixed_variance)
            );
            assert_eq!(split.total().as_rational(), Some(&total_variance));
            assert_eq!(law.fano_factor().unwrap().as_rational(), Some(&fano));
        }
    }

    #[test]
    fn zero_immigration_is_a_point_mass_including_at_order_zero() {
        let law = Telegraph::new(
            Expr::integer(2),
            Expr::integer(3),
            Expr::integer(0),
            Expr::integer(7),
        )
        .unwrap();
        assert_eq!(law.pgf(&Expr::symbol("z")).unwrap(), Expr::integer(1));
        for order in [0, 1, 4, usize::MAX] {
            let value = Expr::integer(u8::from(order == 0));
            assert_eq!(law.pmf(order).unwrap(), value);
            assert_eq!(law.factorial_moment(order), value);
            assert_eq!(law.raw_moment(order), value);
        }
        assert_eq!(law.variance_split().total(), Expr::integer(0));
        assert_eq!(law.fano_factor(), Err(TelegraphError::ZeroMean));
    }

    #[test]
    fn invalid_exact_rates_are_rejected_at_construction() {
        for (index, name) in ["p", "q", "lambda", "delta"].into_iter().enumerate() {
            for invalid in [
                Expr::rational(-2, 3).unwrap(),
                Expr::exact_constant(ExactConstant::ImaginaryUnit),
            ] {
                let mut rates = std::array::from_fn(|_| Expr::integer(1));
                rates[index] = invalid;
                let [p, q, lambda, delta] = rates;
                assert_eq!(
                    Telegraph::new(p, q, lambda, delta),
                    Err(TelegraphError::InvalidRate(name))
                );
            }
            if name != "lambda" {
                let mut rates = std::array::from_fn(|_| Expr::integer(1));
                rates[index] = Expr::integer(0);
                let [p, q, lambda, delta] = rates;
                assert_eq!(
                    Telegraph::new(p, q, lambda, delta),
                    Err(TelegraphError::InvalidRate(name))
                );
            }
        }
    }

    #[test]
    fn impossible_switching_sum_is_rejected_before_taking_reciprocals() {
        let p = Expr::symbol("p");
        let q = Expr::mul([Expr::integer(-1), p.clone()]);
        assert_eq!(
            Telegraph::new(p, q, Expr::integer(1), Expr::integer(1)),
            Err(TelegraphError::InvalidRate("scaled switching-rate sum"))
        );
    }

    #[test]
    fn all_symbolic_outputs_preserve_rate_and_input_conditions() {
        let [p, q, lambda, delta] = ["p", "q", "lambda", "delta"].map(Expr::symbol);
        let inherited = DomainCondition::NonZero(Expr::symbol("external_rate_condition"));
        let required = [
            DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [p.clone()]),
            DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [q.clone()]),
            DomainCondition::predicate(
                RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
                [lambda.clone()],
            ),
            DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [delta.clone()]),
            inherited.clone(),
        ];
        let law = Telegraph::new(p.with_domain_condition(inherited), q, lambda, delta).unwrap();
        let argument_condition =
            DomainCondition::NonZero(Expr::symbol("external_argument_condition"));
        let at_one = law
            .pgf(&Expr::integer(1).with_domain_condition(argument_condition.clone()))
            .unwrap();
        assert_eq!(at_one.as_rational(), Some(&BigRational::one()));
        assert!(at_one.domain_conditions().contains(&argument_condition));
        let split = law.variance_split();
        let fano = law.fano_factor().unwrap();
        assert!(fano.domain_conditions().iter().any(|condition| {
            matches!(condition, DomainCondition::NonZero(denominator)
                if denominator.without_conditions() == split.mean_conditional_variance().without_conditions())
        }));
        for result in [
            at_one,
            law.pgf(&Expr::symbol("z")).unwrap(),
            law.pmf(2).unwrap(),
            law.factorial_moment(0),
            law.factorial_moment(4),
            law.raw_moment(0),
            law.raw_moment(4),
            split.mean_conditional_variance().clone(),
            split.variance_conditional_mean().clone(),
            split.total(),
            fano,
        ] {
            for condition in &required {
                assert!(
                    result.domain_conditions().contains(condition),
                    "missing {condition:?} in {result:?}"
                );
            }
        }
    }

    fn fixtures() -> [Rates; 2] {
        [
            [rat(2, 1), rat(5, 1), rat(11, 1), rat(3, 1)],
            [rat(5, 3), rat(3, 7), rat(7, 6), rat(2, 5)],
        ]
    }

    fn rat(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(numerator.into(), denominator.into())
    }

    fn law(rates: &Rates) -> Telegraph {
        let [p, q, lambda, delta] = rates.clone().map(Expr::from_normalized_rational);
        Telegraph::new(p, q, lambda, delta).unwrap()
    }

    fn generator_factorial_moments(
        [p, q, lambda, delta]: &Rates,
        order: usize,
    ) -> Vec<BigRational> {
        let mut total = vec![BigRational::one()];
        let mut active = p / (p + q);
        // Apply the jump generator separately to (N)_k and I[state=1](N)_k.
        for k in 1..=order {
            let drift = delta * BigInt::from(k);
            let birth = lambda * &active * BigInt::from(k);
            let next = &birth / &drift;
            active = (birth + p * &next) / (p + q + drift);
            total.push(next);
        }
        total
    }

    fn generator_raw_moments([p, q, lambda, delta]: &Rates, order: usize) -> Vec<BigRational> {
        let mut total = vec![BigRational::one()];
        let mut active = vec![p / (p + q)];
        // Apply the generator directly to N^k and its state-1 restriction. Use the
        // binomial expansions of (N+1)^k-N^k and N[(N-1)^k-N^k], not Stirling numbers.
        for k in 1..=order {
            let mut birth = BigRational::zero();
            let mut total_death = BigRational::zero();
            let mut active_death = BigRational::zero();
            for j in 0..k {
                let coefficient = binomial(k, j);
                birth += &active[j] * &coefficient;
                if j + 1 < k {
                    let sign = if (k - j).is_multiple_of(2) { 1 } else { -1 };
                    let coefficient = coefficient * sign;
                    total_death += &total[j + 1] * &coefficient;
                    active_death += &active[j + 1] * coefficient;
                }
            }
            birth *= lambda;
            let drift = delta * BigInt::from(k);
            let next = (&birth + total_death * delta) / &drift;
            active.push((birth + active_death * delta + p * &next) / (p + q + drift));
            total.push(next);
        }
        total
    }

    fn binomial(n: usize, k: usize) -> BigInt {
        (0..k).fold(BigInt::one(), |value, j| value * (n - j) / (j + 1))
    }

    fn mass_factors(mass: &Expr) -> (BigRational, &Expr) {
        let ExprView::Mul(factors) = mass.view() else {
            return (BigRational::one(), mass);
        };
        let [first, second] = factors else {
            panic!("expected one numeric prefactor and one Kummer head, got {mass:?}");
        };
        if let Some(value) = first.as_rational() {
            (value.clone(), second)
        } else {
            (second.as_rational().unwrap().clone(), first)
        }
    }

    fn kummer_coefficients(head: &Expr, degree: usize) -> Vec<BigRational> {
        let ExprView::Function {
            function,
            args: [p, q, a, c, x],
        } = head.view()
        else {
            panic!("expected the five-argument PFQ head, got {head:?}");
        };
        assert_eq!(function.name(), "HypergeometricPFQ");
        assert_eq!(*p, Expr::integer(1));
        assert_eq!(*q, Expr::integer(1));
        let (a, c, x) = (
            a.as_rational().unwrap(),
            c.as_rational().unwrap(),
            x.as_rational().unwrap(),
        );
        let mut coefficients = vec![BigRational::one()];
        for j in 0..degree {
            let offset = BigInt::from(j);
            let next = &coefficients[j] * x * (a + &offset) / ((c + offset) * BigInt::from(j + 1));
            coefficients.push(next);
        }
        coefficients
    }
}
