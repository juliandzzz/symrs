use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs::math::RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE;
use symrs::{ExactConstant, ExprView, REAL_POSITIVE_DOMAIN_PREDICATE};

use super::*;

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
    let argument_condition = DomainCondition::NonZero(Expr::symbol("external_argument_condition"));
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

fn generator_factorial_moments([p, q, lambda, delta]: &Rates, order: usize) -> Vec<BigRational> {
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
