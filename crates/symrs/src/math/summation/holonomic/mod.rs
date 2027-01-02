//! Exact univariate D-finite germs and P-recursive sequences.

pub mod analytic;
mod closure;
pub mod combinatorics;
mod diagonal;
mod hypergeometric;
mod series;
mod support;

pub use diagonal::{
    MultivariateDiagonalCertificate, diagonal, diagonal_multivariate,
    diagonal_multivariate_certificate, diagonal_square_root,
};
pub use hypergeometric::{HypergeometricTermError, hypergeometric_shift_quotient};
pub use series::{HolonomicFunction, PRecursiveSequence};
pub use support::{HolonomicError, HolonomicLimits};

#[cfg(test)]
mod tests {
    use num_rational::BigRational;
    use num_traits::{One, Zero};
    use symrs_algebra::UniPolynomial;

    use crate::Symbol;
    use crate::math::rational_function::RationalFunction as Rat;
    use crate::math::real_algebraic::RealAlgebraic;

    use super::super::ore::DifferentialOreOperator;
    use super::combinatorics::{
        Class, CombinatoricsError, GeneratingKind, rational_asymptotic, square_root_asymptotic,
    };
    use super::*;

    fn z(n: i64) -> BigRational {
        BigRational::from_integer(n.into())
    }
    fn rational(n: i64, d: i64) -> BigRational {
        BigRational::new(n.into(), d.into())
    }
    fn poly(c: &[i64]) -> UniPolynomial {
        UniPolynomial::from_coefficients(c.iter().copied().map(z))
    }

    #[test]
    fn cyclic_differential_closure_certifies_exp_sin_and_trig_identity() {
        let limits = HolonomicLimits::default();
        let exp = HolonomicFunction::exp(limits).unwrap();
        let sin = HolonomicFunction::sin(limits).unwrap();
        let cos = HolonomicFunction::cos(limits).unwrap();
        let product = exp.mul(&sin).unwrap();
        assert_eq!(
            product.coefficients(7).unwrap(),
            [
                z(0),
                z(1),
                z(1),
                rational(1, 3),
                z(0),
                rational(-1, 30),
                rational(-1, 90)
            ]
        );
        assert_eq!(
            product
                .annihilator()
                .terms()
                .map(|(i, j, c)| (i, j, c.clone()))
                .collect::<Vec<_>>(),
            vec![(0, 0, z(2)), (0, 1, z(-2)), (0, 2, z(1))]
        );
        let identity = sin.mul(&sin).unwrap().add(&cos.mul(&cos).unwrap()).unwrap();
        assert_eq!(
            identity.coefficients(24).unwrap(),
            std::iter::once(z(1))
                .chain(std::iter::repeat_n(z(0), 23))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            identity.differentiate().unwrap().coefficients(16).unwrap(),
            vec![z(0); 16]
        );
        assert_eq!(
            cos.integrate(z(0)).unwrap().coefficients(16).unwrap(),
            sin.coefficients(16).unwrap()
        );
    }

    #[test]
    fn rational_substitution_and_nonzero_taylor_center_are_exact() {
        let limits = HolonomicLimits::default();
        let x = Symbol::new("x");
        let value = Rat::variable(x.clone());
        let exp = HolonomicFunction::exp(limits).unwrap();
        let composed = exp.compose_algebraic(&value.pow(2).unwrap(), &x).unwrap();
        assert_eq!(
            composed.coefficients(7).unwrap(),
            [z(1), z(0), z(1), z(0), rational(1, 2), z(0), rational(1, 6)]
        );
        let op = DifferentialOreOperator::from_terms([(1, 1, z(1)), (0, 0, z(-2))]).unwrap();
        let square = HolonomicFunction::at_regular_point(op, z(3), vec![z(9)], limits).unwrap();
        assert_eq!(
            square.coefficients(5).unwrap(),
            [z(9), z(6), z(1), z(0), z(0)]
        );
        let shifted = square
            .compose_algebraic(&value.add(&Rat::from_rational(z(3))).unwrap(), &x)
            .unwrap();
        assert_eq!(
            shifted.coefficients(5).unwrap(),
            square.coefficients(5).unwrap()
        );
        let bessel = HolonomicFunction::bessel_j(2, limits).unwrap();
        assert_eq!(
            bessel.coefficients(7).unwrap(),
            [
                z(0),
                z(0),
                rational(1, 8),
                z(0),
                rational(-1, 96),
                z(0),
                rational(1, 3072)
            ]
        );
    }

    #[test]
    fn hadamard_and_taylor_recurrence_round_trip() {
        let limits = HolonomicLimits::default();
        let x = Symbol::new("x");
        let all_ones = HolonomicFunction::power_one_plus(z(-1), limits)
            .unwrap()
            .compose_algebraic(&Rat::variable(x.clone()).neg(), &x)
            .unwrap();
        let fibonacci = HolonomicFunction::fibonacci_ogf(limits).unwrap();
        let product = all_ones.hadamard_product(&fibonacci).unwrap();
        let expected = [0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55].map(z);
        assert_eq!(product.coefficients(expected.len()).unwrap(), expected);
        assert_eq!(
            fibonacci
                .to_recurrence()
                .unwrap()
                .to_holonomic()
                .unwrap()
                .coefficients(expected.len())
                .unwrap(),
            expected
        );
        let recurrence = PRecursiveSequence::new(
            vec![poly(&[0, -1]), poly(&[-1, 1])],
            vec![z(1), z(0), z(5)],
            limits,
        )
        .unwrap();
        assert_eq!(
            recurrence.terms(6).unwrap(),
            [z(1), z(0), z(5), z(10), z(15), z(20)]
        );
        assert!(matches!(
            PRecursiveSequence::new(
                vec![poly(&[0, -1]), poly(&[-1, 1])],
                vec![z(1), z(0)],
                limits
            ),
            Err(HolonomicError::InsufficientInitialValues { .. })
        ));
    }

    #[test]
    fn nested_cauchy_product_gives_factorial_scaled_domb_numbers() {
        let f = PRecursiveSequence::new(
            vec![poly(&[-1]), poly(&[1, 2, 1])],
            vec![z(1)],
            HolonomicLimits::default(),
        )
        .unwrap();
        let g = f.cauchy_product(&f).unwrap();
        let fourth = g.cauchy_product(&g).unwrap();
        let terms = fourth.terms(64).unwrap();
        assert_eq!(terms[..4], [z(1), z(4), z(7), rational(64, 9)]);
        // Independent Domb recurrence for the fourth power scaled by (n!)^2.
        let mut domb = Vec::with_capacity(terms.len());
        let mut scale = z(1);
        for (i, term) in terms.iter().enumerate() {
            let n = i as i64;
            if n > 0 {
                scale *= z(n * n);
            }
            domb.push(term * &scale);
            if i >= 2 {
                assert_eq!(
                    z(n.pow(3)) * &domb[i],
                    z(2 * (2 * n - 1) * (5 * n * (n - 1) + 2)) * &domb[i - 1]
                        - z(64 * (n - 1).pow(3)) * &domb[i - 2]
                );
            }
        }
    }

    #[test]
    fn large_recurrence_budgets_are_honored_without_oversized_allocations() {
        let limits = HolonomicLimits::unbounded();
        assert_eq!(HolonomicLimits::default(), limits);
        let ones =
            PRecursiveSequence::new(vec![poly(&[-1]), poly(&[1])], vec![z(1)], limits).unwrap();
        assert_eq!(ones.terms(65_537).unwrap()[65_536], z(1));
        assert!(matches!(
            ones.terms(usize::MAX),
            Err(HolonomicError::ResourceLimit {
                resource: "dense workspace bytes",
                ..
            })
        ));
        assert!(HolonomicFunction::bessel_j(usize::MAX, limits).is_err());
        assert!(matches!(
            limits.check_matrix(usize::MAX, 2),
            Err(HolonomicError::SizeOverflow)
        ));
        let exp = HolonomicFunction::exp(HolonomicLimits::default()).unwrap();
        assert_eq!(exp.coefficients(600).unwrap()[599].numer(), &1.into());
    }

    #[test]
    fn cancellation_interrupts_recurrence_and_closure() {
        let exp = HolonomicFunction::exp(HolonomicLimits::unbounded()).unwrap();
        let token = crate::CancellationToken::new();
        token.cancel();
        crate::with_cancellation(&token, || {
            assert!(matches!(
                exp.coefficients(100_000),
                Err(HolonomicError::Cancelled(_))
            ));
            assert!(matches!(exp.mul(&exp), Err(HolonomicError::Cancelled(_))));
        });
        assert_eq!(exp.coefficients(2).unwrap(), [z(1), z(1)]);
    }

    #[test]
    fn custom_limits_apply_to_construction_and_term_generation() {
        let limits = HolonomicLimits::default()
            .with_terms(640)
            .with_degree(96)
            .with_matrix_entries(32_768)
            .with_coefficient_bits(8192);
        assert_eq!(limits, HolonomicLimits::new(640, 96, 32_768, 8192));
        let ones =
            PRecursiveSequence::new(vec![poly(&[-1]), poly(&[1])], vec![z(1)], limits).unwrap();
        let counts = ones.cauchy_product(&ones).unwrap();
        assert_eq!(counts.terms(640).unwrap()[639], z(640));
        assert!(matches!(
            counts.terms(641),
            Err(HolonomicError::ResourceLimit {
                resource: "series coefficients",
                maximum: 640,
                ..
            })
        ));
        assert!(matches!(
            HolonomicFunction::sin(limits.with_degree(1)),
            Err(HolonomicError::ResourceLimit {
                resource: "polynomial degree or order",
                ..
            })
        ));
        let growth = PRecursiveSequence::new(
            vec![poly(&[-3]), poly(&[1])],
            vec![z(1)],
            limits.with_coefficient_bits(2),
        )
        .unwrap();
        assert_eq!(growth.terms(2).unwrap(), [z(1), z(3)]);
        assert!(matches!(
            growth.terms(3),
            Err(HolonomicError::ResourceLimit {
                resource: "coefficient bits",
                ..
            })
        ));
    }

    #[test]
    fn closure_checks_intersected_budgets_and_handles_large_periodic_systems() {
        let periodic = |limits| {
            let coefficients = [-1, 0, 0, 0, 0, 0, 1].map(|c| poly(&[c]));
            PRecursiveSequence::new(coefficients.to_vec(), (1..=6).map(z).collect(), limits)
                .unwrap()
        };
        let defaults = HolonomicLimits::default();
        let sequence = periodic(defaults);
        let small = periodic(defaults.with_matrix_entries(1024));
        assert!(matches!(
            sequence.hadamard_product(&small),
            Err(HolonomicError::ResourceLimit {
                resource: "matrix entries",
                actual: 1332,
                maximum: 1024,
            })
        ));
        let squared = sequence.hadamard_product(&sequence).unwrap();
        let expected = (0..96)
            .map(|i| z((i % 6 + 1_i64).pow(2)))
            .collect::<Vec<_>>();
        assert_eq!(squared.terms(96).unwrap(), expected);
    }

    #[test]
    fn large_cauchy_product_of_every_sixth_exponential_coefficient() {
        // Each factor has differential order six, so the tensor system needs
        // 36 * 37 entries even though its cyclic subspace is smaller.
        let exp6 = |limits| {
            let op = DifferentialOreOperator::from_terms([(0, 6, z(1)), (0, 0, z(-1))]).unwrap();
            HolonomicFunction::new(op, [1, 0, 0, 0, 0, 0].map(z).to_vec(), limits)
                .unwrap()
                .to_recurrence()
                .unwrap()
        };
        let defaults = HolonomicLimits::default();
        let sequence = exp6(defaults);
        let limited = exp6(defaults.with_matrix_entries(1024));
        assert!(matches!(
            sequence.cauchy_product(&limited),
            Err(HolonomicError::ResourceLimit {
                resource: "matrix entries",
                ..
            })
        ));
        let squared = sequence.cauchy_product(&sequence).unwrap();
        let terms = squared.terms(49).unwrap();
        let mut factorial = z(1);
        let mut expected = vec![z(0); terms.len()];
        for (i, coefficient) in expected.iter_mut().enumerate() {
            factorial *= z(i.max(1) as i64);
            if i % 6 == 0 {
                // Sum of binomial coefficients in residue class 0 mod 6.
                let sum = if i == 0 {
                    1
                } else {
                    (2_i64.pow(i as u32) + 2 * (-27_i64).pow((i / 6) as u32) + 2) / 6
                };
                *coefficient = z(sum) / &factorial;
            }
        }
        assert_eq!(terms, expected);
    }

    #[test]
    fn partial_prefix_residual_preserves_even_and_odd_sequences() {
        let defaults = HolonomicLimits::default();
        let odd = PRecursiveSequence::new(
            vec![poly(&[-1]), poly(&[0]), poly(&[1])],
            vec![z(0), z(1)],
            defaults,
        )
        .unwrap();
        let even = PRecursiveSequence::new(
            odd.shift_coefficients().collect(),
            vec![z(1), z(0)],
            defaults,
        )
        .unwrap();
        let product = even.cauchy_product(&odd).unwrap();
        assert_eq!(
            product.terms(10).unwrap(),
            [0, 1, 0, 2, 0, 3, 0, 4, 0, 5].map(z)
        );
    }

    #[test]
    fn rational_diagonal_is_central_binomial() {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let d = Rat::one()
            .sub(&Rat::variable(x.clone()))
            .unwrap()
            .sub(&Rat::variable(y.clone()))
            .unwrap();
        let diagonal =
            diagonal(&d.reciprocal().unwrap(), &x, &y, HolonomicLimits::default()).unwrap();
        assert_eq!(
            diagonal.coefficients(8).unwrap(),
            [1, 2, 6, 20, 70, 252, 924, 3432].map(z)
        );
    }

    #[test]
    fn implicit_composition_and_algebraic_diagonal() {
        let limits = HolonomicLimits::default();
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let x_value = Rat::variable(x.clone());
        let y_value = Rat::variable(y.clone());
        let exp = HolonomicFunction::exp(limits).unwrap();
        let composed = exp
            .compose_implicit(&[x_value.neg(), Rat::from_rational(z(2))], &x)
            .unwrap();
        assert_eq!(
            composed.coefficients(5).unwrap(),
            [
                z(1),
                rational(1, 2),
                z(0),
                rational(1, 48),
                rational(-5, 384)
            ]
        );
        let radicand = Rat::one().sub(&x_value).unwrap().sub(&y_value).unwrap();
        let branch = diagonal_square_root(&Rat::one(), &radicand, &x, &y, limits).unwrap();
        assert_eq!(
            branch.coefficients(4).unwrap(),
            [
                z(1),
                rational(-1, 4),
                rational(-15, 64),
                rational(-105, 256)
            ]
        );
        let repeated_pole = diagonal(
            &radicand.pow(2).unwrap().reciprocal().unwrap(),
            &x,
            &y,
            limits,
        )
        .unwrap();
        assert_eq!(
            repeated_pole.coefficients(4).unwrap(),
            [1, 6, 30, 140].map(z)
        );
    }

    #[test]
    fn hadamard_preserves_finite_support_at_singular_shift_indices() {
        let limits = HolonomicLimits::default();
        let polynomial =
            PRecursiveSequence::new(vec![poly(&[-2, 1])], vec![z(0), z(0), z(3)], limits).unwrap();
        let shifted = PRecursiveSequence::new(
            vec![poly(&[0, -1]), poly(&[0, 1])],
            vec![z(4), z(7)],
            limits,
        )
        .unwrap();
        let product = polynomial.hadamard_product(&shifted).unwrap();
        assert_eq!(product.terms(6).unwrap(), [0, 0, 21, 0, 0, 0].map(z));
        let a = PRecursiveSequence::new(
            vec![poly(&[0, -1]), poly(&[0, 1])],
            vec![z(11), z(13)],
            limits,
        )
        .unwrap();
        let b = a.hadamard_product(&shifted).unwrap();
        assert_eq!(b.terms(5).unwrap(), [44, 91, 91, 91, 91].map(z));
    }

    #[test]
    fn binary_tree_specification_and_catalan_transfer() {
        let limits = HolonomicLimits::default();
        let x = Symbol::new("x");
        let tree = Class::RecursiveClass {
            empty_count: 1,
            rule: Box::new(Class::Union(
                Box::new(Class::Neutral),
                Box::new(Class::Product(
                    Box::new(Class::Atom),
                    Box::new(Class::Product(
                        Box::new(Class::Reference),
                        Box::new(Class::Reference),
                    )),
                )),
            )),
        };
        let equation = tree.equation(&x, GeneratingKind::Ordinary, limits).unwrap();
        assert!(equation.lhs().is_some());
        let square = crate::Expr::pow(equation.lhs().unwrap().clone(), 2).unwrap();
        assert_eq!(
            equation.rhs(),
            &crate::Expr::add([
                crate::Expr::integer(1),
                crate::Expr::mul([crate::Expr::symbol("x"), square])
            ])
        );
        let expected = [1, 1, 2, 5, 14, 42, 132, 429].map(z);
        assert_eq!(
            tree.coefficients(GeneratingKind::Ordinary, 8, limits)
                .unwrap(),
            expected
        );
        assert_eq!(
            HolonomicFunction::catalan_ogf(limits)
                .unwrap()
                .coefficients(8)
                .unwrap(),
            expected
        );
        let asymptotic = square_root_asymptotic(
            &poly(&[1]),
            &poly(&[-1]),
            &poly(&[1, -4]),
            &poly(&[0, 2]),
            &x,
            limits,
        )
        .unwrap();
        assert!(
            asymptotic
                .singularity()
                .equals(&RealAlgebraic::from_rational(rational(1, 4)).unwrap())
                .unwrap()
        );
        assert!(
            asymptotic
                .algebraic_factor()
                .equals(&RealAlgebraic::from_rational(BigRational::one()).unwrap())
                .unwrap()
        );
        assert_eq!(asymptotic.exponent(), &rational(-3, 2));
        assert!(asymptotic.has_inverse_sqrt_pi());
    }

    #[test]
    fn labelled_sets_of_cycles_and_sequences_both_count_permutations() {
        let limits = HolonomicLimits::default();
        let cycles = Class::Set(Box::new(Class::Cycle(Box::new(Class::Atom))));
        let sequences = Class::Sequence(Box::new(Class::Atom));
        for class in [cycles, sequences] {
            assert_eq!(
                class
                    .counts(GeneratingKind::Exponential, 8, limits)
                    .unwrap(),
                [1, 1, 2, 6, 24, 120, 720, 5040].map(Into::into)
            );
        }
    }

    #[test]
    fn egf_classes_and_rational_dominance() {
        let limits = HolonomicLimits::default();
        let set = Class::Set(Box::new(Class::Atom));
        let cycle = Class::Cycle(Box::new(Class::Atom));
        assert_eq!(
            set.counts(GeneratingKind::Exponential, 6, limits).unwrap(),
            [1, 1, 1, 1, 1, 1].map(Into::into)
        );
        assert_eq!(
            cycle
                .counts(GeneratingKind::Exponential, 6, limits)
                .unwrap(),
            [0, 1, 1, 2, 6, 24].map(Into::into)
        );
        assert!(matches!(
            set.coefficients(GeneratingKind::Ordinary, 3, limits),
            Err(CombinatoricsError::RequiresLabels)
        ));
        let x = Symbol::new("x");
        let value = poly(&[0, 1])
            .to_rational_function(&poly(&[1, -1, -1]), &x)
            .unwrap();
        let asymptotic = rational_asymptotic(&value, &x, limits).unwrap();
        assert_eq!(asymptotic.exponent(), &BigRational::zero());
        let c = asymptotic.algebraic_factor();
        assert!(
            c.multiply(c)
                .unwrap()
                .equals(&RealAlgebraic::from_rational(rational(1, 5)).unwrap())
                .unwrap()
        );
        let periodic = poly(&[1])
            .to_rational_function(&poly(&[1, 0, -1]), &x)
            .unwrap();
        assert!(matches!(
            rational_asymptotic(&periodic, &x, limits),
            Err(CombinatoricsError::UncertifiedDominance)
        ));
    }

    #[test]
    fn motzkin_and_double_pole_transfer_use_exact_normalization() {
        let x = Symbol::new("x");
        let limits = HolonomicLimits::default();
        let motzkin = square_root_asymptotic(
            &poly(&[1, -1]),
            &poly(&[-1]),
            &poly(&[1, -2, -3]),
            &poly(&[0, 0, 2]),
            &x,
            limits,
        )
        .unwrap();
        let rho = RealAlgebraic::from_rational(rational(1, 3)).unwrap();
        assert!(motzkin.singularity().equals(&rho).unwrap());
        let c = motzkin.algebraic_factor();
        let expected_square = RealAlgebraic::from_rational(rational(27, 4)).unwrap();
        assert!(c.multiply(c).unwrap().equals(&expected_square).unwrap());
        assert_eq!(motzkin.exponent(), &rational(-3, 2));
        let q = poly(&[1, -2, 1]);
        let double_pole = rational_asymptotic(
            &poly(&[1]).to_rational_function(&q, &x).unwrap(),
            &x,
            limits,
        )
        .unwrap();
        assert_eq!(double_pole.exponent(), &z(1));
        assert!(!double_pole.has_inverse_sqrt_pi());
        assert!(
            double_pole
                .algebraic_factor()
                .equals(&RealAlgebraic::from_rational(z(1)).unwrap())
                .unwrap()
        );
    }
}
