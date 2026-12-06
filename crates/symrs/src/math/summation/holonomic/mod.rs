//! Exact univariate D-finite germs and P-recursive sequences.

mod closure;
pub mod combinatorics;
mod diagonal;
mod hypergeometric;
mod series;
mod support;

pub use diagonal::{diagonal, diagonal_square_root};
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
