//! Exact simple number fields, algebraic roots, and factorization over them.

mod complex_root;
mod embedding;
mod expression;
mod field;
mod lift;
mod polynomial;
mod primitive;
mod qqbar;
mod rational;
mod relations;
mod root;
mod tower;

pub use complex_root::ComplexAlgebraicRoot;
pub use expression::{
    factor_expr_over_extension, factor_expr_over_extension_with_limits, gcd_expr_over_extension,
    gcd_expr_over_extension_with_limits, rational_expr_over_extension,
    rational_expr_over_extension_with_limits,
};
pub use field::{AlgExtElem, AlgebraicExtension, RationalEmbedding};
pub use lift::AlgebraicLift;
pub use polynomial::{
    ExtFactorization, ExtPoly, factor_over_extension, factor_over_extension_with_limits,
};
pub use primitive::{
    QuadraticRoot, RelativeAdjunction, adjoin_root, adjoin_root_with_limits, merge_extensions,
    merge_extensions_with_limits, resolve_quadratic_root, resolve_quadratic_root_with_limits,
};
pub use qqbar::Qqbar;
pub use relations::{integer_relation_candidates, integer_relation_residual};
pub use root::AlgebraicRoot;
pub use tower::{TowerContext, TowerLimits, TowerNumber};

use thiserror::Error;

/// An invalid input or an exact computation that could not be certified.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum ExtensionError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("a minimal polynomial must have positive degree")]
    InvalidMinimalPolynomial,
    #[error("a root order must be positive")]
    InvalidRootOrder,
    #[error("the supplied minimal polynomial is reducible over its coefficient field")]
    ReducibleMinimalPolynomial,
    #[error("operands belong to different algebraic extensions")]
    FieldMismatch,
    #[error("division by zero")]
    DivisionByZero,
    #[error("polynomial division is not exact")]
    InexactDivision,
    #[error("zero does not have a finite factorization")]
    ZeroPolynomial,
    #[error("expression is not a polynomial over the supplied extension")]
    NotPolynomial,
    #[error("polynomial GCD over an algebraic extension requires one indeterminate")]
    MultivariateGcd,
    #[error("a deterministic factorization resource bound was exceeded")]
    ResourceLimit,
    #[error("exact algebraic reconstruction failed")]
    CertificationFailed,
    #[error("root index {index} is outside the {root_count} indexed roots")]
    RootIndexOutOfBounds { index: usize, root_count: usize },
    #[error("the generator expressions do not identify compatible embeddings")]
    AmbiguousEmbedding,
}

mod matrix_context {
    use super::{AlgExtElem, AlgebraicExtension, ExtensionError};
    use crate::linear::exact_field::{FieldContext, MatrixField, context_via, number_field};

    number_field!(
        AlgebraicExtension,
        AlgExtElem,
        ExtensionError,
        FieldMismatch,
        sub,
        mul,
        AlgExtElem::neg
    );
    context_via!(AlgExtElem, AlgExtElem, AlgebraicExtension, self => self.field());
}

#[cfg(test)]
mod tests {
    use num_rational::BigRational;
    use num_traits::{One, Zero};

    use super::*;
    use crate::Expr;
    use crate::univariate::UniPolynomial;

    fn q(value: i64) -> BigRational {
        BigRational::from_integer(value.into())
    }

    fn qs(values: &[i64]) -> impl Iterator<Item = BigRational> + '_ {
        values.iter().copied().map(q)
    }

    fn sqrt(value: i64) -> AlgebraicExtension {
        AlgebraicExtension::new(
            qs(&[-value, 0, 1]),
            Expr::apply("sqrt", [Expr::integer(value)]),
        )
        .unwrap()
    }

    fn linear(root: &AlgExtElem) -> ExtPoly {
        ExtPoly::new(root.field(), vec![root.neg(), root.field().one()]).unwrap()
    }

    fn assert_factors(input: &ExtPoly, expected: &[ExtPoly]) {
        let result = factor_over_extension(input).unwrap();
        assert_eq!(result.reconstruct().unwrap(), *input);
        assert_eq!(result.unit(), input.leading_coefficient().unwrap());
        assert_eq!(result.factors().len(), expected.len());
        for factor in expected {
            assert!(
                result.factors().contains(&(factor.clone(), 1)),
                "missing factor {factor:?}"
            );
        }
    }

    #[test]
    fn products_with_mixed_coordinate_denominators_match_rational_reduction() {
        let field = AlgebraicExtension::cyclotomic(35, Expr::symbol("z")).unwrap();
        let coordinates = |k: usize| {
            field.from_coefficients(
                (0..field.degree())
                    .map(|i| BigRational::new((i as i64 - 7).into(), (i + k).into())),
            )
        };
        let a = coordinates(1);
        let b = coordinates(5);
        let product = a.mul(&b).unwrap();
        let expected = a
            .power_basis()
            .mul(b.power_basis())
            .residue(field.modulus())
            .unwrap();
        assert_eq!(product.power_basis(), &expected);
        assert_eq!(product, b.mul(&a).unwrap());
        assert_eq!(product.mul(&field.zero()).unwrap(), field.zero());
        assert_eq!(
            AlgebraicExtension::cyclotomic(0, Expr::symbol("z")),
            Err(ExtensionError::InvalidMinimalPolynomial)
        );
    }

    #[test]
    fn field_operations_reduce_invert_and_round_trip() {
        let k = sqrt(2);
        let a = k.generator();
        assert_eq!(a.to_expr(), *k.generator_expr());
        assert_eq!(a.mul(&a).unwrap().as_rational(), Some(q(2)));
        let b = a.add(&k.one()).unwrap();
        let inverse = b.inverse().unwrap();
        assert_eq!(inverse, a.sub(&k.one()).unwrap());
        assert_eq!(b.mul(&inverse).unwrap(), k.one());
        assert_eq!(k.one().div(&b).unwrap(), inverse);
        assert_eq!(k.from_expr(&inverse.to_expr()).unwrap(), inverse);
        let reciprocal_label = Expr::pow(k.generator_expr().clone(), -1).unwrap();
        assert_eq!(
            k.from_expr(&reciprocal_label).unwrap(),
            a.inverse().unwrap()
        );
        let opaque = a
            .to_expr()
            .with_domain_condition(crate::DomainCondition::predicate("unknown", []));
        assert_eq!(k.from_expr(&opaque), Err(ExtensionError::NotPolynomial));
        assert_eq!(a.pow(-3).unwrap().mul(&a.pow(3).unwrap()).unwrap(), k.one());
        assert_eq!(k.zero().inverse(), Err(ExtensionError::DivisionByZero));
        assert_eq!(
            a.add(&sqrt(3).generator()),
            Err(ExtensionError::FieldMismatch)
        );
    }

    #[test]
    fn validates_rational_coefficients_and_nontrivial_galois_groups() {
        let label = Expr::symbol("a");
        let q_half = BigRational::new(1.into(), 2.into());
        let a = AlgebraicExtension::new([-q_half.clone(), q(0), q(1)], label.clone()).unwrap();
        assert_eq!(a.generator().pow(2).unwrap().as_rational(), Some(q_half));
        let quartic = AlgebraicExtension::new(qs(&[1, 0, -10, 0, 1]), label.clone()).unwrap();
        assert_eq!(quartic.degree(), 4);
        assert_eq!(
            AlgebraicExtension::new(qs(&[-1, 0, 1]), label.clone()),
            Err(ExtensionError::ReducibleMinimalPolynomial)
        );
        assert_eq!(
            AlgebraicExtension::new(qs(&[1, 0]), label),
            Err(ExtensionError::InvalidMinimalPolynomial)
        );
    }

    #[test]
    fn polynomial_inverse_reduces_over_the_coefficient_field() {
        let field = sqrt(2);
        let a = field.generator();
        let factor = linear(&a);
        let modulus = factor.pow(2).unwrap().scale(&a).unwrap();
        let value = linear(&a.neg()).pow(3).unwrap();
        let inverse = value.inverse_mod(&modulus).unwrap().unwrap();
        assert!(inverse.degree() < modulus.degree());
        assert!(
            value
                .mul(&inverse)
                .unwrap()
                .div_rem(&modulus)
                .unwrap()
                .1
                .is_one()
        );
        assert_eq!(factor.inverse_mod(&modulus), Ok(None));
        assert_eq!(value.inverse_mod(&value.zero_like()), Ok(None));
        assert_eq!(value.inverse_mod(&value.one_like()), Ok(None));
        assert_eq!(
            value.inverse_mod(&linear(&sqrt(3).generator())),
            Err(ExtensionError::FieldMismatch)
        );
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        assert_eq!(
            symrs_core::with_cancellation(&token, || value.inverse_mod(&modulus)),
            Err(ExtensionError::Cancelled(symrs_core::Cancelled::requested()))
        );
    }

    #[test]
    fn norm_and_gcd_agree_with_correct_sign_and_yun_multiplicities() {
        let k = sqrt(2);
        let a = k.generator();
        let f = linear(&a);
        let g = linear(&a.neg());
        assert_eq!(
            f.norm().unwrap(),
            UniPolynomial::from_coefficients(qs(&[-2, 0, 1]))
        );
        assert_eq!(
            ExtPoly::constant(a.clone()).norm().unwrap(),
            UniPolynomial::constant(q(-2))
        );
        assert_eq!(
            f.mul(&g).unwrap().norm().unwrap(),
            f.norm().unwrap().mul(&g.norm().unwrap())
        );
        let product = f
            .pow(3)
            .unwrap()
            .mul(&g.pow(2).unwrap())
            .unwrap()
            .scale(&a)
            .unwrap();
        assert_eq!(product.gcd(&f).unwrap(), f);
        assert_eq!(
            product.square_free().unwrap(),
            vec![(g.clone(), 2), (f.clone(), 3)]
        );
        assert_eq!(f.exact_div(&g), Err(ExtensionError::InexactDivision));
        let result = factor_over_extension(&product).unwrap();
        assert_eq!(result.unit(), &a);
        assert_eq!(result.factors(), &[(g, 2), (f, 3)]);
        assert_eq!(result.reconstruct().unwrap(), product);
    }

    #[test]
    fn splits_quadratic_over_its_radical() {
        let k = sqrt(2);
        let a = k.generator();
        let input = ExtPoly::from_rationals(&k, qs(&[-2, 0, 1]));
        assert_factors(&input, &[linear(&a), linear(&a.neg())]);
    }

    #[test]
    fn splits_biquadratic_into_four_exact_linear_factors() {
        let (k, images) = merge_extensions(&[sqrt(2), sqrt(3)]).unwrap();
        let [a, b] = images.as_slice() else {
            panic!("two embeddings")
        };
        assert_eq!(a.pow(2).unwrap().as_rational(), Some(q(2)));
        assert_eq!(b.pow(2).unwrap().as_rational(), Some(q(3)));
        assert_eq!(a.add(b).unwrap(), k.generator());
        assert_eq!(
            k.minimal_polynomial().collect::<Vec<_>>(),
            qs(&[1, 0, -10, 0, 1]).collect::<Vec<_>>()
        );
        let sum = a.add(b).unwrap();
        let difference = a.sub(b).unwrap();
        assert_eq!(
            k.from_expr(&sum.add(&k.one()).unwrap().to_expr()).unwrap(),
            sum.add(&k.one()).unwrap()
        );
        let input = ExtPoly::from_rationals(&k, qs(&[1, 0, -10, 0, 1]));
        assert_factors(
            &input,
            &[
                linear(&sum),
                linear(&sum.neg()),
                linear(&difference),
                linear(&difference.neg()),
            ],
        );
    }
    #[test]
    fn relative_adjunction_lifts_coefficients_and_recovers_a_separating_scale() {
        let base = sqrt(2);
        // (y + α)^2 - 3: θ = α + β has only two conjugates, but α + 2β has four.
        let factor = ExtPoly::from_rationals(&base, qs(&[-3, 0, 1]))
            .shift(&base.generator())
            .unwrap();
        let limits = crate::FactorizationLimits::unbounded().with_max_degree(4);
        let adjoin = |scales, budget| {
            adjoin_root_with_limits(&factor, Expr::symbol("theta"), scales, budget)
        };
        assert!(matches!(
            adjoin(1, limits),
            Err(ExtensionError::ResourceLimit)
        ));
        assert!(matches!(
            adjoin(2, limits.with_max_degree(3)),
            Err(ExtensionError::ResourceLimit)
        ));
        assert!(matches!(
            adjoin(2, limits.with_max_coefficient_bits(2)),
            Err(ExtensionError::ResourceLimit)
        ));
        let step = adjoin(2, limits).unwrap();
        assert_eq!(step.scale(), &q(2));
        assert_eq!(step.field().degree(), 4);
        let a = step.previous_generator();
        let b = step.new_root();
        assert_eq!(a.pow(2).unwrap().as_rational(), Some(q(2)));
        assert_eq!(a.add(&b.add(b).unwrap()).unwrap(), step.field().generator());
        assert_eq!(step.lift(&base.generator()).unwrap(), *a);
        assert!(
            step.lift_polynomial(&factor)
                .unwrap()
                .evaluate(b)
                .unwrap()
                .is_zero()
        );
        assert_eq!(
            step.lift(&sqrt(3).zero()),
            Err(ExtensionError::FieldMismatch)
        );
    }

    #[test]
    fn quadratic_resolution_certifies_both_branches_and_respects_limits() {
        let base = sqrt(2);
        let alpha = base.generator();
        let theta = Expr::symbol("theta");
        assert!(matches!(
            resolve_quadratic_root(&linear(&alpha), theta.clone()),
            Err(ExtensionError::InvalidMinimalPolynomial)
        ));
        let split = ExtPoly::from_rationals(&base, qs(&[-2, 0, 1]));
        // Slope one identifies α − α for both conjugates.
        let limits = crate::FactorizationLimits::unbounded();
        assert!(matches!(
            resolve_quadratic_root_with_limits(&split, theta.clone(), 1, limits),
            Err(ExtensionError::ResourceLimit)
        ));
        for p in [
            split,
            linear(&alpha).pow(2).unwrap(),
            linear(&alpha)
                .mul(&linear(&base.one()))
                .unwrap()
                .scale(&alpha)
                .unwrap(),
        ] {
            let QuadraticRoot::Split(root) = resolve_quadratic_root(&p, theta.clone()).unwrap()
            else {
                panic!("expected a root in K");
            };
            assert!(p.evaluate(&root).unwrap().is_zero());
        }
        let p = ExtPoly::from_rationals(&base, qs(&[-3, 0, 1]));
        let QuadraticRoot::Adjoined(step) = resolve_quadratic_root(&p, theta.clone()).unwrap()
        else {
            panic!("expected a quadratic extension");
        };
        assert_eq!(step.field().degree(), 4);
        assert_eq!(
            step.previous_generator().pow(2).unwrap().as_rational(),
            Some(q(2))
        );
        assert_eq!(step.new_root().pow(2).unwrap().as_rational(), Some(q(3)));
        assert!(matches!(
            resolve_quadratic_root(&p, Expr::integer(1)),
            Err(ExtensionError::AmbiguousEmbedding)
        ));
        assert!(matches!(
            resolve_quadratic_root_with_limits(
                &p,
                theta.clone(),
                1,
                limits.with_max_factorization_nodes(0)
            ),
            Err(ExtensionError::ResourceLimit)
        ));
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        assert!(matches!(
            symrs_core::with_cancellation(&token, || resolve_quadratic_root(&p, theta)),
            Err(ExtensionError::Cancelled(_))
        ));
    }

    #[test]
    fn relative_adjunction_certifies_irreducibility_over_the_base() {
        let base = sqrt(2);
        let split = ExtPoly::from_rationals(&base, qs(&[-2, 0, 1]));
        let repeated = linear(&base.generator()).pow(2).unwrap();
        for factor in [split, repeated] {
            assert!(matches!(
                adjoin_root(&factor, Expr::symbol("theta")),
                Err(ExtensionError::ReducibleMinimalPolynomial)
            ));
        }
        let factor =
            ExtPoly::new(&base, vec![base.generator().neg(), base.zero(), base.one()]).unwrap();
        let step = adjoin_root(&factor, Expr::symbol("theta")).unwrap();
        assert_eq!(&step.new_root().pow(2).unwrap(), step.previous_generator());
    }

    #[test]
    fn compositum_and_trager_use_the_supplied_norm_budget() {
        let extensions = [sqrt(2), sqrt(3)];
        let limits = crate::FactorizationLimits::unbounded().with_max_degree(3);
        let input = ExtPoly::from_rationals(&extensions[0], qs(&[-3, 0, 1]));
        assert!(matches!(
            merge_extensions_with_limits(&extensions, limits),
            Err(ExtensionError::ResourceLimit)
        ));
        assert!(matches!(
            factor_over_extension_with_limits(&input, limits),
            Err(ExtensionError::ResourceLimit)
        ));
        let limits = limits.with_max_degree(4);
        assert_eq!(
            merge_extensions_with_limits(&extensions, limits)
                .unwrap()
                .0
                .degree(),
            4
        );
        assert_eq!(
            factor_over_extension_with_limits(&input, limits)
                .unwrap()
                .reconstruct()
                .unwrap(),
            input
        );
        assert!(matches!(
            merge_extensions_with_limits(&extensions, limits.with_max_factorization_nodes(0)),
            Err(ExtensionError::ResourceLimit)
        ));
    }

    #[test]
    fn primitive_merger_selects_the_real_component_for_overlapping_fields() {
        let a = sqrt(2);
        let negative = Expr::mul([Expr::integer(-1), a.generator_expr().clone()]);
        let a_negative = AlgebraicExtension::new(qs(&[-2, 0, 1]), negative).unwrap();
        let (k, images) = merge_extensions(&[a.clone(), a_negative]).unwrap();
        assert_eq!(k.degree(), 2);
        assert_eq!(images[0].neg(), images[1]);
        let b = sqrt(3);
        let (k, images) = merge_extensions(&[a.clone(), b, a]).unwrap();
        assert_eq!(k.degree(), 4);
        assert_eq!(images[0], images[2]);
    }

    #[test]
    fn splits_cubic_over_its_indexed_real_root() {
        let root = AlgebraicRoot::new(qs(&[-2, 0, 0, 1]), 0).unwrap();
        let k = AlgebraicExtension::from_root(&root);
        let a = k.generator();
        assert_eq!(a.to_expr(), root.to_expr());
        let input = ExtPoly::from_rationals(&k, qs(&[-2, 0, 0, 1]));
        let quadratic = ExtPoly::new(&k, vec![a.mul(&a).unwrap(), a.clone(), k.one()]).unwrap();
        assert_factors(&input, &[linear(&a), quadratic]);
    }

    #[test]
    fn cyclotomic_splits_only_when_the_field_contains_the_right_coefficients() {
        let k = sqrt(2);
        let a = k.generator();
        let fourth = ExtPoly::from_rationals(&k, qs(&[1, 0, 0, 0, 1]));
        let quadratic = |b| ExtPoly::new(&k, vec![k.one(), b, k.one()]).unwrap();
        assert_factors(&fourth, &[quadratic(a.clone()), quadratic(a.neg())]);
        let fifth = ExtPoly::from_rationals(&k, qs(&[1, 1, 1, 1, 1]));
        assert_factors(&fifth, std::slice::from_ref(&fifth));
        let quintic = ExtPoly::from_rationals(&k, qs(&[-3, 0, 0, 0, 0, 1]));
        assert_factors(&quintic, std::slice::from_ref(&quintic));
    }

    #[test]
    fn constants_and_zero_keep_distinct_semantics() {
        let (k, images) = merge_extensions(&[]).unwrap();
        assert!(images.is_empty());
        assert!(k.generator().is_zero());
        let c = ExtPoly::from_rationals(&k, [q(3)]);
        assert_factors(&c, &[]);
        let zero = ExtPoly::zero(&k);
        assert_eq!(
            factor_over_extension(&zero),
            Err(ExtensionError::ZeroPolynomial)
        );
        assert!(zero.norm().unwrap().coefficient(0).is_zero());
        assert_eq!(k.one().as_rational(), Some(BigRational::one()));
    }

    #[test]
    fn parallel_recovery_is_deterministic_and_reconstructs_eight_factors() {
        let k = sqrt(2);
        let factors: Vec<_> = (0..8).map(|i| linear(&k.from_rational(q(i)))).collect();
        let product = factors
            .iter()
            .try_fold(ExtPoly::one(&k), |p, factor| p.mul(factor))
            .unwrap();
        let factor_with_threads = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| factor_over_extension(&product).unwrap())
        };
        let serial = factor_with_threads(1);
        let parallel = factor_with_threads(4);
        assert_eq!(serial, parallel);
        assert_eq!(parallel.reconstruct().unwrap(), product);
        assert_eq!(parallel.factors().len(), factors.len());
        assert!(
            factors
                .into_iter()
                .all(|factor| parallel.factors().contains(&(factor, 1)))
        );
    }

    #[test]
    fn complex_embeddings_select_the_correct_conjugates_and_split() {
        let min = [1, 0, 1];
        let i = ComplexAlgebraicRoot::new(qs(&min), 0).unwrap();
        let j = ComplexAlgebraicRoot::new(qs(&min), 1).unwrap();
        let positive_i = AlgebraicExtension::from_complex_root(&i);
        let negative_i = AlgebraicExtension::from_complex_root(&j);
        assert_eq!(positive_i.generator().to_expr(), i.to_expr());
        let (k, images) = merge_extensions(&[positive_i, negative_i]).unwrap();
        assert_eq!(k.degree(), 2);
        assert_eq!(images[0].neg(), images[1]);
        let input = ExtPoly::from_rationals(&k, qs(&[1, 0, 1]));
        assert_factors(&input, &[linear(&images[0]), linear(&images[1])]);
    }
}
