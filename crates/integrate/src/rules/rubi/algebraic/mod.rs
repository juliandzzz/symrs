//! Curated static rules for RUBI chapter 1 algebraic integrands.
//!
//! Upstream anchors (MIT RUBI, `Rubi/IntegrationRules/1 Algebraic functions`):
//! `1.1.1.2 (a+b x)^m (c+d x)^n`, `1.1.1.5 P(x) (a+b x)^m (c+d x)^n`,
//! `1.1.2.3 (a+b x^2)^p (c+d x^2)^q`, `1.2.1.4 (a+b x+c x^2)^p (d+e x+f x^2)^q`,
//! `1.2.2.1 (a+b x^2+c x^4)^p`, and `1.2.2.3 (d+e x^2)^q (a+b x^2+c x^4)^p`.
//!
//! These descriptors deliberately sit below the established specific families in
//! priority, so a more local rule keeps precedence whenever it already applies.
//! `support` holds shared parsing and polynomial arithmetic; the remaining files
//! own one integrand family each and expose one descriptor per guarded reduction.

mod affine;
mod expansion;
mod quadratic;
mod quartic;
mod support;
mod trinomial;

use crate::CompiledRule;

pub(super) const RULES: &[CompiledRule] = &[
    affine::AFFINE_PAIR_RECIPROCAL_RADICAL,
    affine::AFFINE_PAIR_SUM_MINUS_TWO,
    affine::AFFINE_PAIR_PROPORTIONAL,
    affine::AFFINE_PAIR_RECIPROCAL_EVEN,
    affine::AFFINE_PAIR_HALF_INTEGER_SUBSTITUTION,
    expansion::INTEGER_POWER_EXPANSION,
    affine::AFFINE_PAIR_DEGREE_REDUCTION,
    affine::POLYNOMIAL_AFFINE_SHIFT,
    quadratic::ODD_POLYNOMIAL_QUADRATIC_BINOMIAL,
    quadratic::QUADRATIC_BINOMIAL_PAIR_PROPORTIONAL,
    quadratic::QUADRATIC_BINOMIAL_PAIR_RECIPROCAL_EVEN,
    quadratic::QUADRATIC_PAIR_NEGATIVE_SUM_REDUCTION,
    quadratic::QUADRATIC_PAIR_NEGATIVE_SUM_CLOSED,
    quadratic::QUADRATIC_BINOMIAL_PAIR_DEGREE_REDUCTION,
    trinomial::QUADRATIC_TRINOMIAL_PAIR_PROPORTIONAL,
    trinomial::QUADRATIC_TRINOMIAL_PERFECT_SQUARE_PAIR,
    trinomial::QUADRATIC_TRINOMIAL_PAIR_DEGREE_REDUCTION,
    quartic::QUARTIC_TRINOMIAL_PAIR_PROPORTIONAL,
    quartic::QUARTIC_PERFECT_SQUARE_PAIR,
    quartic::QUARTIC_FACTOR_PAIR,
    quartic::QUARTIC_DERIVATIVE_SUBSTITUTION,
];
