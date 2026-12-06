//! Exact symbolic Fourier, Mellin, and distributional Laplace transforms.

use std::collections::HashMap;

use num_traits::{Signed, Zero};

use crate::math::{Assumptions, PredicateDecision, is_exact_nonreal_gaussian};
use crate::{Expr, ExprView, Symbol, substitute};

pub mod fourier;
pub mod laplace_ext;
mod laplace_pole_residues;
pub mod mellin;
mod root_sum;

pub use fourier::{fourier_transform, inverse_fourier_transform};
pub use laplace_ext::{inverse_laplace_transform_extended, laplace_transform_extended};
pub use mellin::{
    ConvergenceStrip, inverse_mellin_transform, inverse_mellin_transform_with_strip,
    mellin_transform, mellin_transform_with_assumptions,
};
pub use root_sum::{evaluate_root_sum, root_sum};

/// The Dirac delta on the real line. The value at zero remains distributional.
#[must_use]
pub fn dirac_delta(arg: Expr) -> Expr {
    if arg.as_rational().is_some_and(|value| !value.is_zero()) {
        return Expr::integer(0).with_conditions(arg.domain_conditions().iter().cloned());
    }
    Expr::apply("DiracDelta", [arg])
}

/// The real Heaviside step, with the symmetric convention `Heaviside(0) = 1/2`.
#[must_use]
pub fn heaviside(arg: Expr) -> Expr {
    let Some(value) = arg.as_rational() else {
        return Expr::apply("Heaviside", [arg]);
    };
    let step = if value.is_positive() {
        Expr::integer(1)
    } else if value.is_negative() {
        Expr::integer(0)
    } else {
        Expr::rational(1, 2).expect("fixed nonzero denominator")
    };
    step.with_conditions(arg.domain_conditions().iter().cloned())
}

/// Returns `(root, weight)` such that `δ(a*x+b) = weight * δ(x-root)`.
/// The affine argument is over the reals; a symbolic slope is assumed nonzero
/// and its reciprocal absolute value retains the corresponding domain restriction.
pub fn dirac_delta_support(argument: &Expr, var: &Symbol) -> Option<(Expr, Expr)> {
    let (slope, intercept) = affine(argument, var)?;
    if is_exact_nonreal_gaussian(&slope) || is_exact_nonreal_gaussian(&intercept) {
        return None;
    }
    let root = Expr::mul([
        Expr::integer(-1),
        intercept,
        Expr::pow(slope.clone(), -1).ok()?,
    ]);
    let weight = Expr::pow(abs(slope), -1).ok()?;
    Some((root, weight))
}

/// Sifts a smooth multiplier against an affine Dirac delta on the entire real line.
/// Returns `None` for a nonlinear/constant argument or an undefined substitution.
pub fn sift_dirac_delta(multiplier: &Expr, argument: &Expr, var: &Symbol) -> Option<Expr> {
    let (root, weight) = dirac_delta_support(argument, var)?;
    let value = substitute(
        multiplier,
        &HashMap::from([(Expr::symbol(var.name()), root)]),
    )
    .ok()?;
    let facts = Assumptions::new();
    if value
        .domain_conditions()
        .iter()
        .any(|guard| facts.decide_domain_condition(guard) == PredicateDecision::False)
    {
        return None;
    }
    Some(Expr::mul([weight, value]))
}

fn affine(expr: &Expr, var: &Symbol) -> Option<(Expr, Expr)> {
    if !expr.contains_symbol(var) {
        return Some((Expr::integer(0), expr.clone()));
    }
    let (slope, intercept) = match expr.view() {
        ExprView::Symbol(symbol) if symbol == var => (Expr::integer(1), Expr::integer(0)),
        ExprView::Add(terms) => {
            let (slopes, intercepts): (Vec<_>, Vec<_>) = terms
                .iter()
                .map(|term| affine(term, var))
                .collect::<Option<Vec<_>>>()?
                .into_iter()
                .unzip();
            (Expr::add(slopes), Expr::add(intercepts))
        }
        ExprView::Mul(factors) => {
            let (constant, dependent) = split_factors(factors, var);
            let [dependent] = dependent.as_slice() else {
                return None;
            };
            let (slope, intercept) = affine(dependent, var)?;
            (
                Expr::mul([constant.clone(), slope]),
                Expr::mul([constant, intercept]),
            )
        }
        _ => return None,
    };
    let intercept = intercept.with_conditions(expr.domain_conditions().iter().cloned());
    (!intercept.contains_symbol(var)).then_some((slope, intercept))
}

fn unary_arg<'a>(expr: &'a Expr, name: &str) -> Option<&'a Expr> {
    match expr.view() {
        ExprView::Function {
            function,
            args: [arg],
        } if function.name() == name => Some(arg),
        _ => None,
    }
}

fn abs(expr: Expr) -> Expr {
    match expr.as_rational() {
        Some(value) => Expr::from_normalized_rational(value.abs())
            .with_conditions(expr.domain_conditions().iter().cloned()),
        None => Expr::apply("abs", [expr]),
    }
}

fn constant_factor(expr: &Expr, var: &Symbol) -> (Expr, Expr) {
    let (constant, dependent) = split_factors(
        match expr.view() {
            ExprView::Mul(factors) => factors,
            _ => std::slice::from_ref(expr),
        },
        var,
    );
    (constant, Expr::mul(dependent))
}

fn split_factors(factors: &[Expr], var: &Symbol) -> (Expr, Vec<Expr>) {
    let (dependent, constant): (Vec<_>, Vec<_>) = factors
        .iter()
        .cloned()
        .partition(|factor| factor.contains_symbol(var));
    (Expr::mul(constant), dependent)
}

#[cfg(test)]
fn assert_formula(actual: &Expr, expected: &Expr) {
    use crate::math::elementary_simplification::{EquivalenceOutcome, decide_equivalence};

    let actual = actual.with_conditions(expected.domain_conditions().iter().cloned());
    let expected = expected.with_conditions(actual.domain_conditions().iter().cloned());
    assert!(
        actual == expected
            || decide_equivalence(&actual, &expected) == EquivalenceOutcome::Equivalent,
        "{actual} != {expected}"
    );
}
