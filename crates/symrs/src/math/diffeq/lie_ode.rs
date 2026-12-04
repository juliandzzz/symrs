//! Local ODE first integrals and order reduction by Lie point symmetries.

use std::collections::{BTreeSet, HashMap};

use thiserror::Error;

use crate::math::{DifferentiationError, ReductionCheckError, differentiate};
use crate::{
    ElementarySimplifyError, Expr, ExprError, ExprView, PolynomialError, RationalFunction,
    RationalFunctionError, SparseMatrixError, Symbol, free_symbols, simplify_elementary,
    substitute,
};

mod determining;
mod first_order;
mod second_order;

pub use first_order::{
    LieFirstIntegral, LieQuadrature, first_integral_from_symmetry, solve_first_order_lie,
};
pub use second_order::{CanonicalCoordinates, LieReduction, reduce_second_order_lie};

/// A generator `xi ∂x + eta ∂y`. The infinitesimals may contain constant parameters.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PointSymmetry {
    /// Coefficient of `∂x`.
    pub xi: Expr,
    /// Coefficient of `∂y`.
    pub eta: Expr,
}

/// Finite-dimensional spaces of candidate point generators.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LieAnsatz {
    /// Polynomial infinitesimals of total degree at most `degree` (maximum 3).
    Polynomial { degree: u8 },
    /// Two polynomial numerators of total degree at most `degree` (maximum 3)
    /// over the same fixed, nonzero polynomial. Its zeros are excluded.
    /// The denominator is supplied, not inferred.
    Rational { degree: u8, denominator: Expr },
}

/// A Lie search, certification, or chart-construction failure.
#[derive(Debug, Error)]
pub enum LieOdeError {
    #[error("ODE symbols must be distinct and chart symbols must be fresh")]
    InvalidSymbols,
    #[error("Lie symmetry search exceeded its degree or expression-size limit")]
    ResourceLimit,
    #[error("the ansatz denominator must be a nonzero polynomial")]
    InvalidAnsatzDenominator,
    #[error("a point generator must not depend on the ODE slope symbol")]
    JetDependentInfinitesimal,
    #[error("no transverse point symmetry was found in the selected ansatz")]
    NoTransverseSymmetry,
    #[error("eta - xi * omega vanishes identically")]
    TangentSymmetry,
    #[error("canonical coordinates and their inverse are needed for a nontranslation generator")]
    CoordinatesRequired,
    #[error("could not certify {0}")]
    VerificationFailed(&'static str),
    #[error(transparent)]
    PrimitiveVerification(#[from] ReductionCheckError),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    #[error(transparent)]
    Simplification(#[from] ElementarySimplifyError),
    #[error(transparent)]
    Rational(#[from] RationalFunctionError),
    #[error(transparent)]
    Matrix(#[from] SparseMatrixError),
}

/// Computes a basis for point symmetries of `y′ = omega(x,y)` in `ansatz`.
///
/// The RHS must be a rational function. Other symbols are generic constant
/// parameters. Specializing them may enlarge the kernel or invalidate a basis
/// element at one of its poles. An empty basis does not rule out symmetries
/// outside the chosen ansatz.
/// Search accepts at most two parameters and bounds the input DAG and the
/// syntactic numerator and denominator degrees before polynomial expansion.
///
/// # Errors
/// Returns an error for invalid symbols, unsupported algebra, exhausted work
/// limits, or a failed determining-equation certificate.
pub fn first_order_point_symmetries(
    omega: &Expr,
    x: &Symbol,
    y: &Symbol,
    ansatz: &LieAnsatz,
) -> Result<Vec<PointSymmetry>, LieOdeError> {
    validate_symbols(&[x, y])?;
    determining::search(omega, x, y, None, ansatz)
}

/// Computes a basis for point symmetries of `y″ = rhs(x,y,p)`, `p = y′`.
///
/// The same rational and generic-parameter contract as in
/// [`first_order_point_symmetries`] applies. Both infinitesimals depend on
/// `x,y` and parameters only, not on `p`.
///
/// # Errors
/// Returns an error for invalid symbols, unsupported algebra, exhausted work
/// limits, or a failed second-prolongation certificate.
pub fn second_order_point_symmetries(
    rhs: &Expr,
    x: &Symbol,
    y: &Symbol,
    p: &Symbol,
    ansatz: &LieAnsatz,
) -> Result<Vec<PointSymmetry>, LieOdeError> {
    validate_symbols(&[x, y, p])?;
    determining::search(rhs, x, y, Some(p), ansatz)
}

fn validate_symbols(symbols: &[&Symbol]) -> Result<(), LieOdeError> {
    if symbols.iter().copied().collect::<BTreeSet<_>>().len() != symbols.len() {
        return Err(LieOdeError::InvalidSymbols);
    }
    Ok(())
}

fn certify_equal(left: Expr, right: Expr, identity: &'static str) -> Result<Expr, LieOdeError> {
    let residual = normal_value(difference(left, right))?;
    if !residual.is_zero() {
        return Err(LieOdeError::VerificationFailed(identity));
    }
    Ok(residual)
}

fn normal_value(value: Expr) -> Result<Expr, LieOdeError> {
    match RationalFunction::simplify_expr_preserving_domain(&value) {
        Ok(expr) => Ok(expr),
        Err(RationalFunctionError::UnsupportedExpression(_)) => {
            normalize_with_atoms(simplify_elementary(&value)?)
        }
        Err(error) => Err(error.into()),
    }
}

// Treat equal non-rational subexpressions as equal formal atoms; exact
// rational cancellation then needs no assumptions about relationships
// between distinct transcendental functions or radicals.
fn normalize_with_atoms(value: Expr) -> Result<Expr, LieOdeError> {
    let unguarded = value.without_conditions();
    let mut used = free_symbols(&value);
    let mut opaque = BTreeSet::new();
    unguarded.visit_unique(|node| {
        if matches!(
            node.view(),
            ExprView::Function { .. } | ExprView::RationalPow { .. }
        ) {
            opaque.insert(node.clone());
        }
    });
    let forward: HashMap<_, _> = opaque
        .into_iter()
        .map(|node| (node, sym(&fresh_symbol(&mut used, "atom"))))
        .collect();
    let inverse = forward
        .iter()
        .map(|(value, atom)| (atom.clone(), value.clone()))
        .collect();
    let skeleton = substitute(&unguarded, &forward)?;
    let normalized = RationalFunction::simplify_expr_preserving_domain(&skeleton)?;
    Ok(substitute(&normalized, &inverse)?
        .with_conditions(value.domain_conditions().iter().cloned()))
}

fn sym(symbol: &Symbol) -> Expr {
    Expr::symbol(symbol.name())
}

fn difference(left: Expr, right: Expr) -> Expr {
    Expr::add([left, Expr::mul([Expr::integer(-1), right])])
}

fn quotient(numerator: Expr, denominator: Expr) -> Result<Expr, ExprError> {
    Ok(Expr::mul([numerator, Expr::pow(denominator, -1)?]))
}

fn derivative<'a>(
    value: &Expr,
    directions: impl IntoIterator<Item = (Expr, &'a Symbol)>,
) -> Result<Expr, DifferentiationError> {
    let terms = directions
        .into_iter()
        .map(|(coefficient, variable)| {
            differentiate(value, variable).map(|partial| Expr::mul([coefficient, partial]))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Expr::add(terms))
}

fn replace<const N: usize>(
    value: &Expr,
    variables: [&Symbol; N],
    expressions: [&Expr; N],
) -> Result<Expr, ExprError> {
    let replacements = variables
        .into_iter()
        .zip(expressions)
        .map(|(variable, expression)| (sym(variable), expression.clone()))
        .collect();
    substitute(value, &replacements)
}

fn fresh_symbol(used: &mut BTreeSet<Symbol>, stem: &str) -> Symbol {
    for index in 0.. {
        let symbol = Symbol::new(format!("__lie_{stem}{index}"));
        if used.insert(symbol.clone()) {
            return symbol;
        }
    }
    unreachable!("an expression contains finitely many symbols")
}

#[cfg(test)]
mod tests;
