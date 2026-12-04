//! Exact finite-dimensional convex analysis over real expressions.

mod calculus;
mod conjugate;
pub mod dcp;
mod elementary;
mod norms;
mod polynomial;
pub mod pontryagin;

#[cfg(test)]
mod tests;

pub use calculus::{
    ProximalPoint, Subdifferential, infimal_convolution, perspective, proximal, subdifferential,
};
pub use conjugate::fenchel_conjugate;
pub use polynomial::{hessian_is_psd, is_strongly_convex};

use std::collections::{BTreeSet, HashMap};

use num_rational::BigRational;
use symrs_core::traversal::substitute_symbols;
use symrs_core::{DomainCondition, Expr, ExprError, ExprView, Symbol};
use thiserror::Error;

use super::real_geometry::{CadLimits, GeometryError, formula::RealFormula};
use crate::math::analysis::calculus::DifferentiationError;
use crate::math::vector_calculus::VectorCalculusError;
use crate::math::{SymbolicMatrixError, SymbolicMatrixLimits};

/// Supported exact representations of a convex function on real coordinates.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ConvexFunction<'a> {
    /// An expression with no free parameters besides the declared coordinates.
    Expression(&'a Expr),
    /// The indicator of a closed nonempty axis-aligned box.
    BoxIndicator {
        lower: &'a [BigRational],
        upper: &'a [BigRational],
    },
    /// The indicator of the closed unit probability simplex.
    SimplexIndicator,
    /// An unweighted norm.
    Norm(Norm),
    /// The indicator of the closed unit ball of a norm.
    UnitBallIndicator(Norm),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Norm {
    L1,
    L2,
    LInf,
}

/// An exact extended-real function, represented by finite branches or a graph.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ConvexValue {
    /// Each expression applies on its guard; no branch means +∞.
    Explicit(Vec<ConvexBranch>),
    /// The supplied formula relates free argument symbols to the finite value.
    Graph {
        value: Symbol,
        formula: RealFormula,
        otherwise: ExtendedInfinity,
    },
}

/// Value outside the finite graph.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExtendedInfinity {
    Positive,
    Negative,
}

/// An exact value on a semialgebraic region.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ConvexBranch {
    pub guard: RealFormula,
    pub value: Expr,
}

/// Bounds on exact convex analysis. Nested algorithms retain their own budgets.
#[derive(Clone, Copy, Debug)]
pub struct ConvexLimits {
    max_dimension: usize,
    max_nodes: usize,
    max_degree: usize,
    max_bits: u64,
    max_branches: usize,
    cad: CadLimits,
    matrix: SymbolicMatrixLimits,
}

impl Default for ConvexLimits {
    fn default() -> Self {
        Self {
            max_dimension: 8,
            max_nodes: 1024,
            max_degree: 12,
            max_bits: 4096,
            max_branches: 256,
            cad: CadLimits::default(),
            matrix: SymbolicMatrixLimits::default(),
        }
    }
}

impl ConvexLimits {
    #[must_use]
    pub const fn with_max_dimension(mut self, maximum: usize) -> Self {
        self.max_dimension = maximum;
        self
    }
    #[must_use]
    pub const fn with_max_nodes(mut self, maximum: usize) -> Self {
        self.max_nodes = maximum;
        self
    }
    #[must_use]
    pub const fn with_max_degree(mut self, maximum: usize) -> Self {
        self.max_degree = maximum;
        self
    }
    #[must_use]
    pub const fn with_max_bits(mut self, maximum: u64) -> Self {
        self.max_bits = maximum;
        self
    }
    #[must_use]
    pub const fn with_max_branches(mut self, maximum: usize) -> Self {
        self.max_branches = maximum;
        self
    }
    #[must_use]
    pub const fn with_cad_limits(mut self, limits: CadLimits) -> Self {
        self.cad = limits;
        self
    }
    #[must_use]
    pub const fn with_matrix_limits(mut self, limits: SymbolicMatrixLimits) -> Self {
        self.matrix = limits;
        self
    }
}

#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum ConvexError {
    #[error("coordinate dimensions do not match or are empty")]
    Dimension,
    #[error("coordinate symbol {0} is repeated")]
    RepeatedSymbol(Symbol),
    #[error("undeclared expression symbol {0}")]
    UndeclaredSymbol(Symbol),
    #[error("a rational input is not normalized with a positive denominator")]
    InvalidRational,
    #[error("a box lower bound exceeds its upper bound")]
    InvalidBox,
    #[error("the scale or strong convexity modulus must be positive")]
    NonPositiveParameter,
    #[error("the expression is not convex on its real domain")]
    NonConvex,
    #[error("the operation does not support this expression or its domain")]
    UnsupportedExpression,
    #[error("convex analysis exceeded its {0} limit")]
    ResourceLimit(ConvexResource),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    #[error(transparent)]
    VectorCalculus(#[from] VectorCalculusError),
    #[error(transparent)]
    Geometry(#[from] GeometryError),
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
}

#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum ConvexResource {
    #[error("dimension")]
    Dimension,
    #[error("expression nodes")]
    Nodes,
    #[error("polynomial degree")]
    Degree,
    #[error("coefficient bits")]
    Bits,
    #[error("explicit branches")]
    Branches,
}

impl ConvexLimits {
    fn coordinates(
        self,
        dimension: usize,
        symbols: impl IntoIterator<Item = Symbol>,
    ) -> Result<(), ConvexError> {
        if dimension == 0 {
            return Err(ConvexError::Dimension);
        }
        if dimension > self.max_dimension {
            return Err(ConvexError::ResourceLimit(ConvexResource::Dimension));
        }
        let mut seen = BTreeSet::new();
        for symbol in symbols {
            if !seen.insert(symbol.clone()) {
                return Err(ConvexError::RepeatedSymbol(symbol));
            }
        }
        Ok(())
    }

    fn function(
        self,
        function: ConvexFunction<'_>,
        variables: &[Symbol],
    ) -> Result<(), ConvexError> {
        match function {
            ConvexFunction::Expression(expression) => self.expression(expression, variables),
            ConvexFunction::BoxIndicator { lower, upper } => {
                if lower.len() != variables.len() || upper.len() != variables.len() {
                    return Err(ConvexError::Dimension);
                }
                for (a, b) in lower.iter().zip(upper) {
                    self.rational(a)?;
                    self.rational(b)?;
                    if a > b {
                        return Err(ConvexError::InvalidBox);
                    }
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn expression(self, expression: &Expr, variables: &[Symbol]) -> Result<(), ConvexError> {
        let limit = || ConvexError::ResourceLimit(ConvexResource::Nodes);
        let mut pending = vec![expression];
        let mut remaining = self.max_nodes;
        while let Some(node) = pending.pop() {
            remaining = remaining.checked_sub(1).ok_or_else(limit)?;
            if node.children().len() > remaining.saturating_sub(pending.len()) {
                return Err(limit());
            }
            pending.extend(node.children());
            for guard in node.domain_conditions() {
                remaining = remaining.checked_sub(1).ok_or_else(limit)?;
                let operands = match guard {
                    DomainCondition::NonZero(operand) => std::slice::from_ref(operand),
                    DomainCondition::Predicate { args, .. } => args,
                };
                if operands.len() > remaining.saturating_sub(pending.len()) {
                    return Err(limit());
                }
                pending.extend(operands);
            }
            match node.view() {
                ExprView::Rational(r) | ExprView::RationalPow { exponent: r, .. } => {
                    self.rational(r)?
                }
                ExprView::Pow { exponent, .. } if exponent.bits() > self.max_bits => {
                    return Err(ConvexError::ResourceLimit(ConvexResource::Bits));
                }
                ExprView::Symbol(symbol) if !variables.contains(symbol) => {
                    return Err(ConvexError::UndeclaredSymbol(symbol.clone()));
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn rational(self, rational: &BigRational) -> Result<(), ConvexError> {
        if rational.denom().sign() != num_bigint::Sign::Plus {
            return Err(ConvexError::InvalidRational);
        }
        if rational.numer().bits().max(rational.denom().bits()) > self.max_bits {
            return Err(ConvexError::ResourceLimit(ConvexResource::Bits));
        }
        let reduced = rational.reduced();
        if reduced.numer() != rational.numer() || reduced.denom() != rational.denom() {
            return Err(ConvexError::InvalidRational);
        }
        Ok(())
    }
}

fn replace(expression: &Expr, variables: &[Symbol], values: &[Expr]) -> Result<Expr, ExprError> {
    let map: HashMap<_, _> = variables
        .iter()
        .cloned()
        .zip(values.iter().cloned())
        .collect();
    substitute_symbols(expression, &map, |head, args| Ok(Expr::apply(head, args)))
}

fn symbols(variables: &[Symbol]) -> Vec<Expr> {
    variables
        .iter()
        .map(|symbol| Expr::symbol(symbol.clone()))
        .collect()
}

fn fresh(occupied: impl IntoIterator<Item = Symbol>, count: usize) -> Vec<Symbol> {
    let occupied = occupied.into_iter().collect::<BTreeSet<_>>();
    (0..)
        .map(|i| Symbol::new(format!("__convex_{i}")))
        .filter(|symbol| !occupied.contains(symbol))
        .take(count)
        .collect()
}

fn dot(left: &[Expr], right: &[Expr]) -> Expr {
    Expr::add(
        left.iter()
            .zip(right)
            .map(|(a, b)| Expr::mul([a.clone(), b.clone()])),
    )
}

fn subtract(left: Expr, right: Expr) -> Expr {
    Expr::add([left, Expr::mul([Expr::integer(-1), right])])
}

fn square(value: Expr) -> Expr {
    Expr::pow(value, 2).expect("square is defined for every real base")
}

fn sqrt(value: Expr) -> Expr {
    Expr::pow_rational(value, BigRational::new(1.into(), 2.into()))
        .expect("square root argument is nonnegative")
}

fn everywhere(value: Expr) -> ConvexValue {
    ConvexValue::Explicit(vec![ConvexBranch {
        guard: RealFormula::True,
        value,
    }])
}
