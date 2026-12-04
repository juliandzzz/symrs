//! Symbolic 1D Sturm-Liouville BVP Green's functions and constant-coefficient PDE fundamental solutions.

#![allow(clippy::mutable_key_type)] // Expr substitution keys have only a derived hash cache.

use std::collections::BTreeSet;
use std::collections::HashMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;
use thiserror::Error;

use crate::math::reasoning::elementary_simplification::{
    ElementarySimplifyError, simplify_elementary,
};
use crate::{
    AssumptionError, Assumptions, BesselError, DifferentiationError, Expr, ExprError, ExprView,
    GammaError, Predicate, Symbol, free_symbols, substitute,
};
use symrs_algebra::rational::rational_function::{RationalFunction, RationalFunctionError};

mod duhamel;
mod elliptic;
mod fundamental;
mod residual;
mod sturm_liouville;

pub use duhamel::DuhamelConvolution;
pub use fundamental::{
    ClassicalRegion, DistributionSupport, FundamentalSolution, PdeOperator, SpacetimeCoordinates,
    fundamental_solution,
};
pub use sturm_liouville::{
    BoundaryCondition, GreenKernel, SturmLiouvilleProblem, sturm_liouville_green,
};

/// Bounds on expression size and supported spatial dimension. Unset bounds use package defaults.
#[derive(Default, Clone, Copy, Debug)]
pub struct GreenLimits {
    max_nodes: Option<usize>,
    max_dimension: Option<u32>,
}

impl GreenLimits {
    /// Bounds the total expression nodes in each input or symbolic phase (default 4096).
    #[must_use]
    pub const fn with_max_nodes(mut self, max_nodes: usize) -> Self {
        self.max_nodes = Some(max_nodes);
        self
    }

    /// Bounds the spatial dimension (default 256), in addition to operator-specific bounds.
    #[must_use]
    pub const fn with_max_dimension(mut self, max_dimension: u32) -> Self {
        self.max_dimension = Some(max_dimension);
        self
    }

    fn validate(self) -> Result<(), GreenError> {
        if self.max_nodes == Some(0) || self.max_dimension == Some(0) {
            return Err(GreenError::InvalidLimits);
        }
        Ok(())
    }

    fn dimension(self, dimension: u32) -> Result<(), GreenError> {
        (dimension <= self.max_dimension.unwrap_or(256))
            .then_some(())
            .ok_or(GreenError::ResourceLimit("spatial dimension"))
    }

    fn expressions<'a>(self, values: impl IntoIterator<Item = &'a Expr>) -> Result<(), GreenError> {
        let mut budget = self.max_nodes.unwrap_or(4096);
        for value in values {
            budget = budget
                .checked_sub(value.node_count())
                .ok_or(GreenError::ResourceLimit("expression nodes"))?;
        }
        Ok(())
    }
}

/// Failure to construct a kernel or carry out its symbolic verification.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum GreenError {
    #[error("Green kernel limits must be positive")]
    InvalidLimits,
    #[error("Green kernel resource limit exceeded: {0}")]
    ResourceLimit(&'static str),
    #[error("unsupported spatial dimension {0} for this operator")]
    InvalidDimension(u32),
    #[error("invalid or non-distinct coordinates")]
    InvalidCoordinates,
    #[error("invalid {0}")]
    InvalidParameter(&'static str),
    #[error("singular boundary problem: {0}")]
    Singular(&'static str),
    #[error("resonant boundary problem: the boundary determinant vanishes")]
    Resonant,
    #[error("symbolic verification failed: {0}")]
    VerificationFailed(&'static str),
    #[error("symbolic verification is undecidable in the supported fragment: {0}")]
    Undecidable(&'static str),
    #[error("Duhamel convolution requires a retarded fundamental solution")]
    NotRetarded,
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    #[error(transparent)]
    Simplification(#[from] ElementarySimplifyError),
    #[error(transparent)]
    RationalFunction(#[from] RationalFunctionError),
    #[error(transparent)]
    Assumption(#[from] AssumptionError),
    #[error(transparent)]
    Bessel(#[from] BesselError),
    #[error(transparent)]
    Gamma(#[from] GammaError),
}

fn validate_assumptions(
    assumptions: &Assumptions,
    coordinates: &[&Symbol],
    limits: GreenLimits,
) -> Result<(), GreenError> {
    let values = || {
        assumptions
            .facts()
            .flat_map(|(predicate, _)| predicate.operands())
    };
    limits.expressions(values())?;
    if values().any(|arg| coordinates.iter().any(|symbol| arg.contains_symbol(symbol))) {
        return Err(GreenError::InvalidCoordinates);
    }
    Ok(())
}

fn sym(symbol: &Symbol) -> Expr {
    Expr::symbol(symbol.name())
}

fn neg(value: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), value])
}

fn difference(left: Expr, right: Expr) -> Expr {
    Expr::add([left, neg(right)])
}

fn quotient(numerator: Expr, denominator: Expr) -> Result<Expr, GreenError> {
    Ok(Expr::mul([numerator, Expr::pow(denominator, -1)?]))
}

fn at(value: &Expr, coordinate: &Symbol, point: &Expr) -> Result<Expr, GreenError> {
    Ok(substitute(
        value,
        &HashMap::from([(sym(coordinate), point.clone())]),
    )?)
}

fn zero_decision(value: &Expr, assumptions: &Assumptions) -> crate::math::PredicateDecision {
    assumptions.decide(&Predicate::equal(value.clone(), Expr::integer(0)))
}

fn normalized(value: &Expr, limits: GreenLimits) -> Result<Expr, GreenError> {
    limits.expressions([value])?;
    let elementary = simplify_elementary(value)?;
    if elementary.as_rational().is_some() {
        return Ok(elementary);
    }
    let mut skeleton = RationalSkeleton {
        occupied: free_symbols(&elementary),
        values: HashMap::new(),
        memo: HashMap::new(),
    };
    let algebraic = skeleton.encode(&elementary.without_conditions())?;
    limits.expressions([&algebraic])?;
    let rational = RationalFunction::from_expr_algebraic(&algebraic)?.to_expr()?;
    let inverse = skeleton
        .values
        .into_iter()
        .map(|(value, atom)| (atom, value))
        .collect();
    let restored = substitute(&rational, &inverse)?
        .with_conditions(elementary.domain_conditions().iter().cloned());
    limits.expressions([&restored])?;
    Ok(restored)
}

// Rational identities may treat equal function calls and fractional parts of powers as atoms.
// Every original guard is restored, in particular the real branch and nonzero base restrictions.
struct RationalSkeleton {
    occupied: BTreeSet<Symbol>,
    values: HashMap<Expr, Expr>,
    memo: HashMap<Expr, Expr>,
}

impl RationalSkeleton {
    fn encode(&mut self, value: &Expr) -> Result<Expr, GreenError> {
        if let Some(encoded) = self.memo.get(value) {
            return Ok(encoded.clone());
        }
        let encoded = match value.view() {
            ExprView::Rational(_) | ExprView::Symbol(_) => value.clone(),
            ExprView::Function { .. } => self.atom(value.clone()),
            ExprView::Add(terms) => Expr::add(self.encode_all(terms)?),
            ExprView::Mul(factors) => Expr::mul(self.encode_all(factors)?),
            ExprView::Pow { base, exponent } => self.integer_power(base, exponent)?,
            ExprView::RationalPow { base, exponent } => self.rational_power(base, exponent)?,
        };
        self.memo.insert(value.clone(), encoded.clone());
        Ok(encoded)
    }

    fn integer_power(&mut self, base: &Expr, exponent: &BigInt) -> Result<Expr, GreenError> {
        if exponent.is_zero() {
            return Ok(Expr::integer(1));
        }
        // Integer powers distribute over products and over already-defined real radicals.
        // For a reciprocal, the original guards imply every factor is nonzero.
        match base.view() {
            ExprView::Mul(factors) => Ok(Expr::mul(
                factors
                    .iter()
                    .map(|factor| self.integer_power(factor, exponent))
                    .collect::<Result<Vec<_>, _>>()?,
            )),
            ExprView::Pow {
                base,
                exponent: inner,
            } => self.integer_power(base, &(inner * exponent)),
            ExprView::RationalPow {
                base,
                exponent: inner,
            } => self.rational_power(base, &(inner * exponent)),
            _ => Ok(Expr::pow(self.encode(base)?, exponent.clone())?),
        }
    }

    fn rational_power(&mut self, base: &Expr, exponent: &BigRational) -> Result<Expr, GreenError> {
        if exponent.is_integer() {
            return self.integer_power(base, &exponent.to_integer());
        }
        let integral = exponent.floor().to_integer();
        let fractional = Expr::pow_rational(
            base.clone(),
            exponent - BigRational::from_integer(integral.clone()),
        )?;
        let fraction = if fractional.as_rational().is_some() {
            fractional
        } else {
            self.atom(fractional.without_conditions())
        };
        Ok(Expr::mul([self.integer_power(base, &integral)?, fraction]))
    }

    fn encode_all(&mut self, values: &[Expr]) -> Result<Vec<Expr>, GreenError> {
        values.iter().map(|value| self.encode(value)).collect()
    }

    fn atom(&mut self, value: Expr) -> Expr {
        self.values
            .entry(value)
            .or_insert_with(|| {
                let name = (self.occupied.len()..)
                    .map(|id| Symbol::new(format!("__green_atom_{id}")))
                    .find(|name| self.occupied.insert(name.clone()))
                    .expect("unbounded fresh names");
                sym(&name)
            })
            .clone()
    }
}

#[cfg(test)]
mod tests;
