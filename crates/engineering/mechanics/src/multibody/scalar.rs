//! Shared limits, exact scalar certification, and total time differentiation.

#![allow(clippy::mutable_key_type)] // Expr equality and hashing ignore its derived caches.

use std::collections::{BTreeSet, HashMap};

use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};
use symrs::{
    DifferentiationError, Expr, ExprError, ExprView, Symbol, SymbolicMatrixError,
    TrigIdentityError, TrigIdentityGoal, TrigIdentityLimits, differentiate, free_symbols,
    simplify_full, substitute, trig_identity_with_limits,
};
use thiserror::Error;

/// Bounds the size of mechanics problems and the work of exact identity checks.
#[derive(Clone, Copy, Debug)]
pub struct MechanicsLimits {
    dimension: usize,
    expression_nodes: usize,
    identity_steps: usize,
}

#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum MechanicsError {
    #[error("{context}: expected {expected} entries, got {actual}")]
    Dimension {
        context: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("mechanics dimension exceeds {0}")]
    DimensionLimit(usize),
    #[error("expression exceeds {0} nodes")]
    ExpressionLimit(usize),
    #[error("identity expansion exceeded {0} steps")]
    IdentityLimit(usize),
    #[error("repeated coordinate, momentum, speed, or time symbol: {0:?}")]
    DuplicateSymbol(Symbol),
    #[error("input depends on a forbidden phase symbol: {0:?}")]
    ForbiddenSymbol(Symbol),
    #[error("could not prove {0}")]
    Unverified(&'static str),
    #[error("mechanical model is not quadratic-affine in velocities")]
    NonQuadraticVelocity,
    #[error("inverse kinematics target is outside the reachable region")]
    Unreachable,
    #[error("singular inverse-kinematics branch")]
    SingularIk,
    #[error("expected strictly positive link lengths")]
    InvalidLength,
    #[error(transparent)]
    Differentiate(#[from] DifferentiationError),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
    #[error(transparent)]
    Trigonometry(#[from] TrigIdentityError),
    #[error(transparent)]
    Clifford(#[from] symrs::clifford::CliffordError),
}

impl MechanicsLimits {
    pub const fn new(dimension: usize, expression_nodes: usize, identity_steps: usize) -> Self {
        Self {
            dimension,
            expression_nodes,
            identity_steps,
        }
    }

    pub(super) fn check_dimension(self, dimension: usize) -> Result<(), MechanicsError> {
        if dimension > self.dimension {
            return Err(MechanicsError::DimensionLimit(self.dimension));
        }
        Ok(())
    }

    pub(super) fn check<'a>(
        self,
        expressions: impl IntoIterator<Item = &'a Expr>,
    ) -> Result<(), MechanicsError> {
        for expr in expressions {
            if expr.node_count() > self.expression_nodes {
                return Err(MechanicsError::ExpressionLimit(self.expression_nodes));
            }
        }
        Ok(())
    }
}

impl Default for MechanicsLimits {
    fn default() -> Self {
        Self::new(32, 4_096, 32_768)
    }
}

pub(super) fn check_len(
    context: &'static str,
    expected: usize,
    actual: usize,
) -> Result<(), MechanicsError> {
    if expected != actual {
        return Err(MechanicsError::Dimension {
            context,
            expected,
            actual,
        });
    }
    Ok(())
}

pub(super) fn distinct<'a>(
    symbols: impl IntoIterator<Item = &'a Symbol>,
) -> Result<(), MechanicsError> {
    let mut seen = BTreeSet::new();
    for symbol in symbols {
        if !seen.insert(symbol) {
            return Err(MechanicsError::DuplicateSymbol(symbol.clone()));
        }
    }
    Ok(())
}

pub(super) fn independent(expr: &Expr, symbols: &BTreeSet<Symbol>) -> Result<(), MechanicsError> {
    if let Some(symbol) = free_symbols(expr).intersection(symbols).next() {
        return Err(MechanicsError::ForbiddenSymbol(symbol.clone()));
    }
    Ok(())
}

pub(super) fn value(symbol: &Symbol) -> Expr {
    Expr::symbol(symbol.name())
}
pub(super) fn neg(expr: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), expr])
}
pub(super) fn sub(left: Expr, right: Expr) -> Expr {
    Expr::add([left, neg(right)])
}
pub(super) fn square(expr: &Expr) -> Expr {
    Expr::mul([expr.clone(), expr.clone()])
}
pub(super) fn half(expr: Expr) -> Expr {
    Expr::mul([
        Expr::rational(1, 2).expect("fixed nonzero denominator"),
        expr,
    ])
}
pub(super) fn zero(expr: &Expr) -> bool {
    expr.as_rational().is_some_and(Zero::is_zero)
}

pub(super) fn total_derivative<'a>(
    expr: &Expr,
    time: &Symbol,
    flow: impl IntoIterator<Item = (&'a Symbol, &'a Expr)>,
    limits: MechanicsLimits,
) -> Result<Expr, MechanicsError> {
    limits.check([expr])?;
    let used = free_symbols(expr);
    let mut terms = vec![differentiate(expr, time)?];
    for (symbol, rate) in flow {
        if used.contains(symbol) {
            terms.push(Expr::mul([differentiate(expr, symbol)?, rate.clone()]));
        }
    }
    let derivative = Expr::add(terms);
    limits.check([&derivative])?;
    Ok(derivative)
}

/// Certifies equality of values on the expressions' joint domain.
pub(super) fn prove_zero(expr: &Expr, limits: MechanicsLimits) -> Result<bool, MechanicsError> {
    limits.check([expr])?;
    if zero(expr) {
        return Ok(true);
    }
    let mut expansion = Expansion {
        left: limits.identity_steps,
        limits,
        cache: HashMap::new(),
    };
    if zero(&expansion.expand(expr)?) {
        return Ok(true);
    }
    let trig = TrigIdentityLimits {
        max_expression_nodes: limits.expression_nodes,
        max_rewrites: limits.identity_steps,
    };
    let doubled =
        trig_identity_with_limits(expr, TrigIdentityGoal::DoubleAngleExpansion, trig)?.expression;
    let angles =
        trig_identity_with_limits(&doubled, TrigIdentityGoal::AdditionExpansion, trig)?.expression;
    let expanded = expansion.expand(&angles)?;
    let reduced = symrs::rewrite_bottom_up(&expanded, &SineSquares)?;
    let normal = expansion.expand(&reduced)?;
    Ok(zero(&normal) || zero(&simplify_full(&normal, None)))
}

pub(super) fn replace_symbols(
    expr: &Expr,
    pairs: impl IntoIterator<Item = (Symbol, Expr)>,
) -> Result<Expr, MechanicsError> {
    let replacements = pairs
        .into_iter()
        .map(|(symbol, replacement)| (value(&symbol), replacement))
        .collect();
    Ok(substitute(expr, &replacements)?)
}

// One oriented relation for each angle; expansion then collects the resulting monomials.
struct SineSquares;

impl symrs::RewriteRule for SineSquares {
    fn apply(&self, expression: &Expr) -> Option<Expr> {
        replace_sine_square(expression)
    }
}
fn replace_sine_square(expr: &Expr) -> Option<Expr> {
    let ExprView::Pow { base, exponent } = expr.view() else {
        return None;
    };
    let exponent = exponent.to_u32()?;
    let ExprView::Function {
        function,
        args: [angle],
    } = base.view()
    else {
        return None;
    };
    if function.name() != "sin" || exponent < 2 {
        return None;
    }
    let cosine = Expr::apply("cos", [angle.clone()]);
    let power = Expr::pow(sub(Expr::integer(1), square(&cosine)), exponent / 2).ok()?;
    Some(if exponent % 2 == 0 {
        power
    } else {
        Expr::mul([base.clone(), power])
    })
}

struct Expansion {
    left: usize,
    limits: MechanicsLimits,
    cache: HashMap<Expr, Expr>,
}

impl Expansion {
    fn expand(&mut self, expr: &Expr) -> Result<Expr, MechanicsError> {
        if let Some(expanded) = self.cache.get(expr) {
            return Ok(expanded.clone());
        }
        self.charge(1)?;
        let expanded = match expr.view() {
            ExprView::Add(terms) => Expr::add(
                terms
                    .iter()
                    .map(|term| self.expand(term))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            ExprView::Mul(factors) => {
                let mut product = Expr::integer(1);
                for factor in factors {
                    let factor = self.expand(factor)?;
                    product = self.product(&product, &factor)?;
                }
                product
            }
            ExprView::Pow { base, exponent } => {
                let base = self.expand(base)?;
                match base.view() {
                    ExprView::Add(_) if exponent.to_u32().is_some() => {
                        let power = exponent.to_u32().expect("positive integer checked");
                        self.power(base, power)?
                    }
                    ExprView::Mul(factors) if exponent.to_u32().is_some() => Expr::mul(
                        factors
                            .iter()
                            .map(|factor| Expr::pow(factor.clone(), exponent.clone()))
                            .collect::<Result<Vec<_>, _>>()?,
                    ),
                    _ => Expr::pow(base, exponent.clone())?,
                }
            }
            _ => expr.clone(),
        }
        .with_conditions(expr.domain_conditions().iter().cloned());
        self.limits.check([&expanded])?;
        self.cache.insert(expr.clone(), expanded.clone());
        Ok(expanded)
    }

    fn product(&mut self, left: &Expr, right: &Expr) -> Result<Expr, MechanicsError> {
        let terms = |expr: &Expr| match expr.view() {
            ExprView::Add(terms) => terms.len(),
            _ => 1,
        };
        let ll = match left.view() {
            ExprView::Add(terms) => terms,
            _ => std::slice::from_ref(left),
        };
        let rr = match right.view() {
            ExprView::Add(terms) => terms,
            _ => std::slice::from_ref(right),
        };
        self.charge(terms(left).saturating_mul(terms(right)))?;
        let product = Expr::add(
            ll.iter()
                .flat_map(|l| rr.iter().map(move |r| Expr::mul([l.clone(), r.clone()]))),
        );
        let product = product.with_conditions(
            left.domain_conditions()
                .iter()
                .chain(right.domain_conditions())
                .cloned(),
        );
        self.limits.check([&product])?;
        Ok(product)
    }

    fn power(&mut self, mut base: Expr, mut exponent: u32) -> Result<Expr, MechanicsError> {
        let mut result = Expr::integer(1);
        while exponent != 0 {
            if exponent & 1 != 0 {
                result = self.product(&result, &base)?;
            }
            exponent >>= 1;
            if exponent != 0 {
                base = self.product(&base, &base)?;
            }
        }
        Ok(result)
    }

    fn charge(&mut self, count: usize) -> Result<(), MechanicsError> {
        self.left = self
            .left
            .checked_sub(count)
            .ok_or(MechanicsError::IdentityLimit(self.limits.identity_steps))?;
        Ok(())
    }
}

pub(super) fn sqrt(expr: Expr) -> Result<Expr, MechanicsError> {
    Ok(Expr::pow_rational(
        expr,
        BigRational::new(1.into(), 2.into()),
    )?)
}
