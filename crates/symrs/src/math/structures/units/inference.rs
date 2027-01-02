//! Dimensional constraints are affine equations over the free rational vector space.
//! A sparse, triangular substitution reduces constraints as each one is encountered;
//! a missing pivot stays a free type parameter rather than silently becoming zero.

use std::collections::{BTreeMap, BTreeSet};

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_core::{Expr, ExprView, TryFold, check_cancelled};
use thiserror::Error;

use super::dimension::{Powers, accumulate};
use super::{AnalysisError, Dimension};

/// Symbol and field-result dimensions. An absent name is a fresh dimension
/// variable shared across all occurrences of that name in the analysis.
#[derive(Clone, Debug, Default)]
pub struct DimensionEnv {
    bindings: BTreeMap<String, Binding>,
}

#[derive(Clone, Debug)]
enum Binding {
    Known(Dimension),
    Parameter(String),
}

impl DimensionEnv {
    pub fn new() -> Self {
        Self::default()
    }

    /// Bind a symbol or a scalar field head to a known dimension.
    pub fn insert(&mut self, name: impl Into<String>, dimension: Dimension) {
        self.bindings.insert(name.into(), Binding::Known(dimension));
    }

    /// Names bound to the same parameter must have equal dimensions.
    pub fn insert_unknown(&mut self, name: impl Into<String>, parameter: impl Into<String>) {
        self.bindings
            .insert(name.into(), Binding::Parameter(parameter.into()));
    }

    pub fn get(&self, name: &str) -> Option<Dimension> {
        match self.bindings.get(name)? {
            Binding::Known(dimension) => Some(*dimension),
            Binding::Parameter(_) => None,
        }
    }

    pub(super) fn contains(&self, name: &str) -> bool {
        self.bindings.contains_key(name)
    }
}

/// The constant dimension multiplied by each remaining type parameter to its power.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DimensionFormula {
    pub constant: Dimension,
    pub parameters: BTreeMap<String, BigRational>,
}

impl DimensionFormula {
    /// Requires a unique dimension rather than choosing arbitrary free parameters.
    pub fn resolved(&self) -> Option<Dimension> {
        self.parameters.is_empty().then_some(self.constant)
    }
}

/// Most general dimension of an expression and substitutions for unknowns.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DimensionInference {
    pub dimension: DimensionFormula,
    pub inferred: BTreeMap<String, DimensionFormula>,
}

impl DimensionInference {
    pub fn resolved(&self) -> Result<Dimension, AnalysisError> {
        self.dimension
            .resolved()
            .ok_or(AnalysisError::Underdetermined)
    }
}

/// First contradiction after applying previously inferred substitutions.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[error("dimension mismatch at {expression}: expected {expected:?}, found {actual:?}")]
pub struct DimensionMismatch {
    pub expression: Expr,
    pub expected: DimensionFormula,
    pub actual: DimensionFormula,
}

/// Infers dimensions without rewriting the expression. Uninterpreted functions
/// are scalar fields: their result has the head's dimension, not the argument's.
pub fn infer_dimension(
    expr: &Expr,
    env: &DimensionEnv,
) -> Result<DimensionInference, AnalysisError> {
    let mut inference = Inference::new(env);
    let result = inference.try_fold(expr)?;
    inference.finish(result)
}

/// Checks both sides in a shared environment and returns their common dimension.
/// Literal zero is compatible with every dimension in an equation.
pub fn check_equation(
    lhs: &Expr,
    rhs: &Expr,
    env: &DimensionEnv,
) -> Result<DimensionInference, AnalysisError> {
    let mut inference = Inference::new(env);
    let left = inference.try_fold(lhs)?;
    let right = inference.try_fold(rhs)?;
    let common = inference.equate(lhs, rhs, &left, &right)?;
    inference.finish(common)
}

#[derive(Clone, Debug, Default)]
pub(super) struct Linear {
    known: Powers,
    variables: BTreeMap<String, BigRational>,
}

impl Linear {
    fn known(dimension: Dimension) -> Self {
        Self {
            known: dimension.into(),
            variables: BTreeMap::new(),
        }
    }

    fn parameter(name: &str) -> Self {
        Self {
            known: Powers::default(),
            variables: BTreeMap::from([(name.into(), BigRational::one())]),
        }
    }

    fn add(&mut self, other: &Self, factor: &BigRational) {
        self.known.accumulate(&other.known, factor);
        accumulate(&mut self.variables, &other.variables, factor);
    }

    fn scaled(mut self, factor: &BigRational) -> Self {
        if factor.is_zero() {
            return Self::default();
        }
        self.known.scale(factor);
        for q in self.variables.values_mut() {
            *q *= factor;
        }
        self
    }

    fn formula(self) -> DimensionFormula {
        DimensionFormula {
            constant: self.known.into_dimension(),
            parameters: self.variables,
        }
    }
}

pub(super) struct Inference<'a> {
    env: &'a DimensionEnv,
    unknowns: BTreeSet<String>,
    pivots: BTreeMap<String, Linear>,
}

impl<'a> Inference<'a> {
    pub(super) fn new(env: &'a DimensionEnv) -> Self {
        Self {
            env,
            unknowns: BTreeSet::new(),
            pivots: BTreeMap::new(),
        }
    }

    fn lookup(&mut self, name: &str) -> Linear {
        let variable = match self.env.bindings.get(name) {
            Some(Binding::Known(dim)) => return Linear::known(*dim),
            Some(Binding::Parameter(variable)) => variable,
            None if matches!(name, "Pi" | "pi" | "π") => return Linear::default(),
            None => name,
        };
        self.unknowns.insert(variable.into());
        Linear::parameter(variable)
    }

    fn equate(
        &mut self,
        lhs: &Expr,
        rhs: &Expr,
        left: &Linear,
        right: &Linear,
    ) -> Result<Linear, AnalysisError> {
        if lhs.is_zero() {
            return Ok(right.clone());
        }
        if !rhs.is_zero() {
            self.unify(rhs, left, right)?;
        }
        Ok(left.clone())
    }

    pub(super) fn unify(
        &mut self,
        expression: &Expr,
        expected: &Linear,
        actual: &Linear,
    ) -> Result<(), AnalysisError> {
        let mut delta = actual.clone();
        delta.add(expected, &-BigRational::one());
        let mut delta = self.reduce(delta)?;
        if let Some((pivot, coefficient)) = delta.variables.pop_first() {
            self.pivots
                .insert(pivot, delta.scaled(&-coefficient.recip()));
        } else if delta.known != Powers::default() {
            return Err(Box::new(DimensionMismatch {
                expression: expression.clone(),
                expected: self.reduce(expected.clone())?.formula(),
                actual: self.reduce(actual.clone())?.formula(),
            })
            .into());
        }
        Ok(())
    }

    // The pivot is always the least free name. Substitution can introduce
    // only greater names, so no processed variable ever needs revisiting.
    fn reduce(&self, mut row: Linear) -> Result<Linear, AnalysisError> {
        let mut free = BTreeMap::new();
        while let Some((name, coefficient)) = row.variables.pop_first() {
            check_cancelled()?;
            if let Some(rhs) = self.pivots.get(&name) {
                row.add(rhs, &coefficient);
            } else {
                free.insert(name, coefficient);
            }
        }
        row.variables = free;
        Ok(row)
    }

    pub(super) fn resolve(&self, linear: Linear) -> Result<Dimension, AnalysisError> {
        self.reduce(linear)?
            .formula()
            .resolved()
            .ok_or(AnalysisError::Underdetermined)
    }

    fn finish(mut self, result: Linear) -> Result<DimensionInference, AnalysisError> {
        let mut inferred = BTreeMap::new();
        for name in self.unknowns.iter().rev() {
            let value = self.reduce(Linear::parameter(name))?;
            if let Some(rhs) = self.pivots.get_mut(name) {
                *rhs = value.clone();
            }
            inferred.insert(name.clone(), value.formula());
        }
        Ok(DimensionInference {
            dimension: self.reduce(result)?.formula(),
            inferred,
        })
    }
}

impl TryFold for Inference<'_> {
    type Output = Linear;
    type Error = AnalysisError;

    fn fold(&mut self, node: &Expr, mut children: Vec<Linear>) -> Result<Linear, AnalysisError> {
        match node.view() {
            ExprView::Rational(_) => Ok(Linear::default()),
            ExprView::Symbol(symbol) => Ok(self.lookup(symbol.name())),
            ExprView::Add(terms) => {
                for (term, dim) in terms.iter().zip(&children).skip(1) {
                    check_cancelled()?;
                    self.unify(term, &children[0], dim)?;
                }
                Ok(children.swap_remove(0))
            }
            ExprView::Mul(_) => {
                let mut product = Linear::default();
                for factor in children {
                    check_cancelled()?;
                    product.add(&factor, &BigRational::one());
                }
                Ok(product)
            }
            ExprView::Pow { exponent, .. } => Ok(children
                .swap_remove(0)
                .scaled(&BigRational::from_integer(exponent.clone()))),
            ExprView::RationalPow { exponent, .. } => Ok(children.swap_remove(0).scaled(exponent)),
            ExprView::Function { function, args } => {
                self.function(node, function.name(), args, &children)
            }
        }
    }
}

impl Inference<'_> {
    fn function(
        &mut self,
        node: &Expr,
        name: &str,
        args: &[Expr],
        dims: &[Linear],
    ) -> Result<Linear, AnalysisError> {
        let invalid = || AnalysisError::InvalidOperator(node.clone());
        match (name, args) {
            ("Pi" | "E" | "I", []) => Ok(Linear::default()),
            ("Eq" | "Equal", [lhs, rhs]) => {
                self.equate(lhs, rhs, &dims[0], &dims[1])?;
                Ok(Linear::default())
            }
            ("Derivative" | "Integral", _) => {
                let op = Calculus::parse(node, name, args)?;
                for index in op.bounds() {
                    if !args[index].is_zero() {
                        self.unify(&args[index], &dims[op.variable], &dims[index])?;
                    }
                }
                Ok(op.dimension(dims))
            }
            ("sqrt" | "Sqrt", [_]) => Ok(dims[0]
                .clone()
                .scaled(&BigRational::new(1.into(), 2.into()))),
            ("cbrt" | "Cbrt", [_]) => Ok(dims[0]
                .clone()
                .scaled(&BigRational::new(1.into(), 3.into()))),
            ("root" | "Root", [_, degree]) => {
                let index = degree
                    .as_rational()
                    .filter(|n| n.is_integer() && !n.is_zero())
                    .ok_or_else(invalid)?;
                Ok(dims[0].clone().scaled(&index.recip()))
            }
            ("pow" | "Power", [_, power]) if let Some(q) = power.as_rational() => {
                Ok(dims[0].clone().scaled(q))
            }
            ("abs" | "Abs", [_]) => Ok(dims[0].clone()),
            (
                "Eq" | "Equal" | "sqrt" | "Sqrt" | "cbrt" | "Cbrt" | "root" | "Root" | "abs"
                | "Abs",
                _,
            ) => Err(invalid()),
            _ if is_transcendental(name) || matches!(name, "pow" | "Power") => {
                if args.is_empty()
                    || args.len() > 2
                    || (matches!(name, "pow" | "Power") && args.len() != 2)
                {
                    return Err(invalid());
                }
                for (arg, dim) in args.iter().zip(dims) {
                    self.unify(arg, &Linear::default(), dim)?;
                }
                Ok(Linear::default())
            }
            _ => Ok(self.lookup(name)),
        }
    }
}

pub(super) fn is_transcendental(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "sin"
            | "cos"
            | "tan"
            | "cot"
            | "sec"
            | "csc"
            | "sinh"
            | "cosh"
            | "tanh"
            | "coth"
            | "sech"
            | "csch"
            | "asin"
            | "acos"
            | "atan"
            | "arcsin"
            | "arccos"
            | "arctan"
            | "arccot"
            | "arcsec"
            | "arccsc"
            | "asinh"
            | "acosh"
            | "atanh"
            | "arcsinh"
            | "arccosh"
            | "arctanh"
            | "arccoth"
            | "arcsech"
            | "arccsch"
            | "exp"
            | "ln"
            | "log"
            | "log_abs"
            | "log10"
            | "log2"
            | "erf"
            | "erfc"
            | "gamma"
    )
}

/// Shared index convention for fabricating and consuming chain-rule factors.
pub(super) struct Calculus {
    pub body: usize,
    pub variable: usize,
    power: BigRational,
    definite: bool,
}

impl Calculus {
    fn dimension(&self, dims: &[Linear]) -> Linear {
        let mut output = dims[self.body].clone();
        output.add(&dims[self.variable], &self.power);
        output
    }

    pub fn chain_factor(&self, coordinate: &Expr) -> Result<Expr, AnalysisError> {
        Ok(super::quantity::scale_power(
            coordinate,
            self.power.numer(),
        )?)
    }

    pub fn parse(node: &Expr, name: &str, args: &[Expr]) -> Result<Self, AnalysisError> {
        let invalid = || AnalysisError::InvalidOperator(node.clone());
        let (body, variable, power) = match (name, args) {
            ("Integral", [_, _] | [_, _, _, _]) => (0, 1, BigRational::one()),
            ("Derivative", [_, _]) => (0, 1, -BigRational::one()),
            ("Derivative", [order, _, _])
                if let Some(n) = order.as_rational().filter(|n| n.is_integer()) =>
            {
                (1, 2, -n)
            }
            ("Derivative", [_, _, order])
                if let Some(n) = order.as_rational().filter(|n| n.is_integer()) =>
            {
                (0, 1, -n)
            }
            _ => return Err(invalid()),
        };
        Ok(Self {
            body,
            variable,
            power,
            definite: args.len() == 4,
        })
    }

    pub fn bounds(&self) -> std::ops::Range<usize> {
        2..if self.definite { 4 } else { 2 }
    }
}
