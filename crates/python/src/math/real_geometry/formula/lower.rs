//! Exact semialgebraic lowering of rational relations and principal square roots.

use std::collections::{BTreeSet, HashMap};

use num_rational::BigRational;
use num_traits::One;
use pyo3::{exceptions::PyValueError, prelude::*};
use symrs::{
    DomainCondition, Expr, ExprView, Polynomial, RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
    REAL_NONNEGATIVE_DOMAIN_PREDICATE, REAL_RATIONAL_POWER_DOMAIN_PREDICATE, RationalFunction,
    Symbol,
    math::REAL_POWER_DOMAIN_PREDICATE,
    real_geometry::formula::{RealFormula, RelationOp},
};

use crate::{core::assumptions::strip_symbol_declarations, support::symrs_error};

pub(super) fn compare(lhs: &Expr, rhs: &Expr, relation: RelationOp) -> PyResult<RealFormula> {
    if lhs.domain_conditions().is_empty()
        && rhs.domain_conditions().is_empty()
        && let (Ok(lhs), Ok(rhs)) = (Polynomial::from_expr(lhs), Polynomial::from_expr(rhs))
    {
        return Ok(RealFormula::atom(&lhs - &rhs, relation));
    }

    let lhs = strip_symbol_declarations(lhs);
    let rhs = strip_symbol_declarations(rhs);
    let mut lift = AtomLift {
        names: lhs
            .free_symbols_iter()
            .chain(rhs.free_symbols_iter())
            .cloned()
            .collect(),
        next_root: 0,
        values: HashMap::new(),
        root_values: HashMap::new(),
        roots: Vec::new(),
    };
    let lhs_value = lift.value(&lhs.without_conditions())?;
    let rhs_value = lift.value(&rhs.without_conditions())?;
    let mut clauses = vec![compare_to_zero(
        &Expr::add([lhs_value, -rhs_value]),
        relation,
    )?];
    // Rational-field normalization can cancel a pole; the source guards still apply.
    let conditions: BTreeSet<_> = lhs
        .domain_conditions()
        .iter()
        .chain(rhs.domain_conditions())
        .collect();
    for condition in conditions {
        clauses.push(lift.guard(condition)?);
    }
    for (_, definition) in &lift.roots {
        clauses.push(definition.clone());
    }
    let matrix = RealFormula::and_all(clauses);
    Ok(lift
        .roots
        .into_iter()
        .rev()
        .fold(matrix, |body, (root, _)| RealFormula::exists(root, body)))
}

struct AtomLift {
    names: BTreeSet<Symbol>,
    next_root: usize,
    values: HashMap<Expr, Expr>,
    root_values: HashMap<Expr, Expr>,
    roots: Vec<(Symbol, RealFormula)>,
}

impl AtomLift {
    fn value(&mut self, source: &Expr) -> PyResult<Expr> {
        if let Some(value) = self.values.get(source) {
            return Ok(value.clone());
        }
        let value = match source.view() {
            ExprView::Rational(_) | ExprView::Symbol(_) => source.clone(),
            ExprView::Add(terms) => Expr::add(self.values(terms)?),
            ExprView::Mul(factors) => Expr::mul(self.values(factors)?),
            ExprView::Pow { base, exponent } => {
                Expr::pow(self.value(base)?, exponent.clone()).map_err(symrs_error)?
            }
            ExprView::RationalPow { base, exponent } if is_half(exponent) => self.root(base)?,
            ExprView::Function { function, args } => match (function.name(), args) {
                ("sqrt", [base]) => self.root(base)?,
                ("real_power", [base, exponent]) if exponent.as_rational().is_some_and(is_half) => {
                    self.root(base)?
                }
                _ => return Err(unsupported(source)),
            },
            ExprView::RationalPow { .. } => return Err(unsupported(source)),
        };
        self.values.insert(source.clone(), value.clone());
        Ok(value)
    }

    fn values(&mut self, source: &[Expr]) -> PyResult<Vec<Expr>> {
        source.iter().map(|child| self.value(child)).collect()
    }

    fn root(&mut self, base: &Expr) -> PyResult<Expr> {
        let base = self.value(base)?;
        if let Some(value) = self.root_values.get(&base) {
            return Ok(value.clone());
        }
        let root = loop {
            let candidate = Symbol::new(format!("_rad_{}", self.next_root));
            self.next_root += 1;
            if self.names.insert(candidate.clone()) {
                break candidate;
            }
        };
        let value = Expr::symbol(root.name());
        let square = Expr::pow(value.clone(), 2).map_err(symrs_error)?;
        let definition = RealFormula::and_all([
            compare_to_zero(&value, RelationOp::Ge)?,
            compare_to_zero(&(square - base.clone()), RelationOp::Eq)?,
        ]);
        self.roots.push((root, definition));
        self.root_values.insert(base, value.clone());
        Ok(value)
    }

    fn guard(&mut self, condition: &DomainCondition) -> PyResult<RealFormula> {
        let (source, relation) = match condition {
            DomainCondition::NonZero(source) => (source, RelationOp::Ne),
            DomainCondition::Predicate { name, args } => match (name.as_ref(), args.as_ref()) {
                (
                    REAL_NONNEGATIVE_DOMAIN_PREDICATE | RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
                    [base],
                ) => (base, RelationOp::Ge),
                (
                    REAL_RATIONAL_POWER_DOMAIN_PREDICATE | REAL_POWER_DOMAIN_PREDICATE,
                    [base, exponent],
                ) if exponent.as_rational().is_some_and(is_half) => (base, RelationOp::Ge),
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "CAD cannot lower domain condition {name:?}"
                    )));
                }
            },
        };
        compare_to_zero(&self.value(&source.without_conditions())?, relation)
    }
}

fn compare_to_zero(expression: &Expr, relation: RelationOp) -> PyResult<RealFormula> {
    if let Ok(polynomial) = Polynomial::from_expr(&expression.without_conditions()) {
        return Ok(RealFormula::atom(polynomial, relation));
    }
    let rational = RationalFunction::from_expr_algebraic(expression).map_err(symrs_error)?;
    let numerator = rational.numerator();
    let denominator = rational.denominator();
    let numerator_holds = RealFormula::atom(numerator.clone(), relation);
    let reversed = match relation {
        RelationOp::Eq | RelationOp::Ne => {
            return Ok(RealFormula::and_all([
                RealFormula::atom(denominator.clone(), RelationOp::Ne),
                numerator_holds,
            ]));
        }
        RelationOp::Lt => RelationOp::Gt,
        RelationOp::Le => RelationOp::Ge,
        RelationOp::Gt => RelationOp::Lt,
        RelationOp::Ge => RelationOp::Le,
    };
    Ok(RealFormula::or_all([
        RealFormula::and_all([
            RealFormula::atom(denominator.clone(), RelationOp::Gt),
            numerator_holds,
        ]),
        RealFormula::and_all([
            RealFormula::atom(denominator.clone(), RelationOp::Lt),
            RealFormula::atom(numerator.clone(), reversed),
        ]),
    ]))
}

fn is_half(value: &BigRational) -> bool {
    value.numer().is_one() && *value.denom() == 2.into()
}

fn unsupported(source: &Expr) -> PyErr {
    PyValueError::new_err(format!(
        "CAD expects a rational expression with optional square roots, got {source}"
    ))
}
