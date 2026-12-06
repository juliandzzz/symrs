use std::collections::{BTreeMap, BTreeSet, HashMap};

use num_traits::Zero;
use symrs::real_geometry::CadLimits;
use symrs::real_geometry::formula::{RealFormula, RelationOp};
use symrs::real_geometry::qe::{RealDecision, decide_real_sentence};
use symrs::{Expr, Polynomial, RationalFunction, Symbol};
use symrs_core::substitute;

use crate::{CrntError, exists};

use super::SteadyStateSystem;

impl SteadyStateSystem {
    /// Attempts a bounded triangular rational parameterization of the
    /// steady-state variety by one species coordinate. Coefficients are
    /// split into nonzero and exceptional zero strata; a path is accepted
    /// only when every exceptional stratum is proved empty.
    pub(super) fn parameterize_steady_states(
        &self,
    ) -> Result<Option<CurveParameterization>, CrntError> {
        let state = EliminationState {
            equations: self
                .odes
                .iter()
                .cloned()
                .map(RationalFunction::from_polynomial)
                .collect(),
            substitutions: BTreeMap::new(),
            order: Vec::new(),
            side_conditions: Vec::new(),
            remaining: self.concentrations.clone(),
        };
        let mut budget = MAX_PARAMETERIZATION_NODES;
        Ok(eliminate_affine(state, &self.concentrations, &mut budget)?
            .filter(|curve| curve.equations.iter().all(RationalFunction::is_zero)))
    }

    pub(super) fn decide_multistationarity_on_curve(
        &self,
        curve: &CurveParameterization,
        limits: CadLimits,
    ) -> Result<RealDecision, CrntError> {
        let mut used: BTreeSet<Symbol> = self
            .concentrations
            .iter()
            .chain(&self.rate_parameters)
            .cloned()
            .collect();
        let first = fresh_symbol(&mut used, "_crnt_t1");
        let second = fresh_symbol(&mut used, "_crnt_t2");
        let parameter = curve.variable.clone();
        let at = |value: &RationalFunction, coordinate: &Symbol| {
            value
                .substitute(&HashMap::from([(
                    parameter.clone(),
                    RationalFunction::variable(coordinate.clone()),
                )]))
                .map_err(CrntError::from)
        };
        let mut clauses = Vec::new();
        for species in &self.concentrations {
            let value = curve
                .values
                .get(species)
                .expect("curve parameterization covers every species");
            for coordinate in [&first, &second] {
                let instance = at(value, coordinate)?;
                clauses.push(RealFormula::atom(
                    polynomial_product(instance.numerator(), instance.denominator())?,
                    RelationOp::Gt,
                ));
                clauses.push(RealFormula::atom(
                    instance.denominator().clone(),
                    RelationOp::Ne,
                ));
            }
        }
        for condition in &curve.side_conditions {
            for coordinate in [&first, &second] {
                let instance = at(condition, coordinate)?;
                clauses.push(RealFormula::atom(
                    instance.denominator().clone(),
                    RelationOp::Ne,
                ));
                clauses.push(RealFormula::atom(
                    instance.numerator().clone(),
                    RelationOp::Ne,
                ));
            }
        }
        for equation in &curve.equations {
            for coordinate in [&first, &second] {
                let instance = at(equation, coordinate)?;
                clauses.push(RealFormula::atom(
                    instance.denominator().clone(),
                    RelationOp::Ne,
                ));
                clauses.push(RealFormula::atom(
                    instance.numerator().clone(),
                    RelationOp::Eq,
                ));
            }
        }
        let law = self
            .laws
            .first()
            .expect("curve reduction requires one conservation law");
        let mut total = RationalFunction::zero();
        for (symbol, coefficient) in law.terms() {
            let value = curve
                .values
                .get(symbol)
                .expect("curve parameterization covers every species");
            total = total.add(&RationalFunction::from_rational(coefficient.clone()).mul(value)?)?;
        }
        let left = at(&total, &first)?;
        let right = at(&total, &second)?;
        clauses.push(RealFormula::atom(
            polynomial_subtract(
                &polynomial_product(left.numerator(), right.denominator())?,
                &polynomial_product(right.numerator(), left.denominator())?,
            )?,
            RelationOp::Eq,
        ));
        for coordinate in [&first, &second] {
            let instance = at(&total, coordinate)?;
            clauses.push(RealFormula::atom(
                instance.denominator().clone(),
                RelationOp::Ne,
            ));
        }
        let distinct = Expr::add([
            Expr::symbol(first.name()),
            Expr::mul([Expr::integer(-1), Expr::symbol(second.name())]),
        ]);
        clauses.push(RealFormula::atom(
            Polynomial::from_expr(&distinct)?,
            RelationOp::Ne,
        ));
        Ok(decide_real_sentence(
            &exists(RealFormula::And(clauses)),
            limits,
        )?)
    }
}

const MAX_PARAMETERIZATION_NODES: usize = 64;

#[derive(Clone)]
pub(super) struct CurveParameterization {
    variable: Symbol,
    values: BTreeMap<Symbol, RationalFunction>,
    side_conditions: Vec<RationalFunction>,
    equations: Vec<RationalFunction>,
}

#[derive(Clone)]
struct EliminationState {
    equations: Vec<RationalFunction>,
    substitutions: BTreeMap<Symbol, RationalFunction>,
    order: Vec<Symbol>,
    side_conditions: Vec<RationalFunction>,
    remaining: Vec<Symbol>,
}

fn eliminate_affine(
    state: EliminationState,
    species: &[Symbol],
    budget: &mut usize,
) -> Result<Option<CurveParameterization>, CrntError> {
    if state.remaining.len() == 1 {
        return finish_parameterization(state, species).map(Some);
    }
    if *budget == 0 {
        return Ok(None);
    }
    *budget -= 1;
    let mut candidates = Vec::new();
    for (index, equation) in state.equations.iter().enumerate() {
        if equation.is_zero() {
            continue;
        }
        for variable in &state.remaining {
            if let Some((coefficient, constant)) = affine_coefficients(equation, variable)? {
                candidates.push((index, variable.clone(), coefficient, constant));
            }
        }
    }
    candidates.sort_by_key(|(_, _, coefficient, _)| coefficient.variables().len());
    for (index, variable, coefficient, constant) in candidates {
        if coefficient.is_zero() || !exception_is_infeasible(&coefficient, &constant)? {
            continue;
        }
        let value = RationalFunction::new(scale_polynomial(&constant, -1)?, coefficient.clone())?;
        let replacement = HashMap::from([(variable.clone(), value.clone())]);
        let mut branch = state.clone();
        branch.equations = branch
            .equations
            .iter()
            .map(|equation| equation.substitute(&replacement))
            .collect::<Result<_, _>>()?;
        branch.equations.remove(index);
        branch.substitutions.insert(variable.clone(), value);
        branch.order.push(variable.clone());
        branch
            .side_conditions
            .push(RationalFunction::from_polynomial(coefficient));
        branch.remaining.retain(|symbol| symbol != &variable);
        if let Some(found) = eliminate_affine(branch, species, budget)? {
            return Ok(Some(found));
        }
    }
    Ok(None)
}

fn finish_parameterization(
    state: EliminationState,
    species: &[Symbol],
) -> Result<CurveParameterization, CrntError> {
    let resolve = |value: &RationalFunction| {
        let mut current = value.clone();
        for symbol in &state.order {
            if let Some(replacement) = state.substitutions.get(symbol) {
                current =
                    current.substitute(&HashMap::from([(symbol.clone(), replacement.clone())]))?;
            }
        }
        Ok::<_, CrntError>(current)
    };
    let values = species
        .iter()
        .map(|symbol| {
            let value = state
                .substitutions
                .get(symbol)
                .cloned()
                .unwrap_or_else(|| RationalFunction::variable(symbol.clone()));
            Ok((symbol.clone(), resolve(&value)?))
        })
        .collect::<Result<BTreeMap<_, _>, CrntError>>()?;
    let side_conditions = state
        .side_conditions
        .iter()
        .map(resolve)
        .collect::<Result<Vec<_>, _>>()?;
    let equations = state
        .equations
        .iter()
        .map(resolve)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(CurveParameterization {
        variable: state.remaining[0].clone(),
        values,
        side_conditions,
        equations,
    })
}

fn affine_coefficients(
    equation: &RationalFunction,
    variable: &Symbol,
) -> Result<Option<(Polynomial, Polynomial)>, CrntError> {
    if equation
        .denominator()
        .variables()
        .binary_search(variable)
        .is_ok()
    {
        return Ok(None);
    }
    let numerator = equation.numerator();
    let variables = numerator.variables();
    let Ok(index) = variables.binary_search(variable) else {
        return Ok(None);
    };
    let mut constant = Vec::new();
    let mut linear = Vec::new();
    for (powers, coefficient) in numerator.terms() {
        let exponent = powers[index];
        if exponent > 1 {
            return Ok(None);
        }
        let mut factors = vec![Expr::from_normalized_rational(coefficient.clone())];
        for (position, (symbol, &power)) in variables.iter().zip(powers).enumerate() {
            if position != index && power != 0 {
                factors.push(Expr::pow(Expr::symbol(symbol.name()), power)?);
            }
        }
        let term = Expr::mul(factors);
        if exponent == 1 {
            linear.push(term);
        } else {
            constant.push(term);
        }
    }
    Ok(Some((
        Polynomial::from_expr(&Expr::add(linear))?,
        Polynomial::from_expr(&Expr::add(constant))?,
    )))
}

fn exception_is_infeasible(a: &Polynomial, b: &Polynomial) -> Result<bool, CrntError> {
    if a.variables().is_empty() {
        return Ok(!a.is_zero());
    }
    if b.variables().is_empty() {
        return Ok(!b.is_zero());
    }
    let equation = RationalFunction::from_polynomial(a.clone());
    for variable in a.variables() {
        let Some((coefficient, constant)) = affine_coefficients(&equation, variable)? else {
            continue;
        };
        let Some(coefficient) = coefficient.to_expr().as_rational().cloned() else {
            continue;
        };
        let Some(constant) = constant.to_expr().as_rational().cloned() else {
            continue;
        };
        if coefficient.is_zero() {
            continue;
        }
        let root = Expr::from_normalized_rational(-constant / coefficient);
        let reduced = substitute(
            &b.to_expr(),
            &HashMap::from([(Expr::symbol(variable.name()), root)]),
        )?;
        let reduced = Polynomial::from_expr(&reduced)?;
        if reduced.variables().is_empty() && !reduced.is_zero() {
            return Ok(true);
        }
    }
    Ok(false)
}

fn fresh_symbol(used: &mut BTreeSet<Symbol>, base: &str) -> Symbol {
    let mut name = base.to_owned();
    while !used.insert(Symbol::new(&name)) {
        name.push('_');
    }
    Symbol::new(name)
}

fn scale_polynomial(polynomial: &Polynomial, factor: i32) -> Result<Polynomial, CrntError> {
    Ok(Polynomial::from_expr(&Expr::mul([
        Expr::integer(factor),
        polynomial.to_expr(),
    ]))?)
}

fn polynomial_product(left: &Polynomial, right: &Polynomial) -> Result<Polynomial, CrntError> {
    Ok(Polynomial::from_expr(&Expr::mul([
        left.to_expr(),
        right.to_expr(),
    ]))?)
}

fn polynomial_subtract(left: &Polynomial, right: &Polynomial) -> Result<Polynomial, CrntError> {
    Ok(Polynomial::from_expr(&Expr::add([
        left.to_expr(),
        Expr::mul([Expr::integer(-1), right.to_expr()]),
    ]))?)
}
