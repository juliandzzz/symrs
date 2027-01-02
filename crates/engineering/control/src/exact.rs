use std::collections::BTreeSet;

use num_traits::{Signed, ToPrimitive};
use symrs::math::linear::{
    exact_field::{self, ExactField, FieldError},
    normal_forms::DenseMatrix,
};
use symrs::math::simplify::{
    BridgeError, BridgeOptions, ExprFieldBridge, field_bridge::ConversionLimits,
};
use symrs::math::{RationalFunctionError, SymbolicMatrixError};
use symrs::math::{
    SYMBOL_ASSUMPTION_DOMAIN_PREDICATE, SymbolAssumptionKind, decode_symbol_assumption_code,
};
use symrs::real_geometry::{
    CadLimits,
    affine::affine_formula_feasible,
    formula::{PolyConstraint, RealFormula, RelationOp},
    qe::eliminate_quantifiers,
};
use symrs::{
    DomainCondition, Expr, Polynomial, RationalFunction, Symbol, SymbolicExprMatrix, free_symbols,
};

use super::{ControlError, MAX_CONTROL_ORDER};

const MAX_SCALAR_STEPS: usize = 16_384;
const MAX_FIELD_TERMS: usize = 1_024;
const SCALAR_LIMITS: ConversionLimits = ConversionLimits::unbounded()
    .with_depth(96)
    .with_steps(MAX_SCALAR_STEPS)
    .with_exponent(1_024)
    .with_terms(MAX_FIELD_TERMS)
    .with_bytes(1 << 20);

pub(super) fn check_order(order: usize) -> Result<(), ControlError> {
    if order > MAX_CONTROL_ORDER {
        return Err(ControlError::ResourceLimit {
            resource: "order",
            limit: MAX_CONTROL_ORDER,
        });
    }
    Ok(())
}

pub(super) fn validate_states(states: &[Symbol], dimension: usize) -> Result<(), ControlError> {
    if states.is_empty() || states.len() != dimension {
        return Err(ControlError::Shape("state vector"));
    }
    check_order(states.len())?;
    let mut seen = BTreeSet::new();
    for state in states {
        if !seen.insert(state) {
            return Err(ControlError::DuplicateState(state.name().to_owned()));
        }
    }
    Ok(())
}

pub(super) fn field(expression: &Expr) -> Result<RationalFunction, ControlError> {
    scalar(expression, false)
}

/// Checks ring identities even when a leaf is not itself a rational function.
/// A nonzero result with independent opaque atoms does not prove a nonidentity.
pub(super) fn vanishes_algebraically(expression: &Expr) -> Result<bool, ControlError> {
    Ok(scalar(expression, true)?.is_zero())
}

fn scalar(expression: &Expr, allow_opaque_atoms: bool) -> Result<RationalFunction, ControlError> {
    ExprFieldBridge::new(BridgeOptions {
        allow_opaque_atoms,
        preserve_conditions: false,
        ..Default::default()
    })
    .with_conversion_limits(SCALAR_LIMITS)
    .intern_expr(expression)
    .map_err(bridge_error)
}

fn bridge_error(error: BridgeError) -> ControlError {
    match error {
        BridgeError::OpaqueAtom(_) => ControlError::UnsupportedScalar,
        BridgeError::Limit { resource, limit } => ControlError::ResourceLimit { resource, limit },
        BridgeError::Expression(e) => e.into(),
        BridgeError::Rational(e) => e.into(),
        BridgeError::Cancelled(e) => SymbolicMatrixError::Cancelled(e).into(),
    }
}

pub(super) fn bounded_field(value: RationalFunction) -> Result<RationalFunction, ControlError> {
    SCALAR_LIMITS.check(value).map_err(bridge_error)
}

// Keep the control work budget on the intermediate minors, not only the result.
#[derive(Clone, Eq, PartialEq)]
struct Bounded(RationalFunction);

impl ExactField for Bounded {
    type Error = ControlError;

    fn zero() -> Self {
        Self(RationalFunction::zero())
    }
    fn one() -> Self {
        Self(RationalFunction::one())
    }
    fn is_zero(&self) -> bool {
        self.0.is_zero()
    }
    fn neg(&self) -> Self {
        Self(self.0.neg())
    }
    fn try_inv(&self) -> Option<Self> {
        self.0.reciprocal().ok().map(Self)
    }
    fn add(&self, rhs: &Self) -> Result<Self, Self::Error> {
        bounded_field(self.0.add(&rhs.0)?).map(Self)
    }
    fn sub(&self, rhs: &Self) -> Result<Self, Self::Error> {
        bounded_field(self.0.sub(&rhs.0)?).map(Self)
    }
    fn mul(&self, rhs: &Self) -> Result<Self, Self::Error> {
        bounded_field(self.0.mul(&rhs.0)?).map(Self)
    }
}

pub(super) fn determinant(
    order: usize,
    mut entry: impl FnMut(usize, usize) -> Result<RationalFunction, ControlError>,
) -> Result<RationalFunction, ControlError> {
    check_order(order)?;
    let mut entries = Vec::with_capacity(order * order);
    for row in 0..order {
        for column in 0..order {
            entries.push(Bounded(entry(row, column)?));
        }
    }
    let matrix =
        DenseMatrix::new(order, order, entries).map_err(|_| ControlError::Shape("determinant"))?;
    let value = exact_field::determinant(&matrix).map_err(|error| match error {
        FieldError::Cancelled(e) => ControlError::Matrix(SymbolicMatrixError::Cancelled(e)),
        FieldError::Arithmetic(e) => e,
        FieldError::Shape(_) => ControlError::Shape("determinant"),
        FieldError::NonUnit => ControlError::Field(RationalFunctionError::ZeroDenominator),
    })?;
    Ok(value.expect("square control matrix").0)
}

pub(super) fn characteristic(
    matrix: &SymbolicExprMatrix,
    variable: &Symbol,
) -> Result<Expr, ControlError> {
    let s = RationalFunction::variable(variable.clone());
    let p = determinant(matrix.rows(), |i, j| {
        let coefficient = field(&matrix.entry(i, j)?)?;
        if i == j {
            bounded_field(s.sub(&coefficient)?)
        } else {
            Ok(coefficient.neg())
        }
    })?;
    Ok(p.to_expr()?
        .with_conditions(matrix.domain_conditions().iter().cloned()))
}

pub(super) fn matrix_with_domain(
    rows: usize,
    columns: usize,
    entries: impl IntoIterator<Item = (usize, usize, Expr)>,
    conditions: impl IntoIterator<Item = DomainCondition>,
) -> Result<SymbolicExprMatrix, ControlError> {
    let domain_marker = Expr::integer(0).with_conditions(conditions);
    Ok(SymbolicExprMatrix::from_triplets(
        rows,
        columns,
        entries.into_iter().chain([(0, 0, domain_marker)]),
    )?)
}

pub(super) fn scaled_matrix(
    matrix: &SymbolicExprMatrix,
    factor: &Expr,
) -> Result<SymbolicExprMatrix, ControlError> {
    matrix_with_domain(
        matrix.rows(),
        matrix.columns(),
        matrix
            .iter_stored()
            .map(|(i, j, value)| (i, j, Expr::mul([value.clone(), factor.clone()]))),
        matrix
            .domain_conditions()
            .iter()
            .chain(factor.domain_conditions())
            .cloned(),
    )
}

pub(super) fn closed_loop(
    a: &SymbolicExprMatrix,
    b: &SymbolicExprMatrix,
    gain: &SymbolicExprMatrix,
) -> Result<SymbolicExprMatrix, ControlError> {
    Ok(a.add(&scaled_matrix(&b.mul(gain)?, &Expr::integer(-1))?)?)
}

pub(super) fn matrix_symbols(matrix: &SymbolicExprMatrix) -> BTreeSet<Symbol> {
    let mut symbols =
        free_symbols(&Expr::integer(0).with_conditions(matrix.domain_conditions().iter().cloned()));
    for (_, _, value) in matrix.iter_stored() {
        symbols.extend(value.free_symbols_iter().cloned());
    }
    symbols
}

pub(super) fn fresh_symbol(prefix: &str, symbols: &BTreeSet<Symbol>) -> Symbol {
    (0..=symbols.len())
        .map(|index| Symbol::new(format!("{prefix}{index}")))
        .find(|name| !symbols.contains(name))
        .expect("there are more choices than occupied symbols")
}

pub(super) fn conjunction(formulas: impl IntoIterator<Item = RealFormula>) -> RealFormula {
    let mut required = Vec::new();
    for formula in formulas {
        match formula {
            RealFormula::True => {}
            RealFormula::False => return RealFormula::False,
            other => required.push(other),
        }
    }
    match required.len() {
        0 => RealFormula::True,
        1 => required.pop().expect("one formula"),
        _ => RealFormula::And(required),
    }
}

pub(super) fn field_relation(
    value: &RationalFunction,
    relation: RelationOp,
) -> Result<RealFormula, ControlError> {
    let atoms = relation_atoms(value, relation, MAX_FIELD_TERMS)?;
    Ok(conjunction(
        atoms.map(|(poly, op)| RealFormula::atom(poly, op)),
    ))
}

fn relation_atoms(
    value: &RationalFunction,
    relation: RelationOp,
    max_terms: usize,
) -> Result<[(Polynomial, RelationOp); 2], ControlError> {
    let denominator = value.denominator();
    let numerator = value.numerator();
    let comparison = if matches!(relation, RelationOp::Eq | RelationOp::Ne) {
        numerator.clone()
    } else {
        let product = numerator.mul(denominator)?;
        if product.term_count() > max_terms {
            return Err(ControlError::ResourceLimit {
                resource: "sign polynomial terms",
                limit: max_terms,
            });
        }
        product
    };
    Ok([
        (denominator.clone(), RelationOp::Ne),
        (comparison, relation),
    ])
}

pub(super) fn domain_formula(conditions: &[DomainCondition]) -> Result<RealFormula, ControlError> {
    let mut formulas = Vec::new();
    for (value, relation) in domain_relations(conditions, MAX_SCALAR_STEPS)? {
        formulas.push(field_relation(&field(value)?, relation)?);
    }
    Ok(conjunction(formulas))
}

/// Polynomial sign tests for unbounded CAD, including every source hole.
pub(super) fn domain_constraints(
    conditions: &[DomainCondition],
) -> Result<Vec<PolyConstraint>, ControlError> {
    let mut constraints = Vec::new();
    for (value, relation) in domain_relations(conditions, usize::MAX)? {
        let value = RationalFunction::from_expr_algebraic(value)?;
        for (poly, op) in relation_atoms(&value, relation, usize::MAX)? {
            if op != RelationOp::Ne || !poly.variables().is_empty() || poly.is_zero() {
                constraints.push(PolyConstraint::new(poly, op));
            }
        }
    }
    Ok(constraints)
}

#[allow(clippy::mutable_key_type)] // DomainCondition keys are immutable; Expr caches only its hash.
fn domain_relations(
    conditions: &[DomainCondition],
    limit: usize,
) -> Result<Vec<(&Expr, RelationOp)>, ControlError> {
    let mut pending = conditions.iter().collect::<Vec<_>>();
    let mut seen = BTreeSet::new();
    let mut relations = Vec::new();
    while let Some(condition) = pending.pop() {
        symrs::check_cancelled()?;
        if !seen.insert(condition) {
            continue;
        }
        if seen.len() > limit {
            return Err(ControlError::ResourceLimit {
                resource: "source conditions",
                limit,
            });
        }
        match condition {
            DomainCondition::NonZero(value) => {
                pending.extend(value.domain_conditions());
                relations.push((value, RelationOp::Ne));
            }
            DomainCondition::Predicate { name, args } => {
                relations.extend(symbol_assumption_relation(name, args)?);
            }
        }
    }
    Ok(relations)
}

/// Sign declarations become ordinary real relations. Integrality is not a
/// semialgebraic condition, so it is rejected instead of dropped.
fn symbol_assumption_relation<'a>(
    name: &str,
    args: &'a [Expr],
) -> Result<Option<(&'a Expr, RelationOp)>, ControlError> {
    if name != SYMBOL_ASSUMPTION_DOMAIN_PREDICATE {
        return Err(ControlError::UnsupportedPredicate(name.to_owned()));
    }
    let [value, flag] = args else {
        return Err(ControlError::UnsupportedPredicate(name.to_owned()));
    };
    let code = flag
        .as_rational()
        .filter(|code| code.is_integer() && !code.is_negative())
        .and_then(|code| code.to_integer().to_usize())
        .ok_or_else(|| ControlError::UnsupportedPredicate(name.to_owned()))?;
    let Some((kind, truth)) = decode_symbol_assumption_code(code) else {
        return Err(ControlError::UnsupportedPredicate(name.to_owned()));
    };
    let relation = match (kind, truth) {
        (SymbolAssumptionKind::Real, true) => return Ok(None),
        (SymbolAssumptionKind::Real, false) => {
            return Err(ControlError::UnsupportedPredicate(format!(
                "{name}: non-real coefficients"
            )));
        }
        (SymbolAssumptionKind::Integer, _) => {
            return Err(ControlError::UnsupportedPredicate(format!(
                "{name}: integrality is not a semialgebraic condition"
            )));
        }
        (SymbolAssumptionKind::Positive, true) => RelationOp::Gt,
        (SymbolAssumptionKind::Positive, false) => RelationOp::Le,
        (SymbolAssumptionKind::Negative, true) => RelationOp::Lt,
        (SymbolAssumptionKind::Negative, false) => RelationOp::Ge,
        (SymbolAssumptionKind::NonNegative, true) => RelationOp::Ge,
        (SymbolAssumptionKind::NonNegative, false) => RelationOp::Lt,
        (SymbolAssumptionKind::NonPositive, true) => RelationOp::Le,
        (SymbolAssumptionKind::NonPositive, false) => RelationOp::Gt,
        (SymbolAssumptionKind::NonZero, true) => RelationOp::Ne,
        (SymbolAssumptionKind::NonZero, false) => RelationOp::Eq,
    };
    Ok(Some((value, relation)))
}

/// Decides that `domain` has a real point and that `condition` holds
/// throughout it, eliminating every free symbol with CAD.
pub(super) fn covers_nonempty_domain(
    domain: &RealFormula,
    condition: &RealFormula,
    limits: CadLimits,
) -> Result<bool, ControlError> {
    let lp_limits = symrs::math::LinearProgramLimits::unbounded();
    let (domain_prefix, domain_matrix) = domain.prenex_normal_form(limits)?;
    if domain_prefix.is_empty() {
        match affine_formula_feasible(&domain_matrix, lp_limits) {
            Ok(Some(false)) => return Ok(false),
            Ok(Some(true)) => {
                let counterexample = RealFormula::And(vec![
                    domain.clone(),
                    RealFormula::Not(Box::new(condition.clone())),
                ]);
                let (ce_prefix, ce_matrix) = counterexample.prenex_normal_form(limits)?;
                if ce_prefix.is_empty() {
                    match affine_formula_feasible(&ce_matrix, lp_limits) {
                        Ok(Some(has_counterexample)) => return Ok(!has_counterexample),
                        Err(symrs::math::LinearProgramError::Cancelled(reason)) => {
                            return Err(ControlError::Cancelled(reason));
                        }
                        Ok(None) | Err(_) => {}
                    }
                }
            }
            Err(symrs::math::LinearProgramError::Cancelled(reason)) => {
                return Err(ControlError::Cancelled(reason));
            }
            Ok(None) | Err(_) => {}
        }
    }
    let mut nonempty = domain.clone();
    for variable in nonempty.free_variables().into_iter().rev() {
        nonempty = RealFormula::Exists(variable, Box::new(nonempty));
    }
    let mut uniform = RealFormula::Implies(Box::new(domain.clone()), Box::new(condition.clone()));
    for variable in uniform.free_variables().into_iter().rev() {
        uniform = RealFormula::ForAll(variable, Box::new(uniform));
    }
    let goal = RealFormula::And(vec![nonempty, uniform]);
    Ok(eliminate_quantifiers(&goal, limits)?.evaluate(&[], limits)?)
}

pub(super) fn polynomial_coefficients(
    polynomial: &Polynomial,
    variable: &Symbol,
    degree: usize,
) -> Result<Vec<Expr>, ControlError> {
    let variables = polynomial.variables();
    let index = variables.binary_search(variable).ok();
    let mut coefficients = vec![Vec::new(); degree + 1];
    for (powers, coefficient) in polynomial.terms() {
        let exponent = index.map_or(0, |i| powers[i] as usize);
        if exponent > degree {
            return Err(ControlError::InvalidPolynomial("characteristic polynomial"));
        }
        let mut monomial = vec![Expr::from_normalized_rational(coefficient.clone())];
        for (i, (name, &power)) in variables.iter().zip(powers).enumerate() {
            if Some(i) != index && power != 0 {
                monomial.push(Expr::pow(Expr::symbol(name.name()), power)?);
            }
        }
        coefficients[degree - exponent].push(Expr::mul(monomial));
    }
    Ok(coefficients.into_iter().map(Expr::add).collect())
}
