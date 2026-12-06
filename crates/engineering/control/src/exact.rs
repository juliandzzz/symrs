use std::collections::BTreeSet;

use num_traits::{Signed, ToPrimitive};
use symrs::math::{
    SYMBOL_ASSUMPTION_DOMAIN_PREDICATE, SymbolAssumptionKind, decode_symbol_assumption_code,
};
use symrs::real_geometry::{
    CadLimits,
    formula::{RealFormula, RelationOp},
    qe::eliminate_quantifiers,
};
use symrs::{
    DomainCondition, Expr, ExprView, Polynomial, RationalFunction, Symbol, SymbolicExprMatrix,
    free_symbols,
};

use super::{ControlError, MAX_CONTROL_ORDER};

const MAX_SCALAR_DEPTH: usize = 96;
const MAX_SCALAR_STEPS: usize = 16_384;
const MAX_SCALAR_EXPONENT: u32 = 1_024;
const MAX_FIELD_TERMS: usize = 1_024;
const MAX_FIELD_BYTES: usize = 1 << 20;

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
    let mut fuel = MAX_SCALAR_STEPS;
    convert(expression, 0, &mut fuel, &mut |_| {
        Err(ControlError::UnsupportedScalar)
    })
}

/// Checks ring identities even when a leaf is not itself a rational function.
/// A nonzero result with independent opaque atoms does not prove a nonidentity.
#[allow(clippy::mutable_key_type)] // Expr keys only cache their derived hash.
pub(super) fn vanishes_algebraically(expression: &Expr) -> Result<bool, ControlError> {
    use std::collections::BTreeMap;

    let mut occupied = free_symbols(expression);
    let mut atoms = BTreeMap::new();
    let mut fuel = MAX_SCALAR_STEPS;
    let mut atom = |value: &Expr| {
        let symbol = atoms.entry(value.without_conditions()).or_insert_with(|| {
            let symbol = fresh_symbol("__control_atom", &occupied);
            occupied.insert(symbol.clone());
            symbol
        });
        Ok(RationalFunction::variable(symbol.clone()))
    };
    Ok(convert(expression, 0, &mut fuel, &mut atom)?.is_zero())
}

pub(super) fn bounded_field(value: RationalFunction) -> Result<RationalFunction, ControlError> {
    if value
        .numerator()
        .term_count()
        .saturating_add(value.denominator().term_count())
        > MAX_FIELD_TERMS
    {
        return Err(ControlError::ResourceLimit {
            resource: "scalar polynomial terms",
            limit: MAX_FIELD_TERMS,
        });
    }
    if value.estimated_size_bytes() > MAX_FIELD_BYTES {
        return Err(ControlError::ResourceLimit {
            resource: "scalar field bytes",
            limit: MAX_FIELD_BYTES,
        });
    }
    Ok(value)
}

/// Subset expansion along the last occupied row, sharing every minor of the fixed row prefix.
pub(super) fn determinant(
    order: usize,
    mut entry: impl FnMut(usize, usize) -> Result<RationalFunction, ControlError>,
) -> Result<RationalFunction, ControlError> {
    check_order(order)?;
    let values = (0..order)
        .map(|row| {
            (0..order)
                .map(|column| entry(row, column))
                .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut minors = Vec::with_capacity(1 << order);
    minors.push(RationalFunction::one());
    for columns in 1usize..1 << order {
        let row = columns.count_ones() as usize - 1;
        let mut sign = row.is_multiple_of(2);
        let mut remaining = columns;
        let mut minor = RationalFunction::zero();
        while remaining != 0 {
            let column = remaining.trailing_zeros() as usize;
            let value = &values[row][column];
            let cofactor = &minors[columns ^ (1 << column)];
            if !value.is_zero() && !cofactor.is_zero() {
                let term = bounded_field(value.mul(cofactor)?)?;
                minor = bounded_field(if sign {
                    minor.add(&term)?
                } else {
                    minor.sub(&term)?
                })?;
            }
            remaining &= remaining - 1;
            sign = !sign;
        }
        minors.push(minor);
    }
    Ok(minors.pop().expect("the empty minor is always present"))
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
    let denominator = value.denominator();
    let numerator = value.numerator();
    let comparison = if matches!(relation, RelationOp::Eq | RelationOp::Ne) {
        numerator.clone()
    } else {
        let product = numerator.mul(denominator)?;
        if product.term_count() > MAX_FIELD_TERMS {
            return Err(ControlError::ResourceLimit {
                resource: "sign polynomial terms",
                limit: MAX_FIELD_TERMS,
            });
        }
        product
    };
    Ok(conjunction([
        RealFormula::atom(denominator.clone(), RelationOp::Ne),
        RealFormula::atom(comparison, relation),
    ]))
}

#[allow(clippy::mutable_key_type)] // DomainCondition keys are immutable; Expr caches only its hash.
pub(super) fn domain_formula(conditions: &[DomainCondition]) -> Result<RealFormula, ControlError> {
    let mut pending = conditions.iter().collect::<Vec<_>>();
    let mut seen = BTreeSet::new();
    let mut formulas = Vec::new();
    while let Some(condition) = pending.pop() {
        if !seen.insert(condition) {
            continue;
        }
        if seen.len() > MAX_SCALAR_STEPS {
            return Err(ControlError::ResourceLimit {
                resource: "source conditions",
                limit: MAX_SCALAR_STEPS,
            });
        }
        match condition {
            DomainCondition::NonZero(value) => {
                pending.extend(value.domain_conditions());
                formulas.push(field_relation(&field(value)?, RelationOp::Ne)?);
            }
            DomainCondition::Predicate { name, args } => {
                if let Some(formula) = symbol_assumption_formula(name, args)? {
                    formulas.push(formula);
                }
            }
        }
    }
    Ok(conjunction(formulas))
}

/// Sign declarations become ordinary real relations. Integrality is not a
/// semialgebraic condition, so it is rejected instead of dropped.
fn symbol_assumption_formula(
    name: &str,
    args: &[Expr],
) -> Result<Option<RealFormula>, ControlError> {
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
    Ok(Some(field_relation(&field(value)?, relation)?))
}

/// Decides that `domain` has a real point and that `condition` holds
/// throughout it, eliminating every free symbol with CAD.
pub(super) fn covers_nonempty_domain(
    domain: &RealFormula,
    condition: &RealFormula,
    limits: CadLimits,
) -> Result<bool, ControlError> {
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

fn convert(
    expression: &Expr,
    depth: usize,
    fuel: &mut usize,
    opaque: &mut impl FnMut(&Expr) -> Result<RationalFunction, ControlError>,
) -> Result<RationalFunction, ControlError> {
    if depth > MAX_SCALAR_DEPTH {
        return Err(ControlError::ResourceLimit {
            resource: "scalar nesting depth",
            limit: MAX_SCALAR_DEPTH,
        });
    }
    *fuel = fuel.checked_sub(1).ok_or(ControlError::ResourceLimit {
        resource: "scalar conversion steps",
        limit: MAX_SCALAR_STEPS,
    })?;
    let value = match expression.view() {
        ExprView::Rational(value) => RationalFunction::from_rational(value.clone()),
        ExprView::Symbol(name) => RationalFunction::variable(name.clone()),
        ExprView::Add(terms) => {
            let mut sum = RationalFunction::zero();
            for term in terms {
                sum = bounded_field(sum.add(&convert(term, depth + 1, fuel, opaque)?)?)?;
            }
            sum
        }
        ExprView::Mul(factors) => {
            let mut product = RationalFunction::one();
            for factor in factors {
                product =
                    bounded_field(product.mul(&convert(factor, depth + 1, fuel, opaque)?)?)?;
            }
            product
        }
        ExprView::Pow { base, exponent } => {
            let power = exponent
                .abs()
                .to_u32()
                .filter(|&degree| degree <= MAX_SCALAR_EXPONENT)
                .ok_or(ControlError::ResourceLimit {
                    resource: "scalar exponent magnitude",
                    limit: MAX_SCALAR_EXPONENT as usize,
                })?;
            let mut base = convert(base, depth + 1, fuel, opaque)?;
            if exponent.is_negative() {
                base = base.reciprocal()?;
            }
            return field_power(base, power);
        }
        _ => opaque(expression)?,
    };
    bounded_field(value)
}

fn field_power(
    mut base: RationalFunction,
    mut power: u32,
) -> Result<RationalFunction, ControlError> {
    let mut value = RationalFunction::one();
    while power != 0 {
        if power % 2 == 1 {
            value = bounded_field(value.mul(&base)?)?;
        }
        power >>= 1;
        if power != 0 {
            base = bounded_field(base.mul(&base)?)?;
        }
    }
    Ok(value)
}
