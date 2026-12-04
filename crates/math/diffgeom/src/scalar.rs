use std::collections::{BTreeSet, HashMap};

use num_traits::{Signed, ToPrimitive, Zero};
use symrs::{
    AlgebraicRewrite, Expr, ExprView, RationalFunction, Symbol, differentiate, free_symbols,
    substitute, trigsimp,
};

use crate::GeometryError;

const MAX_NODES: usize = 2_048;
const MAX_DEPTH: usize = 128;
const MAX_POLYNOMIAL_TERMS: usize = 4_096;
const MAX_EXPONENT: u32 = 128;

pub(crate) fn partial(value: &Expr, coordinate: &Symbol) -> Result<Expr, GeometryError> {
    check_expression(value)?;
    normalize(differentiate(value, coordinate)?)
}

pub(crate) fn normalize(value: Expr) -> Result<Expr, GeometryError> {
    check_expression(&value)?;
    if !has_sum(&value) {
        return Ok(value);
    }
    let trig = trigsimp(&value);
    if !has_sum(&trig) {
        return Ok(trig);
    }
    let mut field = ScalarField::new(&trig);
    let rational = field.parse(&trig)?;
    let reduced = field.restore(&rational.to_expr()?)?;
    let reduced = trigsimp(&reduced).with_conditions(value.domain_conditions().iter().cloned());
    check_expression(&reduced)?;
    Ok(reduced)
}

pub(crate) fn scale(value: Expr, numerator: i64, denominator: i64) -> Expr {
    Expr::mul([
        Expr::rational(numerator, denominator).expect("nonzero constant denominator"),
        value,
    ])
}

pub(crate) fn negate(value: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), value])
}

pub(crate) fn is_zero(value: &Expr) -> bool {
    value.as_rational().is_some_and(Zero::is_zero)
}

pub(crate) fn check_expression(value: &Expr) -> Result<(), GeometryError> {
    if value.node_count() > MAX_NODES {
        return Err(GeometryError::Limit {
            resource: "scalar expression nodes",
            limit: MAX_NODES,
        });
    }
    let mut pending = vec![(value, 1)];
    let mut visits = 0;
    while let Some((node, depth)) = pending.pop() {
        if depth > MAX_DEPTH {
            return Err(GeometryError::Limit {
                resource: "scalar expression depth",
                limit: MAX_DEPTH,
            });
        }
        visits += 1;
        if visits > MAX_NODES * 8 {
            return Err(GeometryError::Limit {
                resource: "expanded scalar expression nodes",
                limit: MAX_NODES * 8,
            });
        }
        pending.extend(node.children().iter().map(|child| (child, depth + 1)));
    }
    Ok(())
}

struct ScalarField {
    occupied: BTreeSet<Symbol>,
    atoms: HashMap<Expr, Expr>,
    names: HashMap<Expr, Expr>,
    serial: usize,
}

impl ScalarField {
    fn new(value: &Expr) -> Self {
        Self {
            occupied: free_symbols(value),
            atoms: HashMap::new(),
            names: HashMap::new(),
            serial: 0,
        }
    }

    fn parse(&mut self, value: &Expr) -> Result<RationalFunction, GeometryError> {
        match value.view() {
            ExprView::Rational(value) => Ok(RationalFunction::from_rational(value.clone())),
            ExprView::Symbol(symbol) => Ok(RationalFunction::variable(symbol.clone())),
            ExprView::Add(terms) | ExprView::Mul(terms) => {
                let add = matches!(value.view(), ExprView::Add(_));
                let mut terms = terms.iter();
                let mut result =
                    self.parse(terms.next().expect("commutative node has operands"))?;
                for term in terms {
                    let next = self.parse(term)?;
                    result = combine(&result, &next, add)?;
                }
                Ok(result)
            }
            ExprView::Pow { base, exponent } => {
                let magnitude = exponent
                    .abs()
                    .to_u32()
                    .filter(|power| *power <= MAX_EXPONENT)
                    .ok_or(GeometryError::Limit {
                        resource: "scalar power",
                        limit: MAX_EXPONENT as usize,
                    })?;
                let base = self.parse(base)?;
                let base = if exponent.is_negative() {
                    base.reciprocal()?
                } else {
                    base
                };
                field_power(base, magnitude)
            }
            ExprView::Function { .. } | ExprView::RationalPow { .. } => {
                let atom = self.atom(value)?;
                Ok(RationalFunction::variable(atom))
            }
        }
    }

    fn restore(&self, value: &Expr) -> Result<Expr, GeometryError> {
        Ok(substitute(value, &self.names)?)
    }

    fn atom(&mut self, value: &Expr) -> Result<Symbol, GeometryError> {
        let value = AlgebraicRewrite.simplify(value, &[], 0)?.expression;
        if let Some(atom) = self.atoms.get(&value) {
            return Ok(atom.as_symbol().expect("formal atom is a symbol").clone());
        }
        loop {
            let expr = Expr::symbol(format!("__diffgeom_atom_{}", self.serial));
            self.serial += 1;
            let symbol = expr.as_symbol().expect("constructed symbol").clone();
            if self.occupied.insert(symbol.clone()) {
                self.atoms.insert(value.clone(), expr.clone());
                self.names.insert(expr, value);
                return Ok(symbol);
            }
        }
    }
}

fn has_sum(value: &Expr) -> bool {
    match value.view() {
        ExprView::Add(_) => true,
        ExprView::Mul(items) => items.iter().any(has_sum),
        ExprView::Pow { base, .. } => has_sum(base),
        _ => false,
    }
}

fn combine(
    a: &RationalFunction,
    b: &RationalFunction,
    add: bool,
) -> Result<RationalFunction, GeometryError> {
    let (an, ad) = (a.numerator().term_count(), a.denominator().term_count());
    let (bn, bd) = (b.numerator().term_count(), b.denominator().term_count());
    let numerator = if add { an * bd + ad * bn } else { an * bn };
    if numerator.max(ad * bd) > MAX_POLYNOMIAL_TERMS {
        return Err(GeometryError::Limit {
            resource: "scalar polynomial term products",
            limit: MAX_POLYNOMIAL_TERMS,
        });
    }
    Ok(if add { a.add(b)? } else { a.mul(b)? })
}

fn field_power(
    mut base: RationalFunction,
    mut power: u32,
) -> Result<RationalFunction, GeometryError> {
    let mut product = RationalFunction::one();
    while power != 0 {
        if power & 1 == 1 {
            product = combine(&product, &base, false)?;
        }
        power >>= 1;
        if power != 0 {
            base = combine(&base, &base, false)?;
        }
    }
    Ok(product)
}
