use std::collections::{BTreeSet, HashMap};

use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use symrs::math::combine_fractional_powers;
use symrs::{
    AlgebraicRewrite, Expr, ExprView, RationalFunction, RewriteRule, Symbol, differentiate,
    differentiate_with_symbolic_functions, free_symbols, rewrite_bottom_up, simplify_elementary,
    substitute, trigsimp,
};

use crate::GeometryError;

const MAX_NODES: usize = 2_048;
const MAX_DEPTH: usize = 128;
const MAX_POLYNOMIAL_TERMS: usize = 4_096;
const MAX_EXPONENT: u32 = 128;

pub(crate) fn partial(value: &Expr, coordinate: &Symbol) -> Result<Expr, GeometryError> {
    check_expression(value)?;
    normalize(differentiate_with_symbolic_functions(value, coordinate)?)
}

pub(crate) fn partial_curve(value: &Expr, parameter: &Symbol) -> Result<Expr, GeometryError> {
    check_expression(value)?;
    normalize(differentiate(value, parameter)?)
}

pub(crate) fn real_coordinate(value: &Expr) -> Result<Expr, GeometryError> {
    check_expression(value)?;
    Ok(rewrite_bottom_up(
        value,
        &ElementaryAtoms { real_roots: true },
    )?)
}

pub(crate) fn normalize(value: Expr) -> Result<Expr, GeometryError> {
    check_expression(&value)?;
    let prepared = prepare_scalar(&value)?;
    if !needs_rational_normalization(&prepared) {
        return Ok(prepared);
    }
    let mut field = ScalarField::new(&prepared);
    let rational = field.parse(&prepared)?;
    let reduced = field.restore(&rational.to_expr()?)?;
    let reduced = trigsimp(&reduced).with_conditions(prepared.domain_conditions().iter().cloned());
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

fn prepare_scalar(value: &Expr) -> Result<Expr, GeometryError> {
    let prepared = rewrite_bottom_up(value, &ElementaryAtoms { real_roots: false })?;
    let mut angles = BTreeSet::new();
    let mut normalize_powers = false;
    let mut pending = vec![&prepared];
    while let Some(node) = pending.pop() {
        match node.view() {
            ExprView::Function {
                function,
                args: [angle],
            } if function.name() == "sin" => {
                angles.insert(angle);
            }
            ExprView::Pow { base, .. } => {
                normalize_powers |= matches!(
                    base.view(),
                    ExprView::Pow { .. } | ExprView::RationalPow { .. }
                );
            }
            _ => {}
        }
        pending.extend(node.children());
    }
    let prepared = if angles.is_empty() || !has_sum(&prepared) {
        trigsimp(&prepared)
    } else {
        rewrite_bottom_up(&prepared, &PythagoreanReduction { angles })?
    };
    let prepared = if normalize_powers {
        combine_fractional_powers(&prepared, None)
    } else {
        prepared
    };
    check_expression(&prepared)?;
    Ok(prepared)
}

struct ElementaryAtoms {
    real_roots: bool,
}

impl RewriteRule for ElementaryAtoms {
    fn apply(&self, node: &Expr) -> Option<Expr> {
        if let ExprView::Pow { base, exponent } = node.view()
            && let ExprView::Mul(factors) = base.view()
            && exponent.is_negative()
            && factors
                .iter()
                .any(|factor| matches!(factor.view(), ExprView::RationalPow { .. }))
        {
            return factors
                .iter()
                .map(|factor| match factor.view() {
                    ExprView::RationalPow {
                        base,
                        exponent: power,
                    } => Expr::pow_rational(base.clone(), power * exponent),
                    _ => Expr::pow(factor.clone(), exponent.clone()),
                })
                .collect::<Result<Vec<_>, _>>()
                .ok()
                .map(Expr::mul);
        }
        let ExprView::Function {
            function,
            args: [arg],
        } = node.view()
        else {
            return None;
        };
        match function.name() {
            "sqrt" | "Sqrt"
                if self.real_roots || arg.as_rational().is_some_and(|v| !v.is_negative()) =>
            {
                Expr::pow_rational(arg.clone(), BigRational::new(1.into(), 2.into())).ok()
            }
            "sin" | "Sin" | "cos" | "Cos" | "tan" | "Tan" if free_symbols(arg).is_empty() => {
                simplify_elementary(node).ok()
            }
            _ => None,
        }
    }
}

struct PythagoreanReduction<'a> {
    angles: BTreeSet<&'a Expr>,
}

impl RewriteRule for PythagoreanReduction<'_> {
    fn apply(&self, node: &Expr) -> Option<Expr> {
        let ExprView::Pow { base, exponent } = node.view() else {
            return None;
        };
        let ExprView::Function {
            function,
            args: [angle],
        } = base.view()
        else {
            return None;
        };
        let power = exponent.to_i64()?;
        if function.name() != "cos" || !self.angles.contains(angle) || power.abs_diff(0) < 2 {
            return None;
        }
        let sin = Expr::apply("sin", [angle.clone()]);
        let square = Expr::pow(sin, 2).expect("square is defined");
        let complement = Expr::add([Expr::integer(1), negate(square)]);
        let even = Expr::pow(complement, power / 2).expect("symbolic squared cosine");
        if power % 2 == 0 {
            Some(even)
        } else {
            Some(Expr::mul([
                even,
                Expr::pow(base.clone(), power % 2).expect("symbolic cosine"),
            ]))
        }
    }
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

fn needs_rational_normalization(value: &Expr) -> bool {
    match value.view() {
        ExprView::Add(_) => true,
        ExprView::Mul(items) => items.iter().any(needs_rational_normalization),
        ExprView::Pow { base, exponent } => {
            exponent.is_negative()
                || matches!(base.view(), ExprView::Mul(_))
                || needs_rational_normalization(base)
        }
        _ => false,
    }
}

fn combine(
    a: &RationalFunction,
    b: &RationalFunction,
    add: bool,
) -> Result<RationalFunction, GeometryError> {
    let (a_num, a_den) = (a.numerator(), a.denominator());
    let (b_num, b_den) = (b.numerator(), b.denominator());
    let (an, ad) = (a_num.term_count(), a_den.term_count());
    let (bn, bd) = (b_num.term_count(), b_den.term_count());
    if add && a_den == b_den {
        check_term_products(an + bn)?;
        return Ok(RationalFunction::new(a_num + b_num, a_den.clone())?);
    }
    let pairs = if add { an * bd + ad * bn } else { an * bn };
    if pairs.max(ad * bd) <= MAX_POLYNOMIAL_TERMS {
        return Ok(if add { a.add(b)? } else { a.mul(b)? });
    }
    if add {
        let ratio = RationalFunction::new(a_den.clone(), b_den.clone())?;
        let (left, right) = (ratio.denominator(), ratio.numerator());
        check_term_products(
            (an * left.term_count() + bn * right.term_count()).max(ad * left.term_count()),
        )?;
        let numerator = a_num
            .mul(left)
            .map_err(symrs::RationalFunctionError::from)?
            + b_num
                .mul(right)
                .map_err(symrs::RationalFunctionError::from)?;
        let denominator = a_den
            .mul(left)
            .map_err(symrs::RationalFunctionError::from)?;
        return Ok(RationalFunction::new(numerator, denominator)?);
    }
    let left = RationalFunction::new(a_num.clone(), b_den.clone())?;
    let right = RationalFunction::new(b_num.clone(), a_den.clone())?;
    check_term_products(
        (left.numerator().term_count() * right.numerator().term_count())
            .max(left.denominator().term_count() * right.denominator().term_count()),
    )?;
    Ok(left.mul(&right)?)
}

fn check_term_products(pairs: usize) -> Result<(), GeometryError> {
    if pairs > MAX_POLYNOMIAL_TERMS {
        return Err(GeometryError::Limit {
            resource: "scalar polynomial term products",
            limit: MAX_POLYNOMIAL_TERMS,
        });
    }
    Ok(())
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
