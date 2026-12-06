use std::collections::HashMap;

use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs::math::simplify_full;
use symrs_core::{ExactConstant, Expr, ExprView, Symbol, substitute};

use crate::rubi_runtime::{algebra, polynomial, predicates::free_of_symbol, transform};

use super::bool_expr;

pub(super) fn eval(name: &str, args: &[Expr]) -> Option<Expr> {
    match (name, args) {
        ("Head", [u]) => Some(Expr::symbol(head(u))),
        ("InverseFunctionOfLinear", [u, x]) => Some(
            inverse_of_linear(u, x.as_symbol()?)
                .cloned()
                .unwrap_or_else(|| bool_expr(false)),
        ),
        ("SubstForInverseFunction", [u, inverse, x]) => substitute_inverse(u, inverse, x),
        ("FunctionOfExponential", [u, x]) => {
            Some(ExponentialPlan::new(u, x.as_symbol()?)?.generator)
        }
        ("FunctionOfExponentialFunction", [u, x]) => {
            ExponentialPlan::new(u, x.as_symbol()?)?.substitute(u, x)
        }
        _ => None,
    }
}

fn head(u: &Expr) -> &str {
    match u.view() {
        ExprView::Function { function, .. } => function.name(),
        ExprView::Add(_) => "Plus",
        ExprView::Mul(_) => "Times",
        ExprView::Pow { .. } | ExprView::RationalPow { .. } => "Power",
        ExprView::Symbol(_) => "Symbol",
        ExprView::Rational(value) if value.is_integer() => "Integer",
        ExprView::Rational(_) => "Rational",
    }
}

fn inverse_of_linear<'a>(u: &'a Expr, x: &Symbol) -> Option<&'a Expr> {
    transform::calculus_free_q(u, &Expr::symbol(x.name())).then_some(())?;
    find_affine_inverse(u, x)
}

fn find_affine_inverse<'a>(u: &'a Expr, x: &Symbol) -> Option<&'a Expr> {
    if free_of_symbol(u, x) {
        return None;
    }
    if let ExprView::Function {
        function,
        args: [arg],
    } = u.view()
        && super::super::predicates::inverse_head(function.name(), 1)
        && polynomial::linear_q(arg, x)
    {
        return Some(u);
    }
    u.children()
        .iter()
        .find_map(|child| find_affine_inverse(child, x))
}

#[allow(clippy::mutable_key_type)] // Expr identity is immutable; only its derived hash is cached.
fn substitute_inverse(u: &Expr, inverse: &Expr, x: &Expr) -> Option<Expr> {
    let variable = x.as_symbol()?;
    if !transform::calculus_free_q(u, x) {
        return None;
    }
    let ExprView::Function {
        function,
        args: [arg],
    } = inverse.view()
    else {
        return None;
    };
    let forward = match function.name() {
        "ArcTan" => "tan",
        "ArcCot" => "cot",
        "ArcTanh" => "tanh",
        "ArcCoth" => "coth",
        _ => return None,
    };
    let (a, b) = affine(arg, variable)?;
    let coordinate = div(Expr::add([Expr::apply(forward, [x.clone()]), neg(a)]), b)?;
    substitute(
        u,
        &HashMap::from([(inverse.clone(), x.clone()), (x.clone(), coordinate)]),
    )
    .ok()
}

struct ExponentialPlan {
    generator: Expr,
    terms: Vec<(ExponentialTerm, i64)>,
}

struct ExponentialTerm {
    node: Expr,
    offset: Expr,
    slope: Expr,
    head: &'static str,
}

impl ExponentialPlan {
    fn new(u: &Expr, x: &Symbol) -> Option<Self> {
        if !transform::calculus_free_q(u, &Expr::symbol(x.name())) {
            return None;
        }
        let mut terms = Vec::new();
        ExponentialTerm::collect(u, x, &mut terms)?;
        if !terms.iter().any(|term| term.head == "exp") {
            return None;
        }
        let anchor = terms.first()?.slope.clone();
        let ratios = terms
            .iter()
            .map(|term| {
                let ratio = simplify_full(
                    &algebra::together(&div(term.slope.clone(), anchor.clone())?),
                    None,
                );
                ratio.as_rational().cloned()
            })
            .collect::<Option<Vec<_>>>()?;
        let denominator = ratios.iter().try_fold(1_i64, |scale, ratio| {
            let d = ratio.denom().to_i64()?;
            let (mut a, mut b) = (scale, d);
            while b != 0 {
                (a, b) = (b, a % b);
            }
            (scale / a).checked_mul(d).filter(|n| *n <= 256)
        })?;
        let terms = terms
            .into_iter()
            .zip(ratios)
            .map(|(term, ratio)| {
                let exponent = ratio
                    .numer()
                    .to_i64()?
                    .checked_mul(denominator / ratio.denom().to_i64()?)?;
                (exponent.unsigned_abs() <= 256).then_some((term, exponent))
            })
            .collect::<Option<Vec<_>>>()?;
        let slope = div(anchor, Expr::integer(denominator))?;
        Some(Self {
            generator: exp(Expr::mul([slope, Expr::symbol(x.name())])),
            terms,
        })
    }

    #[allow(clippy::mutable_key_type)] // Expr identity is immutable; only its derived hash is cached.
    fn substitute(self, u: &Expr, x: &Expr) -> Option<Expr> {
        let replacements = self
            .terms
            .into_iter()
            .map(|(term, exponent)| {
                let value = term.value(x, exponent)?;
                Some((term.node, value))
            })
            .collect::<Option<HashMap<_, _>>>()?;
        substitute(u, &replacements).ok()
    }
}

impl ExponentialTerm {
    fn collect(u: &Expr, x: &Symbol, terms: &mut Vec<Self>) -> Option<()> {
        if free_of_symbol(u, x) || terms.iter().any(|term| term.node == *u) {
            return Some(());
        }
        if u.as_symbol() == Some(x) {
            return None;
        }
        if let Some((head, offset, slope)) = Self::affine_power(u, x) {
            if terms.len() == 16 {
                return None;
            }
            terms.push(Self {
                node: u.clone(),
                offset,
                slope,
                head,
            });
            return Some(());
        }
        u.children()
            .iter()
            .try_for_each(|child| Self::collect(child, x, terms))
    }

    fn affine_power(u: &Expr, x: &Symbol) -> Option<(&'static str, Expr, Expr)> {
        if let ExprView::Function {
            function,
            args: [arg],
        } = u.view()
        {
            let head = match function.name() {
                "exp" | "Exp" => "exp",
                "sinh" => "sinh",
                "cosh" => "cosh",
                "tanh" => "tanh",
                "coth" => "coth",
                "sech" => "sech",
                "csch" => "csch",
                _ => return None,
            };
            let (offset, slope) = affine(arg, x)?;
            return Some((head, offset, slope));
        }
        let (base, exponent) = polynomial::power_parts(u)?;
        let (offset, slope) = affine(&exponent, x)?;
        if base == &Expr::exact_constant(ExactConstant::EulerNumber) {
            return Some(("exp", offset, slope));
        }
        let base_value = base.as_rational()?;
        if !base_value.is_positive() || base_value.is_one() {
            return None;
        }
        let log = Expr::apply("log", [base.clone()]);
        Some((
            "exp",
            Expr::mul([log.clone(), offset]),
            Expr::mul([log, slope]),
        ))
    }

    fn value(&self, x: &Expr, exponent: i64) -> Option<Expr> {
        let pos = Expr::mul([
            exp(self.offset.clone()),
            Expr::pow(x.clone(), exponent).ok()?,
        ]);
        if self.head == "exp" {
            return Some(pos);
        }
        let neg = Expr::pow(pos.clone(), -1).ok()?;
        let sum = Expr::add([pos.clone(), neg.clone()]);
        let difference = Expr::add([pos, Expr::mul([Expr::integer(-1), neg])]);
        let two = Expr::integer(2);
        match self.head {
            "sinh" => div(difference, two),
            "cosh" => div(sum, two),
            "tanh" => div(difference, sum),
            "coth" => div(sum, difference),
            "sech" => div(two, sum),
            "csch" => div(two, difference),
            _ => unreachable!("recognized exponential family"),
        }
    }
}

fn affine(u: &Expr, x: &Symbol) -> Option<(Expr, Expr)> {
    polynomial::linear_q(u, x).then(|| (polynomial::coeff(u, x, 0), polynomial::coeff(u, x, 1)))
}

fn div(a: Expr, b: Expr) -> Option<Expr> {
    Some(Expr::mul([a, Expr::pow(b, -1).ok()?]))
}

fn exp(u: Expr) -> Expr {
    if u.as_rational().is_some_and(Zero::is_zero) {
        Expr::integer(1)
    } else {
        Expr::apply("exp", [u])
    }
}

fn neg(u: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), u])
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs::math::parse_mathematica;

    #[test]
    fn inverse_substitution_does_not_replace_the_new_coordinate_twice() {
        let u = parse_mathematica("x + ArcTan[1+2*x]").unwrap();
        let x = Expr::symbol("x");
        let inverse = eval("InverseFunctionOfLinear", &[u.clone(), x.clone()]).unwrap();
        assert_eq!(
            eval("Head", std::slice::from_ref(&inverse)),
            Some(Expr::symbol("ArcTan"))
        );
        let transformed = eval("SubstForInverseFunction", &[u, inverse, x]).unwrap();
        let expected = parse_mathematica("x+(Tan[x]-1)/2").unwrap();
        assert_eq!(
            simplify_full(&transformed, None),
            simplify_full(&expected, None)
        );
    }

    #[test]
    fn commensurate_exponentials_use_a_shared_symbolic_coordinate() {
        let u = parse_mathematica("Exp[2*x]+Exp[3*x]").unwrap();
        let x = Expr::symbol("x");
        assert_eq!(
            eval("FunctionOfExponential", &[u.clone(), x.clone()]),
            Some(parse_mathematica("Exp[x]").unwrap())
        );
        assert_eq!(
            eval("FunctionOfExponentialFunction", &[u, x]),
            Some(parse_mathematica("x^2+x^3").unwrap())
        );
    }
}
