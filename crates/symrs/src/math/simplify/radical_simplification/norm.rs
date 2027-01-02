//! Invert the denominator in a triangular quotient by monic root relations.
//! All coefficient arithmetic remains exact over the original parameters.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs_algebra::parametric::sparse::{join_variable, split_variable};
use symrs_algebra::{ParametricPolynomial, Polynomial, RationalFunction};
use symrs_core::{Expr, ExprView, Symbol, check_cancelled};

use super::super::{AtomTable, map_rational};
use super::{
    half, power_normalization::insert_coprime, rational_floor, rewrite_bottom_up, square_root,
};

pub(super) fn rationalize(expr: &Expr) -> Option<Expr> {
    match expr.view() {
        ExprView::Pow { base, exponent } if exponent.is_negative() => {
            Expr::pow(Tower::invert(base)?, -exponent).ok()
        }
        ExprView::RationalPow { base, exponent } if exponent.is_negative() => {
            // The integer factor may itself have a radical denominator.
            let floor = rational_floor(exponent);
            let tail = exponent - BigRational::from_integer(floor.clone());
            let head = match Tower::invert(base) {
                Some(inverse) => Expr::pow(inverse, -floor).ok()?,
                None => Expr::pow(base.clone(), floor).ok()?,
            };
            Some(Expr::mul([
                head,
                Expr::pow_rational(base.clone(), tail).ok()?,
            ]))
        }
        _ => None,
    }
}

/// Split only shared rational factors, using gcds rather than full integer
/// factorization. For example ∛4 and ∛2 then use one generator, avoiding
/// both spurious zero norms and unreduced products of dependent roots.
fn share_generators(value: &Expr) -> Option<Expr> {
    let mut basis = BTreeSet::new();
    for node in value.subexprs() {
        check_cancelled().ok()?;
        if let Some((base, _)) = radical(node)
            && let Some(q) = base.as_rational()
        {
            insert_coprime(&mut basis, q.numer().abs());
            insert_coprime(&mut basis, q.denom().clone());
        }
    }
    if basis.is_empty() {
        return Some(value.clone());
    }
    Some(rewrite_bottom_up(value, |node| {
        let (base, exponent) = radical(node)?;
        let q = base.as_rational()?;
        if q.is_zero() || (q.is_integer() && basis.contains(q.numer())) {
            return None;
        }
        let mut factors = Vec::new();
        if q.is_negative() {
            if !matches!(node.view(), ExprView::RationalPow { .. }) {
                return None;
            }
            if exponent.numer().is_odd() {
                factors.push(Expr::integer(-1));
            }
        }
        for (mut part, sign) in [(q.numer().abs(), 1), (q.denom().clone(), -1)] {
            for g in &basis {
                if part.is_one() {
                    break;
                }
                check_cancelled().ok()?;
                let mut count = 0u32;
                while part.is_multiple_of(g) {
                    check_cancelled().ok()?;
                    part /= g;
                    count = count.checked_add(1)?;
                }
                if count != 0 {
                    let power = &exponent * (BigInt::from(count) * sign);
                    factors.push(Expr::pow_rational(Expr::integer(g.clone()), power).ok()?);
                }
            }
        }
        Some(Expr::mul(factors))
    }))
}

struct Tower {
    atoms: AtomTable,
    roots: Vec<Root>,
    degrees: BTreeMap<Expr, BigInt>,
    generators: HashMap<Expr, Expr>,
}

impl Tower {
    fn invert(denominator: &Expr) -> Option<Expr> {
        let value = share_generators(&denominator.without_conditions())?;
        let mut tower = Tower::new(&value)?;
        let formal = tower.encode(&value)?;
        let fraction = RationalFunction::from_expr_algebraic(&formal).ok()?;
        let mut numerator = fraction.denominator().clone();
        let mut divisor = tower.reduce(fraction.numerator().clone())?;
        let mut safe_specialization = true;
        for root in tower.roots.iter().rev() {
            check_cancelled().ok()?;
            let coefficients = split_variable::<u32>(&divisor, &root.symbol).ok()?;
            if coefficients.keys().all(|&power| power == 0) {
                continue;
            }
            // A monomial has the same zeros at all conjugates. For an odd
            // binomial a vanishing conjugate must have a real phase ratio,
            // necessarily +1. Otherwise a parameter can kill a conjugate alone.
            safe_specialization &=
                coefficients.len() == 1 || (root.degree % 2 == 1 && coefficients.len() == 2);
            let inverse = root.inverse(&divisor)?;
            numerator = tower.reduce(numerator.mul(inverse.numerator()).ok()?)?;
            divisor = tower.reduce(inverse.denominator().clone())?;
        }
        if divisor.is_zero() || (!safe_specialization && divisor.to_expr().as_rational().is_none())
        {
            return None;
        }
        // Replay the identity in the full quotient, independently of the
        // univariate Euclidean steps (which treated lower generators as free).
        let product = tower.reduce(numerator.mul(fraction.numerator()).ok()?)?;
        let expected = tower.reduce(divisor.mul(fraction.denominator()).ok()?)?;
        if product.to_expr() != expected.to_expr() {
            return None;
        }
        let result = if let Some(scalar) = divisor.to_expr().as_rational() {
            let factor =
                Polynomial::from_expr(&Expr::from_normalized_rational(scalar.recip())).ok()?;
            numerator.mul(&factor).ok()?.to_expr()
        } else {
            RationalFunction::new(numerator, divisor)
                .ok()?
                .to_expr()
                .ok()?
        };
        // The original negative power supplies its own NonZero guard; do not
        // retain intermediate field divisions or formal auxiliary variables.
        Some(tower.atoms.restore(&result).ok()?.without_conditions())
    }

    fn new(value: &Expr) -> Option<Self> {
        let mut degrees = BTreeMap::new();
        for node in value.subexprs() {
            check_cancelled().ok()?;
            if let Some((base, power)) = radical(node) {
                let degree = degrees.entry(base.clone()).or_insert_with(BigInt::one);
                *degree = degree.lcm(power.denom());
            }
        }
        if degrees.is_empty() {
            return None;
        }
        let mut atoms = AtomTable::default();
        atoms.reserve(value.free_symbols_iter().cloned());
        Some(Self {
            atoms,
            roots: Vec::new(),
            degrees,
            generators: HashMap::new(),
        })
    }

    fn encode(&mut self, value: &Expr) -> Option<Expr> {
        map_rational(value, |node| {
            if node.as_symbol().is_some() {
                return Ok(node.clone());
            }
            let (base, power) = radical(node).ok_or(())?;
            let degree = self.degrees[base].clone();
            let exponent = power.numer() * (&degree / power.denom());
            let symbol = if let Some(symbol) = self.generators.get(base) {
                symbol.clone()
            } else {
                let radicand = self.encode(base).ok_or(())?;
                let generator = if exponent.is_one() {
                    node.clone()
                } else {
                    Expr::pow_rational(base.clone(), BigRational::new(1.into(), degree.clone()))
                        .map_err(|_| ())?
                };
                let symbol = self.atoms.intern(&generator);
                self.generators.insert(base.clone(), symbol.clone());
                self.roots.push(Root {
                    symbol: symbol.as_symbol().ok_or(())?.clone(),
                    degree: degree.to_u32().ok_or(())?,
                    radicand: Polynomial::from_expr(&radicand.without_conditions())
                        .map_err(|_| ())?,
                });
                symbol
            };
            Expr::pow(symbol, exponent).map_err(|_| ())
        })
        .ok()
    }

    fn reduce(&self, mut value: Polynomial) -> Option<Polynomial> {
        for root in self.roots.iter().rev() {
            check_cancelled().ok()?;
            let Ok(axis) = value.variables().binary_search(&root.symbol) else {
                continue;
            };
            if value.terms().all(|(powers, _)| powers[axis] < root.degree) {
                continue;
            }
            let mut reduced = BTreeMap::new();
            for (power, coefficient) in split_variable::<u32>(&value, &root.symbol).ok()? {
                let quotient = power / root.degree;
                let mut term = coefficient;
                if quotient != 0 {
                    let factor = RationalFunction::from_polynomial(root.radicand.clone())
                        .pow(quotient)
                        .ok()?
                        .to_polynomial()
                        .ok()?;
                    term = term.mul(&factor).ok()?;
                }
                let slot = reduced
                    .entry(power % root.degree)
                    .or_insert_with(Polynomial::zero);
                *slot = slot.add(&term);
            }
            value = join_variable(reduced, &root.symbol).ok()?;
        }
        Some(value)
    }
}

struct Root {
    symbol: Symbol,
    degree: u32,
    radicand: Polynomial,
}

impl Root {
    fn inverse(&self, divisor: &Polynomial) -> Option<RationalFunction> {
        let power = Expr::pow(Expr::symbol(self.symbol.clone()), self.degree).ok()?;
        let equation = Expr::add([power, -self.radicand.to_expr()]);
        let modulus = ParametricPolynomial::from_expr(&equation, &self.symbol).ok()?;
        let element = ParametricPolynomial::from_polynomial(divisor, &self.symbol).ok()?;
        let inverse = element.inverse_mod(&modulus).ok()??;
        RationalFunction::from_expr_algebraic(&inverse.to_expr().ok()?).ok()
    }
}

fn radical(node: &Expr) -> Option<(&Expr, BigRational)> {
    match node.view() {
        ExprView::RationalPow { base, exponent } => Some((base, exponent.clone())),
        ExprView::Function {
            function,
            args: [base, power],
        } if function.name() == "real_power" => {
            let exponent = power.as_rational()?;
            (!exponent.is_integer()).then(|| (base, exponent.clone()))
        }
        _ => {
            let (_, base) = square_root(node)?;
            if base.as_rational().is_some_and(|q| !q.is_positive())
                || base.free_symbols_iter().next().is_some()
            {
                return None;
            }
            Some((base, half()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{presentation::enclosure, radsimp};
    use super::*;
    use symrs_algebra::BinaryPrecision;
    use symrs_algebra::ball::{BallEvalLimits, RealBall, evaluate_expr};
    use symrs_core::DomainCondition;

    fn root(base: i32, index: i32) -> Expr {
        Expr::pow_rational(
            Expr::integer(base),
            BigRational::new(1.into(), index.into()),
        )
        .unwrap()
    }

    fn verify(denominator: Expr) -> Expr {
        let source = Expr::pow(denominator.clone(), -1).unwrap();
        let inverse = radsimp(&source);
        assert_ne!(inverse, source, "unchanged: {source}");
        assert!(
            inverse.domain_conditions().is_empty(),
            "unexpected guards: {inverse}"
        );
        let bare = inverse.without_conditions();
        assert!(
            bare.subexprs().all(
                |n| !matches!(n.view(), ExprView::Pow { exponent, .. } if exponent.is_negative())
            ),
            "{bare}"
        );
        let residual = Expr::add([Expr::mul([bare.clone(), denominator]), Expr::integer(-1)])
            .without_conditions();
        let reduced = share_generators(&residual).unwrap();
        let mut tower = Tower::new(&reduced).unwrap();
        let polynomial = Polynomial::from_expr(&tower.encode(&reduced).unwrap()).unwrap();
        assert!(tower.reduce(polynomial).unwrap().is_zero());
        let ball = enclosure(&residual, 192).unwrap();
        assert!(
            ball.contains_zero() && ball.width() < BigRational::new(1.into(), BigInt::one() << 150)
        );
        bare
    }

    #[test]
    fn inverts_mixed_dependent_and_high_degree_generators() {
        verify(Expr::add([root(2, 2), root(3, 2), root(5, 2)]));
        assert_eq!(
            verify(Expr::add([Expr::integer(1), root(2, 3), root(4, 3)])),
            Expr::add([root(2, 3), Expr::integer(-1)])
        );
        verify(Expr::add([root(2, 4), Expr::integer(-1)]));
        verify(Expr::add([root(2, 2), root(2, 3), Expr::integer(2)]));
        verify(Expr::add([root(3, 11), Expr::integer(1)]));
        verify(Expr::add([root(2, 3), root(3, 2), Expr::integer(1)]));
        let nested = Expr::pow_rational(Expr::add([root(5, 2), Expr::integer(3)]), half()).unwrap();
        verify(Expr::add([nested, root(2, 2)]));
    }

    #[test]
    fn odd_symbolic_norm_preserves_the_original_pole() {
        let [a, x, y] = ["a", "x", "y"].map(Expr::symbol);
        let r = Expr::pow_rational(y.clone(), BigRational::new(1.into(), 3.into())).unwrap();
        let denominator = Expr::add([x.clone(), r.clone()]);
        let source = Expr::mul([a.clone(), Expr::pow(denominator.clone(), -1).unwrap()]);
        let result = radsimp(&source);
        assert_eq!(result.domain_conditions(), source.domain_conditions());
        assert!(
            result
                .domain_conditions()
                .contains(&DomainCondition::NonZero(denominator.without_conditions()))
        );
        let norm = Expr::add([Expr::pow(x.clone(), 3).unwrap(), y]);
        let numerator = Expr::add([
            Expr::pow(x.clone(), 2).unwrap(),
            -Expr::mul([x, r.clone()]),
            Expr::pow(r, 2).unwrap(),
        ]);
        let expected = Expr::mul([a, numerator, Expr::pow(norm, -1).unwrap()]);
        assert_eq!(result.without_conditions(), expected.without_conditions());
        let p = BinaryPrecision::new(192).unwrap();
        for (u, v) in [(2, -3), (-7, 1), (3, 0), (2, -8)] {
            let bindings = BTreeMap::from(
                [("a", 5), ("x", u), ("y", v)]
                    .map(|(key, n)| (Symbol::new(key), RealBall::from_integer(n, p))),
            );
            let eval = |e| evaluate_expr(e, p, &bindings, BallEvalLimits::unbounded());
            if u * u * u == -v {
                assert!(eval(&result).is_err());
            } else {
                assert!(eval(&source).unwrap().overlaps(&eval(&result).unwrap()));
            }
        }
    }
}
