//! Products in the basis S' = C, C' = d S, C² = 1 + d S² (d = ±1).

use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_core::check_cancelled;

use super::chain;
use crate::math::differentiate;
use crate::{DomainCondition, Expr, ExprView, Symbol, exp};

pub(super) fn integrate(factors: &[Expr], variable: &Symbol) -> Option<Expr> {
    let mut basis = None;
    let mut m = BigInt::zero();
    let mut n = BigInt::zero();
    let mut guards = Vec::new();
    let mut rest = Vec::new();
    let mut exponential = None;
    for factor in factors {
        check_cancelled().ok()?;
        if !factor.may_contain_symbol(variable) {
            rest.push(factor);
            continue;
        }
        let (base, power) = match factor.view() {
            ExprView::Pow { base, exponent } => (base, exponent.clone()),
            _ => (factor, BigInt::one()),
        };
        let ExprView::Function {
            function,
            args: [u],
        } = base.view()
        else {
            rest.push(factor);
            continue;
        };
        let head = function.name();
        if matches!(head, "exp" | "Exp") && power.is_one() && exponential.is_none() {
            exponential = Some(u);
            continue;
        }
        let (dm, dn): (i32, i32) = match head.strip_suffix('h').unwrap_or(head) {
            "sin" | "Sin" => (1, 0),
            "cos" | "Cos" => (0, 1),
            "tan" | "Tan" => (1, -1),
            "cot" | "Cot" => (-1, 1),
            "sec" | "Sec" => (0, -1),
            "csc" | "Csc" => (-1, 0),
            _ => {
                rest.push(factor);
                continue;
            }
        };
        let hyperbolic = head.ends_with('h');
        let waves = basis.get_or_insert_with(|| Waves::new(u, hyperbolic));
        if waves.angle != u || (waves.d == 1) != hyperbolic {
            return None;
        }
        // A pole is a property of the original factor, even if its power
        // cancels on conversion to S and C (e.g. sec(u) cos(u)).
        if dm < 0 {
            guards.push(DomainCondition::NonZero(waves.s.clone()));
        }
        if dn < 0 {
            guards.push(DomainCondition::NonZero(waves.c.clone()));
        }
        m += &power * dm;
        n += power * dn;
    }
    let waves = basis?;
    let value = if let Some(v) = exponential {
        let mut scale = rest
            .into_iter()
            .map(|f| chain::constant(f, variable))
            .collect::<Option<Vec<_>>>()?;
        scale.push(waves.exponential(v, &m, &n, variable)?);
        Expr::mul(scale)
    } else {
        chain::pull_back(waves.angle, rest.into_iter(), variable, || {
            waves.powers(m, n)
        })?
    };
    Some(value.with_conditions(guards))
}

struct Waves<'a> {
    angle: &'a Expr,
    s: Expr,
    c: Expr,
    d: i64,
}

impl<'a> Waves<'a> {
    fn new(angle: &'a Expr, hyperbolic: bool) -> Self {
        let (s, c, d) = if hyperbolic {
            ("sinh", "cosh", 1)
        } else {
            ("sin", "cos", -1)
        };
        Self {
            angle,
            s: Expr::apply(s, [angle.clone()]),
            c: Expr::apply(c, [angle.clone()]),
            d,
        }
    }

    // Invert D on exp(v) · span(S, C). Its determinant is a² − d b²
    // for constant rates a = Dv and b = Du.
    fn exponential(&self, v: &Expr, m: &BigInt, n: &BigInt, variable: &Symbol) -> Option<Expr> {
        let (wave, slope) = if m.is_one() && n.is_zero() {
            (&self.s, self.c.clone())
        } else if m.is_zero() && n.is_one() {
            (&self.c, self.d * &self.s)
        } else {
            return None;
        };
        let rate = |arg| chain::constant(&differentiate(arg, variable).ok()?, variable);
        let a = rate(v)?;
        let b = rate(self.angle)?;
        let det = a.pow_i64(2).ok()? - self.d * b.pow_i64(2).ok()?;
        (exp(v) * (a * wave - b * slope)).div(&det).ok()
    }

    fn powers(&self, m: BigInt, n: BigInt) -> Option<Expr> {
        // A spare C du or S du turns the other powers into a finite Laurent polynomial.
        if n.is_positive() && n.is_odd() {
            return binomial(&self.s, m, n / 2, self.d);
        }
        if m.is_positive() && m.is_odd() {
            let pairs: BigInt = m / 2;
            let sign = if pairs.is_odd() { -1 } else { self.d };
            return Some(sign * binomial(&self.c, n, pairs, -1)?);
        }
        if m.is_odd() || n.is_odd() {
            return None;
        }
        self.even_powers(m, n)
    }

    // D(S^(m+1) C^(n+1)) / (S^m C^n) = (m+1) + d (m+n+2) S²
    //                                   = −(n+1) + (m+n+2) C².
    // Move one even index two steps towards zero, clearing poles first.
    fn even_powers(&self, mut m: BigInt, mut n: BigInt) -> Option<Expr> {
        let mut terms = Vec::new();
        let mut weight = BigRational::one();
        while !m.is_zero() || !n.is_zero() {
            check_cancelled().ok()?;
            let sum = &m + &n;
            let (i, j, divisor, carry): (BigInt, BigInt, BigInt, BigInt) = if m.is_negative() {
                m += 2_i32;
                (&m - 1_i32, &n + 1_i32, &m - 1_i32, -self.d * (sum + 2_i32))
            } else if n.is_negative() {
                n += 2_i32;
                (&m + 1_i32, &n - 1_i32, 1_i32 - &n, -(sum + 2_i32))
            } else if m.is_positive() {
                m -= 2_i32;
                (&m + 1_i32, &n + 1_i32, self.d * sum, -(&m + 1_i32))
            } else {
                n -= 2_i32;
                (BigInt::one(), &n + 1_i32, sum, &n + 1_i32)
            };
            weight /= divisor;
            terms.push(
                Expr::from_normalized_rational(weight.clone())
                    * Expr::pow(self.s.clone(), i).ok()?
                    * Expr::pow(self.c.clone(), j).ok()?,
            );
            if carry.is_zero() {
                return Some(Expr::add(terms));
            }
            weight *= carry;
        }
        terms.push(Expr::from_normalized_rational(weight) * self.angle);
        Some(Expr::add(terms))
    }
}

// Integrate z^k (1 + sign z²)^r, including the z^-1 term on either real chart.
fn binomial(z: &Expr, mut k: BigInt, r: BigInt, sign: i64) -> Option<Expr> {
    let mut terms = Vec::new();
    let mut coefficient = BigInt::one();
    let mut j = BigInt::zero();
    loop {
        check_cancelled().ok()?;
        terms.push(Expr::integer(coefficient.clone()) * chain::integer_power(z.clone(), &k)?);
        if j == r {
            break;
        }
        coefficient *= sign * (&r - &j);
        j += 1;
        coefficient /= &j;
        k += 2;
    }
    Some(Expr::add(terms))
}
