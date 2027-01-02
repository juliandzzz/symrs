//! Real square roots in a multiquadratic field. A square class is represented
//! by its positive square-free integer, so products reduce by one gcd.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs_algebra::ntheory::try_factor_int;
use symrs_core::{Expr, ExprView, check_cancelled};

use super::{SquareRoot, half, is_negative, scale, square_root};

pub(super) fn denest(node: &Expr) -> Option<Expr> {
    let (style, radicand) = square_root(node)?;
    let ExprView::Add(terms) = radicand.view() else {
        return None;
    };
    if let Some(value) = Sum::parse(radicand) {
        return Some(value.positive_root()?.emit(style));
    }
    split_nested(terms, style)
}

/// Separate a nested generator t = sqrt(C) over the flat field. For
/// X = A + Bt the two squares are (A ± sqrt(A² − B²C))/2. The larger
/// component is always positive; only the sign of B needs resolving.
fn split_nested(terms: &[Expr], style: SquareRoot<'_>) -> Option<Expr> {
    let mut a = Sum::default();
    let mut b = Sum::default();
    let mut generator = None;
    for term in terms {
        check_cancelled().ok()?;
        let factors = match term.view() {
            ExprView::Mul(factors) => factors,
            _ => std::slice::from_ref(term),
        };
        let mut coefficient = Sum::constant(BigRational::one());
        let mut dependent = false;
        for factor in factors {
            if let Some(value) = Sum::parse(factor) {
                coefficient = coefficient.mul(&value)?;
            } else {
                let (_, base) = square_root(factor)?;
                if dependent || *generator.get_or_insert(base) != base {
                    return None;
                }
                dependent = true;
            }
        }
        if dependent {
            b.add(&coefficient);
        } else {
            a.add(&coefficient);
        }
    }
    let c = Sum::parse(generator?)?;
    if b.0.is_empty() || c.0.is_empty() || c.negative()? || a.negative()? {
        return None;
    }
    let delta = a.mul(&a)?.minus(b.mul(&b)?.mul(&c)?).positive_root()?;
    let (upper, lower) = a.halves(delta);
    let u = upper.root_expr(style)?;
    let v = lower.root_expr(style)?;
    Some(Expr::add([u, if b.negative()? { -v } else { v }]))
}

#[derive(Clone, Default, PartialEq, Eq)]
struct Sum(BTreeMap<BigInt, BigRational>);

impl Sum {
    fn parse(node: &Expr) -> Option<Self> {
        check_cancelled().ok()?;
        match node.view() {
            ExprView::Rational(q) => Some(Self::constant(q.clone())),
            ExprView::Add(terms) => {
                let mut sum = Self::default();
                for term in terms {
                    sum.add(&Self::parse(term)?);
                }
                Some(sum)
            }
            ExprView::Mul(factors) => {
                let mut product = Self::constant(BigRational::one());
                for factor in factors {
                    product = product.mul(&Self::parse(factor)?)?;
                }
                Some(product)
            }
            ExprView::Pow { base, exponent } => {
                let mut power = Self::parse(base)?;
                let mut n = exponent.to_u32()?;
                let mut result = Self::constant(BigRational::one());
                while n != 0 {
                    if n % 2 == 1 {
                        result = result.mul(&power)?;
                    }
                    n /= 2;
                    if n != 0 {
                        power = power.mul(&power)?;
                    }
                }
                Some(result)
            }
            _ => Self::rational_root(square_root(node)?.1.as_rational()?),
        }
    }

    fn constant(q: BigRational) -> Self {
        let mut result = Self::default();
        result.insert(BigInt::one(), q);
        result
    }

    fn rational_root(q: &BigRational) -> Option<Self> {
        if q.is_negative() {
            return None;
        }
        if q.is_zero() {
            return Some(Self::default());
        }
        let integer = q.numer() * q.denom();
        let root = integer.sqrt();
        if &root * &root == integer {
            return Some(Self::constant(BigRational::new(root, q.denom().clone())));
        }
        let mut coefficient = BigInt::one();
        let mut class = BigInt::one();
        for (prime, count) in try_factor_int(integer.magnitude()).ok()? {
            let prime = BigInt::from(prime);
            coefficient *= prime.pow(count / 2);
            if count % 2 == 1 {
                class *= prime;
            }
        }
        Some(Self(BTreeMap::from([(
            class,
            BigRational::new(coefficient, q.denom().clone()),
        )])))
    }

    /// Flip one prime p. Write X=A+B with A invariant and B anti-invariant.
    /// If X=Y² for a flat Y, then |Y σ(Y)| lies in the lower field: the
    /// support of Y is a single coset of the square classes generated by X.
    fn positive_root(&self) -> Option<Self> {
        check_cancelled().ok()?;
        let Some((class, q)) = self.0.last_key_value() else {
            return Some(Self::default());
        };
        if class.is_one() {
            return Self::rational_root(q);
        }
        let prime = BigInt::from(try_factor_int(class.magnitude()).ok()?.into_keys().next()?);
        let mut a = Self::default();
        let mut b = Self::default();
        let mut support = BigInt::one();
        for (key, q) in &self.0 {
            support = support.lcm(key);
            let part = if key.is_multiple_of(&prime) {
                &mut b
            } else {
                &mut a
            };
            part.0.insert(key.clone(), q.clone());
        }
        if a.0.is_empty() || a.negative()? {
            return None;
        }
        let norm = a.mul(&a)?.minus(b.mul(&b)?);
        let delta = norm.positive_root()?;
        let lower_support = support / prime;
        if delta.0.keys().any(|d| !lower_support.is_multiple_of(d)) {
            return None;
        }
        let (upper, lower) = a.halves(delta);
        let mut u = upper.positive_root()?;
        let v = lower.positive_root()?;
        if b.negative()? {
            u = u.minus(v);
        } else {
            u.add(&v);
        }
        (u.mul(&u)? == *self).then_some(u)
    }

    fn halves(mut self, delta: Self) -> (Self, Self) {
        let mut lower = self.clone().minus(delta.clone());
        self.add(&delta);
        for coefficient in self.0.values_mut().chain(lower.0.values_mut()) {
            *coefficient *= half();
        }
        (self, lower)
    }

    fn root_expr(&self, style: SquareRoot<'_>) -> Option<Expr> {
        if let Some(root) = self.positive_root() {
            return Some(root.emit(style));
        }
        if self.negative()? {
            return None;
        }
        let value = self.emit(style);
        match style {
            SquareRoot::Function(name) => Some(Expr::apply(name, [value])),
            SquareRoot::RationalPower => Expr::pow_rational(value, half()).ok(),
        }
    }

    fn negative(&self) -> Option<bool> {
        if self.0.is_empty() {
            return Some(false);
        }
        is_negative(&self.emit(SquareRoot::RationalPower))
    }

    fn emit(&self, style: SquareRoot<'_>) -> Expr {
        Expr::add(self.0.iter().map(|(class, coefficient)| {
            scale(
                &style.build(BigRational::from_integer(class.clone())),
                coefficient.clone(),
            )
        }))
    }

    fn mul(&self, rhs: &Self) -> Option<Self> {
        let mut product = Self::default();
        for (left, a) in &self.0 {
            for (right, b) in &rhs.0 {
                check_cancelled().ok()?;
                let common = left.gcd(right);
                product.insert((left / &common) * (right / &common), a * b * common);
            }
        }
        Some(product)
    }

    fn add(&mut self, rhs: &Self) {
        for (class, q) in &rhs.0 {
            self.insert(class.clone(), q.clone());
        }
    }

    fn minus(mut self, rhs: Self) -> Self {
        for (class, q) in rhs.0 {
            self.insert(class, -q);
        }
        self
    }

    fn insert(&mut self, class: BigInt, coefficient: BigRational) {
        let slot = self.0.entry(class.clone()).or_default();
        *slot += coefficient;
        if slot.is_zero() {
            self.0.remove(&class);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{presentation::enclosure, sqrtdenest};
    use super::*;

    fn root(base: Expr) -> Expr {
        Expr::pow_rational(base, half()).unwrap()
    }

    fn sqrt(n: i32) -> Expr {
        root(Expr::integer(n))
    }

    fn verify(radicand: Expr, expected: Expr) {
        let source = root(radicand);
        let actual = sqrtdenest(&source);
        assert_eq!(
            actual.without_conditions(),
            expected.without_conditions(),
            "{source}"
        );
        assert_ne!(actual.without_conditions(), source.without_conditions());
        assert!(
            actual.domain_conditions().is_empty(),
            "unexpected guards: {actual}"
        );
        let result = enclosure(&actual, 192).unwrap();
        assert!(
            result.is_strictly_positive() && result.overlaps(&enclosure(&source, 192).unwrap())
        );
        assert!(result.width() < BigRational::new(1.into(), BigInt::one() << 150));
    }

    #[test]
    fn denests_flat_squares_across_independent_square_classes() {
        for (constant, coefficient, outer) in [(3, 2, 1), (11, 6, 3)] {
            verify(
                Expr::add([
                    Expr::integer(constant),
                    Expr::mul([Expr::integer(coefficient), sqrt(2)]),
                ]),
                Expr::add([Expr::integer(outer), sqrt(2)]),
            );
        }
        for width in 2..=5 {
            let primes = [2, 3, 5, 7, 11];
            let mut terms = vec![Expr::integer(4)];
            for p in &primes[..width] {
                terms.push(if *p == 5 { -sqrt(*p) } else { sqrt(*p) });
            }
            // Expand by hand, independent of the square-class arithmetic.
            let mut square = vec![Expr::integer(16 + primes[..width].iter().sum::<i32>())];
            for (i, &p) in primes[..width].iter().enumerate() {
                let sign = if p == 5 { -1 } else { 1 };
                square.push(Expr::mul([Expr::integer(8 * sign), sqrt(p)]));
                for &q in &primes[..i] {
                    let cross = if q == 5 { -2 } else { 2 };
                    square.push(Expr::mul([Expr::integer(cross * sign), sqrt(p * q)]));
                }
            }
            verify(Expr::add(square), Expr::add(terms));
        }
    }

    #[test]
    fn lowers_a_genuine_three_layer_tower_and_keeps_its_branch() {
        // (sqrt(2 + sqrt(2)) ± sqrt(2))² = 4 + sqrt(2) ± 2 sqrt(4 + 2 sqrt(2)).
        for sign in [-1, 1] {
            let nested = root(Expr::add([
                Expr::integer(4),
                Expr::mul([Expr::integer(2), sqrt(2)]),
            ]));
            let radicand = Expr::add([
                Expr::integer(4),
                sqrt(2),
                Expr::mul([Expr::integer(2 * sign), nested]),
            ]);
            let expected = Expr::add([
                root(Expr::add([Expr::integer(2), sqrt(2)])),
                Expr::mul([Expr::integer(sign), sqrt(2)]),
            ]);
            verify(radicand, expected);
        }
    }
}
