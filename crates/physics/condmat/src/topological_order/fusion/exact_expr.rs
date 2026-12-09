//! Exact scalar arithmetic for the fusion coherence checks.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};
use std::hash::{DefaultHasher, Hash, Hasher};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs::math::simplify_full;
use symrs::{RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, REAL_RATIONAL_POWER_DOMAIN_PREDICATE};
use symrs_algebra::ball::{ComplexBall, RealBall};
use symrs_algebra::high_precision::BinaryPrecision;
use symrs_algebra::{AlgExtElem, AlgebraicExtension, UniPolynomial};
use symrs_core::{DomainCondition, ExactConstant, Expr, ExprView};

const MAX_CONDUCTOR: usize = 256;
const MAX_RADICALS: usize = 12;
const MAX_DEPTH: usize = 96;
const MAX_WORK: usize = 32_768;
const MAX_BITS: u64 = 8_192;

/// Tests whether a defined scalar is provably zero. Unsupported inputs return `false`.
#[must_use]
pub fn expr_is_zero(expression: &Expr) -> bool {
    expr_zero_status(expression) == Some(true)
}

/// Simplifies exact scalars without assuming unproved domain conditions.
#[must_use]
pub fn expr_simplify(expression: &Expr) -> Expr {
    if expression.as_rational().is_some() && expression.domain_conditions().is_empty() {
        return expression.clone();
    }
    let reduce = || {
        let mut tower = Tower::new(expression)?;
        let value = tower.evaluate(expression, 0)?;
        let zero = tower.is_zero(&value);
        if zero == Some(true) {
            return Some(Expr::integer(0));
        }
        let normal = tower.to_expr(&value);
        if normal.as_rational().is_some() || normal.node_count() < expression.node_count() {
            Some(normal)
        } else {
            zero.map(|_| expression.clone())
        }
    };
    reduce()
        .or_else(|| symbolic_fallback(expression))
        .unwrap_or_else(|| expression.clone())
}

/// Conjugates exact scalars, leaving unsupported subexpressions under `Conjugate`.
#[must_use]
pub fn expr_conj(expression: &Expr) -> Expr {
    conjugate_expr(expression, 0, &mut ExprMemo::new())
}

pub(crate) fn expr_zero_status(expression: &Expr) -> Option<bool> {
    exact_zero_status(expression).or_else(|| exact_zero_status(&symbolic_fallback(expression)?))
}

fn symbolic_fallback(expression: &Expr) -> Option<Expr> {
    let candidate = simplify_full(expression, None)
        .with_conditions(expression.domain_conditions().iter().cloned());
    (candidate != *expression).then_some(candidate)
}

fn exact_zero_status(expression: &Expr) -> Option<bool> {
    if let Some(value) = expression
        .as_rational()
        .filter(|_| expression.domain_conditions().is_empty())
    {
        return Some(value.is_zero());
    }
    let mut tower = Tower::new(expression)?;
    let value = tower.evaluate(expression, 0)?;
    tower.is_zero(&value)
}

/// The angle divided by π, modulo two, for a syntactically recognized unit phase.
pub(crate) fn phase_argument(expression: &Expr) -> Option<BigRational> {
    let mut work = MAX_WORK;
    let angle = unit_phase(expression, 0, &mut work)?;
    if !expression.domain_conditions().is_empty() {
        let mut tower = Tower::new(expression)?;
        for guard in expression.domain_conditions() {
            tower.check_guard(guard, 1)?;
        }
    }
    let period = angle.denom() * BigInt::from(2);
    let remainder = angle.numer() % &period;
    let representative = if remainder.is_negative() {
        remainder + period
    } else {
        remainder
    };
    Some(BigRational::new(representative, angle.denom().clone()))
}

fn conjugate_expr(expression: &Expr, depth: usize, memo: &mut ExprMemo<Expr>) -> Expr {
    let opaque = || Expr::apply("conjugate", [expression.clone()]);
    if depth > MAX_DEPTH || memo.len > MAX_WORK {
        return opaque();
    }
    if let Some(value) = memo.get(expression) {
        return value.clone();
    }
    let mut conj = |value: &Expr| conjugate_expr(value, depth + 1, memo);
    let value = match expression.view() {
        ExprView::Rational(_) | ExprView::RationalPow { .. } => expression.clone(),
        ExprView::Add(terms) => Expr::add(terms.iter().map(&mut conj)),
        ExprView::Mul(factors) => Expr::mul(factors.iter().map(&mut conj)),
        ExprView::Pow { base, exponent } => {
            Expr::pow(conj(base), exponent.clone()).unwrap_or_else(|_| opaque())
        }
        ExprView::Function { function, args } => match (function.name(), args) {
            ("I", []) => -expression.clone(),
            ("Pi" | "E", []) => expression.clone(),
            ("Conjugate" | "conjugate", [arg]) => arg.clone(),
            ("Exp" | "exp", [arg]) if phase_angle(arg, true).is_some() => {
                Expr::apply(function.name(), [-arg.clone()])
            }
            ("Cos" | "cos" | "Sin" | "sin", [arg]) if phase_angle(arg, false).is_some() => {
                expression.clone()
            }
            ("Exp" | "exp" | "Cos" | "cos" | "Sin" | "sin", [arg]) => {
                Expr::apply(function.name(), [conj(arg)])
            }
            ("Sqrt" | "sqrt", [_])
                if Tower::new(expression)
                    .and_then(|mut tower| tower.evaluate(expression, 0))
                    .is_some() =>
            {
                expression.clone()
            }
            _ => opaque(),
        },
        ExprView::Symbol(_) => opaque(),
    }
    .with_conditions(expression.domain_conditions().iter().cloned());
    memo.insert(expression, value.clone());
    value
}

// The fingerprint selects a bucket; structural equality (including guards) checks identity.
struct ExprMemo<V> {
    buckets: HashMap<u64, Vec<(Expr, V)>>,
    len: usize,
}

impl<V> ExprMemo<V> {
    fn new() -> Self {
        Self {
            buckets: HashMap::new(),
            len: 0,
        }
    }

    fn get(&self, expression: &Expr) -> Option<&V> {
        self.buckets
            .get(&fingerprint(expression))?
            .iter()
            .find_map(|(stored, value)| (stored == expression).then_some(value))
    }

    fn insert(&mut self, expression: &Expr, value: V) {
        self.buckets
            .entry(fingerprint(expression))
            .or_default()
            .push((expression.clone(), value));
        self.len += 1;
    }
}

fn fingerprint(expression: &Expr) -> u64 {
    let mut hasher = DefaultHasher::new();
    expression.hash(&mut hasher);
    hasher.finish()
}

// A sparse polynomial in ordered real radicals. Bit j represents √radicand[j].
// The coefficient field is Q(ζ); the formal radical relations need not be irreducible.
type Value = BTreeMap<u16, AlgExtElem>;

struct Tower {
    conductor: usize,
    field: AlgebraicExtension,
    radicands: Vec<Value>,
    memo: ExprMemo<Value>,
    work: usize,
}

impl Tower {
    fn new(expression: &Expr) -> Option<Self> {
        let conductor = required_conductor(expression)?;
        Some(Self {
            conductor,
            field: cyclotomic_field(conductor)?,
            radicands: Vec::new(),
            memo: ExprMemo::new(),
            work: MAX_WORK,
        })
    }

    fn evaluate(&mut self, expression: &Expr, depth: usize) -> Option<Value> {
        if depth > MAX_DEPTH {
            return None;
        }
        if let Some(value) = self.memo.get(expression) {
            return Some(value.clone());
        }
        self.spend(1)?;
        let next = depth + 1;
        for guard in expression.domain_conditions() {
            self.check_guard(guard, next)?;
        }
        let value = match expression.view() {
            ExprView::Rational(value) => self.rational(value.clone())?,
            ExprView::Add(terms) => {
                let mut sum = Value::new();
                for term in terms {
                    let value = self.evaluate(term, next)?;
                    sum = self.add(sum, value)?;
                }
                sum
            }
            ExprView::Mul(factors) => {
                let mut product = self.rational(BigRational::one())?;
                for factor in factors {
                    let value = self.evaluate(factor, next)?;
                    product = self.mul(&product, &value)?;
                }
                product
            }
            ExprView::Pow { base, exponent } => {
                let base = self.evaluate(base, next)?;
                self.pow(base, exponent.to_i32()?)?
            }
            ExprView::RationalPow { base, exponent } if exponent.denom() == &BigInt::from(2) => {
                let base = self.evaluate(base, next)?;
                let root = self.sqrt(base)?;
                self.pow(root, exponent.numer().to_i32()?)?
            }
            ExprView::Function { function, args } => match (function.name(), args) {
                ("Sqrt" | "sqrt", [arg]) => {
                    let base = self.evaluate(arg, next)?;
                    self.sqrt(base)?
                }
                ("I", []) => monomial(0, self.phase(&ratio(1, 2))?),
                ("Exp" | "exp", [arg]) => monomial(0, self.phase(&phase_angle(arg, true)?)?),
                ("Cos" | "cos" | "Sin" | "sin", [arg]) => {
                    let root = self.phase(&phase_angle(arg, false)?)?;
                    let inverse = root.inverse().ok()?;
                    let value = if matches!(function.name(), "Cos" | "cos") {
                        root.add(&inverse)
                            .ok()?
                            .mul(&self.field.from_rational(ratio(1, 2)))
                            .ok()?
                    } else {
                        root.sub(&inverse)
                            .ok()?
                            .mul(&self.phase(&ratio(-1, 2))?)
                            .ok()?
                            .mul(&self.field.from_rational(ratio(1, 2)))
                            .ok()?
                    };
                    monomial(0, value)
                }
                ("Conjugate" | "conjugate", [arg]) => {
                    let value = self.evaluate(arg, next)?;
                    self.conjugate(&value)?
                }
                _ => return None,
            },
            _ => return None,
        };
        self.memo.insert(expression, value.clone());
        Some(value)
    }

    fn check_guard(&mut self, guard: &DomainCondition, depth: usize) -> Option<()> {
        match guard {
            DomainCondition::NonZero(arg) => {
                let value = self.evaluate(arg, depth)?;
                (!self.is_zero(&value)?).then_some(())
            }
            DomainCondition::Predicate { name, args } => match (name.as_ref(), args.as_ref()) {
                (RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, [arg]) => {
                    let value = self.evaluate(arg, depth)?;
                    (self.real_sign(&value)? != Ordering::Less).then_some(())
                }
                (REAL_RATIONAL_POWER_DOMAIN_PREDICATE, [base, exponent]) => {
                    let exponent = exponent.as_rational()?;
                    if exponent.denom() != &BigInt::from(2) {
                        return None;
                    }
                    let value = self.evaluate(base, depth)?;
                    let sign = self.real_sign(&value)?;
                    (sign == Ordering::Greater
                        || (sign == Ordering::Equal && exponent.is_positive()))
                    .then_some(())
                }
                _ => None,
            },
        }
    }

    fn sqrt(&mut self, radicand: Value) -> Option<Value> {
        if let Some(index) = self.radicands.iter().position(|stored| *stored == radicand) {
            return Some(monomial(1 << index, self.field.one()));
        }
        match self.real_sign(&radicand)? {
            Ordering::Less => return None,
            Ordering::Equal => return Some(Value::new()),
            Ordering::Greater => {}
        }
        if let Some(rational) = as_rational(&radicand) {
            if let Some(root) = exact_rational_sqrt(&rational) {
                return self.rational(root);
            }
            for (index, existing) in self.radicands.iter().enumerate() {
                if let Some(other) = as_rational(existing)
                    && let Some(scale) = exact_rational_sqrt(&(&rational / other))
                {
                    return Some(monomial(1 << index, self.field.from_rational(scale)));
                }
            }
        }
        let index = self.radicands.len();
        if index >= MAX_RADICALS {
            return None;
        }
        self.radicands.push(radicand);
        Some(monomial(1 << index, self.field.one()))
    }

    fn is_zero(&mut self, value: &Value) -> Option<bool> {
        self.spend(1)?;
        let Some((a, b, index)) = split_leading(value) else {
            return Some(value.is_empty());
        };
        if a.is_empty() {
            return self.is_zero(&b);
        }
        if self.is_zero(&b)? {
            return self.is_zero(&a);
        }
        let norm = self.norm(&a, &b, index)?;
        if !self.is_zero(&norm)? {
            return Some(false);
        }
        // A² = R B² and B ≠ 0, so A/B is either +√R or −√R. The sign of
        // Re(A·conj(B)) selects the actual branch even in a reducible tower.
        self.certified_real_sign(&a, Some(&b))
            .map(|sign| sign == Ordering::Less)
    }

    fn norm(&mut self, a: &Value, b: &Value, index: usize) -> Option<Value> {
        let radicand = self.radicands[index].clone();
        let squared_b = self.mul(b, b)?;
        let correction = self.mul(&squared_b, &radicand)?;
        let squared_a = self.mul(a, a)?;
        self.add(squared_a, negate(&correction))
    }

    fn real_sign(&mut self, value: &Value) -> Option<Ordering> {
        if let Some(rational) = as_rational(value) {
            return Some(rational.cmp(&BigRational::zero()));
        }
        if self.conductor > 1 {
            let difference = self.add(value.clone(), negate(&self.conjugate(value)?))?;
            if !self.is_zero(&difference)? {
                return None;
            }
        }
        self.certified_real_sign(value, None)
            .or_else(|| self.is_zero(value)?.then_some(Ordering::Equal))
    }

    fn certified_real_sign(
        &self,
        value: &Value,
        conjugate_factor: Option<&Value>,
    ) -> Option<Ordering> {
        let mask = highest_mask(value).max(conjugate_factor.map_or(0, highest_mask));
        let radical_count = (u16::BITS - mask.leading_zeros()) as usize;
        for bits in [32, 64, 128, 256] {
            let Some(ball) = self.sign_ball(value, conjugate_factor, radical_count, bits) else {
                continue;
            };
            if ball.is_strictly_positive() {
                return Some(Ordering::Greater);
            }
            if ball.is_strictly_negative() {
                return Some(Ordering::Less);
            }
        }
        None
    }

    fn sign_ball(
        &self,
        value: &Value,
        factor: Option<&Value>,
        radical_count: usize,
        bits: u32,
    ) -> Option<RealBall> {
        let precision = BinaryPrecision::new(bits).ok()?;
        let zeta = if self.conductor == 1 {
            ComplexBall::one(precision)
        } else {
            let angle = ComplexBall::from_rationals(
                &BigRational::zero(),
                &ratio(2, self.conductor),
                precision,
            );
            ComplexBall::pi(precision).ok()?.mul(&angle).exp().ok()?
        };
        let mut roots = Vec::with_capacity(radical_count);
        for radicand in &self.radicands[..radical_count] {
            let root = value_ball(radicand, &zeta, &roots).real().sqrt().ok()?;
            roots.push(ComplexBall::from_real(root));
        }
        let evaluated = value_ball(value, &zeta, &roots);
        Some(match factor {
            Some(other) => evaluated
                .mul(&value_ball(other, &zeta, &roots).conjugate())
                .real()
                .clone(),
            None => evaluated.real().clone(),
        })
    }

    fn inverse(&mut self, value: &Value) -> Option<Value> {
        let Some((a, b, index)) = split_leading(value) else {
            return Some(monomial(0, value.get(&0)?.inverse().ok()?));
        };
        let norm = self.norm(&a, &b, index)?;
        if self.is_zero(&norm)? {
            // If A−B√R vanishes but A+B√R does not, the latter equals 2A.
            if self.is_zero(value)? {
                return None;
            }
            let two_a = self.add(a.clone(), a)?;
            return self.inverse(&two_a);
        }
        let numerator = self.add(
            a,
            negate(&b)
                .into_iter()
                .map(|(mask, c)| (mask | (1 << index), c))
                .collect(),
        )?;
        let inverse_norm = self.inverse(&norm)?;
        self.mul(&numerator, &inverse_norm)
    }

    fn pow(&mut self, mut value: Value, exponent: i32) -> Option<Value> {
        let mut result = self.rational(BigRational::one())?;
        if exponent == 0 {
            return (!self.is_zero(&value)?).then_some(result);
        }
        if exponent < 0 {
            value = self.inverse(&value)?;
        }
        let mut power = exponent.unsigned_abs();
        while power > 0 {
            if power & 1 != 0 {
                result = self.mul(&result, &value)?;
            }
            power >>= 1;
            if power > 0 {
                value = self.mul(&value, &value)?;
            }
        }
        Some(result)
    }

    fn mul(&mut self, left: &Value, right: &Value) -> Option<Value> {
        self.spend(left.len().checked_mul(right.len())?)?;
        let mut product = Value::new();
        for (&a, c) in left {
            for (&b, d) in right {
                let mut term = monomial(a ^ b, c.mul(d).ok()?);
                let mut repeated = a & b;
                while repeated != 0 {
                    let index = repeated.trailing_zeros() as usize;
                    repeated &= repeated - 1;
                    let radicand = self.radicands[index].clone();
                    term = self.mul(&term, &radicand)?;
                }
                product = self.add(product, term)?;
            }
        }
        Some(product)
    }

    fn add(&self, mut left: Value, right: Value) -> Option<Value> {
        for (mask, coefficient) in right {
            let sum = match left.remove(&mask) {
                Some(prior) => prior.add(&coefficient).ok()?,
                None => coefficient,
            };
            if !sum.is_zero() {
                if (0..sum.field().degree()).any(|i| exceeded_bits(&sum.coefficient(i))) {
                    return None;
                }
                left.insert(mask, sum);
            }
        }
        Some(left)
    }

    fn rational(&self, value: BigRational) -> Option<Value> {
        (!exceeded_bits(&value)).then(|| monomial(0, self.field.from_rational(value)))
    }

    fn conjugate(&self, value: &Value) -> Option<Value> {
        if self.conductor <= 2 {
            return Some(value.clone());
        }
        let inverse = self.field.generator().inverse().ok()?;
        value
            .iter()
            .map(|(&mask, coefficient)| {
                let result = (0..self.field.degree())
                    .rev()
                    .try_fold(self.field.zero(), |acc, i| {
                        acc.mul(&inverse)?
                            .add(&self.field.from_rational(coefficient.coefficient(i)))
                    })
                    .ok()?;
                Some((mask, result))
            })
            .collect()
    }

    fn phase(&self, angle: &BigRational) -> Option<AlgExtElem> {
        let phase = angle / BigInt::from(2);
        let p = (phase.numer() % phase.denom()).to_i64()?;
        let order = phase.denom().to_usize()?;
        let stride = i64::try_from(self.conductor / order).ok()?;
        self.field.generator().pow(p * stride).ok()
    }

    fn spend(&mut self, cost: usize) -> Option<()> {
        self.work = self.work.checked_sub(cost)?;
        Some(())
    }

    fn to_expr(&self, value: &Value) -> Expr {
        let mut roots = Vec::new();
        let count = (u16::BITS - highest_mask(value).leading_zeros()) as usize;
        for radicand in &self.radicands[..count] {
            roots.push(Expr::apply("sqrt", [value_expr(radicand, &roots)]));
        }
        value_expr(value, &roots)
    }
}

fn monomial(mask: u16, coefficient: AlgExtElem) -> Value {
    if coefficient.is_zero() {
        Value::new()
    } else {
        Value::from([(mask, coefficient)])
    }
}

fn negate(value: &Value) -> Value {
    value.iter().map(|(&mask, c)| (mask, c.neg())).collect()
}

fn highest_mask(value: &Value) -> u16 {
    value.last_key_value().map_or(0, |(&mask, _)| mask)
}

fn split_leading(value: &Value) -> Option<(Value, Value, usize)> {
    let index = (u16::BITS - highest_mask(value).leading_zeros()).checked_sub(1)? as usize;
    let bit = 1 << index;
    let mut constant = Value::new();
    let mut linear = Value::new();
    for (&mask, coefficient) in value {
        if mask & bit == 0 {
            constant.insert(mask, coefficient.clone());
        } else {
            linear.insert(mask ^ bit, coefficient.clone());
        }
    }
    Some((constant, linear, index))
}

fn as_rational(value: &Value) -> Option<BigRational> {
    match value.len() {
        0 => Some(BigRational::zero()),
        1 => value.get(&0)?.as_rational(),
        _ => None,
    }
}

fn value_ball(value: &Value, zeta: &ComplexBall, roots: &[ComplexBall]) -> ComplexBall {
    let precision = zeta.precision();
    value
        .iter()
        .fold(ComplexBall::zero(precision), |sum, (&mask, coefficient)| {
            let constant = (0..coefficient.field().degree()).rev().fold(
                ComplexBall::zero(precision),
                |acc, i| {
                    acc.mul(zeta).add(
                        &RealBall::from_rational(&coefficient.coefficient(i), precision).into(),
                    )
                },
            );
            let term = roots.iter().enumerate().fold(constant, |acc, (i, root)| {
                if mask & (1 << i) == 0 {
                    acc
                } else {
                    acc.mul(root)
                }
            });
            sum.add(&term)
        })
}

fn value_expr(value: &Value, roots: &[Expr]) -> Expr {
    Expr::add(value.iter().map(|(&mask, coefficient)| {
        Expr::mul(
            std::iter::once(coefficient.to_expr()).chain(
                roots
                    .iter()
                    .enumerate()
                    .filter(|(index, _)| mask & (1 << index) != 0)
                    .map(|(_, expr)| expr.clone()),
            ),
        )
    }))
}

fn exact_rational_sqrt(value: &BigRational) -> Option<BigRational> {
    let (n, d) = (value.numer().sqrt(), value.denom().sqrt());
    (&n * &n == *value.numer() && &d * &d == *value.denom()).then(|| BigRational::new(n, d))
}

fn exceeded_bits(value: &BigRational) -> bool {
    value.numer().bits().max(value.denom().bits()) > MAX_BITS
}

fn ratio(numerator: i64, denominator: usize) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn unit_phase(expression: &Expr, depth: usize, work: &mut usize) -> Option<BigRational> {
    if depth > MAX_DEPTH {
        return None;
    }
    *work = work.checked_sub(1)?;
    let next = depth + 1;
    let result = match expression.view() {
        ExprView::Rational(r) if r.is_one() => BigRational::zero(),
        ExprView::Rational(r) if r == &ratio(-1, 1) => BigRational::one(),
        ExprView::Mul(factors) => factors
            .iter()
            .try_fold(BigRational::zero(), |sum, factor| {
                Some(sum + unit_phase(factor, next, work)?)
            })?,
        ExprView::Pow { base, exponent } if exponent.bits() <= MAX_BITS => {
            unit_phase(base, next, work)? * exponent
        }
        ExprView::Function { function, args } => match (function.name(), args) {
            ("I", []) => ratio(1, 2),
            ("Exp" | "exp", [arg]) => phase_angle(arg, true)?,
            ("Conjugate" | "conjugate", [arg]) => -unit_phase(arg, next, work)?,
            _ => return None,
        },
        _ => return None,
    };
    (!exceeded_bits(&result)).then_some(result)
}

fn phase_angle(expression: &Expr, imaginary: bool) -> Option<BigRational> {
    if expression.is_zero() {
        return Some(BigRational::zero());
    }
    let factors = match expression.view() {
        ExprView::Mul(factors) => factors,
        _ => std::slice::from_ref(expression),
    };
    let mut seen_pi = false;
    let mut seen_i = false;
    let mut rational = BigRational::one();
    for factor in factors {
        match factor.view() {
            ExprView::Rational(value) => rational *= value,
            ExprView::Function { function, args: [] } => match function.name() {
                "Pi" if !seen_pi => seen_pi = true,
                "I" if imaginary && !seen_i => seen_i = true,
                _ => return None,
            },
            _ => return None,
        }
    }
    (seen_pi && seen_i == imaginary && !exceeded_bits(&rational)).then_some(rational)
}

fn phase_order(angle: &BigRational) -> Option<usize> {
    (angle / BigInt::from(2)).denom().to_usize()
}

fn bounded_lcm(left: usize, right: usize) -> Option<usize> {
    let (mut a, mut b) = (left, right);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    let result = (left / a).checked_mul(right)?;
    (result <= MAX_CONDUCTOR).then_some(result)
}

fn required_conductor(expression: &Expr) -> Option<usize> {
    let mut conductor = 1;
    let mut seen = ExprMemo::new();
    let mut pending = vec![expression];
    while let Some(node) = pending.pop() {
        if seen.get(node).is_some() {
            continue;
        }
        seen.insert(node, ());
        if seen.len > MAX_WORK {
            return None;
        }
        for guard in node.domain_conditions() {
            match guard {
                DomainCondition::NonZero(arg) => pending.push(arg),
                DomainCondition::Predicate { args, .. } => pending.extend(args),
            }
        }
        let order = match node.view() {
            ExprView::Function { function, args } => match (function.name(), args) {
                ("I", []) => Some(4),
                ("Exp" | "exp", [arg]) => Some(phase_order(&phase_angle(arg, true)?)?),
                ("Cos" | "cos", [arg]) => Some(phase_order(&phase_angle(arg, false)?)?),
                ("Sin" | "sin", [arg]) => {
                    Some(bounded_lcm(phase_order(&phase_angle(arg, false)?)?, 4)?)
                }
                _ => None,
            },
            _ => None,
        };
        if let Some(order) = order {
            conductor = bounded_lcm(conductor, order)?;
        } else {
            pending.extend(node.children());
        }
    }
    Some(conductor)
}

fn cyclotomic_field(order: usize) -> Option<AlgebraicExtension> {
    let mut divisors = Vec::<(usize, UniPolynomial)>::new();
    for d in (1..=order).filter(|d| order.is_multiple_of(*d)) {
        let mut polynomial = UniPolynomial::monomial(d, BigRational::one()) - UniPolynomial::one();
        for (proper, factor) in &divisors {
            if d.is_multiple_of(*proper) {
                polynomial = polynomial.exact_quotient(factor)?;
            }
        }
        divisors.push((d, polynomial));
    }
    let (_, modulus) = divisors.pop()?;
    let generator = match order {
        1 => Expr::integer(1),
        2 => Expr::integer(-1),
        4 => Expr::exact_constant(ExactConstant::ImaginaryUnit),
        _ => Expr::apply(
            "exp",
            [Expr::mul([
                Expr::from(ratio(2, order)),
                Expr::exact_constant(ExactConstant::Pi),
                Expr::exact_constant(ExactConstant::ImaginaryUnit),
            ])],
        ),
    };
    AlgebraicExtension::new(modulus.coefficients().iter().cloned(), generator).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn root(value: Expr) -> Expr {
        Expr::pow_rational(value, ratio(1, 2)).unwrap()
    }

    fn phase(numerator: i64, denominator: usize) -> Expr {
        Expr::apply(
            "exp",
            [Expr::mul([
                Expr::from(ratio(numerator, denominator)),
                Expr::exact_constant(ExactConstant::Pi),
                Expr::exact_constant(ExactConstant::ImaginaryUnit),
            ])],
        )
    }

    #[test]
    fn certifies_the_selected_branch_in_dependent_radical_towers() {
        let a = root(Expr::integer(2)) * root(Expr::integer(3));
        let b = root(Expr::integer(6));
        assert_eq!(expr_zero_status(&(&b - &a)), Some(true));
        assert_eq!(expr_zero_status(&(&b + &a)), Some(false));
        let reciprocal = Expr::pow(&b + &a, -1).unwrap();
        assert!(expr_is_zero(
            &(Expr::integer(2) * &a * reciprocal - Expr::integer(1))
        ));
        let reciprocal = Expr::pow(&b - &a, -1).unwrap();
        assert_eq!(expr_zero_status(&reciprocal), None);
        let b = root(Expr::integer(8));
        assert_eq!(
            expr_simplify(&(root(Expr::integer(2)) * b)),
            Expr::integer(4)
        );
    }

    #[test]
    fn certifies_nested_positive_and_inverse_radicals() {
        let x = (root(Expr::integer(5)) - Expr::integer(1)) * Expr::from(ratio(1, 2));
        let y = root(x.clone());
        assert_eq!(expr_conj(&y), y);
        assert!(expr_is_zero(&(&x * &x + &y * &y - Expr::integer(1))));
        let y_inverse = Expr::pow_rational(x, ratio(-1, 2)).unwrap();
        assert_eq!(expr_simplify(&(y * y_inverse)), Expr::integer(1));
    }

    #[test]
    fn certifies_cyclotomic_sums_products_and_conjugates() {
        let zeta = phase(2, 5);
        let sum = Expr::add((0..5).map(|i| phase(2 * i, 5)));
        assert!(expr_is_zero(&sum));
        assert!(expr_is_zero(&(&zeta * expr_conj(&zeta) - Expr::integer(1))));
        assert!(expr_is_zero(
            &(phase(1, 6) * phase(1, 3) - Expr::exact_constant(ExactConstant::ImaginaryUnit))
        ));
        assert_eq!(expr_zero_status(&(phase(2, 7) - phase(2, 5))), Some(false));
    }

    #[test]
    fn extracts_phase_angles_from_signed_products_powers_and_conjugates() {
        let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
        let inverse = Expr::pow(phase(1, 3), -1).unwrap();
        let value = -i * inverse;
        assert_eq!(phase_argument(&value), Some(ratio(7, 6)));
        assert_eq!(phase_argument(&expr_conj(&value)), Some(ratio(5, 6)));
        assert!(phase_argument(&Expr::integer(2)).is_none());
    }

    #[test]
    fn combines_cyclotomic_and_radical_values_without_a_false_branch() {
        let a = phase(1, 4) + phase(-1, 4);
        let b = root(Expr::integer(2));
        assert_eq!(expr_zero_status(&(&a - &b)), Some(true));
        assert_eq!(expr_zero_status(&(&a + &b)), Some(false));
        let cos = Expr::apply(
            "cos",
            [Expr::from(ratio(1, 4)) * Expr::exact_constant(ExactConstant::Pi)],
        );
        assert!(expr_is_zero(&(Expr::integer(2) * cos - b)));
    }

    #[test]
    fn conjugation_commutes_with_entire_functions_and_preserves_guards() {
        let theta = Expr::symbol("theta");
        let theta = theta.with_domain_condition(DomainCondition::NonZero(theta.clone()));
        let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
        let arg = &i * &theta;
        let conjugated_arg = -i * Expr::apply("conjugate", [theta]);
        for head in ["exp", "Cos", "sin"] {
            let expression = Expr::apply(head, [arg.clone()]);
            assert_eq!(
                expr_conj(&expression),
                Expr::apply(head, [conjugated_arg.clone()])
            );
            assert!(expr_zero_status(&expression).is_none());
        }
    }

    #[test]
    fn expression_memos_keep_distinct_guards() {
        let mut memo = ExprMemo::new();
        let plain = Expr::integer(0);
        let guarded = plain.with_domain_condition(DomainCondition::NonZero(Expr::symbol("x")));
        memo.insert(&plain, 1);
        assert_eq!(memo.get(&Expr::integer(0)), Some(&1));
        assert_eq!(memo.get(&guarded), None);
        memo.insert(&guarded, 2);
        assert_eq!(memo.get(&guarded), Some(&2));
    }

    #[test]
    fn symbolic_fallback_proves_identities_without_dropping_source_guards() {
        let x = Expr::symbol("x");
        let sin = Expr::pow(Expr::apply("sin", [x.clone()]), 2).unwrap();
        let cos = Expr::pow(Expr::apply("cos", [x.clone()]), 2).unwrap();
        let residual = sin + cos - Expr::integer(1);
        assert_eq!(exact_zero_status(&residual), None);
        assert_eq!(expr_zero_status(&residual), Some(true));
        let guard = DomainCondition::NonZero(x);
        let guarded = residual.with_domain_condition(guard.clone());
        assert_eq!(
            expr_simplify(&guarded),
            Expr::integer(0).with_domain_condition(guard)
        );
        assert_eq!(expr_zero_status(&guarded), None);
    }

    #[test]
    fn unknown_and_invalid_domains_do_not_certify_zero() {
        let x = Expr::symbol("x");
        let zero = Expr::integer(0).with_domain_condition(DomainCondition::NonZero(x.clone()));
        assert!(!expr_is_zero(&zero));
        assert_eq!(expr_simplify(&zero), zero);
        assert_eq!(expr_conj(&x), Expr::apply("conjugate", [x]));
        let singular = Expr::apply("sqrt", [Expr::integer(-1)]);
        assert!(expr_zero_status(&singular).is_none());
        let hidden_guard =
            Expr::integer(0).with_domain_condition(DomainCondition::NonZero(Expr::integer(0)));
        assert!(expr_zero_status(&hidden_guard).is_none());
    }
}
