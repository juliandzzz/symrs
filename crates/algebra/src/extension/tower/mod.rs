//! Dynamic exact evaluation in finitely generated subfields of C.
//!
//! A tower element is a reduced rational function of ordered generators.
//! Construction certifies every denominator, including those later cancelled
//! by rational normalization. Formal nonzero is **not** field nonzero: a
//! dependency may not have been discovered yet. Only certified separation
//! or exact evaluation can disprove equality.

mod elimination;
mod evaluation;
mod proof;

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use symrs_core::check_cancelled;

use super::{ExtensionError, Qqbar};
use crate::ball::{ComplexBall, Error as BallError};
use crate::fields::generic_ring::{AlgebraError, AlgebraResult, TruthValue};
use crate::high_precision::{DEFAULT_ADAPTIVE_PRECISION_BITS, MAX_BINARY_PRECISION_BITS};
use crate::{
    BinaryPrecision, PolynomialError, RationalFunction as Fraction, RationalFunctionError, Symbol,
};
use evaluation::{enclose, enclose_generators};
use proof::Rules;

/// Optional limits per proof. Only generators reachable from the input count.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TowerLimits {
    max_precision: u32,
    max_generators: usize,
    max_relation_power: u32,
}

impl Default for TowerLimits {
    fn default() -> Self {
        Self::unbounded().with_max_precision(DEFAULT_ADAPTIVE_PRECISION_BITS)
    }
}

impl TowerLimits {
    /// No policy limits. The ball backend still controls representable precisions.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_precision: u32::MAX,
            max_generators: usize::MAX,
            max_relation_power: u32::MAX,
        }
    }

    /// Maximum requested fractional precision in bits, including the first probe.
    #[must_use]
    pub const fn with_max_precision(mut self, bits: u32) -> Self {
        self.max_precision = bits;
        self
    }

    #[must_use]
    pub const fn with_max_generators(mut self, count: usize) -> Self {
        self.max_generators = count;
        self
    }

    /// Maximum absolute coefficient in a log-side relation; zero disables LLL.
    #[must_use]
    pub const fn with_max_relation_power(mut self, power: u32) -> Self {
        self.max_relation_power = power;
        self
    }
}

/// An immutable element. Its generator names are private to the creating context.
#[derive(Clone, Debug)]
pub struct TowerNumber {
    owner: Arc<()>,
    value: Fraction,
}

/// Ordered tower of algebraic and elementary complex constants.
/// Adjoining a generator never invalidates existing elements.
#[derive(Debug)]
pub struct TowerContext {
    owner: Arc<()>,
    limits: TowerLimits,
    generators: BTreeMap<Symbol, Generator>,
    steps: HashMap<(Operation, Fraction), Symbol>,
}

#[derive(Clone, Debug)]
enum Generator {
    Pi,
    Algebraic(Box<Qqbar>),
    Step(Operation, Fraction),
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum Operation {
    Exp,
    Log,
    Atan,
    Root(u32),
    Lambert(i64),
}

impl Default for TowerContext {
    fn default() -> Self {
        Self::new()
    }
}

impl TowerContext {
    #[must_use]
    pub fn new() -> Self {
        Self::with_limits(TowerLimits::default())
    }

    #[must_use]
    pub fn with_limits(limits: TowerLimits) -> Self {
        Self {
            owner: Arc::new(()),
            limits,
            generators: BTreeMap::from([
                (
                    Symbol::from("_i"),
                    Generator::Algebraic(Box::new(Qqbar::i())),
                ),
                (Symbol::from("_pi"), Generator::Pi),
            ]),
            steps: HashMap::new(),
        }
    }

    #[must_use]
    pub fn integer(&self, n: impl Into<BigInt>) -> TowerNumber {
        self.rational(BigRational::from_integer(n.into()))
    }

    #[must_use]
    pub fn rational(&self, x: BigRational) -> TowerNumber {
        self.element(Fraction::from_rational(x))
    }

    /// Adjoins an already isolated exact algebraic number.
    pub fn algebraic(&mut self, x: Qqbar) -> AlgebraResult<TowerNumber> {
        check_cancelled()?;
        if let Some(q) = x.as_rational() {
            return Ok(self.rational(q));
        }
        for (symbol, g) in &self.generators {
            check_cancelled()?;
            if matches!(g, Generator::Algebraic(value) if **value == x) {
                return Ok(self.element(Fraction::variable(symbol.clone())));
            }
        }
        let symbol = self.insert(Generator::Algebraic(Box::new(x)));
        Ok(self.element(Fraction::variable(symbol)))
    }

    #[must_use]
    pub fn pi(&self) -> TowerNumber {
        self.element(Fraction::variable(Symbol::from("_pi")))
    }

    #[must_use]
    pub fn i(&self) -> TowerNumber {
        self.element(Fraction::variable(Symbol::from("_i")))
    }

    pub fn add(&self, a: &TowerNumber, b: &TowerNumber) -> AlgebraResult<TowerNumber> {
        Ok(self.element(self.get(a)?.add(self.get(b)?).map_err(formal)?))
    }

    pub fn sub(&self, a: &TowerNumber, b: &TowerNumber) -> AlgebraResult<TowerNumber> {
        Ok(self.element(self.get(a)?.sub(self.get(b)?).map_err(formal)?))
    }

    pub fn mul(&self, a: &TowerNumber, b: &TowerNumber) -> AlgebraResult<TowerNumber> {
        Ok(self.element(self.get(a)?.mul(self.get(b)?).map_err(formal)?))
    }

    /// A possibly zero divisor is never inverted, even in a removable singularity.
    pub fn div(&self, a: &TowerNumber, b: &TowerNumber) -> AlgebraResult<TowerNumber> {
        let numerator = self.get(a)?;
        self.require_nonzero(b, "division by zero")?;
        Ok(self.element(numerator.div(&b.value).map_err(formal)?))
    }

    pub fn neg(&self, x: &TowerNumber) -> AlgebraResult<TowerNumber> {
        Ok(self.element(self.get(x)?.neg()))
    }

    pub fn pow(&self, x: &TowerNumber, n: u32) -> AlgebraResult<TowerNumber> {
        Ok(self.element(self.get(x)?.pow(n).map_err(formal)?))
    }

    pub fn exp(&mut self, x: &TowerNumber) -> AlgebraResult<TowerNumber> {
        let u = self.get(x)?;
        if u.is_zero() {
            return Ok(self.integer(1));
        }
        // Represent torsion as a power of the principal d-th root of -1.
        if u.numerator().variables().contains(&Symbol::from("_pi")) {
            let ipi = self.mul(&self.i(), &self.pi())?;
            if let Some(q) = u.div(&ipi.value).map_err(formal)?.as_rational()
                && let Some(d) = q.denom().to_u32()
            {
                let k = q.numer() % (q.denom() * 2u8);
                let power = if k.is_negative() {
                    k + q.denom() * 2u8
                } else {
                    k
                };
                let root = self.nth_root(&self.integer(-1), d)?;
                if let Some(n) = power.to_u32() {
                    return self.pow(&root, n);
                }
            }
        }
        Ok(self.adjoin(Operation::Exp, u))
    }

    /// Principal logarithm, with argument in (-π, π].
    pub fn log(&mut self, x: &TowerNumber) -> AlgebraResult<TowerNumber> {
        self.require_nonzero(x, "logarithm of zero")?;
        Ok(self.adjoin(Operation::Log, &x.value))
    }

    pub fn sqrt(&mut self, x: &TowerNumber) -> AlgebraResult<TowerNumber> {
        self.nth_root(x, 2)
    }

    /// Principal complex root, including the upper boundary on the negative axis.
    pub fn nth_root(&mut self, x: &TowerNumber, d: u32) -> AlgebraResult<TowerNumber> {
        let u = self.get(x)?;
        if d == 0 {
            return Err(AlgebraError::Domain("zeroth root"));
        }
        if d == 1 || u.is_zero() || u.is_one() {
            return Ok(x.clone());
        }
        if d == 2 && u.neg().is_one() {
            return Ok(self.i());
        }
        Ok(self.adjoin(Operation::Root(d), u))
    }

    pub fn sin(&mut self, x: &TowerNumber) -> AlgebraResult<TowerNumber> {
        let (e, inverse) = self.unit_exponentials(x)?;
        let difference = e.sub(&inverse).map_err(formal)?;
        let denominator = self.i().value.mul(&integer(2)).map_err(formal)?;
        Ok(self.element(difference.div(&denominator).map_err(formal)?))
    }

    pub fn cos(&mut self, x: &TowerNumber) -> AlgebraResult<TowerNumber> {
        let (e, inverse) = self.unit_exponentials(x)?;
        let sum = e.add(&inverse).map_err(formal)?;
        Ok(self.element(sum.div(&integer(2)).map_err(formal)?))
    }

    pub fn atan(&mut self, x: &TowerNumber) -> AlgebraResult<TowerNumber> {
        let regular = self.add(&self.pow(x, 2)?, &self.integer(1))?;
        self.require_nonzero(&regular, "arctangent at ±i")?;
        Ok(self.adjoin(Operation::Atan, &x.value))
    }

    pub fn lambert_w(&mut self, x: &TowerNumber, branch: i64) -> AlgebraResult<TowerNumber> {
        match self.is_zero(x)? {
            TruthValue::True if branch == 0 => Ok(self.integer(0)),
            TruthValue::True => Err(AlgebraError::Domain("nonprincipal W at zero")),
            TruthValue::Unknown => Err(AlgebraError::Unable("Lambert W argument may vanish")),
            TruthValue::False => Ok(self.adjoin(Operation::Lambert(branch), &x.value)),
        }
    }

    /// Tests mathematical equality, not identity of the generator representation.
    pub fn equal(&self, a: &TowerNumber, b: &TowerNumber) -> AlgebraResult<TruthValue> {
        self.is_zero(&self.sub(a, b)?)
    }

    /// Only a proof can yield `True` or `False`; exhaustion returns `Unknown`.
    pub fn is_zero(&self, x: &TowerNumber) -> AlgebraResult<TruthValue> {
        let value = self.get(x)?;
        match self.prove_zero(value) {
            Err(AlgebraError::Unable(_)) => Ok(TruthValue::Unknown),
            result => result,
        }
    }

    fn prove_zero(&self, x: &Fraction) -> AlgebraResult<TruthValue> {
        if let Some(q) = x.as_rational() {
            return Ok(q.is_zero().into());
        }
        // All denominators have already been proved nonzero during construction.
        let target = Fraction::from_polynomial(x.numerator().clone());
        let involved = self.involved(&target)?;
        let ceiling = self.limits.max_precision.min(MAX_BINARY_PRECISION_BITS);
        let mut bits = 64.min(ceiling);
        let mut rules = Rules::from_definitions(&involved)?;
        let mut reduced = target.clone();
        let mut first = true;
        loop {
            check_cancelled()?;
            let precision = BinaryPrecision::new(bits).ok();
            let balls = if let Some(p) = precision {
                let values = enclose_generators(&involved, p)?;
                match enclose(&target, &values, p) {
                    Ok(z) if !z.contains_zero() => return Ok(TruthValue::False),
                    Err(AlgebraError::Cancelled(e)) => return Err(e.into()),
                    _ => {}
                }
                values
            } else {
                BTreeMap::new()
            };
            if first {
                first = false;
                reduced = rules.reduce(&reduced)?;
                let exact = self.algebraic_zero(reduced.numerator())?;
                if !exact.is_unknown() {
                    return Ok(exact);
                }
            }
            let Some(p) = precision else {
                return Ok(TruthValue::Unknown);
            };
            let changed = self.limits.max_relation_power != 0
                && self.eliminate(&involved, &balls, p, &mut rules)?;
            if changed {
                reduced = rules.reduce(&reduced)?;
                let exact = self.algebraic_zero(reduced.numerator())?;
                if !exact.is_unknown() {
                    return Ok(exact);
                }
            }
            if bits == ceiling {
                return Ok(TruthValue::Unknown);
            }
            bits = bits.saturating_mul(2).min(ceiling);
        }
    }

    fn require_nonzero(&self, x: &TowerNumber, domain: &'static str) -> AlgebraResult<()> {
        match self.is_zero(x)? {
            TruthValue::True => Err(AlgebraError::Domain(domain)),
            TruthValue::False => Ok(()),
            TruthValue::Unknown => Err(AlgebraError::Unable("required a nonzero certificate")),
        }
    }

    fn unit_exponentials(&mut self, x: &TowerNumber) -> AlgebraResult<(Fraction, Fraction)> {
        let ix = self.mul(&self.i(), x)?;
        let e = self.exp(&ix)?.value;
        // e^u is nonzero for every finite u, independently of numerical range.
        let inverse = e.reciprocal().map_err(formal)?;
        Ok((e, inverse))
    }

    fn get<'a>(&self, x: &'a TowerNumber) -> AlgebraResult<&'a Fraction> {
        check_cancelled()?;
        if !Arc::ptr_eq(&self.owner, &x.owner) {
            return Err(AlgebraError::Domain("number belongs to a different tower"));
        }
        Ok(&x.value)
    }

    fn element(&self, value: Fraction) -> TowerNumber {
        TowerNumber {
            owner: self.owner.clone(),
            value,
        }
    }

    fn adjoin(&mut self, op: Operation, argument: &Fraction) -> TowerNumber {
        let key = (op, argument.clone());
        let symbol = if let Some(symbol) = self.steps.get(&key) {
            symbol.clone()
        } else {
            let symbol = self.insert(Generator::Step(op, argument.clone()));
            self.steps.insert(key, symbol.clone());
            symbol
        };
        self.element(Fraction::variable(symbol))
    }

    fn insert(&mut self, generator: Generator) -> Symbol {
        // Fixed-width names preserve definition order in a BTreeMap.
        let symbol = Symbol::from(format!("g{:020}", self.generators.len()));
        self.generators.insert(symbol.clone(), generator);
        symbol
    }
}

fn integer(n: impl Into<BigInt>) -> Fraction {
    Fraction::from_rational(BigRational::from_integer(n.into()))
}

fn formal(error: RationalFunctionError) -> AlgebraError {
    match error {
        RationalFunctionError::Polynomial(PolynomialError::Cancelled(reason)) => reason.into(),
        _ => AlgebraError::Unable("tower rational arithmetic"),
    }
}

fn exact(error: ExtensionError) -> AlgebraError {
    match error {
        ExtensionError::Cancelled(reason) => reason.into(),
        _ => AlgebraError::Unable("algebraic reduction"),
    }
}

fn numeric(error: BallError) -> AlgebraError {
    match error {
        BallError::Cancelled(reason) => reason.into(),
        _ => AlgebraError::Unable("tower enclosure"),
    }
}

#[cfg(test)]
mod tests;
