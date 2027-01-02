//! Evaluation over the dependency closure, in definition order.

use super::*;
use crate::Polynomial;
use crate::ball::RealBall;

pub(super) type Involved<'a> = BTreeMap<Symbol, &'a Generator>;
pub(super) type Balls = BTreeMap<Symbol, ComplexBall>;

impl TowerContext {
    /// Evaluates using only certified enclosures of the defining operations.
    pub fn enclosure(
        &self,
        x: &TowerNumber,
        precision: BinaryPrecision,
    ) -> AlgebraResult<ComplexBall> {
        let value = self.get(x)?;
        if precision.bits() > self.limits.max_precision {
            return Err(AlgebraError::Unable("tower precision budget"));
        }
        let generators = self.involved(value)?;
        let balls = enclose_generators(&generators, precision)?;
        enclose(value, &balls, precision)
    }

    /// Evaluates a purely algebraic dependency closure in the absolute field.
    pub fn to_qqbar(&self, x: &TowerNumber) -> AlgebraResult<Qqbar> {
        let value = self.get(x)?;
        let generators = self.involved(value)?;
        let values = algebraic_generators(&generators)?;
        algebraic_value(value, &values)
    }

    pub(super) fn involved(&self, value: &Fraction) -> AlgebraResult<Involved<'_>> {
        let mut closure = BTreeMap::new();
        let mut stack = vec![value];
        while let Some(expr) = stack.pop() {
            check_cancelled()?;
            for f in [expr.numerator(), expr.denominator()] {
                for symbol in f.variables() {
                    let generator = &self.generators[symbol];
                    if closure.insert(symbol.clone(), generator).is_some() {
                        continue;
                    }
                    if closure.len() > self.limits.max_generators {
                        return Err(AlgebraError::Unable("tower generator budget"));
                    }
                    if let Generator::Step(_, argument) = generator {
                        stack.push(argument);
                    }
                }
            }
        }
        Ok(closure)
    }

    /// Keep disjoint summands in their own number fields: compare two roots
    /// by their canonical embeddings instead of constructing a compositum.
    pub(super) fn algebraic_zero(&self, f: &Polynomial) -> AlgebraResult<TruthValue> {
        if f.is_zero() {
            return Ok(TruthValue::True);
        }
        let expr = Fraction::from_polynomial(f.clone());
        let generators = self.involved(&expr)?;
        if generators.values().any(|g| {
            !matches!(
                g,
                Generator::Algebraic(_) | Generator::Step(Operation::Root(_), _)
            )
        }) {
            return Ok(TruthValue::Unknown);
        }
        let values = algebraic_generators(&generators)?;
        let mut terms = f.terms();
        let Some((powers, coefficient)) = terms.next_back() else {
            return Ok(TruthValue::True);
        };
        let rhs = algebraic_term(f, powers, &-coefficient, &values)?;
        let mut lhs = Qqbar::from_rational(BigRational::zero());
        for (powers, coefficient) in terms {
            let term = algebraic_term(f, powers, coefficient, &values)?;
            lhs = lhs.add(&term).map_err(exact)?;
        }
        Ok(TruthValue::from(lhs == rhs))
    }
}

pub(super) fn enclose_generators(
    generators: &Involved<'_>,
    p: BinaryPrecision,
) -> AlgebraResult<Balls> {
    let mut values = BTreeMap::from([(
        Symbol::from("_i"),
        ComplexBall::new(RealBall::zero(p), RealBall::one(p)),
    )]);
    for (symbol, g) in generators {
        check_cancelled()?;
        let result = match g {
            Generator::Pi => ComplexBall::pi(p).map_err(numeric),
            Generator::Algebraic(x) => x.enclosure(p).map_err(exact),
            Generator::Step(op, u) => {
                enclose(u, &values, p).and_then(|z| apply(*op, &z).map_err(numeric))
            }
        };
        match result {
            Ok(z) => {
                values.insert(symbol.clone(), z);
            }
            // A pole or unresolved cut can affect one subtree only. Do not
            // discard the remaining certified values for relation search.
            Err(AlgebraError::Unable(_)) => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(values)
}

fn apply(op: Operation, z: &ComplexBall) -> Result<ComplexBall, BallError> {
    match op {
        Operation::Exp => z.exp(),
        Operation::Log => z.ln(),
        Operation::Atan => z.atan(),
        Operation::Lambert(k) => z.lambert_w(k),
        Operation::Root(2) => Ok(z.sqrt()),
        Operation::Root(_) if z.is_zero() => Ok(z.clone()),
        Operation::Root(d) => z
            .ln()?
            .div(&ComplexBall::from_real(RealBall::from_integer(
                d,
                z.precision(),
            )))?
            .exp(),
    }
}

pub(super) fn enclose(
    x: &Fraction,
    values: &Balls,
    p: BinaryPrecision,
) -> AlgebraResult<ComplexBall> {
    let evaluate = |f: &Polynomial| {
        let mut sum = ComplexBall::zero(p);
        for (powers, coefficient) in f.terms() {
            check_cancelled()?;
            let mut term = ComplexBall::from_real(RealBall::from_rational(coefficient, p));
            for (symbol, &power) in f.variables().iter().zip(powers) {
                if power == 0 {
                    continue;
                }
                let value = values
                    .get(symbol)
                    .ok_or(AlgebraError::Unable("unresolved tower generator"))?;
                term = term.mul(&value.checked_pow_u32(power).map_err(numeric)?);
            }
            sum = sum.add(&term);
        }
        Ok::<_, AlgebraError>(sum)
    };
    evaluate(x.numerator())?
        .div(&evaluate(x.denominator())?)
        .map_err(numeric)
}

type Algebraics = BTreeMap<Symbol, Qqbar>;

fn algebraic_generators(generators: &Involved<'_>) -> AlgebraResult<Algebraics> {
    let mut values = BTreeMap::new();
    for (symbol, generator) in generators {
        check_cancelled()?;
        let value = match generator {
            Generator::Algebraic(value) => (**value).clone(),
            Generator::Step(Operation::Root(d), argument) => algebraic_value(argument, &values)?
                .nth_root(*d)
                .map_err(exact)?,
            _ => return Err(AlgebraError::Unable("not an algebraic tower")),
        };
        values.insert(symbol.clone(), value);
    }
    Ok(values)
}

fn algebraic_value(x: &Fraction, values: &Algebraics) -> AlgebraResult<Qqbar> {
    if let Some(q) = x.as_rational() {
        return Ok(Qqbar::from_rational(q));
    }
    let evaluate = |f: &Polynomial| {
        let mut sum = Qqbar::from_rational(BigRational::zero());
        for (powers, coefficient) in f.terms() {
            let term = algebraic_term(f, powers, coefficient, values)?;
            sum = sum.add(&term).map_err(exact)?;
        }
        Ok::<_, AlgebraError>(sum)
    };
    evaluate(x.numerator())?
        .div(&evaluate(x.denominator())?)
        .map_err(exact)
}

fn algebraic_term(
    f: &Polynomial,
    powers: &[u32],
    coefficient: &BigRational,
    values: &Algebraics,
) -> AlgebraResult<Qqbar> {
    check_cancelled()?;
    let mut term = Qqbar::from_rational(coefficient.clone());
    for (symbol, &power) in f.variables().iter().zip(powers) {
        if power != 0 {
            let factor = values[symbol].pow(i64::from(power)).map_err(exact)?;
            term = term.mul(&factor).map_err(exact)?;
        }
    }
    Ok(term)
}
