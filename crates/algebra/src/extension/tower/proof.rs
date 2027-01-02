//! Reduction modulo verified triangular equations.

use super::evaluation::Involved;
use super::*;
use crate::Polynomial;

/// Each rule x^d = rhs is a proved identity. Its right hand side uses only
/// earlier symbols, so one reverse pass terminates even after substitution.
#[derive(Default)]
pub(super) struct Rules(BTreeMap<Symbol, (u32, Fraction)>);

impl Rules {
    pub(super) fn from_definitions(involved: &Involved<'_>) -> AlgebraResult<Self> {
        let mut rules = Self::default();
        rules.record(Symbol::from("_i"), 2, integer(-1));
        for (symbol, g) in involved {
            check_cancelled()?;
            match g {
                Generator::Step(Operation::Root(d), u) => {
                    rules.record(symbol.clone(), *d, u.clone())
                }
                Generator::Step(Operation::Exp, u) => {
                    // The defining equations hold even if a numerical branch
                    // certificate for W or Log is unavailable at this precision.
                    let [s] = u.numerator().variables() else {
                        continue;
                    };
                    if u != &Fraction::variable(s.clone()) {
                        continue;
                    }
                    match involved.get(s) {
                        Some(Generator::Step(Operation::Lambert(_), z)) => {
                            rules.record(symbol.clone(), 1, z.div(u).map_err(formal)?)
                        }
                        Some(Generator::Step(Operation::Log, z)) => {
                            rules.record(symbol.clone(), 1, z.clone())
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
        Ok(rules)
    }

    pub(super) fn record(&mut self, symbol: Symbol, degree: u32, rhs: Fraction) {
        self.0.insert(symbol, (degree, rhs));
    }

    pub(super) fn improves(&self, symbol: &Symbol, degree: u32) -> bool {
        self.0.get(symbol).is_none_or(|(d, _)| degree < *d)
    }

    pub(super) fn reduce(&self, x: &Fraction) -> AlgebraResult<Fraction> {
        let mut out = x.clone();
        for (symbol, (degree, rhs)) in self.0.iter().rev() {
            check_cancelled()?;
            if !out.numerator().variables().contains(symbol)
                && !out.denominator().variables().contains(symbol)
            {
                continue;
            }
            if *degree == 1 {
                out = out
                    .substitute(&HashMap::from([(symbol.clone(), rhs.clone())]))
                    .map_err(formal)?;
            } else {
                let reduce = |f| reduce_power(f, symbol, *degree, rhs);
                out = reduce(out.numerator())?
                    .div(&reduce(out.denominator())?)
                    .map_err(formal)?;
            }
        }
        Ok(out)
    }
}

fn reduce_power(
    f: &Polynomial,
    symbol: &Symbol,
    degree: u32,
    rhs: &Fraction,
) -> AlgebraResult<Fraction> {
    let Some(j) = f.variables().iter().position(|v| v == symbol) else {
        return Ok(Fraction::from_polynomial(f.clone()));
    };
    if f.terms().all(|(powers, _)| powers[j] < degree) {
        return Ok(Fraction::from_polynomial(f.clone()));
    }
    let mut sum = Fraction::zero();
    for (powers, coefficient) in f.terms() {
        check_cancelled()?;
        let mut term = Fraction::from_rational(coefficient.clone());
        let q = powers[j] / degree;
        if q != 0 {
            term = term.mul(&rhs.pow(q).map_err(formal)?).map_err(formal)?;
        }
        for (v, &n) in f.variables().iter().zip(powers) {
            let power = if v == symbol { n % degree } else { n };
            if power == 0 {
                continue;
            }
            let factor = Fraction::variable(v.clone()).pow(power).map_err(formal)?;
            term = term.mul(&factor).map_err(formal)?;
        }
        sum = sum.add(&term).map_err(formal)?;
    }
    Ok(sum)
}
