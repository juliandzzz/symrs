use std::collections::HashMap;

use symrs_algebra::{Polynomial, RationalFunction, RationalFunctionError};
use symrs_core::{Expr, Symbol};

use super::RgError;

/// An exact formal expansion modulo `ε³`, with rational functions of fixed
/// parameters as coefficients. It is not a numerical approximation or a
/// resummation of the asymptotic series.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EpsilonExpansion([RationalFunction; 3]);

impl EpsilonExpansion {
    /// Coefficients in order `[ε⁰, ε¹, ε²]`.
    pub fn coefficients(&self) -> &[RationalFunction; 3] {
        &self.0
    }

    /// Renders the truncated polynomial using a fresh expansion symbol.
    pub fn to_expr(&self, epsilon: &Symbol) -> Result<Expr, RgError> {
        let [a, b, c] = &self.0;
        let epsilon = Expr::symbol(epsilon.name());
        Ok(Expr::add([
            a.to_expr()?,
            Expr::mul([
                epsilon.clone(),
                Expr::add([b.to_expr()?, Expr::mul([epsilon, c.to_expr()?])]),
            ]),
        ]))
    }

    pub(super) fn new(coefficients: [RationalFunction; 3]) -> Self {
        Self(coefficients)
    }

    pub(super) fn constant(value: RationalFunction) -> Self {
        Self([value, RationalFunction::zero(), RationalFunction::zero()])
    }

    pub(super) fn indeterminate() -> Self {
        Self([
            RationalFunction::zero(),
            RationalFunction::one(),
            RationalFunction::zero(),
        ])
    }

    pub(super) fn evaluate_polynomial(
        polynomial: &Polynomial,
        replacements: &HashMap<Symbol, Self>,
    ) -> Result<Self, RationalFunctionError> {
        let bases: Vec<_> = polynomial
            .variables()
            .iter()
            .map(|symbol| {
                replacements
                    .get(symbol)
                    .cloned()
                    .unwrap_or_else(|| Self::constant(RationalFunction::variable(symbol.clone())))
            })
            .collect();
        let mut sum = Self::constant(RationalFunction::zero());
        for (powers, coefficient) in polynomial.terms() {
            let mut term = Self::constant(RationalFunction::from_rational(coefficient.clone()));
            for (&power, base) in powers.iter().zip(&bases) {
                if power > 0 {
                    term = term.mul(&base.pow(power)?)?;
                }
            }
            sum = sum.add(&term)?;
        }
        Ok(sum)
    }

    pub(super) fn add(&self, other: &Self) -> Result<Self, RationalFunctionError> {
        let [a, b, c] = &self.0;
        let [d, e, f] = &other.0;
        Ok(Self([a.add(d)?, b.add(e)?, c.add(f)?]))
    }

    pub(super) fn sub(&self, other: &Self) -> Result<Self, RationalFunctionError> {
        let [a, b, c] = &self.0;
        let [d, e, f] = &other.0;
        Ok(Self([a.sub(d)?, b.sub(e)?, c.sub(f)?]))
    }

    pub(super) fn mul(&self, other: &Self) -> Result<Self, RationalFunctionError> {
        let [a, b, c] = &self.0;
        let [d, e, f] = &other.0;
        Ok(Self([
            a.mul(d)?,
            a.mul(e)?.add(&b.mul(d)?)?,
            a.mul(f)?.add(&b.mul(e)?)?.add(&c.mul(d)?)?,
        ]))
    }

    pub(super) fn div(&self, other: &Self) -> Result<Self, RationalFunctionError> {
        let [a, b, c] = &self.0;
        let [d, e, f] = &other.0;
        let constant = a.div(d)?;
        let linear = b.sub(&e.mul(&constant)?)?.div(d)?;
        let quadratic = c.sub(&f.mul(&constant)?)?.sub(&e.mul(&linear)?)?.div(d)?;
        Ok(Self([constant, linear, quadratic]))
    }

    fn pow(&self, mut exponent: u32) -> Result<Self, RationalFunctionError> {
        let mut product = Self::constant(RationalFunction::one());
        let mut base = self.clone();
        while exponent > 0 {
            if exponent % 2 == 1 {
                product = product.mul(&base)?;
            }
            exponent /= 2;
            if exponent > 0 {
                base = base.mul(&base)?;
            }
        }
        Ok(product)
    }
}
