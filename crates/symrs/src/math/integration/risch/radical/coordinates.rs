//! Algebraic coordinates for compilation and independent replay of a primitive.

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive};
use symrs_algebra::{Monomial, Polynomial};
use symrs_core::check_cancelled;

use crate::{Expr, ExprView, RationalFunction as Function, Symbol, free_symbols};

use super::{Result, RischLimits, RischUnsupported};

pub(in crate::math::integration::risch) struct Coordinates {
    occupied: BTreeSet<Symbol>,
    limits: RischLimits,
    pub atoms: Vec<(Symbol, Expr)>,
    pub roots: Vec<Root>,
}

pub(in crate::math::integration::risch) struct Root {
    pub symbol: Symbol,
    pub expression: Expr,
    pub degree: u32,
    pub radicand: Function,
}

impl Coordinates {
    pub fn new(input: &Expr, limits: RischLimits) -> Self {
        Self {
            occupied: free_symbols(input),
            limits,
            atoms: Vec::new(),
            roots: Vec::new(),
        }
    }

    /// The purely quadratic chart needed for conic and multiple-root descent.
    pub fn quadratic_roots(&self) -> Option<&[Root]> {
        (self.atoms.is_empty()
            && !self.roots.is_empty()
            && self.roots.iter().all(|r| r.degree == 2))
        .then_some(&self.roots)
    }

    /// A parallel system has a single algebraic coordinate. Reject larger
    /// covers before deciding the sheet support or taking a conjugate.
    pub(super) fn simple_root(&self) -> Result<Option<&Root>> {
        match self.roots.as_slice() {
            [] => Ok(None),
            [root] => Ok(Some(root)),
            _ => Err(RischUnsupported::Expression.into()),
        }
    }

    /// Reduce the signed relation last, separately from any principal roots
    /// of the same radicand already present in the expression.
    pub(super) fn reduce_on_circle(
        &mut self,
        expression: &Expr,
        sine: &Expr,
        cosine: Expr,
    ) -> Result<Function> {
        let s = self.encode(sine)?;
        let c = self.encode(&cosine)?;
        let value = self.encode(expression)?;
        let circle = Root {
            symbol: c.numerator().variables()[0].clone(),
            expression: cosine,
            degree: 2,
            radicand: Function::one().sub(&s.pow(2)?)?,
        };
        circle.reduce_fraction(self.reduce(value)?)
    }

    pub fn encode(&mut self, value: &Expr) -> Result<Function> {
        check_cancelled()?;
        Ok(match value.view() {
            ExprView::Rational(r) => Function::from_rational(r.clone()),
            ExprView::Symbol(s) => Function::variable(s.clone()),
            ExprView::Add(terms) => {
                let mut sum = Function::zero();
                for term in terms {
                    sum = sum.add(&self.encode(term)?)?;
                }
                sum
            }
            ExprView::Mul(factors) => {
                let mut product = Function::one();
                for factor in factors {
                    product = product.mul(&self.encode(factor)?)?;
                }
                product
            }
            ExprView::Pow { base, exponent } => {
                let base = self.encode(base)?;
                self.power(&base, exponent)?
            }
            ExprView::RationalPow { base, exponent } => {
                self.radical(base, exponent.numer(), exponent.denom())?
            }
            ExprView::Function {
                function,
                args: [base],
            } if function.name() == "sqrt" => self.radical(base, &1.into(), &2.into())?,
            ExprView::Function { .. } => {
                let plain = value.without_conditions();
                if let Some((symbol, _)) = self
                    .atoms
                    .iter()
                    .find(|(_, v)| v.without_conditions() == plain)
                {
                    return Ok(Function::variable(symbol.clone()));
                }
                if self.atoms.len() >= self.limits.max_extensions {
                    return Err(RischUnsupported::Limit("tower extensions").into());
                }
                let symbol = self.fresh();
                self.atoms.push((symbol.clone(), value.clone()));
                Function::variable(symbol)
            }
        })
    }

    fn fresh(&mut self) -> Symbol {
        let symbol = (self.occupied.len()..)
            .map(|i| Symbol::new(format!("risch::radical{i}")))
            .find(|s| !self.occupied.contains(s))
            .expect("a finite expression has finitely many symbols");
        self.occupied.insert(symbol.clone());
        symbol
    }

    fn power(&self, base: &Function, exponent: &BigInt) -> Result<Function> {
        let n = exponent
            .abs()
            .to_u32()
            .filter(|&n| n as usize <= self.limits.max_degree)
            .ok_or(RischUnsupported::Limit("coordinate degree"))?;
        let power = base.pow(n)?;
        Ok(if exponent.is_negative() {
            power.reciprocal()?
        } else {
            power
        })
    }

    fn radical(
        &mut self,
        base: &Expr,
        numerator: &BigInt,
        denominator: &BigInt,
    ) -> Result<Function> {
        let degree = denominator
            .to_u32()
            .filter(|&n| n as usize <= self.limits.max_degree)
            .ok_or(RischUnsupported::Limit("radical degree"))?;
        let radicand = self.encode(base)?;
        let (quotient, residue) = numerator.div_mod_floor(denominator);
        let factor = self.power(&radicand, &quotient)?;
        // Only powers of the same real root are combined. In particular no
        // nested root is flattened and sqrt(g^2) is never replaced by g.
        let symbol = if let Some(root) = self
            .roots
            .iter()
            .find(|r| r.degree == degree && r.radicand == radicand)
        {
            root.symbol.clone()
        } else {
            let symbol = self.fresh();
            self.roots.push(Root {
                symbol: symbol.clone(),
                expression: Expr::pow_rational(
                    base.clone(),
                    BigRational::new(BigInt::one(), denominator.clone()),
                )?,
                degree,
                radicand,
            });
            symbol
        };
        Ok(factor.mul(&self.power(&Function::variable(symbol), &residue)?)?)
    }

    /// Clear a quadratic denominator by its conjugate, without extending the
    /// constant field. A vanishing norm does not license division.
    pub fn normal_form(&self, value: Function) -> Result<Function> {
        let value = self.reduce(value)?;
        let Some(root) = self.roots.first() else {
            return Ok(value);
        };
        let denominator = value.denominator();
        let Some(index) = denominator
            .variables()
            .iter()
            .position(|v| v == &root.symbol)
        else {
            return Ok(value);
        };
        if !denominator.terms().any(|(powers, _)| powers[index] != 0) {
            return Ok(value);
        }
        let mut conjugate = denominator.clone();
        if root.degree != 2 {
            return Err(RischUnsupported::Expression.into());
        }
        for (powers, coefficient) in &mut conjugate.terms {
            if powers.0[index] == 1 {
                *coefficient = -&*coefficient;
            }
        }
        let conjugate = Function::from_polynomial(conjugate);
        let norm = self.reduce(Function::from_polynomial(denominator.clone()).mul(&conjugate)?)?;
        if norm.is_zero() {
            return Err(RischUnsupported::Expression.into());
        }
        let product = Function::from_polynomial(value.numerator().clone()).mul(&conjugate)?;
        Ok(self.reduce(product)?.div(&norm)?)
    }

    pub fn reduce(&self, mut value: Function) -> Result<Function> {
        // Radicands can only mention earlier coordinates, hence descending order.
        for root in self.roots.iter().rev() {
            value = root.reduce_fraction(value)?;
        }
        Ok(value)
    }
}

impl Root {
    fn reduce_fraction(&self, value: Function) -> Result<Function> {
        let numerator = self.reduce_polynomial(value.numerator())?;
        let denominator = self.reduce_polynomial(value.denominator())?;
        if denominator.is_zero() {
            return Err(RischUnsupported::Expression.into());
        }
        Ok(numerator.div(&denominator)?)
    }

    fn reduce_polynomial(&self, polynomial: &Polynomial) -> Result<Function> {
        let vars = polynomial.variables();
        let Some(index) = vars.iter().position(|v| v == &self.symbol) else {
            return Ok(Function::from_polynomial(polynomial.clone()));
        };
        let mut blocks = BTreeMap::new();
        for (powers, coefficient) in polynomial.terms() {
            check_cancelled()?;
            let mut powers = powers.to_vec();
            let quotient = powers[index] / self.degree;
            powers[index] %= self.degree;
            let block = blocks.entry(quotient).or_insert_with(|| Polynomial {
                variables: vars.to_vec(),
                terms: BTreeMap::new(),
            });
            block
                .terms
                .insert(Monomial(powers.into_boxed_slice()), coefficient.clone());
        }
        let mut result = Function::zero();
        for (power, block) in blocks {
            let term = Function::from_polynomial(block).mul(&self.radicand.pow(power)?)?;
            result = result.add(&term)?;
        }
        Ok(result)
    }
}
