use std::collections::HashMap;

use num_traits::{Signed, ToPrimitive};
use symrs_algebra::{Monomial, Polynomial};
use symrs_core::traversal::{free_symbols, substitute_symbols};

use crate::{Expr, ExprView, RationalFunction as Function, Symbol, exp, ln};

use super::polynomial::{base_coordinates, split};
use super::{Result, RischError, RischLimits, RischUnsupported};

/// An elementary transcendental generator with a certified constant field.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExtensionKind {
    /// A primitive generator t = log(u), with D(t) = D(u)/u.
    Logarithm,
    /// A hyperexponential generator t = exp(u), with D(t) = D(u) t.
    Exponential,
}

/// One verified extension of the preceding differential field.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TowerExtension {
    generator: Symbol,
    kind: ExtensionKind,
    argument: Function,
    growth: Function,
}

impl TowerExtension {
    pub fn generator(&self) -> &Symbol {
        &self.generator
    }
    pub fn kind(&self) -> ExtensionKind {
        self.kind
    }
    pub fn argument(&self) -> &Function {
        &self.argument
    }
    /// D(t) for a logarithm; D(t)/t for an exponential.
    pub fn growth(&self) -> &Function {
        &self.growth
    }
}

/// A differential tower starting at Q(x), with rational function coordinates.
///
/// Extensions are accepted only when their regularity can be established. In
/// particular, distinct names do not suffice to certify independent generators.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DifferentialTower {
    base: Symbol,
    extensions: Vec<TowerExtension>,
    limits: RischLimits,
}

impl DifferentialTower {
    pub fn new(base: Symbol) -> Self {
        Self::with_limits(base, RischLimits::default())
    }

    pub fn with_limits(base: Symbol, limits: RischLimits) -> Self {
        Self {
            base,
            extensions: Vec::new(),
            limits,
        }
    }

    /// Constructs the tower in dependency order and encodes the input in it.
    pub fn from_expression(
        expression: &Expr,
        base: &Symbol,
        limits: RischLimits,
    ) -> Result<(Self, Function)> {
        let mut tower = Self::with_limits(base.clone(), limits);
        let mut reserved = free_symbols(expression);
        reserved.insert(base.clone());
        let mut generators = symbol_candidates("t").filter(|symbol| !reserved.contains(symbol));
        let value = tower.compile(expression, &mut generators)?;
        Ok((tower, value))
    }

    pub fn base_variable(&self) -> &Symbol {
        &self.base
    }
    pub fn extensions(&self) -> &[TowerExtension] {
        &self.extensions
    }
    pub fn limits(&self) -> RischLimits {
        self.limits
    }

    /// Adjoins log(argument) or exp(argument), in coordinates of the existing tower.
    pub fn adjoin(
        &mut self,
        generator: Symbol,
        kind: ExtensionKind,
        argument: Function,
    ) -> Result<()> {
        if self.position(&generator).is_some() {
            return Err(RischError::DuplicateSymbol(generator));
        }
        if self.extensions.len() >= self.limits.max_extensions {
            return Err(RischUnsupported::Limit("tower length").into());
        }
        self.validate(&argument)?;
        let derivative = self.derive(&argument)?;
        if derivative.is_zero() {
            return Err(RischUnsupported::Extension(generator).into());
        }
        let growth = match kind {
            ExtensionKind::Logarithm => derivative.div(&argument)?,
            ExtensionKind::Exponential => derivative,
        };
        let regular = match kind {
            ExtensionKind::Logarithm => {
                self.level(&argument) == self.level(&growth) && self.regular_primitive(&growth)?
            }
            ExtensionKind::Exponential => self.regular_exponential(&argument, &growth)?,
        };
        if !regular {
            return Err(RischUnsupported::Extension(generator).into());
        }
        self.extensions.push(TowerExtension {
            generator,
            kind,
            argument,
            growth,
        });
        Ok(())
    }

    /// Applies D exactly, with D(x)=1 and the chain rule at each extension.
    pub fn differentiate(&self, value: &Function) -> Result<Function> {
        self.validate(value)?;
        self.derive(value)
    }

    /// Encodes an expression using only the already verified generators.
    pub fn encode(&self, expression: &Expr) -> Result<Function> {
        self.clone().compile(expression, &mut std::iter::empty())
    }

    /// Replaces rational function coordinates by their elementary expressions.
    pub fn to_expr(&self, value: &Function) -> Result<Expr> {
        self.validate(value)?;
        self.render(&value.to_expr()?)
    }

    pub(super) fn level(&self, value: &Function) -> usize {
        symbols(value)
            .map(|name| {
                self.position(name)
                    .expect("field coordinates are validated")
            })
            .max()
            .unwrap_or(0)
    }

    pub(super) fn fresh_symbol(&self, prefix: &str) -> Symbol {
        symbol_candidates(prefix)
            .find(|name| self.position(name).is_none())
            .expect("tower is finite")
    }

    pub(super) fn derive(&self, value: &Function) -> Result<Function> {
        let numerator = self.derive_polynomial(value.numerator())?;
        let derivative_denominator = self.derive_polynomial(value.denominator())?;
        numerator
            .sub(&derivative_denominator.mul(value)?)?
            .div(&Function::from_polynomial(value.denominator().clone()))
            .map_err(Into::into)
    }

    fn derive_polynomial(&self, polynomial: &Polynomial) -> Result<Function> {
        let mut derivative = Function::zero();
        for (index, variable) in polynomial.variables().iter().enumerate() {
            let partial = Polynomial {
                variables: polynomial.variables().to_vec(),
                terms: polynomial
                    .terms()
                    .filter(|(powers, _)| powers[index] > 0)
                    .map(|(powers, coefficient)| {
                        let mut powers = powers.to_vec();
                        let exponent = powers[index];
                        powers[index] -= 1;
                        (
                            Monomial(powers.into_boxed_slice()),
                            coefficient * num_bigint::BigInt::from(exponent),
                        )
                    })
                    .collect(),
            };
            let factor = match self
                .position(variable)
                .expect("field coordinates are validated")
            {
                0 => Function::one(),
                level => {
                    let extension = &self.extensions[level - 1];
                    match extension.kind {
                        ExtensionKind::Logarithm => extension.growth.clone(),
                        ExtensionKind::Exponential => extension
                            .growth
                            .mul(&Function::variable(variable.clone()))?,
                    }
                }
            };
            derivative = derivative.add(&factor.mul(&Function::from_polynomial(partial))?)?;
        }
        Ok(derivative)
    }

    pub(super) fn validate(&self, value: &Function) -> Result<()> {
        for symbol in symbols(value) {
            if self.position(symbol).is_none() {
                return Err(RischError::UnknownSymbol(symbol.clone()));
            }
        }
        for polynomial in [value.numerator(), value.denominator()] {
            if polynomial.terms().any(|(powers, _)| {
                powers
                    .iter()
                    .any(|degree| *degree as usize > self.limits.max_degree)
            }) {
                return Err(RischUnsupported::Limit("coordinate degree").into());
            }
        }
        Ok(())
    }

    fn position(&self, symbol: &Symbol) -> Option<usize> {
        if symbol == &self.base {
            Some(0)
        } else {
            self.extensions
                .iter()
                .position(|extension| extension.generator() == symbol)
                .map(|index| index + 1)
        }
    }

    fn regular_primitive(&self, growth: &Function) -> Result<bool> {
        let level = self.level(growth);
        let primitives = self.extensions[level..]
            .iter()
            .filter(|e| e.kind == ExtensionKind::Logarithm);
        if level == 0 {
            // Base logarithmic growths have only simple poles. A Q-linear
            // combination is an exact rational derivative iff it vanishes.
            let mut growths = Vec::new();
            for primitive in primitives {
                if self.level(primitive.growth()) != 0 {
                    return Ok(false);
                }
                growths.push(primitive.growth());
            }
            return Ok(base_coordinates(&growths, growth, &self.base)?.is_none());
        }
        if primitives.count() != 0 {
            return Ok(false);
        }
        let extension = &self.extensions[level - 1];
        has_normal_pole(
            growth,
            extension.generator(),
            extension.kind == ExtensionKind::Exponential,
        )
    }

    fn regular_exponential(&self, argument: &Function, growth: &Function) -> Result<bool> {
        let level = self.level(argument);
        if level == 0 {
            // In Q(x), a logarithmic derivative cannot equal the derivative of
            // a nonconstant rational argument. On ascending a primitive layer
            // logarithmic derivatives in the lower field come from below; on
            // ascending an exponential layer only integer powers of t can join.
            let mut rates = Vec::new();
            for extension in &self.extensions {
                if extension.kind() == ExtensionKind::Exponential {
                    if self.level(extension.argument()) != 0 {
                        return Ok(false);
                    }
                    rates.push(extension.growth());
                }
            }
            return Ok(base_coordinates(&rates, growth, &self.base)?.is_none());
        }
        // Across a regular primitive top, a logarithmic derivative in the lower field
        // comes from the lower field: having no normal divisors forces degree zero.
        if self.extensions[level..]
            .iter()
            .any(|extension| extension.kind == ExtensionKind::Exponential)
        {
            return Ok(false);
        }
        let extension = &self.extensions[level - 1];
        let exceptional_zero = extension.kind == ExtensionKind::Exponential;
        if has_normal_pole(argument, extension.generator(), exceptional_zero)? {
            return Ok(true);
        }
        // Logarithmic derivatives are bounded at infinity, and at t=0 when Dt/t lies below.
        let (numerator, denominator) = split(growth, extension.generator())?;
        Ok(numerator.degree() > denominator.degree()
            || (exceptional_zero
                && valuation_at_zero(&numerator) < valuation_at_zero(&denominator)))
    }

    fn compile(
        &mut self,
        expression: &Expr,
        generators: &mut impl Iterator<Item = Symbol>,
    ) -> Result<Function> {
        symrs_core::check_cancelled()?;
        let value = match expression.view() {
            ExprView::Rational(value) => Function::from_rational(value.clone()),
            ExprView::Symbol(symbol) if self.position(symbol).is_some() => {
                Function::variable(symbol.clone())
            }
            ExprView::Add(terms) => terms.iter().try_fold(Function::zero(), |sum, term| {
                Ok::<_, RischError>(sum.add(&self.compile(term, generators)?)?)
            })?,
            ExprView::Mul(factors) => {
                factors
                    .iter()
                    .try_fold(Function::one(), |product, factor| {
                        Ok::<_, RischError>(product.mul(&self.compile(factor, generators)?)?)
                    })?
            }
            ExprView::Pow { base, exponent } => {
                let degree = exponent
                    .abs()
                    .to_u32()
                    .filter(|degree| *degree as usize <= self.limits.max_degree)
                    .ok_or(RischUnsupported::Limit("input exponent"))?;
                let mut value = self.compile(base, generators)?.pow(degree)?;
                if exponent.is_negative() {
                    value = value.reciprocal()?;
                }
                value
            }
            ExprView::Function {
                function,
                args: [argument],
            } => {
                let kind = match function.name() {
                    "log" => ExtensionKind::Logarithm,
                    "exp" => ExtensionKind::Exponential,
                    _ => return Err(RischUnsupported::Expression.into()),
                };
                let argument = self.compile(argument, generators)?;
                match kind {
                    ExtensionKind::Exponential if argument.is_zero() => return Ok(Function::one()),
                    ExtensionKind::Logarithm if argument.is_one() => return Ok(Function::zero()),
                    _ => {}
                }
                if let Some(extension) = self
                    .extensions
                    .iter()
                    .find(|extension| extension.kind == kind && extension.argument == argument)
                {
                    return Ok(Function::variable(extension.generator.clone()));
                }
                let generator = generators.next().ok_or(RischUnsupported::Expression)?;
                self.adjoin(generator.clone(), kind, argument)?;
                Function::variable(generator)
            }
            _ => return Err(RischUnsupported::Expression.into()),
        };
        self.validate(&value)?;
        Ok(value)
    }

    pub(super) fn render(&self, expression: &Expr) -> Result<Expr> {
        let mut replacements = HashMap::new();
        for extension in &self.extensions {
            let argument =
                substitute_symbols(&extension.argument.to_expr()?, &replacements, rebuild)?;
            let value = match extension.kind {
                ExtensionKind::Logarithm => ln(argument),
                ExtensionKind::Exponential => exp(argument),
            };
            replacements.insert(extension.generator.clone(), value);
        }
        Ok(substitute_symbols(expression, &replacements, rebuild)?)
    }
}

fn symbol_candidates(prefix: &str) -> impl Iterator<Item = Symbol> {
    (0usize..).map(move |index| Symbol::new(format!("risch::{prefix}{index}")))
}

fn symbols(value: &Function) -> impl Iterator<Item = &Symbol> {
    value
        .numerator()
        .variables()
        .iter()
        .chain(value.denominator().variables())
}

fn rebuild(head: &str, args: Vec<Expr>) -> std::result::Result<Expr, crate::ExprError> {
    Ok(Expr::apply(head, args))
}

pub(super) fn valuation_at_zero(polynomial: &symrs_algebra::ParametricPolynomial) -> usize {
    (0..=polynomial
        .degree()
        .expect("valuation is only needed for nonzero polynomials"))
        .find(|degree| !polynomial.coefficient(*degree).is_zero())
        .expect("nonzero polynomial")
}

fn has_normal_pole(value: &Function, variable: &Symbol, exceptional_zero: bool) -> Result<bool> {
    let (_, denominator) = split(value, variable)?;
    let degree = denominator.degree().expect("nonzero denominator");
    Ok(if exceptional_zero {
        degree > valuation_at_zero(&denominator)
    } else {
        degree != 0
    })
}
