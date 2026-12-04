use std::sync::Arc;

use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};

use super::embedding::Embedding;
use super::rational::{add, coefficients, inverse_mod, validated_modulus};
use super::{AlgebraicRoot, ComplexAlgebraicRoot, ExtensionError};
use crate::univariate::UniPolynomial;
use crate::{DomainCondition, Expr, ExprView};

/// A simple number field Q[t]/(m), with a caller-selected presentation of t.
#[derive(Clone, Debug)]
pub struct AlgebraicExtension(Arc<ExtensionData>);

#[derive(Debug)]
struct ExtensionData {
    modulus: UniPolynomial,
    generator_expr: Expr,
    embedding: Option<Embedding>,
    aliases: Vec<(Expr, UniPolynomial)>,
}

impl PartialEq for AlgebraicExtension {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
            || (self.modulus() == other.modulus()
                && self.generator_expr() == other.generator_expr())
    }
}

impl Eq for AlgebraicExtension {}

impl AlgebraicExtension {
    /// Certifies irreducibility over Q and normalizes the polynomial to monic.
    /// Coefficients are in ascending order. `generator_expr` names the chosen
    /// root and must denote a zero of the supplied polynomial. Except for
    /// rational labels, that interpretation is supplied by the caller.
    pub fn new(
        min_poly: impl IntoIterator<Item = BigRational>,
        generator_expr: Expr,
    ) -> Result<Self, ExtensionError> {
        let modulus = validated_modulus(min_poly.into_iter().collect())?;
        if !generator_expr.domain_conditions().is_empty()
            || generator_expr
                .as_rational()
                .is_some_and(|value| !modulus.evaluate(value).is_zero())
        {
            return Err(ExtensionError::AmbiguousEmbedding);
        }
        let embedding = Embedding::infer(&modulus, &generator_expr);
        Ok(Self::from_certified(modulus, generator_expr, embedding))
    }

    /// Creates a field with the supplied certified root as its generator.
    pub fn from_root(root: &AlgebraicRoot) -> Self {
        let (modulus, index, expression) = root.presentation();
        let embedding = Embedding::real(modulus.clone(), index);
        Self::from_certified(modulus, expression, Some(embedding))
    }

    /// Creates a field with the supplied certified nonreal root as its generator.
    pub fn from_complex_root(root: &ComplexAlgebraicRoot) -> Self {
        let (modulus, index, expression) = root.presentation();
        let embedding = Embedding::complex(modulus.clone(), index);
        Self::from_certified(modulus, expression, Some(embedding))
    }

    pub(super) fn from_certified(
        modulus: UniPolynomial,
        generator_expr: Expr,
        embedding: Option<Embedding>,
    ) -> Self {
        Self(Arc::new(ExtensionData {
            modulus,
            generator_expr,
            embedding,
            aliases: Vec::new(),
        }))
    }

    pub(super) fn embedding(&self) -> Option<&Embedding> {
        self.0.embedding.as_ref()
    }

    pub(super) fn with_aliases(
        self,
        sources: &[(&AlgebraicExtension, &AlgExtElem)],
    ) -> Result<Self, ExtensionError> {
        let mut aliases = Vec::new();
        for (source, image) in sources {
            let generator = (source.generator_expr().clone(), source.generator().value);
            for (name, value) in source.0.aliases.iter().chain(std::iter::once(&generator)) {
                let value = image.evaluate_rational(value)?.value;
                if let Some((_, prior)) = aliases.iter().find(|(existing, _)| existing == name) {
                    if prior != &value {
                        return Err(ExtensionError::AmbiguousEmbedding);
                    }
                } else {
                    aliases.push((name.clone(), value));
                }
            }
        }
        Ok(Self(Arc::new(ExtensionData {
            modulus: self.modulus().clone(),
            generator_expr: self.generator_expr().clone(),
            embedding: self.0.embedding.clone(),
            aliases,
        })))
    }

    pub(super) fn modulus(&self) -> &UniPolynomial {
        &self.0.modulus
    }

    /// Dimension of this field over Q.
    pub fn degree(&self) -> usize {
        self.modulus()
            .degree()
            .expect("certified positive-degree modulus")
    }

    /// Ascending coefficients of the monic minimal polynomial of the generator.
    pub fn minimal_polynomial(&self) -> impl Iterator<Item = BigRational> + '_ {
        coefficients(self.modulus())
    }

    /// The expression used to render the distinguished root.
    pub fn generator_expr(&self) -> &Expr {
        &self.0.generator_expr
    }

    pub fn zero(&self) -> AlgExtElem {
        AlgExtElem {
            field: self.clone(),
            value: UniPolynomial::zero(),
        }
    }

    pub fn one(&self) -> AlgExtElem {
        self.from_rational(BigRational::one())
    }

    pub fn generator(&self) -> AlgExtElem {
        self.reduce(UniPolynomial::monomial(1, BigRational::one()))
    }

    pub fn from_rational(&self, value: BigRational) -> AlgExtElem {
        AlgExtElem {
            field: self.clone(),
            value: UniPolynomial::constant(value),
        }
    }

    /// Evaluates a rational polynomial at the generator, reducing modulo m.
    pub fn from_coefficients(
        &self,
        coefficients: impl IntoIterator<Item = BigRational>,
    ) -> AlgExtElem {
        self.reduce(UniPolynomial::from_coefficients(coefficients))
    }

    /// Evaluates a generator expression, including division by provably nonzero elements.
    pub fn from_expr(&self, expression: &Expr) -> Result<AlgExtElem, ExtensionError> {
        for condition in expression.domain_conditions() {
            match condition {
                DomainCondition::NonZero(value) if !self.from_expr(value)?.is_zero() => {}
                DomainCondition::NonZero(_) => return Err(ExtensionError::DivisionByZero),
                DomainCondition::Predicate { .. } => return Err(ExtensionError::NotPolynomial),
            }
        }
        if let Some(value) = self.named_element(expression) {
            return Ok(value);
        }
        match expression.view() {
            ExprView::Rational(r) => Ok(self.from_rational(r.clone())),
            ExprView::Add(terms) => terms
                .iter()
                .try_fold(self.zero(), |sum, term| sum.add(&self.from_expr(term)?)),
            ExprView::Mul(factors) => factors.iter().try_fold(self.one(), |product, factor| {
                product.mul(&self.from_expr(factor)?)
            }),
            ExprView::Pow { base, exponent } => self
                .from_expr(base)?
                .pow(exponent.to_i64().ok_or(ExtensionError::ResourceLimit)?),
            _ => Err(ExtensionError::NotPolynomial),
        }
    }

    pub(super) fn named_element(&self, expression: &Expr) -> Option<AlgExtElem> {
        if expression == self.generator_expr() {
            return Some(self.generator());
        }
        self.0
            .aliases
            .iter()
            .find(|(name, _)| name == expression)
            .map(|(_, value)| self.reduce(value.clone()))
    }

    pub(super) fn require_same(&self, other: &Self) -> Result<(), ExtensionError> {
        if Arc::ptr_eq(&self.0, &other.0) || self == other {
            Ok(())
        } else {
            Err(ExtensionError::FieldMismatch)
        }
    }

    fn reduce(&self, value: UniPolynomial) -> AlgExtElem {
        let value = if value.degree() >= Some(self.degree()) {
            value
                .div_rem(self.modulus())
                .expect("nonzero minimal polynomial")
                .1
        } else {
            value
        };
        AlgExtElem {
            field: self.clone(),
            value,
        }
    }
}

/// An exact element in the power basis of its algebraic extension.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AlgExtElem {
    field: AlgebraicExtension,
    value: UniPolynomial,
}

impl AlgExtElem {
    pub fn field(&self) -> &AlgebraicExtension {
        &self.field
    }

    pub(super) fn map_generator(&self, image: &Self) -> Result<Self, ExtensionError> {
        image.evaluate_rational(&self.value)
    }

    fn evaluate_rational(&self, polynomial: &UniPolynomial) -> Result<Self, ExtensionError> {
        (0..polynomial.degree().map_or(0, |degree| degree + 1))
            .rev()
            .try_fold(self.field.zero(), |value, degree| {
                value
                    .mul(self)?
                    .add(&self.field.from_rational(polynomial.coefficient(degree)))
            })
    }

    /// Coefficient of t^degree in the reduced power-basis representative.
    pub fn coefficient(&self, degree: usize) -> BigRational {
        self.value.coefficient(degree)
    }

    pub fn is_zero(&self) -> bool {
        self.value.is_zero()
    }

    pub fn is_one(&self) -> bool {
        self.value.degree() == Some(0) && self.value.leading_coefficient().is_some_and(One::is_one)
    }

    /// Returns the embedded rational when the reduced element is constant.
    pub fn as_rational(&self) -> Option<BigRational> {
        (self.value.degree() <= Some(0)).then(|| self.coefficient(0))
    }

    pub fn add(&self, other: &Self) -> Result<Self, ExtensionError> {
        self.field.require_same(&other.field)?;
        Ok(self.field.reduce(add(&self.value, &other.value)))
    }

    pub fn sub(&self, other: &Self) -> Result<Self, ExtensionError> {
        self.field.require_same(&other.field)?;
        Ok(self.field.reduce(self.value.sub(&other.value)))
    }

    pub fn neg(&self) -> Self {
        self.field.reduce(self.value.neg())
    }

    pub fn mul(&self, other: &Self) -> Result<Self, ExtensionError> {
        self.field.require_same(&other.field)?;
        Ok(self.field.reduce(self.value.mul(&other.value)))
    }

    /// Uses the extended Euclidean algorithm in Q[t]; zero has no inverse.
    pub fn inverse(&self) -> Result<Self, ExtensionError> {
        if self.is_zero() {
            return Err(ExtensionError::DivisionByZero);
        }
        Ok(self
            .field
            .reduce(inverse_mod(&self.value, self.field.modulus())))
    }

    pub fn div(&self, other: &Self) -> Result<Self, ExtensionError> {
        self.field.require_same(&other.field)?;
        self.mul(&other.inverse()?)
    }

    pub fn pow(&self, exponent: i64) -> Result<Self, ExtensionError> {
        let mut base = if exponent < 0 {
            self.inverse()?
        } else {
            self.clone()
        };
        let mut power = exponent.unsigned_abs();
        let mut result = self.field.one();
        while power != 0 {
            if power & 1 == 1 {
                result = result.mul(&base)?;
            }
            power >>= 1;
            if power != 0 {
                base = base.mul(&base)?;
            }
        }
        Ok(result)
    }

    /// Renders the reduced element using the supplied radical or root expression.
    pub fn to_expr(&self) -> Expr {
        Expr::add(
            coefficients(&self.value)
                .enumerate()
                .filter(|(_, c)| !c.is_zero())
                .map(|(degree, c)| {
                    let constant = Expr::from_normalized_rational(c);
                    if degree == 0 {
                        constant
                    } else {
                        let power = Expr::pow(self.field.generator_expr().clone(), degree)
                            .expect("positive powers are defined");
                        Expr::mul([constant, power])
                    }
                }),
        )
    }
}
