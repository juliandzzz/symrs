use std::sync::Arc;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};

use super::embedding::Embedding;
use super::rational::{coefficients, validated_modulus};
use super::{AlgebraicRoot, ComplexAlgebraicRoot, ExtensionError};
use crate::factorization::FactorizationLimits;
use crate::univariate::UniPolynomial;
use crate::{DomainCondition, Expr, ExprView, integer_lcm};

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
        Self::new_with_limits(min_poly, generator_expr, FactorizationLimits::unbounded())
    }

    /// Certifies a simple field using the supplied rational factorization budget.
    pub fn new_with_limits(
        min_poly: impl IntoIterator<Item = BigRational>,
        generator_expr: Expr,
        limits: FactorizationLimits,
    ) -> Result<Self, ExtensionError> {
        let modulus = validated_modulus(min_poly.into_iter().collect(), limits)?;
        Self::from_irreducible(modulus, generator_expr)
    }

    /// Constructs Q(ζₙ) with a caller-supplied label for a primitive n-th root of unity.
    /// Cyclotomic polynomials are irreducible over Q by construction.
    pub fn cyclotomic(order: usize, generator_expr: Expr) -> Result<Self, ExtensionError> {
        use crate::factorization::{CyclotomicError, cyclotomic_polynomial};
        let modulus = cyclotomic_polynomial(order).map_err(|error| match error {
            CyclotomicError::ZeroOrder => ExtensionError::InvalidMinimalPolynomial,
            CyclotomicError::Allocation => ExtensionError::ResourceLimit,
            CyclotomicError::Cancelled(e) => ExtensionError::Cancelled(e),
        })?;
        Self::from_irreducible(modulus, generator_expr)
    }

    pub(super) fn from_irreducible(
        modulus: UniPolynomial,
        generator_expr: Expr,
    ) -> Result<Self, ExtensionError> {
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
        let value = value
            .residue(self.modulus())
            .expect("nonzero minimal polynomial");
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

/// Embed a rational into the coefficient field selected by a sample element.
pub trait RationalEmbedding {
    fn lift_rational(&self, value: BigRational) -> Self;
}

impl RationalEmbedding for BigRational {
    fn lift_rational(&self, value: BigRational) -> Self {
        value
    }
}

impl RationalEmbedding for AlgExtElem {
    fn lift_rational(&self, value: BigRational) -> Self {
        self.field.from_rational(value)
    }
}

impl AlgExtElem {
    pub fn field(&self) -> &AlgebraicExtension {
        &self.field
    }

    pub(crate) fn map_generator(&self, image: &Self) -> Result<Self, ExtensionError> {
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

    /// The reduced polynomial in the distinguished generator.
    pub fn power_basis(&self) -> &UniPolynomial {
        &self.value
    }

    /// Coefficient of t^degree in the reduced power-basis representative.
    pub fn coefficient(&self, degree: usize) -> BigRational {
        self.value.coefficient(degree)
    }

    /// Largest numerator or denominator bit length of a power-basis coordinate.
    pub fn coefficient_bits(&self) -> u64 {
        self.value.coefficient_bits()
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
        Ok(self.field.reduce(self.value.add(&other.value)))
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
        let value = if self.is_one() {
            other.value.clone()
        } else if other.is_one() {
            self.value.clone()
        } else if let Some(scalar) = self.as_rational() {
            other.value.scale(&scalar)
        } else if let Some(scalar) = other.as_rational() {
            self.value.scale(&scalar)
        } else {
            let lower = &self.field.modulus().coefficients()[..self.field.degree()];
            let length = self.value.coefficients().len() + other.value.coefficients().len() - 1;
            if length > lower.len() && !lower.iter().all(BigRational::is_integer) {
                return Ok(self.field.reduce(self.value.mul(&other.value)));
            }
            integral_product(&self.value, &other.value, lower)
        };
        Ok(Self {
            field: self.field.clone(),
            value,
        })
    }

    /// Uses the extended Euclidean algorithm in Q[t]; zero has no inverse.
    pub fn inverse(&self) -> Result<Self, ExtensionError> {
        if self.is_zero() {
            return Err(ExtensionError::DivisionByZero);
        }
        symrs_core::check_cancelled()?;
        if let Some(value) = self.as_rational() {
            return Ok(self.field.from_rational(value.recip()));
        }
        let value = self
            .value
            .inverse_mod(self.field.modulus())?
            .ok_or(ExtensionError::CertificationFailed)?;
        Ok(Self {
            field: self.field.clone(),
            value,
        })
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
            symrs_core::check_cancelled()?;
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

// For an integral generator, multiply and reduce in Z[t]/(m) after clearing
// each denominator once. Only the final coordinates require rational GCDs.
fn integral_product(
    left: &UniPolynomial,
    right: &UniPolynomial,
    modulus: &[BigRational],
) -> UniPolynomial {
    let (a, left) = clear_coordinates(left);
    let (b, right) = clear_coordinates(right);
    let mut product = vec![BigInt::zero(); left.len() + right.len() - 1];
    for (i, x) in left.iter().enumerate().filter(|(_, x)| !x.is_zero()) {
        for (slot, y) in product[i..].iter_mut().zip(&right) {
            if !y.is_zero() {
                *slot += x * y;
            }
        }
    }
    while product.len() > modulus.len() {
        let top = product.pop().expect("term of degree at least the modulus");
        if !top.is_zero() {
            let shift = product.len() - modulus.len();
            for (slot, coefficient) in product[shift..].iter_mut().zip(modulus) {
                if !coefficient.is_zero() {
                    *slot -= &top * coefficient.numer();
                }
            }
        }
    }
    let denominator = a * b;
    UniPolynomial::from_coefficients(product.into_iter().map(|n| {
        if denominator.is_one() {
            BigRational::from_integer(n)
        } else {
            BigRational::new(n, denominator.clone())
        }
    }))
}

fn clear_coordinates(value: &UniPolynomial) -> (BigInt, Vec<BigInt>) {
    let denominator = value
        .coefficients()
        .iter()
        .filter(|x| !x.is_integer())
        .fold(BigInt::one(), |d, x| integer_lcm(&d, x.denom()));
    let numerators = value
        .coefficients()
        .iter()
        .map(|x| {
            if x.denom() == &denominator {
                x.numer().clone()
            } else {
                x.numer() * (&denominator / x.denom())
            }
        })
        .collect();
    (denominator, numerators)
}

impl crate::fields::generic_ring::RingBase for AlgebraicExtension {
    type Element = AlgExtElem;

    fn map_i64(&self, n: i64) -> AlgExtElem {
        self.from_rational(BigRational::from_integer(n.into()))
    }

    fn zero(&self) -> AlgExtElem {
        AlgebraicExtension::zero(self)
    }

    fn one(&self) -> AlgExtElem {
        AlgebraicExtension::one(self)
    }

    fn add(&self, x: &AlgExtElem, y: &AlgExtElem) -> AlgExtElem {
        assert!(
            self.require_same(x.field()).is_ok(),
            "RingBase::add left operand belongs to a different algebraic extension"
        );
        x.add(y)
            .expect("RingBase::add operands belong to the same algebraic extension")
    }

    fn sub(&self, x: &AlgExtElem, y: &AlgExtElem) -> AlgExtElem {
        assert!(
            self.require_same(x.field()).is_ok(),
            "RingBase::sub left operand belongs to a different algebraic extension"
        );
        x.sub(y)
            .expect("RingBase::sub operands belong to the same algebraic extension")
    }

    fn mul(&self, x: &AlgExtElem, y: &AlgExtElem) -> AlgExtElem {
        assert!(
            self.require_same(x.field()).is_ok(),
            "RingBase::mul left operand belongs to a different algebraic extension"
        );
        x.mul(y)
            .expect("RingBase::mul operands belong to the same algebraic extension")
    }

    fn neg(&self, x: &AlgExtElem) -> AlgExtElem {
        assert!(
            self.require_same(x.field()).is_ok(),
            "RingBase::neg operand belongs to a different algebraic extension"
        );
        x.neg()
    }

    fn eq(&self, x: &AlgExtElem, y: &AlgExtElem) -> crate::fields::generic_ring::TruthValue {
        assert!(
            self.require_same(x.field()).is_ok() && self.require_same(y.field()).is_ok(),
            "RingBase::eq operands belong to a different algebraic extension"
        );
        (x == y).into()
    }

    fn is_zero(&self, x: &AlgExtElem) -> crate::fields::generic_ring::TruthValue {
        assert!(
            self.require_same(x.field()).is_ok(),
            "RingBase::is_zero operand belongs to a different algebraic extension"
        );
        x.is_zero().into()
    }

    fn try_div(
        &self,
        x: &AlgExtElem,
        y: &AlgExtElem,
    ) -> crate::fields::generic_ring::AlgebraResult<AlgExtElem> {
        self.require_same(x.field())
            .map_err(extension_to_algebra_error)?;
        self.require_same(y.field())
            .map_err(extension_to_algebra_error)?;
        x.div(y).map_err(extension_to_algebra_error)
    }

    fn try_inv(&self, x: &AlgExtElem) -> crate::fields::generic_ring::AlgebraResult<AlgExtElem> {
        self.require_same(x.field())
            .map_err(extension_to_algebra_error)?;
        x.inverse().map_err(extension_to_algebra_error)
    }
}

impl crate::fields::generic_ring::CanIsoFromTo<Self> for AlgebraicExtension {
    fn try_iso_from(
        &self,
        source: &Self,
        value: &AlgExtElem,
    ) -> crate::fields::generic_ring::AlgebraResult<AlgExtElem> {
        self.require_same(source)
            .map_err(extension_to_algebra_error)?;
        source
            .require_same(value.field())
            .map_err(extension_to_algebra_error)?;
        Ok(self.reduce(value.power_basis().clone()))
    }

    fn try_iso_to(
        &self,
        target: &Self,
        value: &AlgExtElem,
    ) -> crate::fields::generic_ring::AlgebraResult<AlgExtElem> {
        target.try_iso_from(self, value)
    }
}

fn extension_to_algebra_error(err: ExtensionError) -> crate::fields::generic_ring::AlgebraError {
    use crate::fields::generic_ring::AlgebraError;
    match err {
        ExtensionError::Cancelled(reason) => AlgebraError::Cancelled(reason),
        ExtensionError::DivisionByZero => AlgebraError::Domain("division by zero"),
        ExtensionError::FieldMismatch => AlgebraError::Domain("incompatible ring contexts"),
        _ => AlgebraError::Unable("exact algebraic field operation failed"),
    }
}

#[cfg(test)]
mod generic_ring_tests {
    use std::sync::Arc;

    use super::*;
    use crate::fields::generic_ring::{
        AlgebraError, CanIsoFromTo, RingBase, RingStore, TruthValue,
    };

    #[test]
    fn algebraic_extension_implements_ring_base_and_store() {
        let q = |n: i64| BigRational::from_integer(n.into());
        let k =
            AlgebraicExtension::new([q(-2), q(0), q(1)], Expr::apply("sqrt", [Expr::integer(2)]))
                .unwrap();
        let store = Arc::new(k.clone());
        let alpha = store.generator();
        let two = store.map_i64(2);
        let sq = RingBase::mul(store.ring(), &alpha, &alpha);
        assert_eq!(RingBase::eq(store.ring(), &sq, &two), TruthValue::True);
        let inv = store.try_inv(&alpha).unwrap();
        let prod = RingBase::mul(store.ring(), &alpha, &inv);
        assert_eq!(
            RingBase::eq(store.ring(), &prod, &RingBase::one(store.ring())),
            TruthValue::True
        );
        assert_eq!(
            store.try_inv(&RingBase::zero(store.ring())),
            Err(AlgebraError::Domain("division by zero"))
        );
        let other =
            AlgebraicExtension::new([q(-3), q(0), q(1)], Expr::apply("sqrt", [Expr::integer(3)]))
                .unwrap();
        assert_eq!(
            k.try_iso_from(&other, &other.generator()),
            Err(AlgebraError::Domain("incompatible ring contexts"))
        );
        let mapped = k.try_iso_to(&k, &alpha).unwrap();
        assert_eq!(RingBase::eq(&k, &mapped, &alpha), TruthValue::True);
    }
}
