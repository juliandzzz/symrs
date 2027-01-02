//! Exact scalars over `Q(α₁,…,αₖ)(x₁,…,xₘ)`. A compositum has one certified
//! primitive generator. Its power index is never a free expression symbol.

mod minimal_polynomial;

pub use minimal_polynomial::{MinimalPolynomialError, expr_minimal_polynomial};

use std::collections::HashMap;
use std::sync::Arc;

use num_bigint::BigInt;
use num_traits::{Signed, Zero};
use symrs_algebra::extension::{AlgExtElem, AlgebraicExtension, ExtensionError, merge_extensions};

use thiserror::Error;

use crate::math::{RationalFunctionError, RationalFunctionMatrix, RationalFunctionMatrixError};
use crate::{Expr, RationalFunction, Symbol};

#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum Error {
    #[error("expected {expected} power-basis coordinates, got {actual}")]
    CoordinateCount { expected: usize, actual: usize },
    #[error("exponent or dimension overflow")]
    ExponentOverflow,
    #[error("insufficient resources for {0}")]
    ResourceLimit(&'static str),
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error(transparent)]
    Expression(#[from] crate::ExprError),
    #[error(transparent)]
    Extension(#[from] symrs_algebra::extension::ExtensionError),
    #[error(transparent)]
    Coefficient(#[from] RationalFunctionError),
    #[error(transparent)]
    Matrix(#[from] RationalFunctionMatrixError),
}

pub type Result<T> = std::result::Result<T, Error>;

/// A fixed coordinate system for a collection of scalars. The default field
/// is the rational-function field with no algebraic constants adjoined.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AlgebraicScalarField {
    extension: Option<AlgebraicExtension>,
}

/// An exact rational function over algebraic constants. The power-basis index
/// is not a symbol, so even a variable named like a root binder stays free.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AlgebraicScalar(Value);

#[derive(Clone, Debug, Eq, PartialEq)]
enum Value {
    Rational(RationalFunction),
    Extension(AlgebraicExtension, Arc<[RationalFunction]>),
}

impl AlgebraicScalarField {
    /// Find a single power basis suitable for a whole matrix or operator.
    pub fn common_extension<'a>(
        values: impl IntoIterator<Item = &'a AlgebraicScalar>,
    ) -> Result<Self> {
        Ok(Self {
            extension: AlgebraicScalar::common_extension(values)?,
        })
    }

    pub fn extension(&self) -> Option<&AlgebraicExtension> {
        self.extension.as_ref()
    }

    pub fn degree(&self) -> usize {
        self.extension().map_or(1, AlgebraicExtension::degree)
    }

    pub fn coordinates(&self, scalar: &AlgebraicScalar) -> Result<Vec<RationalFunction>> {
        match self.extension() {
            Some(field) => scalar.in_field(field),
            None => scalar
                .as_rational_function()
                .map(|r| vec![r.clone()])
                .ok_or(ExtensionError::FieldMismatch.into()),
        }
    }

    /// Reassemble a scalar, descending to the rational base whenever possible.
    pub fn from_coordinates(&self, coordinates: Vec<RationalFunction>) -> Result<AlgebraicScalar> {
        let expected = self.degree();
        if coordinates.len() != expected {
            return Err(Error::CoordinateCount {
                expected,
                actual: coordinates.len(),
            });
        }
        Ok(match self.extension() {
            Some(field) => AlgebraicScalar::reduced(field.clone(), coordinates),
            None => coordinates[0].clone().into(),
        })
    }
}

impl From<AlgebraicExtension> for AlgebraicScalarField {
    fn from(field: AlgebraicExtension) -> Self {
        Self {
            extension: Some(field),
        }
    }
}

impl From<RationalFunction> for AlgebraicScalar {
    fn from(value: RationalFunction) -> Self {
        Self(Value::Rational(value))
    }
}

impl From<&RationalFunction> for AlgebraicScalar {
    fn from(value: &RationalFunction) -> Self {
        value.clone().into()
    }
}

impl From<&AlgebraicScalar> for AlgebraicScalar {
    fn from(value: &AlgebraicScalar) -> Self {
        value.clone()
    }
}

impl AlgebraicScalar {
    pub fn to_expr(&self) -> Result<Expr> {
        let Value::Extension(field, coordinates) = &self.0 else {
            return Ok(self.coordinates()[0].to_expr()?);
        };
        let mut terms = Vec::new();
        for (degree, coefficient) in coordinates.iter().enumerate() {
            symrs_core::check_cancelled()?;
            if coefficient.is_zero() {
                continue;
            }
            let term = coefficient.to_expr()?;
            terms.push(if degree == 0 {
                term
            } else {
                let power = Expr::pow(field.generator_expr().clone(), degree)?;
                Expr::mul([term, power])
            });
        }
        Ok(Expr::add(terms))
    }

    pub fn as_rational_function(&self) -> Option<&RationalFunction> {
        match &self.0 {
            Value::Rational(value) => Some(value),
            Value::Extension(..) => None,
        }
    }

    pub fn is_zero(&self) -> bool {
        self.as_rational_function()
            .is_some_and(RationalFunction::is_zero)
    }

    pub fn is_one(&self) -> bool {
        self.as_rational_function()
            .is_some_and(RationalFunction::is_one)
    }

    pub fn add(&self, other: &Self) -> Result<Self> {
        let Some(field) = common_field(self.field(), other.field())? else {
            return Ok(self.coordinates()[0].add(&other.coordinates()[0])?.into());
        };
        let mut sum = self.in_field(&field)?;
        for (slot, term) in sum.iter_mut().zip(other.in_field(&field)?) {
            symrs_core::check_cancelled()?;
            *slot = slot.add(&term)?;
        }
        Ok(Self::reduced(field, sum))
    }

    pub fn sub(&self, other: &Self) -> Result<Self> {
        self.add(&other.neg())
    }

    pub fn neg(&self) -> Self {
        match &self.0 {
            Value::Rational(value) => value.neg().into(),
            Value::Extension(field, coordinates) => Self(Value::Extension(
                field.clone(),
                coordinates.iter().map(RationalFunction::neg).collect(),
            )),
        }
    }

    pub fn mul(&self, other: &Self) -> Result<Self> {
        match (&self.0, &other.0) {
            (Value::Rational(a), Value::Rational(b)) => Ok(a.mul(b)?.into()),
            (Value::Rational(a), _) => other.map_coordinates(|b| Ok(a.mul(b)?)),
            (_, Value::Rational(b)) => self.map_coordinates(|a| Ok(a.mul(b)?)),
            (Value::Extension(a, _), Value::Extension(b, _)) => {
                let field = compositum(a, b)?;
                let left = self.in_field(&field)?;
                let right = other.in_field(&field)?;
                let mut product = vec![RationalFunction::zero(); field.degree()];
                let factors = right
                    .iter()
                    .rposition(|c| !c.is_zero())
                    .map_or(0, |i| i + 1);
                for (column, factor) in multiples(&field, left).zip(right).take(factors) {
                    let column = column?;
                    if !factor.is_zero() {
                        add_multiple(&mut product, &column, &factor)?;
                    }
                }
                Ok(Self::reduced(field, product))
            }
        }
    }

    pub fn div(&self, divisor: &Self) -> Result<Self> {
        if let Some(value) = divisor.as_rational_function() {
            return self.map_coordinates(|a| Ok(a.div(value)?));
        }
        self.mul(&divisor.reciprocal()?)
    }

    pub fn pow(mut self, exponent: &BigInt) -> Result<Self> {
        if exponent.is_negative() {
            self = self.reciprocal()?;
        }
        let mut power = exponent.magnitude().clone();
        let mut product = Self::from(RationalFunction::one());
        while !power.is_zero() {
            symrs_core::check_cancelled()?;
            if power.bit(0) {
                product = product.mul(&self)?;
            }
            power >>= 1;
            if !power.is_zero() {
                self = self.mul(&self)?;
            }
        }
        Ok(product)
    }

    pub fn reciprocal(&self) -> Result<Self> {
        let Value::Extension(field, coordinates) = &self.0 else {
            return Ok(self.coordinates()[0].reciprocal()?.into());
        };
        if let Some(values) = coordinates
            .iter()
            .map(RationalFunction::as_rational)
            .collect::<Option<Vec<_>>>()
        {
            return Ok(Self::constant(field.from_coefficients(values).inverse()?));
        }
        // Multiplication by a nonzero field element is invertible over Q(x).
        let degree = field.degree();
        let mut entries = Vec::new();
        let size = degree.checked_mul(degree).ok_or(Error::ExponentOverflow)?;
        entries
            .try_reserve_exact(size)
            .map_err(|_| Error::ResourceLimit("matrix allocation"))?;
        for column in self.multiplication_columns(field)? {
            entries.extend(column?);
        }
        let matrix = RationalFunctionMatrix::new(degree, degree, entries)?.transpose()?;
        let mut unit = vec![RationalFunction::zero(); degree];
        unit[0] = RationalFunction::one();
        let inverse = matrix.solve(&RationalFunctionMatrix::new(degree, 1, unit)?)?;
        Ok(Self::reduced(field.clone(), inverse.entries().to_vec()))
    }

    pub fn constant(value: AlgExtElem) -> Self {
        let field = value.field();
        let coordinates = (0..field.degree())
            .map(|i| RationalFunction::from_rational(value.coefficient(i)))
            .collect();
        Self::reduced(field.clone(), coordinates)
    }

    fn reduced(field: AlgebraicExtension, mut coordinates: Vec<RationalFunction>) -> Self {
        debug_assert_eq!(coordinates.len(), field.degree());
        if coordinates[1..].iter().all(RationalFunction::is_zero) {
            return coordinates.swap_remove(0).into();
        }
        Self(Value::Extension(field, coordinates.into()))
    }

    /// Coordinates in ascending powers in this scalar's own minimal presentation.
    pub fn coordinates(&self) -> &[RationalFunction] {
        match &self.0 {
            Value::Rational(value) => std::slice::from_ref(value),
            Value::Extension(_, coordinates) => coordinates,
        }
    }

    /// Free variables of the rational coordinates, possibly repeated. Root binders are excluded.
    pub fn symbols(&self) -> impl Iterator<Item = &Symbol> {
        self.coordinates().iter().flat_map(|f| {
            f.numerator()
                .variables()
                .iter()
                .chain(f.denominator().variables())
        })
    }

    /// Substitute free variables, fixing the algebraic constants.
    pub fn substitute(&self, values: &HashMap<Symbol, RationalFunction>) -> Result<Self> {
        self.map_coordinates(|c| Ok(c.substitute(values)?))
    }

    /// Apply a base-field operation (for instance differentiation) coefficientwise.
    pub fn map_coordinates<E: From<symrs_core::Cancelled>>(
        &self,
        mut operation: impl FnMut(&RationalFunction) -> std::result::Result<RationalFunction, E>,
    ) -> std::result::Result<Self, E> {
        match &self.0 {
            Value::Rational(value) => Ok(operation(value)?.into()),
            Value::Extension(field, coordinates) => {
                let mut result = Vec::with_capacity(coordinates.len());
                for coordinate in coordinates.iter() {
                    symrs_core::check_cancelled()?;
                    result.push(operation(coordinate)?);
                }
                Ok(Self::reduced(field.clone(), result))
            }
        }
    }

    /// A common constant field with compatible embeddings, or `None` for rational functions.
    pub fn common_extension<'a>(
        values: impl IntoIterator<Item = &'a Self>,
    ) -> Result<Option<AlgebraicExtension>> {
        let mut result = None;
        for value in values {
            symrs_core::check_cancelled()?;
            result = common_field(result.as_ref(), value.field())?;
        }
        Ok(result)
    }

    pub fn field(&self) -> Option<&AlgebraicExtension> {
        match &self.0 {
            Value::Rational(_) => None,
            Value::Extension(field, _) => Some(field),
        }
    }

    /// Columns of the base-linear map given by multiplication by this scalar.
    pub fn multiplication_columns(
        &self,
        field: &AlgebraicExtension,
    ) -> Result<impl Iterator<Item = Result<Vec<RationalFunction>>>> {
        Ok(multiples(field, self.in_field(field)?))
    }

    /// Rational-function coordinates in ascending powers of the generator of a
    /// field returned by [`Self::common_extension`] for this coefficient and its peers.
    pub fn in_field(&self, field: &AlgebraicExtension) -> Result<Vec<RationalFunction>> {
        let mut result = vec![RationalFunction::zero(); field.degree()];
        match &self.0 {
            Value::Rational(value) => result[0] = value.clone(),
            Value::Extension(source, values) if field == source => result.clone_from_slice(values),
            Value::Extension(source, values) => {
                let image = field.from_expr(source.generator_expr())?;
                let mut power = field.one();
                for value in values.iter() {
                    symrs_core::check_cancelled()?;
                    if !value.is_zero() {
                        for (i, slot) in result.iter_mut().enumerate() {
                            symrs_core::check_cancelled()?;
                            let coefficient = RationalFunction::from_rational(power.coefficient(i));
                            *slot = slot.add(&coefficient.mul(value)?)?;
                        }
                    }
                    power = power.mul(&image)?;
                }
            }
        }
        Ok(result)
    }
}

fn common_field(
    a: Option<&AlgebraicExtension>,
    b: Option<&AlgebraicExtension>,
) -> Result<Option<AlgebraicExtension>> {
    match (a, b) {
        (Some(a), Some(b)) => Ok(Some(compositum(a, b)?)),
        _ => Ok(a.or(b).cloned()),
    }
}

fn compositum(a: &AlgebraicExtension, b: &AlgebraicExtension) -> Result<AlgebraicExtension> {
    if a == b {
        return Ok(a.clone());
    }
    let (a, b) = if a.generator_expr() < b.generator_expr() {
        (a, b)
    } else {
        (b, a)
    };
    for (field, source) in [(a, b), (b, a)] {
        match field.from_expr(source.generator_expr()) {
            Ok(_) => return Ok(field.clone()),
            Err(ExtensionError::NotPolynomial) => {}
            Err(error) => return Err(error.into()),
        }
    }
    Ok(merge_extensions(&[a.clone(), b.clone()])?.0)
}

fn add_multiple(
    target: &mut [RationalFunction],
    source: &[RationalFunction],
    scale: &RationalFunction,
) -> Result<()> {
    for (slot, value) in target.iter_mut().zip(source) {
        symrs_core::check_cancelled()?;
        if !value.is_zero() {
            *slot = slot.add(&value.mul(scale)?)?;
        }
    }
    Ok(())
}

/// Columns of multiplication by a in the power basis: a, t a, …, t^(d-1) a.
fn multiples(
    field: &AlgebraicExtension,
    mut column: Vec<RationalFunction>,
) -> impl Iterator<Item = Result<Vec<RationalFunction>>> {
    let relation: Vec<_> = field
        .minimal_polynomial()
        .take(field.degree())
        .map(|value| RationalFunction::from_rational(-value))
        .collect();
    (0..field.degree()).map(move |index| {
        symrs_core::check_cancelled()?;
        if index != 0 {
            column.rotate_right(1);
            let leading = std::mem::replace(&mut column[0], RationalFunction::zero());
            if !leading.is_zero() {
                add_multiple(&mut column, &relation, &leading)?;
            }
        }
        Ok(column.clone())
    })
}

#[cfg(test)]
mod tests;
