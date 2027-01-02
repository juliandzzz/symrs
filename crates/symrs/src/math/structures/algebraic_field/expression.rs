//! Import exact scalar expressions without treating radicals as indeterminates.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use symrs_algebra::extension::{
    AlgebraicExtension, AlgebraicRoot, ComplexAlgebraicRoot, ExtensionError,
};
use symrs_algebra::univariate::UniPolynomial;

use crate::math::{FactorizationLimits, RationalFunctionError, evaluate_real_algebraic_expression};
use crate::{ExactConstant, Expr, ExprView, Polynomial, RationalFunction};

use super::structures::algebraic_field::{AlgebraicScalar, Error as FieldError};

/// Import needs real-root isolation; base-field arithmetic does not.
#[derive(Clone, Debug, thiserror::Error, Eq, PartialEq)]
pub enum AlgebraicScalarImportError {
    #[error("expected a rational function over certified algebraic constants")]
    UnsupportedScalar,
    #[error(transparent)]
    Field(#[from] FieldError),
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error(transparent)]
    Expression(#[from] crate::ExprError),
    #[error(transparent)]
    Extension(#[from] symrs_algebra::extension::ExtensionError),
    #[error(transparent)]
    Radical(#[from] crate::math::AlgebraicExpressionRootError),
    #[error(transparent)]
    Embedding(#[from] crate::math::real_algebraic::AlgebraicPolynomialRootError),
    #[error(transparent)]
    Polynomial(#[from] crate::PolynomialError),
    #[error(transparent)]
    Coefficient(#[from] RationalFunctionError),
}

use AlgebraicScalarImportError as Error;
type Result<T> = std::result::Result<T, Error>;

impl TryFrom<Expr> for AlgebraicScalar {
    type Error = Error;

    fn try_from(value: Expr) -> Result<Self> {
        Self::from_expr(&value)
    }
}

impl TryFrom<&Expr> for AlgebraicScalar {
    type Error = Error;

    fn try_from(value: &Expr) -> Result<Self> {
        Self::from_expr(value)
    }
}

impl AlgebraicScalar {
    /// Import in field semantics, as for `RationalFunction::from_expr_algebraic`.
    /// Real radicals must be closed. `Root` and `ComplexRoot` bind their own
    /// polynomial variable, independent of the free coordinates.
    pub fn from_expr(expression: &Expr) -> Result<Self> {
        symrs_core::check_cancelled()?;
        match RationalFunction::from_expr_algebraic(expression) {
            Ok(value) => Ok(value.into()),
            Err(RationalFunctionError::UnsupportedExpression(_)) => Self::lower(expression),
            Err(error) => Err(error.into()),
        }
    }

    fn lower(expression: &Expr) -> Result<Self> {
        symrs_core::check_cancelled()?;
        match expression.view() {
            ExprView::Rational(r) => Ok(RationalFunction::from_rational(r.clone()).into()),
            ExprView::Symbol(s) => Ok(RationalFunction::variable(s.clone()).into()),
            ExprView::Add(terms) => terms
                .iter()
                .try_fold(Self::from(RationalFunction::zero()), |sum, term| {
                    Ok(sum.add(&Self::lower(term)?)?)
                }),
            ExprView::Mul(factors) => factors
                .iter()
                .try_fold(Self::from(RationalFunction::one()), |product, factor| {
                    Ok(product.mul(&Self::lower(factor)?)?)
                }),
            ExprView::Pow { base, exponent } => Ok(Self::lower(base)?.pow(exponent)?),
            ExprView::RationalPow { base, exponent } => Self::radical(base, exponent),
            ExprView::Function { function, args } => match (function.name(), args) {
                ("I", []) => {
                    let label = Expr::exact_constant(ExactConstant::ImaginaryUnit);
                    let field = AlgebraicExtension::new(
                        [BigRational::one(), BigRational::zero(), BigRational::one()],
                        label,
                    )?;
                    Ok(Self::constant(field.generator()))
                }
                ("sqrt" | "Sqrt", [base]) => {
                    Self::radical(base, &BigRational::new(1.into(), 2.into()))
                }
                (name @ ("Root" | "ComplexRoot"), [polynomial, index]) => {
                    let field = indexed_root(polynomial, index, name == "ComplexRoot")?;
                    Ok(Self::constant(field.generator()))
                }
                _ => Err(Error::UnsupportedScalar),
            },
        }
    }

    fn radical(base: &Expr, exponent: &BigRational) -> Result<Self> {
        let root_exponent = BigRational::new(BigInt::one(), exponent.denom().clone());
        let root = Expr::pow_rational(base.clone(), root_exponent)?;
        if let Some(value) = root.as_rational() {
            return Ok(
                Self::from(RationalFunction::from_rational(value.clone())).pow(exponent.numer())?
            );
        }
        if let Some(value) = base.as_rational() {
            let degree = exponent
                .denom()
                .to_usize()
                .ok_or(FieldError::ExponentOverflow)?;
            let len = degree
                .checked_add(1)
                .filter(|&len| {
                    len.checked_mul(std::mem::size_of::<BigRational>())
                        .is_some_and(|bytes| bytes <= 512 * 1024 * 1024)
                })
                .ok_or(ExtensionError::ResourceLimit)?;
            let mut modulus = Vec::new();
            modulus
                .try_reserve_exact(len)
                .map_err(|_| ExtensionError::ResourceLimit)?;
            modulus.resize(len, BigRational::zero());
            modulus[0] = -value;
            modulus[degree] = BigRational::one();
            match AlgebraicExtension::new(modulus, root.without_conditions()) {
                Ok(field) => return Ok(Self::constant(field.generator()).pow(exponent.numer())?),
                Err(ExtensionError::ReducibleMinimalPolynomial) => {}
                Err(error) => return Err(error.into()),
            }
        }
        // For nested or reducible radicals, isolate the principal real root
        // before picking an irreducible factor. Never guess a conjugate.
        let value = evaluate_real_algebraic_expression(&root)?;
        let field = crate::math::real_algebraic::extension_for_real(&value)?;
        Ok(Self::constant(field.generator()).pow(exponent.numer())?)
    }
}

fn indexed_root(polynomial: &Expr, index: &Expr, complex: bool) -> Result<AlgebraicExtension> {
    let index = index
        .as_rational()
        .filter(|n| n.is_integer())
        .and_then(ToPrimitive::to_usize)
        .ok_or(Error::UnsupportedScalar)?;
    let polynomial = Polynomial::from_expr(polynomial)?;
    let [variable] = polynomial.variables() else {
        return Err(Error::UnsupportedScalar);
    };
    let dense = UniPolynomial::from_polynomial(
        &polynomial,
        variable,
        FactorizationLimits::default().max_degree,
    )
    .map_err(|_| ExtensionError::ResourceLimit)?;
    let coefficients = dense.coefficients().iter().cloned();
    let field = if complex {
        AlgebraicExtension::from_complex_root(&ComplexAlgebraicRoot::new(coefficients, index)?)
    } else {
        AlgebraicExtension::from_root(&AlgebraicRoot::new(coefficients, index)?)
    };
    Ok(field)
}
