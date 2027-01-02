use symrs_algebra::{
    AlgExtElem, AlgebraicExtension,
    factorization::{CyclotomicError, cyclotomic_polynomial},
};
use symrs_core::{ExactConstant, Expr};

use super::FusionError;

pub(super) fn field(order: usize) -> Result<AlgebraicExtension, FusionError> {
    if order == 0 || i64::try_from(order).is_err() {
        return Err(FusionError::Invalid("invalid cyclotomic conductor"));
    }
    let modulus = cyclotomic_polynomial(order).map_err(|error| match error {
        CyclotomicError::Cancelled(reason) => FusionError::Cancelled(reason),
        _ => FusionError::Invalid("invalid cyclotomic conductor"),
    })?;
    let generator = Expr::apply(
        "Exp",
        [Expr::mul([
            Expr::rational(2, order)?,
            Expr::exact_constant(ExactConstant::Pi),
            Expr::exact_constant(ExactConstant::ImaginaryUnit),
        ])],
    );
    Ok(AlgebraicExtension::new(
        modulus.coefficients().iter().cloned(),
        generator,
    )?)
}

pub(super) fn conjugate(value: &AlgExtElem) -> Result<AlgExtElem, FusionError> {
    let field = value.field();
    let inverse = field.generator().inverse()?;
    (0..field.degree()).rev().try_fold(field.zero(), |acc, i| {
        Ok(acc
            .mul(&inverse)?
            .add(&field.from_rational(value.coefficient(i)))?)
    })
}
