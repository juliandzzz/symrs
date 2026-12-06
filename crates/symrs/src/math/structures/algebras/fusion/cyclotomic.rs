use num_rational::BigRational;
use num_traits::One;
use symrs_algebra::{AlgExtElem, AlgebraicExtension, UniPolynomial};
use symrs_core::{ExactConstant, Expr};

use super::FusionError;

pub(super) fn field(order: usize) -> Result<AlgebraicExtension, FusionError> {
    if order == 0 || i64::try_from(order).is_err() {
        return Err(FusionError::Invalid("invalid cyclotomic conductor"));
    }
    let mut divisors = Vec::<(usize, UniPolynomial)>::new();
    for d in (1..=order).filter(|d| order.is_multiple_of(*d)) {
        let mut polynomial = UniPolynomial::monomial(d, BigRational::one()) - UniPolynomial::one();
        for (proper, factor) in &divisors {
            if d.is_multiple_of(*proper) {
                polynomial = polynomial
                    .exact_quotient(factor)
                    .expect("cyclotomic divisor");
            }
        }
        divisors.push((d, polynomial));
    }
    let (_, modulus) = divisors.pop().expect("positive conductor");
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
