use num_rational::BigRational;
use num_traits::One;

use super::rational::{factor_rational, is_square_free};
use super::{AlgExtElem, AlgebraicExtension, ExtPoly, ExtensionError};
use crate::Expr;
use crate::factorization::FactorizationLimits;
use crate::univariate::UniPolynomial;

/// Merges simple fields and returns the original generators in input order.
/// No extensions denotes Q. With intersecting fields, competing resultant
/// factors are resolved by the certified generator embeddings. A formal
/// label that does not distinguish these factors yields `AmbiguousEmbedding`.
pub fn merge_extensions(
    extensions: &[AlgebraicExtension],
) -> Result<(AlgebraicExtension, Vec<AlgExtElem>), ExtensionError> {
    let Some((first, rest)) = extensions.split_first() else {
        let rational = AlgebraicExtension::from_certified(
            UniPolynomial::monomial(1, BigRational::one()),
            Expr::integer(0),
            None,
        );
        return Ok((rational, Vec::new()));
    };
    let mut field = first.clone();
    let mut images = vec![field.generator()];
    for next in rest {
        let (merged, left, right) = merge_pair(&field, next)?;
        let merged = merged.with_aliases(&[(&field, &left), (next, &right)])?;
        let generator = merged.generator();
        let left = left.map_generator(&generator)?;
        images = images
            .iter()
            .map(|value| value.map_generator(&left))
            .collect::<Result<_, _>>()?;
        images.push(right.map_generator(&generator)?);
        field = merged;
    }
    Ok((field, images))
}

fn merge_pair(
    left: &AlgebraicExtension,
    right: &AlgebraicExtension,
) -> Result<(AlgebraicExtension, AlgExtElem, AlgExtElem), ExtensionError> {
    if left == right {
        return Ok((left.clone(), left.generator(), left.generator()));
    }
    if left.generator_expr() == right.generator_expr() {
        return Err(ExtensionError::AmbiguousEmbedding);
    }
    if let Some(value) = left.generator().as_rational() {
        return Ok((right.clone(), right.from_rational(value), right.generator()));
    }
    if let Some(value) = right.generator().as_rational() {
        return Ok((left.clone(), left.generator(), left.from_rational(value)));
    }
    let degree = left
        .degree()
        .checked_mul(right.degree())
        .ok_or(ExtensionError::ResourceLimit)?;
    if degree > FactorizationLimits::default().max_degree {
        return Err(ExtensionError::ResourceLimit);
    }
    // Each distinct ordered pair of conjugates gives a different sum except
    // at finitely many slopes (at most one per pair of sums).
    let bound = 1 + degree * (degree - 1) / 2;
    for c in 1..=bound {
        let scale = BigRational::from_integer(c.into());
        let scaled_right = UniPolynomial::from_coefficients(
            right
                .minimal_polynomial()
                .enumerate()
                .map(|(i, a)| a * scale.pow((right.degree() - i) as i32)),
        );
        let resultant = ExtPoly::embed(left, &scaled_right)
            .shift(&left.generator().neg())?
            .norm()?;
        if !is_square_free(&resultant) {
            continue;
        }
        let embedding = left
            .embedding()
            .zip(right.embedding())
            .map(|(a, b)| a.sum(b, scale.clone()));
        let mut factors: Vec<_> = factor_rational(&resultant)?
            .into_iter()
            .map(|(f, _)| f)
            .collect();
        let modulus = if factors.len() == 1 {
            factors.pop().expect("one candidate")
        } else {
            embedding
                .as_ref()
                .ok_or(ExtensionError::AmbiguousEmbedding)?
                .select(factors)?
        };
        let expression = Expr::add([
            left.generator_expr().clone(),
            Expr::mul([Expr::integer(c), right.generator_expr().clone()]),
        ]);
        let field = AlgebraicExtension::from_certified(modulus, expression, embedding);
        let (a, b) = recover_pair(&field, left.modulus(), &scaled_right, &scale)?;
        return Ok((field, a, b));
    }
    Err(ExtensionError::CertificationFailed)
}

fn recover_pair(
    field: &AlgebraicExtension,
    left: &UniPolynomial,
    scaled_right: &UniPolynomial,
    scale: &BigRational,
) -> Result<(AlgExtElem, AlgExtElem), ExtensionError> {
    let gamma = field.generator();
    let gamma_minus_y = ExtPoly::new(field, vec![gamma.clone(), field.one().neg()])?;
    let right_equation = (0..=scaled_right.degree().expect("positive degree"))
        .rev()
        .try_fold(ExtPoly::zero(field), |p, j| {
            p.mul(&gamma_minus_y)?.add(&ExtPoly::constant(
                field.from_rational(scaled_right.coefficient(j)),
            ))
        })?;
    let left_equation = ExtPoly::embed(field, left);
    let common = left_equation.gcd(&right_equation)?;
    if common.degree() != Some(1) {
        return Err(ExtensionError::CertificationFailed);
    }
    let alpha = common.coefficient(0).neg();
    if !left_equation.evaluate(&alpha)?.is_zero() || !right_equation.evaluate(&alpha)?.is_zero() {
        return Err(ExtensionError::CertificationFailed);
    }
    let beta = gamma
        .sub(&alpha)?
        .mul(&field.from_rational(scale.recip()))?;
    Ok((alpha, beta))
}
