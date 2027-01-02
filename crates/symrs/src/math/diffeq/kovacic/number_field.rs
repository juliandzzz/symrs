//! Exact splitting fields in a rational power basis.

use num_rational::BigRational;
use symrs_algebra::factorization::FactorizationLimits;
use symrs_algebra::{
    AlgExtElem, AlgebraicExtension, AlgebraicRoot, ComplexAlgebraicRoot, ExtPoly, ExtensionError,
    factor_over_extension,
};
use symrs_core::Expr;

use super::KovacicError;

/// Splits a nonzero square-free polynomial, returning its roots in one field.
pub(super) fn split(
    mut field: AlgebraicExtension,
    polynomial: ExtPoly,
) -> Result<(AlgebraicExtension, Vec<AlgExtElem>), KovacicError> {
    let mut pending = vec![polynomial];
    let mut roots = Vec::new();
    while let Some(polynomial) = pending.pop() {
        let factors = factor_over_extension(&polynomial)?;
        let mut nonlinear = Vec::new();
        for (factor, _) in factors.factors() {
            if factor.degree() == Some(1) {
                roots.push(factor.coefficient(0).neg());
            } else {
                nonlinear.push(factor);
            }
        }
        let mut nonlinear = nonlinear.into_iter();
        let Some(factor) = nonlinear.next() else {
            continue;
        };
        let (old_generator, root) = adjoin_root(&field, factor)?;
        field = root.field().clone();
        pending = pending
            .iter()
            .chain(nonlinear)
            .map(|factor| embed_polynomial(factor, &old_generator))
            .collect::<Result<_, _>>()?;
        roots = roots
            .iter()
            .map(|root| embed(root, &old_generator))
            .collect::<Result<_, _>>()?;

        let linear = ExtPoly::new(&field, vec![root.neg(), field.one()])?;
        pending.push(embed_polynomial(factor, &old_generator)?.exact_div(&linear)?);
        roots.push(root);
    }
    Ok((field, roots))
}

/// Returns the image of the old generator and one root of an irreducible polynomial.
pub(super) fn adjoin_root(
    old_field: &AlgebraicExtension,
    irreducible: &ExtPoly,
) -> Result<(AlgExtElem, AlgExtElem), KovacicError> {
    let degree = irreducible.degree().expect("positive-degree irreducible");
    if degree == 1 {
        let root = irreducible
            .coefficient(0)
            .neg()
            .div(&irreducible.coefficient(1))?;
        return Ok((old_field.generator(), root));
    }

    let norm_degree = degree
        .checked_mul(old_field.degree())
        .ok_or(KovacicError::DegreeOverflow)?;
    if norm_degree > FactorizationLimits::default().max_degree {
        return Err(KovacicError::FactorizationLimit);
    }
    let (field, slope) = primitive_field(old_field, irreducible, norm_degree)?;
    recover_generators(old_field, irreducible, &field, &slope)
}

/// Evaluates the old power-basis coordinates at the image of the old generator.
pub(super) fn embed(
    value: &AlgExtElem,
    generator_image: &AlgExtElem,
) -> Result<AlgExtElem, KovacicError> {
    let field = generator_image.field();
    if let Some(rational) = value.as_rational() {
        return Ok(field.from_rational(rational));
    }
    (0..value.field().degree())
        .rev()
        .try_fold(field.zero(), |acc, degree| {
            Ok(acc
                .mul(generator_image)?
                .add(&field.from_rational(value.coefficient(degree)))?)
        })
}

/// Realizes the formal generator at one certified algebraic root.
pub(super) fn generator_expression(field: &AlgebraicExtension) -> Result<Expr, KovacicError> {
    match AlgebraicRoot::new(field.minimal_polynomial(), 0) {
        Ok(root) => Ok(root.to_expr()),
        Err(ExtensionError::RootIndexOutOfBounds { root_count: 0, .. }) => {
            Ok(ComplexAlgebraicRoot::new(field.minimal_polynomial(), 0)?.to_expr())
        }
        Err(error) => Err(error.into()),
    }
}

fn embed_polynomial(
    polynomial: &ExtPoly,
    generator_image: &AlgExtElem,
) -> Result<ExtPoly, KovacicError> {
    let degree = polynomial.degree().expect("nonzero factor");
    let coefficients = (0..=degree)
        .map(|i| embed(&polynomial.coefficient(i), generator_image))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(ExtPoly::new(generator_image.field(), coefficients)?)
}

fn primitive_field(
    old_field: &AlgebraicExtension,
    irreducible: &ExtPoly,
    norm_degree: usize,
) -> Result<(AlgebraicExtension, BigRational), KovacicError> {
    let alpha = old_field.generator();
    // For embeddings of K(beta), each pair of distinct (alpha, beta) images
    // can collide at at most one slope in gamma = beta + c*alpha.
    for c in 0..=norm_degree * (norm_degree - 1) / 2 {
        let slope = BigRational::from_integer(c.into());
        let shift = alpha.mul(&old_field.from_rational(-&slope))?;
        let norm = irreducible.shift(&shift)?.norm()?;
        if norm.gcd(&norm.derivative()).degree() == Some(0) {
            // The norm has one root per embedding of K(beta). With no
            // collisions it is proportional to the minimal polynomial of gamma.
            let field = AlgebraicExtension::new(
                (0..=norm_degree).map(|i| norm.coefficient(i)),
                Expr::symbol("_kovacic_field_generator"),
            )?;
            return Ok((field, slope));
        }
    }
    Err(KovacicError::CertificationFailed)
}

fn recover_generators(
    old_field: &AlgebraicExtension,
    irreducible: &ExtPoly,
    field: &AlgebraicExtension,
    slope: &BigRational,
) -> Result<(AlgExtElem, AlgExtElem), KovacicError> {
    let gamma = field.generator();
    let negative_slope = field.from_rational(-slope);
    let beta_polynomial = ExtPoly::new(field, vec![gamma.clone(), negative_slope.clone()])?;
    let degree = irreducible.degree().expect("positive-degree irreducible");
    // In the new field, alpha is the unique common root of its old
    // modulus and f(gamma - c*T; T). Evaluate f by Horner in gamma - c*T.
    let equation = (0..=degree)
        .rev()
        .try_fold(ExtPoly::zero(field), |sum, j| {
            let coefficient = irreducible.coefficient(j);
            let coefficient_in_t = ExtPoly::from_rationals(
                field,
                (0..old_field.degree()).map(|i| coefficient.coefficient(i)),
            );
            sum.mul(&beta_polynomial)?.add(&coefficient_in_t)
        })?;
    let old_modulus = ExtPoly::from_rationals(field, old_field.minimal_polynomial());
    let common = old_modulus.gcd(&equation)?;
    if common.degree() != Some(1) {
        return Err(KovacicError::CertificationFailed);
    }
    let alpha = common.coefficient(0).neg();
    let beta = gamma.add(&alpha.mul(&negative_slope)?)?;
    Ok((alpha, beta))
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs_algebra::merge_extensions;

    fn polynomial(field: &AlgebraicExtension, coefficients: &[i64]) -> ExtPoly {
        ExtPoly::from_rationals(
            field,
            coefficients
                .iter()
                .map(|&c| BigRational::from_integer(c.into())),
        )
    }

    #[test]
    fn splits_cubic_and_imaginary_pair_in_one_exact_field() {
        let (rationals, _) = merge_extensions(&[]).unwrap();
        let cubic = polynomial(&rationals, &[-2, 0, 0, 1]);
        let quadratic = polynomial(&rationals, &[1, 0, 1]);
        let (field, roots) = split(rationals.clone(), cubic.mul(&quadratic).unwrap()).unwrap();
        assert_eq!(field.degree(), 12);
        assert_eq!(roots.len(), 5);

        let cubic = polynomial(&field, &[-2, 0, 0, 1]);
        let quadratic = polynomial(&field, &[1, 0, 1]);
        let mut counts = (0, 0);
        for (i, root) in roots.iter().enumerate() {
            assert!(!roots[..i].contains(root));
            let is_cubic_root = cubic.evaluate(root).unwrap().is_zero();
            let is_quadratic_root = quadratic.evaluate(root).unwrap().is_zero();
            assert_ne!(is_cubic_root, is_quadratic_root);
            counts.0 += usize::from(is_cubic_root);
            counts.1 += usize::from(is_quadratic_root);
        }
        assert_eq!(counts, (3, 2));
    }

    #[test]
    fn generator_expression_uses_a_nonreal_root_for_a_totally_imaginary_field() {
        let (rationals, _) = merge_extensions(&[]).unwrap();
        let (_, i) = adjoin_root(&rationals, &polynomial(&rationals, &[1, 0, 1])).unwrap();
        let field = i.field();
        let expected_generator = ComplexAlgebraicRoot::new(field.minimal_polynomial(), 0)
            .unwrap()
            .to_expr();
        assert_eq!(generator_expression(field).unwrap(), expected_generator);
    }

    #[test]
    fn constants_and_linear_polynomials_need_no_extension() {
        let (field, _) = merge_extensions(&[]).unwrap();
        let (constant_field, constant_roots) =
            split(field.clone(), polynomial(&field, &[7])).unwrap();
        assert_eq!(constant_field, field);
        assert!(constant_roots.is_empty());

        let linear = polynomial(&field, &[-3, 2]);
        let (linear_field, linear_roots) = split(field.clone(), linear.clone()).unwrap();
        assert_eq!(linear_field, field);
        let (alpha, beta) = adjoin_root(&field, &linear).unwrap();
        assert_eq!(alpha, field.generator());
        assert_eq!(linear.evaluate(&beta).unwrap(), field.zero());
        assert_eq!(linear_roots, [beta]);
        let expected_generator = AlgebraicRoot::new(field.minimal_polynomial(), 0)
            .unwrap()
            .to_expr();
        assert_eq!(generator_expression(&field).unwrap(), expected_generator);
    }
}
