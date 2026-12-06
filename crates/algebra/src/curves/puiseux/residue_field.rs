use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::curves::CurveError;
use crate::extension::{
    AlgExtElem, AlgebraicExtension, AlgebraicRoot, ComplexAlgebraicRoot, ExtPoly, ExtensionError,
    factor_over_extension, merge_extensions,
};
use crate::{Expr, Symbol};

pub(super) struct ResidueRoot {
    pub(super) value: AlgExtElem,
    base_image: Option<AlgExtElem>,
}

impl ResidueRoot {
    pub(super) fn lift(&self, coefficient: &AlgExtElem) -> Result<AlgExtElem, CurveError> {
        match &self.base_image {
            Some(image) => evaluate_at(coefficient, image),
            None => Ok(coefficient.clone()),
        }
    }
}

pub(super) fn rational_field() -> Result<AlgebraicExtension, CurveError> {
    exact(AlgebraicExtension::new(
        [BigRational::zero(), BigRational::one()],
        Expr::integer(0),
    ))
}

pub(super) fn root_orbits(
    base: &AlgebraicExtension,
    characteristic: &ExtPoly,
) -> Result<Vec<ResidueRoot>, CurveError> {
    let factorization = exact(factor_over_extension(characteristic))?;
    factorization
        .factors()
        .iter()
        .map(|(factor, _)| adjoin_root(base, factor))
        .collect()
}

pub(super) fn conjugate_generators(
    field: &AlgebraicExtension,
) -> Result<Vec<AlgExtElem>, CurveError> {
    let modulus: Vec<_> = field.minimal_polynomial().collect();
    let mut generators = Vec::with_capacity(field.degree());
    for index in 0..field.degree() {
        match AlgebraicRoot::new(modulus.iter().cloned(), index) {
            Ok(root) => generators.push(AlgebraicExtension::from_root(&root).generator()),
            Err(ExtensionError::RootIndexOutOfBounds { .. }) => break,
            Err(error) => return exact(Err(error)),
        }
    }
    let nonreal = field.degree() - generators.len();
    for index in 0..nonreal {
        let root = exact(ComplexAlgebraicRoot::new(modulus.iter().cloned(), index))?;
        generators.push(AlgebraicExtension::from_complex_root(&root).generator());
    }
    Ok(generators)
}

pub(super) fn normalization_root(
    scale: &AlgExtElem,
    index: u32,
) -> Result<ResidueRoot, CurveError> {
    let field = scale.field();
    if index == 1 || scale.is_one() {
        return Ok(ResidueRoot {
            value: exact(scale.inverse())?,
            base_image: None,
        });
    }
    let mut coefficients = vec![field.zero(); index as usize + 1];
    coefficients[0] = exact(scale.inverse())?.neg();
    coefficients[index as usize] = field.one();
    let binomial = exact(ExtPoly::new(field, coefficients))?;
    let factorization = exact(factor_over_extension(&binomial))?;
    let (factor, _) = factorization
        .factors()
        .iter()
        .min_by_key(|(f, _)| f.degree())
        .expect("nonconstant normalization polynomial");
    let root = adjoin_root(field, factor)?;
    let Some(base_image) = root.base_image else {
        return Ok(root);
    };

    // The branch embedding is already fixed. Test compatibility of the new
    // primitive generator by comparing the two exact images of the base.
    for gamma in conjugate_generators(root.value.field())? {
        let (_, images) = exact(merge_extensions(&[field.clone(), gamma.field().clone()]))?;
        if images[0] == evaluate_at(&base_image, &images[1])? {
            return Ok(ResidueRoot {
                value: evaluate_at(&root.value, &gamma)?,
                base_image: Some(evaluate_at(&base_image, &gamma)?),
            });
        }
    }
    Err(CurveError::Arithmetic(
        "no compatible embedding for Puiseux normalization",
    ))
}

pub(super) fn evaluate_at(
    value: &AlgExtElem,
    image: &AlgExtElem,
) -> Result<AlgExtElem, CurveError> {
    let target = image.field();
    (0..value.field().degree())
        .rev()
        .try_fold(target.zero(), |sum, i| {
            let product = exact(sum.mul(image))?;
            exact(product.add(&target.from_rational(value.coefficient(i))))
        })
}

pub(super) fn exact<T>(result: Result<T, ExtensionError>) -> Result<T, CurveError> {
    result.map_err(|error| match error {
        ExtensionError::ResourceLimit => CurveError::LimitExceeded("Puiseux number field"),
        _ => CurveError::Arithmetic("Puiseux number field computation failed"),
    })
}

fn adjoin_root(base: &AlgebraicExtension, factor: &ExtPoly) -> Result<ResidueRoot, CurveError> {
    let degree = factor.degree().expect("irreducible factor is nonconstant");
    if degree == 1 {
        return Ok(ResidueRoot {
            value: factor.coefficient(0).neg(),
            base_image: None,
        });
    }

    let total = degree * base.degree();
    // A separating translate gives a primitive element γ=β+sα: its rational
    // norm is the irreducible minimal polynomial exactly when square-free.
    for s in 0..=total * (total - 1) / 2 {
        let shift = exact(
            base.generator()
                .mul(&base.from_rational(BigRational::from_integer(s.into()))),
        )?;
        let norm = exact(exact(factor.shift(&shift.neg()))?.norm())?;
        if norm.gcd(&norm.derivative()) != crate::univariate::UniPolynomial::one() {
            continue;
        }
        let label = Expr::apply(
            "PuiseuxGenerator",
            [norm.to_polynomial(&Symbol::new("T")).to_expr()],
        );
        let field = exact(AlgebraicExtension::new(
            norm.coefficients().iter().cloned(),
            label,
        ))?;
        return recover_root(base, factor, &field, s);
    }
    Err(CurveError::Arithmetic(
        "no separating Puiseux primitive element",
    ))
}

fn recover_root(
    base: &AlgebraicExtension,
    factor: &ExtPoly,
    field: &AlgebraicExtension,
    shift: usize,
) -> Result<ResidueRoot, CurveError> {
    let gamma = field.generator();
    let s = field.from_rational(BigRational::from_integer(shift.into()));
    let replaced_beta = exact(ExtPoly::new(field, vec![gamma.clone(), s.neg()]))?;
    let modulus = ExtPoly::from_rationals(field, base.minimal_polynomial());
    let degree = factor.degree().expect("irreducible factor is nonconstant");
    let mut relation = ExtPoly::zero(field);
    for j in (0..=degree).rev() {
        let coefficient = factor.coefficient(j);
        let in_alpha = ExtPoly::from_rationals(
            field,
            (0..base.degree()).map(|i| coefficient.coefficient(i)),
        );
        let product = exact(relation.mul(&replaced_beta))?;
        relation = exact(exact(product.add(&in_alpha))?.div_rem(&modulus))?.1;
    }
    let linear = exact(modulus.gcd(&relation))?;
    if linear.degree() != Some(1) {
        return Err(CurveError::Arithmetic(
            "Puiseux primitive element did not recover its base",
        ));
    }
    let alpha = linear.coefficient(0).neg();
    let beta = exact(gamma.sub(&exact(s.mul(&alpha))?))?;
    Ok(ResidueRoot {
        value: beta,
        base_image: Some(alpha),
    })
}
