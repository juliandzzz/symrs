use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::Expr;
use crate::curves::CurveError;
use crate::extension::{
    AlgExtElem, AlgebraicExtension, AlgebraicRoot, ComplexAlgebraicRoot, ExtPoly, ExtensionError,
    adjoin_root, factor_over_extension, merge_extensions,
};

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

pub(super) fn root_orbits(characteristic: &ExtPoly) -> Result<Vec<ResidueRoot>, CurveError> {
    let factorization = exact(factor_over_extension(characteristic))?;
    factorization
        .factors()
        .iter()
        .map(|(factor, _)| residue_root(factor))
        .collect()
}

pub(super) fn conjugate_generators(
    field: &AlgebraicExtension,
) -> Result<Vec<AlgExtElem>, CurveError> {
    let modulus: Vec<_> = field.minimal_polynomial().collect();
    let mut generators = Vec::with_capacity(field.degree());
    for index in 0..field.degree() {
        symrs_core::check_cancelled()?;
        match AlgebraicRoot::new(modulus.iter().cloned(), index) {
            Ok(root) => generators.push(AlgebraicExtension::from_root(&root).generator()),
            Err(ExtensionError::RootIndexOutOfBounds { .. }) => break,
            Err(error) => return exact(Err(error)),
        }
    }
    let nonreal = field.degree() - generators.len();
    for index in 0..nonreal {
        symrs_core::check_cancelled()?;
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
    let mut coefficients = crate::curves::dense_coefficients(index, field.zero())?;
    coefficients[0] = exact(scale.inverse())?.neg();
    coefficients[index as usize] = field.one();
    let binomial = exact(ExtPoly::new(field, coefficients))?;
    let factorization = exact(factor_over_extension(&binomial))?;
    let (factor, _) = factorization
        .factors()
        .iter()
        .min_by_key(|(f, _)| f.degree())
        .expect("nonconstant normalization polynomial");
    let root = residue_root(factor)?;
    let Some(base_image) = root.base_image else {
        return Ok(root);
    };

    // The branch embedding is already fixed. Test compatibility of the new
    // primitive generator by comparing the two exact images of the base.
    for gamma in conjugate_generators(root.value.field())? {
        if compatible_embedding(field, &base_image, &gamma)? {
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

pub(super) fn compatible_embedding(
    base: &AlgebraicExtension,
    base_image: &AlgExtElem,
    gamma: &AlgExtElem,
) -> Result<bool, CurveError> {
    if base.degree() == 1 {
        return Ok(true);
    }
    let (_, images) = exact(merge_extensions(&[base.clone(), gamma.field().clone()]))?;
    Ok(images[0] == evaluate_at(base_image, &images[1])?)
}

pub(super) fn evaluate_at(
    value: &AlgExtElem,
    image: &AlgExtElem,
) -> Result<AlgExtElem, CurveError> {
    exact(value.map_generator(image))
}

pub(super) fn exact<T>(result: Result<T, ExtensionError>) -> Result<T, CurveError> {
    result.map_err(|error| match error {
        ExtensionError::Cancelled(e) => e.into(),
        ExtensionError::ResourceLimit => CurveError::LimitExceeded("Puiseux number field"),
        _ => CurveError::Arithmetic("Puiseux number field computation failed"),
    })
}

fn residue_root(factor: &ExtPoly) -> Result<ResidueRoot, CurveError> {
    if factor.degree() == Some(1) {
        return Ok(ResidueRoot {
            value: factor.coefficient(0).neg(),
            base_image: None,
        });
    }
    // This label is internal: each leaf is rendered at an indexed conjugate.
    let step = exact(adjoin_root(factor, Expr::apply("PuiseuxGenerator", [])))?;
    Ok(ResidueRoot {
        value: step.new_root().clone(),
        base_image: Some(step.previous_generator().clone()),
    })
}
