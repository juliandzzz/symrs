use num_rational::BigRational;
use num_traits::One;

use super::rational::factor_rational;
use super::{AlgExtElem, AlgebraicExtension, ExtPoly, ExtensionError};
use crate::Expr;
use crate::factorization::FactorizationLimits;
use crate::univariate::UniPolynomial;

/// A simple presentation of K(β), where K = Q(α) and θ = α + cβ.
/// The embedding of K is the one recovered along with β, not a choice
/// of an independent conjugate of α in the new field.
#[derive(Clone, Debug)]
pub struct RelativeAdjunction {
    base: AlgebraicExtension,
    previous_generator: AlgExtElem,
    new_root: AlgExtElem,
    scale: BigRational,
    max_coefficient_bits: u64,
}

impl RelativeAdjunction {
    /// The absolute field Q(θ).
    pub fn field(&self) -> &AlgebraicExtension {
        self.new_root.field()
    }

    /// Image of the base generator α in Q(θ).
    pub fn previous_generator(&self) -> &AlgExtElem {
        &self.previous_generator
    }

    /// Root β of the transported relative polynomial.
    pub fn new_root(&self) -> &AlgExtElem {
        &self.new_root
    }

    /// Positive integral multiplier c in θ = α + cβ.
    pub fn scale(&self) -> &BigRational {
        &self.scale
    }

    /// Transports a base-field element and checks the resulting coordinate heights.
    pub fn lift(&self, value: &AlgExtElem) -> Result<AlgExtElem, ExtensionError> {
        symrs_core::check_cancelled()?;
        self.base.require_same(value.field())?;
        let image = value.map_generator(&self.previous_generator)?;
        if image.coefficient_bits() > self.max_coefficient_bits {
            return Err(ExtensionError::ResourceLimit);
        }
        Ok(image)
    }

    /// Transports all coefficients from K to Q(θ) along this embedding.
    pub fn lift_polynomial(&self, polynomial: &ExtPoly) -> Result<ExtPoly, ExtensionError> {
        polynomial.transport(&self.base, self.field(), |coefficient| {
            self.lift(coefficient)
        })
    }
}

/// Adjoins a root of a positive-degree irreducible polynomial over K.
/// `generator_expr` names the resulting primitive element θ, not β.
/// No analytic choice of a conjugate of β is implied.
pub fn adjoin_root(
    factor: &ExtPoly,
    generator_expr: Expr,
) -> Result<RelativeAdjunction, ExtensionError> {
    adjoin_root_with_limits(
        factor,
        generator_expr,
        usize::MAX,
        FactorizationLimits::unbounded(),
    )
}

/// As [`adjoin_root`], limiting positive integer slopes and rational norm
/// factorization. The coefficient budget also applies to transported values.
pub fn adjoin_root_with_limits(
    factor: &ExtPoly,
    generator_expr: Expr,
    max_scales: usize,
    limits: FactorizationLimits,
) -> Result<RelativeAdjunction, ExtensionError> {
    if factor.degree() == Some(2) {
        return match resolve_quadratic_root_with_limits(factor, generator_expr, max_scales, limits)?
        {
            QuadraticRoot::Split(_) => Err(ExtensionError::ReducibleMinimalPolynomial),
            QuadraticRoot::Adjoined(step) => Ok(step),
        };
    }
    symrs_core::check_cancelled()?;
    if max_scales == 0 || factor.coefficient_bits() > limits.max_coefficient_bits {
        return Err(ExtensionError::ResourceLimit);
    }
    let (scale, scaled, norm) = factor.separating_norm(max_scales, limits)?;
    // A separating norm has the full relative dimension; its irreducibility
    // over Q certifies that the original factor is irreducible over K.
    let field =
        AlgebraicExtension::new_with_limits(norm.into_coefficients(), generator_expr, limits)?;
    let (previous_generator, new_root) = scaled.recover_pair(&field, &scale)?;
    Ok(RelativeAdjunction {
        base: factor.field().clone(),
        previous_generator,
        new_root,
        scale,
        max_coefficient_bits: limits.max_coefficient_bits,
    })
}

/// One root of a quadratic over K, either in K or in a certified quadratic extension.
/// No analytic choice between the two roots is implied.
#[derive(Clone, Debug)]
pub enum QuadraticRoot {
    Split(AlgExtElem),
    Adjoined(RelativeAdjunction),
}

/// Resolves a quadratic in one rational norm factorization. `generator_expr` names
/// θ = α + cβ in the irreducible case and is unused if a root belongs to K.
pub fn resolve_quadratic_root(
    polynomial: &ExtPoly,
    generator_expr: Expr,
) -> Result<QuadraticRoot, ExtensionError> {
    resolve_quadratic_root_with_limits(
        polynomial,
        generator_expr,
        usize::MAX,
        FactorizationLimits::unbounded(),
    )
}

/// As [`resolve_quadratic_root`], with the budgets of [`adjoin_root_with_limits`].
pub fn resolve_quadratic_root_with_limits(
    polynomial: &ExtPoly,
    generator_expr: Expr,
    max_scales: usize,
    limits: FactorizationLimits,
) -> Result<QuadraticRoot, ExtensionError> {
    symrs_core::check_cancelled()?;
    if polynomial.degree() != Some(2) {
        return Err(ExtensionError::InvalidMinimalPolynomial);
    }
    if max_scales == 0 || polynomial.coefficient_bits() > limits.max_coefficient_bits {
        return Err(ExtensionError::ResourceLimit);
    }
    let trials = polynomial.separating_trials(limits)?;
    let polynomial = polynomial.monic()?;
    if let Some(root) = polynomial.repeated_quadratic_root()? {
        return Ok(QuadraticRoot::Split(root));
    }
    for c in 1..=trials {
        symrs_core::check_cancelled()?;
        if c > max_scales {
            return Err(ExtensionError::ResourceLimit);
        }
        let scale = BigRational::from_integer(c.into());
        let Some((norm, alpha)) = polynomial.quadratic_power_basis(&scale)? else {
            continue;
        };
        if norm.coefficient_bits() > limits.max_coefficient_bits {
            return Err(ExtensionError::ResourceLimit);
        }
        match factor_rational(&norm, limits)?.as_slice() {
            [(_, 1)] => {
                let field = AlgebraicExtension::from_irreducible(norm, generator_expr)?;
                let previous_generator = field.from_coefficients(alpha.into_coefficients());
                let new_root = field
                    .generator()
                    .sub(&previous_generator)?
                    .mul(&field.from_rational(scale.recip()))?;
                return Ok(QuadraticRoot::Adjoined(RelativeAdjunction {
                    base: polynomial.field().clone(),
                    previous_generator,
                    new_root,
                    scale,
                    max_coefficient_bits: limits.max_coefficient_bits,
                }));
            }
            [(h, 1), (_, 1)] => {
                let root = polynomial.quadratic_root_from_norm(h, &scale)?;
                return Ok(QuadraticRoot::Split(root));
            }
            _ => return Err(ExtensionError::CertificationFailed),
        }
    }
    Err(ExtensionError::CertificationFailed)
}

/// Merges simple fields and returns the original generators in input order.
/// No extensions denotes Q. With intersecting fields, competing resultant
/// factors are resolved by the certified generator embeddings. A formal
/// label that does not distinguish these factors yields `AmbiguousEmbedding`.
pub fn merge_extensions(
    extensions: &[AlgebraicExtension],
) -> Result<(AlgebraicExtension, Vec<AlgExtElem>), ExtensionError> {
    merge_extensions_with_limits(extensions, FactorizationLimits::unbounded())
}

/// Merges with a caller-supplied budget for each candidate norm and its factorization.
pub fn merge_extensions_with_limits(
    extensions: &[AlgebraicExtension],
    limits: FactorizationLimits,
) -> Result<(AlgebraicExtension, Vec<AlgExtElem>), ExtensionError> {
    symrs_core::check_cancelled()?;
    if extensions.iter().any(|k| {
        k.degree() > limits.max_degree
            || k.modulus().coefficient_bits() > limits.max_coefficient_bits
    }) {
        return Err(ExtensionError::ResourceLimit);
    }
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
        symrs_core::check_cancelled()?;
        let (merged, left, right) = merge_pair(&field, next, limits)?;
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
    limits: FactorizationLimits,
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
    let polynomial = ExtPoly::embed(left, right.modulus());
    let (scale, scaled, norm) = polynomial.separating_norm(usize::MAX, limits)?;
    let embedding = left
        .embedding()
        .zip(right.embedding())
        .map(|(a, b)| a.sum(b, scale.clone()));
    let mut factors: Vec<_> = factor_rational(&norm, limits)?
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
        Expr::mul([
            Expr::from_normalized_rational(scale.clone()),
            right.generator_expr().clone(),
        ]),
    ]);
    let field = AlgebraicExtension::from_certified(modulus, expression, embedding);
    let (a, b) = scaled.recover_pair(&field, &scale)?;
    Ok((field, a, b))
}
