//! Exact splitting fields of rational polynomials and their actions on the roots.

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::Expr;
use symrs_algebra::extension::{
    AlgExtElem, AlgebraicExtension, ExtPoly, ExtensionError, RelativeAdjunction,
    adjoin_root_with_limits, factor_over_extension,
};
use symrs_algebra::factorization::FactorizationLimits;
use symrs_algebra::univariate::UniPolynomial;

use crate::{AntError, Result};

pub(super) mod quintic;
pub mod subgroups;

/// Optional bounds for splitting-field construction.
#[derive(Clone, Copy, Debug)]
pub struct SplittingLimits {
    max_polynomial_degree: usize,
    max_field_degree: usize,
    max_coefficient_bits: u64,
    max_primitive_scales: usize,
}

impl Default for SplittingLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl SplittingLimits {
    /// Removes configured input and primitive-element search budgets.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_polynomial_degree: usize::MAX,
            max_field_degree: usize::MAX,
            max_coefficient_bits: u64::MAX,
            max_primitive_scales: usize::MAX,
        }
    }

    /// Bounds the degree of the input polynomial, including multiplicities.
    #[must_use]
    pub const fn with_max_polynomial_degree(mut self, degree: usize) -> Self {
        self.max_polynomial_degree = degree;
        self
    }

    /// Bounds the degree over Q of each field in the construction.
    #[must_use]
    pub const fn with_max_field_degree(mut self, degree: usize) -> Self {
        self.max_field_degree = degree;
        self
    }

    /// Bounds numerator and denominator bits in inputs, candidate norms, and
    /// factors transferred between fields. Not a bound on all intermediate arithmetic.
    #[must_use]
    pub const fn with_max_coefficient_bits(mut self, bits: u64) -> Self {
        self.max_coefficient_bits = bits;
        self
    }

    /// Bounds the number of positive integer scales tried per adjunction.
    #[must_use]
    pub const fn with_max_primitive_scales(mut self, scales: usize) -> Self {
        self.max_primitive_scales = scales;
        self
    }
}

/// A splitting field presented as a simple extension of Q.
///
/// The generator is formal: no embedding into R or C is selected.
#[derive(Clone, Debug)]
pub struct SplittingField {
    field: AlgebraicExtension,
    roots: Vec<(AlgExtElem, u32)>,
    generator: Generator,
}

#[derive(Clone, Debug)]
enum Generator {
    Tower(Vec<PrimitiveStep>),
    AffinePair,
}

impl SplittingField {
    /// The exact coefficient field containing all the roots.
    pub fn field(&self) -> &AlgebraicExtension {
        &self.field
    }

    /// Distinct roots and their positive input multiplicities in deterministic order.
    pub fn roots(&self) -> &[(AlgExtElem, u32)] {
        &self.roots
    }

    /// The complete Galois action on the distinct roots, including the identity.
    /// Entry `permutation[i]` is the index of the image of `roots()[i]`.
    /// Permutations are sorted lexicographically.
    pub fn automorphism_permutations(&self) -> Result<Vec<Vec<usize>>> {
        Ok(self
            .automorphisms()?
            .into_iter()
            .map(|automorphism| automorphism.permutation)
            .collect())
    }

    fn automorphisms(&self) -> Result<Vec<Automorphism>> {
        let Generator::Tower(steps) = &self.generator else {
            return quintic::automorphisms(&self.roots);
        };
        let mut images = vec![self.field.zero()];
        for step in steps {
            let minimal = ExtPoly::from_rationals(&self.field, step.field.minimal_polynomial());
            let scale = self.field.from_rational(step.scale.clone());
            let scaled_roots = self
                .roots
                .iter()
                .map(|(root, _)| root.mul(&scale))
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(algebra_error)?;
            let mut next = Vec::new();
            // Every generator image is an image of the preceding generator plus a scaled root.
            for image in images {
                for root in &scaled_roots {
                    let candidate = image.add(root).map_err(algebra_error)?;
                    if minimal
                        .evaluate(&candidate)
                        .map_err(algebra_error)?
                        .is_zero()
                        && !next.contains(&candidate)
                    {
                        next.push(candidate);
                    }
                }
            }
            images = next;
        }
        if images.len() != self.field.degree() {
            return Err(AntError::Arithmetic(
                "incomplete splitting-field automorphisms",
            ));
        }

        let root_coordinates: Vec<_> = self
            .roots
            .iter()
            .map(|(root, _)| lift_coordinates(root, &self.field))
            .collect();
        let mut automorphisms: Vec<_> = images
            .into_iter()
            .map(|image| {
                let permutation = self.root_permutation(&image, &root_coordinates)?;
                Ok(Automorphism { image, permutation })
            })
            .collect::<Result<_>>()?;
        automorphisms.sort_unstable_by(|a, b| a.permutation.cmp(&b.permutation));
        Ok(automorphisms)
    }

    fn root_permutation(&self, image: &AlgExtElem, coordinates: &[ExtPoly]) -> Result<Vec<usize>> {
        coordinates
            .iter()
            .map(|polynomial| {
                let root_image = polynomial.evaluate(image).map_err(algebra_error)?;
                self.roots
                    .iter()
                    .position(|(root, _)| *root == root_image)
                    .ok_or(AntError::Arithmetic(
                        "automorphism did not preserve the root set",
                    ))
            })
            .collect()
    }
}

#[derive(Clone, Debug)]
struct Automorphism {
    image: AlgExtElem,
    permutation: Vec<usize>,
}

/// Constructs the splitting field of a nonzero polynomial in Q[x].
/// A nonzero constant has splitting field Q and no roots.
pub fn splitting_field(polynomial: &UniPolynomial) -> Result<SplittingField> {
    splitting_field_with_limits(polynomial, SplittingLimits::default())
}

/// Constructs the splitting field under deterministic work bounds.
pub fn splitting_field_with_limits(
    polynomial: &UniPolynomial,
    limits: SplittingLimits,
) -> Result<SplittingField> {
    let degree = polynomial.degree().ok_or(AntError::InvalidInput(
        "zero polynomial has no splitting field",
    ))?;
    if degree > limits.max_polynomial_degree {
        return Err(AntError::ResourceLimit("splitting polynomial degree"));
    }
    if limits.max_field_degree == 0 {
        return Err(AntError::ResourceLimit("splitting-field degree"));
    }
    check_coefficient_bits(polynomial.coefficient_bits(), limits)?;
    if polynomial
        .coefficients()
        .iter()
        .any(|coefficient| coefficient.denom().is_zero())
    {
        return Err(AntError::InvalidInput(
            "zero denominator in splitting polynomial",
        ));
    }
    let mut field =
        AlgebraicExtension::new([BigRational::zero(), BigRational::one()], Expr::integer(0))
            .map_err(algebra_error)?;
    let input = ExtPoly::from_rationals(
        &field,
        polynomial.coefficients().iter().map(BigRational::reduced),
    );
    let mut factors = factor_over_extension(&input)
        .map_err(algebra_error)?
        .factors()
        .to_vec();
    if degree == 5
        && let [(factor, 1)] = factors.as_slice()
        && let Some(splitting) = quintic::frobenius_field(factor, limits)?
    {
        return Ok(splitting);
    }
    let mut steps = Vec::new();
    while let Some((index, _)) = factors
        .iter()
        .enumerate()
        .filter_map(|(i, (factor, _))| factor.degree().filter(|&degree| degree > 1).map(|d| (i, d)))
        .min_by_key(|&(_, degree)| degree)
    {
        let (factor, multiplicity) = factors.swap_remove(index);
        let adjunction = adjoin(&factor, limits)?;
        factors = refactor(factors, (factor, multiplicity), &adjunction)?;
        field = adjunction.field().clone();
        steps.push(PrimitiveStep {
            field: field.clone(),
            scale: adjunction.scale().clone(),
        });
    }
    let roots = factors
        .into_iter()
        .map(|(linear, multiplicity)| (linear.coefficient(0).neg(), multiplicity))
        .collect();
    Ok(SplittingField {
        field,
        roots,
        generator: Generator::Tower(steps),
    })
}

#[derive(Clone, Debug)]
struct PrimitiveStep {
    field: AlgebraicExtension,
    scale: BigRational,
}

fn adjoin(factor: &ExtPoly, limits: SplittingLimits) -> Result<RelativeAdjunction> {
    let factoring = FactorizationLimits::unbounded()
        .with_max_degree(limits.max_field_degree)
        .with_max_coefficient_bits(limits.max_coefficient_bits);
    adjoin_root_with_limits(
        factor,
        Expr::symbol("_splitting_generator"),
        limits.max_primitive_scales,
        factoring,
    )
    .map_err(algebra_error)
}

fn refactor(
    factors: Vec<(ExtPoly, u32)>,
    chosen: (ExtPoly, u32),
    adjunction: &RelativeAdjunction,
) -> Result<Vec<(ExtPoly, u32)>> {
    let field = adjunction.field();
    let new_linear = ExtPoly::new(field, vec![adjunction.new_root().neg(), field.one()])
        .map_err(algebra_error)?;
    let (chosen, multiplicity) = chosen;
    // Remove the certified new root before Trager factorization: its norm
    // degree is governed by the unresolved factor, not the original polynomial.
    let remainder = adjunction
        .lift_polynomial(&chosen)
        .and_then(|lifted| lifted.exact_div(&new_linear))
        .map_err(algebra_error)?;
    let mut next = vec![(new_linear, multiplicity)];
    factor_into(remainder, multiplicity, &mut next)?;
    for (factor, multiplicity) in factors {
        let lifted = adjunction.lift_polynomial(&factor).map_err(algebra_error)?;
        factor_into(lifted, multiplicity, &mut next)?;
    }
    Ok(next)
}

fn lift_coordinates(value: &AlgExtElem, field: &AlgebraicExtension) -> ExtPoly {
    ExtPoly::from_rationals(field, value.power_basis().coefficients().iter().cloned())
}

fn factor_into(
    polynomial: ExtPoly,
    multiplicity: u32,
    factors: &mut Vec<(ExtPoly, u32)>,
) -> Result<()> {
    if polynomial.degree() == Some(1) {
        factors.push((polynomial, multiplicity));
        return Ok(());
    }
    let factored = factor_over_extension(&polynomial).map_err(algebra_error)?;
    // Transferred factors were irreducible in characteristic zero and stay square-free.
    factors.extend(
        factored
            .factors()
            .iter()
            .map(|(factor, _)| (factor.clone(), multiplicity)),
    );
    Ok(())
}

fn check_coefficient_bits(bits: u64, limits: SplittingLimits) -> Result<()> {
    if bits > limits.max_coefficient_bits {
        return Err(AntError::ResourceLimit("splitting coefficient bit length"));
    }
    Ok(())
}

fn algebra_error(error: ExtensionError) -> AntError {
    match error {
        ExtensionError::Cancelled(reason) => AntError::Cancelled(reason),
        ExtensionError::ResourceLimit => AntError::ResourceLimit("exact splitting-field algebra"),
        _ => AntError::Arithmetic("exact splitting-field algebra"),
    }
}

#[cfg(test)]
mod tests;
