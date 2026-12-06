//! Exact splitting fields of rational polynomials and their actions on the roots.

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::Expr;
use symrs_algebra::extension::{
    AlgExtElem, AlgebraicExtension, ExtPoly, ExtensionError, factor_over_extension,
};
use symrs_algebra::factorization::FactorizationLimits;
use symrs_algebra::univariate::UniPolynomial;

use crate::{AntError, Result};

pub mod subgroups;

/// Work bounds for splitting-field construction. The algebra backend also
/// applies its own factorization limits, including a finite prime budget.
#[derive(Clone, Copy, Debug)]
pub struct SplittingLimits {
    max_polynomial_degree: usize,
    max_field_degree: usize,
    max_coefficient_bits: u64,
    max_primitive_scales: usize,
}

impl Default for SplittingLimits {
    fn default() -> Self {
        let factoring = FactorizationLimits::default();
        Self {
            max_polynomial_degree: factoring.max_degree,
            max_field_degree: factoring.max_degree,
            max_coefficient_bits: factoring.max_coefficient_bits,
            max_primitive_scales: 128,
        }
    }
}

impl SplittingLimits {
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
    steps: Vec<PrimitiveStep>,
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
        let mut images = vec![self.field.zero()];
        for step in &self.steps {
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
    let mut steps = Vec::new();
    while let Some((index, _)) = factors
        .iter()
        .enumerate()
        .filter_map(|(i, (factor, _))| factor.degree().filter(|&degree| degree > 1).map(|d| (i, d)))
        .min_by_key(|&(_, degree)| degree)
    {
        let (factor, multiplicity) = factors.swap_remove(index);
        let adjunction = adjoin(&field, &factor, limits)?;
        factors = refactor(factors, (factor, multiplicity), &adjunction, limits)?;
        field = adjunction.step.field.clone();
        steps.push(adjunction.step);
    }
    let roots = factors
        .into_iter()
        .map(|(linear, multiplicity)| (linear.coefficient(0).neg(), multiplicity))
        .collect();
    Ok(SplittingField {
        field,
        roots,
        steps,
    })
}

#[derive(Clone, Debug)]
struct PrimitiveStep {
    field: AlgebraicExtension,
    scale: BigRational,
}

struct Adjunction {
    step: PrimitiveStep,
    previous_generator: AlgExtElem,
    new_root: AlgExtElem,
}

fn adjoin(
    old: &AlgebraicExtension,
    factor: &ExtPoly,
    limits: SplittingLimits,
) -> Result<Adjunction> {
    let degree = factor.degree().expect("nonlinear irreducible factor");
    let dimension = old
        .degree()
        .checked_mul(degree)
        .ok_or(AntError::ResourceLimit("splitting-field degree"))?;
    let max_field_degree = limits
        .max_field_degree
        .min(FactorizationLimits::default().max_degree);
    if dimension > max_field_degree {
        return Err(AntError::ResourceLimit("splitting-field degree"));
    }
    let minus_alpha = old.generator().neg();
    for c in 1..=limits.max_primitive_scales {
        let scale = BigRational::from_integer(c.into());
        let scaled = scale_root(old, factor, degree, &scale).map_err(algebra_error)?;
        let norm = scaled
            .shift(&minus_alpha)
            .and_then(|shifted| shifted.norm())
            .map_err(algebra_error)?;
        check_coefficient_bits(norm.coefficient_bits(), limits)?;
        // The norm is the characteristic polynomial of alpha + c*beta in K[beta].
        // It is square-free exactly when alpha + c*beta generates this field.
        if norm.gcd(&norm.derivative()).degree() != Some(0) {
            continue;
        }
        let field = AlgebraicExtension::new(
            norm.coefficients().iter().cloned(),
            Expr::symbol("_splitting_generator"),
        )
        .map_err(algebra_error)?;
        let theta = field.generator();
        let previous_generator = recover_generator(old, &scaled, degree, &theta)?;
        let new_root = theta
            .sub(&previous_generator)
            .and_then(|difference| difference.div(&field.from_rational(scale.clone())))
            .map_err(algebra_error)?;
        return Ok(Adjunction {
            step: PrimitiveStep { field, scale },
            previous_generator,
            new_root,
        });
    }
    Err(AntError::ResourceLimit("primitive-element scales"))
}

fn scale_root(
    field: &AlgebraicExtension,
    factor: &ExtPoly,
    degree: usize,
    scale: &BigRational,
) -> std::result::Result<ExtPoly, ExtensionError> {
    let mut power = BigRational::one();
    let mut coefficients = (0..=degree)
        .rev()
        .map(|j| {
            let coefficient = factor
                .coefficient(j)
                .mul(&field.from_rational(power.clone()));
            power *= scale;
            coefficient
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    coefficients.reverse();
    ExtPoly::new(field, coefficients)
}

fn recover_generator(
    previous: &AlgebraicExtension,
    scaled: &ExtPoly,
    degree: usize,
    theta: &AlgExtElem,
) -> Result<AlgExtElem> {
    let field = theta.field();
    let argument =
        ExtPoly::new(field, vec![theta.clone(), field.one().neg()]).map_err(algebra_error)?;
    // With u as variable, solve m(u) = 0 and c^m g_u((theta - u)/c) = 0.
    // A separating scale leaves precisely the one conjugate u = alpha.
    let relation = (0..=degree)
        .rev()
        .try_fold(ExtPoly::zero(field), |value, j| {
            value
                .mul(&argument)?
                .add(&lift_coordinates(&scaled.coefficient(j), field))
        })
        .map_err(algebra_error)?;
    let prior_minimal = ExtPoly::from_rationals(field, previous.minimal_polynomial());
    let common = prior_minimal.gcd(&relation).map_err(algebra_error)?;
    if common.degree() != Some(1) {
        return Err(AntError::Arithmetic(
            "could not recover previous field generator",
        ));
    }
    Ok(common.coefficient(0).neg())
}

fn refactor(
    factors: Vec<(ExtPoly, u32)>,
    chosen: (ExtPoly, u32),
    adjunction: &Adjunction,
    limits: SplittingLimits,
) -> Result<Vec<(ExtPoly, u32)>> {
    let field = &adjunction.step.field;
    let new_linear =
        ExtPoly::new(field, vec![adjunction.new_root.neg(), field.one()]).map_err(algebra_error)?;
    let (chosen, multiplicity) = chosen;
    // Remove the certified new root before Trager factorization: its norm
    // degree is governed by the unresolved factor, not the original polynomial.
    let remainder = lift_factor(&chosen, &adjunction.previous_generator, limits)?
        .exact_div(&new_linear)
        .map_err(algebra_error)?;
    let mut next = vec![(new_linear, multiplicity)];
    factor_into(remainder, multiplicity, &mut next)?;
    for (factor, multiplicity) in factors {
        let lifted = lift_factor(&factor, &adjunction.previous_generator, limits)?;
        factor_into(lifted, multiplicity, &mut next)?;
    }
    Ok(next)
}

fn lift_factor(factor: &ExtPoly, image: &AlgExtElem, limits: SplittingLimits) -> Result<ExtPoly> {
    let field = image.field();
    let coefficients = (0..=factor.degree().expect("nonconstant factor"))
        .map(|j| {
            let value = lift_coordinates(&factor.coefficient(j), field)
                .evaluate(image)
                .map_err(algebra_error)?;
            for i in 0..field.degree() {
                let (numerator, denominator) = value.coefficient(i).into_raw();
                check_coefficient_bits(numerator.bits().max(denominator.bits()), limits)?;
            }
            Ok(value)
        })
        .collect::<Result<_>>()?;
    ExtPoly::new(field, coefficients).map_err(algebra_error)
}

fn lift_coordinates(value: &AlgExtElem, field: &AlgebraicExtension) -> ExtPoly {
    ExtPoly::from_rationals(
        field,
        (0..value.field().degree()).map(|i| value.coefficient(i)),
    )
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
        ExtensionError::ResourceLimit => AntError::ResourceLimit("exact splitting-field algebra"),
        _ => AntError::Arithmetic("exact splitting-field algebra"),
    }
}

#[cfg(test)]
mod tests;
