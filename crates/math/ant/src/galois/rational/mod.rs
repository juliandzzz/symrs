//! Certified Galois actions on roots of irreducible rational polynomials.

mod frobenius;
mod resolvent;
mod sextic;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::elimination::{EliminationError, discriminant};
use symrs_algebra::number_theory::integer_lcm;
use symrs_algebra::univariate::UniPolynomial;
use symrs_algebra::{
    AlgExtElem, AlgebraicExtension, Expr, ExtFactorization, ExtPoly, ExtensionError, Symbol,
    factor_over_extension,
};
use symrs_core::expr::exact_rational_sqrt;

use self::frobenius::{Action, Frobenius};
use crate::{AntError, Result};

// 12! still fits a 32-bit group order. Subset masks fit u16 on roots
// and u128 on unordered pairs.
const MAX_DEGREE: usize = 12;

/// The Galois group in its transitive action on the roots of an irreducible
/// rational polynomial. Each listed class is unique up to relabeling the roots.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GaloisGroup {
    Trivial,
    C2,
    C3,
    S3,
    C4,
    V4,
    /// Order-eight dihedral group.
    D4,
    A4,
    S4,
    C5,
    /// Order-ten dihedral group.
    D5,
    /// Order-twenty affine group AGL(1, 5).
    F20,
    A5,
    S5,
    C6,
    /// Regular S3 action on six roots (6T2).
    S3Regular,
    /// Order-twelve dihedral group on the vertices of a hexagon (6T3).
    D6,
    /// A4 acting on the six edges of a tetrahedron.
    A4Sextic,
    /// S4 on the six edges of a tetrahedron, contained in A6.
    S4SexticEven,
    /// S4 on the six cosets of a cyclic order-four subgroup, not in A6.
    S4SexticOdd,
    /// Independent flips of three pairs, permuted cyclically.
    C2WreathC3,
    /// Independent cyclic rotations within two interchangeable triples.
    C3WreathC2,
    /// Order-36 subgroup of S3 wr C2 contained in A6.
    G36Even,
    /// Order-36 subgroup of S3 wr C2 with equal signs on the triples.
    G36Odd,
    /// Independent flips of three pairs, permuted by S3.
    C2WreathS3,
    /// Two independent triples of roots, interchanged by C2.
    S3WreathC2,
    /// A5 acting on the six points of the projective line over F5.
    A5Sextic,
    /// S5 acting as PGL(2, 5) on six points.
    S5Sextic,
    A6,
    S6,
    C7,
    /// Order-fourteen dihedral group.
    D7,
    /// Affine maps with a square multiplier on the seven points of F7.
    F21,
    /// Affine group AGL(1, 7).
    F42,
    /// PSL(2,7) ≅ GL(3,2) acting on the points of the Fano plane.
    PSL2_7,
    A7,
    S7,
    /// Two independent blocks of four roots.
    S4WreathC2,
    A8,
    S8,
    A9,
    S9,
    /// Two independent blocks of five roots.
    S5WreathC2,
    /// Independent flips of five pairs with affine action on the pairs.
    C2WreathF20,
    /// Independent flips of five pairs with symmetric action on the pairs.
    C2WreathS5,
    A10,
    S10,
    /// Affine group AGL(1, 11).
    F110,
    A11,
    S11,
    /// Two independent blocks of six roots.
    S6WreathC2,
    A12,
    S12,
}

impl GaloisGroup {
    #[must_use]
    pub const fn order(self) -> usize {
        match self {
            Self::Trivial => 1,
            Self::C2 => 2,
            Self::C3 => 3,
            Self::S3 | Self::C6 | Self::S3Regular => 6,
            Self::C4 | Self::V4 => 4,
            Self::D4 => 8,
            Self::A4 | Self::A4Sextic | Self::D6 => 12,
            Self::S4 | Self::S4SexticEven | Self::S4SexticOdd | Self::C2WreathC3 => 24,
            Self::C5 => 5,
            Self::D5 => 10,
            Self::F20 => 20,
            Self::C3WreathC2 => 18,
            Self::G36Even | Self::G36Odd => 36,
            Self::A5 | Self::A5Sextic => 60,
            Self::S5 | Self::S5Sextic => 120,
            Self::A6 => 360,
            Self::S6 => 720,
            Self::C2WreathS3 => 48,
            Self::S3WreathC2 => 72,
            Self::S4WreathC2 => 1_152,
            Self::S5WreathC2 => 28_800,
            Self::C2WreathF20 => 640,
            Self::C2WreathS5 => 3_840,
            Self::S6WreathC2 => 1_036_800,
            Self::C7 => 7,
            Self::D7 => 14,
            Self::F21 => 21,
            Self::F42 => 42,
            Self::PSL2_7 => 168,
            Self::A7 => 2_520,
            Self::S7 => 5_040,
            Self::A8 => 20_160,
            Self::S8 => 40_320,
            Self::A9 => 181_440,
            Self::S9 => 362_880,
            Self::A10 => 1_814_400,
            Self::S10 => 3_628_800,
            Self::F110 => 110,
            Self::A11 => 19_958_400,
            Self::S11 => 39_916_800,
            Self::A12 => 239_500_800,
            Self::S12 => 479_001_600,
        }
    }

    /// Whether the defining polynomial is solvable by radicals over Q.
    #[must_use]
    pub const fn is_solvable(self) -> bool {
        use GaloisGroup::*;
        !matches!(
            self,
            A5 | S5
                | A5Sextic
                | S5Sextic
                | A6
                | S6
                | PSL2_7
                | A7
                | S7
                | A8
                | S8
                | A9
                | S9
                | A10
                | S10
                | A11
                | S11
                | A12
                | S12
                | S5WreathC2
                | C2WreathS5
                | S6WreathC2
        )
    }
}

/// Deterministic work bounds for Galois group classification over Q.
#[derive(Clone, Copy, Debug)]
pub struct GaloisLimits {
    max_coefficient_bits: u64,
    max_prime: u32,
}

impl Default for GaloisLimits {
    fn default() -> Self {
        Self {
            max_coefficient_bits: u64::MAX,
            max_prime: 257,
        }
    }
}

impl GaloisLimits {
    /// Removes the input bit bound and permits the full range of Frobenius primes.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_coefficient_bits: u64::MAX,
            max_prime: u32::MAX,
        }
    }

    /// Bounds each input coefficient numerator and denominator in bits.
    #[must_use]
    pub const fn with_max_coefficient_bits(mut self, max_coefficient_bits: u64) -> Self {
        self.max_coefficient_bits = max_coefficient_bits;
        self
    }

    /// Sets the largest prime eligible to furnish a Frobenius cycle certificate.
    /// A bound less than two disables cycle search.
    #[must_use]
    pub const fn with_max_prime(mut self, max_prime: u32) -> Self {
        self.max_prime = max_prime;
        self
    }
}

/// Classifies an irreducible rational polynomial using default limits.
///
/// # Errors
/// See [`galois_group_with_limits`].
pub fn galois_group(polynomial: &UniPolynomial) -> Result<GaloisGroup> {
    galois_group_with_limits(polynomial, GaloisLimits::default())
}

/// Classifies a Galois group over Q. Degrees one through seven have complete
/// decision procedures, including all sextic and septic groups without
/// Frobenius search. Degrees eight through twelve support alternating and
/// symmetric groups by bounded Frobenius, block and pair-resolvent tests,
/// plus selected imprimitive wreath products and prime-degree binomials.
///
/// # Errors
/// Returns an error for constant, reducible or unsupported-degree polynomials;
/// resource exhaustion in exact algebra operations; or an unresolved group.
pub fn galois_group_with_limits(
    polynomial: &UniPolynomial,
    limits: GaloisLimits,
) -> Result<GaloisGroup> {
    use GaloisGroup::*;

    symrs_core::check_cancelled()?;
    let degree = checked_degree(polynomial.degree())?;
    if polynomial.coefficient_bits() > limits.max_coefficient_bits {
        return Err(AntError::ResourceLimit(
            "Galois input coefficient bit length",
        ));
    }
    let coefficients = normalized_coefficients(polynomial)?;
    if degree == 1 {
        return Ok(Trivial);
    }
    // Rational affine changes commute with every Galois automorphism. Use the
    // same small integral generator as the maximal order for the resolvents.
    let coefficients = if (3..=7).contains(&degree) {
        let scale = coefficients[degree].recip();
        let monic = UniPolynomial::from_coefficients(coefficients).scale(&scale);
        let (model, _, _) = crate::number_field::reduced_model(&monic)?;
        model.coefficients().to_vec()
    } else {
        coefficients
    };
    if degree >= 5 {
        return classify_large(coefficients, limits.max_prime);
    }
    let field = root_field(coefficients)?;
    if degree == 2 {
        return Ok(C2);
    }
    let monic = UniPolynomial::from_coefficients(field.minimal_polynomial());
    match degree {
        3 => Ok(if discriminant_is_square(&monic)? {
            C3
        } else {
            S3
        }),
        4 => classify_quartic(&field, &monic),
        _ => unreachable!("remaining degree is three or four"),
    }
}

/// Returns the images of the generator under all Q-automorphisms of its root
/// field. The first is the generator (the identity map). Other images are
/// obtained by exact factorization of the defining polynomial over the field.
/// The field is a splitting field if and only if the list has `field.degree()` images.
///
/// # Errors
/// Returns an error for fields of degree greater than six or when exact
/// factorization cannot complete.
pub fn root_field_automorphisms(field: &AlgebraicExtension) -> Result<Vec<AlgExtElem>> {
    if field.degree() > 6 {
        return Err(AntError::Unsupported("Galois polynomial degree above six"));
    }
    let relative = factor_remaining_roots(field)?;
    let mut images = vec![field.generator()];
    images.extend(
        relative
            .factors()
            .iter()
            .filter(|(factor, _)| factor.degree() == Some(1))
            .map(|(factor, _)| factor.coefficient(0).neg()),
    );
    Ok(images)
}

/// Returns the equation `t² − disc(f)` of the quadratic discriminant subfield
/// of the splitting field of `f`, the defining polynomial of `field`. Returns
/// `None` when the discriminant is already a square in Q.
///
/// # Errors
/// Returns an error for degree greater than twelve or if exact elimination fails.
pub fn discriminant_quadratic_subfield(
    field: &AlgebraicExtension,
) -> Result<Option<UniPolynomial>> {
    checked_degree(Some(field.degree()))?;
    let d = defining_discriminant(&UniPolynomial::from_coefficients(
        field.minimal_polynomial(),
    ))?;
    Ok((!is_rational_square(&d)).then(|| {
        UniPolynomial::from_coefficients([-d, BigRational::default(), BigRational::one()])
    }))
}

fn classify_quartic(field: &AlgebraicExtension, monic: &UniPolynomial) -> Result<GaloisGroup> {
    use GaloisGroup::*;
    // The orbits of a root stabilizer are exactly the factor degrees over Q(alpha).
    let relative = factor_remaining_roots(field)?;
    match relative.factors().len() {
        1 => Ok(if discriminant_is_square(monic)? {
            A4
        } else {
            S4
        }),
        2 => Ok(D4),
        3 => Ok(if discriminant_is_square(monic)? {
            V4
        } else {
            C4
        }),
        _ => Err(AntError::Arithmetic(
            "unexpected quartic root-stabilizer orbit count",
        )),
    }
}

fn classify_quintic(field: &AlgebraicExtension, monic: &UniPolynomial) -> Result<GaloisGroup> {
    use GaloisGroup::*;
    if discriminant_is_square(monic)? {
        // A5, D5, C5 have respectively 1, 2, 4 orbits on the other four roots.
        return match factor_remaining_roots(field)?.factors().len() {
            1 => Ok(A5),
            2 => Ok(D5),
            4 => Ok(C5),
            _ => Err(AntError::Arithmetic(
                "unexpected quintic root-stabilizer orbit count",
            )),
        };
    }
    Ok(if odd_quintic_is_symmetric(field)? {
        S5
    } else {
        F20
    })
}

fn odd_quintic_is_symmetric(field: &AlgebraicExtension) -> Result<bool> {
    // The odd possibilities are S5 and F20. On the other four roots their
    // stabilizers S4 and C4 act transitively and intransitively, respectively,
    // on the three pair partitions.
    let quartic = remaining_roots(field)?;
    let resolvent = pair_partition_resolvent(field, &quartic).map_err(extension_error)?;
    let factors = factor_over_extension(&resolvent).map_err(extension_error)?;
    Ok(factors.factors().len() == 1)
}

fn pair_partition_resolvent(
    field: &AlgebraicExtension,
    quartic: &ExtPoly,
) -> std::result::Result<ExtPoly, ExtensionError> {
    let b = quartic.coefficient(3);
    let c = quartic.coefficient(2);
    let d = quartic.coefficient(1);
    let e = quartic.coefficient(0);
    let four = field.from_rational(BigRational::from_integer(4.into()));
    let four_e = four.mul(&e)?;
    // The three roots are a_i*a_j + a_k*a_l for the three unordered pairings.
    let constant = four_e
        .mul(&c)?
        .sub(&b.mul(&b)?.mul(&e)?)?
        .sub(&d.mul(&d)?)?;
    let linear = b.mul(&d)?.sub(&four_e)?;
    ExtPoly::new(field, vec![constant, linear, c.neg(), field.one()])
}

fn classify_large(coefficients: Vec<BigRational>, max_prime: u32) -> Result<GaloisGroup> {
    use GaloisGroup::*;

    let n = coefficients.len() - 1;
    let scale = coefficients[n].recip();
    let monic = UniPolynomial::from_coefficients(coefficients).scale(&scale);
    if n == 6 {
        return sextic::classify(&monic);
    }
    // For an irreducible x^p - a, the root and p-th cyclotomic fields
    // have coprime degrees p and p-1. Their compositum gives all of AGL(1,p).
    if matches!(n, 7 | 11) && monic.coefficients()[1..n].iter().all(Zero::is_zero) {
        root_field(monic.coefficients().to_vec())?;
        return Ok(if n == 7 { F42 } else { F110 });
    }
    if n == 7 {
        return classify_septic(&monic);
    }

    let integral = integral_model(&monic);
    let evidence = Frobenius::search(&integral, max_prime)?;
    if n == 5 && !evidence.forces_alternating() {
        let field = root_field(monic.coefficients().to_vec())?;
        return classify_quintic(&field, &monic);
    }
    if !evidence.proves_irreducible() {
        root_field(monic.coefficients().to_vec())?;
    }
    match evidence.transitive_action(&integral)? {
        Action::ContainsAlternating { odd } => {
            let even = !odd && discriminant_is_square(&monic)?;
            Ok(alternating_or_symmetric(n, even))
        }
        Action::FivePairs(quintic) => {
            // An 8-cycle induces an odd 4-cycle on the five blocks.
            let field = root_field(quintic.coefficients().to_vec())?;
            Ok(if odd_quintic_is_symmetric(&field)? {
                C2WreathS5
            } else {
                C2WreathF20
            })
        }
        // The transitive quotient on two blocks is necessarily C2.
        Action::TwoBlocks => Ok(match n {
            8 => S4WreathC2,
            10 => S5WreathC2,
            12 => S6WreathC2,
            _ => unreachable!("two equal blocks in the supported degree range"),
        }),
        Action::Unresolved => Err(AntError::ResourceLimit(
            "no certified Galois group within prime and resolvent bounds",
        )),
    }
}

fn classify_septic(monic: &UniPolynomial) -> Result<GaloisGroup> {
    use GaloisGroup::*;

    crate::number_field::certify_irreducible(monic)?;
    // The seven transitive subgroups of S7 are the four subgroups of
    // AGL(1,7) containing translations, GL(3,2), A7 and S7. On triples
    // GL(3,2) has the seven Fano lines and 28 unordered bases. Only the
    // two 3-transitive groups need the discriminant to separate them.
    match resolvent::septic_triple_orbits(&integral_model(monic))?.as_slice() {
        [7, 7, 7, 7, 7] => Ok(C7),
        [7, 7, 7, 14] => Ok(D7),
        [7, 7, 21] => Ok(F21),
        [14, 21] => Ok(F42),
        [7, 28] => Ok(PSL2_7),
        [35] => Ok(if discriminant_is_square(monic)? {
            A7
        } else {
            S7
        }),
        _ => Err(AntError::Arithmetic("unexpected septic triple orbits")),
    }
}

fn alternating_or_symmetric(n: usize, even: bool) -> GaloisGroup {
    use GaloisGroup::*;
    let (alternating, symmetric) = match n {
        5 => (A5, S5),
        8 => (A8, S8),
        9 => (A9, S9),
        10 => (A10, S10),
        11 => (A11, S11),
        12 => (A12, S12),
        _ => unreachable!("bounded Jordan certificate degree"),
    };
    if even { alternating } else { symmetric }
}

fn integral_model(monic: &UniPolynomial) -> Vec<BigInt> {
    let common = monic
        .coefficients()
        .iter()
        .fold(BigInt::one(), |common, c| integer_lcm(&common, c.denom()));
    monic
        .coefficients()
        .iter()
        .map(|c| c.numer() * (&common / c.denom()))
        .collect()
}

fn checked_degree(degree: Option<usize>) -> Result<usize> {
    match degree {
        Some(degree @ 1..=MAX_DEGREE) => Ok(degree),
        Some(0) | None => Err(AntError::InvalidInput(
            "a Galois polynomial must have positive degree",
        )),
        Some(_) => Err(AntError::Unsupported(
            "Galois polynomial degree above twelve",
        )),
    }
}

fn normalized_coefficients(polynomial: &UniPolynomial) -> Result<Vec<BigRational>> {
    polynomial
        .coefficients()
        .iter()
        .map(|coefficient| {
            let (numerator, denominator) = coefficient.clone().into_raw();
            if denominator.is_zero() {
                return Err(AntError::InvalidInput(
                    "Galois coefficient has a zero denominator",
                ));
            }
            Ok(BigRational::new(numerator, denominator))
        })
        .collect()
}

fn root_field(coefficients: Vec<BigRational>) -> Result<AlgebraicExtension> {
    AlgebraicExtension::new(coefficients, Expr::symbol("alpha")).map_err(extension_error)
}

fn remaining_roots(field: &AlgebraicExtension) -> Result<ExtPoly> {
    let defining = ExtPoly::from_rationals(field, field.minimal_polynomial());
    let linear =
        ExtPoly::new(field, vec![field.generator().neg(), field.one()]).map_err(extension_error)?;
    defining.exact_div(&linear).map_err(extension_error)
}

fn factor_remaining_roots(field: &AlgebraicExtension) -> Result<ExtFactorization> {
    factor_over_extension(&remaining_roots(field)?).map_err(extension_error)
}

fn discriminant_is_square(monic: &UniPolynomial) -> Result<bool> {
    Ok(is_rational_square(&defining_discriminant(monic)?))
}

fn defining_discriminant(monic: &UniPolynomial) -> Result<BigRational> {
    let variable = Symbol::new("x");
    let value =
        discriminant(&monic.to_polynomial(&variable), &variable).map_err(|error| match error {
            EliminationError::Cancelled(reason) => AntError::Cancelled(reason),
            EliminationError::ResourceLimit { .. } => {
                AntError::ResourceLimit("rational polynomial discriminant")
            }
            _ => AntError::Arithmetic("exact rational discriminant failed"),
        })?;
    let constant = UniPolynomial::from_polynomial(&value, &variable, 0)
        .map_err(|_| AntError::Arithmetic("rational polynomial discriminant was not constant"))?;
    Ok(constant.coefficient(0))
}

fn is_rational_square(value: &BigRational) -> bool {
    exact_rational_sqrt(value).is_some()
}

fn extension_error(error: ExtensionError) -> AntError {
    match error {
        ExtensionError::Cancelled(reason) => AntError::Cancelled(reason),
        ExtensionError::ReducibleMinimalPolynomial => {
            AntError::InvalidInput("Galois polynomial is reducible over Q")
        }
        ExtensionError::ResourceLimit => {
            AntError::ResourceLimit("exact number-field factorization")
        }
        _ => AntError::Arithmetic("exact number-field operation failed"),
    }
}

#[cfg(test)]
mod tests;
