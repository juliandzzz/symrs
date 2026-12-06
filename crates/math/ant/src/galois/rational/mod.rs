use num_bigint::{BigInt, Sign};
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::elimination::{EliminationError, discriminant};
use symrs_algebra::finite_field::{FiniteFieldError, FiniteFieldPolynomial, PrimeField};
use symrs_algebra::number_theory::integer_lcm;
use symrs_algebra::univariate::UniPolynomial;
use symrs_algebra::{
    AlgExtElem, AlgebraicExtension, Expr, ExtFactorization, ExtPoly, ExtensionError, Symbol,
    factor_over_extension,
};

use super::finite::{field_error, squarefree_factor_degrees};
use crate::{AntError, Result};

const MAX_DEGREE: usize = 6;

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
    A6,
    S6,
}

impl GaloisGroup {
    #[must_use]
    pub const fn order(self) -> usize {
        match self {
            Self::Trivial => 1,
            Self::C2 => 2,
            Self::C3 => 3,
            Self::S3 | Self::C6 => 6,
            Self::C4 | Self::V4 => 4,
            Self::D4 => 8,
            Self::A4 => 12,
            Self::S4 => 24,
            Self::C5 => 5,
            Self::D5 => 10,
            Self::F20 => 20,
            Self::A5 => 60,
            Self::S5 => 120,
            Self::A6 => 360,
            Self::S6 => 720,
        }
    }

    /// Whether the defining polynomial is solvable by radicals over Q.
    #[must_use]
    pub const fn is_solvable(self) -> bool {
        !matches!(self, Self::A5 | Self::S5 | Self::A6 | Self::S6)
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
            max_coefficient_bits: 256,
            max_prime: 257,
        }
    }
}

impl GaloisLimits {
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

/// Classifies a Galois group over Q. Degrees one through five have a complete
/// decision procedure within the exact algebra kernel's resource bounds.
/// Degree six supports only A6 and S6 by bounded Frobenius cycle search.
///
/// # Errors
/// Returns an error for constant, reducible or unsupported-degree polynomials;
/// resource exhaustion in exact algebra operations; or an unresolved sextic.
pub fn galois_group_with_limits(
    polynomial: &UniPolynomial,
    limits: GaloisLimits,
) -> Result<GaloisGroup> {
    use GaloisGroup::*;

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
        5 => classify_quintic(&field, &monic, limits.max_prime),
        // The only degree-six cyclotomic polynomials are Φ₇, Φ₉, Φ₁₄, Φ₁₈.
        // Each has Galois group (Z/nZ)× ≅ C₆.
        6 if [14, 18].into_iter().any(|order| {
            UniPolynomial::monomial(order, BigRational::one())
                .sub(&UniPolynomial::one())
                .div_rem(&monic)
                .expect("a monic sextic is nonzero")
                .1
                .is_zero()
        }) =>
        {
            Ok(C6)
        }
        6 => match alternating_evidence(&monic, limits.max_prime)? {
            Some(AlternatingEvidence::Transposition) => Ok(S6),
            Some(AlternatingEvidence::ThreeCycle) => Ok(if discriminant_is_square(&monic)? {
                A6
            } else {
                S6
            }),
            None => Err(AntError::ResourceLimit(
                "no certified sextic Galois group within prime bound",
            )),
        },
        _ => unreachable!("checked degree lies in 1..=6"),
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
    checked_degree(Some(field.degree()))?;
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
/// Returns an error for degree greater than six or if exact elimination fails.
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

fn classify_quintic(
    field: &AlgebraicExtension,
    monic: &UniPolynomial,
    max_prime: u32,
) -> Result<GaloisGroup> {
    use GaloisGroup::*;
    let evidence = alternating_evidence(monic, max_prime)?;
    if evidence == Some(AlternatingEvidence::Transposition) {
        return Ok(S5);
    }
    let even = discriminant_is_square(monic)?;
    if evidence == Some(AlternatingEvidence::ThreeCycle) {
        return Ok(if even { A5 } else { S5 });
    }
    if even {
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
    // The odd possibilities are S5 and F20. On the other four roots their
    // stabilizers S4 and C4 act transitively and intransitively, respectively,
    // on the three pair partitions.
    let quartic = remaining_roots(field)?;
    let resolvent = pair_partition_resolvent(field, &quartic).map_err(extension_error)?;
    let factors = factor_over_extension(&resolvent).map_err(extension_error)?;
    Ok(if factors.factors().len() == 1 {
        S5
    } else {
        F20
    })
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum AlternatingEvidence {
    Transposition,
    ThreeCycle,
}

fn alternating_evidence(
    monic: &UniPolynomial,
    max_prime: u32,
) -> Result<Option<AlternatingEvidence>> {
    let degree = monic.coefficients().len() - 1;
    let integral = integral_model(monic);
    let mut primitive = degree == 5;
    let mut transposition = false;
    let mut three_cycle = false;
    for prime in 2..=u64::from(max_prime) {
        let field = match PrimeField::new(prime) {
            Ok(field) => field,
            Err(FiniteFieldError::InvalidModulus { .. }) => continue,
            Err(error) => return Err(field_error(error)),
        };
        let reduced = FiniteFieldPolynomial::from_integer_coefficients(field, &integral)
            .map_err(field_error)?;
        if reduced.degree() != Some(degree) {
            continue;
        }
        let Some(cycles) = squarefree_factor_degrees(reduced)? else {
            continue;
        };
        // Prime degree is primitive; a 5-cycle on six points excludes block sizes 2 and 3.
        primitive |= cycles.contains(&5);
        transposition |= contains_isolatable_cycle(&cycles, 2);
        three_cycle |= contains_isolatable_cycle(&cycles, 3);
        // A primitive group with a transposition contains S_n, and with a
        // 3-cycle contains A_n (Jordan's theorem, 3 <= n - 3 for n = 6;
        // for n = 5 the transitive subgroups containing a 3-cycle are A5/S5).
        if primitive && transposition {
            return Ok(Some(AlternatingEvidence::Transposition));
        }
        if primitive && three_cycle {
            return Ok(Some(AlternatingEvidence::ThreeCycle));
        }
    }
    Ok(None)
}

fn contains_isolatable_cycle(cycles: &[usize], prime: usize) -> bool {
    // A power kills all other cycles while preserving this one if it is the
    // only length divisible by the given prime.
    cycles
        .iter()
        .copied()
        .filter(|length| length % prime == 0)
        .eq([prime])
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
        Some(_) => Err(AntError::Unsupported("Galois polynomial degree above six")),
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
    if value.numer().sign() == Sign::Minus {
        return false;
    }
    let numerator_root = value.numer().sqrt();
    let denominator_root = value.denom().sqrt();
    &numerator_root * &numerator_root == *value.numer()
        && &denominator_root * &denominator_root == *value.denom()
}

fn extension_error(error: ExtensionError) -> AntError {
    match error {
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
