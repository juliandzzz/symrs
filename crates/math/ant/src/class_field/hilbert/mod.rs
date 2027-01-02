//! Certified Hilbert class polynomials and imaginary quadratic Hilbert class fields.

mod j_invariant;

use num_integer::Integer;
use num_rational::BigRational;
use num_traits::ToPrimitive;
use symrs_algebra::{
    UniPolynomial,
    ball::RealBall,
    high_precision::{
        BinaryPrecision, DEFAULT_ADAPTIVE_PRECISION_BITS, MAX_BINARY_PRECISION_BITS,
        MAX_NUMERIC_MAGNITUDE_BITS, MIN_BINARY_PRECISION_BITS,
    },
};

use self::j_invariant::CmEvaluator;
use crate::{AntError, Result, number_field::NumberField};

/// Work bounds for enumeration and certified numerical reconstruction.
#[derive(Clone, Copy, Debug)]
pub struct HilbertClassLimits {
    max_abs_discriminant: u64,
    max_precision_bits: u32,
}

impl Default for HilbertClassLimits {
    fn default() -> Self {
        Self::unbounded().with_max_precision_bits(DEFAULT_ADAPTIVE_PRECISION_BITS)
    }
}

impl HilbertClassLimits {
    /// Removes the configured bounds; backend precision and magnitude checks still apply.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_abs_discriminant: u64::MAX,
            max_precision_bits: u32::MAX,
        }
    }

    /// Caps the absolute value of the discriminant accepted for form enumeration.
    #[must_use]
    pub const fn with_max_abs_discriminant(mut self, limit: u64) -> Self {
        self.max_abs_discriminant = limit;
        self
    }

    /// Caps working fractional precision in bits, within the ball backend’s range.
    #[must_use]
    pub const fn with_max_precision_bits(mut self, limit: u32) -> Self {
        self.max_precision_bits = limit;
        self
    }
}

/// The Hilbert class field of an imaginary quadratic field `K`, presented as
/// `K[X]/(H_D(X))` for the discriminant `D` of `K`.
#[derive(Clone, Debug)]
pub struct HilbertClassField {
    base_field: NumberField,
    defining_polynomial: UniPolynomial,
}

impl HilbertClassField {
    /// The base field `K` of this relative extension.
    pub const fn base_field(&self) -> &NumberField {
        &self.base_field
    }

    /// The monic polynomial `H_D`, irreducible over `K`.
    pub const fn defining_polynomial(&self) -> &UniPolynomial {
        &self.defining_polynomial
    }

    /// The degree over `K`, equal to its ideal class number.
    pub fn relative_degree(&self) -> usize {
        self.defining_polynomial.coefficients().len() - 1
    }
}

/// Computes the monic integral polynomial `H_D` of singular moduli for the
/// quadratic order of negative discriminant `D`. Nonfundamental discriminants
/// are allowed and give the corresponding ring class polynomial.
///
/// Evaluates the modular `j` invariant on one CM point per proper class of
/// primitive reduced forms. Complex multiplication places the resulting
/// polynomial in `Z[X]`; a coefficient is recovered only when its enclosure
/// has width strictly less than `1/2` and contains an integer.
///
/// # Errors
/// Returns an error for an invalid order discriminant or if the configured
/// work bounds or the numerical backend prevent certification.
pub fn hilbert_class_polynomial(
    discriminant: i64,
    limits: HilbertClassLimits,
) -> Result<UniPolynomial> {
    if discriminant >= 0 || !matches!(discriminant.rem_euclid(4), 0 | 1) {
        return Err(AntError::InvalidInput(
            "expected a negative quadratic order discriminant",
        ));
    }
    let magnitude = discriminant.unsigned_abs();
    // The principal form requires exp(π√|D|) > 2^(3√|D|). Reject magnitudes
    // beyond the backend before enumerating a potentially enormous form set.
    if magnitude > limits.max_abs_discriminant
        || u128::from(magnitude) * 9 > u128::from(MAX_NUMERIC_MAGNITUDE_BITS).pow(2)
    {
        return Err(AntError::ResourceLimit("Hilbert class discriminant"));
    }
    let max_bits = limits.max_precision_bits.min(MAX_BINARY_PRECISION_BITS);
    if max_bits < MIN_BINARY_PRECISION_BITS {
        return Err(AntError::ResourceLimit(
            "Hilbert class polynomial precision",
        ));
    }

    let forms = reduced_forms(magnitude)?;
    let mut bits = 64.min(max_bits);
    loop {
        symrs_core::check_cancelled()?;
        let evaluator = CmEvaluator::new(magnitude, BinaryPrecision::new(bits)?)?;
        if let Some(coefficients) = enclose_coefficients(&forms, &evaluator)?
            && let Some(polynomial) = recover_polynomial(&coefficients)
        {
            return Ok(polynomial);
        }
        if bits == max_bits {
            return Err(AntError::ResourceLimit(
                "Hilbert class polynomial precision",
            ));
        }
        bits = bits.saturating_mul(2).min(max_bits);
    }
}

/// Constructs the relative Hilbert class field of an imaginary quadratic field.
///
/// # Errors
/// Returns an error if `field` is not imaginary quadratic, its discriminant
/// does not fit in `i64`, or its class polynomial cannot be certified.
pub fn hilbert_class_field(
    field: &NumberField,
    limits: HilbertClassLimits,
) -> Result<HilbertClassField> {
    if field.signature() != (0, 1) {
        return Err(AntError::InvalidInput(
            "Hilbert class field requires an imaginary quadratic field",
        ));
    }
    let discriminant = field
        .discriminant()
        .to_i64()
        .ok_or(AntError::ResourceLimit("Hilbert class discriminant"))?;
    Ok(HilbertClassField {
        base_field: field.clone(),
        defining_polynomial: hilbert_class_polynomial(discriminant, limits)?,
    })
}

struct ReducedForm {
    a: u64,
    b: u64,
    has_conjugate: bool,
}

fn reduced_forms(magnitude: u64) -> Result<Vec<ReducedForm>> {
    // For |b| ≤ a ≤ c, |D| = 4ac − b² ≥ 3a². The products below fit u64
    // since the input magnitude is at most 2^63 and b² ≤ |D|/3.
    let mut forms = Vec::new();
    for a in 1..=(magnitude / 3).isqrt() {
        symrs_core::check_cancelled()?;
        for b in (magnitude % 2..=a).step_by(2) {
            let numerator = b * b + magnitude;
            if !numerator.is_multiple_of(4 * a) {
                continue;
            }
            let c = numerator / (4 * a);
            if a <= c && a.gcd(&b).gcd(&c) == 1 {
                // Negative b is a distinct reduced class only off both boundaries.
                forms.push(ReducedForm {
                    a,
                    b,
                    has_conjugate: b != 0 && b < a && a < c,
                });
            }
        }
    }
    Ok(forms)
}

fn enclose_coefficients(
    forms: &[ReducedForm],
    evaluator: &CmEvaluator,
) -> Result<Option<Vec<RealBall>>> {
    let mut coefficients = vec![RealBall::one(evaluator.precision())];

    for form in forms {
        symrs_core::check_cancelled()?;
        let Some(j) = evaluator.evaluate(form.a, form.b)? else {
            return Ok(None);
        };
        if form.has_conjugate {
            multiply_by_monic(&mut coefficients, &[j.norm_squared(), j.real().mul_int(-2)]);
        } else {
            multiply_by_monic(&mut coefficients, &[j.real().neg()]);
        }
    }
    Ok(Some(coefficients))
}

fn multiply_by_monic(coefficients: &mut Vec<RealBall>, nonleading: &[RealBall]) {
    let len = coefficients.len();
    coefficients.resize_with(len + nonleading.len(), || {
        RealBall::zero(nonleading[0].precision())
    });
    for i in (0..len).rev() {
        let source = coefficients[i].clone();
        coefficients[i] = source.mul(&nonleading[0]);
        for (k, factor) in nonleading.iter().enumerate().skip(1) {
            coefficients[i + k] = coefficients[i + k].add(&source.mul(factor));
        }
        let leading = &mut coefficients[i + nonleading.len()];
        *leading = leading.add(&source);
    }
}

fn recover_polynomial(coefficients: &[RealBall]) -> Option<UniPolynomial> {
    let half = BigRational::new(1.into(), 2.into());
    coefficients
        .iter()
        .map(|coefficient| {
            if coefficient.width() >= half {
                return None;
            }
            let integer = coefficient.lower().ceil();
            coefficient.contains(&integer).then_some(integer)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_bigint::BigInt;

    #[test]
    fn certified_classical_and_nonmaximal_order_polynomials() -> Result<()> {
        let cases: &[(i64, &[i64])] = &[
            (-3, &[0, 1]),
            (-4, &[-1728, 1]),
            (-7, &[3375, 1]),
            (-8, &[-8000, 1]),
            (-11, &[32768, 1]),
            (-12, &[-54000, 1]),
            (-15, &[-121_287_375, 191_025, 1]),
            (-20, &[-681_472_000, -1_264_000, 1]),
            (-23, &[12_771_880_859_375, -5_151_296_875, 3_491_750, 1]),
            (-27, &[12_288_000, 1]),
            (-163, &[262_537_412_640_768_000, 1]),
        ];
        for &(discriminant, expected) in cases {
            let actual = hilbert_class_polynomial(discriminant, HilbertClassLimits::default())?;
            assert_eq!(actual, polynomial(expected), "discriminant {discriminant}");
        }
        Ok(())
    }

    #[test]
    fn relative_presentation_uses_the_field_discriminant() -> Result<()> {
        let limits = HilbertClassLimits::default();
        // x² + 20 generates Q(√−5), of field discriminant −20, not −80.
        let field = NumberField::new([20, 0, 1].map(BigInt::from).to_vec())?;
        let extension = hilbert_class_field(&field, limits)?;
        assert_eq!(extension.base_field(), &field);
        assert_eq!(extension.relative_degree(), 2);
        assert_eq!(
            extension.defining_polynomial(),
            &polynomial(&[-681_472_000, -1_264_000, 1])
        );

        let class_number_one = NumberField::new([1, 0, 1].map(BigInt::from).to_vec())?;
        assert_eq!(
            hilbert_class_field(&class_number_one, limits)?.relative_degree(),
            1
        );
        let real_quadratic = NumberField::new([-2, 0, 1].map(BigInt::from).to_vec())?;
        assert!(matches!(
            hilbert_class_field(&real_quadratic, limits),
            Err(AntError::InvalidInput(_))
        ));
        Ok(())
    }

    #[test]
    fn rejects_invalid_discriminants_and_refuses_uncertified_coefficients() {
        let limits = HilbertClassLimits::default();
        for discriminant in [0, 5, -1, -2, -5, -6] {
            assert!(matches!(
                hilbert_class_polynomial(discriminant, limits),
                Err(AntError::InvalidInput(_))
            ));
        }
        assert_eq!(
            hilbert_class_polynomial(i64::MIN, limits),
            Err(AntError::ResourceLimit("Hilbert class discriminant"))
        );
        assert_eq!(
            hilbert_class_polynomial(-23, limits.with_max_abs_discriminant(22)),
            Err(AntError::ResourceLimit("Hilbert class discriminant"))
        );
        assert_eq!(
            hilbert_class_polynomial(-23, limits.with_max_precision_bits(8)),
            Err(AntError::ResourceLimit(
                "Hilbert class polynomial precision"
            ))
        );
    }

    #[test]
    fn increases_precision_when_the_principal_nome_rounds_to_zero() -> Result<()> {
        let field = NumberField::new([107, -1, 1].map(BigInt::from).to_vec())?;
        let limits = HilbertClassLimits::default();
        assert_eq!(
            hilbert_class_polynomial(-427, limits.with_max_precision_bits(64)),
            Err(AntError::ResourceLimit(
                "Hilbert class polynomial precision"
            ))
        );
        let extension = hilbert_class_field(&field, limits)?;
        let class_number = crate::number_field::class_group::class_group(&field)?.class_number();
        assert_eq!(BigInt::from(extension.relative_degree()), class_number);
        Ok(())
    }

    #[test]
    fn integer_recovery_requires_both_narrowness_and_containment() -> symrs_algebra::ball::Result<()>
    {
        let precision = BinaryPrecision::new(8).unwrap();
        let quarter = BigRational::new(1.into(), 4.into());
        let half = &quarter + &quarter;
        let wide = RealBall::from_bounds(-&quarter, quarter.clone(), precision)?;
        let between = RealBall::from_bounds(quarter.clone(), half, precision)?;
        let zero = BigRational::from_integer(0.into());
        let on_boundary = RealBall::from_bounds(zero, quarter, precision)?;
        assert_eq!(recover_polynomial(&[wide]), None);
        assert_eq!(recover_polynomial(&[between]), None);
        assert_eq!(
            recover_polynomial(&[on_boundary]),
            Some(UniPolynomial::zero())
        );
        Ok(())
    }

    fn polynomial(coefficients: &[i64]) -> UniPolynomial {
        UniPolynomial::from_coefficients(
            coefficients
                .iter()
                .map(|&n| BigRational::from_integer(n.into())),
        )
    }
}
