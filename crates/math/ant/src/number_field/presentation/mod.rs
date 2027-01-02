use std::sync::Arc;

use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::UniPolynomial;
use symrs_algebra::rational::univariate_prs::{
    IntUniPoly, discriminant, sign_variations_inf, sturm_chain,
};

use super::lattice::nearest_integer;
use super::order::{MaximalOrder, Order, integral_model};
use super::{FieldData, NumberField, NumberFieldLimits, TranslatedBasis, power_basis};
use crate::{AntError, Result};

impl PartialEq for NumberField {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0) || self.polynomial() == other.polynomial()
    }
}

impl Eq for NumberField {}

impl NumberField {
    /// Constructs the field from a monic irreducible integer polynomial in ascending order.
    pub fn new(polynomial: Vec<BigInt>) -> Result<Self> {
        Self::with_limits(polynomial, NumberFieldLimits::default())
    }

    /// Computes the maximal order under explicit input limits.
    pub fn with_limits(polynomial: Vec<BigInt>, limits: NumberFieldLimits) -> Result<Self> {
        limits.check_defining_polynomial(&polynomial)?;
        let modulus = polynomial
            .iter()
            .cloned()
            .map(BigRational::from_integer)
            .collect();
        Self::from_modulus(polynomial, modulus, limits)
    }

    /// Constructs Q[t]/(f) from ascending rational coefficients. The presented
    /// generator remains the residue of t, even when it is not integral.
    pub fn from_rationals(polynomial: Vec<BigRational>) -> Result<Self> {
        Self::from_rationals_with_limits(polynomial, NumberFieldLimits::default())
    }

    /// Constructs a rational presentation under explicit input limits.
    pub fn from_rationals_with_limits(
        mut polynomial: Vec<BigRational>,
        limits: NumberFieldLimits,
    ) -> Result<Self> {
        limits.check_element(&polynomial)?;
        if polynomial.len() < 2 || polynomial.last().is_some_and(Zero::is_zero) {
            return Err(AntError::InvalidInput(
                "expected a positive-degree polynomial with nonzero leading coefficient",
            ));
        }
        limits.check_field_degree(polynomial.len() - 1)?;
        let leading = polynomial.last().expect("positive degree");
        let leading = BigRational::new(leading.numer().clone(), leading.denom().clone());
        let mut common = BigInt::one();
        for c in &mut polynomial {
            let (n, d) = std::mem::take(c).into_raw();
            *c = BigRational::new(n, d) / &leading;
            common = common.lcm(c.denom());
        }
        let primitive: Vec<_> = polynomial
            .iter()
            .map(|c| c.numer() * (&common / c.denom()))
            .collect();
        limits.check_integer_bits(&primitive, "number field coefficient bits")?;
        Self::from_modulus(primitive, polynomial.into_iter().collect(), limits)
    }

    fn from_modulus(
        polynomial: Vec<BigInt>,
        modulus: UniPolynomial,
        limits: NumberFieldLimits,
    ) -> Result<Self> {
        let (integral, scale, center) = reduced_model(&modulus)?;

        power_basis::certify_irreducible(&integral)?;
        let primitive = IntUniPoly::try_from_uni_polynomial(&integral)?;
        let chain = sturm_chain(&primitive)?;
        let real = sign_variations_inf(&chain, false)? - sign_variations_inf(&chain, true)?;
        let degree = integral.coefficients().len() - 1;
        let signature = (real, (degree - real) / 2);
        let MaximalOrder {
            order,
            mut integral_basis,
            discriminant,
            mut index,
        } = Order::maximal(&integral, discriminant(&primitive)?)?;
        // β = (m/s)α − center. Translation is unimodular; the index for mα
        // differs by the determinant of diag(1,s,…,s^(n-1)).
        if !scale.is_one() {
            let mut power = BigRational::one();
            for j in 1..integral_basis.len() {
                power *= &scale;
                index *= power.denom();
                for row in &mut integral_basis {
                    row[j] *= &power;
                }
            }
        }
        // The triangular rows now refer to z = α − center/scale. Keep them
        // for back substitution and expose the same basis in powers of α.
        let translation = if center.is_zero() {
            None
        } else {
            let center = center / scale;
            let triangular = integral_basis.clone();
            let offset = -&center;
            for row in &mut integral_basis {
                symrs_core::check_cancelled()?;
                translate(row, &offset);
            }
            Some(TranslatedBasis { center, triangular })
        };
        Ok(Self(Arc::new(FieldData {
            polynomial,
            modulus,
            order,
            integral_basis,
            translation,
            discriminant,
            index,
            signature,
            limits,
        })))
    }

    /// The primitive integer relation in ascending order, with positive leading coefficient.
    pub fn polynomial(&self) -> &[BigInt] {
        &self.0.polynomial
    }

    /// The dimension over Q.
    pub fn degree(&self) -> usize {
        self.0.polynomial.len() - 1
    }

    /// The signature `(real embeddings, pairs of complex embeddings)`.
    pub fn signature(&self) -> (usize, usize) {
        self.0.signature
    }

    /// The signed discriminant of the maximal order.
    pub fn discriminant(&self) -> &BigInt {
        &self.0.discriminant
    }

    /// The index `[O_K : Z[mα]]`, where m is the least positive integer with mα integral.
    pub fn index(&self) -> &BigInt {
        &self.0.index
    }

    /// Basis vectors of the maximal order, in ascending power-basis coordinates.
    pub fn integral_basis(&self) -> &[Vec<BigRational>] {
        &self.0.integral_basis
    }
}

/// For degrees above two, β = scale · α − center has mean conjugate in [−1/2,1/2).
pub(crate) fn reduced_model(
    modulus: &UniPolynomial,
) -> Result<(UniPolynomial, BigRational, BigRational)> {
    let (integral, scale) = integral_model(modulus)?;
    let degree = integral.coefficients().len() - 1;
    if degree <= 2 {
        return Ok((integral, scale, BigRational::zero()));
    }
    // Translate the mean root into [−1/2,1/2), independently of the input origin.
    let mean = -integral.coefficient(degree - 1) / BigInt::from(degree);
    let center = BigRational::from_integer(nearest_integer(&mean));
    if center.is_zero() {
        return Ok((integral, scale, center));
    }
    let mut coefficients = integral.coefficients().to_vec();
    translate(&mut coefficients, &center);
    Ok((coefficients.into_iter().collect(), scale, center))
}

/// In-place Taylor shift p(X) ← p(X + amount), ascending coefficients.
pub(crate) fn translate<T>(coefficients: &mut [T], amount: &T)
where
    T: std::ops::AddAssign,
    for<'a> &'a T: std::ops::Mul<Output = T>,
{
    for start in (1..coefficients.len()).rev() {
        for i in start..coefficients.len() {
            let delta = &coefficients[i] * amount;
            coefficients[i - 1] += delta;
        }
    }
}
