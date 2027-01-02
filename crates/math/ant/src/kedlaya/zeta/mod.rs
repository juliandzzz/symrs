//! Certify the integral zeta numerator from the Frobenius matrix.

use num_bigint::BigInt;
use num_traits::{One, Signed};
use symrs_algebra::linear::charpoly::characteristic_polynomial_with;
use symrs_algebra::linear::normal_forms::DenseMatrix;
use symrs_core::check_cancelled;

use super::cohomology::{ReductionPlan, matrix_scale};
use super::extension::{Element, UnramifiedRing};
use super::matrix::linear_frobenius;
use super::polynomial::Polynomial;
use crate::galois::FiniteFieldExtension;
use crate::{AntError, Result};

/// Work bounds for the dense Frobenius computation.
#[derive(Clone, Copy, Debug)]
pub struct KedlayaLimits {
    max_genus: usize,
    max_extension_degree: usize,
    max_work_digits: u32,
    max_polynomial_degree: usize,
}

impl Default for KedlayaLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl KedlayaLimits {
    /// Leaves work bounded only by representable sizes and cancellation.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_genus: usize::MAX,
            max_extension_degree: usize::MAX,
            max_work_digits: u32::MAX,
            max_polynomial_degree: usize::MAX,
        }
    }

    /// Caps the genus of the input curve.
    #[must_use]
    pub const fn with_max_genus(mut self, max: usize) -> Self {
        self.max_genus = max;
        self
    }

    /// Caps the degree of the field extension over its prime field.
    #[must_use]
    pub const fn with_max_extension_degree(mut self, max: usize) -> Self {
        self.max_extension_degree = max;
        self
    }

    /// Caps working p-adic precision, including guard digits for reduction.
    #[must_use]
    pub const fn with_max_work_digits(mut self, max: u32) -> Self {
        self.max_work_digits = max;
        self
    }

    /// Caps the degree of the dense common Frobenius numerator.
    #[must_use]
    pub const fn with_max_polynomial_degree(mut self, max: usize) -> Self {
        self.max_polynomial_degree = max;
        self
    }
}

/// The certified zeta numerator and Frobenius data over the defining field.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KedlayaZeta {
    numerator: Vec<BigInt>,
    point_count: BigInt,
    frobenius: KedlayaFrobenius,
}

impl KedlayaZeta {
    /// Returns the degree-`2g` projective zeta numerator in ascending order.
    #[must_use]
    pub fn numerator(&self) -> &[BigInt] {
        &self.numerator
    }

    /// Counts points on the smooth projective curve, including infinity.
    #[must_use]
    pub fn point_count(&self) -> &BigInt {
        &self.point_count
    }

    /// Returns a certified p-adic approximation to `F_q`.
    #[must_use]
    pub const fn frobenius(&self) -> &KedlayaFrobenius {
        &self.frobenius
    }
}

/// A p-adic matrix whose entries are `p^(-scale)` times the displayed residues.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KedlayaFrobenius {
    residues: DenseMatrix<Vec<BigInt>>,
    scale: u32,
    precision: u32,
}

impl KedlayaFrobenius {
    /// Returns `p^scale F_q` modulo `p^precision` in the basis `x^i dx/y`.
    /// Column `i` is the image of the `i`-th basis form (indexed from zero).
    /// The matrix has `deg Q − 1` rows. In even degree the additional
    /// eigenvalue `χ(lc(Q)) q` is excluded from the projective numerator.
    /// Each entry is in ascending powers of the root of the monic lift of the
    /// input field modulus; trailing zero coordinates are omitted.
    #[must_use]
    pub const fn scaled_residues(&self) -> &DenseMatrix<Vec<BigInt>> {
        &self.residues
    }

    /// Returns the exponent of the scaling factor `p^scale`.
    #[must_use]
    pub const fn scale(&self) -> u32 {
        self.scale
    }

    /// Returns the modulus exponent for the scaled residues.
    #[must_use]
    pub const fn precision(&self) -> u32 {
        self.precision
    }
}

pub(super) fn compute(
    field: &FiniteFieldExtension,
    equation: &Polynomial,
    inverse_derivative_mod_p: &Polynomial,
    limits: KedlayaLimits,
) -> Result<KedlayaZeta> {
    check_cancelled()?;
    let n = field.degree();
    let degree = equation.len() - 1;
    let genus = (degree - 1) / 2;
    if genus > limits.max_genus || n > limits.max_extension_degree {
        return Err(AntError::ResourceLimit("Kedlaya genus or extension degree"));
    }
    let p = BigInt::from(field.characteristic());
    let q = p.pow(n as u32);
    let scale = matrix_scale(field.characteristic(), degree) * n as u32;
    let bounds = weil_bounds(&q, 2 * genus)?;
    let precision = reconstruction_precision(&p, &bounds, scale, limits.max_work_digits)?;
    let plan = ReductionPlan::new(
        field.characteristic(),
        degree,
        precision,
        limits.max_polynomial_degree,
        limits.max_work_digits,
    )?;
    let semilinear = plan.scaled_frobenius(field, equation, inverse_derivative_mod_p)?;
    let ring = UnramifiedRing::new(field, precision);
    let residues = linear_frobenius(&ring, semilinear, n)?;
    // Descending coefficients of det(λI − F) give det(I − tF) in ascending order.
    let mut coefficients =
        characteristic_polynomial_with(&ring, &residues)?.expect("linear Frobenius is square");
    if degree.is_multiple_of(2) {
        remove_infinity_factor(
            &ring,
            field,
            &equation[degree],
            &q * p.pow(scale),
            &mut coefficients,
        )?;
    }
    let numerator = reconstruct(&ring, &p, &bounds, scale, coefficients)?;
    if !satisfies_functional_equation(&numerator, &q) {
        return Err(AntError::Arithmetic("Kedlaya Weil functional equation"));
    }
    let point_count = &q + 1 + &numerator[1];
    Ok(KedlayaZeta {
        numerator,
        point_count,
        frobenius: KedlayaFrobenius {
            residues,
            scale,
            precision,
        },
    })
}

// In even degree the two points at infinity contribute an extra eigenvalue
// χ(lc(Q)) q on the anti-invariant open-curve cohomology. Divide out its
// scaled factor before reconstruction: it does not obey the Weil bounds.
fn remove_infinity_factor(
    ring: &UnramifiedRing<'_>,
    field: &FiniteFieldExtension,
    leading: &Element,
    scaled_q: BigInt,
    coefficients: &mut Vec<Element>,
) -> Result<()> {
    // χ_q(c) = χ_p(Norm(c)), including for nonconstant field coordinates.
    let coordinates: Vec<_> = leading
        .iter()
        .map(|c| u64::try_from(c).expect("residue below p"))
        .collect();
    let norm = field.norm(&coordinates)?;
    let square = field
        .modulus()
        .field()
        .pow(norm, (field.characteristic() - 1) / 2)
        == 1;
    let eigenvalue = if square { scaled_q } else { -scaled_q };
    for i in 1..coefficients.len() {
        let correction = ring.scale(&coefficients[i - 1], &eigenvalue);
        ring.add_assign(&mut coefficients[i], &correction);
    }
    if !coefficients
        .pop()
        .expect("positive cohomology dimension")
        .is_empty()
    {
        return Err(AntError::Arithmetic(
            "Kedlaya infinity factor does not divide the determinant",
        ));
    }
    Ok(())
}

fn weil_bounds(q: &BigInt, dimension: usize) -> Result<Vec<BigInt>> {
    let mut binomial = BigInt::one();
    let mut power = BigInt::one();
    (1..=dimension)
        .map(|k| {
            check_cancelled()?;
            binomial *= dimension + 1 - k;
            binomial /= k;
            power *= q;
            Ok((&binomial * &binomial * &power).sqrt())
        })
        .collect()
}

fn reconstruction_precision(
    p: &BigInt,
    bounds: &[BigInt],
    scale: u32,
    max_digits: u32,
) -> Result<u32> {
    // The kth determinant coefficient is scaled by p^(k*scale). Require
    // p^(N-k*scale) > 2*WeilBound[k], including for the upper half.
    let step = p.pow(scale);
    let mut scaling = BigInt::one();
    let mut required = BigInt::one();
    for bound in bounds {
        check_cancelled()?;
        scaling *= &step;
        required = required.max((bound << 1usize) * &scaling);
    }
    let mut modulus = BigInt::one();
    for precision in 1..=max_digits {
        check_cancelled()?;
        modulus *= p;
        if modulus > required {
            return Ok(precision);
        }
    }
    Err(AntError::ResourceLimit(
        "Kedlaya zeta reconstruction precision",
    ))
}

fn reconstruct(
    ring: &UnramifiedRing<'_>,
    p: &BigInt,
    bounds: &[BigInt],
    scale: u32,
    coefficients: Vec<Element>,
) -> Result<Vec<BigInt>> {
    let step = p.pow(scale);
    let mut scaling = BigInt::one();
    let mut numerator = vec![BigInt::one()];
    for (coefficient, bound) in coefficients.into_iter().skip(1).zip(bounds) {
        check_cancelled()?;
        scaling *= &step;
        let value = ring.unscale_integer(coefficient, &scaling)?;
        if value.abs() > *bound {
            return Err(AntError::Arithmetic(
                "Kedlaya zeta coefficient outside the Weil bound",
            ));
        }
        numerator.push(value);
    }
    Ok(numerator)
}

fn satisfies_functional_equation(coefficients: &[BigInt], q: &BigInt) -> bool {
    // L(T) = q^g T^(2g) L(1/(qT)), so c_(2g-i) = q^(g-i) c_i.
    let g = coefficients.len() / 2;
    (0..g).all(|i| coefficients[2 * g - i] == q.pow((g - i) as u32) * &coefficients[i])
}
