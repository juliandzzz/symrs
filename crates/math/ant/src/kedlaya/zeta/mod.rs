//! Certify the integral zeta numerator from the Frobenius matrix.

use num_bigint::BigInt;
use num_traits::{One, Signed};
use symrs_algebra::linear::normal_forms::DenseMatrix;

use super::cohomology::{ReductionPlan, matrix_scale};
use super::extension::{Element, UnramifiedRing};
use super::matrix::{determinant_coefficients, linear_frobenius};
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
        Self {
            max_genus: 8,
            max_extension_degree: 8,
            max_work_digits: 256,
            max_polynomial_degree: 4_096,
        }
    }
}

impl KedlayaLimits {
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
    /// Returns the ascending integer coefficients of `det(1 − T F_q)`.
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
    let n = field.degree();
    let dimension = equation.len() - 2;
    if dimension / 2 > limits.max_genus || n > limits.max_extension_degree {
        return Err(AntError::ResourceLimit("Kedlaya genus or extension degree"));
    }
    let p = BigInt::from(field.characteristic());
    let q = p.pow(n as u32);
    let scale = matrix_scale(field.characteristic(), dimension + 1) * n as u32;
    let bounds = weil_bounds(&q, dimension);
    let precision = reconstruction_precision(&p, &bounds, scale, limits.max_work_digits)?;
    let plan = ReductionPlan::new(
        field.characteristic(),
        dimension + 1,
        precision,
        limits.max_polynomial_degree,
        limits.max_work_digits,
    )?;
    let semilinear = plan.scaled_frobenius(field, equation, inverse_derivative_mod_p)?;
    let ring = UnramifiedRing::new(field, precision);
    let residues = linear_frobenius(&ring, semilinear, n);
    let coefficients = determinant_coefficients(&ring, &residues);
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

fn weil_bounds(q: &BigInt, dimension: usize) -> Vec<BigInt> {
    let mut binomial = BigInt::one();
    let mut power = BigInt::one();
    (1..=dimension)
        .map(|k| {
            binomial *= dimension + 1 - k;
            binomial /= k;
            power *= q;
            (&binomial * &binomial * &power).sqrt()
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
    let required = bounds
        .iter()
        .enumerate()
        .map(|(i, bound)| (bound << 1usize) * p.pow((i as u32 + 1) * scale))
        .max()
        .expect("positive cohomology dimension");
    let mut modulus = BigInt::one();
    for precision in 1..=max_digits {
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
