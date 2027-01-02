//! Numerical periods for real-branched hyperelliptic curves of genus one and two.

mod branch;
mod quadrature;

use super::CurveError;
use crate::univariate::UniPolynomial;
use branch::RealBranches;

/// Resource and discretization limits for [`hyperelliptic_periods`].
#[derive(Clone, Copy, Debug)]
pub struct PeriodLimits {
    max_coefficient_bits: u64,
    max_panels: u32,
    quadrature_tolerance: f64,
}

impl Default for PeriodLimits {
    fn default() -> Self {
        Self {
            max_coefficient_bits: 65_536,
            max_panels: 16_777_216,
            quadrature_tolerance: 1e-12,
        }
    }
}

impl PeriodLimits {
    /// Removes work budgets while keeping the default quadrature tolerance.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_coefficient_bits: u64::MAX,
            max_panels: u32::MAX,
            quadrature_tolerance: 1e-12,
        }
    }

    /// Caps the bit length of each numerator and denominator of the input.
    #[must_use]
    pub const fn with_max_coefficient_bits(mut self, bits: u64) -> Self {
        self.max_coefficient_bits = bits;
        self
    }

    /// Caps the number of quadrature panels per branch interval.
    #[must_use]
    pub const fn with_max_panels(mut self, panels: u32) -> Self {
        self.max_panels = panels;
        self
    }

    /// Sets the absolute quadrature discretization target in the internal affine chart.
    ///
    /// This does not bound roundoff or error amplification in the raw and normalized matrices.
    #[must_use]
    pub const fn with_quadrature_tolerance(mut self, tolerance: f64) -> Self {
        self.quadrature_tolerance = tolerance;
        self
    }
}

/// One complex period in double precision.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PeriodComplex {
    pub re: f64,
    pub im: f64,
}

/// Period matrices in the canonical cycle convention of [`hyperelliptic_periods`].
#[derive(Clone, Debug)]
pub struct PeriodMatrix {
    a: Vec<Vec<PeriodComplex>>,
    b: Vec<Vec<PeriodComplex>>,
    normalized: Vec<Vec<PeriodComplex>>,
}

impl PeriodMatrix {
    pub fn genus(&self) -> usize {
        self.a.len()
    }

    /// `A`, with form index as row and cycle index as column.
    pub fn a(&self) -> &[Vec<PeriodComplex>] {
        &self.a
    }

    /// `B`, with form index as row and cycle index as column.
    pub fn b(&self) -> &[Vec<PeriodComplex>] {
        &self.b
    }

    /// `A⁻¹B`, purely imaginary in this cycle convention.
    ///
    /// Numerical symmetry and positive definiteness of its imaginary part are
    /// checked, not imposed by averaging the returned matrix.
    pub fn normalized(&self) -> &[Vec<PeriodComplex>] {
        &self.normalized
    }
}

/// Integrates `x^k dx/y`, `0 ≤ k < g`, on `y² = p(x)`.
///
/// The degree of `p` must be 3–6 and all finite roots must be real and simple.
/// With roots in increasing order, `c_j` lifts the interval from root `j` to
/// root `j+1` left-to-right on the sheet `y = sqrt(lc(p)) ∏ sqrt(z - root)`,
/// using upper-half-plane boundary values of the principal square roots, and
/// returns on the other sheet. With zero-based indices, the canonical cycles
/// are `a_j = c_(2j)` and `b_j = ∑_{k=j}^{g-1} c_(2k+1)`.
/// This orientation has `c_j · c_(j+1) = +1`, hence `a_i · b_j = δ_ij`.
/// Only finite intervals are needed, including when infinity is a branch point.
///
/// Root reality and simplicity are certified by exact arithmetic; integration
/// and normalization are numerical. Roots too close in the scaled chart,
/// out-of-range raw periods, or failed numerical Riemann checks are rejected.
///
/// # Errors
///
/// Returns [`CurveError::InvalidInput`] for a zero or nonsquarefree polynomial,
/// zero panel cap, or a discretization target outside `[64 ε, 10⁻⁴]`, where
/// `ε = f64::EPSILON`. Returns [`CurveError::Unsupported`] for other degrees or
/// uncertified branch reality, [`CurveError::LimitExceeded`] when a resource
/// cap is reached, and [`CurveError::Arithmetic`] on numerical breakdown.
pub fn hyperelliptic_periods(
    polynomial: &UniPolynomial,
    limits: PeriodLimits,
) -> Result<PeriodMatrix, CurveError> {
    symrs_core::check_cancelled()?;
    const MIN_TOLERANCE: f64 = 64.0 * f64::EPSILON;
    if limits.max_panels == 0 || !(MIN_TOLERANCE..=1e-4).contains(&limits.quadrature_tolerance) {
        return Err(CurveError::InvalidInput("invalid period quadrature limits"));
    }
    let branches = RealBranches::new(polynomial, limits.max_coefficient_bits)?;
    let genus = branches.genus();
    let (a, b) = canonical_integrals(&branches, genus, limits)?;
    let normalized = normalize(a, b, genus, limits.quadrature_tolerance)?;
    let raw_a = raw_periods(&branches, a, genus)?;
    let raw_b = raw_periods(&branches, b, genus)?;
    Ok(PeriodMatrix {
        a: phased_rows(raw_a, genus, branches.phase()),
        b: phased_rows(raw_b, genus, (branches.phase() + 1) % 4),
        normalized: phased_rows(normalized, genus, 1),
    })
}

// Internally store matrices by column, each column being the moments of one cycle.
// The a- and b-columns have a common phase within each family, with phase(b) = i*phase(a).
type Columns = [[f64; 2]; 2];

fn canonical_integrals(
    branches: &RealBranches,
    genus: usize,
    limits: PeriodLimits,
) -> Result<(Columns, Columns), CurveError> {
    let mut a = [[0.0; 2]; 2];
    let mut b = [[0.0; 2]; 2];
    let mut tail = [0.0; 2];
    for j in (0..genus).rev() {
        let integrate = |interval| {
            branches.cycle_moments(interval, limits.max_panels, limits.quadrature_tolerance)
        };
        let sign = if j % 2 == 0 { 1.0 } else { -1.0 };
        a[j] = integrate(2 * j)?.map(|value| sign * value);
        let odd = integrate(2 * j + 1)?;
        tail = std::array::from_fn(|i| sign.mul_add(odd[i], tail[i]));
        b[j] = tail;
    }
    Ok((a, b))
}

fn normalize(a: Columns, b: Columns, genus: usize, tolerance: f64) -> Result<Columns, CurveError> {
    if genus == 1 {
        let tau = b[0][0] / a[0][0];
        if tau.is_finite() && tau > 0.0 {
            return Ok([[tau, 0.0], [0.0; 2]]);
        }
        return Err(CurveError::Arithmetic(
            "failed positivity check for elliptic periods",
        ));
    }

    let [[a00, a10], [a01, a11]] = a;
    let determinant = a00.mul_add(a11, -a01 * a10);
    let norm = (a00.abs() + a01.abs()).max(a10.abs() + a11.abs());
    let adjugate_norm = (a11.abs() + a01.abs()).max(a10.abs() + a00.abs());
    if determinant.abs() <= 1024.0 * f64::EPSILON * norm * adjugate_norm {
        return Err(CurveError::Arithmetic("a-period matrix is ill-conditioned"));
    }
    let tau = b.map(|[b0, b1]| {
        [
            a11.mul_add(b0, -a01 * b1) / determinant,
            a00.mul_add(b1, -a10 * b0) / determinant,
        ]
    });
    check_riemann(tau, tolerance)?;
    Ok(tau)
}

fn check_riemann(tau: Columns, tolerance: f64) -> Result<(), CurveError> {
    let [[d0, lower], [upper, d1]] = tau;
    let scale = tau.into_iter().flatten().map(f64::abs).fold(1.0, f64::max);
    let difference = (upper - lower).abs();
    let roundoff = 128.0 * f64::EPSILON * scale;
    if !tau.into_iter().flatten().all(f64::is_finite)
        || difference > 32.0 * tolerance * scale + roundoff
    {
        return Err(CurveError::Arithmetic(
            "failed numerical Riemann symmetry check",
        ));
    }
    // Test the Hermitian part minus a margin for observed asymmetry and roundoff.
    let off = upper.midpoint(lower);
    let margin = 0.5 * difference + roundoff;
    let d0 = d0 - margin;
    let d1 = d1 - margin;
    if d0 <= 0.0 || d1 <= 0.0 || d0.mul_add(d1, -off * off) <= 0.0 {
        return Err(CurveError::Arithmetic(
            "imaginary part of normalized periods is not numerically positive definite",
        ));
    }
    Ok(())
}

fn raw_periods(
    branches: &RealBranches,
    periods: Columns,
    genus: usize,
) -> Result<Columns, CurveError> {
    let mut result = [[0.0; 2]; 2];
    for j in 0..genus {
        result[j] = branches.unscale(periods[j])?;
    }
    Ok(result)
}

fn phased_rows(columns: Columns, genus: usize, phase: usize) -> Vec<Vec<PeriodComplex>> {
    (0..genus)
        .map(|i| {
            columns[..genus]
                .iter()
                .map(|column| {
                    let value = column[i];
                    let (re, im) = match phase {
                        0 => (value, 0.0),
                        1 => (0.0, value),
                        2 => (-value, 0.0),
                        3 => (0.0, -value),
                        _ => unreachable!("phase is a power of i modulo four"),
                    };
                    PeriodComplex { re, im }
                })
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_bigint::BigInt;
    use num_rational::BigRational;

    #[test]
    fn elliptic_periods_match_complete_elliptic_integrals() {
        let p = from_roots(&[0, 1, 4]);
        let periods = hyperelliptic_periods(&p, PeriodLimits::default()).unwrap();
        assert_eq!(periods.genus(), 1);
        // For p=x(x-1)(x-4), A=-2K(1/4) and B=-2iK(3/4), with parameter m.
        close(periods.a()[0][0].re, -3.371_500_709_625_192);
        close(periods.a()[0][0].im, 0.0);
        close(periods.b()[0][0].re, 0.0);
        close(periods.b()[0][0].im, -4.313_031_294_999_286);
        close(periods.normalized()[0][0].im, 1.279_261_571_171_006_5);
    }

    #[test]
    fn irrational_even_degree_roots_and_negative_leading_coefficient() {
        let p = polynomial(&[6, 0, -5, 0, 1]);
        let positive = hyperelliptic_periods(&p, PeriodLimits::default()).unwrap();
        let negative = hyperelliptic_periods(&p.scale(&q(-9)), PeriodLimits::default()).unwrap();
        assert_eq!(positive.genus(), 1);
        assert!(positive.a()[0][0].im > 0.0);
        assert!(positive.b()[0][0].re < 0.0);
        close(negative.a()[0][0].re, positive.a()[0][0].im / 3.0);
        close(negative.b()[0][0].im, -positive.b()[0][0].re / 3.0);
        close(
            negative.normalized()[0][0].im,
            positive.normalized()[0][0].im,
        );
    }

    #[test]
    fn genus_two_odd_and_even_models_match_reference_periods() {
        // Independent high-precision Gauss–Legendre quadrature in
        // t=(x-left)^(1/2)/((x-left)^(1/2)+(right-x)^(1/2)).
        let fixtures: [(&[i64], [[f64; 2]; 2]); 2] = [
            (
                &[-3, -1, 0, 2, 4],
                [
                    [1.186_439_970_224_095_3, 0.569_150_214_301_178],
                    [0.569_150_214_301_178, 0.989_062_711_201_197_5],
                ],
            ),
            (
                &[-3, -1, 0, 2, 4, 7],
                [
                    [1.512_632_225_467_315_3, 0.833_361_643_917_571_2],
                    [0.833_361_643_917_571_2, 1.203_647_541_165_716],
                ],
            ),
        ];
        for (roots, expected) in fixtures {
            let periods =
                hyperelliptic_periods(&from_roots(roots), PeriodLimits::default()).unwrap();
            assert_eq!(periods.genus(), 2);
            let tau = periods.normalized();
            for (i, row) in tau.iter().enumerate() {
                for (j, entry) in row.iter().enumerate() {
                    close(entry.re, 0.0);
                    close(entry.im, expected[i][j]);
                    let product_re: f64 =
                        (0..2).map(|k| -periods.a()[i][k].im * tau[k][j].im).sum();
                    let product_im: f64 = (0..2).map(|k| periods.a()[i][k].re * tau[k][j].im).sum();
                    close(product_re, periods.b()[i][j].re);
                    close(product_im, periods.b()[i][j].im);
                }
            }
            close(tau[0][1].im, tau[1][0].im);
            assert!(tau[0][0].im > 0.0);
            assert!(tau[0][0].im * tau[1][1].im - tau[0][1].im * tau[1][0].im > 0.0);
        }
    }

    #[test]
    fn raw_monomial_periods_unscale_without_conditioning_normalization() {
        let roots = [-3, -1, 0, 2, 4];
        let translated = roots.map(|x| (1_i64 << 35) + 8 * x);
        let original = hyperelliptic_periods(&from_roots(&roots), PeriodLimits::default()).unwrap();
        let periods =
            hyperelliptic_periods(&from_roots(&translated), PeriodLimits::default()).unwrap();
        let scale = 8.0_f64.powf(-1.5);
        let shift = 2.0_f64.powi(35);
        for (i, row) in periods.normalized().iter().enumerate() {
            for (j, element) in row.iter().enumerate() {
                close(element.im, original.normalized()[i][j].im);
            }
        }
        for j in 0..2 {
            close(periods.a()[0][j].re, scale * original.a()[0][j].re);
            close(
                periods.a()[1][j].re,
                scale * (shift * original.a()[0][j].re + 8.0 * original.a()[1][j].re),
            );
        }
    }

    #[test]
    fn rejects_nonreal_repeated_unresolved_and_over_budget_inputs() {
        let limits = PeriodLimits::default();
        let mixed = polynomial(&[0, -2, 0, -1, 0, 1]);
        assert!(matches!(
            hyperelliptic_periods(&mixed, limits),
            Err(CurveError::Unsupported(_))
        ));
        assert!(matches!(
            hyperelliptic_periods(&from_roots(&[0, 1, 1]), limits),
            Err(CurveError::InvalidInput(_))
        ));
        assert!(matches!(
            hyperelliptic_periods(&from_roots(&[0, 1, 1_i64 << 40]), limits),
            Err(CurveError::Arithmetic(_))
        ));
        let p = from_roots(&[0, 1, 4]);
        assert!(matches!(
            hyperelliptic_periods(&p, limits.with_max_panels(1)),
            Err(CurveError::LimitExceeded(_))
        ));
        assert!(matches!(
            hyperelliptic_periods(&p, limits.with_max_coefficient_bits(1)),
            Err(CurveError::LimitExceeded(_))
        ));
        assert!(matches!(
            hyperelliptic_periods(&p, limits.with_quadrature_tolerance(f64::NAN)),
            Err(CurveError::InvalidInput(_))
        ));
    }

    fn close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() <= 2e-13 * expected.abs().max(1.0),
            "expected {expected}, got {actual}"
        );
    }

    fn from_roots(roots: &[i64]) -> UniPolynomial {
        roots.iter().fold(UniPolynomial::one(), |p, &root| {
            p.mul(&polynomial(&[-root, 1]))
        })
    }

    fn polynomial(coefficients: &[i64]) -> UniPolynomial {
        UniPolynomial::from_coefficients(coefficients.iter().copied().map(q))
    }

    fn q(value: i64) -> BigRational {
        BigRational::from_integer(BigInt::from(value))
    }
}
