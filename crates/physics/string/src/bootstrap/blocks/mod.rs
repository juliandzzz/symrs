//! Identical-scalar conformal blocks in the Dolan–Osborn normalization.
//!
//! We use `k_beta(z) = z^beta * 2F1(beta, beta; 2 beta; z)` and normalize the
//! coefficient of the outermost lightcone monomial to one. The quadratic
//! Casimir differential operator below has eigenvalue `C / 2`.

use num_bigint::BigInt;
use num_rational::BigRational as Q;
use num_traits::{One, Signed, Zero};
use symrs_algebra::high_precision::{BinaryPrecision, HighPrecisionError, HighPrecisionReal};
use thiserror::Error;

mod crossing;
pub use crossing::{
    ChiralPoint, CrossingDerivative, CrossingParity, CrossingTable, chiral_point,
    crossing_derivatives, dolan_osborn_value,
};

/// Exact formal block in `w = r exp(i theta)` and `v = r exp(-i theta)`.
///
/// The degree `spin + n` homogeneous polynomial at level `n` is multiplied
/// by `(w v)^((delta - spin)/2) 4^delta`. The angular basis is normalized so
/// that the coefficient of `w^j` in the degree `j` harmonic is one.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RadialExpansion {
    dimension: u32,
    delta: Q,
    spin: usize,
    levels: Vec<Vec<Q>>,
}

/// A mixed crossing derivative of a truncated radial block.
///
/// Its exact value is `(4 rho*)^delta 2^(-2 phi) (a + b sqrt(2))`, with
/// `rho* = 3 - 2 sqrt(2)` and `[a,b]` returned by [`Self::coefficients`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RadialCrossingDerivative {
    order: (usize, usize),
    coefficient: Quadratic,
}

/// Block input, resonance, or numerical evaluation errors.
#[derive(Clone, Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum BlockError {
    #[error("dimension must be at least two for a radial block")]
    Dimension,
    #[error("Dolan–Osborn closed forms are supported only in dimensions two and four")]
    ClosedFormDimension,
    #[error("scaling dimension must be positive, except for the spin-zero identity")]
    ScalingDimension,
    #[error("spin, order, or numerical series length exceeds the dense block limit")]
    Size,
    #[error("chiral hypergeometric coefficients have a pole at order {0}")]
    ChiralPole(usize),
    #[error("Casimir recursion is resonant at level {level}, spin {spin}")]
    Resonance { level: usize, spin: usize },
    #[error("the evaluation point is outside the Euclidean series domain")]
    Point,
    #[error(transparent)]
    Precision(#[from] HighPrecisionError),
}

/// Return the exact coefficients multiplying `z^(beta+n)`, `0 <= n <= order`.
/// The identity `k_0 = 1` is defined by continuity from positive beta.
///
/// # Errors
/// Returns an error when the requested order exceeds the limit or a
/// hypergeometric denominator vanishes before the series terminates.
pub fn chiral_series(beta: &Q, order: usize) -> Result<Vec<Q>, BlockError> {
    if order > MAX_CHIRAL_ORDER {
        return Err(BlockError::Size);
    }
    hypergeometric_series(beta, beta, &(beta * q(2)), order)
}

/// Quadratic Casimir `delta(delta-d) + spin(spin+d-2)`.
pub fn casimir_eigenvalue(dimension: u32, delta: &Q, spin: usize) -> Q {
    delta * (delta - q(dimension)) + q(spin) * (q(spin) + q(dimension) - q(2))
}

impl RadialExpansion {
    /// Compute a scalar-external block by triangular Casimir recursion in rho.
    ///
    /// # Errors
    /// Returns an error on unsupported size, invalid labels, or a degenerate
    /// descendant Casimir. Short blocks requiring an analytic limit at a
    /// resonance are not selected implicitly.
    pub fn from_casimir(
        dimension: u32,
        delta: &Q,
        spin: usize,
        order: usize,
    ) -> Result<Self, BlockError> {
        let mut block = Self::new(dimension, delta, spin, order)?;
        let target = &casimir_eigenvalue(dimension, delta, spin) / q(2);
        let twist = (delta - q(spin)) / q(2);
        for level in (2..=order).step_by(2) {
            let degree = spin + level;
            let energy = delta + q(level);
            let forcing = descendant_source(dimension, &block.levels, &twist, level);
            for (j, coefficient, harmonic) in angular_components(dimension, forcing) {
                if coefficient.is_zero() {
                    continue;
                }
                let gap = &target - casimir_eigenvalue(dimension, &energy, j) / q(2);
                if gap.is_zero() {
                    return Err(BlockError::Resonance { level, spin: j });
                }
                let scale = coefficient / gap;
                let shift = (degree - j) / 2;
                for (output, a) in block.levels[level][shift..].iter_mut().zip(harmonic) {
                    *output += &scale * a;
                }
            }
        }
        Ok(block)
    }

    /// Expand the independent Dolan–Osborn closed form in radial coordinates.
    ///
    /// # Errors
    /// Returns an error for dimensions other than two and four, invalid labels,
    /// size limits, or singular hypergeometric parameters.
    pub fn from_dolan_osborn(
        dimension: u32,
        delta: &Q,
        spin: usize,
        order: usize,
    ) -> Result<Self, BlockError> {
        let (a, b) = dolan_osborn_parameters(dimension, delta, spin)?;
        let mut block = Self::new(dimension, delta, spin, order)?;
        if delta.is_zero() {
            return Ok(block);
        }
        let half = q(2).recip();
        let a_series = hypergeometric_series(&half, &a, &(&a + &half), order / 2)?;
        let b_series = hypergeometric_series(&half, &b, &(&b + &half), order / 2)?;
        let mut previous = Vec::new();
        for n in 0..=order / 2 {
            let degree = spin + 2 * n;
            let mut numerator = vec![Q::zero(); degree + 1 + usize::from(dimension == 4)];
            for i in 0..=n {
                let value = &a_series[i] * &b_series[n - i];
                if dimension == 2 {
                    numerator[spin + 2 * i] += &value;
                    if spin != 0 {
                        numerator[2 * (n - i)] += value;
                    }
                } else {
                    numerator[spin + 1 + 2 * i] += &value;
                    numerator[2 * (n - i)] -= value;
                }
            }
            let output = if dimension == 2 {
                numerator
            } else {
                let mut quotient = divide_w_minus_v(numerator);
                for (x, y) in quotient[1..].iter_mut().zip(previous) {
                    *x += y;
                }
                previous = quotient.clone();
                quotient
            };
            block.levels[2 * n] = output;
        }
        Ok(block)
    }

    /// Maximum descendant level, including identically zero odd levels.
    pub fn order(&self) -> usize {
        self.levels.len() - 1
    }

    /// Coefficients in ascending powers of `w`; total degree is `spin + level`.
    pub fn homogeneous_level(&self, level: usize) -> Option<&[Q]> {
        self.levels.get(level).map(Vec::as_slice)
    }

    /// Check `(D - C/2) G = O(r^(delta+order+1))` by exact application of
    /// the differential operator. No recursion coefficients are solved for.
    pub fn verifies_casimir(&self) -> bool {
        let half_c = casimir_eigenvalue(self.dimension, &self.delta, self.spin) / q(2);
        let twist = (&self.delta - q(self.spin)) / q(2);
        self.levels.iter().enumerate().all(|(level, p)| {
            let mut residual = descendant_source(self.dimension, &self.levels, &twist, level);
            let degree = self.spin + level;
            let mut numerator = vec![Q::zero(); degree + 2];
            for (i, c) in p.iter().enumerate() {
                let a = &twist + q(i);
                let b = &twist + q(degree - i);
                residual[i] += c * (&a * (&a - q(1)) + &b * (&b - q(1)) - &half_c);
                numerator[i] += c * a;
                numerator[i + 1] -= c * b;
            }
            for (r, c) in residual.iter_mut().zip(divide_w_minus_v(numerator)) {
                *r += c * q(self.dimension - 2);
            }
            residual.iter().all(Zero::is_zero)
        })
    }

    /// Evaluate the truncated normalized series `G(r, eta) / (4 r)^delta`.
    ///
    /// # Errors
    /// Requires `0 <= r < 1` and `-1 <= eta <= 1`.
    pub fn evaluate_normalized(&self, r: &Q, eta: &Q) -> Result<Q, BlockError> {
        if r.is_negative() || r >= &Q::one() || eta.abs() > Q::one() {
            return Err(BlockError::Point);
        }
        let degree = self.spin + self.order();
        let mut chebyshev = vec![Q::one(), eta.clone()];
        for k in 2..=degree {
            chebyshev.push(q(2) * eta * &chebyshev[k - 1] - &chebyshev[k - 2]);
        }
        Ok(self.levels.iter().rev().fold(Q::zero(), |sum, coeff| {
            let degree = coeff.len() - 1;
            let angular: Q = coeff
                .iter()
                .enumerate()
                .map(|(i, c)| c * &chebyshev[i.abs_diff(degree - i)])
                .sum();
            sum * r + angular
        }))
    }

    /// Evaluate the truncated block at a specified working precision.
    /// This does not enclose the omitted radial tail.
    ///
    /// # Errors
    /// Returns errors for out-of-domain coordinates or numerical range limits.
    pub fn evaluate(
        &self,
        r: &Q,
        eta: &Q,
        precision: BinaryPrecision,
    ) -> Result<HighPrecisionReal, BlockError> {
        let normalized = self.evaluate_normalized(r, eta)?;
        let scale = positive_power(&(q(4) * r), &self.delta, precision)?;
        Ok(scale.checked_mul(&HighPrecisionReal::from_rational(&normalized, precision)?)?)
    }

    fn new(dimension: u32, delta: &Q, spin: usize, order: usize) -> Result<Self, BlockError> {
        if dimension < 2 {
            return Err(BlockError::Dimension);
        }
        validate_labels(delta, spin)?;
        if order > MAX_RADIAL_ORDER {
            return Err(BlockError::Size);
        }
        let mut levels: Vec<_> = (0..=order).map(|n| vec![Q::zero(); spin + n + 1]).collect();
        levels[0] = harmonic(dimension, spin);
        Ok(Self {
            dimension,
            delta: delta.clone(),
            spin,
            levels,
        })
    }

    /// Derivatives of the radial truncation at `z=zbar=1/2` in any dimension
    /// covered by this expansion, ordered by `(m,n)` with `m <= n` and
    /// `m + n <= lambda`. Exact here refers to the finite radial truncation,
    /// not a bound on the omitted tail of the full block.
    ///
    /// # Errors
    /// Requires a nonnegative external dimension and derivative order at most 16.
    pub fn crossing_derivatives(
        &self,
        phi: &Q,
        lambda: usize,
        parity: CrossingParity,
    ) -> Result<Vec<RadialCrossingDerivative>, BlockError> {
        if phi.is_negative() {
            return Err(BlockError::ScalingDimension);
        }
        if lambda > 16 {
            return Err(BlockError::Size);
        }
        let twist = (&self.delta - q(self.spin)) / q(2);
        let log_rho_derivative = log_rho_jet(lambda);
        let jets: Vec<_> = (0..=self.spin + self.order())
            .map(|i| monomial_jet(&(&twist + q(i)), phi, &log_rho_derivative))
            .collect();
        let rho = Quadratic { a: q(3), b: -q(2) };
        let levels: Vec<_> = self
            .levels
            .iter()
            .scan(Quadratic::rational(q(1)), |power, level| {
                let weighted = level
                    .iter()
                    .map(|coefficient| power.scale(coefficient))
                    .collect::<Vec<_>>();
                *power = power.multiply(&rho);
                Some(weighted)
            })
            .collect();
        let mut entries = Vec::new();
        for m in 0..=lambda / 2 {
            for n in m..=lambda - m {
                let even = (m + n) % 2 == 0;
                let mut coefficient = Quadratic::default();
                if even == (parity == CrossingParity::Symmetric) {
                    for level in &levels {
                        let degree = level.len() - 1;
                        for (i, factor) in level.iter().enumerate() {
                            if factor.is_zero() {
                                continue;
                            }
                            let derivative = jets[i][m].multiply(&jets[degree - i][n]);
                            coefficient.add(&factor.multiply(&derivative));
                        }
                    }
                    coefficient = coefficient.scale(&q(2));
                }
                entries.push(RadialCrossingDerivative {
                    order: (m, n),
                    coefficient,
                });
            }
        }
        Ok(entries)
    }
}

impl RadialCrossingDerivative {
    /// Partial derivative indices `(m,n)`.
    pub fn order(&self) -> (usize, usize) {
        self.order
    }

    /// Rational and `sqrt(2)` coefficients in the common normalization.
    pub fn coefficients(&self) -> [&Q; 2] {
        [&self.coefficient.a, &self.coefficient.b]
    }
}

const MAX_RADIAL_ORDER: usize = 128;
const MAX_CHIRAL_ORDER: usize = 4096;

fn validate_labels(delta: &Q, spin: usize) -> Result<(), BlockError> {
    if delta.is_negative() || (delta.is_zero() && spin != 0) {
        return Err(BlockError::ScalingDimension);
    }
    if spin > MAX_RADIAL_ORDER {
        return Err(BlockError::Size);
    }
    Ok(())
}

fn dolan_osborn_parameters(dimension: u32, delta: &Q, spin: usize) -> Result<(Q, Q), BlockError> {
    validate_labels(delta, spin)?;
    let shift = match dimension {
        2 => q(0),
        4 => q(2),
        _ => return Err(BlockError::ClosedFormDimension),
    };
    Ok(((delta + q(spin)) / q(2), (delta - q(spin) - shift) / q(2)))
}

fn hypergeometric_series(a: &Q, b: &Q, c: &Q, order: usize) -> Result<Vec<Q>, BlockError> {
    let mut out = vec![Q::one()];
    for n in 0..order {
        let numerator = &out[n] * (a + q(n)) * (b + q(n));
        if numerator.is_zero() {
            out.resize(order + 1, Q::zero());
            break;
        }
        let denominator = (c + q(n)) * q(n + 1);
        if denominator.is_zero() {
            return Err(BlockError::ChiralPole(n + 1));
        }
        out.push(numerator / denominator);
    }
    Ok(out)
}

fn descendant_source(dimension: u32, levels: &[Vec<Q>], twist: &Q, level: usize) -> Vec<Q> {
    let mut output = vec![Q::zero(); levels[level].len()];
    for k in 1..=level / 2 {
        let lower = &levels[level - 2 * k];
        let degree = lower.len() - 1;
        // Each mixed Casimir correction is -(d-2)(w v)^k (E_w+E_v).
        let mixed = q(dimension - 2) * (q(2) * twist + q(degree));
        for (i, c) in lower.iter().enumerate() {
            let a = twist + q(i);
            let b = twist + q(degree - i);
            output[i + 2 * k] -= q(2) * c * a;
            output[i] -= q(2) * c * b;
            output[i + k] -= c * &mixed;
        }
    }
    output
}

fn angular_components(dimension: u32, mut p: Vec<Q>) -> impl Iterator<Item = (usize, Q, Vec<Q>)> {
    let degree = p.len() - 1;
    (0..=degree / 2).filter_map(move |shift| {
        let coefficient = p[shift].clone();
        if coefficient.is_zero() {
            return None;
        }
        let spin = degree - 2 * shift;
        let basis = harmonic(dimension, spin);
        for (entry, b) in p[shift..].iter_mut().zip(&basis) {
            *entry -= &coefficient * b;
        }
        Some((spin, coefficient, basis))
    })
}

fn harmonic(dimension: u32, spin: usize) -> Vec<Q> {
    let mut coefficients = vec![Q::zero(); spin + 1];
    coefficients[0] = Q::one();
    coefficients[spin] = Q::one();
    if dimension > 2 {
        let nu = q(dimension - 2) / q(2);
        for i in 1..=spin / 2 {
            let value = &coefficients[i - 1] * (&nu + q(i - 1)) * q(spin - i + 1)
                / (q(i) * (&nu + q(spin - i)));
            coefficients[i] = value.clone();
            coefficients[spin - i] = value;
        }
    }
    coefficients
}

fn divide_w_minus_v(numerator: Vec<Q>) -> Vec<Q> {
    let degree = numerator.len() - 1;
    let mut running = Q::zero();
    numerator
        .into_iter()
        .take(degree)
        .map(|c| {
            running -= c;
            running.clone()
        })
        .collect()
}

fn positive_power(
    value: &Q,
    exponent: &Q,
    precision: BinaryPrecision,
) -> Result<HighPrecisionReal, BlockError> {
    if exponent.is_zero() {
        return Ok(HighPrecisionReal::one(precision));
    }
    if value.is_zero() && exponent.is_positive() {
        return Ok(HighPrecisionReal::zero(precision));
    }
    let value = HighPrecisionReal::from_rational(value, precision)?;
    if exponent.is_integer() {
        return Ok(value.checked_pow(exponent.numer())?);
    }
    let exponent = HighPrecisionReal::from_rational(exponent, precision)?;
    Ok(value.ln()?.checked_mul(&exponent)?.exp()?)
}

fn q(value: impl Into<BigInt>) -> Q {
    Q::from_integer(value.into())
}

fn log_rho_jet(order: usize) -> Vec<Q> {
    // rho'/rho = 1/(z sqrt(1-z)) = 2 sqrt(2)/((1+2x) sqrt(1-2x)).
    let mut result = Vec::with_capacity(order);
    let mut binomial = q(1);
    let mut previous = q(0);
    for k in 0..order {
        previous = q(2) * (&binomial - previous);
        result.push(previous.clone());
        binomial *= q(2 * k + 1) / q(k + 1);
    }
    result
}

fn monomial_jet(exponent: &Q, phi: &Q, log_rho_derivative: &[Q]) -> Vec<Quadratic> {
    let mut logarithmic = Vec::with_capacity(log_rho_derivative.len());
    let mut external = -q(2) * phi;
    for rho in log_rho_derivative {
        logarithmic.push(Quadratic {
            a: external.clone(),
            b: exponent * rho,
        });
        external *= q(2);
    }
    let mut out = vec![Quadratic::rational(q(1))];
    let mut factorial = q(1);
    for n in 0..logarithmic.len() {
        let mut coefficient = Quadratic::default();
        for k in 0..=n {
            coefficient.add(&logarithmic[k].multiply(&out[n - k]));
        }
        out.push(coefficient.scale(&q(n + 1).recip()));
    }
    for (n, term) in out.iter_mut().enumerate().skip(1) {
        factorial *= q(n);
        *term = term.scale(&factorial);
    }
    out
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
struct Quadratic {
    a: Q,
    b: Q,
}

impl Quadratic {
    fn rational(a: Q) -> Self {
        Self { a, b: Q::zero() }
    }

    fn multiply(&self, rhs: &Self) -> Self {
        Self {
            a: &self.a * &rhs.a + q(2) * &self.b * &rhs.b,
            b: &self.a * &rhs.b + &self.b * &rhs.a,
        }
    }

    fn scale(&self, scale: &Q) -> Self {
        Self {
            a: &self.a * scale,
            b: &self.b * scale,
        }
    }

    fn add(&mut self, rhs: &Self) {
        self.a += &rhs.a;
        self.b += &rhs.b;
    }

    fn is_zero(&self) -> bool {
        self.a.is_zero() && self.b.is_zero()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chiral_series_recovers_the_logarithm_and_identity() {
        let log_series = chiral_series(&q(1), 8).unwrap();
        assert_eq!(
            log_series,
            (1..=9).map(|n| q(n).recip()).collect::<Vec<_>>()
        );
        assert_eq!(chiral_series(&q(0), 2).unwrap(), [q(1), q(0), q(0)]);
    }

    #[test]
    fn radial_casimir_matches_both_exact_dolan_osborn_forms() {
        for dimension in [2, 4] {
            for (delta, spin) in [(q(7) / q(2), 0), (q(29) / q(7), 2), (q(4), 2)] {
                let radial = RadialExpansion::from_casimir(dimension, &delta, spin, 10).unwrap();
                let closed =
                    RadialExpansion::from_dolan_osborn(dimension, &delta, spin, 10).unwrap();
                assert_eq!(closed, radial, "d={dimension}, delta={delta}, spin={spin}");
                assert!(closed.verifies_casimir());
            }
        }
    }

    #[test]
    fn exact_casimir_equation_in_three_and_six_dimensions() {
        let scalar_3d = RadialExpansion::from_casimir(3, &q(3), 0, 2).unwrap();
        assert_eq!(
            scalar_3d.homogeneous_level(2).unwrap(),
            &[q(3) / q(8), q(9) / q(20), q(3) / q(8)],
        );
        for dimension in [3, 6] {
            for spin in [0, 1, 3] {
                let delta = q(2 * dimension + 1) / q(2) + q(spin);
                let series = RadialExpansion::from_casimir(dimension, &delta, spin, 9).unwrap();
                assert!(series.verifies_casimir(), "d={dimension}, spin={spin}");
                assert!(
                    series
                        .homogeneous_level(1)
                        .unwrap()
                        .iter()
                        .all(Zero::is_zero)
                );
                assert!(
                    series
                        .homogeneous_level(2)
                        .unwrap()
                        .iter()
                        .any(|c| !c.is_zero())
                );
            }
            let mut wrong = RadialExpansion::from_casimir(dimension, &q(7), 2, 4).unwrap();
            wrong.levels[2][2] += q(1);
            assert!(!wrong.verifies_casimir());
        }
    }

    #[test]
    fn high_precision_diagonal_agrees_with_radial_series() {
        let prec = BinaryPrecision::new(192).unwrap();
        let z = q(16) / q(25);
        let rho = q(1) / q(4);
        let delta = q(7) / q(2);
        let closed = dolan_osborn_value(4, &delta, 0, (&z, &z), 256, prec).unwrap();
        let radial = RadialExpansion::from_casimir(4, &delta, 0, 46)
            .unwrap()
            .evaluate(&rho, &q(1), prec)
            .unwrap();
        assert!(
            (closed.to_rational() - radial.to_rational()).abs()
                < Q::new(1.into(), BigInt::one() << 80)
        );
    }

    #[test]
    fn crossing_identity_has_exact_normalization_and_parity() {
        let phi = q(1) / q(2);
        let antisym =
            crossing_derivatives(4, &q(0), 0, &phi, 5, CrossingParity::Antisymmetric).unwrap();
        let sym = crossing_derivatives(4, &q(0), 0, &phi, 5, CrossingParity::Symmetric).unwrap();
        assert_eq!(antisym.entries().len(), 12);
        for (anti, sym) in antisym.entries().iter().zip(sym.entries()) {
            let (m, n) = anti.order();
            assert!(m <= n && m + n <= 5);
            let zero = if (m + n) % 2 == 0 { anti } else { sym };
            assert_eq!(zero.coefficients(), &[q(0), q(0), q(0), q(0)]);
        }
        let prec = BinaryPrecision::new(128).unwrap();
        let values = antisym.evaluate(4, prec).unwrap();
        // For the identity direct minus crossed is sqrt(v) - sqrt(u).
        assert_eq!(values[0].to_rational(), q(0));
        assert_eq!(values[1].to_rational(), q(-1));
    }

    #[test]
    fn fourth_dimensional_crossing_value_uses_the_wronskian_on_the_diagonal() {
        let half = q(1) / q(2);
        let prec = BinaryPrecision::new(128).unwrap();
        let table = crossing_derivatives(4, &q(4), 2, &q(0), 2, CrossingParity::Symmetric).unwrap();
        let value = dolan_osborn_value(4, &q(4), 2, (&half, &half), 120, prec).unwrap();
        let difference =
            table.evaluate(120, prec).unwrap()[0].to_rational() - q(2) * value.to_rational();
        assert!(difference.abs() <= Q::new(1.into(), BigInt::one() << 126));
    }

    #[test]
    fn radial_crossing_derivatives_are_exact_over_the_quadratic_field() {
        let series = RadialExpansion::from_casimir(3, &q(2), 0, 0).unwrap();
        let data = series
            .crossing_derivatives(&(q(1) / q(2)), 3, CrossingParity::Antisymmetric)
            .unwrap();
        assert_eq!(data[1].order(), (0, 1));
        assert_eq!(data[1].coefficients(), [&q(-2), &q(4)]);
        assert_eq!(data[2].coefficients(), [&q(0), &q(0)]);
    }

    #[test]
    fn radial_crossing_derivatives_converge_to_the_independent_closed_form() {
        let delta = q(4);
        let phi = q(1) / q(2);
        let prec = BinaryPrecision::new(192).unwrap();
        let exact =
            crossing_derivatives(4, &delta, 2, &phi, 3, CrossingParity::Antisymmetric).unwrap();
        let exact = exact.evaluate(192, prec).unwrap();
        let radial = RadialExpansion::from_casimir(4, &delta, 2, 26).unwrap();
        let radial = radial
            .crossing_derivatives(&phi, 3, CrossingParity::Antisymmetric)
            .unwrap();
        let sqrt_two = HighPrecisionReal::from_rational(&q(2), prec)
            .unwrap()
            .sqrt()
            .unwrap()
            .to_rational();
        let rho = q(3) - q(2) * &sqrt_two;
        let scale = (q(4) * rho).pow(4) / q(2);
        let tolerance = Q::new(1.into(), BigInt::one() << 36);
        for (from_closed, from_radial) in exact.iter().zip(radial) {
            let [a, b] = from_radial.coefficients();
            let approximate = &scale * (a + b * &sqrt_two);
            assert!(
                (from_closed.to_rational() - approximate).abs() < tolerance,
                "{:?}",
                from_radial.order()
            );
        }
    }
}
