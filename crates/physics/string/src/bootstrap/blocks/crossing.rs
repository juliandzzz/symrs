//! Dolan–Osborn evaluations and exact derivatives in a chiral boundary basis.

use super::{BlockError, chiral_series, dolan_osborn_parameters, positive_power, q};
use num_rational::BigRational as Q;
use num_traits::{One, Signed, Zero};
use symrs_algebra::high_precision::{BinaryPrecision, HighPrecisionReal};

/// The two independent data of the chiral second-order equation at a point.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ChiralPoint {
    pub value: HighPrecisionReal,
    pub derivative: HighPrecisionReal,
}

/// Parity under `(z, zbar) -> (1-z, 1-zbar)`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CrossingParity {
    /// The difference of the direct and crossed terms (`F^-` here).
    Antisymmetric,
    /// The sum of the direct and crossed terms (`F^+` here).
    Symmetric,
}

/// An exact mixed derivative at the crossing-symmetric point.
///
/// It is `2^(-2 phi)` times the dot product of `coefficients` with
/// `[k_a k_b, k_a k_b', k_a' k_b, k_a' k_b']`, all at `z=1/2`.
/// For the identity the two chiral functions are `k_0 = 1`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CrossingDerivative {
    order: (usize, usize),
    coefficients: [Q; 4],
}

/// Exact symbolic crossing derivatives up to a total order, plus the chiral
/// parameters needed to evaluate them. The boundary values are not generally
/// rational; the coefficients of their products are exact rationals.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CrossingTable {
    phi: Q,
    a: Q,
    b: Q,
    entries: Vec<CrossingDerivative>,
}

/// Evaluate the chiral series truncated after `z^(beta+order)` at `0 < z < 1`.
/// The derivative is that of the same truncated series.
///
/// # Errors
/// Returns an error for points outside the stated interval, poles in the
/// series parameters, or numerical range and order limits.
pub fn chiral_point(
    beta: &Q,
    z: &Q,
    order: usize,
    precision: BinaryPrecision,
) -> Result<ChiralPoint, BlockError> {
    if !z.is_positive() || z >= &Q::one() {
        return Err(BlockError::Point);
    }
    let coefficients = chiral_series(beta, order)?;
    let (value, derivative) = coefficients
        .iter()
        .enumerate()
        .rev()
        .fold((Q::zero(), Q::zero()), |(value, derivative), (n, c)| {
            (value * z + c, derivative * z + c * (beta + q(n)))
        });
    let scale = positive_power(z, beta, precision)?;
    Ok(ChiralPoint {
        value: scale.checked_mul(&HighPrecisionReal::from_rational(&value, precision)?)?,
        derivative: scale.checked_mul(&HighPrecisionReal::from_rational(
            &(derivative / z),
            precision,
        )?)?,
    })
}

/// Evaluate the 2D or 4D Dolan–Osborn formula using truncated chiral series.
/// Arguments are independent real cross ratios in `(0,1)`. At coincident
/// arguments the 4D antisymmetric numerator is evaluated by its Wronskian.
/// This method does not enclose tails or cancellation error.
///
/// # Errors
/// Returns errors for unsupported labels, singular parameters, out-of-domain
/// cross ratios, and working-precision or order limits.
pub fn dolan_osborn_value(
    dimension: u32,
    delta: &Q,
    spin: usize,
    point: (&Q, &Q),
    order: usize,
    precision: BinaryPrecision,
) -> Result<HighPrecisionReal, BlockError> {
    let (z, zbar) = point;
    let (a, b) = dolan_osborn_parameters(dimension, delta, spin)?;
    if [z, zbar]
        .into_iter()
        .any(|t| !t.is_positive() || t >= &Q::one())
    {
        return Err(BlockError::Point);
    }
    if delta.is_zero() {
        return Ok(HighPrecisionReal::one(precision));
    }
    let az = chiral_point(&a, z, order, precision)?;
    let bzbar = chiral_point(&b, zbar, order, precision)?;
    if dimension == 2 && spin == 0 {
        return Ok(az.value.checked_mul(&bzbar.value)?);
    }
    if dimension == 4 && z == zbar {
        let first = az.derivative.checked_mul(&bzbar.value)?;
        let second = az.value.checked_mul(&bzbar.derivative)?;
        let scale = HighPrecisionReal::from_rational(&(z * z), precision)?;
        return Ok(first.checked_sub(&second)?.checked_mul(&scale)?);
    }
    let azbar = chiral_point(&a, zbar, order, precision)?;
    let bz = chiral_point(&b, z, order, precision)?;
    let first = az.value.checked_mul(&bzbar.value)?;
    let second = azbar.value.checked_mul(&bz.value)?;
    if dimension == 2 {
        return Ok(first.checked_add(&second)?);
    }
    let scale = HighPrecisionReal::from_rational(&(z * zbar / (z - zbar)), precision)?;
    Ok(first.checked_sub(&second)?.checked_mul(&scale)?)
}

/// Construct all mixed `d_z^m d_zbar^n` crossing derivatives with
/// `m <= n` and `m + n <= lambda` in dimensions two and four.
///
/// # Errors
/// Returns errors for unsupported or invalid labels, a negative external
/// dimension, or an order above 64.
pub fn crossing_derivatives(
    dimension: u32,
    delta: &Q,
    spin: usize,
    phi: &Q,
    lambda: usize,
    parity: CrossingParity,
) -> Result<CrossingTable, BlockError> {
    let (mut a, mut b) = dolan_osborn_parameters(dimension, delta, spin)?;
    if phi.is_negative() {
        return Err(BlockError::ScalingDimension);
    }
    if lambda > 64 {
        return Err(BlockError::Size);
    }
    let identity = delta.is_zero();
    if identity {
        a = Q::zero();
        b = Q::zero();
    }
    let quotient = dimension == 4 && !identity;
    let symmetrize = dimension == 2 && spin != 0;
    let order = lambda + usize::from(quotient);
    let weights = external_jet(phi, order, quotient);
    let jet_a = weighted_chiral_jet(&a, &weights);
    let jet_b = weighted_chiral_jet(&b, &weights);
    let factorials: Vec<_> = (1..=lambda)
        .scan(Q::one(), |factorial, i| {
            *factorial *= q(i);
            Some(factorial.clone())
        })
        .collect();
    let mut entries = Vec::new();
    for m in 0..=lambda / 2 {
        for n in m..=lambda - m {
            let even = (m + n) % 2 == 0;
            let nonzero = even == (parity == CrossingParity::Symmetric);
            let mut coefficients = std::array::from_fn(|_| Q::zero());
            if nonzero {
                for (i, coefficient) in coefficients.iter_mut().enumerate() {
                    let a = |k: usize| &jet_a[k][i / 2];
                    let b = |k: usize| &jet_b[k][i % 2];
                    *coefficient = if quotient {
                        (0..=n)
                            .map(|p| a(m + 1 + p) * b(n - p) - a(n - p) * b(m + 1 + p))
                            .sum()
                    } else if symmetrize {
                        a(m) * b(n) + a(n) * b(m)
                    } else {
                        a(m) * b(n)
                    };
                    for k in [m, n] {
                        if k > 0 {
                            *coefficient *= &factorials[k - 1];
                        }
                    }
                    *coefficient *= q(2);
                }
            }
            entries.push(CrossingDerivative {
                order: (m, n),
                coefficients,
            });
        }
    }
    Ok(CrossingTable {
        phi: phi.clone(),
        a,
        b,
        entries,
    })
}

impl CrossingTable {
    /// Exact derivatives for SL(2) blocks with one real cross ratio.
    /// An entry indexed by `(0,n)` is the `n`th derivative of the crossing
    /// combination with weights `(1-z)^(2 phi)` and `z^(2 phi)`.
    ///
    /// # Errors
    /// Requires both dimensions to be nonnegative and total order at most 64.
    pub fn one_dimensional(
        delta: &Q,
        phi: &Q,
        lambda: usize,
        parity: CrossingParity,
    ) -> Result<Self, BlockError> {
        if delta.is_negative() || phi.is_negative() {
            return Err(BlockError::ScalingDimension);
        }
        if lambda > 64 {
            return Err(BlockError::Size);
        }
        let weight = external_jet(&(q(2) * phi), lambda, false);
        let jet = weighted_chiral_jet(delta, &weight);
        let mut factorial = Q::one();
        let entries = jet
            .into_iter()
            .enumerate()
            .map(|(n, [value, derivative])| {
                if n > 0 {
                    factorial *= q(n);
                }
                let mut coefficients = std::array::from_fn(|_| Q::zero());
                if (n % 2 == 0) == (parity == CrossingParity::Symmetric) {
                    let norm = q(2) * &factorial;
                    coefficients[0] = &norm * value;
                    coefficients[2] = norm * derivative;
                }
                CrossingDerivative {
                    order: (0, n),
                    coefficients,
                }
            })
            .collect();
        Ok(Self {
            phi: phi.clone(),
            a: delta.clone(),
            b: Q::zero(),
            entries,
        })
    }

    /// Chiral seed parameters in the order used in the derivative basis.
    pub fn chiral_parameters(&self) -> (&Q, &Q) {
        (&self.a, &self.b)
    }

    /// Mixed derivatives sorted lexicographically by `(m, n)`.
    pub fn entries(&self) -> &[CrossingDerivative] {
        &self.entries
    }

    /// Numerically evaluate all expressions with the same two chiral seed
    /// truncations. This does not enclose the omitted chiral tails.
    ///
    /// # Errors
    /// Returns errors for singular series parameters or numerical limits.
    pub fn evaluate(
        &self,
        order: usize,
        precision: BinaryPrecision,
    ) -> Result<Vec<HighPrecisionReal>, BlockError> {
        let half = q(2).recip();
        let a = chiral_point(&self.a, &half, order, precision)?;
        let b = chiral_point(&self.b, &half, order, precision)?;
        let weight = positive_power(&half, &(&self.phi * q(2)), precision)?;
        let basis = [
            a.value.checked_mul(&b.value)?,
            a.value.checked_mul(&b.derivative)?,
            a.derivative.checked_mul(&b.value)?,
            a.derivative.checked_mul(&b.derivative)?,
        ];
        self.entries
            .iter()
            .map(|entry| {
                let mut value = HighPrecisionReal::zero(precision);
                for (coefficient, datum) in entry.coefficients.iter().zip(&basis) {
                    let factor = HighPrecisionReal::from_rational(coefficient, precision)?;
                    value = value.checked_add(&datum.checked_mul(&factor)?)?;
                }
                Ok(value.checked_mul(&weight)?)
            })
            .collect()
    }
}

impl CrossingDerivative {
    /// Indices of the mixed derivative.
    pub fn order(&self) -> (usize, usize) {
        self.order
    }

    /// Coefficients in the chiral boundary basis, with `2^(-2 phi)` removed.
    pub fn coefficients(&self) -> &[Q; 4] {
        &self.coefficients
    }
}

fn external_jet(phi: &Q, order: usize, times_z: bool) -> Vec<Q> {
    let mut out = vec![Q::one()];
    for n in 0..order {
        out.push(-q(2) * (&out[n] * (phi - q(n))) / q(n + 1));
    }
    if times_z {
        for n in (1..=order).rev() {
            out[n] = &out[n] / q(2) + &out[n - 1];
        }
        out[0] /= q(2);
    }
    out
}

fn weighted_chiral_jet(beta: &Q, weights: &[Q]) -> Vec<[Q; 2]> {
    let eigenvalue = beta * (beta - q(1));
    let mut jet = vec![[Q::one(), Q::zero()], [Q::zero(), Q::one()]];
    for n in 0..weights.len().saturating_sub(2) {
        let a = q(n + 1) * (q(n) - q(1)) / q(4);
        let b = q(n) * q(n + 1) / q(2) + &eigenvalue;
        let c = (q(n) - q(1)).pow(2);
        let factor = q(8) / (q(n + 2) * q(n + 1));
        jet.push(std::array::from_fn(|i| {
            let mut term = -&a * &jet[n + 1][i] + &b * &jet[n][i];
            if n > 0 {
                term += &c * &jet[n - 1][i];
            }
            term * &factor
        }));
    }
    (0..weights.len())
        .map(|n| std::array::from_fn(|i| (0..=n).map(|k| &weights[n - k] * &jet[k][i]).sum()))
        .collect()
}
