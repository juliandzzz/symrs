use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use super::{
    MAX_MACK_SPIN, MAX_MELLIN_LABEL, MellinError, factorial, half_dimension, integer, rising,
    validate_label, validate_scalar_dimension,
};

/// The Mack polynomial of a scalar four-point conformal partial wave.
///
/// Its leading coefficient in `t` is one. Odd spin is allowed for the kinematical
/// polynomial, but its exchange coupling vanishes for identical bosons.
/// Construction uses the finite sum of Gopakumar–Sinha ([arXiv:1809.10975], (B.1)–(B.2)).
///
/// [arXiv:1809.10975]: https://arxiv.org/abs/1809.10975
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MackPolynomial {
    h: BigRational,
    twist: BigRational,
    spin: u32,
    coefficients: Vec<Vec<BigRational>>,
}

/// Data for the candidate simple pole at `s = twist + 2 level` of a unit-block exchange.
///
/// The exact residue is [`Self::relative_residue`] times the Gamma normalization. This is
/// the pole part only: adding a polynomial contact term does not affect it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExchangePole {
    /// The position of this pole in `s`.
    pub location: BigRational,
    /// The factor independent of descendant level and `t`.
    pub normalization: ExchangeNormalization,
    external_dimension: BigRational,
    relative_coefficients: Vec<BigRational>,
}

/// Exact factored normalization of the exchange to a unit lightcone block.
///
/// The factor is `prefactor Γ(2 beta) / (Γ(beta)^4 Γ(external_gap)^2)`.
/// The last factor is understood as a squared reciprocal Gamma, including its zeros
/// when `external_gap` is a nonpositive integer (collision with a measure pole).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExchangeNormalization {
    /// The rational factor `-2 (dimension - 1)_spin / 2^spin`.
    pub prefactor: BigRational,
    /// The argument `(dimension + spin)/2`.
    pub beta: BigRational,
    /// The argument `external_dimension - twist/2`.
    pub external_gap: BigRational,
}

impl MackPolynomial {
    /// Constructs a scalar or spinning Mack polynomial in positive integer spacetime dimension.
    ///
    /// # Errors
    /// Rejects dimensions below the unitarity bounds, nonpositive scalar dimensions, nonzero
    /// spin in 1D, and zero-twist spinning representations (including chiral currents in 2D).
    /// Returns [`MellinError::Size`] for `spin` above [`MAX_MACK_SPIN`].
    pub fn new(
        spacetime_dimension: u32,
        dimension: &BigRational,
        spin: u32,
    ) -> Result<Self, MellinError> {
        let h = half_dimension(spacetime_dimension)?;
        validate_label(spin, MAX_MACK_SPIN)?;
        let twist = dimension - integer(spin);
        let coefficients = if spin == 0 {
            validate_scalar_dimension(dimension, &h)?;
            vec![vec![BigRational::one()]]
        } else {
            if spacetime_dimension == 1 {
                return Err(MellinError::SpinInOneDimension);
            }
            if twist <= BigRational::zero()
                || twist < &(h.clone() - BigRational::one()) * integer(2)
            {
                return Err(MellinError::InvalidSpinningDimension);
            }
            spinning_coefficients(&h, dimension, &twist, spin)
        };
        Ok(Self {
            h,
            twist,
            spin,
            coefficients,
        })
    }

    /// Coefficients in the basis `((twist-s)/2)_m (external_dimension-t/2)_n`.
    /// Each row corresponds to `m`, and its entries are in increasing order of `n`.
    #[must_use]
    pub fn coefficients(&self) -> &[Vec<BigRational>] {
        &self.coefficients
    }

    /// Evaluates the bivariate polynomial at `(s, t)`.
    #[must_use]
    pub fn evaluate(
        &self,
        s: &BigRational,
        t: &BigRational,
        external_dimension: &BigRational,
    ) -> BigRational {
        let x = (&self.twist - s) / integer(2);
        let y = external_dimension - t / integer(2);
        rising_basis(
            &x,
            self.coefficients
                .iter()
                .map(|row| rising_basis(&y, row.iter().cloned())),
        )
    }

    /// Specializes the polynomial to `s = twist + 2 level`, in the rising basis
    /// `(external_dimension-t/2)_n` ordered by increasing `n`.
    #[must_use]
    pub fn coefficients_at_pole(&self, level: u32) -> Vec<BigRational> {
        let mut specialized = vec![BigRational::zero(); self.coefficients[0].len()];
        let mut falling = BigRational::one();
        for (m, row) in (0..=self.spin.min(level)).zip(&self.coefficients) {
            for (coefficient, term) in specialized.iter_mut().zip(row) {
                *coefficient += &falling * term;
            }
            falling *= integer(m) - integer(level);
        }
        specialized
    }

    /// Returns the candidate pole and its residue for a unit-OPE-coefficient exchange.
    ///
    /// The rational relative weight is `((1 + twist/2 - external_dimension)_level)^2 /
    /// (level! (dimension - d/2 + 1)_level)`, multiplying the Mack polynomial at that pole.
    /// This weight may vanish, so not every candidate location is an actual pole.
    /// The relative weight follows from [Gopakumar–Sinha, eq. (2.14)](https://arxiv.org/abs/1809.10975);
    /// the common Gamma factor is fixed by the unit lightcone-block normalization.
    ///
    /// # Errors
    /// Rejects invalid external dimensions and the free-scalar shortening point, where a
    /// null descendant makes the generic exchange-tower normalization inapplicable.
    /// Returns [`MellinError::Size`] for a level above [`MAX_MELLIN_LABEL`].
    pub fn exchange_pole(
        &self,
        external_dimension: &BigRational,
        level: u32,
    ) -> Result<ExchangePole, MellinError> {
        validate_scalar_dimension(external_dimension, &self.h)?;
        validate_label(level, MAX_MELLIN_LABEL)?;
        let dimension = &self.twist + integer(self.spin);
        let descendant_base = &dimension - &self.h + BigRational::one();
        if descendant_base.is_zero() {
            return Err(MellinError::ShortScalarExchange);
        }
        let half_twist = &self.twist / integer(2);
        let external_gap = external_dimension - &half_twist;
        let weight = rising(&(BigRational::one() - &external_gap), level);
        let weight = &weight * &weight
            / (BigRational::from_integer(factorial(level)) * rising(&descendant_base, level));
        let mut relative_coefficients = self.coefficients_at_pole(level);
        for coefficient in &mut relative_coefficients {
            *coefficient *= &weight;
        }
        let prefactor = -integer(2) * rising(&(dimension - BigRational::one()), self.spin)
            / power_of_two(self.spin);
        Ok(ExchangePole {
            location: &self.twist + integer(level) * integer(2),
            normalization: ExchangeNormalization {
                prefactor,
                beta: half_twist + integer(self.spin),
                external_gap,
            },
            external_dimension: external_dimension.clone(),
            relative_coefficients,
        })
    }
}

impl ExchangePole {
    /// Relative residue coefficients in the rising basis `(external_dimension-t/2)_n`.
    #[must_use]
    pub fn relative_coefficients(&self) -> &[BigRational] {
        &self.relative_coefficients
    }

    /// Evaluates the rational part of the residue, before the common Gamma normalization.
    #[must_use]
    pub fn relative_residue(&self, t: &BigRational) -> BigRational {
        let y = &self.external_dimension - t / integer(2);
        rising_basis(&y, self.relative_coefficients.iter().cloned())
    }
}

fn spinning_coefficients(
    h: &BigRational,
    dimension: &BigRational,
    twist: &BigRational,
    spin: u32,
) -> Vec<Vec<BigRational>> {
    let a = twist / integer(2);
    let beta = &a + integer(spin);
    let excess = &a - h + BigRational::one();
    let scale = power_of_two(spin) * BigRational::from_integer(factorial(spin));
    (0..=spin)
        .map(|m| {
            let beta_m = &beta - integer(m);
            let m_factor = &scale * rising(&beta_m, m) / BigRational::from_integer(factorial(m));
            let trace_factor = rising(&(h + integer(spin - m) - BigRational::one()), m);
            (0..=spin - m)
                .map(|n| {
                    let rest = spin - m - n;
                    let a_n = &a + integer(n);
                    let delta_n = dimension + integer(n) - BigRational::one();
                    let coefficient =
                        &m_factor * rising(&a_n, spin - n) * rising(&(&a_n + integer(m)), rest)
                            / (BigRational::from_integer(factorial(n) * factorial(rest))
                                * rising(&delta_n, spin - n));
                    let coefficient = if (m + n) % 2 == 0 {
                        coefficient
                    } else {
                        -coefficient
                    };
                    let series = if h.is_one() && m == spin {
                        two_dimensional_highest_mack_series(spin, &a, &delta_n)
                    } else {
                        terminating_mack_series(m, &excess, &beta_m, &a_n, &delta_n) / &trace_factor
                    };
                    coefficient * series
                })
                .collect()
        })
        .collect()
}

fn terminating_mack_series(
    m: u32,
    excess: &BigRational,
    beta_m: &BigRational,
    a_n: &BigRational,
    delta_n: &BigRational,
) -> BigRational {
    // At the conserved-current bound (a)_k^2/(2a)_k tends to zero for k > 0.
    if excess.is_zero() {
        return BigRational::one();
    }
    let twice_excess = excess * integer(2);
    let mut term = BigRational::one();
    let mut sum = BigRational::one();
    for k in 0..m {
        let j = integer(k);
        let factor = excess + &j;
        term *= -integer(m - k) * &factor * &factor * (delta_n + &j)
            / (integer(k + 1) * (&twice_excess + &j) * (beta_m + &j) * (a_n + &j));
        sum += &term;
    }
    sum
}

fn two_dimensional_highest_mack_series(
    spin: u32,
    half_twist: &BigRational,
    delta_minus_one: &BigRational,
) -> BigRational {
    // For m=spin, n=0 at h=1 the 4F3 reduces to 2F1[-spin, Δ-1; twist; 1],
    // which vanishes by Chu–Vandermonde. Differentiate its h-dependent terms
    // and divide by the derivative (spin-1)! of (h-1)_spin at h=1.
    let twist = half_twist * integer(2);
    let mut term = BigRational::one();
    let mut log_derivative = BigRational::zero();
    let mut derivative = BigRational::zero();
    for k in 0..spin {
        let j = integer(k);
        let shifted_twist = &twist + &j;
        term *= -integer(spin - k) * (delta_minus_one + &j) / (integer(k + 1) * &shifted_twist);
        log_derivative += integer(2) / shifted_twist - integer(2) / (half_twist + j);
        derivative += &term * &log_derivative;
    }
    derivative / BigRational::from_integer(factorial(spin - 1))
}

fn power_of_two(exponent: u32) -> BigRational {
    BigRational::from_integer(BigInt::one() << exponent)
}

fn rising_basis(
    base: &BigRational,
    coefficients: impl Iterator<Item = BigRational>,
) -> BigRational {
    let mut value = BigRational::zero();
    let mut rising = BigRational::one();
    let mut factor = base.clone();
    for coefficient in coefficients {
        value += coefficient * &rising;
        rising *= &factor;
        factor += BigRational::one();
    }
    value
}
