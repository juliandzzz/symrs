//! Exact Laurent expansions and generator transformations for genus-one modular forms.
//!
//! Here `q = exp(2πiτ)`. Fourier indices and exclusive cutoffs count powers of
//! `q^(1/24)`, so the same series type represents cusp forms, theta constants,
//! Dedekind eta, and the pole of `j`.

pub mod fay;
pub mod graphs;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::linear::CanonicalRing;
use symrs_algebra::polynomial::{CancelOnly, LaurentError, SparseLaurent};
use symrs_algebra::series::{OrderedTermIter, SeriesError};
use thiserror::Error;

/// The index of `q` on the Fourier lattice.
pub const Q_EXPONENT_DENOMINATOR: i64 = 24;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum QSeriesError {
    #[error("Fourier index {index} is not below the exclusive cutoff {cutoff}")]
    TermOutsidePrecision { index: i64, cutoff: i64 },
    #[error("cannot extend Fourier precision from {available} to {requested}")]
    InsufficientPrecision { available: i64, requested: i64 },
    #[error("divisor has no known nonzero Fourier coefficient")]
    UnknownDivisorValuation,
    #[error("Fourier index or cutoff {0} does not fit in i64")]
    ExponentOverflow(i128),
    #[error("cannot allocate a divisor-sum table for Fourier cutoff {0}")]
    PrecisionTooLarge(i64),
    #[error(transparent)]
    Laurent(#[from] LaurentError),
}

/// A rational Laurent series known at every Fourier index below its cutoff.
///
/// Absent terms below the cutoff are zero; coefficients at or above it are
/// unknown, not zero. Equality includes the precision as well as the terms.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QSeries {
    cutoff: i64,
    terms: Vec<(i64, BigRational)>,
}

/// The normalizations are `E_k = 1 + O(q)`, `η = q^(1/24)(1 + O(q))`,
/// `Δ = η^24`, and `j = E4^3/Δ`. Theta constants are at zero elliptic argument.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModularForm {
    E2,
    E4,
    E6,
    E8,
    E10,
    Eta,
    Delta,
    J,
    Theta2,
    Theta3,
    Theta4,
}

/// Generators in the standard action on the upper half-plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Sl2zGenerator {
    /// `τ ↦ -1/τ`.
    S,
    /// `τ ↦ τ + 1`.
    T,
}

/// Exact metadata for `f(gτ) = ζ24^m τ^(k/2) target(τ) + a τ/(2πi)`.
///
/// `ζ24 = exp(2πi/24)` and `τ^(k/2)` uses the principal branch on the
/// upper half-plane. The additive term occurs only for the inversion of `E2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Sl2zTransformation {
    pub target: ModularForm,
    pub zeta24_power: i8,
    pub twice_tau_power: u8,
    pub anomaly_tau_coefficient: i8,
}

impl QSeries {
    /// The zero truncation `O(q^(cutoff/24))`, with no claim beyond the cutoff.
    #[must_use]
    pub fn zero(cutoff: i64) -> Self {
        Self {
            cutoff,
            terms: Vec::new(),
        }
    }

    /// Construct a series, adding repeated indices and dropping zero coefficients.
    ///
    /// # Errors
    /// Returns an error if any supplied index is at or above `cutoff`.
    pub fn from_terms(
        cutoff: i64,
        terms: impl IntoIterator<Item = (i64, BigRational)>,
    ) -> Result<Self, QSeriesError> {
        let mut support = SparseLaurent::default();
        for (index, coefficient) in terms {
            if index >= cutoff {
                return Err(QSeriesError::TermOutsidePrecision { index, cutoff });
            }
            symrs_core::check_cancelled().map_err(LaurentError::from)?;
            support.add_term(index, coefficient);
        }
        Ok(Self {
            cutoff,
            terms: support.into_iter().collect(),
        })
    }

    /// The first index whose coefficient is unknown.
    #[must_use]
    pub const fn cutoff(&self) -> i64 {
        self.cutoff
    }

    /// The known nonzero terms, in increasing order of Fourier index.
    pub fn terms(&self) -> impl Iterator<Item = (i64, &BigRational)> {
        self.terms
            .iter()
            .map(|(index, coefficient)| (*index, coefficient))
    }

    /// The index of the first known nonzero coefficient, if any.
    #[must_use]
    pub fn valuation(&self) -> Option<i64> {
        self.terms.first().map(|(index, _)| *index)
    }

    /// Return zero for an absent known coefficient and `None` for an unknown one.
    #[must_use]
    pub fn coefficient(&self, index: i64) -> Option<BigRational> {
        (index < self.cutoff).then(|| {
            self.terms
                .binary_search_by_key(&index, |&(i, _)| i)
                .map_or_else(
                    |_| BigRational::zero(),
                    |position| self.terms[position].1.clone(),
                )
        })
    }

    /// Restrict to a smaller or equal cutoff.
    ///
    /// # Errors
    /// Returns an error if the requested cutoff exceeds the available precision.
    pub fn truncate(&self, cutoff: i64) -> Result<Self, QSeriesError> {
        if cutoff > self.cutoff {
            return Err(QSeriesError::InsufficientPrecision {
                available: self.cutoff,
                requested: cutoff,
            });
        }
        Ok(Self {
            cutoff,
            terms: self
                .known_terms(cutoff)
                .iter()
                .map(|term| {
                    symrs_core::check_cancelled().map_err(LaurentError::from)?;
                    Ok(term.clone())
                })
                .collect::<Result<_, LaurentError>>()?,
        })
    }

    /// Add to the common cutoff.
    #[must_use]
    pub fn add(&self, rhs: &Self) -> Self {
        let cutoff = self.cutoff.min(rhs.cutoff);
        let terms = OrderedTermIter::add_infallible(
            self.known_terms(cutoff),
            rhs.known_terms(cutoff),
            &CanonicalRing,
        )
        .collect();
        Self { cutoff, terms }
    }

    /// Subtract to the common cutoff.
    #[must_use]
    pub fn subtract(&self, rhs: &Self) -> Self {
        let cutoff = self.cutoff.min(rhs.cutoff);
        let terms = OrderedTermIter::sub_infallible(
            self.known_terms(cutoff),
            rhs.known_terms(cutoff),
            &CanonicalRing,
        )
        .collect();
        Self { cutoff, terms }
    }

    /// Multiply every known coefficient by a scalar, retaining the cutoff.
    #[must_use]
    pub fn scale(&self, scalar: &BigRational) -> Self {
        if scalar.is_zero() {
            return Self::zero(self.cutoff);
        }
        Self {
            cutoff: self.cutoff,
            terms: self.terms().map(|(i, c)| (i, c * scalar)).collect(),
        }
    }

    /// Multiply by `q^(offset/24)`, shifting both the indices and the cutoff.
    ///
    /// # Errors
    /// Returns an error if the result cannot be indexed by `i64`.
    pub fn shift(&self, offset: i64) -> Result<Self, QSeriesError> {
        let offset = i128::from(offset);
        let cutoff = checked_index(i128::from(self.cutoff) + offset)?;
        let terms = self
            .terms()
            .map(|(i, c)| {
                symrs_core::check_cancelled().map_err(LaurentError::from)?;
                Ok((checked_index(i128::from(i) + offset)?, c.clone()))
            })
            .collect::<Result<_, QSeriesError>>()?;
        Ok(Self { cutoff, terms })
    }

    /// Multiply to `min(Pa + vb, Pb + va)`, where `P` denotes a cutoff and
    /// `v` the valuation (the cutoff itself if only zeros are known).
    ///
    /// # Errors
    /// Returns an error if the result cannot be indexed by `i64`.
    pub fn multiply(&self, rhs: &Self) -> Result<Self, QSeriesError> {
        let cutoff = checked_index(
            (i128::from(self.cutoff) + rhs.valuation_bound())
                .min(i128::from(rhs.cutoff) + self.valuation_bound()),
        )?;
        let (Some(a), Some(b)) = (self.valuation(), rhs.valuation()) else {
            return Ok(Self::zero(cutoff));
        };
        // The leading term survives truncation; retain the exact offending index.
        checked_index(i128::from(a) + i128::from(b))?;
        let terms = OrderedTermIter::mul(&self.terms, &rhs.terms, Some(cutoff), &CanonicalRing)
            .collect::<Result<_, _>>()
            .map_err(|error| match error {
                SeriesError::Cancelled(reason) => LaurentError::Cancelled(reason),
                SeriesError::Overflow => LaurentError::ExponentOverflow,
                _ => unreachable!("rational multiplication in an infallible ring"),
            })?;
        Ok(Self { cutoff, terms })
    }

    /// Divide by a series with a known leading term. For dividend `a` and
    /// divisor `b`, the quotient cutoff is `min(Pa - vb, Pb + va - 2*vb)`.
    ///
    /// # Errors
    /// Returns an error if the divisor has no known nonzero term or if the
    /// quotient cannot be indexed by `i64`.
    pub fn divide(&self, divisor: &Self) -> Result<Self, QSeriesError> {
        let vb = i128::from(
            divisor
                .valuation()
                .ok_or(QSeriesError::UnknownDivisorValuation)?,
        );
        let precision = (i128::from(self.cutoff) - vb)
            .min(i128::from(divisor.cutoff) + self.valuation_bound() - 2 * vb);
        let cutoff = checked_index(precision)?;
        let Some(va) = self.valuation() else {
            return Ok(Self::zero(cutoff));
        };
        checked_index(i128::from(va) - vb)?;
        let terms = self.laurent()?.divide_truncated(
            &divisor.laurent()?,
            checked_index(precision - 1)?,
            &mut CancelOnly,
        )?;
        Ok(Self {
            cutoff,
            terms: terms.into_iter().collect(),
        })
    }

    /// The multiplicative inverse, with cutoff `P - 2*v`.
    ///
    /// # Errors
    /// Returns an error if no leading term is known or the inverse cannot be
    /// indexed by `i64`.
    pub fn reciprocal(&self) -> Result<Self, QSeriesError> {
        let valuation = self
            .valuation()
            .ok_or(QSeriesError::UnknownDivisorValuation)?;
        let precision = i128::from(self.cutoff) - 2 * i128::from(valuation);
        let cutoff = checked_index(precision)?;
        let terms = self
            .laurent()?
            .inverse_truncated(checked_index(precision - 1)?, &mut CancelOnly)?;
        Ok(Self {
            cutoff,
            terms: terms.into_iter().collect(),
        })
    }

    /// Take a nonnegative integer power. The zeroth power is one and always
    /// includes its constant coefficient, even if the input cutoff is nonpositive.
    ///
    /// # Errors
    /// Returns an error if the result cannot be indexed by `i64`.
    pub fn pow(&self, exponent: u32) -> Result<Self, QSeriesError> {
        match exponent {
            0 => Self::from_terms(self.cutoff.max(1), [(0, BigRational::one())]),
            1 => Ok(self.clone()),
            _ => {
                let half = self.pow(exponent / 2)?;
                let square = half.multiply(&half)?;
                if exponent.is_multiple_of(2) {
                    Ok(square)
                } else {
                    square.multiply(self)
                }
            }
        }
    }

    /// Apply `Dq = q d/dq`. The cutoff advances by one when it is zero,
    /// since the derivative of the first unknown term is then zero.
    #[must_use]
    pub fn dq(&self) -> Self {
        Self {
            cutoff: if self.cutoff == 0 { 1 } else { self.cutoff },
            terms: self
                .terms()
                .filter(|(index, _)| *index != 0)
                .map(|(index, c)| {
                    (
                        index,
                        c * BigRational::new(index.into(), Q_EXPONENT_DENOMINATOR.into()),
                    )
                })
                .collect(),
        }
    }

    fn known_terms(&self, cutoff: i64) -> &[(i64, BigRational)] {
        &self.terms[..self.terms.partition_point(|(i, _)| *i < cutoff)]
    }

    // Sparse division schedules only nonzero residuals, even at very large cutoffs.
    fn laurent(&self) -> Result<SparseLaurent<i64, BigRational>, LaurentError> {
        Ok(SparseLaurent::from_terms(self.terms.iter().cloned())?)
    }

    fn valuation_bound(&self) -> i128 {
        self.valuation().map_or(i128::from(self.cutoff), i128::from)
    }
}

impl ModularForm {
    /// Generate the exact Fourier expansion to the requested exclusive cutoff.
    ///
    /// # Errors
    /// Returns an error if a required Fourier index is out of range or if the
    /// requested Eisenstein divisor-sum table cannot be allocated.
    pub fn q_series(self, cutoff: i64) -> Result<QSeries, QSeriesError> {
        let normalized_eisenstein = |normalization| {
            eisenstein(
                u32::from(self.twice_weight() / 2 - 1),
                normalization,
                cutoff,
            )
        };
        match self {
            Self::E2 => normalized_eisenstein(-24),
            Self::E4 => normalized_eisenstein(240),
            Self::E6 => normalized_eisenstein(-504),
            Self::E8 => normalized_eisenstein(480),
            Self::E10 => normalized_eisenstein(-264),
            Self::Eta => shifted_euler_power(cutoff, 1, 1),
            Self::Delta => shifted_euler_power(cutoff, Q_EXPONENT_DENOMINATOR, 24),
            Self::J => j_invariant(cutoff),
            Self::Theta2 | Self::Theta3 | Self::Theta4 => theta_constant(self, cutoff),
        }
    }

    /// Twice the modular weight (the quasimodular weight for `E2`).
    #[must_use]
    pub const fn twice_weight(self) -> u8 {
        match self {
            Self::E2 => 4,
            Self::E4 => 8,
            Self::E6 => 12,
            Self::E8 => 16,
            Self::E10 => 20,
            Self::Delta => 24,
            Self::J => 0,
            Self::Eta | Self::Theta2 | Self::Theta3 | Self::Theta4 => 1,
        }
    }

    /// The exact substitution law for a modular generator.
    #[must_use]
    pub const fn transformation(self, generator: Sl2zGenerator) -> Sl2zTransformation {
        match generator {
            Sl2zGenerator::S => Sl2zTransformation {
                target: match self {
                    Self::Theta2 => Self::Theta4,
                    Self::Theta4 => Self::Theta2,
                    _ => self,
                },
                zeta24_power: if self.twice_weight() == 1 { -3 } else { 0 },
                twice_tau_power: self.twice_weight(),
                anomaly_tau_coefficient: if matches!(self, Self::E2) { 12 } else { 0 },
            },
            Sl2zGenerator::T => {
                let (target, zeta24_power) = match self {
                    Self::Eta => (Self::Eta, 1),
                    Self::Theta2 => (Self::Theta2, 3),
                    Self::Theta3 => (Self::Theta4, 0),
                    Self::Theta4 => (Self::Theta3, 0),
                    _ => (self, 0),
                };
                Sl2zTransformation {
                    target,
                    zeta24_power,
                    twice_tau_power: 0,
                    anomaly_tau_coefficient: 0,
                }
            }
        }
    }
}

fn checked_index(index: i128) -> Result<i64, QSeriesError> {
    i64::try_from(index).map_err(|_| QSeriesError::ExponentOverflow(index))
}

fn eisenstein(power: u32, normalization: i32, cutoff: i64) -> Result<QSeries, QSeriesError> {
    if cutoff <= 0 {
        return Ok(QSeries::zero(cutoff));
    }
    let max_n = (cutoff - 1) / Q_EXPONENT_DENOMINATOR;
    let len = usize::try_from(max_n + 1).map_err(|_| QSeriesError::PrecisionTooLarge(cutoff))?;
    let mut sigma = Vec::new();
    sigma
        .try_reserve_exact(len)
        .map_err(|_| QSeriesError::PrecisionTooLarge(cutoff))?;
    sigma.resize_with(len, BigInt::zero);
    for divisor in 1..len {
        let contribution = BigInt::from(divisor).pow(power);
        for multiple in (divisor..len).step_by(divisor) {
            symrs_core::check_cancelled().map_err(LaurentError::from)?;
            sigma[multiple] += &contribution;
        }
    }
    let normalization = BigInt::from(normalization);
    let indices = (Q_EXPONENT_DENOMINATOR..cutoff).step_by(Q_EXPONENT_DENOMINATOR as usize);
    let terms = indices
        .zip(sigma.into_iter().skip(1))
        .map(|(index, sum)| (index, BigRational::from_integer(&normalization * sum)));
    QSeries::from_terms(cutoff, [(0, BigRational::one())].into_iter().chain(terms))
}

fn shifted_euler_power(cutoff: i64, offset: i64, power: u32) -> Result<QSeries, QSeriesError> {
    if cutoff <= offset {
        return Ok(QSeries::zero(cutoff));
    }
    euler_product(cutoff - offset)?.pow(power)?.shift(offset)
}

fn j_invariant(cutoff: i64) -> Result<QSeries, QSeriesError> {
    if cutoff <= -Q_EXPONENT_DENOMINATOR {
        return Ok(QSeries::zero(cutoff));
    }
    let unit_cutoff = checked_index(i128::from(cutoff) + i128::from(Q_EXPONENT_DENOMINATOR))?;
    let numerator = ModularForm::E4.q_series(unit_cutoff)?.pow(3)?;
    let delta_unit = euler_product(unit_cutoff)?.pow(24)?;
    numerator
        .divide(&delta_unit)?
        .shift(-Q_EXPONENT_DENOMINATOR)
}

fn euler_product(cutoff: i64) -> Result<QSeries, QSeriesError> {
    let mut terms = vec![(0, BigRational::one())];
    // Euler’s pentagonal theorem gives the eta product without dense multiplication.
    for n in 1_i128.. {
        symrs_core::check_cancelled().map_err(LaurentError::from)?;
        let lower = 12 * n * (3 * n - 1);
        if lower >= i128::from(cutoff) {
            break;
        }
        let sign = BigRational::from_integer(if n % 2 == 0 { 1.into() } else { (-1).into() });
        let upper = lower + 24 * n;
        if upper < i128::from(cutoff) {
            terms.push((checked_index(upper)?, sign.clone()));
        }
        terms.push((checked_index(lower)?, sign));
    }
    QSeries::from_terms(cutoff, terms)
}

fn theta_constant(form: ModularForm, cutoff: i64) -> Result<QSeries, QSeriesError> {
    let mut terms = Vec::new();
    for n in 0_i128.. {
        symrs_core::check_cancelled().map_err(LaurentError::from)?;
        let index = if form == ModularForm::Theta2 {
            3 * (2 * n + 1).pow(2)
        } else {
            12 * n.pow(2)
        };
        if index >= i128::from(cutoff) {
            break;
        }
        let coefficient = if index == 0 {
            1
        } else if form == ModularForm::Theta4 && n % 2 == 1 {
            -2
        } else {
            2
        };
        terms.push((
            checked_index(index)?,
            BigRational::from_integer(coefficient.into()),
        ));
    }
    QSeries::from_terms(cutoff, terms)
}

#[cfg(test)]
mod series_tests;
