//! Four-dimensional massless kinematics in a bispinor basis.

use thiserror::Error;

use crate::flow::Complex64;

use super::bracket::{BracketPolynomial, ParkeTaylorAmplitude};
use super::field::{ComplexField, SpinorField};

/// The two chiral spinors of an outgoing leg. Its momentum is their outer product.
#[derive(Clone, Debug, PartialEq)]
pub struct SpinorPair<S> {
    lambda: [S; 2],
    lambda_tilde: [S; 2],
}

/// Row-major bispinor matrix, with `p² = det(p)`.
pub type Bispinor<S> = [[S; 2]; 2];

/// Nonzero massless outgoing momenta with vanishing sum.
#[derive(Clone, Debug)]
pub struct SpinorKinematics<F: SpinorField> {
    field: F,
    legs: Vec<SpinorPair<F::Scalar>>,
}

/// Invalid spinor data or a pole at the requested kinematic point.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum SpinorError {
    #[error("at least three legs are required and characteristic two is unsupported")]
    UnsupportedKinematics,
    #[error("spinor for leg {0} is zero or nonfinite")]
    InvalidSpinor(usize),
    #[error("the outgoing momenta do not sum to zero")]
    MomentumNotConserved,
    #[error("adjacent momentum-twistor angle bracket is singular at leg {0}")]
    SingularTwistor(usize),
    #[error("no regular momentum-twistor sample found for this seed and field")]
    SamplingFailed,
    #[error("leg {0} does not exist in this kinematic point")]
    LegOutOfRange(usize),
    #[error("cyclic order is not a permutation of the kinematic legs")]
    InvalidOrder,
    #[error("helicity/reference data do not match the kinematic legs")]
    InvalidExternalStates,
    #[error("reference spinor has a vanishing bracket with leg {0} or is nonfinite")]
    SingularReference(usize),
    #[error("propagator pole in the ordered interval {start}..{end}")]
    PropagatorPole { start: usize, end: usize },
    #[error("bracket expression has a pole or an unrepresentable coefficient in this field")]
    SingularExpression,
}

impl<S> SpinorPair<S> {
    pub const fn new(lambda: [S; 2], lambda_tilde: [S; 2]) -> Self {
        Self {
            lambda,
            lambda_tilde,
        }
    }

    pub fn lambda(&self) -> &[S; 2] {
        &self.lambda
    }

    pub fn lambda_tilde(&self) -> &[S; 2] {
        &self.lambda_tilde
    }
}

impl<F: SpinorField> SpinorKinematics<F> {
    /// Validate external spinors and total momentum. Binary64 uses a relative
    /// componentwise summation tolerance; exact domains require equality.
    pub fn try_from_spinors(
        field: F,
        legs: Vec<SpinorPair<F::Scalar>>,
    ) -> Result<Self, SpinorError> {
        validate_domain(field, legs.len())?;
        let legs = legs
            .into_iter()
            .enumerate()
            .map(|(i, leg)| {
                let lambda = canonical_spinor(field, leg.lambda(), i)?;
                let lambda_tilde = canonical_spinor(field, leg.lambda_tilde(), i)?;
                if lambda.iter().all(|x| field.is_zero(x))
                    || lambda_tilde.iter().all(|x| field.is_zero(x))
                {
                    return Err(SpinorError::InvalidSpinor(i));
                }
                Ok(SpinorPair::new(lambda, lambda_tilde))
            })
            .collect::<Result<Vec<_>, _>>()?;
        for row in 0..2 {
            for col in 0..2 {
                if !field.sum_is_zero(
                    legs.iter()
                        .map(|p| field.mul(&p.lambda[row], &p.lambda_tilde[col])),
                ) {
                    return Err(SpinorError::MomentumNotConserved);
                }
            }
        }
        Ok(Self { field, legs })
    }

    /// Convert cyclic momentum twistors `[λ₀, λ₁, μ₀, μ₁]` into on-shell
    /// spinors. Each adjacent angle bracket must be nonzero.
    pub fn from_momentum_twistors(
        field: F,
        twistors: &[[F::Scalar; 4]],
    ) -> Result<Self, SpinorError> {
        validate_domain(field, twistors.len())?;
        let data = twistors
            .iter()
            .enumerate()
            .map(|(i, z)| {
                let lambda = canonical_spinor(field, &[z[0].clone(), z[1].clone()], i)?;
                let mu = canonical_spinor(field, &[z[2].clone(), z[3].clone()], i)?;
                Ok(MomentumTwistor { lambda, mu })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Self::try_from_spinors(field, twistor_spinors(field, &data)?)
    }

    /// Generate a reproducible momentum-twistor point from a seed. This yields
    /// complexified kinematics, not a random real scattering event. Other
    /// denominators (e.g. factorization channels) may still vanish.
    pub fn generate(field: F, legs: usize, seed: u64) -> Result<Self, SpinorError> {
        validate_domain(field, legs)?;
        let mut state = seed;
        for _ in 0..64 {
            let twistors: Vec<_> = (0..legs)
                .map(|_| {
                    std::array::from_fn(|_| {
                        let word = splitmix(&mut state);
                        field.integer((word % 251) as i64 - 125)
                    })
                })
                .collect();
            match Self::from_momentum_twistors(field, &twistors) {
                Ok(point) => return Ok(point),
                Err(
                    SpinorError::InvalidSpinor(_)
                    | SpinorError::SingularTwistor(_)
                    | SpinorError::MomentumNotConserved,
                ) => {}
                Err(error) => return Err(error),
            }
        }
        Err(SpinorError::SamplingFailed)
    }

    pub const fn field(&self) -> F {
        self.field
    }

    pub fn legs(&self) -> &[SpinorPair<F::Scalar>] {
        &self.legs
    }

    pub fn momentum(&self, leg: usize) -> Result<Bispinor<F::Scalar>, SpinorError> {
        let pair = self.leg(leg)?;
        Ok(outer(self.field, pair.lambda(), pair.lambda_tilde()))
    }

    pub fn angle(&self, i: usize, j: usize) -> Result<F::Scalar, SpinorError> {
        Ok(wedge(
            self.field,
            self.leg(i)?.lambda(),
            self.leg(j)?.lambda(),
        ))
    }

    pub fn square(&self, i: usize, j: usize) -> Result<F::Scalar, SpinorError> {
        Ok(wedge(
            self.field,
            self.leg(j)?.lambda_tilde(),
            self.leg(i)?.lambda_tilde(),
        ))
    }

    pub fn mandelstam(&self, i: usize, j: usize) -> Result<F::Scalar, SpinorError> {
        Ok(self.field.mul(&self.angle(i, j)?, &self.square(j, i)?))
    }

    /// Evaluate an exact bracket polynomial in this scalar domain.
    pub fn evaluate_polynomial(&self, value: &BracketPolynomial) -> Result<F::Scalar, SpinorError> {
        let f = self.field;
        let mut sum = f.integer(0);
        for (coefficient, angles, squares) in value.terms() {
            let mut term = f
                .rational(coefficient)
                .ok_or(SpinorError::SingularExpression)?;
            for bracket in angles {
                let (i, j) = bracket.legs();
                term = f.mul(&term, &self.angle(i, j)?);
            }
            for bracket in squares {
                let (i, j) = bracket.legs();
                term = f.mul(&term, &self.square(i, j)?);
            }
            sum = f.add(&sum, &term);
        }
        f.canonicalize(&sum).ok_or(SpinorError::SingularExpression)
    }

    /// Evaluate the Parke–Taylor amplitude divided by `i`, rejecting poles.
    pub fn evaluate_parke_taylor_reduced(
        &self,
        value: &ParkeTaylorAmplitude,
    ) -> Result<F::Scalar, SpinorError> {
        let mut denominator = self.field.integer(1);
        for bracket in value.denominator() {
            let (i, j) = bracket.legs();
            denominator = self.field.mul(&denominator, &self.angle(i, j)?);
        }
        self.field
            .div(&self.evaluate_polynomial(value.numerator())?, &denominator)
            .ok_or(SpinorError::SingularExpression)
    }

    fn leg(&self, leg: usize) -> Result<&SpinorPair<F::Scalar>, SpinorError> {
        self.legs.get(leg).ok_or(SpinorError::LegOutOfRange(leg))
    }
}

impl SpinorKinematics<ComplexField> {
    /// Evaluate the Parke–Taylor amplitude with its conventional `i` phase.
    pub fn evaluate_parke_taylor(
        &self,
        value: &ParkeTaylorAmplitude,
    ) -> Result<Complex64, SpinorError> {
        let reduced = self.evaluate_parke_taylor_reduced(value)?;
        Ok(Complex64::new(-reduced.im, reduced.re))
    }
}

pub(super) fn canonical_spinor<F: SpinorField>(
    f: F,
    v: &[F::Scalar; 2],
    leg: usize,
) -> Result<[F::Scalar; 2], SpinorError> {
    Ok([
        f.canonicalize(&v[0])
            .ok_or(SpinorError::InvalidSpinor(leg))?,
        f.canonicalize(&v[1])
            .ok_or(SpinorError::InvalidSpinor(leg))?,
    ])
}

pub(super) fn wedge<F: SpinorField>(f: F, a: &[F::Scalar; 2], b: &[F::Scalar; 2]) -> F::Scalar {
    f.sub(&f.mul(&a[0], &b[1]), &f.mul(&a[1], &b[0]))
}

pub(super) fn outer<F: SpinorField>(
    f: F,
    a: &[F::Scalar; 2],
    b: &[F::Scalar; 2],
) -> Bispinor<F::Scalar> {
    std::array::from_fn(|r| std::array::from_fn(|c| f.mul(&a[r], &b[c])))
}

fn validate_domain<F: SpinorField>(field: F, legs: usize) -> Result<(), SpinorError> {
    if legs < 3 || field.is_zero(&field.integer(2)) {
        Err(SpinorError::UnsupportedKinematics)
    } else {
        Ok(())
    }
}

struct MomentumTwistor<S> {
    lambda: [S; 2],
    mu: [S; 2],
}

fn twistor_spinors<F: SpinorField>(
    f: F,
    data: &[MomentumTwistor<F::Scalar>],
) -> Result<Vec<SpinorPair<F::Scalar>>, SpinorError> {
    let n = data.len();
    let inverse_angles = (0..n)
        .map(|i| {
            f.div(
                &f.integer(1),
                &wedge(f, &data[i].lambda, &data[(i + 1) % n].lambda),
            )
            .ok_or(SpinorError::SingularTwistor(i))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok((0..n)
        .map(|i| {
            let prev = (i + n - 1) % n;
            let next = (i + 1) % n;
            let (a, b) = (&inverse_angles[prev], &inverse_angles[i]);
            let c = f.mul(
                &f.mul(a, b),
                &wedge(f, &data[prev].lambda, &data[next].lambda),
            );
            let lambda_tilde = std::array::from_fn(|j| {
                f.sub(
                    &f.add(&f.mul(a, &data[prev].mu[j]), &f.mul(b, &data[next].mu[j])),
                    &f.mul(&c, &data[i].mu[j]),
                )
            });
            SpinorPair::new(data[i].lambda.clone(), lambda_tilde)
        })
        .collect())
}

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut word = *state;
    word = (word ^ (word >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    word = (word ^ (word >> 27)).wrapping_mul(0x94d049bb133111eb);
    word ^ (word >> 31)
}
