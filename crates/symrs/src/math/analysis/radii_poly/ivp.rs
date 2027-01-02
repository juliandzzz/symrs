//! Chebyshev coefficient-space certification for scalar polynomial IVPs.

use std::ops::RangeInclusive;

use num_rational::BigRational;
use num_traits::{One, Signed, pow};
use symrs_algebra::ball::{Error, RealBall, Result};
use symrs_algebra::{BinaryPrecision, UniPolynomial};

use super::{
    ChebyshevPolynomial, RadiiPolynomialBounds, RadiiPolynomialCertificate, WeightedL1Space,
    validate_radius,
};

/// An analytic solution of a scalar IVP with a certified weighted Chebyshev error.
///
/// The solution is unique as a real classical solution on the certified time
/// interval by local uniqueness for polynomial fields. In normalized time its
/// coefficient sequence differs from the candidate by at most `proof.radius()`
/// in `ℓ¹_ν`. The series is holomorphic inside the Bernstein ellipse of
/// parameter `ν` (foci `-1` and `1`) and continuous on its closure, where
/// the proof radius also bounds its uniform complex error.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ChebyshevIvpCertificate {
    candidate: ChebyshevPolynomial,
    time_span: RangeInclusive<BigRational>,
    weight: WeightedL1Space,
    proof: RadiiPolynomialCertificate,
}

impl ChebyshevIvpCertificate {
    /// Candidate in normalized time `x = 2(t - t0)/(t1 - t0) - 1`.
    pub fn candidate(&self) -> &ChebyshevPolynomial {
        &self.candidate
    }

    /// Certified physical time interval `[t0, t1]`.
    pub fn time_span(&self) -> &RangeInclusive<BigRational> {
        &self.time_span
    }

    /// Weighted space of the certified coefficient error.
    pub fn space(&self) -> &WeightedL1Space {
        &self.weight
    }

    /// Exact radius, displacement bound and contraction bound of the proof.
    pub fn proof(&self) -> &RadiiPolynomialCertificate {
        &self.proof
    }

    /// Encloses the solution at a rational time in the certified interval.
    ///
    /// The endpoints are exact. Returns [`Error::Domain`] outside the interval.
    pub fn evaluate(&self, time: &BigRational, precision: BinaryPrecision) -> Result<RealBall> {
        if !self.time_span.contains(time) {
            return Err(Error::Domain("time outside the certified IVP interval"));
        }
        let offset = time - self.time_span.start();
        let x = (&offset + &offset) / (self.time_span.end() - self.time_span.start())
            - BigRational::one();
        RealBall::from_midpoint_radius(
            self.candidate.evaluate(&x),
            self.proof.radius().clone(),
            precision,
        )
    }

    /// Upper bound for the sum of absolute solution coefficients at modes `k >= first_mode`.
    ///
    /// Once the candidate has no modes this high, the bound is `r / ν^first_mode`.
    pub fn tail_upper_from(&self, first_mode: usize) -> BigRational {
        let candidate_tail: BigRational = self
            .candidate
            .coefficients()
            .iter()
            .skip(first_mode)
            .map(Signed::abs)
            .sum();
        candidate_tail + self.proof.radius() / pow(self.weight.nu().upper(), first_mode)
    }
}

/// Certifies `dy/dt = sum_j rhs[j](t) y^j`, with `y(t0) = initial`, on `[t0, t1]`.
///
/// Each `rhs[j]` is an exact rational polynomial of the physical time `t`.
/// The candidate is in the first-kind Chebyshev basis of the normalized time
/// `x = 2(t - t0)/(t1 - t0) - 1`. Requires `t0 < t1`, `ν > 1` and `radius > 0`.
///
/// The displacement is the full weighted Chebyshev norm of the Picard residual
/// `initial + h J(F(t0 + h (x + 1), candidate(x))) - candidate(x)`, where
/// `h = (t1 - t0)/2` and `J` integrates from `-1`. The derivative bound includes
/// arbitrary perturbations in `ℓ¹_ν`, not just polynomials of the candidate degree.
/// The bounded integration operator agrees with ordinary integration on
/// the real interval by uniform convergence, so the exact fixed point
/// solves the original IVP.
/// Returns [`Error::NoCertificate`] if the computed bounds fail to certify the
/// candidate (a conservative check, not a proof of nonexistence).
pub fn certify_polynomial_ivp(
    rhs: &[UniPolynomial],
    initial: &BigRational,
    time_span: &RangeInclusive<BigRational>,
    candidate: &ChebyshevPolynomial,
    weight: &WeightedL1Space,
    radius: &BigRational,
) -> Result<ChebyshevIvpCertificate> {
    if time_span.start() >= time_span.end() {
        return Err(Error::Domain(
            "IVP time interval must be strictly increasing",
        ));
    }
    if weight.nu().upper().is_one() {
        return Err(Error::Domain(
            "analytic IVP certification requires Chebyshev weight greater than one",
        ));
    }
    validate_radius(radius)?;
    let half_span = (time_span.end() - time_span.start()) / BigRational::from_integer(2.into());
    let midpoint = time_span.start() + &half_span;
    let time = ChebyshevPolynomial::from_coefficients(vec![midpoint, half_span.clone()]);
    let normalized_rhs: Vec<_> = rhs
        .iter()
        .map(|coefficient| time.compose_monomial(coefficient))
        .collect();
    let displacement_upper =
        residual(&normalized_rhs, initial, candidate, &half_span).weighted_norm(weight);
    let derivative_upper = derivative_majorant(&normalized_rhs, candidate, weight, &half_span);
    let proof = RadiiPolynomialBounds::from_exact(
        &displacement_upper,
        derivative_upper.coefficients(),
        weight.nu().precision(),
    )
    .certify(radius)?;
    Ok(ChebyshevIvpCertificate {
        candidate: candidate.clone(),
        time_span: time_span.clone(),
        weight: weight.clone(),
        proof,
    })
}

fn residual(
    rhs: &[ChebyshevPolynomial],
    initial: &BigRational,
    candidate: &ChebyshevPolynomial,
    half_span: &BigRational,
) -> ChebyshevPolynomial {
    let composed = rhs
        .iter()
        .rev()
        .fold(ChebyshevPolynomial::default(), |acc, coefficient| {
            acc.mul(candidate).add(coefficient)
        });
    let initial = ChebyshevPolynomial::from_coefficients(vec![initial.clone()]);
    initial
        .add(&composed.integrate_from_left().scale(half_span))
        .add(&candidate.scale(&-BigRational::one()))
}

fn derivative_majorant(
    rhs: &[ChebyshevPolynomial],
    candidate: &ChebyshevPolynomial,
    weight: &WeightedL1Space,
    half_span: &BigRational,
) -> UniPolynomial {
    // The J column norms divided by ν^k are 1+ν (k=0), (ν+ν^-1)/4 (k=1),
    // and ν/(2(k+1)) + ν^-1/(2(k-1)) + ν^-k/(k²-1) (k>=2).
    // All are <= 1+ν. Boundedness extends J from polynomials to ℓ¹_ν.
    let integration_upper = half_span * (weight.nu().upper() + BigRational::one());
    let derivative_norm = UniPolynomial::from_coefficients(rhs.iter().enumerate().skip(1).map(
        |(degree, coefficient)| {
            coefficient.weighted_norm(weight) * BigRational::from_integer(degree.into())
        },
    ));
    // ||u|| <= ||candidate|| + r, and ||D F(u) v|| <= ||F_y(u)|| ||v||.
    compose_affine(
        &derivative_norm,
        &candidate.weighted_norm(weight),
        &BigRational::one(),
    )
    .scale(&integration_upper)
}

fn compose_affine(
    polynomial: &UniPolynomial,
    shift: &BigRational,
    scale: &BigRational,
) -> UniPolynomial {
    let affine = UniPolynomial::from_coefficients([shift.clone(), scale.clone()]);
    polynomial
        .coefficients()
        .iter()
        .rev()
        .fold(UniPolynomial::zero(), |acc, coefficient| {
            acc * &affine + UniPolynomial::constant(coefficient.clone())
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_traits::Zero;

    #[test]
    fn nonlinear_ivp_encloses_reciprocal_and_bounds_infinite_tail() {
        let span = q(0, 1)..=q(1, 8);
        let rhs = [
            UniPolynomial::zero(),
            UniPolynomial::zero(),
            UniPolynomial::one(),
        ];
        let truncated_geometric = UniPolynomial::from_coefficients(vec![q(1, 1); 5]);
        let time = ChebyshevPolynomial::from_coefficients(vec![q(1, 16), q(1, 16)]);
        let candidate = time.compose_monomial(&truncated_geometric);
        let weight = weighted(q(3, 2));
        let certificate =
            certify_polynomial_ivp(&rhs, &q(1, 1), &span, &candidate, &weight, &q(1, 1_000))
                .unwrap();
        assert!(certificate.proof().displacement_upper().is_positive());
        assert_eq!(certificate.tail_upper_from(5), q(1, 1_000) / q(3, 2).pow(5));
        let precision = BinaryPrecision::new(64).unwrap();
        for t in [q(0, 1), q(1, 32), q(1, 16), q(1, 8)] {
            let expected = q(1, 1) / (q(1, 1) - &t);
            assert!(
                certificate
                    .evaluate(&t, precision)
                    .unwrap()
                    .contains(&expected)
            );
        }
        assert!(matches!(
            certificate.evaluate(&q(1, 7), precision),
            Err(Error::Domain(_))
        ));
        assert_eq!(
            certify_polynomial_ivp(
                &rhs,
                &q(1, 1),
                &span,
                &candidate,
                &weight,
                &q(1, 1_000_000_000)
            ),
            Err(Error::NoCertificate)
        );
    }

    #[test]
    fn time_dependent_ivp_rejects_residual_hidden_above_the_candidate_degree() {
        let span = q(0, 1)..=q(1, 4);
        let initial = q(1, 1);
        let rhs = [UniPolynomial::from_coefficients([q(-1, 1), q(8, 1)])];
        let weight = weighted(q(2, 1));
        let exact = ChebyshevPolynomial::from_coefficients(vec![q(31, 32), q(0, 1), q(1, 32)]);
        let projected = ChebyshevPolynomial::from_coefficients(vec![q(31, 32)]);
        let radius = q(1, 100);
        assert_eq!(
            certify_polynomial_ivp(&rhs, &initial, &span, &projected, &weight, &radius),
            Err(Error::NoCertificate)
        );
        let certificate =
            certify_polynomial_ivp(&rhs, &initial, &span, &exact, &weight, &radius).unwrap();
        assert!(certificate.proof().displacement_upper().is_zero());
        assert!(certificate.proof().contraction_upper().is_zero());
        let t = q(3, 16);
        let expected = q(1, 1) + q(4, 1) * &t * &t - &t;
        assert_eq!(
            certificate
                .evaluate(&t, BinaryPrecision::new(64).unwrap())
                .unwrap()
                .midpoint(),
            &expected
        );
    }

    #[test]
    fn mixed_time_and_state_powers_on_a_shifted_time_interval() {
        // y = 1+t solves y' = 1 + t (y - (1+t))².
        let span = q(1, 1)..=q(17, 16);
        let initial = q(2, 1);
        let rhs = [
            UniPolynomial::from_coefficients([q(1, 1), q(1, 1), q(2, 1), q(1, 1)]),
            UniPolynomial::from_coefficients([q(0, 1), q(-2, 1), q(-2, 1)]),
            UniPolynomial::monomial(1, q(1, 1)),
        ];
        let candidate = ChebyshevPolynomial::from_coefficients(vec![q(65, 32), q(1, 32)]);
        let weight = weighted(q(3, 2));
        let certificate =
            certify_polynomial_ivp(&rhs, &initial, &span, &candidate, &weight, &q(1, 20)).unwrap();
        assert!(certificate.proof().displacement_upper().is_zero());
        // The large proof ball has zero center residual but fails contraction.
        assert_eq!(
            certify_polynomial_ivp(&rhs, &initial, &span, &candidate, &weight, &q(100, 1)),
            Err(Error::NoCertificate),
        );
        let t = q(33, 32);
        assert_eq!(
            certificate
                .evaluate(&t, BinaryPrecision::new(64).unwrap())
                .unwrap()
                .midpoint(),
            &(q(1, 1) + &t)
        );
    }

    fn weighted(nu: BigRational) -> WeightedL1Space {
        WeightedL1Space::new(RealBall::from_rational(
            &nu,
            BinaryPrecision::new(64).unwrap(),
        ))
        .unwrap()
    }

    fn q(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(numerator.into(), denominator.into())
    }
}
