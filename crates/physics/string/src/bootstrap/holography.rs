//! Fefferman–Graham coefficients and pure Einstein holographic anomalies.
//!
//! Convention: `ds² = dρ²/(4ρ²) + ρ⁻¹ g(ρ)` (unit AdS radius),
//! `g(ρ) = g₀ + ρ g₂ + ρ² (g₄ + h₄ log ρ) + ...`. Positive-curvature
//! round spheres have positive Ricci curvature.

use num_bigint::BigInt;
use num_rational::BigRational as Q;
use num_traits::{One, Signed, Zero};
use thiserror::Error;

/// Exact pointwise boundary data. Matrix indices are row-major and covariant.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BoundaryCurvature {
    dimension: usize,
    metric: Vec<Q>,
    inverse: Vec<Q>,
    ricci: Vec<Q>,
}

/// The locally fixed data at the critical order in boundary dimension four.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FourthOrderData {
    trace: Q,
    divergence: Vec<Q>,
    logarithmic: Vec<Q>,
    inverse: Vec<Q>,
    stress_shift: Vec<Q>,
    stress_trace: Q,
}

/// The coefficient of `π` in the pure Einstein four-dimensional charges.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EinsteinAnomaly {
    brown_henneaux: Q,
    four_dimensional_charge_over_pi: Q,
}

/// Malformed boundary tensors or an unsupported radial expansion.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum HolographyError {
    #[error("boundary dimension must be between two and 32")]
    Dimension,
    #[error(
        "boundary tensors must have the stated dimensions and symmetric covariant metric indices"
    )]
    TensorShape,
    #[error("the boundary metric is singular")]
    SingularMetric,
    #[error("in dimension two the rho coefficient has only a locally fixed trace")]
    CriticalSecondOrder,
    #[error("the critical fourth-order data requires boundary dimension four")]
    FourthOrderDimension,
    #[error("AdS radius and Newton constant must both be positive")]
    Couplings,
    #[error("normalizable stress data does not have the required trace and zero divergence")]
    StressConstraint,
}

impl BoundaryCurvature {
    /// Specify `g₀` and its covariant Ricci tensor. No signature is assumed.
    ///
    /// # Errors
    /// Returns errors for unsupported dimension, malformed matrices, and
    /// singular metrics.
    pub fn new(dimension: usize, metric: Vec<Q>, ricci: Vec<Q>) -> Result<Self, HolographyError> {
        if !(2..=32).contains(&dimension) {
            return Err(HolographyError::Dimension);
        }
        if !is_symmetric(dimension, &metric) || !is_symmetric(dimension, &ricci) {
            return Err(HolographyError::TensorShape);
        }
        let inverse = invert(dimension, &metric).ok_or(HolographyError::SingularMetric)?;
        Ok(Self {
            dimension,
            metric,
            inverse,
            ricci,
        })
    }

    /// `R = g₀^{ij} Ric_ij`.
    pub fn scalar_curvature(&self) -> Q {
        self.trace(&self.ricci)
    }

    /// `Ric^{ij} Ric_ij`, without assuming a definite signature.
    pub fn ricci_square(&self) -> Q {
        self.trace(&self.compose_covariant(&self.ricci, &self.ricci))
    }

    /// The trace of the `ρ` coefficient, fixed even in the critical dimension two.
    pub fn second_order_trace(&self) -> Q {
        -self.scalar_curvature() / q(2 * (self.dimension - 1))
    }

    /// Solve the order-zero tangential Einstein equation for `g₂ = -Schouten`.
    ///
    /// # Errors
    /// For dimension two the equation determines only [`Self::second_order_trace`].
    pub fn second_order(&self) -> Result<Vec<Q>, HolographyError> {
        if self.dimension == 2 {
            return Err(HolographyError::CriticalSecondOrder);
        }
        Ok(self.schouten_negated(&self.ricci))
    }

    /// Solve the Einstein equations for the locally determined `g₄` data.
    ///
    /// `ricci_gradient[a,i,j] = ∇_a Ric_ij` and
    /// `ricci_hessian[a,b,i,j] = ∇_a ∇_b Ric_ij`, each in row-major order.
    /// Only the two covariant Ricci indices are assumed symmetric. No commutation
    /// of the covariant derivative indices is used.
    ///
    /// # Errors
    /// Returns an error for dimensions other than four or malformed tensors.
    pub fn fourth_order(
        &self,
        ricci_gradient: &[Q],
        ricci_hessian: &[Q],
    ) -> Result<FourthOrderData, HolographyError> {
        let n = 4;
        if self.dimension != n {
            return Err(HolographyError::FourthOrderDimension);
        }
        let gradient = self.schouten_jet(ricci_gradient, n)?;
        let hessian = self.schouten_jet(ricci_hessian, n * n)?;
        let g2 = self.second_order()?;
        let t = self.trace(&g2);
        let square = self.compose_covariant(&g2, &g2);
        let s = self.trace(&square);
        let trace = &s / q(4);
        let stress_trace = (&s - &t * &t) / q(4);
        let ricci_variation = self.linearized_ricci(&hessian);
        let mut logarithmic = Vec::with_capacity(n * n);
        let mut stress_shift = Vec::with_capacity(n * n);
        for i in 0..n * n {
            logarithmic.push(
                (&ricci_variation[i] + q(2) * &square[i] - &s * &self.metric[i] / q(2)) / q(4),
            );
            stress_shift.push(
                -&stress_trace * &self.metric[i] / q(2) + &square[i] / q(2) - &t * &g2[i] / q(4),
            );
        }
        let divergence = self.shift_divergence(&g2, &t, &gradient);
        Ok(FourthOrderData {
            trace,
            divergence,
            logarithmic,
            stress_shift,
            stress_trace,
            inverse: self.inverse.clone(),
        })
    }

    fn schouten_negated(&self, ricci: &[Q]) -> Vec<Q> {
        let scalar = self.trace(ricci) / q(2 * (self.dimension - 1));
        ricci
            .iter()
            .zip(&self.metric)
            .map(|(r, g)| (g * &scalar - r) / q(self.dimension - 2))
            .collect()
    }

    fn schouten_jet(
        &self,
        ricci_jet: &[Q],
        matrices: usize,
    ) -> Result<Vec<Vec<Q>>, HolographyError> {
        let n = self.dimension;
        if ricci_jet.len() != matrices * n * n {
            return Err(HolographyError::TensorShape);
        }
        ricci_jet
            .chunks_exact(n * n)
            .map(|r| {
                is_symmetric(n, r)
                    .then(|| self.schouten_negated(r))
                    .ok_or(HolographyError::TensorShape)
            })
            .collect()
    }

    fn linearized_ricci(&self, hessian: &[Vec<Q>]) -> Vec<Q> {
        let n = self.dimension;
        let h = |a: usize, b: usize, i: usize, j: usize| &hessian[a * n + b][i * n + j];
        let mut output = vec![Q::zero(); n * n];
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    for l in 0..n {
                        output[i * n + j] += &self.inverse[k * n + l]
                            * (h(k, i, j, l) + h(k, j, i, l) - h(k, l, i, j) - h(j, i, k, l));
                    }
                }
                output[i * n + j] /= q(2);
            }
        }
        output
    }

    fn shift_divergence(&self, g2: &[Q], t: &Q, gradient: &[Vec<Q>]) -> Vec<Q> {
        let tc: Vec<_> = gradient.iter().map(|dg| self.trace(dg)).collect();
        let n = self.dimension;
        let mut divergence = vec![Q::zero(); n];
        for (a, dg) in gradient.iter().enumerate() {
            let left = self.compose_covariant(dg, g2);
            let right = self.compose_covariant(g2, dg);
            divergence[a] += (&tc[a] * t - self.trace(&left)) / q(4);
            for (j, out) in divergence.iter_mut().enumerate() {
                for i in 0..n {
                    let ij = i * n + j;
                    let derivative =
                        (&left[ij] + &right[ij]) / q(2) - (t * &dg[ij] + &tc[a] * &g2[ij]) / q(4);
                    *out += &self.inverse[a * n + i] * derivative;
                }
            }
        }
        divergence
    }

    fn trace(&self, a: &[Q]) -> Q {
        self.inverse.iter().zip(a).map(|(g, a)| g * a).sum()
    }

    fn compose_covariant(&self, a: &[Q], b: &[Q]) -> Vec<Q> {
        multiply(
            self.dimension,
            &multiply(self.dimension, a, &self.inverse),
            b,
        )
    }
}

impl FourthOrderData {
    /// Complete `g₄` from normalizable stress data `t` satisfying its constraints.
    /// `stress_gradient[a,i,j] = ∇_a t_ij` in row-major order.
    ///
    /// # Errors
    /// Returns errors for malformed stress data, an incorrect trace, or nonzero
    /// covariant divergence. Different admissible inputs differ by a TT mode.
    pub fn normalizable_coefficient(
        &self,
        stress: &[Q],
        stress_gradient: &[Q],
    ) -> Result<Vec<Q>, HolographyError> {
        let n = 4;
        if !is_symmetric(n, stress)
            || stress_gradient.len() != n * n * n
            || !stress_gradient
                .chunks_exact(n * n)
                .all(|d| is_symmetric(n, d))
        {
            return Err(HolographyError::TensorShape);
        }
        let trace: Q = self.inverse.iter().zip(stress).map(|(g, t)| g * t).sum();
        let divergence_free = (0..n).all(|j| {
            let divergence: Q = (0..n * n)
                .map(|ai| {
                    let (a, i) = (ai / n, ai % n);
                    &self.inverse[ai] * &stress_gradient[(a * n + i) * n + j]
                })
                .sum();
            divergence.is_zero()
        });
        if trace != self.stress_trace || !divergence_free {
            return Err(HolographyError::StressConstraint);
        }
        Ok(self
            .stress_shift
            .iter()
            .zip(stress)
            .map(|(shift, t)| shift + t)
            .collect())
    }

    /// Fixed trace `tr₀(g₄) = tr₀(g₂ g₀⁻¹ g₂)/4`.
    pub fn trace(&self) -> &Q {
        &self.trace
    }

    /// Fixed `∇ⁱ (g₄)_ij` in the boundary metric.
    pub fn divergence(&self) -> &[Q] {
        &self.divergence
    }

    /// Logarithmic obstruction `h₄` multiplying `ρ² log ρ`.
    pub fn logarithmic_obstruction(&self) -> &[Q] {
        &self.logarithmic
    }

    /// Local shift `K` such that `g₄ = K + t` with `div₀(t)=0` and
    /// `tr₀(t)` as given by [`Self::stress_trace`].
    pub fn stress_shift(&self) -> &[Q] {
        &self.stress_shift
    }

    /// The fixed trace of `t`; the difference of two admissible choices
    /// of `t` is an arbitrary transverse-traceless normalizable mode.
    pub fn stress_trace(&self) -> &Q {
        &self.stress_trace
    }
}

impl EinsteinAnomaly {
    /// Exact charges as rational multiples of `1` (2D) or `π` (4D).
    ///
    /// # Errors
    /// Both couplings must be strictly positive.
    pub fn new(ads_radius: &Q, newton: &Q) -> Result<Self, HolographyError> {
        if !ads_radius.is_positive() || !newton.is_positive() {
            return Err(HolographyError::Couplings);
        }
        Ok(Self {
            brown_henneaux: q(3) * ads_radius / (q(2) * newton),
            four_dimensional_charge_over_pi: ads_radius.pow(3) / (q(8) * newton),
        })
    }

    /// The 2D central charge `c = 3 ℓ / (2 G_N)`.
    pub fn brown_henneaux(&self) -> &Q {
        &self.brown_henneaux
    }

    /// Shared 4D central charge in units of `π`: `a/π = c/π = ℓ³ / (8 G_N)`.
    pub fn a_equals_c_over_pi(&self) -> &Q {
        &self.four_dimensional_charge_over_pi
    }

    /// `π ⟨Tⁱ_i⟩` in the 2D trace convention `⟨Tⁱ_i⟩ = c R / (24 π)`.
    pub fn two_dimensional_trace_times_pi(&self, scalar: &Q) -> Q {
        &self.brown_henneaux * scalar / q(24)
    }

    /// `π ⟨Tⁱ_i⟩` for the standard 4D Weyl anomaly, where pure Einstein
    /// gravity gives `⟨Tⁱ_i⟩ = (c W² − a E₄)/(16 π²)` and `a=c`.
    pub fn four_dimensional_trace_times_pi(&self, ricci_square: &Q, scalar: &Q) -> Q {
        &self.four_dimensional_charge_over_pi * (ricci_square / q(8) - scalar.pow(2) / q(24))
    }
}

fn is_symmetric(n: usize, a: &[Q]) -> bool {
    a.len() == n * n && (0..n).all(|i| (0..i).all(|j| a[i * n + j] == a[j * n + i]))
}

fn invert(n: usize, a: &[Q]) -> Option<Vec<Q>> {
    let mut left = a.to_vec();
    let mut right = vec![Q::zero(); n * n];
    for i in 0..n {
        right[i * n + i] = Q::one();
    }
    for i in 0..n {
        let pivot = (i..n).find(|&j| !left[j * n + i].is_zero())?;
        let scale = left[pivot * n + i].clone();
        for k in 0..n {
            left.swap(i * n + k, pivot * n + k);
            right.swap(i * n + k, pivot * n + k);
            left[i * n + k] /= &scale;
            right[i * n + k] /= &scale;
        }
        for j in (0..n).filter(|&j| i != j) {
            let factor = left[j * n + i].clone();
            for k in 0..n {
                let l = &factor * &left[i * n + k];
                let r = &factor * &right[i * n + k];
                left[j * n + k] -= l;
                right[j * n + k] -= r;
            }
        }
    }
    Some(right)
}

fn multiply(n: usize, a: &[Q], b: &[Q]) -> Vec<Q> {
    (0..n * n)
        .map(|l| (0..n).map(|k| &a[l / n * n + k] * &b[k * n + l % n]).sum())
        .collect()
}

fn q(value: impl Into<BigInt>) -> Q {
    Q::from_integer(value.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_sphere_satisfies_the_exact_radial_solution() {
        let sphere =
            BoundaryCurvature::new(4, diagonal(&[1, 1, 1, 1]), diagonal(&[3, 3, 3, 3])).unwrap();
        let g2 = sphere.second_order().unwrap();
        assert_eq!(
            g2,
            diagonal(&[1, 1, 1, 1])
                .into_iter()
                .map(|x| -x / q(2))
                .collect::<Vec<_>>()
        );
        // The exact filling has g(rho) = (1 - rho/4)^2 g0.
        let g4 = parallel_ricci_data(&sphere);
        assert_eq!(*g4.trace(), q(1) / q(4));
        assert_eq!(
            g4.divergence(),
            &std::array::from_fn::<_, 4, _>(|_| Q::zero())
        );
        assert!(g4.logarithmic_obstruction().iter().all(Zero::is_zero));
        assert_eq!(*g4.stress_trace(), -q(3) / q(4));
        let t: Vec<_> = sphere.metric.iter().map(|g| -q(3) * g / q(16)).collect();
        let recovered = g4
            .normalizable_coefficient(&t, &vec![Q::zero(); 64])
            .unwrap();
        assert_eq!(
            recovered,
            sphere.metric.iter().map(|g| g / q(16)).collect::<Vec<_>>()
        );
        let mut with_tt = t.clone();
        with_tt[0] += q(1);
        with_tt[5] -= q(1);
        assert_ne!(
            g4.normalizable_coefficient(&with_tt, &vec![Q::zero(); 64])
                .unwrap(),
            recovered
        );
        with_tt[0] += q(1);
        assert_eq!(
            g4.normalizable_coefficient(&with_tt, &vec![Q::zero(); 64]),
            Err(HolographyError::StressConstraint)
        );
    }

    #[test]
    fn unequal_product_spheres_have_nonzero_log_obstruction() {
        let product =
            BoundaryCurvature::new(4, diagonal(&[1, 1, 1, 1]), diagonal(&[2, 2, 1, 1])).unwrap();
        let data = parallel_ricci_data(&product);
        assert_eq!(*data.trace(), q(1) / q(8));
        assert_eq!(
            data.logarithmic_obstruction(),
            diagonal(&[1, 1, -1, -1])
                .into_iter()
                .map(|x| x / q(16))
                .collect::<Vec<_>>()
        );
        assert!(data.divergence().iter().all(Zero::is_zero));
    }

    #[test]
    fn standard_anomaly_normalization_on_sphere_and_product_spheres() {
        let anomaly = EinsteinAnomaly::new(&q(1), &q(1)).unwrap();
        assert_eq!(*anomaly.brown_henneaux(), q(3) / q(2));
        assert_eq!(*anomaly.a_equals_c_over_pi(), q(1) / q(8));
        let sphere2 = BoundaryCurvature::new(2, diagonal(&[1, 1]), diagonal(&[1, 1])).unwrap();
        assert_eq!(sphere2.second_order_trace(), -q(1));
        assert_eq!(
            sphere2.second_order(),
            Err(HolographyError::CriticalSecondOrder)
        );
        assert_eq!(
            anomaly.two_dimensional_trace_times_pi(&sphere2.scalar_curvature()),
            q(1) / q(8)
        );
        for (ricci, riemann_square, known) in [
            ([3, 3, 3, 3], q(24), -q(3) / q(16)),
            ([1, 1, 1, 1], q(8), -q(1) / q(48)),
        ] {
            let boundary =
                BoundaryCurvature::new(4, diagonal(&[1, 1, 1, 1]), diagonal(&ricci)).unwrap();
            let r = boundary.scalar_curvature();
            let ric2 = boundary.ricci_square();
            let w2 = &riemann_square - q(2) * &ric2 + r.pow(2) / q(3);
            let e4 = &riemann_square - q(4) * &ric2 + r.pow(2);
            let trace = anomaly.four_dimensional_trace_times_pi(&ric2, &r);
            assert_eq!(trace, known);
            assert_eq!(trace, anomaly.a_equals_c_over_pi() * (w2 - e4) / q(16));
            assert_eq!(trace, parallel_ricci_data(&boundary).stress_trace() / q(4));
        }
    }

    #[test]
    fn conformally_flat_curvature_jets_fix_divergence_without_obstruction() {
        // g0 = exp(2 sigma) delta, with sigma(x) = a x0²/2 + b x0³/6 + c x0⁴/24.
        let (a, b, c) = (2_i32, 3_i32, 5_i32);
        let curvature =
            BoundaryCurvature::new(4, diagonal(&[1, 1, 1, 1]), diagonal(&[-3 * a, -a, -a, -a]))
                .unwrap();
        let mut gradient = vec![Q::zero(); 64];
        gradient[..16].clone_from_slice(&diagonal(&[-3 * b, -b, -b, -b]));
        let mut hessian = vec![Q::zero(); 256];
        hessian[..16].clone_from_slice(&diagonal(&[
            -3 * c + 6 * a * a,
            -c - 2 * a * a,
            -c - 2 * a * a,
            -c - 2 * a * a,
        ]));
        for k in 1..4 {
            hessian[k * 16 + k] = q(-2 * a * a);
            hessian[k * 16 + 4 * k] = q(-2 * a * a);
        }
        let data = curvature.fourth_order(&gradient, &hessian).unwrap();
        assert!(data.logarithmic_obstruction().iter().all(Zero::is_zero));
        assert_eq!(data.divergence(), [q(a * b) / q(2), q(0), q(0), q(0)]);
        assert_eq!(
            data.stress_shift(),
            diagonal(&[a * a, 0, 0, 0])
                .into_iter()
                .map(|x| x / q(4))
                .collect::<Vec<_>>()
        );
    }

    fn parallel_ricci_data(curvature: &BoundaryCurvature) -> FourthOrderData {
        curvature
            .fourth_order(&vec![Q::zero(); 64], &vec![Q::zero(); 256])
            .unwrap()
    }

    fn diagonal(values: &[i32]) -> Vec<Q> {
        let n = values.len();
        let mut matrix = vec![Q::zero(); n * n];
        for (i, &v) in values.iter().enumerate() {
            matrix[i * n + i] = q(v);
        }
        matrix
    }
}
