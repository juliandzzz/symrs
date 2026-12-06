use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_core::Expr;

use super::{
    Matrix4, Momentum, PerturbationError, hat_momentum, inverse_denominator, matrix4,
    positive_real, reject_rational, square,
};

/// Largest Taylor order accepted by [`GaugeAction::axis_kernel_taylor`].
pub const MAX_AXIS_TAYLOR_ORDER: usize = 64;

/// A normalized isotropic SU(N) gauge loop action.
///
/// The weight is beta * sum_C c_C (1 - Re Tr U_C / N), beta = 2N/g^2,
/// counting each translated and rotated unoriented loop once. Coefficient order is
/// plaquette, 1×2 rectangle, twisted parallelogram, bent two-plaquette chair.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GaugeAction {
    coefficients: [BigRational; 4],
}

impl GaugeAction {
    /// Wilson plaquette action with coefficients (1, 0, 0, 0).
    pub fn wilson() -> Self {
        Self::planar(BigRational::zero())
    }

    /// Tree-level on-shell Symanzik action with coefficients (5/3, -1/12, 0, 0).
    pub fn tree_symanzik() -> Self {
        Self::planar(BigRational::new((-1).into(), 12.into()))
    }

    /// Iwasaki action using the conventional quoted rectangle coefficient -0.331 exactly.
    pub fn iwasaki() -> Self {
        Self::planar(BigRational::new((-331).into(), 1000.into()))
    }

    /// DBW2 action using the conventional quoted rectangle coefficient -1.4088 exactly.
    /// Normalization fixes the corresponding plaquette coefficient to 12.2704.
    pub fn dbw2() -> Self {
        Self::planar(BigRational::new((-1761).into(), 1250.into()))
    }

    /// Accepts only exactly normalized coefficients, c0 + 8 c1 + 8 c2 + 16 c3 = 1.
    /// Normalization fixes the continuum kinetic term, not stability at arbitrary momentum.
    pub fn custom(
        c0: BigRational,
        c1: BigRational,
        c2: BigRational,
        c3: BigRational,
    ) -> Result<Self, PerturbationError> {
        let coefficients = [c0, c1, c2, c3].map(normalize_coefficient);
        let [Some(c0), Some(c1), Some(c2), Some(c3)] = coefficients else {
            return Err(PerturbationError::GaugeNormalization);
        };
        let normalized =
            &c0 + &c1 * BigInt::from(8) + &c2 * BigInt::from(8) + &c3 * BigInt::from(16);
        if !normalized.is_one() {
            return Err(PerturbationError::GaugeNormalization);
        }
        Ok(Self {
            coefficients: [c0, c1, c2, c3],
        })
    }

    /// Coefficients in plaquette, rectangle, parallelogram, chair order.
    pub fn coefficients(&self) -> &[BigRational; 4] {
        &self.coefficients
    }

    /// Color-stripped quadratic kernel in a midpoint covariant gauge, with
    /// gauge fixing hat(p)_mu hat(p)_nu / xi. Requires real xi > 0.
    pub fn kernel(
        &self,
        momentum: &Momentum,
        gauge_parameter: &Expr,
    ) -> Result<Matrix4, PerturbationError> {
        check_gauge_parameter(gauge_parameter)?;
        if gauge_parameter.is_zero() {
            return Err(PerturbationError::LandauKernel);
        }
        let gauge_fixing = gauge_parameter.pow_i64(-1)?;
        let hat = hat_momentum(momentum);
        Ok(self.quadratic_kernel(&hat, &gauge_fixing))
    }

    /// Color-stripped free propagator, including the xi = 0 Landau limit.
    /// Real xi must be nonnegative; zero modes of the transverse kernel are excluded.
    pub fn propagator(
        &self,
        momentum: &Momentum,
        gauge_parameter: &Expr,
    ) -> Result<Matrix4, PerturbationError> {
        check_gauge_parameter(gauge_parameter)?;
        let hat = hat_momentum(momentum);
        let hat_squared: Expr = hat.iter().map(square).sum();
        let inverse_hat_squared = inverse_denominator(&hat_squared)?;
        let longitudinal = (gauge_parameter - 1) * square(&inverse_hat_squared);
        let feynman = if self.coefficients[1..].iter().all(Zero::is_zero) {
            matrix4(|mu, nu| {
                if mu == nu {
                    inverse_hat_squared.clone()
                } else {
                    Expr::integer(0)
                }
            })
        } else {
            inverse_symmetric4(&self.quadratic_kernel(&hat, &Expr::integer(1)))?
        };
        Ok(matrix4(|mu, nu| {
            &feynman[mu][nu] + &longitudinal * &hat[mu] * &hat[nu]
        }))
    }

    /// Taylor polynomial through `order` for the one-axis physical transverse kernel.
    /// With h = 2 sin(a p / 2), it expands (h² - c1 h⁴)/a² at p = 0.
    /// Nonplanar contributions to the normalized quadratic kernel cancel on this axis.
    /// For tree-level Symanzik the a²p⁴ term vanishes. This is not a general
    /// off-axis Symanzik effective-action expansion.
    pub fn axis_kernel_taylor(
        &self,
        momentum: &Expr,
        order: usize,
        spacing: &Expr,
    ) -> Result<Expr, PerturbationError> {
        if order > MAX_AXIS_TAYLOR_ORDER {
            return Err(PerturbationError::Parameter {
                name: "Taylor order",
                range: "at most 64",
            });
        }
        let spacing = positive_real(spacing, "lattice spacing")?;
        let c1 = &self.coefficients[1];
        let mut factorial = BigInt::one();
        let mut terms = Vec::with_capacity(order / 2);
        for degree in (2..=order).step_by(2) {
            factorial *= BigInt::from((degree - 1) * degree);
            let shifted = (BigInt::one() << (degree + 1)) - BigInt::from(8);
            let coefficient = (BigRational::from_integer(2.into()) + c1 * shifted) / &factorial;
            let coefficient = if degree.is_multiple_of(4) {
                -coefficient
            } else {
                coefficient
            };
            let power = Expr::pow(momentum.clone(), degree).expect("Taylor degree is positive");
            let spacing_power = if degree == 2 {
                Expr::integer(1)
            } else {
                Expr::pow(spacing.clone(), degree - 2).expect("spacing power is positive")
            };
            terms.push(Expr::from_normalized_rational(coefficient) * power * spacing_power);
        }
        Ok(Expr::add(terms).with_conditions(spacing.domain_conditions().iter().cloned()))
    }

    fn planar(rectangle: BigRational) -> Self {
        let plaquette = BigRational::one() - &rectangle * BigInt::from(8);
        Self {
            coefficients: [
                plaquette,
                rectangle,
                BigRational::zero(),
                BigRational::zero(),
            ],
        }
    }

    fn quadratic_kernel(&self, hat: &Momentum, gauge_fixing: &Expr) -> Matrix4 {
        let squares = hat.each_ref().map(square);
        let hat_squared: Expr = squares.iter().sum();
        let [_, rectangle, parallelogram, chair] = &self.coefficients;
        let nonplanar = chair + parallelogram;
        let planar = Expr::from_normalized_rational(rectangle - &nonplanar);
        let common = 1 - Expr::from_normalized_rational(nonplanar) * hat_squared;
        let q = |mu: usize, nu: usize| &common - &planar * (&squares[mu] + &squares[nu]);
        matrix4(|mu, nu| {
            if mu == nu {
                let transverse: Expr = (0..4)
                    .filter(|&rho| rho != mu)
                    .map(|rho| &squares[rho] * q(mu, rho))
                    .sum();
                transverse + gauge_fixing * &squares[mu]
            } else {
                (gauge_fixing - q(mu, nu)) * &hat[mu] * &hat[nu]
            }
        })
    }
}

fn normalize_coefficient(value: BigRational) -> Option<BigRational> {
    let (numerator, denominator) = value.into_raw();
    (!denominator.is_zero()).then(|| BigRational::new(numerator, denominator))
}

fn check_gauge_parameter(value: &Expr) -> Result<(), PerturbationError> {
    reject_rational(value, Signed::is_negative, "gauge parameter", "nonnegative")
}

// The generic exact matrix inverse accepts rational functions, but the entries here
// contain trigonometric atoms. The fixed-size adjugate only divides by the full determinant.
fn inverse_symmetric4(kernel: &Matrix4) -> Result<Matrix4, PerturbationError> {
    let cofactor = |row: usize, col: usize| {
        let omitted = [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]];
        let [a, b, c] = omitted[row];
        let [x, y, z] = omitted[col];
        let minor = &kernel[a][x] * (&kernel[b][y] * &kernel[c][z] - &kernel[b][z] * &kernel[c][y])
            + &kernel[a][y] * (&kernel[b][z] * &kernel[c][x] - &kernel[b][x] * &kernel[c][z])
            + &kernel[a][z] * (&kernel[b][x] * &kernel[c][y] - &kernel[b][y] * &kernel[c][x]);
        if (row + col).is_multiple_of(2) {
            minor
        } else {
            -minor
        }
    };
    let cofactors: Matrix4 =
        std::array::from_fn(|row| std::array::from_fn(|col| cofactor(row.min(col), row.max(col))));
    let determinant: Expr = (0..4).map(|col| &kernel[0][col] * &cofactors[0][col]).sum();
    let inverse_determinant = inverse_denominator(&determinant)?;
    Ok(cofactors.map(|row| row.map(|value| &inverse_determinant * value)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs::pi;

    #[test]
    fn presets_exactly_normalize_continuum_action() {
        let q = |n: i64, d: i64| BigRational::new(n.into(), d.into());
        for (action, c0, c1) in [
            (GaugeAction::wilson(), q(1, 1), q(0, 1)),
            (GaugeAction::tree_symanzik(), q(5, 3), q(-1, 12)),
            (GaugeAction::iwasaki(), q(456, 125), q(-331, 1000)),
            (GaugeAction::dbw2(), q(7669, 625), q(-1761, 1250)),
        ] {
            assert_eq!(
                action.coefficients(),
                &[c0.clone(), c1.clone(), q(0, 1), q(0, 1)]
            );
            assert_eq!(
                GaugeAction::custom(c0, c1, q(0, 1), q(0, 1)).unwrap(),
                action
            );
        }
        assert!(GaugeAction::custom(q(1, 1), q(-1, 12), q(0, 1), q(0, 1)).is_err());
    }

    #[test]
    fn nonplanar_weights_and_axis_cancellation() {
        let q = |n: i64, d: i64| BigRational::new(n.into(), d.into());
        let custom = GaugeAction::custom(q(0, 1), q(0, 1), q(1, 16), q(1, 32)).unwrap();
        assert_eq!(
            custom.coefficients(),
            &[q(0, 1), q(0, 1), q(1, 16), q(1, 32)]
        );
        assert!(GaugeAction::custom(q(0, 1), q(0, 1), q(1, 32), q(1, 16)).is_err());
        let zero = Expr::integer(0);
        let one = Expr::integer(1);
        let k = [pi(), pi(), zero.clone(), zero.clone()];
        assert_eq!(custom.kernel(&k, &one).unwrap()[2][2], Expr::integer(5));
        let k = [pi(), zero.clone(), zero.clone(), zero];
        assert_eq!(
            custom.kernel(&k, &one).unwrap(),
            GaugeAction::wilson().kernel(&k, &one).unwrap()
        );
        assert_eq!(
            custom.axis_kernel_taylor(&one, 8, &one).unwrap(),
            GaugeAction::wilson()
                .axis_kernel_taylor(&one, 8, &one)
                .unwrap()
        );
    }

    #[test]
    fn tree_symanzik_cancels_the_axis_spacing_squared_error() {
        let p = Expr::symbol("p");
        let a = Expr::integer(2);
        let p2 = square(&p);
        let wilson = GaugeAction::wilson();
        let improved = GaugeAction::tree_symanzik();
        assert_eq!(
            wilson.axis_kernel_taylor(&p, 4, &a).unwrap(),
            &p2 - Expr::rational(1, 3).unwrap() * p.pow_i64(4).unwrap()
        );
        assert_eq!(
            improved.axis_kernel_taylor(&p, 6, &a).unwrap(),
            p2 - Expr::rational(8, 45).unwrap() * p.pow_i64(6).unwrap()
        );
        assert_eq!(
            improved
                .axis_kernel_taylor(&Expr::integer(1), 8, &a)
                .unwrap(),
            Expr::rational(279, 315).unwrap()
        );
    }

    #[test]
    fn improved_kernel_inverse_and_landau_projector() {
        let p = [pi(), pi(), Expr::integer(0), Expr::integer(0)];
        let action = GaugeAction::tree_symanzik();
        let kernel = action.kernel(&p, &Expr::integer(1)).unwrap();
        let inverse = action.propagator(&p, &Expr::integer(1)).unwrap();
        assert_eq!(kernel[0][0], Expr::rational(32, 3).unwrap());
        assert_eq!(kernel[0][1], Expr::rational(-8, 3).unwrap());
        for (row, entries) in kernel.iter().enumerate() {
            for (col, _) in inverse[0].iter().enumerate() {
                let value: Expr = entries
                    .iter()
                    .zip(&inverse)
                    .map(|(entry, inverse_row)| entry * &inverse_row[col])
                    .sum();
                assert_eq!(value, Expr::integer(u8::from(row == col)));
            }
        }
        let landau = action.propagator(&p, &Expr::integer(0)).unwrap();
        for row in landau {
            let longitudinal: Expr = row
                .iter()
                .zip(hat_momentum(&p))
                .map(|(entry, h)| entry * h)
                .sum();
            assert!(longitudinal.is_zero());
        }
        assert!(matches!(
            action.kernel(&p, &Expr::integer(0)),
            Err(PerturbationError::LandauKernel)
        ));
        assert!(matches!(
            action.propagator(&p.map(|_| Expr::integer(0)), &Expr::integer(1)),
            Err(PerturbationError::SingularKernel)
        ));
    }
}
