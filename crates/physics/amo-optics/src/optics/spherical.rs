//! Exact scalar and vector spherical harmonics in the Condon–Shortley convention.

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs::{cos, pi, sin};
use symrs_core::{ExactConstant, Expr, ExprError};
use thiserror::Error;

/// A normalized scalar harmonic with degree `l` and signed azimuthal order `m`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SphericalHarmonic {
    degree: u32,
    order: i32,
}

/// The unnormalized vector families built from a normalized scalar `Y`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VectorFamily {
    /// `R = r̂ Y`.
    Radial,
    /// `S = ∇Ω Y`, the surface gradient on the unit sphere.
    Poloidal,
    /// `T = r̂ × ∇Ω Y`.
    Toroidal,
}

/// Invalid harmonic labels or undefined symbolic expressions.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum SphericalError {
    /// The exact Rodrigues expansion is bounded to keep coefficients manageable.
    #[error("spherical harmonic degree {0} exceeds 256")]
    DegreeLimit(u32),
    /// A harmonic requires `|m| ≤ l`.
    #[error("spherical harmonic order {order} is out of range for degree {degree}")]
    InvalidOrder { degree: u32, order: i32 },
    /// All angular or radial expressions must be defined.
    #[error(transparent)]
    Expression(#[from] ExprError),
}

impl SphericalHarmonic {
    /// Constructs a harmonic with `0 ≤ l ≤ 256` and `−l ≤ m ≤ l`.
    pub const fn new(degree: u32, order: i32) -> Result<Self, SphericalError> {
        if degree > 256 {
            return Err(SphericalError::DegreeLimit(degree));
        }
        if order.unsigned_abs() > degree {
            return Err(SphericalError::InvalidOrder { degree, order });
        }
        Ok(Self { degree, order })
    }

    /// Returns `(l, m)`.
    pub const fn quantum_numbers(self) -> (u32, i32) {
        (self.degree, self.order)
    }

    /// The eigenvalue `l(l+1)` of the negative spherical Laplacian.
    pub const fn angular_eigenvalue(self) -> u32 {
        self.degree * (self.degree + 1)
    }

    /// Evaluates `Y_lm(θ, φ)` symbolically, with colatitude `θ` and azimuth `φ`.
    pub fn scalar(self, theta: &Expr, phi: &Expr) -> Result<Expr, SphericalError> {
        let p = self.order.unsigned_abs();
        Ok(Expr::mul([
            self.angular_prefactor(phi)?,
            nonnegative_power(&sin(theta), p)?,
            legendre_derivative(self.degree, p, &cos(theta))?,
        ]))
    }

    /// Evaluates the components in the local orthonormal frame `(r̂, θ̂, φ̂)`.
    /// At the poles the tangential frame is understood as a limit at fixed azimuth.
    pub fn vector(
        self,
        family: VectorFamily,
        theta: &Expr,
        phi: &Expr,
    ) -> Result<[Expr; 3], SphericalError> {
        if family == VectorFamily::Radial {
            return Ok([self.scalar(theta, phi)?, Expr::integer(0), Expr::integer(0)]);
        }
        let [polar, azimuthal] = self.surface_gradient(theta, phi)?;
        Ok(match family {
            VectorFamily::Toroidal => [Expr::integer(0), negate(azimuthal), polar],
            _ => [Expr::integer(0), polar, azimuthal],
        })
    }

    /// Exact `∫ conj(V_lm) · W_l′m′ dΩ`. The diagonal Gram entries are
    /// `1`, `l(l+1)`, and `l(l+1)` for `R`, `S`, and `T`, respectively.
    pub fn inner_product(self, left: VectorFamily, other: Self, right: VectorFamily) -> u32 {
        if self != other || left != right {
            0
        } else if left == VectorFamily::Radial {
            1
        } else {
            self.angular_eigenvalue()
        }
    }

    /// Returns the coefficient of `Y` in `∇ · (f(r) V)`, with `f′ = df/dr`.
    /// Differential identities are valid at nonzero radius.
    pub fn divergence(
        self,
        family: VectorFamily,
        radius: &Expr,
        f: &Expr,
        f_prime: &Expr,
    ) -> Result<Expr, SphericalError> {
        let coefficient = match family {
            VectorFamily::Radial => Expr::add([
                f_prime.clone(),
                Expr::mul([Expr::integer(2), radial_quotient(radius, f)?]),
            ]),
            VectorFamily::Poloidal if self.degree != 0 => Expr::mul([
                Expr::integer(-i64::from(self.angular_eigenvalue())),
                radial_quotient(radius, f)?,
            ]),
            _ => Expr::integer(0),
        };
        Ok(coefficient)
    }

    /// Returns the `(R, S, T)` coefficients of `∇ × (f(r) V)`, with `f′ = df/dr`.
    /// Differential identities are valid at nonzero radius. For `l=0`, the
    /// tangential families vanish and the curl is identically zero.
    pub fn curl(
        self,
        family: VectorFamily,
        radius: &Expr,
        f: &Expr,
        f_prime: &Expr,
    ) -> Result<[Expr; 3], SphericalError> {
        let zero = Expr::integer(0);
        if self.degree == 0 {
            return Ok([zero.clone(), zero.clone(), zero]);
        }
        let over_r = radial_quotient(radius, f)?;
        Ok(match family {
            VectorFamily::Radial => [zero.clone(), zero, negate(over_r)],
            VectorFamily::Poloidal => [zero.clone(), zero, Expr::add([f_prime.clone(), over_r])],
            VectorFamily::Toroidal => [
                Expr::mul([
                    Expr::integer(-i64::from(self.angular_eigenvalue())),
                    over_r.clone(),
                ]),
                negate(Expr::add([f_prime.clone(), over_r])),
                zero,
            ],
        })
    }

    fn angular_prefactor(self, phi: &Expr) -> Result<Expr, ExprError> {
        let l = self.degree;
        let p = self.order.unsigned_abs();
        let ratio = BigRational::new(
            BigInt::from(2 * l + 1),
            (l - p + 1..=l + p).fold(BigInt::from(4), |product, k| product * k),
        );
        let normalization = Expr::pow_rational(
            Expr::mul([Expr::from_normalized_rational(ratio), Expr::pow(pi(), -1)?]),
            BigRational::new(1.into(), 2.into()),
        )?;
        let sign = if self.order > 0 && p % 2 == 1 { -1 } else { 1 };
        let phase = if self.order == 0 {
            Expr::integer(1)
        } else {
            let angle = Expr::mul([Expr::integer(p), phi.clone()]);
            Expr::add([
                cos(&angle),
                Expr::mul([
                    Expr::integer(self.order.signum()),
                    imaginary_unit(),
                    sin(&angle),
                ]),
            ])
        };
        Ok(Expr::mul([Expr::integer(sign), normalization, phase]))
    }

    fn surface_gradient(self, theta: &Expr, phi: &Expr) -> Result<[Expr; 2], ExprError> {
        let p = self.order.unsigned_abs();
        let u = cos(theta);
        let s = sin(theta);
        let prefactor = self.angular_prefactor(phi)?;
        let derivative = negate(Expr::mul([
            nonnegative_power(&s, p + 1)?,
            legendre_derivative(self.degree, p + 1, &u)?,
        ]));
        if p == 0 {
            return Ok([Expr::mul([prefactor, derivative]), Expr::integer(0)]);
        }
        let scaled = Expr::mul([
            nonnegative_power(&s, p - 1)?,
            legendre_derivative(self.degree, p, &u)?,
        ]);
        Ok([
            Expr::mul([
                prefactor.clone(),
                Expr::add([derivative, Expr::mul([Expr::integer(p), u, scaled.clone()])]),
            ]),
            Expr::mul([
                prefactor,
                Expr::integer(self.order),
                imaginary_unit(),
                scaled,
            ]),
        ])
    }
}

fn radial_quotient(radius: &Expr, numerator: &Expr) -> Result<Expr, ExprError> {
    Ok(Expr::mul([
        numerator.clone(),
        Expr::pow(radius.clone(), -1)?,
    ]))
}

fn negate(expression: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), expression])
}

fn imaginary_unit() -> Expr {
    Expr::exact_constant(ExactConstant::ImaginaryUnit)
}

fn nonnegative_power(base: &Expr, power: u32) -> Result<Expr, ExprError> {
    if power == 0 {
        return Ok(Expr::integer(1));
    }
    Expr::pow(base.clone(), power)
}

fn legendre_derivative(l: u32, p: u32, u: &Expr) -> Result<Expr, ExprError> {
    if p > l {
        return Ok(Expr::integer(0));
    }
    let factorial = |n: u32| (1..=n).fold(BigInt::from(1), |product, k| product * k);
    let mut coefficient = BigRational::new(
        (l + 1..=2 * l).fold(BigInt::from(1), |product, k| product * k),
        (BigInt::from(1) << l) * factorial(l - p),
    );
    let mut terms = Vec::new();
    for (j, exponent) in (0..=l - p).rev().step_by(2).enumerate() {
        terms.push(Expr::mul([
            Expr::from_normalized_rational(coefficient.clone()),
            nonnegative_power(u, exponent)?,
        ]));
        if exponent >= 2 {
            coefficient *= BigRational::new(
                -BigInt::from(exponent * (exponent - 1)),
                BigInt::from(2 * (j + 1)) * (l + p + exponent - 1),
            );
        }
    }
    Ok(Expr::add(terms))
}

#[cfg(test)]
mod tests {
    use super::*;
    use VectorFamily::{Poloidal as S, Radial as R, Toroidal as T};

    #[test]
    fn exact_gram_matrix_including_monopole_and_distinct_orders() {
        let monopole = SphericalHarmonic::new(0, 0).unwrap();
        let harmonic = SphericalHarmonic::new(3, -2).unwrap();
        let other = SphericalHarmonic::new(3, 2).unwrap();
        for (family, norm) in [(R, 1), (S, 12), (T, 12)] {
            assert_eq!(harmonic.inner_product(family, harmonic, family), norm);
            assert_eq!(harmonic.inner_product(family, other, family), 0);
            assert_eq!(harmonic.inner_product(family, monopole, family), 0);
        }
        for (a, b) in [(R, S), (R, T), (S, T)] {
            assert_eq!(harmonic.inner_product(a, harmonic, b), 0);
        }
        assert_eq!(monopole.inner_product(R, monopole, R), 1);
        assert_eq!(monopole.inner_product(S, monopole, S), 0);
        assert!(matches!(
            SphericalHarmonic::new(3, i32::MIN),
            Err(SphericalError::InvalidOrder { .. })
        ));
        assert_eq!(
            SphericalHarmonic::new(257, 0),
            Err(SphericalError::DegreeLimit(257))
        );
    }

    #[test]
    fn low_degree_rodrigues_and_condon_shortley_components() {
        let theta = Expr::symbol("θ");
        let phi = Expr::symbol("φ");
        let norm = |numerator, denominator| {
            Expr::pow_rational(
                Expr::mul([
                    Expr::rational(numerator, denominator).unwrap(),
                    Expr::pow(pi(), -1).unwrap(),
                ]),
                BigRational::new(1.into(), 2.into()),
            )
            .unwrap()
        };
        let quadrupole = SphericalHarmonic::new(2, 0).unwrap();
        let cos_sq = Expr::pow(cos(&theta), 2).unwrap();
        // The normalization guards involve only positive multiples of 1/π.
        assert_eq!(
            quadrupole
                .scalar(&theta, &phi)
                .unwrap()
                .without_conditions(),
            Expr::mul([
                norm(5, 4),
                Expr::add([
                    Expr::rational(-1, 2).unwrap(),
                    Expr::mul([Expr::rational(3, 2).unwrap(), cos_sq])
                ]),
            ])
            .without_conditions()
        );
        for (m, sign) in [(1, -1), (-1, 1)] {
            let dipole = SphericalHarmonic::new(1, m).unwrap();
            let i_m = Expr::mul([imaginary_unit(), Expr::integer(m)]);
            let phase = Expr::add([cos(&phi), Expr::mul([i_m.clone(), sin(&phi)])]);
            let scale = Expr::mul([Expr::integer(sign), norm(3, 8), phase]);
            let [r, polar, azimuth] = dipole.vector(S, &theta, &phi).unwrap();
            let [t_r, t_polar, t_azimuth] = dipole.vector(T, &theta, &phi).unwrap();
            assert_eq!(r, Expr::integer(0));
            assert_eq!(t_r, r);
            assert_eq!(t_polar, negate(azimuth.clone()));
            assert_eq!(t_azimuth, polar);
            assert_eq!(
                polar.without_conditions(),
                Expr::mul([scale.clone(), cos(&theta)]).without_conditions()
            );
            assert_eq!(
                azimuth.without_conditions(),
                Expr::mul([scale, i_m]).without_conditions()
            );
        }
    }

    #[test]
    fn differential_identities_and_div_curl_zero() {
        let h = SphericalHarmonic::new(2, 1).unwrap();
        let r = Expr::symbol("r");
        let f = Expr::pow(r.clone(), 3).unwrap();
        let f_prime = symrs::diff(&f, "r").unwrap();
        let r_sq = Expr::pow(r.clone(), 2).unwrap();
        let zero = Expr::integer(0);
        let scale = |c| Expr::mul([Expr::integer(c), r_sq.clone()]);
        let values = |items: [Expr; 3]| items.map(|item| item.without_conditions());
        assert_eq!(
            h.divergence(R, &r, &f, &f_prime)
                .unwrap()
                .without_conditions(),
            scale(5)
        );
        assert_eq!(
            h.divergence(S, &r, &f, &f_prime)
                .unwrap()
                .without_conditions(),
            scale(-6)
        );
        assert_eq!(h.divergence(T, &r, &f, &f_prime).unwrap(), zero);
        assert_eq!(
            values(h.curl(R, &r, &f, &f_prime).unwrap()),
            [zero.clone(), zero.clone(), scale(-1)]
        );
        assert_eq!(
            values(h.curl(S, &r, &f, &f_prime).unwrap()),
            [zero.clone(), zero.clone(), scale(4)]
        );
        let [a, b, c] = h.curl(T, &r, &f, &f_prime).unwrap();
        assert_eq!(
            values([a.clone(), b.clone(), c]),
            [scale(-6), scale(-4), zero]
        );
        let a_prime = symrs::diff(&a, "r").unwrap();
        assert!(
            Expr::add([
                h.divergence(R, &r, &a, &a_prime).unwrap(),
                h.divergence(S, &r, &b, &Expr::integer(0)).unwrap(),
            ])
            .is_zero()
        );
    }
}
