//! Exact cubic equations of state and one-fluid mixture departures.
//! Volumes are molar and `rt` denotes the molar gas constant times temperature.
//! Fluid parameters and state variables are real.

use num_rational::BigRational;
use symrs::math::{
    PredicateDecision, REAL_NONNEGATIVE_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE,
    exact_equal, exact_greater_or_equal, is_exact_positive,
};
use symrs::{DomainCondition, Expr, ExprError, ln};
use thiserror::Error;

/// Models in the convention `P = RT/(v-b) - a(T)/(v²+u b v+w b²)`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CubicEos {
    VanDerWaals,
    RedlichKwong,
    SoaveRedlichKwong,
    PengRobinson,
}

/// Isothermal attraction and covolume, for either a pure fluid or a mixture.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CubicParameters {
    pub a: Expr,
    pub b: Expr,
}

/// Dimensionless pure-fluid constants at the critical point.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CriticalConstants {
    /// `a(Tc) Pc / (R Tc)²`.
    pub omega_a: Expr,
    /// `b Pc / (R Tc)`.
    pub omega_b: Expr,
    /// `vc/b`.
    pub volume_over_b: Expr,
    /// `Pc vc / (R Tc)`.
    pub z: Expr,
}

/// A one-fluid mixture with the component data for partial molar departures.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CubicMixture {
    parameters: CubicParameters,
    covolumes: Vec<Expr>,
    attraction_sums: Vec<Expr>,
}

/// Inputs proved outside the physical domain are rejected; undecided real
/// domain requirements are retained on the returned expressions.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum EosError {
    #[error("{0} is outside its physical domain")]
    Domain(&'static str),
    #[error("components, mole fractions and interaction matrix have incompatible dimensions")]
    MixtureShape,
    #[error(transparent)]
    Expression(#[from] ExprError),
}

impl CubicEos {
    /// The two integer coefficients `(u, w)` of the attraction denominator.
    #[must_use]
    pub const fn shape(self) -> (i32, i32) {
        match self {
            Self::VanDerWaals => (0, 0),
            Self::RedlichKwong | Self::SoaveRedlichKwong => (1, 0),
            Self::PengRobinson => (2, -1),
        }
    }

    /// Returns the monic compressibility polynomial for reduced parameters `A, B`.
    #[must_use]
    pub fn compressibility_polynomial(self, z: &Expr, a: &Expr, b: &Expr) -> Expr {
        (z - b - 1) * self.denominator(z, b) + a * (z - b)
    }

    /// Exact critical constants, without rounded textbook tabulations.
    #[must_use]
    pub fn critical_constants(self) -> CriticalConstants {
        let x = match self {
            Self::VanDerWaals => Expr::integer(2),
            Self::RedlichKwong | Self::SoaveRedlichKwong => {
                let c = constant_root(2, 3);
                &c + square(&c)
            }
            Self::PengRobinson => {
                let s = constant_root(2, 2);
                let c = power(4 + 2 * &s, 1, 3).expect("positive Cardano radicand");
                // The two Cardano radicals multiply to 2.
                &c + (1 - fraction(1, 2) * s) * square(&c)
            }
        };
        self.critical_from_offset(x)
    }

    /// Pure-fluid parameters from `T`, `Tc`, `Pc`, the acentric factor, and `R`.
    /// Uses the original Soave and Peng–Robinson acentric-factor correlations.
    pub fn pure_parameters(
        self,
        temperature: &Expr,
        critical_temperature: &Expr,
        critical_pressure: &Expr,
        acentric_factor: &Expr,
        gas_constant: &Expr,
    ) -> Result<CubicParameters, EosError> {
        let t = positive("T", temperature.clone())?;
        let tc = positive("Tc", critical_temperature.clone())?;
        let pc = positive("Pc", critical_pressure.clone())?;
        let rtc = positive("R", gas_constant.clone())? * &tc;
        let tr = t.div(&tc)?;
        let alpha = match self {
            Self::VanDerWaals => {
                Expr::integer(1).with_conditions(tr.domain_conditions().iter().cloned())
            }
            Self::RedlichKwong => power(tr, -1, 2)?,
            Self::SoaveRedlichKwong | Self::PengRobinson => {
                let (c0, c1, c2, scale) = if self == Self::SoaveRedlichKwong {
                    (480, 1574, 176, 1000)
                } else {
                    (37464, 154226, 26992, 100000)
                };
                let m = (c0 + acentric_factor * (c1 - c2 * acentric_factor)) * fraction(1, scale);
                square(&(1 + m * (1 - power(tr, 1, 2)?)))
            }
        };
        let critical = self.critical_constants();
        Ok(CubicParameters {
            a: (critical.omega_a * square(&rtc) * alpha).div(&pc)?,
            b: (critical.omega_b * rtc).div(&pc)?,
        })
    }

    /// Pressure at a molar volume `v>b`; the attraction is fixed at this temperature.
    pub fn pressure(self, p: &CubicParameters, v: &Expr, rt: &Expr) -> Result<Expr, EosError> {
        let (gap, d) = self.volume_terms(v, &p.b)?;
        Ok(positive("RT", rt.clone())?.div(&gap)? - p.a.div(&d)?)
    }

    /// First isothermal molar-volume derivative.
    pub fn pressure_derivative(
        self,
        p: &CubicParameters,
        v: &Expr,
        rt: &Expr,
    ) -> Result<Expr, EosError> {
        let (gap, d) = self.volume_terms(v, &p.b)?;
        let d_prime = 2 * v + i64::from(self.shape().0) * &p.b;
        Ok((d_prime * &p.a).div(&square(&d))? - positive("RT", rt.clone())?.div(&square(&gap))?)
    }

    /// Second isothermal molar-volume derivative.
    pub fn pressure_second_derivative(
        self,
        p: &CubicParameters,
        v: &Expr,
        rt: &Expr,
    ) -> Result<Expr, EosError> {
        let (gap, d) = self.volume_terms(v, &p.b)?;
        let d_prime = 2 * v + i64::from(self.shape().0) * &p.b;
        let attraction = (2 * &p.a * (&d - square(&d_prime))).div(&d.pow_i64(3)?)?;
        Ok((2 * positive("RT", rt.clone())?).div(&gap.pow_i64(3)?)? + attraction)
    }

    /// Spinodal equation numerator, whose zeros on `v>b` have `dP/dv=0`.
    pub fn spinodal(self, p: &CubicParameters, v: &Expr, rt: &Expr) -> Result<Expr, EosError> {
        let (gap, d) = self.volume_terms(v, &p.b)?;
        let d_prime = 2 * v + i64::from(self.shape().0) * &p.b;
        Ok(&p.a * d_prime * square(&gap) - positive("RT", rt.clone())? * square(&d))
    }

    /// `∫ᵥ^∞ 1/(s²+u b s+w b²) ds`, also valid with reduced arguments `(Z,B)`.
    pub fn attraction_integral(self, v: &Expr, b: &Expr) -> Result<Expr, EosError> {
        let b = if b.is_zero() {
            b.clone()
        } else {
            positive("b or B", b.clone())?
        };
        let gap = positive("v-b or Z-B", v - &b)?;
        let (u, w) = self.shape();
        let integral = if u == 0 || b.is_zero() {
            v.pow_i64(-1)?
        } else {
            let delta = power(fraction(i64::from(u * u - 4 * w), 4), 1, 2)?;
            let center = v + fraction(i64::from(u), 2) * &b;
            let offset = &b * &delta;
            ln((&center + &offset).div(&(center - offset))?).div(&(2 * b * delta))?
        };
        Ok(integral.with_conditions(gap.domain_conditions().iter().cloned()))
    }

    /// Molar residual Helmholtz energy relative to ideal gas at equal `T,v,x`.
    /// `A^res/(nRT)` relative to ideal gas at equal `T,v,x`.
    pub fn residual_helmholtz_over_rt(
        self,
        p: &CubicParameters,
        v: &Expr,
        rt: &Expr,
    ) -> Result<Expr, EosError> {
        let integral = self.attraction_integral(v, &p.b)?;
        Ok(-ln((v - &p.b).div(v)?) - p.a.div(&positive("RT", rt.clone())?)? * integral)
    }
    /// Component residual chemical potentials relative to ideal gas at equal `T,v,x`.
    pub fn residual_chemical_potentials(
        self,
        mixture: &CubicMixture,
        v: &Expr,
        rt: &Expr,
    ) -> Result<Vec<Expr>, EosError> {
        self.mixture_departures(mixture, v, rt, false)
    }

    /// Natural log fugacity coefficients at the EOS pressure, which must be positive.
    pub fn ln_fugacity_coefficients(
        self,
        mixture: &CubicMixture,
        v: &Expr,
        rt: &Expr,
    ) -> Result<Vec<Expr>, EosError> {
        self.mixture_departures(mixture, v, rt, true)
    }

    /// Pure-fluid `G^res/(nRT)` on a phase branch with `Z>B≥0` and reduced `A,B`.
    /// At a compressibility root this equals `ln(phi)`; this builder does not solve for `Z`.
    pub fn reduced_residual_gibbs(self, z: &Expr, a: &Expr, b: &Expr) -> Result<Expr, EosError> {
        let integral = self.attraction_integral(z, b)?;
        Ok(z - 1 - ln(z - b) - a * integral)
    }

    // x = vc/b - 1 is the positive root of x³ - 3kx - hk = 0.
    fn critical_from_offset(self, x: Expr) -> CriticalConstants {
        let (u, w) = self.shape();
        let h = i64::from(u + 2);
        let k = i64::from(1 + u + w);
        let inv_x = (square(&x) - 3 * k) * fraction(1, h * k);
        let omega_b = k * square(&inv_x) * &inv_x;
        let reduced_attraction = h + 3 * k * inv_x - k * &omega_b;
        let volume_over_b = x + 1;
        CriticalConstants {
            omega_a: reduced_attraction * &omega_b,
            z: &volume_over_b * &omega_b,
            omega_b,
            volume_over_b,
        }
    }

    fn mixture_departures(
        self,
        mixture: &CubicMixture,
        v: &Expr,
        rt: &Expr,
        fugacity: bool,
    ) -> Result<Vec<Expr>, EosError> {
        let p = mixture.parameters();
        let rt = positive("RT", rt.clone())?;
        let z = (self.pressure(p, v, &rt)? * v).div(&rt)?;
        let gap_ratio = (v - &p.b).div(v)?;
        let (repulsion, scale) = if fugacity {
            let z = positive("Z", z.clone())?;
            (-ln(z * gap_ratio), Expr::integer(1))
        } else {
            (-ln(gap_ratio), rt.clone())
        };
        let integral = self.attraction_integral(v, &p.b)?.div(&rt)?;
        mixture
            .covolumes
            .iter()
            .zip(&mixture.attraction_sums)
            .map(|(bi, ai)| {
                let ratio = bi.div(&p.b)?;
                Ok(&scale * (&repulsion + &ratio * (&z - 1) - (2 * ai - &p.a * ratio) * &integral))
            })
            .collect()
    }

    fn volume_terms(self, v: &Expr, b: &Expr) -> Result<(Expr, Expr), EosError> {
        let b = positive("b", b.clone())?;
        Ok((positive("v-b", v - &b)?, self.denominator(v, &b)))
    }

    fn denominator(self, v: &Expr, b: &Expr) -> Expr {
        let (u, w) = self.shape();
        square(v) + i64::from(u) * b * v + i64::from(w) * square(b)
    }
}

impl CubicMixture {
    /// Classical one-fluid mixing: `b=Σxi bi`, `a=Σij xi xj sqrt(ai aj)(1-kij)`.
    /// `kij`, when supplied, must be a symmetric matrix with a zero diagonal.
    pub fn new(
        components: &[CubicParameters],
        fractions: &[Expr],
        kij: Option<&[Vec<Expr>]>,
    ) -> Result<Self, EosError> {
        let n = components.len();
        if n == 0
            || fractions.len() != n
            || kij.is_some_and(|k| k.len() != n || k.iter().any(|r| r.len() != n))
        {
            return Err(EosError::MixtureShape);
        }
        let mut x = Vec::with_capacity(n);
        let mut covolumes = Vec::with_capacity(n);
        let mut attractions = Vec::with_capacity(n);
        for (p, xi) in components.iter().zip(fractions) {
            x.push(nonnegative("mole fraction", xi.clone())?);
            covolumes.push(positive("component b", p.b.clone())?);
            attractions.push(nonnegative("component a", p.a.clone())?);
        }
        let mut guards = zero("mole fractions must sum to one", x.iter().sum::<Expr>() - 1)?;
        let mut attraction_sums: Vec<_> = x.iter().zip(&attractions).map(|(x, a)| x * a).collect();
        for i in 0..n {
            if let Some(k) = kij {
                guards.extend(zero("kij diagonal", k[i][i].clone())?);
            }
            for j in i + 1..n {
                let pair = power(&attractions[i] * &attractions[j], 1, 2)?;
                let pair = if let Some(k) = kij {
                    guards.extend(zero("kij symmetry", &k[i][j] - &k[j][i])?);
                    pair * (1 - &k[i][j])
                } else {
                    pair
                };
                attraction_sums[i] += &x[j] * &pair;
                attraction_sums[j] += &x[i] * pair;
            }
        }
        let a = Expr::add(x.iter().zip(&attraction_sums).map(|(xi, ai)| xi * ai));
        let b = Expr::add(x.iter().zip(&covolumes).map(|(xi, bi)| xi * bi));
        Ok(Self {
            parameters: CubicParameters {
                a: a.with_conditions(guards.iter().cloned()),
                b: b.with_conditions(guards),
            },
            attraction_sums,
            covolumes,
        })
    }

    /// The mixed `a(T)` and `b` at the supplied mole fractions.
    #[must_use]
    pub fn parameters(&self) -> &CubicParameters {
        &self.parameters
    }
}

fn positive(name: &'static str, value: Expr) -> Result<Expr, EosError> {
    let decision = is_exact_positive(&value);
    guard(name, decision, REAL_POSITIVE_DOMAIN_PREDICATE, value)
}

fn nonnegative(name: &'static str, value: Expr) -> Result<Expr, EosError> {
    let decision = exact_greater_or_equal(&value, &Expr::integer(0));
    guard(name, decision, REAL_NONNEGATIVE_DOMAIN_PREDICATE, value)
}

fn zero(name: &'static str, value: Expr) -> Result<Vec<DomainCondition>, EosError> {
    let decision = exact_equal(&value, &Expr::integer(0));
    Ok(guard(name, decision, "real.zero", value)?
        .domain_conditions()
        .to_vec())
}

fn guard(
    name: &'static str,
    decision: PredicateDecision,
    predicate: &str,
    value: Expr,
) -> Result<Expr, EosError> {
    match decision {
        PredicateDecision::True => Ok(value),
        PredicateDecision::False => Err(EosError::Domain(name)),
        PredicateDecision::Unknown => Ok(value.with_domain_condition(DomainCondition::predicate(
            predicate,
            [value.without_conditions()],
        ))),
    }
}

fn square(x: &Expr) -> Expr {
    x.pow_i64(2).expect("positive integer power")
}

fn fraction(n: i64, d: i64) -> Expr {
    Expr::rational(n, d).expect("nonzero constant denominator")
}

fn power(x: Expr, n: i64, d: i64) -> Result<Expr, ExprError> {
    Expr::pow_rational(x, BigRational::new(n.into(), d.into()))
}

fn constant_root(n: i64, d: i64) -> Expr {
    power(Expr::integer(n), 1, d).expect("positive root radicand")
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs::math::solving::polynomial_solver::evaluate_real_algebraic_expression;
    use symrs_algebra::{RationalFunction, UniPolynomial};

    #[test]
    fn critical_point_is_an_isothermal_inflection() {
        let one = Expr::integer(1);
        for eos in [
            CubicEos::VanDerWaals,
            CubicEos::RedlichKwong,
            CubicEos::SoaveRedlichKwong,
            CubicEos::PengRobinson,
        ] {
            let c = eos.critical_constants();
            let p = eos.pure_parameters(&one, &one, &one, &one, &one).unwrap();
            assert_eq!(p.a, c.omega_a);
            assert_eq!(p.b, c.omega_b);
            let (u, w) = eos.shape();
            let (h, k) = (i64::from(u + 2), i64::from(1 + u + w));
            let x = Expr::symbol("x");
            let offset = c.volume_over_b - 1;
            let minimal = if eos == CubicEos::VanDerWaals {
                assert_eq!(offset, Expr::integer(2));
                &x - 2
            } else {
                let residual = offset.pow_i64(3).unwrap() - 3 * k * offset - h * k;
                assert!(
                    evaluate_real_algebraic_expression(&residual)
                        .unwrap()
                        .is_zero()
                );
                x.pow_i64(3).unwrap() - 3 * k * &x - h * k
            };
            let c = eos.critical_from_offset(x.clone());
            let p = CubicParameters {
                a: c.omega_a,
                b: c.omega_b,
            };
            let v = c.volume_over_b * &p.b;
            let univariate = |expr: Expr| {
                let rational = RationalFunction::from_expr_algebraic(&expr).unwrap();
                UniPolynomial::from_polynomial(rational.numerator(), x.as_symbol().unwrap(), 128)
                    .unwrap()
            };
            let divisor = univariate(minimal);
            for residual in [
                eos.pressure(&p, &v, &one).unwrap() - 1,
                eos.pressure_derivative(&p, &v, &one).unwrap(),
                eos.pressure_second_derivative(&p, &v, &one).unwrap(),
                eos.spinodal(&p, &v, &one).unwrap(),
                eos.compressibility_polynomial(&c.z, &p.a, &p.b),
            ] {
                assert!(univariate(residual).div_rem(&divisor).unwrap().1.is_zero());
            }
        }
        assert_eq!(CubicEos::VanDerWaals.critical_constants().z, fraction(3, 8));
        let rk_z = CubicEos::RedlichKwong.critical_constants().z - fraction(1, 3);
        assert!(evaluate_real_algebraic_expression(&rk_z).unwrap().is_zero());
    }

    #[test]
    fn srk_and_pr_fugacity_match_the_textbook_binary_form() {
        let p = [(4, 1), (9, 2)].map(|(a, b)| CubicParameters {
            a: a.into(),
            b: b.into(),
        });
        let k12 = fraction(1, 4);
        let k = [vec![0.into(), k12.clone()], vec![k12, 0.into()]];
        let mix = CubicMixture::new(&p, &[fraction(1, 3), fraction(2, 3)], Some(&k)).unwrap();
        assert_eq!(mix.parameters().a, fraction(58, 9));
        assert_eq!(mix.parameters().b, fraction(5, 3));
        let s = constant_root(2, 2);
        let center = fraction(20, 3);
        let offset = fraction(5, 3) * &s;
        let pr_ratio = (&center + &offset).div(&(center - offset)).unwrap();
        let srk = fraction(3, 5) * ln(fraction(4, 3));
        let pr = ln(pr_ratio).div(&(fraction(10, 3) * s)).unwrap();
        for (eos, z, integral) in [
            (CubicEos::SoaveRedlichKwong, fraction(61, 60), srk),
            (CubicEos::PengRobinson, fraction(38, 35), pr),
        ] {
            let actual = eos
                .ln_fugacity_coefficients(&mix, &5.into(), &2.into())
                .unwrap();
            // Textbook factors bi/b and (2 sum_j xj aij - a bi/b)/RT at this state.
            for (value, ratio, slope) in [
                (&actual[0], fraction(3, 5), fraction(12, 5)),
                (&actual[1], fraction(6, 5), fraction(109, 30)),
            ] {
                let expected = ratio * (&z - 1) - ln(fraction(2, 3) * &z) - slope * &integral;
                assert_eq!(value.without_conditions(), expected.without_conditions());
            }
        }
    }
    #[test]
    fn rejects_the_covolume_boundary() {
        let one = Expr::integer(1);
        let result = CubicEos::PengRobinson.reduced_residual_gibbs(&one, &one, &one);
        assert!(matches!(result, Err(EosError::Domain(_))));
    }
}
