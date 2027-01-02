use std::array;
use std::f64::consts::PI;
use std::ops::Neg;

use num_rational::BigRational;
use num_traits::{Num, Zero};
use symrs_core::Expr;

use super::{CartesianGaussian, CartesianPowers, IntegralError, degree, finite_result};

pub(super) trait Scalar: Num + Clone + PartialOrd + Neg<Output = Self> {
    fn small_integer(n: u16) -> Self;
    fn finite(&self) -> bool;
}

impl Scalar for f64 {
    fn small_integer(n: u16) -> Self {
        f64::from(n)
    }

    fn finite(&self) -> bool {
        self.is_finite()
    }
}

impl Scalar for BigRational {
    fn small_integer(n: u16) -> Self {
        Self::from_integer(n.into())
    }

    fn finite(&self) -> bool {
        true
    }
}

/// Product of two Gaussian exponentials, with offsets measured relative to A.
pub(super) struct GaussianPair<T> {
    exponent: T,
    a_minus_b: [T; 3],
    p_minus_a: [T; 3],
    p_minus_b: [T; 3],
    decay: T,
}

pub(super) struct CoulombGeometry<T, const N: usize> {
    pub(super) sides: [CoulombSide<T>; N],
    pub(super) cross: T,
    pub(super) argument: T,
}

pub(super) struct CoulombSide<T> {
    pub(super) transfer: [T; 3],
    pub(super) primary: [T; 3],
    pub(super) auxiliary: [T; 3],
    pub(super) inverse_twice_width: T,
    pub(super) auxiliary_weight: T,
}

impl GaussianPair<f64> {
    pub(super) fn with_overlap_prefactor(&self, moment: f64) -> Result<f64, IntegralError> {
        let scale = (1.5 * (PI.ln() - self.exponent.ln()) - self.decay).exp();
        finite_result(scale * moment)
    }

    pub(super) fn with_nuclear_prefactor(
        &self,
        charge: f64,
        moment: f64,
    ) -> Result<f64, IntegralError> {
        let scale = ((2.0 * PI).ln() - self.exponent.ln() - self.decay).exp();
        finite_result(-charge * (scale * moment))
    }

    pub(super) fn with_repulsion_prefactor(
        &self,
        other: &Self,
        moment: f64,
    ) -> Result<f64, IntegralError> {
        let p = self.exponent;
        let q = other.exponent;
        let scale = (2.0_f64.ln() + 2.5 * PI.ln()
            - p.ln()
            - q.ln()
            - 0.5 * (p + q).ln()
            - self.decay
            - other.decay)
            .exp();
        finite_result(scale * moment)
    }
}

impl GaussianPair<BigRational> {
    pub(super) fn overlap_expression(&self, moment: BigRational) -> Result<Expr, IntegralError> {
        let pi_over_p = Expr::mul([symrs::pi(), exact(self.exponent.recip())]);
        Ok(Expr::mul([
            exact(moment),
            overlap_radial(pi_over_p)?,
            decay_expr(&self.decay),
        ]))
    }

    pub(super) fn nuclear_expression(&self, charge: BigRational, moment: Expr) -> Expr {
        Expr::mul([
            exact(rational(-2, 1) * charge / &self.exponent),
            symrs::pi(),
            decay_expr(&self.decay),
            moment,
        ])
    }

    pub(super) fn repulsion_expression(
        &self,
        other: &Self,
        moment: Expr,
    ) -> Result<Expr, IntegralError> {
        let p = &self.exponent;
        let q = &other.exponent;
        let root = square_root(Expr::mul([symrs::pi(), exact((p + q).recip())]))?;
        Ok(Expr::mul([
            exact(rational(2, 1) / (p * q)),
            symrs::pi(),
            symrs::pi(),
            root,
            decay_expr(&(&self.decay + &other.decay)),
            moment,
        ]))
    }
}

impl<T: Scalar> GaussianPair<T> {
    pub(super) fn new(
        a: &CartesianGaussian<T>,
        b: &CartesianGaussian<T>,
    ) -> Result<Self, IntegralError> {
        let exponent = a.exponent.clone() + b.exponent.clone();
        if !exponent.finite() {
            return Err(IntegralError::NumericRange);
        }
        let a_minus_b = difference(&a.center, &b.center);
        let a_fraction = a.exponent.clone() / exponent.clone();
        let b_fraction = b.exponent.clone() / exponent.clone();
        let p_minus_a = a_minus_b
            .each_ref()
            .map(|ab| -b_fraction.clone() * ab.clone());
        let p_minus_b = a_minus_b
            .each_ref()
            .map(|ab| a_fraction.clone() * ab.clone());
        let decay = scaled_norm_squared(
            &a_minus_b,
            reduced_exponent(&a.exponent, &b.exponent, &exponent),
        );
        if !decay.finite() {
            return Err(IntegralError::NumericRange);
        }
        Ok(Self {
            exponent,
            a_minus_b,
            p_minus_a,
            p_minus_b,
            decay,
        })
    }

    pub(super) fn coulomb_nucleus(
        &self,
        a_minus_c: [T; 3],
    ) -> Result<CoulombGeometry<T, 1>, IntegralError> {
        let p_minus_c: [_; 3] =
            array::from_fn(|i| a_minus_c[i].clone() + self.p_minus_a[i].clone());
        let argument = scaled_norm_squared(&p_minus_c, self.exponent.clone());
        if !argument.finite() {
            return Err(IntegralError::NumericRange);
        }
        let side = self.coulomb_side(p_minus_c.map(|coordinate| -coordinate), T::one());
        Ok(CoulombGeometry {
            sides: [side],
            cross: T::zero(),
            argument,
        })
    }

    pub(super) fn coulomb_pair(
        &self,
        other: &Self,
        a_minus_c: [T; 3],
    ) -> Result<CoulombGeometry<T, 2>, IntegralError> {
        let p = &self.exponent;
        let q = &other.exponent;
        let sum = p.clone() + q.clone();
        if !sum.finite() {
            return Err(IntegralError::NumericRange);
        }
        let p_fraction = p.clone() / sum.clone();
        let q_fraction = q.clone() / sum.clone();
        let p_minus_q: [_; 3] = array::from_fn(|i| {
            a_minus_c[i].clone() + self.p_minus_a[i].clone() - other.p_minus_a[i].clone()
        });
        let argument = scaled_norm_squared(&p_minus_q, reduced_exponent(p, q, &sum));
        if !argument.finite() {
            return Err(IntegralError::NumericRange);
        }
        let w_minus_p = p_minus_q
            .each_ref()
            .map(|pq| -q_fraction.clone() * pq.clone());
        let w_minus_q = p_minus_q.map(|pq| p_fraction.clone() * pq);
        Ok(CoulombGeometry {
            sides: [
                self.coulomb_side(w_minus_p, q_fraction),
                other.coulomb_side(w_minus_q, p_fraction),
            ],
            cross: half_inverse(&sum),
            argument,
        })
    }

    fn coulomb_side(&self, auxiliary: [T; 3], auxiliary_weight: T) -> CoulombSide<T> {
        CoulombSide {
            transfer: self.a_minus_b.clone(),
            primary: self.p_minus_a.clone(),
            auxiliary,
            inverse_twice_width: half_inverse(&self.exponent),
            auxiliary_weight,
        }
    }

    pub(super) fn overlap(&self, a: CartesianPowers, b: CartesianPowers) -> T {
        (0..3).fold(T::one(), |value, axis| {
            value * self.overlap_axis(axis, a[axis], b[axis])
        })
    }

    pub(super) fn kinetic(&self, a: CartesianPowers, b: &CartesianGaussian<T>) -> T {
        let base: [_; 3] = array::from_fn(|axis| self.overlap_axis(axis, a[axis], b.powers[axis]));
        let beta = &b.exponent;
        let twice_beta_squared = T::small_integer(2) * beta.clone() * beta.clone();
        let diagonal = beta.clone() * T::small_integer(2 * degree(b.powers) + 3);
        let mut value = diagonal * base[0].clone() * base[1].clone() * base[2].clone();
        for axis in 0..3 {
            let others = base[(axis + 1) % 3].clone() * base[(axis + 2) % 3].clone();
            let b_axis = b.powers[axis];
            let raised = self.overlap_axis(axis, a[axis], b_axis + 2);
            let mut correction = twice_beta_squared.clone() * raised;
            if b_axis >= 2 {
                let b_i = u16::from(b_axis);
                let weight = T::small_integer(b_i * (b_i - 1) / 2);
                let lowered = self.overlap_axis(axis, a[axis], b_axis - 2);
                correction = correction + weight * lowered;
            }
            value = value - others * correction;
        }
        value
    }

    fn overlap_axis(&self, axis: usize, a: u8, b: u8) -> T {
        let a = usize::from(a);
        let b = usize::from(b);
        let mut moments = vec![vec![T::zero(); b + 1]; a + 1];
        moments[0][0] = T::one();
        let inverse_twice_p = half_inverse(&self.exponent);
        for j in 1..=b {
            let mut value = self.p_minus_b[axis].clone() * moments[0][j - 1].clone();
            if j >= 2 {
                value = value
                    + T::small_integer((j - 1) as u16)
                        * inverse_twice_p.clone()
                        * moments[0][j - 2].clone();
            }
            moments[0][j] = value;
        }
        for i in 1..=a {
            for j in 0..=b {
                let mut value = self.p_minus_a[axis].clone() * moments[i - 1][j].clone();
                if i >= 2 {
                    value = value
                        + T::small_integer((i - 1) as u16)
                            * inverse_twice_p.clone()
                            * moments[i - 2][j].clone();
                }
                if j != 0 {
                    value = value
                        + T::small_integer(j as u16)
                            * inverse_twice_p.clone()
                            * moments[i - 1][j - 1].clone();
                }
                moments[i][j] = value;
            }
        }
        moments[a][b].clone()
    }
}

pub(super) fn difference<T: Scalar>(a: &[T; 3], b: &[T; 3]) -> [T; 3] {
    array::from_fn(|i| a[i].clone() - b[i].clone())
}

fn reduced_exponent<T: Scalar>(a: &T, b: &T, sum: &T) -> T {
    let (lower, higher) = if a < b { (a, b) } else { (b, a) };
    lower.clone() * (higher.clone() / sum.clone())
}

fn scaled_norm_squared<T: Scalar>(vector: &[T; 3], scale: T) -> T {
    vector.iter().fold(T::zero(), |sum, x| {
        sum + (scale.clone() * x.clone()) * x.clone()
    })
}

fn half_inverse<T: Scalar>(value: &T) -> T {
    (T::one() / T::small_integer(2)) / value.clone()
}

pub(super) fn exact(value: BigRational) -> Expr {
    Expr::from_normalized_rational(value)
}

pub(super) fn rational(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

pub(super) fn overlap_radial(pi_over_p: Expr) -> Result<Expr, IntegralError> {
    Ok(pi_over_p.clone() * square_root(pi_over_p)?)
}

pub(super) fn square_root(value: Expr) -> Result<Expr, IntegralError> {
    // Nonrational radicands come only from positive multiples of π here.
    if value.as_rational().is_some() {
        Ok(Expr::pow_rational(value, rational(1, 2))?)
    } else {
        Ok(symrs::sqrt(value))
    }
}

pub(super) fn decay_expr(exponent: &BigRational) -> Expr {
    if exponent.is_zero() {
        Expr::integer(1)
    } else {
        symrs::exp(exact(-exponent))
    }
}
