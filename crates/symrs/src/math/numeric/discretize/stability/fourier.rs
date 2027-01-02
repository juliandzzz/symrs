//! Exact von Neumann factors and modified equations for linear one-dimensional updates.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::rational::univariate::UniPolynomial;
use symrs_core::Expr;

use super::{
    StabilityError,
    certificate::{nonnegative_cosine, positive_cosine, q},
};

/// `Σ A_s u^(n+1)_(j+s) = Σ B_s u^n_(j+s)` in ascending offset order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LinearUpdate {
    left: BTreeMap<i32, BigRational>,
    right: BTreeMap<i32, BigRational>,
}

impl LinearUpdate {
    pub fn new(
        left: impl IntoIterator<Item = (i32, BigRational)>,
        right: impl IntoIterator<Item = (i32, BigRational)>,
    ) -> Result<Self, StabilityError> {
        let left = collect_stencil(left)?;
        let right = collect_stencil(right)?;
        if left.is_empty() {
            return Err(StabilityError::Parameters);
        }
        Ok(Self { left, right })
    }

    /// Expands the formal operator `Δt⁻¹ log G(exp(Δx ∂_x))` through `order`.
    /// Returns [`StabilityError::Parameters`] for an unrepresentable series length.
    pub fn modified_equation(&self, order: usize) -> Result<ModifiedEquation, StabilityError> {
        let len = order.checked_add(1).ok_or(StabilityError::Parameters)?;
        let a = exponential_symbol(&self.left, len)?;
        let b = exponential_symbol(&self.right, len)?;
        if a[0].is_zero() || a[0] != b[0] {
            return Err(StabilityError::Nonconservative);
        }
        let a = log_series(&a);
        let b = log_series(&b);
        Ok(ModifiedEquation(
            b.iter().zip(a).map(|(b, a)| b - a).collect(),
        ))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StandardDifferenceScheme {
    FtcsHeat,
    LaxFriedrichs,
    Upwind,
    LaxWendroff,
    CrankNicolsonHeat,
}

impl StandardDifferenceScheme {
    /// Heat uses `μ=κΔt/Δx²`; advection uses signed `c=aΔt/Δx`.
    pub fn update(self, parameter: &BigRational) -> LinearUpdate {
        let m = parameter;
        let half = BigRational::new(1.into(), 2.into());
        let one = BigRational::one();
        let identity = [(0, one.clone())];
        let (left, right) = match self {
            Self::FtcsHeat => (
                identity.to_vec(),
                vec![(-1, m.clone()), (0, &one - q(2) * m), (1, m.clone())],
            ),
            Self::LaxFriedrichs => (
                identity.to_vec(),
                vec![(-1, (&one + m) * &half), (1, (&one - m) * &half)],
            ),
            Self::Upwind => {
                let direction = if m.is_negative() { 1 } else { -1 };
                (
                    identity.to_vec(),
                    vec![(direction, m.abs()), (0, &one - m.abs())],
                )
            }
            Self::LaxWendroff => {
                let squared = m * m;
                (
                    identity.to_vec(),
                    vec![
                        (-1, (&squared + m) * &half),
                        (0, &one - &squared),
                        (1, (&squared - m) * &half),
                    ],
                )
            }
            Self::CrankNicolsonHeat => (
                vec![(-1, -m * &half), (0, &one + m), (1, -m * &half)],
                vec![(-1, m * &half), (0, &one - m), (1, m * &half)],
            ),
        };
        LinearUpdate::new(left, right).expect("standard stencils are nonzero and of radius one")
    }

    /// Closed interval of admissible parameters. `None` is an unbounded upper endpoint.
    pub fn cfl_interval(self) -> (BigRational, Option<BigRational>) {
        match self {
            Self::FtcsHeat => (q(0), Some(BigRational::new(1.into(), 2.into()))),
            Self::CrankNicolsonHeat => (q(0), None),
            _ => (q(-1), Some(q(1))),
        }
    }
}

/// Amplification expressed rationally in `cos θ`, with a `sin θ` factor in the imaginary part.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VonNeumannAmplification {
    real: UniPolynomial,
    imaginary_over_sine: UniPolynomial,
    numerator_norm: UniPolynomial,
    denominator_norm: UniPolynomial,
}

impl VonNeumannAmplification {
    pub fn components(&self, theta: &Expr) -> Result<(Expr, Expr), StabilityError> {
        let cos = Expr::apply("Cos", [theta.clone()]);
        let sin = Expr::apply("Sin", [theta.clone()]);
        let denominator = Expr::pow(substitute_poly(&self.denominator_norm, &cos), -1)?;
        Ok((
            substitute_poly(&self.real, &cos) * denominator.clone(),
            sin * substitute_poly(&self.imaginary_over_sine, &cos) * denominator,
        ))
    }

    /// Polynomial certificate of `|G(θ)|²≤1` when the implicit symbol has nonzero norm.
    pub fn stability_gap(&self) -> UniPolynomial {
        self.denominator_norm.sub(&self.numerator_norm)
    }

    /// Exact decision over all modes, including the implicit-symbol pole check.
    pub fn is_stable(&self) -> Result<bool, StabilityError> {
        Ok(positive_cosine(&self.denominator_norm)? && nonnegative_cosine(&self.stability_gap())?)
    }
}

/// Substitutes the Fourier mode and reduces the exact ratio `G=B/A`.
pub fn von_neumann_amplification(update: &LinearUpdate) -> VonNeumannAmplification {
    let (a, b) = (symbol(&update.left), symbol(&update.right));
    let sin_squared = UniPolynomial::from_coefficients([q(1), q(0), q(-1)]);
    let norm =
        |(re, im): &(UniPolynomial, UniPolynomial)| re.mul(re).add(&im.mul(im).mul(&sin_squared));
    VonNeumannAmplification {
        real: b.0.mul(&a.0).add(&b.1.mul(&a.1).mul(&sin_squared)),
        imaginary_over_sine: b.1.mul(&a.0).sub(&b.0.mul(&a.1)),
        numerator_norm: norm(&b),
        denominator_norm: norm(&a),
    }
}

/// Coefficient k is scaled by `Δx^k/Δt` in front of `∂_x^k u`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModifiedEquation(Vec<BigRational>);

impl ModifiedEquation {
    pub fn coefficients(&self) -> &[BigRational] {
        &self.0
    }

    /// First even derivative, with sign converted to the real Fourier growth rate.
    /// Negative means dissipation; positive means anti-dissipation.
    pub fn leading_dissipation(&self) -> Option<(usize, BigRational)> {
        self.0
            .iter()
            .enumerate()
            .skip(2)
            .step_by(2)
            .find(|(_, c)| !c.is_zero())
            .map(|(k, c)| (k, if k.is_multiple_of(4) { c.clone() } else { -c }))
    }

    /// First odd correction beyond advection, with sign in the differential equation.
    pub fn leading_dispersion(&self) -> Option<(usize, &BigRational)> {
        self.0
            .iter()
            .enumerate()
            .skip(3)
            .step_by(2)
            .find(|(_, c)| !c.is_zero())
    }
}

fn collect_stencil(
    terms: impl IntoIterator<Item = (i32, BigRational)>,
) -> Result<BTreeMap<i32, BigRational>, StabilityError> {
    let mut stencil = BTreeMap::<i32, BigRational>::new();
    for (offset, weight) in terms {
        if offset.unsigned_abs() > 1024 {
            return Err(StabilityError::Parameters);
        }
        *stencil.entry(offset).or_default() += weight;
    }
    stencil.retain(|_, weight| !weight.is_zero());
    Ok(stencil)
}

fn symbol(weights: &BTreeMap<i32, BigRational>) -> (UniPolynomial, UniPolynomial) {
    let degree = weights.keys().map(|j| j.unsigned_abs()).max().unwrap_or(0);
    let two_x = UniPolynomial::monomial(1, q(2));
    let mut prev = (UniPolynomial::one(), UniPolynomial::zero());
    let mut next = (UniPolynomial::monomial(1, q(1)), UniPolynomial::one());
    let mut real = UniPolynomial::constant(weights.get(&0).cloned().unwrap_or_default());
    let mut imaginary = UniPolynomial::zero();
    for n in 1..=degree as i32 {
        let plus = weights.get(&n).cloned().unwrap_or_default();
        let minus = weights.get(&-n).cloned().unwrap_or_default();
        real = real.add(&next.0.scale(&(&plus + &minus)));
        imaginary = imaginary.add(&next.1.scale(&(plus - minus)));
        let pair = (
            two_x.mul(&next.0).sub(&prev.0),
            two_x.mul(&next.1).sub(&prev.1),
        );
        prev = std::mem::replace(&mut next, pair);
    }
    (real, imaginary)
}

fn substitute_poly(poly: &UniPolynomial, value: &Expr) -> Expr {
    poly.coefficients()
        .iter()
        .rev()
        .fold(Expr::integer(0), |sum, c| {
            Expr::from_normalized_rational(c.clone()) + sum * value.clone()
        })
}

fn exponential_symbol(
    weights: &BTreeMap<i32, BigRational>,
    len: usize,
) -> Result<Vec<BigRational>, StabilityError> {
    let mut series = Vec::new();
    series
        .try_reserve_exact(len)
        .map_err(|_| StabilityError::Parameters)?;
    series.resize(len, BigRational::zero());
    for (&offset, weight) in weights {
        let mut term = weight.clone();
        for (n, c) in series.iter_mut().enumerate() {
            *c += &term;
            term = term * BigInt::from(offset) / BigInt::from(n + 1);
        }
    }
    Ok(series)
}

fn log_series(series: &[BigRational]) -> Vec<BigRational> {
    let mut log = vec![BigRational::zero()];
    for (n, f_n) in series.iter().enumerate().skip(1) {
        let order = BigInt::from(n);
        let cross: BigRational = log
            .iter()
            .enumerate()
            .skip(1)
            .map(|(i, l)| l * &series[n - i] * BigInt::from(i))
            .sum();
        log.push((f_n * &order - cross) / (&series[0] * order));
    }
    log
}

#[cfg(test)]
mod tests {
    use super::*;
    use StandardDifferenceScheme::*;

    fn ratio(n: i64, d: i64) -> BigRational {
        BigRational::new(n.into(), d.into())
    }

    #[test]
    fn modified_equation_checks_series_capacity_before_expansion() {
        let update = Upwind.update(&q(1));
        for order in [usize::MAX, usize::MAX / 2] {
            assert_eq!(
                update.modified_equation(order),
                Err(StabilityError::Parameters)
            );
        }
        assert_eq!(update.modified_equation(0).unwrap().coefficients(), &[q(0)]);
    }

    #[test]
    fn exact_all_modes_checks_recover_standard_cfl_bounds() {
        for scheme in [
            FtcsHeat,
            LaxFriedrichs,
            Upwind,
            LaxWendroff,
            CrankNicolsonHeat,
        ] {
            let (lo, hi) = scheme.cfl_interval();
            for i in -12..=16 {
                let parameter = ratio(i, 8);
                let factor = von_neumann_amplification(&scheme.update(&parameter));
                assert_eq!(
                    factor.is_stable().unwrap(),
                    parameter >= lo && hi.as_ref().is_none_or(|h| &parameter <= h),
                    "{scheme:?}: {parameter}"
                );
            }
        }
        let g = von_neumann_amplification(&FtcsHeat.update(&ratio(1, 2)));
        assert_eq!(g.stability_gap().coefficients(), &[q(1), q(0), q(-1)]);
        let (real, imaginary) = g.components(&Expr::symbol("θ")).unwrap();
        assert_eq!(real, Expr::apply("Cos", [Expr::symbol("θ")]));
        assert_eq!(imaginary, Expr::integer(0));
    }

    #[test]
    fn upwind_adds_diffusion_while_lax_wendroff_leads_with_dispersion() {
        let upwind = Upwind.update(&ratio(1, 2)).modified_equation(4).unwrap();
        assert_eq!(
            upwind.coefficients(),
            &[q(0), ratio(-1, 2), ratio(1, 8), q(0), ratio(-1, 192)]
        );
        assert_eq!(upwind.leading_dissipation(), Some((2, ratio(-1, 8))));
        let lw = LaxWendroff
            .update(&ratio(1, 2))
            .modified_equation(4)
            .unwrap();
        assert_eq!(lw.leading_dispersion(), Some((3, &ratio(-1, 16))));
        assert_eq!(lw.leading_dissipation().map(|(k, _)| k), Some(4));
    }
}
