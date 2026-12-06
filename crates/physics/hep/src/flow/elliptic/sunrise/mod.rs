mod recurrence;

use std::collections::HashMap;

use num_rational::BigRational;
use symrs::math::multivariate_ore::{OreAction, OreAlgebra, OreLimits, TermOrder};
use symrs_algebra::RationalFunction;
use symrs_core::Symbol;

use super::super::de_system::derivative_rational;
use super::{EllipticError, PicardFuchsOperator, QuarticPeriods, Result, scalar};

pub use recurrence::{RegulatedFrobeniusSeries, SunriseSingularity};

/// The equal-mass sunrise in `D = 2 − 2ε`, with `s = p²/m²`.
/// The uncut master is normalized to the dimension-shifted tadpole squared:
/// in the conventions of Adams–Bogner–Weinzierl (arXiv:1512.05630), set
/// `μ=m` and divide `S₁₁₁` by `Γ(1+ε)²`. Then `L S₁₁₁ = −6`.
/// For closed maximal-cut cycles the same operator is homogeneous.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EqualMassSunrise {
    operator: PicardFuchsOperator,
    regulator: Symbol,
}

impl EqualMassSunrise {
    pub fn regulator(&self) -> &Symbol {
        &self.regulator
    }

    pub fn new(variable: Symbol, regulator: Symbol) -> Result<Self> {
        if variable == regulator {
            return Err(EllipticError::AliasedVariables);
        }
        let s = RationalFunction::variable(variable.clone());
        let e = RationalFunction::variable(regulator.clone());
        let a2 = s.mul(&s.sub(&scalar(1))?)?.mul(&s.sub(&scalar(9))?)?;
        let a1 = scalar(3)
            .mul(&scalar(1).add(&e)?)?
            .mul(&s.pow(2)?)?
            .sub(&scalar(10).mul(&scalar(2).add(&e)?)?.mul(&s)?)?
            .add(&scalar(9).mul(&scalar(1).sub(&e)?)?)?;
        let a0 = scalar(1)
            .add(&scalar(2).mul(&e)?)?
            .mul(&scalar(1).add(&e)?.mul(&s)?.sub(&scalar(3).sub(&e)?)?)?;
        Ok(Self {
            operator: PicardFuchsOperator::new(variable, [a0, a1, a2])?,
            regulator,
        })
    }

    /// The exact polynomial-in-ε operator, not an ε-truncated approximation.
    pub fn operator(&self) -> &PicardFuchsOperator {
        &self.operator
    }

    /// Specializes `ε`, e.g. zero gives the ordinary `D = 2` operator.
    pub fn at_epsilon(&self, epsilon: BigRational) -> Result<PicardFuchsOperator> {
        self.operator
            .specialize(&HashMap::from([(self.regulator.clone(), epsilon)]))
    }

    /// Right-hand side for the tadpole-normalized uncut master.
    pub fn normalized_source(&self) -> BigRational {
        super::integer(-6)
    }

    /// Closed-form periods at `ε=0`, in the rationalizing variable `r = √s`.
    /// The indicated root ordering applies in the real region `r>3`.
    pub fn periods_d2(r: Symbol) -> Result<QuarticPeriods> {
        let coordinate = RationalFunction::variable(r.clone());
        QuarticPeriods::new(
            r,
            [
                scalar(0),
                scalar(4),
                coordinate.sub(&scalar(1))?.pow(2)?,
                coordinate.add(&scalar(1))?.pow(2)?,
            ],
        )
    }

    /// Returns `R` such that `L f = ∂x(R f)` over `ℚ(x,s,ε)` (see
    /// [`Self::verify_maximal_cut`]).
    pub fn maximal_cut_certificate(&self, cut: &Symbol) -> Result<RationalFunction> {
        let [x, s, e] = self.cut_variables(cut)?;
        let numerator = scalar(1)
            .add(&scalar(2).mul(&e)?)?
            .mul(&x)?
            .mul(&x.sub(&scalar(4))?)?;
        let linear = s
            .sub(&scalar(1))?
            .mul(&s.add(&scalar(3))?)?
            .sub(&x.mul(&s.sub(&scalar(3))?)?)?;
        Ok(numerator.mul(&linear)?.div(&cut_quadratic(&x, &s)?)?)
    }

    /// Reduces `L − ∂x R` in the rank-one Ore module of
    /// `f = s^ε x^(−1/2) [(x−4)Q]^(−1/2−ε)`,
    /// where `Q = x² − 2(s+1)x + (s−1)²`. No kinematic or regulator sampling.
    pub fn verify_maximal_cut(&self, cut: &Symbol, limits: OreLimits) -> Result<bool> {
        let [x, s, e] = self.cut_variables(cut)?;
        let invariant = self.operator.variable();
        let q = cut_quadratic(&x, &s)?;
        let a = scalar(-1).div(&scalar(2))?.sub(&e)?;
        let fs = e
            .div(&s)?
            .add(&a.mul(&derivative_rational(&q, invariant)?.div(&q)?)?)?;
        let fx = scalar(-1)
            .div(&scalar(2).mul(&x)?)?
            .add(&a.div(&x.sub(&scalar(4))?)?)?
            .add(&a.mul(&derivative_rational(&q, cut)?.div(&q)?)?)?;
        let ring = OreAlgebra::new(
            vec![invariant.clone(), cut.clone(), self.regulator.clone()],
            vec![
                OreAction::Differential(invariant.clone()),
                OreAction::Differential(cut.clone()),
            ],
            TermOrder::Top,
        )?;
        let ds = ring.generator(0)?;
        let dx = ring.generator(1)?;
        let r = ring.scalar(self.maximal_cut_certificate(cut)?)?;
        let fs = ring.scalar(fs)?;
        let gx = dx.sub(&ring.scalar(fx)?)?;
        let gs = ds.sub(&fs)?;
        let [a0, a1, a2] = self.operator.coefficients();
        let l = ring.polynomial([
            (vec![0, 0], a0.clone()),
            (vec![1, 0], a1.clone()),
            (vec![2, 0], a2.clone()),
        ])?;
        let quotient = ds.add(&fs)?.scale(a2)?.add(&ring.scalar(a1.clone())?)?;
        let residual = l
            .sub(&ring.multiply(&dx, &r, limits)?)?
            .sub(&ring.multiply(&quotient, &gs, limits)?)?
            .add(&ring.multiply(&r, &gx, limits)?)?;
        Ok(residual.is_zero())
    }

    fn cut_variables(&self, cut: &Symbol) -> Result<[RationalFunction; 3]> {
        if cut == self.operator.variable() || *cut == self.regulator {
            return Err(EllipticError::AliasedVariables);
        }
        Ok([cut, self.operator.variable(), &self.regulator]
            .map(|s| RationalFunction::variable(s.clone())))
    }
}

fn cut_quadratic(x: &RationalFunction, s: &RationalFunction) -> Result<RationalFunction> {
    Ok(x.pow(2)?
        .sub(&scalar(2).mul(&s.add(&scalar(1))?)?.mul(x)?)?
        .add(&s.sub(&scalar(1))?.pow(2)?)?)
}
