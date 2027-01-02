//! Two-loop minimal-subtraction RG for an n-component scalar in `d = 4 − ε`.
//!
//! The quartic interaction is `16π² μ^ε [u (φ²)² + v Σᵢ φᵢ⁴] / 4!` in terms of
//! the dimensionless renormalized couplings (counterterms not displayed). `v = 0`
//! is the O(n) model. The two-loop β and anomalous dimensions follow Kleinert
//! and Schulte-Frohlinde, [Eqs. (10)–(13)](https://arxiv.org/abs/cond-mat/9503038)
//! (Phys. Lett. B **342**, 284–296, 1995); their β coefficients already use
//! `d = 4 − ε`. In their convention `η = 2γ_φ(g*)` and `ν⁻¹ = 2 − 2γ_m(g*)`.
//!
//! On the isotropic axis, `β_u = −εu + A u² − B u³`, with `A = (n+8)/3`
//! and `B = (3n+14)/3`. Thus `u* = ε/A + B ε²/A³`. The thermal scaling
//! dimension is `y_t = 2 − (n+2)u/3 + 5(n+2)u²/18` to this order.
//! Substitution gives `ν⁻¹ = 2 − (n+2)ε/(n+8) − (n+2)(13n+44)ε²/[2(n+8)³]`:
//! the ε² term needs both the two-loop thermal coefficient and the shift of `u*`.
//! The code computes `ν` by formal inversion before applying the scaling relations.

use std::collections::HashMap;

use num_rational::BigRational;
use symrs::math::differentiate;
use symrs_algebra::{Polynomial, RationalFunction, RationalFunctionError};
use symrs_core::{Expr, Symbol};

use super::profiles::{anomalous_dimensions, cubic_beta, on_beta};
use super::{EpsilonExpansion, PerturbativeFixedPoint, RgError, RgFlow};

/// The four weak-coupling fixed-point branches of the cubic model.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CubicBranch {
    Gaussian,
    /// A decoupled Ising model for each component (`u = 0`).
    DecoupledIsing,
    /// O(n)-symmetric Wilson–Fisher branch (`v = 0`).
    Isotropic,
    /// The mixed (cubic anisotropy) branch, distinct from the axes at generic n.
    Mixed,
}

/// Thermal and field exponents, expanded consistently through `ε²`.
/// `beta` is the order-parameter exponent, not the RG beta function.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CriticalExponents {
    pub nu_inverse: EpsilonExpansion,
    pub nu: EpsilonExpansion,
    pub eta: EpsilonExpansion,
    pub alpha: EpsilonExpansion,
    pub beta: EpsilonExpansion,
    pub gamma: EpsilonExpansion,
    pub delta: EpsilonExpansion,
}

/// The perturbative O(n) Wilson–Fisher fixed point with the parameter `n` unassigned.
pub fn wilson_fisher() -> Result<PerturbativeFixedPoint, RgError> {
    on_beta()?.perturbative_fixed_point(&Symbol::new("epsilon"), &[isotropic_leading()?])
}

/// Critical exponents of the O(n) Wilson–Fisher branch.
pub fn wilson_fisher_exponents() -> Result<CriticalExponents, RgError> {
    let point = wilson_fisher()?;
    critical_exponents(
        &point.coordinates()[0],
        &EpsilonExpansion::constant(RationalFunction::zero()),
    )
}

/// The correction-to-scaling exponent along the O(n)-symmetric quartic axis.
pub fn wilson_fisher_omega() -> Result<EpsilonExpansion, RgError> {
    let mut entries = stability_series_at(&on_beta()?, wilson_fisher()?.coordinates())?;
    Ok(entries.remove(0))
}

/// Finds the specified branch for generic `n`. At branch collisions the
/// regularity guarantee can fail; inspect the returned leading determinant.
pub fn cubic_fixed_point(branch: CubicBranch) -> Result<PerturbativeFixedPoint, RgError> {
    let (u, v) = match branch {
        CubicBranch::Gaussian => (RationalFunction::zero(), RationalFunction::zero()),
        CubicBranch::DecoupledIsing => (RationalFunction::zero(), rational(1, 3)),
        CubicBranch::Isotropic => (isotropic_leading()?, RationalFunction::zero()),
        CubicBranch::Mixed => {
            let n = RationalFunction::variable(Symbol::new("n"));
            (
                n.reciprocal()?,
                n.sub(&rational(4, 1))?.div(&n.mul(&rational(3, 1))?)?,
            )
        }
    };
    cubic_beta()?.perturbative_fixed_point(&Symbol::new("epsilon"), &[u, v])
}

/// Cubic-model exponents from the thermal singlet and field anomalous dimensions.
/// On the Gaussian branch the hyperscaling-derived entries are formal only;
/// this does not assert thermodynamic hyperscaling for a free field.
pub fn cubic_exponents(branch: CubicBranch) -> Result<CriticalExponents, RgError> {
    if branch == CubicBranch::Isotropic {
        return wilson_fisher_exponents();
    }
    let point = cubic_fixed_point(branch)?;
    critical_exponents(&point.coordinates()[0], &point.coordinates()[1])
}

/// Quartic stability eigenvalues through `ε²`, using the `μ ∂/∂μ` sign convention.
/// On axial branches these are in `(u, v)` order; on the mixed branch the
/// eigenvalue with leading coefficient `+ε` (radial at one loop) is first.
/// They do not include the separate relevant mass perturbation.
pub fn cubic_stability_exponents(branch: CubicBranch) -> Result<[EpsilonExpansion; 2], RgError> {
    let flow = cubic_beta()?;
    let entries = if branch == CubicBranch::Isotropic {
        // Solve on the invariant axis, without inverting the transverse eigenvalue at n = 4.
        let point = wilson_fisher()?;
        stability_series_at(
            &flow,
            &[
                point.coordinates()[0].clone(),
                EpsilonExpansion::constant(RationalFunction::zero()),
            ],
        )?
    } else {
        stability_series_at(&flow, cubic_fixed_point(branch)?.coordinates())?
    };
    match branch {
        CubicBranch::Mixed => Ok(mixed_eigenvalues(
            &entries[0],
            &entries[1],
            &entries[2],
            &entries[3],
        )?),
        _ => Ok([entries[0].clone(), entries[3].clone()]),
    }
}

/// Marginal component count `n_c = 4 − 2 ε + O(ε²)` near four dimensions.
///
/// The anisotropy eigenvalue on the isotropic axis is `ε a(n) + ε² b(n)`.
/// At `n = 4`, `a = 0`, `a' = −1/12` and `b = −1/6`. Solving the zero
/// perturbatively gives the linear correction `−b(4)/a'(4)`. At small positive
/// ε the isotropic branch is attractive to cubic perturbations below this
/// threshold, and repulsive above it. This is not a resummed `d = 3` estimate.
pub fn cubic_crossover_threshold() -> Result<Expr, RgError> {
    let [_, anisotropy] = cubic_stability_exponents(CubicBranch::Isotropic)?;
    let [_, a, b] = anisotropy.coefficients();
    let n = Symbol::new("n");
    let at_four = HashMap::from([(n.clone(), ratio(4, 1))]);
    let slope = RationalFunction::from_expr_algebraic(&differentiate(&a.to_expr()?, &n)?)?
        .evaluate(&at_four)?;
    let correction = RationalFunction::from_rational(-b.evaluate(&at_four)?)
        .div(&RationalFunction::from_rational(slope))?;
    Ok(Expr::add([
        Expr::integer(4),
        Expr::mul([correction.to_expr()?, Expr::symbol("epsilon")]),
    ]))
}

fn isotropic_leading() -> Result<RationalFunction, RationalFunctionError> {
    rational(3, 1).div(&RationalFunction::variable(Symbol::new("n")).add(&rational(8, 1))?)
}

fn critical_exponents(
    u: &EpsilonExpansion,
    v: &EpsilonExpansion,
) -> Result<CriticalExponents, RgError> {
    let coordinates = HashMap::from([(Symbol::new("u"), u.clone()), (Symbol::new("v"), v.clone())]);
    let u = Expr::symbol("u");
    let v = Expr::symbol("v");
    let (gamma_phi, gamma_mass_squared) = anomalous_dimensions(&Expr::symbol("n"), &u, &v);
    let eta = Expr::mul([Expr::integer(2), gamma_phi]);
    let thermal = Expr::add([
        Expr::integer(2),
        Expr::mul([Expr::integer(-1), gamma_mass_squared]),
    ]);
    let eta = EpsilonExpansion::evaluate_polynomial(&Polynomial::from_expr(&eta)?, &coordinates)?;
    let thermal =
        EpsilonExpansion::evaluate_polynomial(&Polynomial::from_expr(&thermal)?, &coordinates)?;
    Ok(apply_scaling(thermal, eta)?)
}

fn apply_scaling(
    nu_inverse: EpsilonExpansion,
    eta: EpsilonExpansion,
) -> Result<CriticalExponents, RationalFunctionError> {
    let one = EpsilonExpansion::constant(RationalFunction::one());
    let two = EpsilonExpansion::constant(rational(2, 1));
    let dimension =
        EpsilonExpansion::constant(rational(4, 1)).sub(&EpsilonExpansion::indeterminate())?;
    let nu = one.div(&nu_inverse)?;
    let field_twice = dimension.sub(&two)?.add(&eta)?;
    let susceptibility = two.sub(&eta)?;
    let alpha = two.sub(&dimension.mul(&nu)?)?;
    let beta = nu.mul(&field_twice)?.div(&two)?;
    let gamma = nu.mul(&susceptibility)?;
    let delta = one.add(&two.mul(&susceptibility)?.div(&field_twice)?)?;
    Ok(CriticalExponents {
        nu_inverse,
        nu,
        eta,
        alpha,
        beta,
        gamma,
        delta,
    })
}

fn stability_series_at(
    flow: &RgFlow,
    point: &[EpsilonExpansion],
) -> Result<Vec<EpsilonExpansion>, RgError> {
    let mut coordinates: HashMap<_, _> = flow
        .couplings()
        .iter()
        .cloned()
        .zip(point.iter().cloned())
        .collect();
    coordinates.insert(Symbol::new("epsilon"), EpsilonExpansion::indeterminate());
    flow.jacobian(flow.beta_functions())?
        .iter()
        .map(|polynomial| {
            Ok(EpsilonExpansion::evaluate_polynomial(
                polynomial,
                &coordinates,
            )?)
        })
        .collect()
}

fn mixed_eigenvalues(
    a: &EpsilonExpansion,
    b: &EpsilonExpansion,
    c: &EpsilonExpansion,
    d: &EpsilonExpansion,
) -> Result<[EpsilonExpansion; 2], RationalFunctionError> {
    let [_, a1, a2] = a.coefficients();
    let [_, b1, b2] = b.coefficients();
    let [_, c1, c2] = c.coefficients();
    let [_, d1, d2] = d.coefficients();
    let one = RationalFunction::one();
    let other = a1.add(d1)?.sub(&one)?;
    let trace_correction = a2.add(d2)?;
    // The leading radial eigenvalue is 1 by homogeneity of the one-loop beta.
    // For J = ε(M + εK), project K onto that eigenspace with (M − other I)/(1 − other).
    let radial_correction = a1
        .mul(a2)?
        .add(&b1.mul(c2)?)?
        .add(&c1.mul(b2)?)?
        .add(&d1.mul(d2)?)?
        .sub(&other.mul(&trace_correction)?)?
        .div(&one.sub(&other)?)?;
    let other_correction = trace_correction.sub(&radial_correction)?;
    Ok([
        EpsilonExpansion::new([RationalFunction::zero(), one, radial_correction]),
        EpsilonExpansion::new([RationalFunction::zero(), other, other_correction]),
    ])
}

fn rational(numerator: i64, denominator: i64) -> RationalFunction {
    RationalFunction::from_rational(ratio(numerator, denominator))
}

fn ratio(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}
