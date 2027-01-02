//! Exact single-mode Wigner, Husimi Q, and Glauber–Sudarshan P representations.
//!
//! Coordinates are dimensionless quadratures with `[X, P] = i` and
//! `α = (x + i p)/√2`. All three representations are normalized with respect
//! to `dx dp = 2 d²α`; in particular the vacuum Wigner density is
//! `exp(−x²−p²)/π` and the vacuum Husimi density is `exp(−(x²+p²)/2)/(2π)`.
//! Only real quadratures and state parameters are interpreted by this module.
//!
//! With the positive Fourier kernel `exp(i(kx x + kp p))`, the Wigner and
//! Husimi transforms are the normally ordered characteristic multiplied by
//! `exp(−|k|²/4)` and `exp(−|k|²/2)`, respectively. In each family the
//! characteristic equals one at the origin, proving unit normalization.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::One;
use symrs_core::{DomainCondition, ExactConstant, Expr, ExprError};
use thiserror::Error;

/// A normalized pure state of a single bosonic mode.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SingleModeState(State);

/// Physical parameters of a pure state, without its precomputed polynomial data.
#[derive(Clone, Copy, Debug)]
pub enum SingleModeStateView<'a> {
    Fock {
        photons: usize,
    },
    Coherent {
        center: &'a [Expr; 2],
    },
    SqueezedVacuum {
        r: &'a Expr,
        angle: &'a Expr,
    },
    Cat {
        displacement: &'a [Expr; 2],
        parity: CatParity,
    },
}

/// Relative sign between the two coherent components of a cat state.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CatParity {
    /// The sum of the two coherent states, with even photon-number parity.
    Even,
    /// The difference of the two coherent states, with odd photon-number parity.
    Odd,
}

/// Errors in the construction of a phase-space state.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum StateError {
    /// The difference of two coincident coherent states is the zero vector.
    #[error("the odd cat requires nonzero displacement")]
    ZeroOddCat,
}

/// Exact P representation, specified by its normally ordered characteristic.
///
/// This is not a phase-space density that can be evaluated pointwise. When the
/// characteristic grows exponentially (nontrivial squeezed vacua and cats),
/// its generalized inverse Fourier transform is not a tempered distribution.
#[derive(Clone, Copy, Debug)]
pub struct GlauberP<'a>(&'a State);

/// A finite sum `Σ_j c_j Δ^j δ(z − z₀)`, where `Δ = ∂ₓ² + ∂ₚ²`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DeltaExpansion {
    center: [Expr; 2],
    weights: Vec<BigRational>,
}

/// A point and exact value certifying Wigner negativity on their expression domains.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WignerNegativity {
    point: [Expr; 2],
    value: Expr,
}

impl SingleModeState {
    /// Returns a lightweight view of the state’s physical parameters.
    #[must_use]
    pub fn view(&self) -> SingleModeStateView<'_> {
        match &self.0 {
            State::Fock(weights) => SingleModeStateView::Fock {
                photons: weights.len() - 1,
            },
            State::Coherent(center) => SingleModeStateView::Coherent { center },
            State::Squeezed { r, angle } => SingleModeStateView::SqueezedVacuum { r, angle },
            State::Cat(cat) => SingleModeStateView::Cat {
                displacement: &cat.displacement,
                parity: cat.parity,
            },
        }
    }

    /// Constructs the photon number state `|n⟩`.
    #[must_use]
    pub fn fock(n: u32) -> Self {
        Self(State::Fock(fock_weights(n)))
    }

    /// Constructs a coherent state of mean quadratures `(x₀, p₀)`.
    #[must_use]
    pub fn coherent(center: [Expr; 2]) -> Self {
        Self(State::Coherent(center))
    }

    /// Constructs a squeezed vacuum.
    ///
    /// The covariance eigenvalues along the axis at angle `angle` from `x`
    /// and along its perpendicular are `exp(−2r)/2` and `exp(2r)/2`.
    #[must_use]
    pub fn squeezed_vacuum(r: Expr, angle: Expr) -> Self {
        if r.is_zero() {
            let conditions = r
                .domain_conditions()
                .iter()
                .chain(angle.domain_conditions());
            return Self::coherent(
                origin().map(|z| z.with_conditions(conditions.clone().cloned())),
            );
        }
        Self(State::Squeezed { r, angle })
    }

    /// Constructs the normalized superposition of coherent states at `±displacement`.
    ///
    /// # Errors
    /// An odd cat at zero displacement is undefined. For symbolic displacement,
    /// the returned expressions for an odd cat retain the nonzero normalization
    /// as a domain condition.
    pub fn cat(displacement: [Expr; 2], parity: CatParity) -> Result<Self, StateError> {
        if norm_squared(&displacement).is_zero() {
            return match parity {
                CatParity::Even => Ok(Self::coherent(displacement)),
                CatParity::Odd => Err(StateError::ZeroOddCat),
            };
        }
        Ok(Self(State::Cat(Cat {
            displacement,
            parity,
        })))
    }

    /// Evaluates the Wigner density as an exact expression.
    ///
    /// # Errors
    /// Propagates an expression-construction error if a required inverse is undefined.
    pub fn wigner(&self, x: &Expr, p: &Expr) -> Result<Expr, ExprError> {
        let z = [x.clone(), p.clone()];
        match &self.0 {
            State::Fock(weights) => fock_wigner(weights, &norm_squared(&z)),
            State::Coherent(center) => gaussian_density(1, &difference(&z, center)),
            State::Squeezed { r, angle } => squeezed_density(r, angle, &z, false),
            State::Cat(cat) => cat_density(cat, &z, 1),
        }
    }

    /// Evaluates the Husimi Q density as an exact expression.
    ///
    /// # Errors
    /// Propagates an expression-construction error if a required inverse is undefined.
    pub fn husimi_q(&self, x: &Expr, p: &Expr) -> Result<Expr, ExprError> {
        let z = [x.clone(), p.clone()];
        match &self.0 {
            State::Fock(weights) => fock_husimi(weights, &norm_squared(&z)),
            State::Coherent(center) => gaussian_density(2, &difference(&z, center)),
            State::Squeezed { r, angle } => squeezed_density(r, angle, &z, true),
            State::Cat(cat) => cat_density(cat, &z, 2),
        }
    }

    /// Obtains the exact normally ordered P representation.
    #[must_use]
    pub fn glauber_p(&self) -> GlauberP<'_> {
        GlauberP(&self.0)
    }

    /// Returns an exact negative-Wigner witness, or `None` for Gaussian states.
    ///
    /// For an even cat whose displacement is symbolic, the witness is defined
    /// only when the displacement is nonzero. Its expressions retain this guard.
    ///
    /// # Errors
    /// Propagates an expression-construction error if a required inverse is undefined.
    pub fn wigner_negativity(&self) -> Result<Option<WignerNegativity>, ExprError> {
        match &self.0 {
            State::Fock(weights) if weights.len() > 1 => fock_negativity(weights).map(Some),
            State::Cat(cat) => cat_negativity(cat).map(Some),
            _ => Ok(None),
        }
    }
}

impl GlauberP<'_> {
    /// Evaluates `χ_P(kx, kp) = ⟨exp(i(kx X + kp P))⟩ exp((kx² + kp²)/4)`.
    ///
    /// The exact generalized P representation uses the inverse transform with
    /// kernel `exp(−i(kx x + kp p))/(2π)²`. Equivalently, it acts on tests `f`
    /// by integrating `χ_P(k) f̂(−k)/(2π)²`, for positive-kernel transforms
    /// `f̂` that decay sufficiently fast to make this integral absolutely convergent.
    ///
    /// # Errors
    /// Propagates an expression-construction error if a required inverse is undefined.
    pub fn characteristic(&self, kx: &Expr, kp: &Expr) -> Result<Expr, ExprError> {
        let k = [kx.clone(), kp.clone()];
        match self.0 {
            State::Fock(weights) => Ok(evaluate_polynomial(weights, &scale(-1, norm_squared(&k)))),
            State::Coherent(center) => Ok(exp(Expr::mul([
                Expr::exact_constant(ExactConstant::ImaginaryUnit),
                dot(center, &k),
            ]))),
            State::Squeezed { r, angle } => {
                let [squeezed, stretched] = rotated_squares(&k, angle);
                let [a, b] = variance_scales(r);
                Ok(exp(Expr::mul([
                    fraction(1, 4),
                    Expr::add([
                        Expr::mul([Expr::add([Expr::integer(1), scale(-1, a)]), squeezed]),
                        Expr::mul([Expr::add([Expr::integer(1), scale(-1, b)]), stretched]),
                    ]),
                ])))
            }
            State::Cat(cat) => cat_characteristic(cat, &k),
        }
    }

    /// Gives the exact finite delta expansion, when available for this state.
    ///
    /// Nontrivial squeezes and cats return `None`; their representation is
    /// instead given by [`Self::characteristic`].
    #[must_use]
    pub fn delta_expansion(&self) -> Option<DeltaExpansion> {
        match self.0 {
            State::Fock(weights) => Some(DeltaExpansion {
                center: origin(),
                weights: weights.clone(),
            }),
            State::Coherent(center) => Some(DeltaExpansion {
                center: center.clone(),
                weights: vec![BigRational::one()],
            }),
            _ => None,
        }
    }
}

impl DeltaExpansion {
    /// The quadratures `z₀ = [x₀, p₀]` supporting the delta expansion.
    #[must_use]
    pub fn center(&self) -> &[Expr; 2] {
        &self.center
    }

    /// Coefficients `c_j` in increasing order of Laplacian power.
    #[must_use]
    pub fn laplacian_weights(&self) -> &[BigRational] {
        &self.weights
    }
}

impl WignerNegativity {
    /// The quadratures `[x, p]` of the witness point.
    #[must_use]
    pub fn point(&self) -> &[Expr; 2] {
        &self.point
    }

    /// The exact negative Wigner value at the witness point.
    #[must_use]
    pub fn value(&self) -> &Expr {
        &self.value
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum State {
    Fock(Vec<BigRational>),
    Coherent([Expr; 2]),
    Squeezed { r: Expr, angle: Expr },
    Cat(Cat),
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct Cat {
    displacement: [Expr; 2],
    parity: CatParity,
}

fn fock_weights(n: u32) -> Vec<BigRational> {
    // The coefficient of Δ^j δ is binom(n, j)/(2^j j!).
    let mut weights = vec![BigRational::one()];
    let mut weight = BigRational::one();
    for j in 1..=n {
        weight *= BigRational::new(BigInt::from(n - j + 1), BigInt::from(j).pow(2) * 2);
        weights.push(weight.clone());
    }
    weights
}

fn fock_wigner(weights: &[BigRational], radius_squared: &Expr) -> Result<Expr, ExprError> {
    let parity = if weights.len().is_multiple_of(2) {
        -1
    } else {
        1
    };
    Ok(Expr::mul([
        scale(
            parity,
            evaluate_polynomial(weights, &scale(-4, radius_squared.clone())),
        ),
        exp(scale(-1, radius_squared.clone())),
        inverse_pi()?,
    ]))
}

fn fock_husimi(weights: &[BigRational], radius_squared: &Expr) -> Result<Expr, ExprError> {
    let n = weights.len() - 1;
    let radial = if n == 0 {
        Expr::integer(1)
    } else {
        Expr::pow(radius_squared.clone(), n)?
    };
    Ok(Expr::mul([
        Expr::from_normalized_rational(weights[n].clone() / BigInt::from(2)),
        radial,
        exp(Expr::mul([fraction(-1, 2), radius_squared.clone()])),
        inverse_pi()?,
    ]))
}

fn fock_negativity(weights: &[BigRational]) -> Result<WignerNegativity, ExprError> {
    let n = weights.len() - 1;
    if !n.is_multiple_of(2) {
        return Ok(WignerNegativity {
            point: origin(),
            value: scale(-1, inverse_pi()?),
        });
    }
    // At |z|² = 1/n the alternating Laguerre series begins 1 − 2 + (n−1)/n.
    // All remaining term magnitudes decrease, so L_n(2/n) ≤ −1/n.
    let radius_squared = Expr::from_normalized_rational(BigRational::new(1.into(), n.into()));
    let point = [
        Expr::pow_rational(radius_squared.clone(), BigRational::new(1.into(), 2.into()))?,
        Expr::integer(0),
    ];
    Ok(WignerNegativity {
        point,
        value: fock_wigner(weights, &radius_squared)?,
    })
}

fn gaussian_density(width: i64, point: &[Expr; 2]) -> Result<Expr, ExprError> {
    Ok(Expr::mul([
        fraction(1, width),
        inverse_pi()?,
        gaussian_envelope(width, point),
    ]))
}

fn squeezed_density(
    r: &Expr,
    angle: &Expr,
    z: &[Expr; 2],
    husimi: bool,
) -> Result<Expr, ExprError> {
    let [x2, p2] = rotated_squares(z, angle);
    let [a, b] = variance_scales(r);
    let (a_inverse, b_inverse, normalizer) = if husimi {
        (
            Expr::pow(Expr::add([Expr::integer(1), a]), -1)?,
            Expr::pow(Expr::add([Expr::integer(1), b]), -1)?,
            Expr::pow(scale(2, unary("cosh", r.clone(), 1)), -1)?,
        )
    } else {
        (b, a, Expr::integer(1))
    };
    Ok(Expr::mul([
        inverse_pi()?,
        normalizer,
        exp(scale(
            -1,
            Expr::add([Expr::mul([a_inverse, x2]), Expr::mul([b_inverse, p2])]),
        )),
    ]))
}

fn cat_density(cat: &Cat, z: &[Expr; 2], width: i64) -> Result<Expr, ExprError> {
    // Gaussian convolution replaces width 1 by 2 and attenuates the fringes.
    let b = &cat.displacement;
    let r2 = norm_squared(b);
    let lobes = Expr::mul([
        fraction(1, 2),
        Expr::add([
            gaussian_envelope(width, &difference(z, b)),
            gaussian_envelope(width, &difference(z, &b.clone().map(|v| scale(-1, v)))),
        ]),
    ]);
    let fringes = Expr::mul([
        exp(Expr::mul([fraction(1 - width, width), r2.clone()])),
        gaussian_envelope(width, z),
        unary("cos", Expr::mul([fraction(2, width), cross(b, z)]), 1),
    ]);
    Ok(Expr::mul([
        fraction(1, width),
        inverse_pi()?,
        cat.inverse_normalizer(&r2)?,
        Expr::add([lobes, scale(cat.sign(), fringes)]),
    ]))
}

fn cat_characteristic(cat: &Cat, k: &[Expr; 2]) -> Result<Expr, ExprError> {
    let b = &cat.displacement;
    let r2 = norm_squared(b);
    Ok(Expr::mul([
        cat.inverse_normalizer(&r2)?,
        Expr::add([
            unary("cos", dot(b, k), 1),
            Expr::mul([cat.signed_overlap(&r2), unary("cosh", cross(b, k), 1)]),
        ]),
    ]))
}

fn cat_negativity(cat: &Cat) -> Result<WignerNegativity, ExprError> {
    let r2 = norm_squared(&cat.displacement);
    let normalizer = cat.inverse_normalizer(&r2)?;
    if cat.parity == CatParity::Odd {
        return Ok(WignerNegativity {
            point: origin(),
            value: scale(-1, inverse_pi()?)
                .with_conditions(normalizer.domain_conditions().iter().cloned()),
        });
    }
    // The dot product with b vanishes and the fringe cosine is cos(π) = −1.
    let [x0, p0] = &cat.displacement;
    let inverse_r2 = Expr::pow(r2.clone(), -1)?;
    let factor = Expr::mul([fraction(1, 2), pi(), inverse_r2.clone()]);
    Ok(WignerNegativity {
        point: [
            Expr::mul([scale(-1, p0.clone()), factor.clone()]),
            Expr::mul([x0.clone(), factor]),
        ],
        value: Expr::mul([
            inverse_pi()?,
            normalizer,
            exp(Expr::mul([fraction(-1, 4), square(&pi()), inverse_r2])),
            Expr::add([cat.signed_overlap(&r2), Expr::integer(-1)]),
        ]),
    })
}

impl Cat {
    fn sign(&self) -> i64 {
        match self.parity {
            CatParity::Even => 1,
            CatParity::Odd => -1,
        }
    }

    fn signed_overlap(&self, radius_squared: &Expr) -> Expr {
        scale(self.sign(), exp(scale(-1, radius_squared.clone())))
    }

    fn inverse_normalizer(&self, radius_squared: &Expr) -> Result<Expr, ExprError> {
        let normalization = Expr::add([Expr::integer(1), self.signed_overlap(radius_squared)]);
        let inverse = Expr::pow(normalization, -1)?;
        if self.parity == CatParity::Odd && radius_squared.as_rational().is_none() {
            Ok(inverse.with_domain_condition(DomainCondition::NonZero(radius_squared.clone())))
        } else {
            Ok(inverse)
        }
    }
}

fn evaluate_polynomial(coefficients: &[BigRational], value: &Expr) -> Expr {
    coefficients
        .iter()
        .rev()
        .fold(Expr::integer(0), |sum, coefficient| {
            value * sum + Expr::from_normalized_rational(coefficient.clone())
        })
}

fn gaussian_envelope(width: i64, point: &[Expr; 2]) -> Expr {
    exp(Expr::mul([fraction(-1, width), norm_squared(point)]))
}

fn rotated_squares([x, p]: &[Expr; 2], angle: &Expr) -> [Expr; 2] {
    let cosine = unary("cos", angle.clone(), 1);
    let sine = unary("sin", angle.clone(), 0);
    let along = Expr::add([
        Expr::mul([cosine.clone(), x.clone()]),
        Expr::mul([sine.clone(), p.clone()]),
    ]);
    let across = Expr::add([
        Expr::mul([cosine, p.clone()]),
        Expr::mul([scale(-1, sine), x.clone()]),
    ]);
    [square(&along), square(&across)]
}

fn variance_scales(r: &Expr) -> [Expr; 2] {
    [exp(scale(-2, r.clone())), exp(scale(2, r.clone()))]
}

fn origin() -> [Expr; 2] {
    [Expr::integer(0), Expr::integer(0)]
}

fn difference([x, p]: &[Expr; 2], [x0, p0]: &[Expr; 2]) -> [Expr; 2] {
    [
        Expr::add([x.clone(), scale(-1, x0.clone())]),
        Expr::add([p.clone(), scale(-1, p0.clone())]),
    ]
}

fn norm_squared([x, p]: &[Expr; 2]) -> Expr {
    Expr::add([square(x), square(p)])
}

fn dot([x, p]: &[Expr; 2], [y, q]: &[Expr; 2]) -> Expr {
    Expr::add([
        Expr::mul([x.clone(), y.clone()]),
        Expr::mul([p.clone(), q.clone()]),
    ])
}

fn cross([x, p]: &[Expr; 2], [y, q]: &[Expr; 2]) -> Expr {
    Expr::add([
        Expr::mul([x.clone(), q.clone()]),
        Expr::mul([Expr::integer(-1), p.clone(), y.clone()]),
    ])
}

fn square(value: &Expr) -> Expr {
    Expr::mul([value.clone(), value.clone()])
}

fn scale(multiplier: i64, value: Expr) -> Expr {
    Expr::mul([Expr::integer(multiplier), value])
}

fn fraction(numerator: i64, denominator: i64) -> Expr {
    Expr::from_normalized_rational(BigRational::new(numerator.into(), denominator.into()))
}

fn pi() -> Expr {
    Expr::exact_constant(ExactConstant::Pi)
}

fn inverse_pi() -> Result<Expr, ExprError> {
    Expr::pow(pi(), -1)
}

fn exp(argument: Expr) -> Expr {
    unary("exp", argument, 1)
}

fn unary(name: &str, argument: Expr, value_at_zero: i64) -> Expr {
    if argument.is_zero() {
        Expr::integer(value_at_zero).with_conditions(argument.domain_conditions().iter().cloned())
    } else {
        Expr::apply(name, [argument])
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use symrs::math::numeric::{OptimizedProgram, optimize_for_evaluation_with_variables};
    use symrs_core::{AlgebraicRewrite, DomainCondition, RewriteRule, Symbol};

    use super::*;

    #[test]
    fn vacuum_conventions_and_gaussian_limits() {
        let zero = Expr::integer(0);
        let vacuum = SingleModeState::fock(0);
        assert_eq!(vacuum.wigner(&zero, &zero).unwrap(), inverse_pi().unwrap());
        assert_eq!(
            vacuum.husimi_q(&zero, &zero).unwrap(),
            Expr::mul([fraction(1, 2), inverse_pi().unwrap()])
        );
        assert!(matches!(
            SingleModeState::cat(origin(), CatParity::Odd),
            Err(StateError::ZeroOddCat)
        ));
        for state in [
            SingleModeState::coherent(origin()),
            SingleModeState::cat(origin(), CatParity::Even).unwrap(),
            SingleModeState::squeezed_vacuum(zero.clone(), Expr::symbol("theta")),
        ] {
            let z = [Expr::symbol("x"), Expr::symbol("p")];
            assert_eq!(
                state.wigner(&z[0], &z[1]).unwrap(),
                vacuum.wigner(&z[0], &z[1]).unwrap()
            );
            assert_eq!(
                state.husimi_q(&z[0], &z[1]).unwrap(),
                vacuum.husimi_q(&z[0], &z[1]).unwrap()
            );
            assert_eq!(
                state.glauber_p().delta_expansion(),
                vacuum.glauber_p().delta_expansion()
            );
            assert_eq!(state.wigner_negativity().unwrap(), None);
        }
    }

    #[test]
    fn finite_p_distributions_and_exact_fock_masses() {
        let center = [Expr::integer(1), Expr::integer(-2)];
        let state = SingleModeState::coherent(center.clone());
        let p = state.glauber_p();
        let atom = p.delta_expansion().unwrap();
        assert_eq!(atom.center(), &center);
        assert_eq!(atom.laplacian_weights(), &[BigRational::one()]);
        assert_eq!(
            p.characteristic(&Expr::integer(1), &Expr::integer(1))
                .unwrap(),
            Expr::apply(
                "exp",
                [Expr::mul([
                    Expr::integer(-1),
                    Expr::exact_constant(ExactConstant::ImaginaryUnit)
                ])]
            )
        );

        let fock = SingleModeState::fock(2);
        assert_eq!(
            fock.glauber_p()
                .delta_expansion()
                .unwrap()
                .laplacian_weights(),
            &[
                BigRational::one(),
                BigRational::one(),
                BigRational::new(1.into(), 8.into())
            ]
        );
        assert_eq!(
            fock.glauber_p()
                .characteristic(&Expr::integer(2), &Expr::integer(0))
                .unwrap(),
            Expr::integer(-1)
        );

        // Normalized Gaussian moments of |z|² are j! for W and 2^j j! for Q.
        for n in 0..=16 {
            let state = SingleModeState::fock(n);
            let delta = state.glauber_p().delta_expansion().unwrap();
            let weights = delta.laplacian_weights();
            let mut moment = BigInt::from(1);
            let w_mass: BigRational = weights
                .iter()
                .enumerate()
                .map(|(j, coefficient)| {
                    if j > 0 {
                        moment *= -4 * BigInt::from(j);
                    }
                    coefficient * &moment
                })
                .sum();
            assert_eq!(
                w_mass,
                BigRational::from_integer(if n.is_multiple_of(2) {
                    1.into()
                } else {
                    (-1).into()
                })
            );
            let q_moment = (1..=n).map(|j| 2 * BigInt::from(j)).product::<BigInt>();
            assert_eq!(&weights[n as usize] * q_moment, BigRational::one());
        }
    }

    #[test]
    fn normally_ordered_characteristics_are_exactly_normalized() {
        let d = [Expr::symbol("a"), Expr::symbol("b")];
        let zero = Expr::integer(0);
        for state in [
            SingleModeState::fock(6),
            SingleModeState::coherent(d.clone()),
            SingleModeState::squeezed_vacuum(Expr::symbol("r"), Expr::symbol("theta")),
            SingleModeState::cat(d.clone(), CatParity::Even).unwrap(),
            SingleModeState::cat(d, CatParity::Odd).unwrap(),
        ] {
            let characteristic = state.glauber_p().characteristic(&zero, &zero).unwrap();
            assert_eq!(characteristic.without_conditions(), Expr::integer(1));
        }
    }

    #[test]
    fn singular_p_uses_characteristic_without_inventing_a_density() {
        let zero = Expr::integer(0);
        let high = Expr::integer(4);
        let squeeze = SingleModeState::squeezed_vacuum(fraction(1, 2), zero.clone());
        assert!(squeeze.glauber_p().delta_expansion().is_none());
        assert!(evaluate(&squeeze.glauber_p().characteristic(&high, &zero).unwrap()) > 1.0);
        assert!(squeeze.wigner_negativity().unwrap().is_none());
        for parity in [CatParity::Even, CatParity::Odd] {
            let cat = SingleModeState::cat([Expr::integer(1), zero.clone()], parity).unwrap();
            assert!(cat.glauber_p().delta_expansion().is_none());
            assert!(evaluate(&cat.glauber_p().characteristic(&zero, &high).unwrap()).abs() > 1.0);
        }
    }

    #[test]
    fn fock_and_rotated_cats_have_negative_wigner_witnesses() {
        for state in (1..=16).map(SingleModeState::fock).chain([
            SingleModeState::cat([Expr::integer(1), fraction(1, 2)], CatParity::Even).unwrap(),
            SingleModeState::cat([Expr::integer(1), fraction(1, 2)], CatParity::Odd).unwrap(),
        ]) {
            let witness = state.wigner_negativity().unwrap().unwrap();
            let [x, p] = witness.point();
            let certified_value = evaluate(witness.value());
            assert!(certified_value < 0.0);
            close(evaluate(&state.wigner(x, p).unwrap()), certified_value);
            assert!(evaluate(&state.husimi_q(x, p).unwrap()) >= -1e-12);
        }
    }

    #[test]
    fn symbolic_cat_witnesses_keep_their_restrictions() {
        let displacement = [Expr::symbol("a"), Expr::integer(0)];
        let even = SingleModeState::cat(displacement.clone(), CatParity::Even).unwrap();
        let witness = even.wigner_negativity().unwrap().unwrap();
        let [nonzero_radius] = DomainCondition::canonical_nonzero(&norm_squared(&displacement))
            .try_into()
            .expect("symbolic radial norm canonicalizes to a single nonzero guard");
        assert!(
            witness
                .value()
                .domain_conditions()
                .contains(&nonzero_radius)
        );
        assert!(
            witness
                .point()
                .iter()
                .all(|coordinate| coordinate.domain_conditions().contains(&nonzero_radius))
        );

        let odd = SingleModeState::cat(displacement, CatParity::Odd).unwrap();
        let witness = odd.wigner_negativity().unwrap().unwrap();
        let at_origin = odd
            .glauber_p()
            .characteristic(&Expr::integer(0), &Expr::integer(0))
            .unwrap();
        assert!(at_origin.domain_conditions().contains(&nonzero_radius));
        assert!(
            witness
                .value()
                .domain_conditions()
                .contains(&nonzero_radius)
        );
    }

    #[test]
    fn densities_normalize_and_have_the_expected_fourier_smoothing() {
        let kx = fraction(2, 3);
        let kp = fraction(1, 2);
        let k2 = (2.0_f64 / 3.0).powi(2) + 0.5_f64.powi(2);
        let displacement = [Expr::integer(1), fraction(1, 2)];
        let coherent = SingleModeState::coherent(displacement.clone());
        let coherent_phase = 2.0_f64 / 3.0 + 1.0 / 4.0;
        check_fourier_moments(&coherent, k2, [coherent_phase.cos(), coherent_phase.sin()]);
        for state in [
            SingleModeState::fock(7),
            SingleModeState::squeezed_vacuum(fraction(1, 2), fraction(1, 3)),
            SingleModeState::cat(displacement.clone(), CatParity::Even).unwrap(),
            SingleModeState::cat(displacement, CatParity::Odd).unwrap(),
        ] {
            let characteristic = state.glauber_p().characteristic(&kx, &kp).unwrap();
            check_fourier_moments(&state, k2, [evaluate(&characteristic), 0.0]);
        }
    }

    #[test]
    fn rotated_squeeze_has_the_declared_axis() {
        let rotation = Expr::mul([fraction(1, 2), pi()]);
        let state = SingleModeState::squeezed_vacuum(fraction(1, 2), rotation);
        let zero = Expr::integer(0);
        let one = Expr::integer(1);
        close(
            evaluate(&state.wigner(&one, &zero).unwrap()),
            (-(-1.0_f64).exp()).exp() / PI,
        );
        close(
            evaluate(&state.wigner(&zero, &one).unwrap()),
            (-1.0_f64.exp()).exp() / PI,
        );
    }

    fn check_fourier_moments(state: &SingleModeState, k2: f64, chi: [f64; 2]) {
        let x = Expr::symbol("x");
        let p = Expr::symbol("p");
        for (density, width) in [
            (state.wigner(&x, &p).unwrap(), 1.0),
            (state.husimi_q(&x, &p).unwrap(), 2.0),
        ] {
            let program = compile(&density, &[Symbol::new("x"), Symbol::new("p")]);
            let mut moments = [0.0; 3];
            let step = 1.0 / 6.0;
            for i in -72..72 {
                for j in -72..72 {
                    let x = (f64::from(i) + 0.5) * step;
                    let p = (f64::from(j) + 0.5) * step;
                    let density = program.eval_point_f64(&[x, p]).unwrap() * step * step;
                    let phase = (2.0 / 3.0) * x + 0.5 * p;
                    moments[0] += density;
                    moments[1] += density * phase.cos();
                    moments[2] += density * phase.sin();
                }
            }
            let damping = (-width * k2 / 4.0).exp();
            close(moments[0], 1.0);
            close(moments[1], chi[0] * damping);
            close(moments[2], chi[1] * damping);
        }
    }

    fn compile(expr: &Expr, variables: &[Symbol]) -> OptimizedProgram {
        // These samples satisfy every guard. The binary64 compiler does not lower
        // nullary exact constants or guarded expressions.
        let numeric = AlgebraicRewrite.rewrite(expr, &NumericPi).unwrap();
        optimize_for_evaluation_with_variables(&numeric, variables)
            .unwrap_or_else(|error| panic!("failed to compile {numeric}: {error}"))
    }

    fn evaluate(expr: &Expr) -> f64 {
        compile(expr, &[]).eval_point_f64(&[]).unwrap()
    }

    fn close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-10, "{actual} != {expected}");
    }

    struct NumericPi;

    impl RewriteRule for NumericPi {
        fn apply(&self, expression: &Expr) -> Option<Expr> {
            (expression == &pi())
                .then(|| Expr::from_normalized_rational(BigRational::from_float(PI).unwrap()))
        }
    }
}
