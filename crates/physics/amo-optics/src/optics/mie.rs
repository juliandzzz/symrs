//! Exact partial-wave Mie coefficients of a homogeneous isotropic sphere.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed};
use rayon::prelude::*;
use symrs::math::REAL_POSITIVE_DOMAIN_PREDICATE;
use symrs::simplification::{complex_im, complex_re};
use symrs::{cos, sin};
use symrs_core::{DomainCondition, ExactConstant, Expr, ExprError};
use thiserror::Error;

/// `ψ_n(z)=z j_n(z)`, `η_n(z)=z y_n(z)` and their argument derivatives.
/// The outgoing radial function for `exp(−iωt)` is `ξ_n=ψ_n+iη_n`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RiccatiBessel {
    psi: Expr,
    eta: Expr,
    psi_prime: Expr,
    eta_prime: Expr,
}

/// The electric (`a_n`) and magnetic (`b_n`) coefficients of one multipole.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MieMultipole {
    electric: Channel,
    magnetic: Channel,
}

/// The leading Rayleigh electric and magnetic dipole amplitudes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RayleighDipoles {
    electric: Expr,
    magnetic: Expr,
}

/// Finite optical-theorem efficiencies for a homogeneous sphere, with loss or gain allowed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MieEfficiencies {
    forward: [Expr; 2],
    extinction: Expr,
    scattering: Expr,
    absorption: Expr,
}

/// Finite lossless optical-theorem certificate for a common multipole cutoff.
/// In this normalization `Q_ext = 4 Re S(0)/x² = Q_sca`, where
/// `S(0) = Σ_n (2n+1)(a_n+b_n)/2`. Efficiencies are normalized by
/// the geometric cross section. Domain guards include the lossless
/// real-material hypotheses and the nonvanishing denominators.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LosslessOpticalTheorem {
    forward: [Expr; 2],
    efficiency: Expr,
}

/// Why an exact Mie expression could not be constructed.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum MieError {
    /// Electromagnetic multipoles start at order one.
    #[error("electromagnetic multipole order must be at least one")]
    ZeroMultipole,
    /// The exact spherical-function expansion is bounded to order 128.
    /// The exterior size parameter must be positive and real.
    #[error("Mie efficiencies require a positive real size parameter")]
    InvalidSize,
    #[error("Mie order {0} exceeds 128")]
    OrderLimit(u32),
    /// The lossless formula requires positive size and nonzero real material parameters.
    #[error("lossless formula requires a positive size and nonzero real index and permeability")]
    InvalidLosslessParameters,
    /// The symbolic expression has an exactly singular argument or denominator.
    #[error(transparent)]
    Expression(#[from] ExprError),
}

/// Evaluates the radial functions and their derivatives via a finite Hankel
/// polynomial in `1/z`. The expression is exact for real or complex `z`; for
/// orders above zero `z ≠ 0` is required by the irregular solution.
pub fn riccati_bessel(order: u32, z: &Expr) -> Result<RiccatiBessel, MieError> {
    check_order(order)?;
    let mut coefficient = BigInt::one();
    let mut real = Vec::new();
    let mut imaginary = Vec::new();
    let mut d_real = Vec::new();
    let mut d_imaginary = Vec::new();
    for k in 0..=order {
        let phase = (7 + k - order % 4) % 4;
        let (values, derivatives) = if phase.is_multiple_of(2) {
            (&mut real, &mut d_real)
        } else {
            (&mut imaginary, &mut d_imaginary)
        };
        let signed = if phase < 2 {
            coefficient.clone()
        } else {
            -&coefficient
        };
        let scale = Expr::integer(signed.clone());
        if k == 0 {
            values.push(scale);
        } else {
            values.push(Expr::mul([scale, Expr::pow(z.clone(), -i64::from(k))?]));
            derivatives.push(Expr::mul([
                Expr::integer(-signed * k),
                Expr::pow(z.clone(), -i64::from(k + 1))?,
            ]));
        }
        if k < order {
            coefficient = coefficient * (order + k + 1) * (order - k) / (2 * (k + 1));
        }
    }
    let p = Expr::add(real);
    let q = Expr::add(imaginary);
    let p_prime = Expr::add([Expr::add(d_real), neg(&q)]);
    let q_prime = Expr::add([Expr::add(d_imaginary), p.clone()]);
    let (sine, cosine) = (sin(z), cos(z));
    let [psi, eta] = rotate(p, q, &sine, &cosine);
    let [psi_prime, eta_prime] = rotate(p_prime, q_prime, &sine, &cosine);
    Ok(RiccatiBessel {
        psi,
        eta,
        psi_prime,
        eta_prime,
    })
}

/// Returns a Mie partial wave for size parameter `x = k_host a`, relative
/// refractive index `m = k_sphere/k_host` and relative permeability `μ_r`.
/// With `μ_r=1` this is the usual nonmagnetic-sphere result. Inputs may be
/// complex; the coefficient accessors preserve poles as domain exclusions.
pub fn mie_multipole(
    order: u32,
    size: &Expr,
    index: &Expr,
    permeability: &Expr,
) -> Result<MieMultipole, MieError> {
    if order == 0 {
        return Err(MieError::ZeroMultipole);
    }
    let exterior = riccati_bessel(order, size)?;
    let interior = riccati_bessel(order, &Expr::mul([size.clone(), index.clone()]))?;
    Ok(MieMultipole {
        electric: channel(&exterior, &interior, index, permeability),
        magnetic: channel(&exterior, &interior, permeability, index),
    })
}

/// Leading `a_1,b_1` about `x=0`: both through `x³` (remainder `O(x⁵)`),
/// except that for exactly `μ_r=1` the magnetic term is retained through
/// `x⁵` (remainder `O(x⁷)`). Material contrasts are held fixed and must
/// be away from the quasistatic dipole poles.
pub fn rayleigh_dipoles(
    size: &Expr,
    index: &Expr,
    permeability: &Expr,
) -> Result<RayleighDipoles, MieError> {
    let [electric, magnetic] = polarizabilities(index, permeability)?;
    let minus_i = neg(&imaginary_unit());
    let x_cubed = Expr::pow(size.clone(), 3)?;
    let scale = Expr::mul([fraction(2, 3), minus_i.clone(), x_cubed]);
    let b = if permeability.as_rational().is_some_and(One::is_one) {
        let contrast = Expr::add([square(index)?, Expr::integer(-1)]);
        Expr::mul([
            fraction(1, 45),
            minus_i,
            Expr::pow(size.clone(), 5)?,
            contrast,
        ])
        .with_conditions(permeability.domain_conditions().iter().cloned())
    } else {
        Expr::mul([scale.clone(), magnetic])
    };
    Ok(RayleighDipoles {
        electric: Expr::mul([scale, electric]),
        magnetic: b,
    })
}

/// `Q_sca = (8/3)(α_e² + α_m²)x⁴ + O(x⁶)` for a real lossless sphere,
/// where `α_e=(m²−μ_r)/(m²+2μ_r)` and `α_m=(μ_r−1)/(μ_r+2)`.
pub fn rayleigh_scattering_efficiency(
    size: &Expr,
    index: &Expr,
    permeability: &Expr,
) -> Result<Expr, MieError> {
    let guards = lossless_conditions(size, index, permeability)?;
    let [electric, magnetic] = polarizabilities(index, permeability)?;
    Ok(Expr::mul([
        fraction(8, 3),
        Expr::pow(size.clone(), 4)?,
        Expr::add([square(&electric)?, square(&magnetic)?]),
    ])
    .with_conditions(guards))
}

/// Exact efficiencies normalized by the geometric cross section, for a real
/// positive exterior size and possibly complex material parameters.
/// Complex trigonometric expressions may retain symbolic `Re`/`Im` projections.
/// Sums orders `1..=max_order` and obeys `Q_ext = Q_sca + Q_abs`. No
/// passivity or multipole-truncation error bound is inferred.
pub fn mie_efficiencies(
    max_order: u32,
    size: &Expr,
    index: &Expr,
    permeability: &Expr,
) -> Result<MieEfficiencies, MieError> {
    let guards = positive_conditions([size.clone()], MieError::InvalidSize)?;
    let [re, im, scattering, absorption] =
        weighted_sums(max_order, size, index, permeability, channel_powers)?;
    let re = re.with_conditions(guards.iter().cloned());
    let im = im.with_conditions(guards.iter().cloned());
    let scale = Expr::mul([Expr::integer(2), Expr::pow(size.clone(), -2)?]).with_conditions(guards);
    Ok(MieEfficiencies {
        forward: [
            Expr::mul([fraction(1, 2), re.clone()]),
            Expr::mul([fraction(1, 2), im]),
        ],
        extinction: Expr::mul([scale.clone(), re]),
        scattering: Expr::mul([scale.clone(), scattering]),
        absorption: Expr::mul([scale, absorption]),
    })
}

/// Certifies the finite lossless optical theorem for orders `1..=max_order`
/// (an empty sum is allowed). This is not a multipole-truncation error bound.
pub fn lossless_optical_theorem(
    max_order: u32,
    size: &Expr,
    index: &Expr,
    permeability: &Expr,
) -> Result<LosslessOpticalTheorem, MieError> {
    let guards = lossless_conditions(size, index, permeability)?;
    let [real, imaginary] = weighted_sums(max_order, size, index, permeability, unitary_parts)?;
    let real = real.with_conditions(guards.iter().cloned());
    let imaginary = imaginary.with_conditions(guards);
    let forward = [
        Expr::mul([fraction(1, 2), real.clone()]),
        Expr::mul([fraction(1, 2), imaginary]),
    ];
    let efficiency = Expr::mul([Expr::integer(2), real, Expr::pow(size.clone(), -2)?]);
    Ok(LosslessOpticalTheorem {
        forward,
        efficiency,
    })
}

impl RiccatiBessel {
    /// Regular solution and its argument derivative, `(ψ_n, ψ′_n)`.
    pub fn regular(&self) -> (&Expr, &Expr) {
        (&self.psi, &self.psi_prime)
    }

    /// Irregular solution and its argument derivative, `(η_n, η′_n)`.
    pub fn irregular(&self) -> (&Expr, &Expr) {
        (&self.eta, &self.eta_prime)
    }

    /// Outgoing solution and its argument derivative, `(ξ_n, ξ′_n)`.
    pub fn outgoing(&self) -> (Expr, Expr) {
        (
            complex(&self.psi, &self.eta),
            complex(&self.psi_prime, &self.eta_prime),
        )
    }
}

impl MieMultipole {
    /// Exact electric Mie coefficient `a_n`.
    pub fn electric(&self) -> Result<Expr, MieError> {
        Ok(amplitude(&self.electric)?)
    }

    /// Exact magnetic Mie coefficient `b_n`.
    pub fn magnetic(&self) -> Result<Expr, MieError> {
        Ok(amplitude(&self.magnetic)?)
    }
}

impl RayleighDipoles {
    /// The leading electric dipole amplitude `a_1`.
    pub fn electric(&self) -> &Expr {
        &self.electric
    }

    /// The leading magnetic dipole amplitude `b_1`.
    pub fn magnetic(&self) -> &Expr {
        &self.magnetic
    }
}

impl MieEfficiencies {
    /// Real and imaginary parts of `S(0) = Σ_n (2n+1)(a_n+b_n)/2`.
    pub fn forward_amplitude(&self) -> &[Expr; 2] {
        &self.forward
    }

    /// The extinction efficiency `4 Re S(0)/x²`.
    pub fn extinction(&self) -> &Expr {
        &self.extinction
    }

    /// The scattering efficiency `2 Σ_n (2n+1)(|a_n|²+|b_n|²)/x²`.
    pub fn scattering(&self) -> &Expr {
        &self.scattering
    }

    /// The absorption efficiency, summed as `Re(c)−|c|²` per coefficient `c`.
    /// It may be negative for active media.
    pub fn absorption(&self) -> &Expr {
        &self.absorption
    }
}

impl LosslessOpticalTheorem {
    /// Real and imaginary parts of the forward amplitude `S(0)`.
    pub fn forward_amplitude(&self) -> &[Expr; 2] {
        &self.forward
    }

    /// The common exact efficiency `Q_ext = Q_sca`.
    pub fn efficiency(&self) -> &Expr {
        &self.efficiency
    }
}

// The coefficient is A/(A+iB), with real A and B in the lossless case.
#[derive(Clone, Debug, Eq, PartialEq)]
struct Channel {
    numerator: Expr,
    irregular: Expr,
}

fn weighted_sums<const N: usize>(
    max_order: u32,
    size: &Expr,
    index: &Expr,
    permeability: &Expr,
    project: impl Fn(&Channel) -> Result<[Expr; N], ExprError> + Sync,
) -> Result<[Expr; N], MieError> {
    check_order(max_order)?;
    let term = |n| -> Result<[Expr; N], MieError> {
        let multipole = mie_multipole(n, size, index, permeability)?;
        let mut electric = project(&multipole.electric)?;
        let magnetic = project(&multipole.magnetic)?;
        let weight = Expr::integer(2 * n + 1);
        for (electric, magnetic) in electric.iter_mut().zip(magnetic) {
            *electric = Expr::mul([weight.clone(), Expr::add([electric.clone(), magnetic])]);
        }
        Ok(electric)
    };
    let orders = 1..=max_order;
    let terms = if max_order >= 8 {
        orders
            .into_par_iter()
            .map(term)
            .collect::<Vec<_>>()
            .into_iter()
            .collect::<Result<Vec<_>, _>>()?
    } else {
        orders.map(term).collect::<Result<Vec<_>, _>>()?
    };
    let mut sums = std::array::from_fn(|_| Vec::with_capacity(terms.len()));
    for term in terms {
        for (sum, component) in sums.iter_mut().zip(term) {
            sum.push(component);
        }
    }
    Ok(sums.map(Expr::add))
}

fn check_order(order: u32) -> Result<(), MieError> {
    if order > 128 {
        return Err(MieError::OrderLimit(order));
    }
    Ok(())
}

fn rotate(p: Expr, q: Expr, sine: &Expr, cosine: &Expr) -> [Expr; 2] {
    [
        Expr::add([
            Expr::mul([p.clone(), cosine.clone()]),
            Expr::mul([Expr::integer(-1), q.clone(), sine.clone()]),
        ]),
        Expr::add([Expr::mul([p, sine.clone()]), Expr::mul([q, cosine.clone()])]),
    ]
}

fn channel(
    exterior: &RiccatiBessel,
    interior: &RiccatiBessel,
    first: &Expr,
    second: &Expr,
) -> Channel {
    let inner = Expr::mul([first.clone(), interior.psi.clone()]);
    let inner_prime = Expr::mul([
        Expr::integer(-1),
        second.clone(),
        interior.psi_prime.clone(),
    ]);
    let match_at_surface = |radial: &Expr, derivative: &Expr| {
        Expr::add([
            Expr::mul([inner.clone(), derivative.clone()]),
            Expr::mul([inner_prime.clone(), radial.clone()]),
        ])
    };
    Channel {
        numerator: match_at_surface(&exterior.psi, &exterior.psi_prime),
        irregular: match_at_surface(&exterior.eta, &exterior.eta_prime),
    }
}

fn amplitude(channel: &Channel) -> Result<Expr, ExprError> {
    let denominator = complex(&channel.numerator, &channel.irregular);
    Ok(Expr::mul([
        channel.numerator.clone(),
        Expr::pow(denominator, -1)?,
    ]))
}

fn polarizabilities(index: &Expr, permeability: &Expr) -> Result<[Expr; 2], ExprError> {
    let m_squared = square(index)?;
    let contrast = |material: &Expr, reference: &Expr| {
        let numerator = Expr::add([material.clone(), neg(reference)]);
        let denominator = Expr::add([
            material.clone(),
            Expr::mul([Expr::integer(2), reference.clone()]),
        ]);
        Ok(Expr::mul([numerator, Expr::pow(denominator, -1)?]))
    };
    Ok([
        contrast(&m_squared, permeability)?,
        contrast(permeability, &Expr::integer(1))?,
    ])
}

fn lossless_conditions(
    size: &Expr,
    index: &Expr,
    permeability: &Expr,
) -> Result<Vec<DomainCondition>, MieError> {
    // A complex number is nonzero real exactly when its square is real positive.
    positive_conditions(
        [size.clone(), square(index)?, square(permeability)?],
        MieError::InvalidLosslessParameters,
    )
}

fn positive_conditions(
    values: impl IntoIterator<Item = Expr>,
    failure: MieError,
) -> Result<Vec<DomainCondition>, MieError> {
    let mut guards = Vec::new();
    for value in values {
        match value.as_rational() {
            Some(q) if !q.is_positive() => return Err(failure),
            Some(_) => guards.extend(value.domain_conditions().iter().cloned()),
            None => guards.push(DomainCondition::predicate(
                REAL_POSITIVE_DOMAIN_PREDICATE,
                [value],
            )),
        }
    }
    Ok(guards)
}

fn channel_powers(channel: &Channel) -> Result<[Expr; 4], ExprError> {
    let a_re = complex_re(&channel.numerator, None);
    let a_im = complex_im(&channel.numerator, None);
    let b_re = complex_re(&channel.irregular, None);
    let b_im = complex_im(&channel.irregular, None);
    let denominator_re = Expr::add([a_re.clone(), neg(&b_im)]);
    let denominator_im = Expr::add([a_im.clone(), b_re.clone()]);
    let inv_norm = Expr::pow(
        Expr::add([square(&denominator_re)?, square(&denominator_im)?]),
        -1,
    )?;
    let scattering = Expr::add([square(&a_re)?, square(&a_im)?]);
    let absorption = Expr::add([
        Expr::mul([a_im.clone(), b_re.clone()]),
        Expr::mul([Expr::integer(-1), a_re.clone(), b_im.clone()]),
    ]);
    let extinction = Expr::add([
        Expr::mul([a_re.clone(), denominator_re]),
        Expr::mul([a_im.clone(), denominator_im]),
    ]);
    let imaginary = neg(&Expr::add([
        Expr::mul([a_re, b_re]),
        Expr::mul([a_im, b_im]),
    ]));
    Ok([extinction, imaginary, scattering, absorption]
        .map(|part| Expr::mul([part, inv_norm.clone()])))
}

fn unitary_parts(channel: &Channel) -> Result<[Expr; 2], ExprError> {
    let a_squared = square(&channel.numerator)?;
    let inv_norm = Expr::pow(
        Expr::add([a_squared.clone(), square(&channel.irregular)?]),
        -1,
    )?;
    // Re(A/(A+iB)) and |A/(A+iB)|² both reduce to A²/(A²+B²).
    Ok([
        Expr::mul([a_squared, inv_norm.clone()]),
        Expr::mul([
            Expr::integer(-1),
            channel.numerator.clone(),
            channel.irregular.clone(),
            inv_norm,
        ]),
    ])
}

fn fraction(numerator: i64, denominator: i64) -> Expr {
    Expr::from_normalized_rational(BigRational::new(numerator.into(), denominator.into()))
}

fn square(x: &Expr) -> Result<Expr, ExprError> {
    Expr::pow(x.clone(), 2)
}

fn neg(x: &Expr) -> Expr {
    Expr::mul([Expr::integer(-1), x.clone()])
}

fn imaginary_unit() -> Expr {
    Expr::exact_constant(ExactConstant::ImaginaryUnit)
}

fn complex(real: &Expr, imaginary: &Expr) -> Expr {
    Expr::add([
        real.clone(),
        Expr::mul([imaginary_unit(), imaginary.clone()]),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs_core::expand;

    #[test]
    fn riccati_bessel_recurrence_and_derivatives_are_exact() {
        let z = Expr::symbol("z");
        let order_zero = riccati_bessel(0, &z).unwrap();
        assert_eq!(order_zero.regular(), (&sin(&z), &cos(&z)));
        assert_eq!(order_zero.irregular(), (&neg(&cos(&z)), &sin(&z)));
        let order_one = riccati_bessel(1, &z).unwrap();
        let inv_z = Expr::pow(z.clone(), -1).unwrap();
        assert_eq!(
            *order_one.regular().0,
            Expr::add([Expr::mul([inv_z.clone(), sin(&z)]), neg(&cos(&z))])
        );
        assert_eq!(
            *order_one.irregular().0,
            Expr::add([neg(&Expr::mul([inv_z.clone(), cos(&z)])), neg(&sin(&z))])
        );
        for n in 1..=5 {
            let previous = riccati_bessel(n - 1, &z).unwrap();
            let current = riccati_bessel(n, &z).unwrap();
            let next = riccati_bessel(n + 1, &z).unwrap();
            for (prev, (value, derivative), following) in [
                (previous.regular().0, current.regular(), next.regular().0),
                (
                    previous.irregular().0,
                    current.irregular(),
                    next.irregular().0,
                ),
            ] {
                let recurrence = Expr::add([
                    Expr::mul([Expr::integer(2 * n + 1), inv_z.clone(), value.clone()]),
                    neg(prev),
                ]);
                assert_exact_equal(&recurrence, following);
                assert_exact_equal(&symrs::diff(value, "z").unwrap(), derivative);
            }
        }
    }

    #[test]
    fn no_material_contrast_gives_zero_multipoles() {
        let x = Expr::symbol("x");
        let one = Expr::integer(1);
        for n in [1, 2, 5] {
            let m = mie_multipole(n, &x, &one, &one).unwrap();
            assert!(m.electric().unwrap().is_zero());
            assert!(m.magnetic().unwrap().is_zero());
        }
        let certificate = lossless_optical_theorem(8, &x, &one, &one).unwrap();
        assert!(certificate.efficiency().is_zero());
        assert!(certificate.forward_amplitude().iter().all(Expr::is_zero));
        assert_eq!(
            mie_multipole(0, &x, &one, &one),
            Err(MieError::ZeroMultipole)
        );
        assert_eq!(riccati_bessel(129, &x), Err(MieError::OrderLimit(129)));
        assert!(matches!(
            riccati_bessel(1, &Expr::integer(0)),
            Err(MieError::Expression(_))
        ));
    }

    #[test]
    fn rayleigh_expansion_recovers_known_coefficients_and_full_mie_limit() {
        let x = Expr::symbol("x");
        let m = Expr::integer(2);
        let mu = Expr::integer(1);
        let result = rayleigh_dipoles(&x, &m, &mu).unwrap();
        let x_power = |power| Expr::pow(x.clone(), power).unwrap();
        let expected_e = Expr::mul([fraction(-1, 3), imaginary_unit(), x_power(3)]);
        let expected_b = Expr::mul([fraction(-1, 15), imaginary_unit(), x_power(5)]);
        assert_eq!(result.electric(), &expected_e);
        assert_eq!(result.magnetic(), &expected_b);
        assert_eq!(
            rayleigh_scattering_efficiency(&x, &m, &mu)
                .unwrap()
                .without_conditions(),
            Expr::mul([fraction(2, 3), x_power(4)]),
        );
        for mu in [1, 2] {
            let mode = mie_multipole(1, &x, &m, &Expr::integer(mu)).unwrap();
            let x_small = 0.04_f64;
            let [_, electric_im] = unitary_parts(&mode.electric).unwrap();
            assert!(
                (evaluate(&electric_im, x_small) / x_small.powi(3)
                    + if mu == 1 { 1.0 / 3.0 } else { 1.0 / 6.0 })
                .abs()
                    < 5e-4
            );
            let [_, magnetic_im] = unitary_parts(&mode.magnetic).unwrap();
            let (power, coefficient) = if mu == 1 {
                (5, -1.0 / 15.0)
            } else {
                (3, -1.0 / 6.0)
            };
            assert!(
                (evaluate(&magnetic_im, x_small) / x_small.powi(power) - coefficient).abs() < 5e-4
            );
        }
    }

    #[test]
    fn optical_theorem_is_guarded_and_agrees_with_independent_dipole_scattering() {
        let x = Expr::symbol("x");
        let m = 1.5_f64;
        let x_val = 0.8_f64;
        let cert = lossless_optical_theorem(1, &x, &fraction(3, 2), &Expr::integer(1)).unwrap();
        assert!(cert.efficiency().domain_conditions().iter().any(|guard| {
            guard == &DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [x.clone()])
        }));
        let [re, im] = cert.forward_amplitude();
        let re = evaluate(re, x_val);
        let im = evaluate(im, x_val);
        let psi = |z: f64| z.sin() / z - z.cos();
        let eta = |z: f64| -z.cos() / z - z.sin();
        let psi_derivative = |z: f64| z.sin() - psi(z) / z;
        let eta_derivative = |z: f64| -z.cos() - eta(z) / z;
        let inner = m * x_val;
        let (a, b) = (
            m * psi(inner) * psi_derivative(x_val) - psi_derivative(inner) * psi(x_val),
            m * psi(inner) * eta_derivative(x_val) - psi_derivative(inner) * eta(x_val),
        );
        let (c, d) = (
            psi(inner) * psi_derivative(x_val) - m * psi_derivative(inner) * psi(x_val),
            psi(inner) * eta_derivative(x_val) - m * psi_derivative(inner) * eta(x_val),
        );
        let scattering =
            6.0 / x_val.powi(2) * ((a / a.hypot(b)).powi(2) + (c / c.hypot(d)).powi(2));
        assert!((evaluate(cert.efficiency(), x_val) - scattering).abs() < 1e-14);
        assert!((4.0 * re / x_val.powi(2) - scattering).abs() < 1e-14);
        assert!((im + 1.5 * (a * b / (a * a + b * b) + c * d / (c * c + d * d))).abs() < 1e-14);
        assert_eq!(
            lossless_optical_theorem(1, &Expr::integer(-1), &fraction(3, 2), &Expr::integer(1)),
            Err(MieError::InvalidLosslessParameters),
        );
    }

    #[test]
    fn optical_theorem_reduction_is_an_exact_polynomial_identity() {
        let [a, b] = ["A", "B"].map(Expr::symbol);
        let channel = Channel {
            numerator: a.clone(),
            irregular: b.clone(),
        };
        let [real, imaginary] = unitary_parts(&channel).unwrap();
        let determinant = Expr::add([square(&a).unwrap(), square(&b).unwrap()]);
        assert!(
            real.domain_conditions()
                .contains(&DomainCondition::NonZero(determinant.clone()))
        );
        let real_scaled = Expr::mul([real.clone(), determinant.clone()]);
        let imaginary_scaled = Expr::mul([imaginary, determinant.clone()]);
        assert_exact_equal(&real_scaled, &square(&a).unwrap());
        let norm_scaled = Expr::add([
            square(&real_scaled).unwrap(),
            square(&imaginary_scaled).unwrap(),
        ]);
        let residual = Expr::add([norm_scaled, neg(&Expr::mul([real_scaled, determinant]))]);
        // The cross-multiplied identity is polynomial on the certified nonzero domain.
        assert!(
            symrs_algebra::Polynomial::from_expr(&residual.without_conditions())
                .unwrap()
                .is_zero()
        );
    }

    #[test]
    fn absorbing_sphere_has_nonzero_absorption_and_exact_efficiency_balance() {
        let x = Expr::integer(1);
        let index = complex(&fraction(3, 2), &fraction(1, 10));
        let efficiencies = mie_efficiencies(1, &x, &index, &Expr::integer(1)).unwrap();
        assert_exact_equal(
            efficiencies.extinction(),
            &Expr::add([
                efficiencies.scattering().clone(),
                efficiencies.absorption().clone(),
            ]),
        );
        assert_exact_equal(
            efficiencies.extinction(),
            &Expr::mul([
                Expr::integer(4),
                efficiencies.forward_amplitude()[0].clone(),
            ]),
        );

        let (a, b) = (1.5_f64, 0.1_f64);
        let replacements = [
            ("Re", sin(&index), a.sin() * b.cosh()),
            ("Im", sin(&index), a.cos() * b.sinh()),
            ("Re", cos(&index), a.cos() * b.cosh()),
            ("Im", cos(&index), -a.sin() * b.sinh()),
        ]
        .map(|(head, argument, value)| {
            (
                Expr::apply(head, [argument]),
                Expr::from_normalized_rational(BigRational::from_float(value).unwrap()),
            )
        });
        let numeric = symrs_core::AlgebraicRewrite
            .rewrite(
                efficiencies.absorption(),
                &CartesianTrigFixture(replacements),
            )
            .unwrap();
        let absorption = symrs::compile(&numeric, [] as [&str; 0])
            .unwrap()
            .eval_point_f64(&[])
            .unwrap();
        assert!(absorption > 0.1 && absorption < 1.0, "Qabs = {absorption}");
    }

    fn assert_exact_equal(left: &Expr, right: &Expr) {
        let difference = expand(&Expr::add([left.clone(), neg(right)])).unwrap();
        assert!(difference.is_zero(), "exact residual: {difference}");
    }

    struct CartesianTrigFixture([(Expr, Expr); 4]);

    impl symrs_core::RewriteRule for CartesianTrigFixture {
        fn apply(&self, expr: &Expr) -> Option<Expr> {
            self.0
                .iter()
                .find(|(old, _)| old == expr)
                .map(|(_, new)| new.clone())
        }
    }

    fn evaluate(expression: &Expr, x: f64) -> f64 {
        symrs::compile(&expression.without_conditions(), ["x"])
            .unwrap()
            .eval_point_f64(&[x])
            .unwrap()
    }
}
