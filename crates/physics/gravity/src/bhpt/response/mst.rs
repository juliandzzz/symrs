//! Quadratic low-frequency expansion of the ingoing MST hypergeometric series.

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_core::Expr;

use super::{Coefficient, KerrMode, ResponseError, Spin, q};

/// Ingoing Mano–Suzuki–Takasugi solution through `ε²`, where `ε = 2Mω`.
///
/// Let `x = (r - r₊)/(r₊ - r₋)`, `w = -spin`, `κ = sqrt(1 - χ²)`,
/// and `τ = (ε - mχ)/κ`. The Boyer–Lindquist radial mode is
/// `exp(-iεκx) x^(-w - i(ε+τ)/2) (1+x)^(i(ε-τ)/2) p(x)`.
/// The returned horizon series is for `p`, analytic at `x = 0`, not the prefactor.
#[derive(Clone, Debug)]
pub struct MstExpansion {
    mode: KerrMode,
    kappa_squared: BigRational,
    m_chi: BigRational,
    nu2: BigRational,
    weights: [Jet; 5],
}

/// Solves the MST three-term recurrence through second order in `ε`.
///
/// Uses the ingoing series and angular eigenvalue of Mano, Suzuki and
/// Takasugi, [arXiv:gr-qc/9603020](https://arxiv.org/abs/gr-qc/9603020),
/// Eqs. (1.3), (2.1)–(2.14), (5.5) and (5.7)–(5.10). The central
/// matching equation fixes `ν`; `a₀ = 1` fixes the overall amplitude.
///
/// # Errors
/// Requires rational spin and `ell >= 3` or the gravitational quadrupole.
/// Smaller modes require resolving extra negative-index resonances.
pub fn mst_low_frequency(mode: &KerrMode) -> Result<MstExpansion, ResponseError> {
    if mode.ell < 3 && !(mode.ell == 2 && mode.spin == Spin::Gravitational) {
        return Err(ResponseError::MstLowMultipole);
    }
    let ell = i64::from(mode.ell);
    let weight = -i64::from(mode.spin as u32);
    let chi = mode
        .chi
        .as_rational()
        .ok_or(ResponseError::MstSymbolicSpin)?;
    let m_chi = chi * q(mode.m);
    let kappa_squared = BigRational::one() - chi * chi;
    let angular_diagonal = q(ell) * q(ell + 1);
    let angular_linear = &m_chi * q(weight * weight) / &angular_diagonal;
    let beta0 = |n| q(n) * q(n + 2 * ell + 1);
    let beta1 = |n: i64| {
        let t = ell + n;
        &angular_linear - &m_chi * q(weight * weight) / (q(t) * q(t + 1))
    };
    let alpha = |n| coupling(ell + n + 1, weight, 1, &m_chi);
    let gamma = |n| coupling(ell + n, -weight, -1, &m_chi);
    let [a_minus_two, a_minus_one] = branch(
        [beta0(-1), beta1(-1)],
        beta0(-2),
        alpha(-1),
        alpha(-2),
        &kappa_squared,
    );
    let [a_two, a_one] = branch(
        [beta0(1), beta1(1)],
        beta0(2),
        gamma(1),
        gamma(2),
        &kappa_squared,
    );

    // At ell=2, w=-2, alpha_{-1} loses its O(ε) and O(ε²)
    // terms. The exceptional deeper negative-index weights therefore
    // cannot feed into this order (MST §5, counting via L_{-2}).
    let mut outer_correction = alpha(0)[0].product(&a_one[1], &kappa_squared);
    outer_correction.add_assign(&gamma(0)[0].product(&a_minus_one[1], &kappa_squared));
    debug_assert!(outer_correction.im_over_kappa.is_zero());
    let eigenvalue2 =
        (chi * chi / q(4)) * (angular_h(ell + 1, weight, mode.m) - angular_h(ell, weight, mode.m));
    let nu2 = (eigenvalue2 - q(2) - q(weight * weight) / angular_diagonal - outer_correction.re)
        / q(2 * ell + 1);
    let weights = [
        a_minus_two,
        a_minus_one,
        constant(BigRational::one()),
        a_one,
        a_two,
    ];
    Ok(MstExpansion {
        mode: mode.clone(),
        kappa_squared,
        m_chi,
        nu2,
        weights,
    })
}

impl MstExpansion {
    /// Coefficient of `ε²` in `ν = ell + ν₂ ε² + O(ε³)`.
    pub fn nu2(&self) -> &BigRational {
        &self.nu2
    }

    /// MST weights `(n, [a[n,0], a[n,1], a[n,2]])` in order `-2..=2`.
    /// All other weights vanish to this order for the supported modes.
    pub fn weights(&self) -> impl ExactSizeIterator<Item = (i32, [Expr; 3])> + '_ {
        [-2, -1, 0, 1, 2]
            .into_iter()
            .zip(self.weights.iter().map(|jet| self.expression(jet)))
    }

    /// Coefficients of `p(x)` from `x^0` to `x^radial_order`, inclusive.
    /// Each coefficient contains the exact orders `[ε⁰, ε¹, ε²]`.
    ///
    /// Uses the defining series of `₂F₁(n+ν+1-iτ, -n-ν-iτ;
    /// 1-w-iε-iτ; -x)` for each MST weight. This is a local horizon
    /// expansion (`|x| < 1`), not an infinity connection or a flux.
    pub fn horizon_series(&self, radial_order: u32) -> Vec<[Expr; 3]> {
        let kappa_squared = &self.kappa_squared;
        let minus_i_tau = [
            Coefficient {
                re: BigRational::zero(),
                im_over_kappa: &self.m_chi / kappa_squared,
            },
            Coefficient {
                re: BigRational::zero(),
                im_over_kappa: -kappa_squared.recip(),
            },
            Coefficient::default(),
        ]
        .map(HorizonCoefficient::from);
        let mut c = minus_i_tau.clone();
        c[0].base.re = q(1 + i64::from(self.mode.spin as u32));
        c[1].radical.im_over_kappa = -kappa_squared.recip();
        let mut terms = self
            .weights
            .clone()
            .map(|jet| jet.map(HorizonCoefficient::from));
        let mut sum = Vec::new();
        for j in 0..=i64::from(radial_order) {
            let mut coefficient: HorizonJet = Default::default();
            for term in &terms {
                for (total, contribution) in coefficient.iter_mut().zip(term) {
                    total.add_assign(contribution);
                }
            }
            sum.push(coefficient.map(|value| value.to_expr(&self.mode.kappa)));
            if j == i64::from(radial_order) {
                break;
            }
            let inverse = reciprocal(&c, kappa_squared);
            for (n, term) in (-2..=2).zip(&mut terms) {
                let t = i64::from(self.mode.ell) + n;
                let mut a = minus_i_tau.clone();
                let mut b = minus_i_tau.clone();
                a[0].base.re = q(j + t + 1);
                b[0].base.re = q(j - t);
                a[2].base.re = self.nu2.clone();
                b[2].base.re = -&self.nu2;
                let numerator = multiply(&a, &b, kappa_squared);
                let ratio = multiply(&numerator, &inverse, kappa_squared);
                let scale = q(-1) / q(j + 1);
                *term = multiply(term, &ratio, kappa_squared).map(|value| value.scale(&scale));
            }
            c[0].base.re += BigRational::one();
        }
        sum
    }

    fn expression(&self, jet: &Jet) -> [Expr; 3] {
        std::array::from_fn(|k| jet[k].to_expr(&self.mode.kappa))
    }
}

// α and γ have no constant term. At ε², ν can be replaced by ell in both.
fn coupling(t: i64, spin_shift: i64, sign: i64, m_chi: &BigRational) -> [Coefficient; 2] {
    let scale = q(t + spin_shift).pow(2) / (q(t) * q(2 * t + sign));
    [
        Coefficient {
            re: m_chi * &scale,
            im_over_kappa: q(sign * t) * &scale,
        },
        Coefficient::real(-scale),
    ]
}

fn branch(
    [beta1, beta1_linear]: [BigRational; 2],
    beta2: BigRational,
    [coupling1, coupling1_quadratic]: [Coefficient; 2],
    [coupling2, _]: [Coefficient; 2],
    kappa_squared: &BigRational,
) -> [Jet; 2] {
    let inverse_beta1 = -beta1.recip();
    let linear = coupling1.scale(&inverse_beta1);
    let mut quadratic = coupling1_quadratic;
    quadratic.add_assign(&linear.scale(&beta1_linear));
    let quadratic = quadratic.scale(&inverse_beta1);
    let outer = coupling2
        .product(&linear, kappa_squared)
        .scale(&-beta2.recip());
    [
        [Coefficient::default(), Coefficient::default(), outer],
        [Coefficient::default(), linear, quadratic],
    ]
}

// H(ell) in the spin-weighted spheroidal eigenvalue (MST Eq. (1.4)).
fn angular_h(ell: i64, weight: i64, m: i32) -> BigRational {
    let ell_squared = q(ell).pow(2);
    q(2) * (&ell_squared - q(m).pow(2)) * (ell_squared - q(weight * weight)).pow(2)
        / (q(2 * ell - 1) * q(ell).pow(3) * q(2 * ell + 1))
}

// The MST recurrence weights, unlike the radial hypergeometric coefficients, lie in Q(iκ).
type Jet = [Coefficient; 3];

fn constant(value: BigRational) -> Jet {
    [
        Coefficient::real(value),
        Coefficient::default(),
        Coefficient::default(),
    ]
}

// The radial denominators contain both iτ and iε. The exact coefficient
// algebra therefore keeps both parts of base + κ*radical over Q(iκ).
#[derive(Clone, Debug, Default)]
struct HorizonCoefficient {
    base: Coefficient,
    radical: Coefficient,
}

impl From<Coefficient> for HorizonCoefficient {
    fn from(base: Coefficient) -> Self {
        Self {
            base,
            radical: Coefficient::default(),
        }
    }
}

impl HorizonCoefficient {
    fn add_assign(&mut self, rhs: &Self) {
        self.base.add_assign(&rhs.base);
        self.radical.add_assign(&rhs.radical);
    }

    fn scale(&self, factor: &BigRational) -> Self {
        Self {
            base: self.base.scale(factor),
            radical: self.radical.scale(factor),
        }
    }

    fn product(&self, rhs: &Self, kappa_squared: &BigRational) -> Self {
        let mut base = self.base.product(&rhs.base, kappa_squared);
        base.add_assign(
            &self
                .radical
                .product(&rhs.radical, kappa_squared)
                .scale(kappa_squared),
        );
        let mut radical = self.base.product(&rhs.radical, kappa_squared);
        radical.add_assign(&self.radical.product(&rhs.base, kappa_squared));
        Self { base, radical }
    }

    fn to_expr(&self, kappa: &Expr) -> Expr {
        Expr::add([
            self.base.to_expr(kappa),
            Expr::mul([kappa.clone(), self.radical.to_expr(kappa)]),
        ])
    }
}

type HorizonJet = [HorizonCoefficient; 3];

fn multiply(a: &HorizonJet, b: &HorizonJet, kappa_squared: &BigRational) -> HorizonJet {
    let [a0, a1, a2] = a;
    let [b0, b1, b2] = b;
    let mut linear = a0.product(b1, kappa_squared);
    linear.add_assign(&a1.product(b0, kappa_squared));
    let mut quadratic = a0.product(b2, kappa_squared);
    quadratic.add_assign(&a1.product(b1, kappa_squared));
    quadratic.add_assign(&a2.product(b0, kappa_squared));
    [a0.product(b0, kappa_squared), linear, quadratic]
}

fn reciprocal([den0, den1, den2]: &HorizonJet, kappa_squared: &BigRational) -> HorizonJet {
    // The constant hypergeometric denominator is 1-w+j-iτ₀, with
    // positive real part and no bare-i contribution.
    debug_assert!(den0.radical.is_zero());
    let r0 = HorizonCoefficient::from(den0.base.reciprocal(kappa_squared));
    let minus_r0 = r0.scale(&q(-1));
    let r1 = r0
        .product(den1, kappa_squared)
        .product(&minus_r0, kappa_squared);
    let mut r2 = r1.product(den1, kappa_squared);
    r2.add_assign(&r0.product(den2, kappa_squared));
    [r0, r1, r2.product(&minus_r0, kappa_squared)]
}
