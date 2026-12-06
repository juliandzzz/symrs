//! Exact scalar wavefunction coefficients, total-energy poles, and primordial templates.
//!
//! The wavefunction models are tree-level spectators in the spatially flat patch
//! of exact de Sitter. Their specified interactions need not preserve all de
//! Sitter isometries. These are not universal coefficients for a given scalar
//! mass, a bootstrap of spinning exchanges, or correlators of the curvature
//! perturbation. Curvature consistency and templates have their own normalization.

pub mod equal_time;

use num_rational::BigRational;
use symrs_algebra::{Polynomial, RationalFunction, RationalFunctionError};
use symrs_core::{ExactConstant, Expr, ExprError, Symbol};

/// Two concrete cubic spectator models in the Bunch–Davies state.
///
/// In conformal time `η < 0`, `a = -1/(Hη)`. The past contour is tilted into
/// `Im η > 0`, so waves proportional to `exp(i k η)` decay. Coefficients
/// have convention `log Ψ = −Σ ψ_n φ_0^n/n!` with spatial delta functions
/// suppressed and no external power spectra included. In the conformal model
/// the boundary variable is `χ_0 = lim aφ`; in the massless model it is
/// `φ_0 = lim φ`. We remove only local quadratic boundary phases (from the
/// rescaling or the late-time cutoff); the cubic and exchange integrals below
/// are finite without interaction counterterms.
///
/// For the wavefunction singularity/flat-amplitude relation see Goodhew,
/// Jazayeri and Pajer, [arXiv:2009.02898](https://arxiv.org/abs/2009.02898),
/// and Jazayeri, Pajer and Stefanyszyn,
/// [arXiv:2103.08649](https://arxiv.org/abs/2103.08649).
#[derive(Clone, Debug)]
pub enum ScalarInteraction {
    /// A conformally coupled scalar (`m_eff² = 2H²`) with Lorentzian action
    /// `−g ∫dη d³x χ³/3!`, where `χ = aφ`. In terms of `φ`, the cubic
    /// coupling multiplying `sqrt(−g_metric) φ³/3!` is `g/a`, not constant.
    ConformalRescaledCubic { coupling: Expr },
    /// A massless minimally coupled scalar with Lorentzian cubic action
    /// `+g ∫dt d³x a³ (∂_t φ)³/3! = +g ∫dη d³x a (∂_η φ)³/3!`.
    /// The interaction selects the flat-slicing time. Take `H > 0` and
    /// nonzero wavenumbers; this construction does not quantize the homogeneous
    /// zero mode of the massless field.
    MasslessTimeDerivativeCubic { coupling: Expr, hubble: Expr },
}

impl ScalarInteraction {
    /// Three-point coefficient at tree level, with `E = k1 + k2 + k3`.
    ///
    /// The inputs are wavenumber magnitudes in the physical region. The result
    /// also gives their rational continuation; triangle closure is not checked.
    ///
    /// # Errors
    /// Returns an expression error for a vanishing `E` or a vanishing massless `H`.
    pub fn psi3(&self, momenta: [&Expr; 3]) -> Result<Expr, ExprError> {
        let total = momenta.into_iter().sum::<Expr>();
        match self {
            Self::ConformalRescaledCubic { coupling } => coupling.div(&total),
            Self::MasslessTimeDerivativeCubic { coupling, hubble } => {
                // η = i z gives K = (1 + kz)e^(−kz), K′ = −k² z e^(−kz).
                // The rotated vertex is g K′_1 K′_2 K′_3/(Hz).
                let product = momenta.into_iter().product::<Expr>();
                Ok(-2 * coupling.div(hubble)? * (&product * &product) * total.pow_i64(-3)?)
            }
        }
    }

    /// Four-point exchange coefficient in the partition `left | right`.
    ///
    /// Here `s = |k_left,1 + k_left,2|` denotes the magnitude of the **vector**
    /// sum; it is not the sum of magnitudes. Write `A = k1 + k2`,
    /// `B = k3 + k4`, `E = A+B`, `L = A+s`, `R = B+s`. No independent
    /// quartic operator is included. In the derivative model the same exchange
    /// includes the coincident-time distribution from differentiating the
    /// Green function; `s = 0` is understood only as an analytic soft limit.
    /// Scalar momentum-closure constraints are not checked.
    ///
    /// # Errors
    /// Returns an expression error if `E`, `L`, or `R` is identically zero.
    pub fn psi4_exchange_channel(
        &self,
        left: [&Expr; 2],
        right: [&Expr; 2],
        s: &Expr,
    ) -> Result<Expr, ExprError> {
        let a = left[0] + left[1];
        let b = right[0] + right[1];
        let total = &a + &b;
        let l = a + s;
        let r = b + s;
        let coefficient = match self {
            Self::ConformalRescaledCubic { coupling } => {
                // Integrating [e^(−s|z−z′|) − e^(−s(z+z′))]/(2s)
                // against e^(−Az−Bz′) gives 1/(E L R).
                -(coupling * coupling).div(&(total * l * r))?
            }
            Self::MasslessTimeDerivativeCubic { coupling, .. } => {
                let product = Expr::mul(left.into_iter().chain(right).cloned());
                let kernel = massless_exchange_kernel(&total, &l, &r, s)?;
                coupling * coupling * (&product * &product) * kernel
            }
        };
        Ok(coefficient)
    }

    /// Sum over the three exchange partitions with internal wavenumbers in
    /// order `[s_12|34, s_13|24, s_14|23]`.
    ///
    /// # Errors
    /// Returns the first error from [`Self::psi4_exchange_channel`].
    pub fn psi4_exchange(
        &self,
        [k1, k2, k3, k4]: [&Expr; 4],
        [s12, s13, s14]: [&Expr; 3],
    ) -> Result<Expr, ExprError> {
        Ok(Expr::add([
            self.psi4_exchange_channel([k1, k2], [k3, k4], s12)?,
            self.psi4_exchange_channel([k1, k3], [k2, k4], s13)?,
            self.psi4_exchange_channel([k1, k4], [k2, k3], s14)?,
        ]))
    }

    /// Stripped flat-space cubic amplitude `M` (diagram equals `i M`),
    /// in an all-incoming `exp(+i ωt)` convention with `ω3 = −ω1 − ω2`.
    ///
    /// For nonzero coupling and generic energies, the conformal leading pole
    /// is order 1 with coefficient `−M`; the derivative-model leading pole is
    /// order 3 with coefficient `−2i (ω1 ω2 ω3) M/H`. The factors come from
    /// the early-time boundary modes and the common-time integral.
    #[must_use]
    pub fn flat_space_cubic_amplitude(&self, [w1, w2]: [&Expr; 2]) -> Expr {
        match self {
            Self::ConformalRescaledCubic { coupling } => -coupling,
            Self::MasslessTimeDerivativeCubic { coupling, .. } => {
                let w3 = -(w1 + w2);
                -Expr::exact_constant(ExactConstant::ImaginaryUnit) * coupling * w1 * w2 * w3
            }
        }
    }

    /// Stripped flat-space exchange amplitude for the `12 | 34` partition.
    ///
    /// All energies are incoming and signed, `ω4 = −ω1 − ω2 − ω3`. The
    /// Lorentzian propagator denominator is `(ω1+ω2)²−s²`, with the on-pole
    /// prescription suppressed. As `E → 0` at generic fixed other coordinates,
    /// the wavefunction has coefficient `−M` at order 1 (conformal), or
    /// `−24 (ω1 ω2 ω3 ω4) M` at order 5 (massless derivative).
    ///
    /// # Errors
    /// Returns an expression error if the propagator denominator is identically zero.
    pub fn flat_space_exchange_channel_amplitude(
        &self,
        [w1, w2, w3]: [&Expr; 3],
        s: &Expr,
    ) -> Result<Expr, ExprError> {
        let a = w1 + w2;
        let a2 = &a * &a;
        let propagator = &a2 - s * s;
        let numerator = match self {
            Self::ConformalRescaledCubic { coupling } => -(coupling * coupling),
            Self::MasslessTimeDerivativeCubic { coupling, .. } => {
                let w4 = -(a + w3);
                -(coupling * coupling) * w1 * w2 * w3 * w4 * a2
            }
        };
        numerator.div(&propagator)
    }
}

fn massless_exchange_kernel(total: &Expr, l: &Expr, r: &Expr, s: &Expr) -> Result<Expr, ExprError> {
    // For D = −∂_z[(Hz)^−2 ∂_z] + s²/(Hz)², the Dirichlet inverse is
    // G = (H²/2s³) [K(z_<) − J(z_<)] K(z_>), J(z) = (1 − sz)e^(sz).
    // ∂_z∂_z′G has a jump contribution H² z² δ(z−z′), and away from the
    // diagonal equals −H² s² zz′ times the conformal Green function.
    // The rotated massless quadratic action has operator −D, so the exchange
    // sign is positive for the delta term. With the two vertex weights, the
    // full kernel is 24/E⁵ − s² ∂_A²∂_B²[1/(E L R)].
    // Put the derivatives over their common denominator, using L+R and LR
    // to collect terms related by exchanging the two vertices.
    let lr = l * r;
    let sum = l + r;
    let e2 = total * total;
    let jet = &e2 * (&e2 + total * &sum + &sum * &sum) + 3 * total * &lr * sum + 6 * &lr * &lr;
    let numerator = 24 * lr.pow_i64(3)? - 4 * s * s * jet;
    Ok(numerator * total.pow_i64(-5)? * lr.pow_i64(-3)?)
}

/// Leading Laurent term `coefficient / E^order` along `E = 0`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TotalEnergyPole {
    order: u32,
    coefficient: Expr,
}

impl TotalEnergyPole {
    /// Positive order of the pole, not necessarily one.
    #[must_use]
    pub const fn order(&self) -> u32 {
        self.order
    }

    /// Coefficient at the leading negative power of total energy.
    #[must_use]
    pub const fn coefficient(&self) -> &Expr {
        &self.coefficient
    }
}

/// Extracts the leading Laurent pole of a rational expression in an independent
/// coordinate `E`. Use e.g. `k_n = E − Σ_{i<n} k_i` **before** constructing a
/// diagram, and hold the other coordinates (including internal wavenumbers) fixed.
///
/// Writing the function as `P/Q`, the smallest exponents of `E` in the two
/// polynomials give the order and the ratio of their corresponding coefficients
/// gives the leading coefficient. This accounts for cancellations before deciding
/// the order, rather than counting denominators in individual terms. `None`
/// denotes regularity at a generic point of `E = 0`. Coincident partial-energy
/// poles can be approached by choosing a separate specialization before this call.
/// The algorithm uses rational-function (meromorphic) semantics, not pointwise
/// evaluation or retention of removable holes. It does not handle logarithmic
/// branch points, non-integer powers, or other non-rational terms.
///
/// # Errors
/// Fails if `expression` is outside the rational fragment or conversion to the
/// exact rational-function field fails (for example due to exponent overflow).
pub fn leading_total_energy_pole(
    expression: &Expr,
    energy: &Symbol,
) -> Result<Option<TotalEnergyPole>, RationalFunctionError> {
    let rational = RationalFunction::from_expr_algebraic(expression)?;
    let numerator = rational.numerator();
    let denominator = rational.denominator();
    let numerator_index = numerator.variables().binary_search(energy).ok();
    let denominator_index = denominator.variables().binary_search(energy).ok();
    let Some(n) = valuation(numerator, numerator_index) else {
        return Ok(None);
    };
    let d =
        valuation(denominator, denominator_index).ok_or(RationalFunctionError::ZeroDenominator)?;
    if d <= n {
        return Ok(None);
    }
    let leading_num = coefficient_at(numerator, numerator_index, n)?;
    let leading_den = coefficient_at(denominator, denominator_index, d)?;
    Ok(Some(TotalEnergyPole {
        order: d - n,
        coefficient: leading_num.div(&leading_den)?,
    }))
}

fn valuation(polynomial: &Polynomial, energy_index: Option<usize>) -> Option<u32> {
    polynomial
        .terms()
        .map(|(powers, _)| power_at(powers, energy_index))
        .min()
}

fn coefficient_at(
    polynomial: &Polynomial,
    energy_index: Option<usize>,
    degree: u32,
) -> Result<Expr, ExprError> {
    let mut terms = Vec::new();
    for (powers, rational) in polynomial {
        if power_at(powers, energy_index) != degree {
            continue;
        }
        let mut term = Expr::from_normalized_rational(rational.clone());
        for (index, (&power, symbol)) in powers.iter().zip(polynomial.variables()).enumerate() {
            if Some(index) != energy_index && power != 0 {
                term *= Expr::pow(Expr::symbol(symbol.name()), power)?;
            }
        }
        terms.push(term);
    }
    Ok(Expr::add(terms))
}

fn power_at(powers: &[u32], index: Option<usize>) -> u32 {
    index.map_or(0, |i| powers[i])
}

/// Primordial bispectrum templates in the curvature convention
/// `B_local = (6/5) f_NL (P1 P2 + P2 P3 + P3 P1)`.
///
/// `P_i` denotes the dimensional power spectrum `P_ζ(k_i)`, not the
/// dimensionless spectrum `k_i³ P_ζ(k_i)/(2π²)`. These are fitting templates,
/// not universally exact inflationary bispectra. “Orthogonal” names the
/// conventional template, not exact orthogonality under arbitrary inner products.
/// See Senatore, Smith and Zaldarriaga,
/// [arXiv:0905.3746](https://arxiv.org/abs/0905.3746), and Planck 2018 IX,
/// [arXiv:1905.05697](https://arxiv.org/abs/1905.05697).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BispectrumTemplate {
    /// Local template, enhanced in the squeezed limit for nearly scale-invariant power.
    Local,
    /// Equilateral template.
    Equilateral,
    /// Conventional orthogonal template.
    Orthogonal,
}

impl BispectrumTemplate {
    /// Evaluates the stripped template at these positive dimensional powers,
    /// without approximating its rational powers. All three are normalized to
    /// `B(P,P,P) = (18/5) f_NL P²`.
    ///
    /// # Errors
    /// Propagates an expression error if an exact power cannot be formed.
    pub fn evaluate(self, f_nl: &Expr, [p1, p2, p3]: [&Expr; 3]) -> Result<Expr, ExprError> {
        let pair_sum = p1 * p2 + p2 * p3 + p3 * p1;
        let (mixed_weight, product_weight) = match self {
            Self::Local => return Ok(rational(6, 5) * f_nl * pair_sum),
            Self::Equilateral => (1, 2),
            Self::Orthogonal => (3, 8),
        };

        let third = BigRational::new(1.into(), 3.into());
        let [a, b, c] = [
            Expr::pow_rational(p1.clone(), third.clone())?,
            Expr::pow_rational(p2.clone(), third.clone())?,
            Expr::pow_rational(p3.clone(), third)?,
        ];
        let a2 = &a * &a;
        let b2 = &b * &b;
        let c2 = &c * &c;
        let product = &a2 * &b2 * &c2;
        let mixed =
            p1 * (&b2 * &c + &b * &c2) + p2 * (&c2 * &a + &c * &a2) + p3 * (&a2 * &b + &a * &b2);
        let shape = mixed_weight * (mixed - pair_sum) - product_weight * product;
        Ok(rational(18, 5) * f_nl * shape)
    }
}

/// Leading squeezed bispectrum of an adiabatic attractor single-clock mode in
/// the Bunch–Davies state: `B_ζ(q,k,|k+q|) → (1−n_s(k)) P_ζ(q) P_ζ(k)` in the
/// sense of the leading soft term (`q/k → 0`). `n_s−1` is the logarithmic
/// derivative of `k³ P_ζ(k)` with respect to `k`.
///
/// The long mode acts as a spatial dilation; the identity does not compute
/// finite-soft terms or follow for a generic spectator, non-attractor,
/// multi-source or excited-state model. See Maldacena,
/// [arXiv:astro-ph/0210603](https://arxiv.org/abs/astro-ph/0210603).
#[must_use]
pub fn maldacena_squeezed_bispectrum(
    long_power: &Expr,
    short_power: &Expr,
    short_spectral_index: &Expr,
) -> Expr {
    (1 - short_spectral_index) * long_power * short_power
}

/// Local-template amplitude matching the leading squeezed consistency relation:
/// `f_NL^local = (5/12)(1−n_s)`, where `P_long ≫ P_short`.
#[must_use]
pub fn maldacena_squeezed_local_f_nl(short_spectral_index: &Expr) -> Expr {
    rational(5, 12) * (1 - short_spectral_index)
}

fn rational(numerator: i64, denominator: i64) -> Expr {
    Expr::from_normalized_rational(BigRational::new(numerator.into(), denominator.into()))
}

#[cfg(test)]
mod tests {
    use symrs_algebra::RationalFunction;
    use symrs_core::{ExactConstant, Expr, Symbol, int, rat, sym};

    use super::*;

    #[test]
    fn cubic_matches_direct_half_line_integrals() {
        let [k1, k2, k3] = [1, 2, 2].map(int);
        let conformal = conformal(3);
        let massless = massless(3, 2);
        // The integrands are 3 e^(−5z) and −24 z² e^(−5z), respectively.
        assert_eq!(conformal.psi3([&k1, &k2, &k3]), rat(3, 5));
        assert_eq!(massless.psi3([&k1, &k2, &k3]), rat(-48, 125));
    }

    #[test]
    fn exchange_matches_ordered_integrals_and_has_finite_soft_internal_limit() {
        let [k1, k2, k3, k4] = [1, 2, 3, 4].map(int);
        let massless = massless(3, 2);
        let left = [&k1, &k2];
        let right = [&k3, &k4];
        // A=3, B=7, E=10, L=5, R=9. Splitting the bulk exponential on either
        // The undifferentiated conformal Dirichlet integral gives −g²/(E L R).
        assert_eq!(
            conformal(3).psi4_exchange_channel(left, right, &int(2)),
            rat(-1, 50)
        );
        // side of z=z′ gives Σ_x=5,9 [24/(E⁵x) + 12/(E⁴x²) + 4/(E³x³)].
        // The image gives 4/(5³·9³), and the jump gives 24/E⁵.
        assert_eq!(
            massless.psi4_exchange_channel(left, right, &int(2)),
            rat(79408, 140625),
        );
        // At s=0 the analytically continued nonlocal term vanishes, but not the jump.
        assert_eq!(
            massless.psi4_exchange_channel(left, right, &int(0)),
            rat(3888, 3125),
        );
    }

    #[test]
    fn crossing_sum_is_invariant_under_the_same_relabeling_of_external_and_internal_legs() {
        let [k1, k2, k3, k4, s12, s13, s14] = [1, 2, 3, 4, 2, 3, 4].map(int);
        for model in [conformal(3), massless(3, 2)] {
            let original = model.psi4_exchange([&k1, &k2, &k3, &k4], [&s12, &s13, &s14]);
            let permuted = model.psi4_exchange([&k1, &k3, &k2, &k4], [&s13, &s12, &s14]);
            assert_eq!(original, permuted);
        }
    }

    #[test]
    fn total_energy_algorithm_accounts_for_cancellation_and_removable_holes() {
        let symbol = Symbol::new("E");
        let energy = sym("E");
        let a = sym("A");
        let cubic = energy.pow_i64(3).unwrap();
        let first = int(1).div(&(&cubic * (&a + &energy))).unwrap();
        let second = int(1).div(&(&cubic * &a)).unwrap();
        let pole = leading_total_energy_pole(&(first - second), &symbol)
            .unwrap()
            .expect("a double pole remains after cancellation");
        assert_eq!(pole.order(), 2);
        assert_rational_equal(pole.coefficient(), &(-a.pow_i64(-2).unwrap()));
        let regular = (&energy * &a).div(&energy).unwrap();
        assert_eq!(leading_total_energy_pole(&regular, &symbol).unwrap(), None);
        assert_eq!(leading_total_energy_pole(&int(0), &symbol).unwrap(), None);
        assert!(leading_total_energy_pole(&Expr::log_abs(energy), &symbol).is_err());
    }

    #[test]
    fn total_energy_poles_match_flat_space_exchange_in_both_models() {
        let [w1, w2, w3, s] = [1, 2, -2, 2].map(int);
        let energy = sym("E");
        let k4 = &energy - 1;
        let p = Symbol::new("E");
        for (model, order, amplitude, residue) in [
            (conformal(3), 1, rat(-9, 5).unwrap(), rat(9, 5).unwrap()),
            (
                massless(3, 2),
                5,
                rat(-324, 5).unwrap(),
                rat(31104, 5).unwrap(),
            ),
        ] {
            let wave = model
                .psi4_exchange_channel([&w1, &w2], [&w3, &k4], &s)
                .unwrap();
            let pole = leading_total_energy_pole(&wave, &p).unwrap().unwrap();
            assert_eq!(pole.order(), order);
            assert_eq!(pole.coefficient(), &residue);
            assert_eq!(
                model.flat_space_exchange_channel_amplitude([&w1, &w2, &w3], &s),
                Ok(amplitude)
            );
        }
    }

    #[test]
    fn total_energy_poles_match_flat_space_cubics_in_both_models() {
        let [w1, w2] = [1, 2].map(int);
        let k3 = sym("E") - 3;
        let energy = Symbol::new("E");
        let imag = Expr::exact_constant(ExactConstant::ImaginaryUnit);
        for (model, order, amplitude, residue) in [
            (conformal(3), 1, int(-3), int(3)),
            (massless(3, 2), 3, 18 * imag, int(-108)),
        ] {
            let wave = model.psi3([&w1, &w2, &k3]).unwrap();
            let pole = leading_total_energy_pole(&wave, &energy).unwrap().unwrap();
            assert_eq!(pole.order(), order);
            assert_eq!(pole.coefficient(), &residue);
            assert_eq!(model.flat_space_cubic_amplitude([&w1, &w2]), amplitude);
        }
    }

    #[test]
    fn derivative_exchange_has_an_image_subtracted_partial_energy_pole() {
        let [k1, k3, k4, s] = [1, 2, 3, 2].map(int);
        let k2 = sym("L") - 3;
        let wave = massless(3, 2)
            .psi4_exchange_channel([&k1, &k2], [&k3, &k4], &s)
            .unwrap();
        let pole = leading_total_energy_pole(&wave, &Symbol::new("L"))
            .unwrap()
            .unwrap();
        // At L=0, the L^(-3) part is −2s g²(k1 k2 k3 k4)² (E^(-3)−R^(-3)).
        let expected = int(-4 * 9 * 324) * (rat(1, 27).unwrap() - rat(1, 343).unwrap());
        assert_eq!(pole.order(), 3);
        assert_eq!(pole.coefficient(), &expected);
    }

    #[test]
    fn curvature_templates_agree_at_equilateral_but_differ_on_a_squeezed_triangle() {
        let [one, thousand] = [1, 1000].map(int);
        // P(k) ∝ k⁻³, evaluated at (q,k,k) with q/k=1/10.
        for (template, squeezed) in [
            (BispectrumTemplate::Local, rat(12006, 5)),
            (BispectrumTemplate::Equilateral, rat(342, 5)),
            (BispectrumTemplate::Orthogonal, rat(-2574, 5)),
        ] {
            assert_eq!(template.evaluate(&one, [&one, &one, &one]), rat(18, 5));
            assert_eq!(template.evaluate(&one, [&thousand, &one, &one]), squeezed);
        }
    }

    #[test]
    fn curvature_templates_include_all_six_mixed_monomials_on_a_scalene_triangle() {
        let [a, b, c] = [8, 27, 64].map(int);
        let f = int(1);
        for (model, expected) in [
            (BispectrumTemplate::Local, rat(14736, 5)),
            (BispectrumTemplate::Equilateral, Ok(int(1008))),
            (BispectrumTemplate::Orthogonal, rat(-5616, 5)),
        ] {
            assert_eq!(model.evaluate(&f, [&a, &b, &c]), expected);
            assert_eq!(model.evaluate(&f, [&c, &a, &b]), expected);
        }
    }

    #[test]
    fn numeric_points_on_energy_and_flat_propagator_poles_are_rejected() {
        let [a, b, c, zero, s] = [1, 2, -3, 0, 3].map(int);
        for model in [conformal(3), massless(3, 2)] {
            assert!(model.psi3([&a, &b, &c]).is_err());
            assert!(
                model
                    .psi4_exchange_channel([&a, &b], [&c, &zero], &s)
                    .is_err()
            );
            assert!(
                model
                    .flat_space_exchange_channel_amplitude([&a, &b, &c], &s)
                    .is_err()
            );
        }
    }

    #[test]
    fn squeezed_consistency_uses_curvature_normalization_and_vanishes_for_scale_invariance() {
        let [long, short] = [1000, 2].map(int);
        let tilt = rat(24, 25).unwrap();
        assert_eq!(maldacena_squeezed_bispectrum(&long, &short, &tilt), int(80));
        assert_eq!(maldacena_squeezed_local_f_nl(&tilt), rat(1, 60).unwrap());
        assert!(maldacena_squeezed_bispectrum(&long, &short, &int(1)).is_zero());
    }

    fn conformal(coupling: i64) -> ScalarInteraction {
        ScalarInteraction::ConformalRescaledCubic {
            coupling: int(coupling),
        }
    }

    fn massless(coupling: i64, hubble: i64) -> ScalarInteraction {
        ScalarInteraction::MasslessTimeDerivativeCubic {
            coupling: int(coupling),
            hubble: int(hubble),
        }
    }

    fn assert_rational_equal(lhs: &Expr, rhs: &Expr) {
        assert_eq!(
            RationalFunction::from_expr_algebraic(lhs).unwrap(),
            RationalFunction::from_expr_algebraic(rhs).unwrap(),
        );
    }
}
