//! Scalar tree diagrams evaluated with the late-time Dirichlet bulk Green function.

use symrs_core::{ExactConstant, Expr, ExprError};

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
