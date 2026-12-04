//! Curvature bispectrum conventions, consistency relation, and estimator templates.

use num_rational::BigRational;
use symrs_core::{Expr, ExprError};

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
