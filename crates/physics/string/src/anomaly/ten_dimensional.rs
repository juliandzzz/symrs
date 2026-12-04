use num_bigint::BigInt;

use super::polynomial::{q, tangent_ch};
use super::{
    AnomalyError, CharacteristicPolynomial as Poly, GaugeAlgebra, Invariant, TracePower, a_hat,
    l_genus,
};

/// Certificate of a **local** ten-dimensional factorization `I₁₂ = X₄ X₈`.
///
/// This does not certify a Green–Schwarz coupling compatible with supersymmetry
/// or a global string/supergravity model. In particular `U(1)^496` and
/// `E₈ × U(1)^248` factorize here: abelian gauginos are neutral. Their
/// abelian curvature terms in the supersymmetric three-form Bianchi identity
/// are not reproduced by this anomaly polynomial and obstruct the physical
/// Green–Schwarz cancellation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GreenSchwarz10d {
    x4: Poly,
    x8: Poly,
}

impl GreenSchwarz10d {
    pub fn x4(&self) -> &Poly {
        &self.x4
    }
    pub fn x8(&self) -> &Poly {
        &self.x8
    }
}

/// Ten-dimensional `N=1` SUGRA + SYM local anomaly for adjoint gauginos.
/// Positive chirality is chosen for gravitino and gauginos, opposite for
/// the dilatino. Each Majorana–Weyl field carries half the complex index.
pub fn anomaly_polynomial_10d(gauge: &GaugeAlgebra) -> Poly {
    let supergravity = &tangent_ch(10) - &Poly::constant(q(2, 1));
    let fields = &supergravity + &gauge.adjoint_ch();
    (&a_hat() * &fields).homogeneous_part(12).scale(&q(1, 2))
}

/// Checks exact product equality with `X₄ = p₁ − Tr_adj F² / 60`.
///
/// # Errors
/// Returns an error if the gauge dimension is not 496, or if the polynomial
/// fails to factor in the ring of the independent reference invariants.
pub fn certify_green_schwarz_10d(gauge: &GaugeAlgebra) -> Result<GreenSchwarz10d, AnomalyError> {
    let dimension = gauge.dimension();
    if dimension != BigInt::from(496) {
        return Err(AnomalyError::WrongGaugeDimension { dimension });
    }

    let p1 = Poly::invariant(Invariant::P1);
    let p2 = Poly::invariant(Invariant::P2);
    let a = gauge.adjoint_trace(TracePower::Two);
    let c = gauge.adjoint_trace(TracePower::Four);
    let x4 = &p1 - &a.scale(&q(1, 60));
    let grav = &p2.scale(&q(1, 96)) - &(&p1 * &p1).scale(&q(1, 128));
    let mixed = (&p1 * &a).scale(&q(1, 5760));
    let gauge_part = &(&a * &a).scale(&q(1, 345_600)) - &c.scale(&q(1, 1152));
    let x8 = &(&grav + &mixed) + &gauge_part;
    if &x4 * &x8 != anomaly_polynomial_10d(gauge) {
        return Err(AnomalyError::NonFactorizing10d);
    }
    Ok(GreenSchwarz10d { x4, x8 })
}

/// Individual form-degree-twelve indices in type IIB, summed with their chiral signs.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TypeIibAnomaly {
    /// The two positive-chirality Majorana–Weyl gravitini.
    pub gravitini: Poly,
    /// The two negative-chirality Majorana–Weyl dilatini.
    pub dilatini: Poly,
    /// The self-dual field strength of the four-form potential.
    pub self_dual: Poly,
}

impl TypeIibAnomaly {
    pub fn total(&self) -> Poly {
        &(&self.gravitini + &self.dilatini) + &self.self_dual
    }
}

/// Local gravitational anomaly of the chiral massless type IIB fields.
pub fn type_iib_anomaly() -> TypeIibAnomaly {
    let genus = a_hat();
    let gravitino_bundle = &tangent_ch(10) - &Poly::constant(q(1, 1));
    TypeIibAnomaly {
        gravitini: (&genus * &gravitino_bundle).homogeneous_part(12),
        dilatini: genus.homogeneous_part(12).scale(&q(-1, 1)),
        self_dual: l_genus().homogeneous_part(12).scale(&q(-1, 8)),
    }
}
