use num_bigint::BigInt;

use super::polynomial::{ch_from_traces, q};
use super::{AnomalyError, CharacteristicPolynomial as Poly, EulerRank, Invariant, TracePower};

/// Compact gauge Lie algebra factors, not choices of global gauge group.
///
/// `SO(n)` uses the vector of dimension `n >= 3`; `SU(n)` the fundamental
/// of dimension `n >= 2`; `Sp(r)` the fundamental of dimension `2r` for rank
/// `r >= 1`. The exceptional reference representations are the minuscule
/// `27` (E6), the minuscule `56` (E7), and the adjoint `248` (E8). `U1`
/// uses the curvature for unit charge as its first trace variable.
///
/// For six-dimensional matter use each nonabelian quadratic reference trace,
/// the cubic trace for `SU(n >= 3)`, and the quartic for `SU(n >= 4)`,
/// `SO(n >= 5)`, and `Sp(r >= 2)`. The oriented Euler generator is independent
/// for `SO(4)`, `SO(6)`, and `SO(8)`; in `SO(4)` replace `tr(F⁴)` by
/// `(tr(F²))²/2 − 4 e²`. All quartics not listed are reducible.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GaugeFactor {
    So(u32),
    Su(u32),
    Sp(u32),
    E6,
    E7,
    E8,
    U1,
}

/// An ordered direct sum of gauge factors; each occurrence keeps its own trace variables.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GaugeAlgebra(Vec<GaugeFactor>);

impl GaugeAlgebra {
    /// The empty direct sum is the trivial gauge algebra.
    ///
    /// # Errors
    /// Returns an error if a classical factor is outside the documented rank range.
    pub fn new(factors: impl Into<Vec<GaugeFactor>>) -> Result<Self, AnomalyError> {
        let factors = factors.into();
        for (index, &factor) in factors.iter().enumerate() {
            if matches!(
                factor,
                GaugeFactor::So(0..=2) | GaugeFactor::Su(0..=1) | GaugeFactor::Sp(0)
            ) {
                return Err(AnomalyError::InvalidGaugeFactor { index });
            }
        }
        Ok(Self(factors))
    }

    pub fn factors(&self) -> &[GaugeFactor] {
        &self.0
    }

    pub fn dimension(&self) -> BigInt {
        self.0.iter().map(|&factor| dimension(factor)).sum()
    }

    /// The trace over the full adjoint, reduced to independent reference traces.
    /// All positive-power abelian adjoint traces and all odd adjoint traces vanish.
    pub fn adjoint_trace(&self, power: TracePower) -> Poly {
        self.0
            .iter()
            .enumerate()
            .fold(Poly::default(), |sum, (index, &factor)| {
                &sum + &adjoint_trace(factor, index, power)
            })
    }

    pub(super) fn adjoint_ch(&self) -> Poly {
        use TracePower::{Four, Six, Two};
        ch_from_traces(
            &self.dimension(),
            &[
                Poly::default(),
                self.adjoint_trace(Two),
                Poly::default(),
                self.adjoint_trace(Four),
                Poly::default(),
                self.adjoint_trace(Six),
            ],
        )
    }

    pub(super) fn supports_matter_invariant(&self, invariant: Invariant) -> bool {
        use EulerRank::{Four as E4, Three as E3, Two as E2};
        use GaugeFactor::{So, Sp, Su, U1};
        use TracePower::{Four, One, Three, Two};
        match invariant {
            Invariant::GaugeTrace { factor, power } => match (self.0.get(factor), power) {
                (Some(U1), One) => true,
                (Some(U1) | None, _) => false,
                (Some(_), Two) => true,
                (Some(Su(3..)), Three) => true,
                (Some(So(5..) | Sp(2..) | Su(4..)), Four) => true,
                _ => false,
            },
            Invariant::GaugeEuler { factor, rank } => matches!(
                (self.0.get(factor), rank),
                (Some(So(4)), E2) | (Some(So(6)), E3) | (Some(So(8)), E4)
            ),
            Invariant::P1 | Invariant::P2 | Invariant::P3 => false,
        }
    }
}

fn dimension(factor: GaugeFactor) -> BigInt {
    match factor {
        GaugeFactor::So(n) => BigInt::from(n) * (n - 1) / 2,
        GaugeFactor::Su(n) => BigInt::from(n) * n - 1,
        GaugeFactor::Sp(r) => BigInt::from(r) * (2 * i64::from(r) + 1),
        GaugeFactor::E6 => 78.into(),
        GaugeFactor::E7 => 133.into(),
        GaugeFactor::E8 => 248.into(),
        GaugeFactor::U1 => 1.into(),
    }
}

// E6 and E7 have no primitive quartic and one primitive sextic. In degrees
// 4 and 6 the reference bases are {t2²} and {t6,t2³}; two Cartan evaluations
// distinguish the sextic basis elements (see the exceptional trace test).
fn adjoint_trace(factor: GaugeFactor, index: usize, power: TracePower) -> Poly {
    use GaugeFactor::{E6, E7, E8, So, Sp, Su, U1};
    use TracePower::{Four, Six, Two};
    let t2 = trace(index, Two);
    let t2_sq = &t2 * &t2;
    match (factor, power) {
        (So(n), Two) => t2.scale(&q(i64::from(n) - 2, 1)),
        (Su(n), Two) => t2.scale(&q(2 * i64::from(n), 1)),
        (Sp(r), Two) => t2.scale(&q(2 * i64::from(r) + 2, 1)),
        (E6, Two) => t2.scale(&q(4, 1)),
        (E7, Two) => t2.scale(&q(3, 1)),
        (E8, Two) => t2,
        (E6, Four) => t2_sq.scale(&q(1, 2)),
        (E7, Four) => t2_sq.scale(&q(1, 6)),
        (E8, Four) => t2_sq.scale(&q(1, 100)),
        (E6, Six) => &trace(index, Six).scale(&q(-6, 1)) + &(&t2_sq * &t2).scale(&q(5, 36)),
        (E7, Six) => &trace(index, Six).scale(&q(-2, 1)) + &(&t2_sq * &t2).scale(&q(5, 288)),
        (E8, Six) => (&t2_sq * &t2).scale(&q(1, 7200)),
        (So(4), Four) => &t2_sq + &euler_squared(index, EulerRank::Two).scale(&q(16, 1)),
        (So(4), Six) => {
            &t2 * &(&t2_sq.scale(&q(1, 2)) + &euler_squared(index, EulerRank::Two).scale(&q(24, 1)))
        }
        (So(6), Six) => {
            let t2_t4 = &t2 * &trace(index, Four);
            let t6 = &sixth_newton(&t2, &t2_t4, &Poly::default())
                + &euler_squared(index, EulerRank::Three).scale(&q(6, 1));
            &t6.scale(&q(-26, 1)) + &t2_t4.scale(&q(15, 1))
        }
        (So(n), Four | Six) => classical_higher_trace(index, power, n / 2, i64::from(n), -1),
        (Sp(r), Four | Six) => classical_higher_trace(index, power, r, 2 * i64::from(r), 1),
        (Su(n), Four | Six) => unitary_higher_trace(index, n, power),
        (U1, _) | (_, TracePower::One | TracePower::Three | TracePower::Five) => Poly::default(),
    }
}

// The SO and Sp adjoints are Λ²V and Sym²V; their difference is the sign of ch(V)(2F).
fn classical_higher_trace(index: usize, power: TracePower, rank: u32, n: i64, sign: i64) -> Poly {
    let t2 = trace(index, TracePower::Two);
    let t4 = if rank == 1 {
        (&t2 * &t2).scale(&q(1, 2))
    } else {
        trace(index, TracePower::Four)
    };
    if power == TracePower::Four {
        return &t4.scale(&q(n + sign * 8, 1)) + &(&t2 * &t2).scale(&q(3, 1));
    }
    let t2_t4 = &t2 * &t4;
    let t6 = match rank {
        1 | 2 => sixth_newton(&t2, &t2_t4, &Poly::default()),
        _ => trace(index, TracePower::Six),
    };
    &t6.scale(&q(n + sign * 32, 1)) + &t2_t4.scale(&q(15, 1))
}

// SU(n) adjoint character is ch(V)(F) ch(V)(−F) − 1.
fn unitary_higher_trace(index: usize, n: u32, power: TracePower) -> Poly {
    let t2 = trace(index, TracePower::Two);
    let t2_sq = &t2 * &t2;
    let t4 = if n <= 3 {
        t2_sq.scale(&q(1, 2))
    } else {
        trace(index, TracePower::Four)
    };
    let coefficient = q(2 * i64::from(n), 1);
    if power == TracePower::Four {
        return &t4.scale(&coefficient) + &t2_sq.scale(&q(6, 1));
    }
    let t3_sq = if n == 2 {
        Poly::default()
    } else {
        let t3 = trace(index, TracePower::Three);
        &t3 * &t3
    };
    let t2_t4 = &t2 * &t4;
    let t6 = if n <= 5 {
        sixth_newton(&t2, &t2_t4, &t3_sq)
    } else {
        trace(index, TracePower::Six)
    };
    &(&t6.scale(&coefficient) + &t2_t4.scale(&q(30, 1))) - &t3_sq.scale(&q(20, 1))
}

fn sixth_newton(t2: &Poly, t2_t4: &Poly, t3_sq: &Poly) -> Poly {
    let t2_cu = &(t2 * t2) * t2;
    &(&t2_t4.scale(&q(3, 4)) - &t2_cu.scale(&q(1, 8))) + &t3_sq.scale(&q(1, 3))
}

fn trace(factor: usize, power: TracePower) -> Poly {
    Poly::invariant(Invariant::GaugeTrace { factor, power })
}

fn euler_squared(factor: usize, rank: EulerRank) -> Poly {
    let euler = Poly::invariant(Invariant::GaugeEuler { factor, rank });
    &euler * &euler
}
