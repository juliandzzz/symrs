//! Exact standard-form Gaussian covariance and reverse-reconciled Holevo information.

use symrs_core::Expr;

use super::{
    ProtocolError, check_input, difference, log2, reciprocal, require_sign, scale, square_root,
    squared,
};

/// Which single quadrature Bob measures with ideal homodyne detection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HomodyneQuadrature {
    /// Position quadrature, the first quadrature of each mode.
    Position,
    /// Momentum quadrature, the second quadrature of each mode.
    Momentum,
}

/// A two-mode covariance in standard form, in units with vacuum variance one.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TwoModeCovariance {
    eigenvalues: [Expr; 2],
    alice_conditional: [Expr; 2],
}

impl TwoModeCovariance {
    /// Builds the covariance with blocks `A = a I₂`, `B = b I₂`,
    /// `C = diag(c_q, c_p)` in the order `(q_A, p_A, q_B, p_B)`.
    ///
    /// Symbolic entries carry the realness and physical covariance conditions
    /// `V > 0` and `ν₋ ≥ 1`. They are not inferred from arbitrary nonrational input.
    ///
    /// # Errors
    /// Rejects oversized inputs or requirements violated by a known rational
    /// quantity (nonphysical local variances, nonpositive covariance, or
    /// violation of the uncertainty principle).
    pub fn new(a: &Expr, b: &Expr, c_q: &Expr, c_p: &Expr) -> Result<Self, ProtocolError> {
        let mut guards = Vec::new();
        for (value, quantity) in [
            (a, "Alice variance"),
            (b, "Bob variance"),
            (c_q, "position correlation"),
            (c_p, "momentum correlation"),
        ] {
            check_input(value, quantity)?;
            guards.extend(value.domain_conditions().iter().cloned());
        }
        let one = Expr::integer(1);
        require_sign(
            &difference(a.clone(), one.clone()),
            false,
            ("Alice variance", "a ≥ 1"),
            &mut guards,
        )?;
        require_sign(
            &difference(b.clone(), one),
            false,
            ("Bob variance", "b ≥ 1"),
            &mut guards,
        )?;

        let correlation_q2 = squared(c_q);
        let correlation_p2 = squared(c_p);
        // A finite complex scalar is real precisely when its square is real and nonnegative.
        require_sign(
            &correlation_q2,
            false,
            ("position correlation", "c_q is real"),
            &mut guards,
        )?;
        require_sign(
            &correlation_p2,
            false,
            ("momentum correlation", "c_p is real"),
            &mut guards,
        )?;
        let ab = Expr::mul([a.clone(), b.clone()]);
        let q_block_det = difference(ab.clone(), correlation_q2);
        let p_block_det = difference(ab, correlation_p2);
        let domain = ("covariance", "V > 0 and ν₋ ≥ 1");
        require_sign(&q_block_det, true, domain, &mut guards)?;
        require_sign(&p_block_det, true, domain, &mut guards)?;

        let determinant = Expr::mul([q_block_det.clone(), p_block_det.clone()]);
        let delta = Expr::add([
            squared(a),
            squared(b),
            Expr::mul([Expr::integer(2), c_q.clone(), c_p.clone()]),
        ]);
        require_sign(
            &difference(delta.clone(), Expr::integer(2)),
            false,
            domain,
            &mut guards,
        )?;
        require_sign(
            &difference(
                Expr::add([determinant.clone(), Expr::integer(1)]),
                delta.clone(),
            ),
            false,
            domain,
            &mut guards,
        )?;

        let eigenvalues = ab_spectrum(delta, determinant)
            .map(|eigenvalue| eigenvalue.with_conditions(guards.iter().cloned()));
        let a_over_b = Expr::mul([a.clone(), reciprocal(b.clone())]);
        let alice_conditional = [q_block_det, p_block_det].map(|block_det| {
            square_root(Expr::mul([a_over_b.clone(), block_det]))
                .with_conditions(guards.iter().cloned())
        });
        Ok(Self {
            eigenvalues,
            alice_conditional,
        })
    }

    /// Returns `[ν₊, ν₋]`, in nonincreasing order.
    pub fn symplectic_eigenvalues(&self) -> &[Expr; 2] {
        &self.eigenvalues
    }

    /// Alice’s conditional symplectic eigenvalue after Bob’s ideal homodyne.
    pub fn conditional_symplectic_eigenvalue(&self, quadrature: HomodyneQuadrature) -> &Expr {
        let index = match quadrature {
            HomodyneQuadrature::Position => 0,
            HomodyneQuadrature::Momentum => 1,
        };
        &self.alice_conditional[index]
    }

    /// Holevo quantity `χ(E:X_B) = S(AB) − S(A|X_B)`, in bits, where `X_B`
    /// is Bob’s classical homodyne outcome.
    ///
    /// Assumes reverse reconciliation, a Gaussian state with Eve purifying
    /// `AB`, and ideal rank-one homodyne on the selected Bob quadrature.
    /// This is not a full key rate or a trusted detector noise model.
    pub fn bob_homodyne_holevo(&self, quadrature: HomodyneQuadrature) -> Expr {
        let [plus, minus] = &self.eigenvalues;
        difference(
            Expr::add([bosonic_entropy(plus), bosonic_entropy(minus)]),
            bosonic_entropy(self.conditional_symplectic_eigenvalue(quadrature)),
        )
    }
}

fn ab_spectrum(delta: Expr, determinant: Expr) -> [Expr; 2] {
    let gap = square_root(difference(squared(&delta), scale(4, 1, determinant)));
    [
        square_root(scale(1, 2, Expr::add([delta.clone(), gap.clone()]))),
        square_root(scale(1, 2, difference(delta, gap))),
    ]
}

fn bosonic_entropy(eigenvalue: &Expr) -> Expr {
    let photons = scale(1, 2, difference(eigenvalue.clone(), Expr::integer(1)));
    if photons.as_rational().is_some_and(num_traits::Zero::is_zero) {
        return photons;
    }
    let one_plus_photons = Expr::add([Expr::integer(1), photons.clone()]);
    difference(
        Expr::mul([one_plus_photons.clone(), log2(&one_plus_photons)]),
        Expr::mul([photons.clone(), log2(&photons)]),
    )
}
