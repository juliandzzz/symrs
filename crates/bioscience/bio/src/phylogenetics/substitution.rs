use super::DnaMatrix;
use super::spectrum::{decay, identity};
use crate::ScalarDomain;
use std::array::from_fn;
use symrs::{Expr, ExprError, int};
use thiserror::Error;

/// Absolute rates (not normalized to a unit evolutionary clock). Frequency weights
/// are normalized internally; symbolic weights must be positive, rates nonnegative.
#[derive(Clone, Debug)]
pub enum DnaModel {
    /// Each off-diagonal generator entry equals `rate`.
    Jc69 { rate: Expr },
    /// Off-diagonal generator entries, not exchangeabilities.
    K80 {
        transition: Expr,
        transversion: Expr,
    },
    /// F81, with q_ij = exchangeability * pi_j.
    F81 {
        weights: [Expr; 4],
        exchangeability: Expr,
    },
    /// HKY85 transition exchangeability is kappa * transversion.
    Hky85 {
        weights: [Expr; 4],
        kappa: Expr,
        transversion: Expr,
    },
    /// TN93 purine, pyrimidine, and transversion exchangeabilities.
    Tn93 {
        weights: [Expr; 4],
        purine: Expr,
        pyrimidine: Expr,
        transversion: Expr,
    },
    /// GTR symmetric exchangeabilities in AC, AG, AT, CG, CT, GT order.
    Gtr {
        weights: [Expr; 4],
        exchangeabilities: [Expr; 6],
    },
}

/// A time-homogeneous, reversible four-state chain.
#[derive(Clone, Debug)]
pub struct ReversibleDna {
    frequencies: [Expr; 4],
    rates: [Expr; 6],
}

#[derive(Debug, Error)]
pub enum SubstitutionError {
    #[error("base frequency weights must be strictly positive")]
    InvalidWeight,
    #[error("substitution rates must be nonnegative")]
    NegativeRate,
    #[error(transparent)]
    Expression(#[from] ExprError),
}

impl DnaModel {
    pub fn build(self) -> Result<ReversibleDna, SubstitutionError> {
        let uniform = || from_fn(|_| int(1));
        let (mut weights, mut rates) = match self {
            Self::Jc69 { rate } => (uniform(), from_fn(|_| 4 * &rate)),
            Self::K80 {
                transition,
                transversion,
            } => (
                uniform(),
                tn_rates(4 * &transition, 4 * transition, 4 * transversion),
            ),
            Self::F81 {
                weights,
                exchangeability,
            } => (weights, from_fn(|_| exchangeability.clone())),
            Self::Hky85 {
                weights,
                kappa,
                transversion,
            } => {
                let kappa = ScalarDomain::Nonnegative
                    .restrict(&kappa)
                    .ok_or(SubstitutionError::NegativeRate)?;
                let transition = kappa * &transversion;
                (
                    weights,
                    tn_rates(transition.clone(), transition, transversion),
                )
            }
            Self::Tn93 {
                weights,
                purine,
                pyrimidine,
                transversion,
            } => (weights, tn_rates(purine, pyrimidine, transversion)),
            Self::Gtr {
                weights,
                exchangeabilities,
            } => (weights, exchangeabilities),
        };
        for w in &mut weights {
            *w = ScalarDomain::Positive
                .restrict(w)
                .ok_or(SubstitutionError::InvalidWeight)?;
        }
        for r in &mut rates {
            *r = ScalarDomain::Nonnegative
                .restrict(r)
                .ok_or(SubstitutionError::NegativeRate)?;
        }
        let inv_sum = Expr::add(weights.iter().cloned()).pow_i64(-1)?;
        Ok(ReversibleDna {
            frequencies: weights.map(|w| w * &inv_sum),
            rates,
        })
    }
}

impl ReversibleDna {
    pub fn stationary(&self) -> &[Expr; 4] {
        &self.frequencies
    }

    pub fn generator(&self) -> DnaMatrix {
        let mut matrix = from_fn(|_| from_fn(|_| int(0)));
        for ((i, j), rate) in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
            .into_iter()
            .zip(&self.rates)
        {
            matrix[i][j] = rate * &self.frequencies[j];
            matrix[j][i] = rate * &self.frequencies[i];
        }
        for (i, row) in matrix.iter_mut().enumerate() {
            row[i] = -Expr::add(row.iter().cloned());
        }
        matrix
    }

    /// Pair currents pi_i Q_ij - pi_j Q_ji; each vanishes at detailed balance.
    pub fn balance_residuals(&self) -> DnaMatrix {
        let q = self.generator();
        from_fn(|i| from_fn(|j| &self.frequencies[i] * &q[i][j] - &self.frequencies[j] * &q[j][i]))
    }

    /// Stationary expected number of jumps per site, not mismatch probability.
    pub fn expected_substitutions(&self, time: &Expr) -> Expr {
        let q = self.generator();
        -time * Expr::add((0..4).map(|i| &self.frequencies[i] * &q[i][i]))
    }

    /// Exact Laplace transform (s I - Q)^(-1) of the transition kernel for s>0.
    /// This rational representation remains valid at coincident eigenvalues.
    pub fn transition_resolvent(&self, laplace: &Expr) -> Result<DnaMatrix, ExprError> {
        super::spectrum::resolvent(&self.generator(), &self.frequencies, laplace)
    }

    /// Exact transition probabilities. For general GTR use cubic spectral projectors;
    /// rebuild the chain before specializing parameters onto a repeated-root locus.
    pub fn transition(&self, time: &Expr) -> Result<DnaMatrix, ExprError> {
        if time.is_zero() {
            let guards: Vec<_> = self
                .frequencies
                .iter()
                .chain(&self.rates)
                .chain([time])
                .flat_map(|x| x.domain_conditions().iter().cloned())
                .collect();
            return Ok(identity().map(|row| row.map(|x| x.with_conditions(guards.iter().cloned()))));
        }
        let [ac, ag, at, cg, ct, gt] = &self.rates;
        if self.rates.iter().all(|r| r == ac) {
            let e = decay(-time * ac);
            let id = identity();
            return Ok(from_fn(|i| {
                from_fn(|j| &self.frequencies[j] * (1 - &e) + &id[i][j] * &e)
            }));
        }
        if ac == at && ac == cg && ac == gt {
            self.tn_transition(time, ag, ct, ac)
        } else {
            super::spectrum::transition(&self.generator(), &self.frequencies, time)
        }
    }

    fn tn_transition(
        &self,
        time: &Expr,
        ag: &Expr,
        ct: &Expr,
        b: &Expr,
    ) -> Result<DnaMatrix, ExprError> {
        let f = &self.frequencies;
        let masses = [&f[0] + &f[2], &f[1] + &f[3]];
        let inv = [masses[0].pow_i64(-1)?, masses[1].pow_i64(-1)?];
        let between = decay(-time * b);
        let within: [Expr; 2] =
            from_fn(|c| decay(-time * ([ag, ct][c] * &masses[c] + b * &masses[1 - c])));
        Ok(from_fn(|i| {
            from_fn(|j| {
                let mut value = &f[j] * (1 - &between);
                let c = i % 2;
                if c == j % 2 {
                    value += &f[j] * &inv[c] * (&between - &within[c]);
                    if i == j {
                        value += &within[c];
                    }
                }
                value
            })
        }))
    }
}

fn tn_rates(purine: Expr, pyrimidine: Expr, b: Expr) -> [Expr; 6] {
    [b.clone(), purine, b.clone(), b.clone(), pyrimidine, b]
}
