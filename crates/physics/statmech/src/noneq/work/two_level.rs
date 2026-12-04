use std::collections::{BTreeMap, btree_map::Entry};

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_core::Expr;

use super::{WorkError, divide_by_positive, exp_rational, validate_beta};

/// Two-point-measurement work for a driven two-level quantum system.
///
/// The endpoint spectra are `(0, initial_gap)` and `(0, final_gap)`,
/// with states labeled in that order even for signed or zero gaps. The
/// thermally isolated drive is specified by the probability of changing labels under its
/// two-state unitary. By unitarity the transition probabilities are `p` for
/// either flip and `1 - p` for either stay. The reverse unitary transposes
/// this transition matrix, and the reverse initial Gibbs state uses the
/// final gap of the forward protocol.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TwoLevelDrive {
    beta: BigRational,
    initial_gap: BigRational,
    final_gap: BigRational,
    flip: BigRational,
}

/// Exact finite work distribution with Boltzmann-weighted probability masses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TwoLevelWork {
    partition: ExponentialSum,
    masses: BTreeMap<BigRational, ExponentialSum>,
}

impl TwoLevelDrive {
    /// Constructs a protocol at positive inverse temperature.
    ///
    /// # Errors
    /// Returns [`WorkError`] for nonpositive `beta` or a flip probability
    /// outside the closed unit interval.
    pub fn new(
        beta: BigRational,
        initial_gap: BigRational,
        final_gap: BigRational,
        flip: BigRational,
    ) -> Result<Self, WorkError> {
        validate_beta(&beta)?;
        if flip.is_negative() || flip > BigRational::one() {
            return Err(WorkError::InvalidFlipProbability);
        }
        Ok(Self {
            beta,
            initial_gap,
            final_gap,
            flip,
        })
    }

    /// Enumerates the forward transitions with initial Gibbs probabilities.
    #[must_use]
    pub fn forward(&self) -> TwoLevelWork {
        self.distribution(&self.initial_gap, &self.final_gap)
    }

    /// Enumerates the time-reversed transitions starting from terminal Gibbs probabilities.
    #[must_use]
    pub fn reverse(&self) -> TwoLevelWork {
        self.distribution(&self.final_gap, &self.initial_gap)
    }

    /// Returns the endpoint partition-function ratio `Z_final / Z_initial`.
    #[must_use]
    pub fn partition_ratio(&self) -> Expr {
        self.partition(&self.final_gap)
            .ratio(&self.partition(&self.initial_gap))
    }

    /// Returns `delta_F = -log(Z_final / Z_initial) / beta`.
    #[must_use]
    pub fn free_energy_change(&self) -> Expr {
        let ratio = self.partition_ratio();
        if ratio == Expr::integer(1) {
            Expr::integer(0)
        } else {
            Expr::from_normalized_rational(-self.beta.recip()) * symrs::ln(ratio)
        }
    }

    /// Checks the Jarzynski identity in both directions. The exponential
    /// work averages are summed over the transitions, then their numerators
    /// are compared to the independently computed endpoint partition sums.
    #[must_use]
    pub fn verify_jarzynski(&self) -> bool {
        let t = -&self.beta;
        self.forward().generating_sum(&t) == self.partition(&self.final_gap)
            && self.reverse().generating_sum(&t) == self.partition(&self.initial_gap)
    }

    /// Checks matching reflected supports and `P_F(w) = exp(beta * (w - delta_F)) P_R(-w)`
    /// symbolically at every atom. Factoring out the endpoint partition sums
    /// leaves an exponent shift of `beta * w` on the unnormalized reverse mass.
    #[must_use]
    pub fn verify_crooks(&self) -> bool {
        let forward = self.forward();
        let reverse = self.reverse();
        forward.masses.len() == reverse.masses.len()
            && forward.masses.iter().all(|(w, f)| {
                reverse
                    .masses
                    .get(&-w)
                    .is_some_and(|r| r.shifted_is(&(&self.beta * w), f))
            })
    }

    fn distribution(&self, start_gap: &BigRational, end_gap: &BigRational) -> TwoLevelWork {
        let zero = BigRational::zero();
        let stay = BigRational::one() - &self.flip;
        let mut masses = BTreeMap::<_, ExponentialSum>::new();
        for (i, start) in [&zero, start_gap].into_iter().enumerate() {
            for (j, end) in [&zero, end_gap].into_iter().enumerate() {
                let transition = if i == j { &stay } else { &self.flip };
                if !transition.is_zero() {
                    masses
                        .entry(end - start)
                        .or_default()
                        .add(-&self.beta * start, transition);
                }
            }
        }
        TwoLevelWork {
            partition: self.partition(start_gap),
            masses,
        }
    }

    fn partition(&self, gap: &BigRational) -> ExponentialSum {
        let mut partition = ExponentialSum::default();
        let one = BigRational::one();
        partition.add(BigRational::zero(), &one);
        partition.add(-&self.beta * gap, &one);
        partition
    }
}

impl TwoLevelWork {
    /// Returns the distinct work values with nonzero mass, in increasing order.
    pub fn support(&self) -> impl ExactSizeIterator<Item = &BigRational> {
        self.masses.keys()
    }

    /// Returns the probability of the specified work value, zero off support.
    #[must_use]
    pub fn probability(&self, work: &BigRational) -> Expr {
        self.masses
            .get(work)
            .map_or_else(|| Expr::integer(0), |sum| sum.ratio(&self.partition))
    }

    /// Returns `E[exp(t W)]` by summing the work probabilities.
    #[must_use]
    pub fn moment_generating_function(&self, t: &BigRational) -> Expr {
        self.generating_sum(t).ratio(&self.partition)
    }

    /// Returns the exact expected work.
    #[must_use]
    pub fn mean(&self) -> Expr {
        self.raw_moment_sum(Clone::clone).ratio(&self.partition)
    }

    /// Returns the exact variance of work.
    #[must_use]
    pub fn variance(&self) -> Expr {
        let z = self.partition.to_expr();
        let first = self.raw_moment_sum(Clone::clone).to_expr();
        let second = self.raw_moment_sum(|w| w * w).to_expr();
        divide_by_positive(second * &z - &first * &first, &z * &z)
    }

    fn generating_sum(&self, t: &BigRational) -> ExponentialSum {
        let mut result = ExponentialSum::default();
        for (work, mass) in &self.masses {
            let shift = t * work;
            for (exponent, coefficient) in &mass.0 {
                result.add(exponent + &shift, coefficient);
            }
        }
        result
    }

    fn raw_moment_sum(&self, weight: impl Fn(&BigRational) -> BigRational) -> ExponentialSum {
        let mut result = ExponentialSum::default();
        for (work, mass) in &self.masses {
            let factor = weight(work);
            for (exponent, coefficient) in &mass.0 {
                result.add(exponent.clone(), &(coefficient * &factor));
            }
        }
        result
    }
}

// Sparse sums of c * exp(x), keyed by exact exponent x, with zero terms omitted.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct ExponentialSum(BTreeMap<BigRational, BigRational>);

impl ExponentialSum {
    fn add(&mut self, exponent: BigRational, coefficient: &BigRational) {
        if coefficient.is_zero() {
            return;
        }
        match self.0.entry(exponent) {
            Entry::Vacant(slot) => {
                slot.insert(coefficient.clone());
            }
            Entry::Occupied(mut slot) => {
                *slot.get_mut() += coefficient;
                if slot.get().is_zero() {
                    slot.remove();
                }
            }
        }
    }

    fn shifted_is(&self, shift: &BigRational, target: &Self) -> bool {
        self.0.len() == target.0.len()
            && self
                .0
                .iter()
                .zip(&target.0)
                .all(|((x, c), (y, d))| x + shift == *y && c == d)
    }

    fn ratio(&self, partition: &Self) -> Expr {
        if self == partition {
            Expr::integer(1)
        } else if self.0.is_empty() {
            Expr::integer(0)
        } else {
            divide_by_positive(self.to_expr(), partition.to_expr())
        }
    }

    fn to_expr(&self) -> Expr {
        Expr::add(
            self.0
                .iter()
                .map(|(x, c)| Expr::from_normalized_rational(c.clone()) * exp_rational(x.clone())),
        )
    }
}
