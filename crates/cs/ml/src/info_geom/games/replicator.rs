//! Replicator dynamics and a certified strict relative-entropy Lyapunov domain.

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs::{Expr, exp, ln};

use super::super::finite::kl_term;
use super::domain::{GameError, is_distribution, matrix_shape, validate_rationals};

/// A single-population matrix game. The payoff to action `i` against population
/// strategy `x` is `(A x)_i`. The matrix need not equal its transpose.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReplicatorGame {
    payoffs: Vec<Vec<BigRational>>,
}

/// A Lyapunov function `D(p || x)` with fixed interior rest point `p`.
/// Construction checks that the payoff quadratic form is strictly negative on
/// nonzero simplex tangents. The derivative is evaluated on the open simplex,
/// where the logarithms in relative entropy are finite.
#[derive(Clone, Debug)]
pub struct RelativeEntropyLyapunov<'a> {
    game: &'a ReplicatorGame,
    reference: &'a [BigRational],
}

/// An exact entropic online mirror-descent step and its KL-change bound.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EntropicMirrorDescentStep {
    strategy: Vec<Expr>,
    potential_change: Expr,
    upper_bound: BigRational,
}

impl EntropicMirrorDescentStep {
    /// Returns the new strategy, in the same action order as the input.
    pub fn strategy(&self) -> &[Expr] {
        &self.strategy
    }

    /// Returns `D(reference || updated) - D(reference || input)` exactly.
    pub fn potential_change(&self) -> &Expr {
        &self.potential_change
    }

    /// Returns a rational upper bound on the exact potential change.
    /// A nonpositive bound certifies nonincrease; a negative bound certifies
    /// strict decrease. A positive bound does not determine the sign.
    pub fn potential_change_upper_bound(&self) -> &BigRational {
        &self.upper_bound
    }
}

impl ReplicatorGame {
    /// Constructs the game from a square payoff matrix.
    ///
    /// # Errors
    /// Rejects empty, ragged, or nonsquare matrices and invalid ratios.
    pub fn new(payoffs: Vec<Vec<BigRational>>) -> Result<Self, GameError> {
        let (rows, columns) = matrix_shape(&payoffs)?;
        if rows != columns {
            return Err(GameError::NonSquarePayoffs);
        }
        Ok(Self { payoffs })
    }

    /// Evaluates `dx_i/dt = x_i ((A x)_i - xᵀ A x)` on the closed simplex.
    /// This is continuous-time mirror descent with the negative-entropy mirror
    /// map and instantaneous linear loss vector `-Ax`. This does not describe
    /// a discrete mirror-descent step.
    ///
    /// # Errors
    /// Rejects states that are not probability vectors of the game’s dimension.
    pub fn field(&self, x: &[BigRational]) -> Result<Vec<BigRational>, GameError> {
        if !is_distribution(x, self.payoffs.len()) {
            return Err(GameError::InvalidStrategy);
        }
        let payoffs = self.payoffs_at(x);
        let average = dot(x, &payoffs);
        Ok(x.iter()
            .zip(payoffs)
            .map(|(p, payoff)| p * (payoff - &average))
            .collect())
    }

    /// Certifies `D(reference || x)` for this replicator flow. The reference
    /// must have full support and give all actions equal payoffs. The symmetric
    /// part of `A` must be negative definite on `sum(z) = 0`, tested exactly by
    /// elimination in the basis `e_i - e_last`.
    ///
    /// # Errors
    /// Rejects invalid or boundary references, non-rest points, and games that
    /// do not meet the strict tangent-space definiteness condition.
    pub fn relative_entropy_lyapunov<'a>(
        &'a self,
        reference: &'a [BigRational],
    ) -> Result<RelativeEntropyLyapunov<'a>, GameError> {
        if !is_interior_distribution(reference, self.payoffs.len()) {
            return Err(GameError::InvalidStrategy);
        }
        let payoffs = self.payoffs_at(reference);
        if payoffs[1..].iter().any(|payoff| payoff != &payoffs[0]) {
            return Err(GameError::NonStationaryReference);
        }
        if !self.is_strictly_dissipative() {
            return Err(GameError::NotStrictlyDissipative);
        }
        Ok(RelativeEntropyLyapunov {
            game: self,
            reference,
        })
    }

    fn payoffs_at(&self, x: &[BigRational]) -> Vec<BigRational> {
        self.payoffs.iter().map(|row| dot(row, x)).collect()
    }

    fn is_strictly_dissipative(&self) -> bool {
        let last = self.payoffs.len() - 1;
        let a = &self.payoffs;
        let tangent = |i: usize, j: usize| &a[i][j] - &a[i][last] - &a[last][j] + &a[last][last];
        let gram: Vec<_> = (0..last)
            .map(|i| (0..last).map(|j| -tangent(i, j) - tangent(j, i)).collect())
            .collect();
        is_positive_definite(gram)
    }
}

impl RelativeEntropyLyapunov<'_> {
    /// Returns the exact symbolic relative entropy `∑ᵢ reference_i ln(reference_i / x_i)`.
    ///
    /// # Errors
    /// Rejects states outside the open simplex of the game’s dimension.
    pub fn value(&self, x: &[BigRational]) -> Result<Expr, GameError> {
        if !is_interior_distribution(x, self.reference.len()) {
            return Err(GameError::InvalidStrategy);
        }
        Ok(Expr::add(
            self.reference
                .iter()
                .zip(x)
                .map(|(p, q)| kl_term(&p.reduced(), q)),
        ))
    }

    /// Takes one entropic online mirror-descent step at rational interior `x`,
    /// using the linear loss `g = -A x` evaluated at that state. The update is
    /// `x_i exp(-η g_i) / Z`, with learning rate `η = step_size` and the sum of
    /// these unnormalized weights as `Z`.
    ///
    /// The exact KL change is `η <g,reference> + ln Z`. Hoeffding’s bound gives
    /// `η <g,reference-x> + (η (max(g)-min(g)))² / 8`. Both are invariant
    /// under a common shift of the losses. This is a one-step bound, not a
    /// general claim of monotonicity or support for iterating symbolic states.
    ///
    /// # Errors
    /// Rejects states outside the open simplex, invalid ratio representations,
    /// and nonpositive step sizes.
    pub fn mirror_descent_step(
        &self,
        x: &[BigRational],
        step_size: &BigRational,
    ) -> Result<EntropicMirrorDescentStep, GameError> {
        if !is_interior_distribution(x, self.reference.len()) {
            return Err(GameError::InvalidStrategy);
        }
        validate_rationals([step_size])?;
        if !step_size.is_positive() {
            return Err(GameError::NonpositiveStepSize);
        }

        let payoffs = self.game.payoffs_at(x);
        let highest = payoffs.iter().max().expect("nonempty action set");
        let lowest = payoffs.iter().min().expect("nonempty action set");
        let range = highest - lowest;
        if range.is_zero() {
            return Ok(EntropicMirrorDescentStep {
                strategy: x
                    .iter()
                    .map(|p| Expr::from_normalized_rational(p.reduced()))
                    .collect(),
                potential_change: Expr::integer(0),
                upper_bound: BigRational::ZERO,
            });
        }

        let shifted_losses: Vec<_> = payoffs.iter().map(|payoff| highest - payoff).collect();
        let (strategy, log_normalizer) = entropic_update(x, &shifted_losses, step_size);
        let reference_loss = dot(self.reference, &shifted_losses);
        let potential_change =
            Expr::from_normalized_rational(step_size * &reference_loss) + log_normalizer;
        let scaled_range = step_size * range;
        let upper_bound = step_size * (reference_loss - dot(x, &shifted_losses))
            + &scaled_range * &scaled_range / BigRational::from_integer(8.into());
        Ok(EntropicMirrorDescentStep {
            strategy,
            potential_change,
            upper_bound,
        })
    }

    /// Returns the exact time derivative of `D(reference || x)` at `x`.
    /// With `z = x - reference`, this is `zᵀ A x = zᵀ A z`: it vanishes at
    /// the reference and is strictly negative elsewhere in the open simplex.
    ///
    /// # Errors
    /// Rejects states outside the open simplex of the game’s dimension.
    pub fn derivative(&self, x: &[BigRational]) -> Result<BigRational, GameError> {
        if !is_interior_distribution(x, self.reference.len()) {
            return Err(GameError::InvalidStrategy);
        }
        Ok(x.iter()
            .zip(self.reference)
            .zip(self.game.payoffs_at(x))
            .map(|((probability, reference), payoff)| (probability - reference) * payoff)
            .sum())
    }
}

fn entropic_update(
    x: &[BigRational],
    shifted_losses: &[BigRational],
    step_size: &BigRational,
) -> (Vec<Expr>, Expr) {
    let weights: Vec<_> = x
        .iter()
        .zip(shifted_losses)
        .map(|(p, loss)| {
            let mass = Expr::from_normalized_rational(p.reduced());
            if loss.is_zero() {
                mass
            } else {
                mass * exp(Expr::from_normalized_rational(-step_size * loss))
            }
        })
        .collect();
    let normalizer = Expr::add(weights.iter().cloned());
    let inverse = normalizer
        .pow_i64(-1)
        .expect("sum of positive entropic weights is nonzero");
    let strategy = weights
        .into_iter()
        .map(|weight| weight * &inverse)
        .collect();
    (strategy, ln(normalizer))
}

fn is_interior_distribution(x: &[BigRational], size: usize) -> bool {
    is_distribution(x, size) && x.iter().all(Signed::is_positive)
}

fn dot(x: &[BigRational], y: &[BigRational]) -> BigRational {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

fn is_positive_definite(mut gram: Vec<Vec<BigRational>>) -> bool {
    for pivot in 0..gram.len() {
        let (processed, trailing) = gram.split_at_mut(pivot + 1);
        let leader = &processed[pivot];
        let diagonal = &leader[pivot];
        if !diagonal.is_positive() {
            return false;
        }
        for (i, row) in trailing.iter_mut().enumerate() {
            let i = pivot + 1 + i;
            let factor = &leader[i] / diagonal;
            for (entry, coefficient) in row[i..].iter_mut().zip(&leader[i..]) {
                *entry -= &factor * coefficient;
            }
        }
    }
    true
}
