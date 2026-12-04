use std::collections::BTreeMap;

use symrs_core::Expr;
use thiserror::Error;

use crate::index::Index;
use crate::kinematics::Momentum;
use crate::tensor::{TensorError, TensorExpr, TensorFactor, TensorTerm};

use super::{
    TensorReducer, TensorReductionError, metric_factor, pairings, pairs, tensor_sum, visit_subsets,
};

/// One scalar integral multiplied by an external tensor coefficient.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DimensionShiftTerm {
    tensor: TensorExpr,
    dimension_shift: usize,
    propagator_powers: Vec<u32>,
}

impl DimensionShiftTerm {
    /// The external tensor coefficient multiplying the scalar integral.
    pub fn tensor(&self) -> &TensorExpr {
        &self.tensor
    }

    /// The even additive dimension offset relative to the original integral.
    pub fn dimension_shift(&self) -> usize {
        self.dimension_shift
    }

    /// The shifted integral's powers, in the supplied propagator order.
    pub fn propagator_powers(&self) -> &[u32] {
        &self.propagator_powers
    }
}

/// Errors in the one-loop dimension shift.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum DimensionShiftError {
    /// One-loop shifts require exactly one selected integration momentum.
    #[error("one-loop dimension shift requires one integrated momentum, got {0}")]
    LoopCount(usize),
    /// Each propagator needs a shift (possibly zero) and a positive power.
    #[error("dimension shift requires equally many nonempty propagator shifts and powers")]
    PropagatorCount,
    /// A propagator power must be positive.
    #[error("propagator {0} has zero power")]
    ZeroPower(usize),
    /// Raising a propagator power exceeded its representation.
    #[error("raised propagator power at position {0} does not fit in u32")]
    PowerOverflow(usize),
    /// A propagator offset must be external to the integrated loop.
    #[error("propagator {0} uses the integrated momentum as its offset")]
    IntegratedOffset(usize),
    /// Precontracted loop scalars must be given as explicit indexed factors.
    #[error(
        "dimension shift requires loop-independent scalar coefficients; use indexed loop factors"
    )]
    IntegratedCoefficient,
    /// A loop factor did not carry a Lorentz index.
    #[error(transparent)]
    Input(#[from] TensorReductionError),
    /// The external tensor coefficient could not be contracted.
    #[error(transparent)]
    Tensor(#[from] TensorError),
}

impl TensorReducer {
    /// Reduces a one-loop numerator without an external Gram inverse. The supplied
    /// denominators are `(q - r_i)^2 - m_i^2 + i0` (`None` means `r_i=0`), with
    /// the conventional Minkowski measure `d^D q / (i π^(D/2))` at each dimension.
    /// The integrals in the result keep the same routing and masses.
    ///
    /// In the Schwinger Gaussian, each mean slot `r_i` raises propagator `i`
    /// with factor `-ν_i`; each paired slot contributes `-g/2`. Both contribute
    /// one inverse total Schwinger parameter, shifting the dimension by two.
    /// All index contractions in the tensor coefficient use the original `d`.
    /// The method ignores the projection basis, so is valid on singular Gram loci.
    ///
    /// # Errors
    /// Requires one selected loop, positive powers, and explicitly indexed loop
    /// numerators with loop-independent scalar coefficients.
    pub fn reduce_dimension_shifted(
        &self,
        expression: &TensorExpr,
        propagator_shifts: &[Option<Momentum>],
        powers: &[u32],
    ) -> Result<Vec<DimensionShiftTerm>, DimensionShiftError> {
        if self.integrated.len() != 1 {
            return Err(DimensionShiftError::LoopCount(self.integrated.len()));
        }
        let loop_momentum = self.integrated.first().expect("one selected momentum");
        if powers.is_empty() || propagator_shifts.len() != powers.len() {
            return Err(DimensionShiftError::PropagatorCount);
        }
        for (i, (shift, &power)) in propagator_shifts.iter().zip(powers).enumerate() {
            if power == 0 {
                return Err(DimensionShiftError::ZeroPower(i));
            }
            if shift.as_ref() == Some(loop_momentum) {
                return Err(DimensionShiftError::IntegratedOffset(i));
            }
        }
        let vacuum = propagator_shifts.iter().all(Option::is_none);
        let mut integrals = BTreeMap::<_, Vec<_>>::new();
        for term in expression.terms() {
            if term
                .coefficient()
                .free_symbols_iter()
                .any(|symbol| symbol.name() == loop_momentum.name())
            {
                return Err(DimensionShiftError::IntegratedCoefficient);
            }
            let selected = self.select(term)?;
            let indices: Vec<_> = selected.slots.iter().map(|&(_, index)| index).collect();
            let rank = indices.len();
            if vacuum && rank % 2 == 1 {
                continue;
            }
            let min = if vacuum { rank } else { 0 };
            for pairs_count in (min / 2)..=(rank / 2) {
                let dimension_shift = 2 * (rank - pairs_count);
                let covariance =
                    Expr::pow(Expr::rational(-1, 2).expect("valid rational"), pairs_count)
                        .expect("nonnegative power of a constant");
                let coefficient = Expr::mul([term.coefficient().clone(), covariance]);
                let pairings = pairings(2 * pairs_count);
                visit_subsets(rank, 2 * pairs_count, |subset| {
                    let singles: Vec<_> = indices
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &index)| {
                            subset.binary_search(&i).is_err().then_some(index)
                        })
                        .collect();
                    for pairing in &pairings {
                        let mut factors = selected.spectators.clone();
                        factors.extend(
                            pairs(pairing).map(|(i, j)| {
                                metric_factor(indices[subset[i]], indices[subset[j]])
                            }),
                        );
                        assign_shifts(
                            &singles,
                            propagator_shifts,
                            &mut powers.to_vec(),
                            &mut factors,
                            &coefficient,
                            &mut |powers, factors, coefficient| {
                                integrals
                                    .entry((dimension_shift, powers.to_vec()))
                                    .or_default()
                                    .push(TensorExpr::from_term(TensorTerm::new(
                                        coefficient.clone(),
                                        factors.to_vec(),
                                    )));
                            },
                        )?;
                    }
                    Ok::<(), DimensionShiftError>(())
                })?;
            }
        }
        let mut result = Vec::new();
        for ((dimension_shift, propagator_powers), tensors) in integrals {
            let tensor = tensor_sum(&tensors).contract(&self.dimensions())?;
            if !tensor.is_zero() {
                result.push(DimensionShiftTerm {
                    tensor,
                    dimension_shift,
                    propagator_powers,
                });
            }
        }
        Ok(result)
    }
}

fn assign_shifts(
    indices: &[&Index],
    shifts: &[Option<Momentum>],
    powers: &mut [u32],
    factors: &mut Vec<TensorFactor>,
    coefficient: &Expr,
    emit: &mut impl FnMut(&[u32], &[TensorFactor], &Expr),
) -> Result<(), DimensionShiftError> {
    let Some((&index, rest)) = indices.split_first() else {
        emit(powers, factors, coefficient);
        return Ok(());
    };
    for (i, shift) in shifts.iter().enumerate() {
        let Some(momentum) = shift else { continue };
        let power = powers[i];
        powers[i] = power
            .checked_add(1)
            .ok_or(DimensionShiftError::PowerOverflow(i))?;
        factors.push(TensorFactor::Momentum {
            momentum: momentum.clone(),
            index: index.clone(),
        });
        let coefficient = Expr::mul([coefficient.clone(), Expr::integer(-i64::from(power))]);
        assign_shifts(rest, shifts, powers, factors, &coefficient, emit)?;
        factors.pop();
        powers[i] = power;
    }
    Ok(())
}
