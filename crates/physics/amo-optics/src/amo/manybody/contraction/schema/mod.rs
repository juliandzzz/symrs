use num_traits::Zero;

use super::super::{Orbital, TensorEquation, TensorInput, TensorTerm};
use super::{ContractionError, ContractionLimits, OrbitalPowers};

use Orbital::{Occupied as O, Virtual as V};

#[derive(Clone, Copy)]
pub(super) enum Layout {
    Global(usize),
    Local(&'static [Orbital]),
    Delta,
}

impl Layout {
    pub(super) const fn of(tensor: TensorInput) -> Self {
        match tensor {
            TensorInput::Fock => Self::Global(2),
            TensorInput::SpinInteraction | TensorInput::SpatialInteraction => Self::Global(4),
            TensorInput::Singles => Self::Local(&[V, O]),
            TensorInput::SpinDoubles | TensorInput::SpatialDoubles | TensorInput::InverseGap => {
                Self::Local(&[V, V, O, O])
            }
            TensorInput::Kronecker => Self::Delta,
        }
    }

    pub(super) const fn input_name(tensor: TensorInput) -> &'static str {
        match tensor {
            TensorInput::Fock => "fock",
            TensorInput::SpinInteraction => "spin_interaction",
            TensorInput::SpatialInteraction => "spatial_interaction",
            TensorInput::Singles => "singles",
            TensorInput::SpinDoubles => "spin_doubles",
            TensorInput::SpatialDoubles => "spatial_doubles",
            TensorInput::InverseGap => "inverse_gap",
            TensorInput::Kronecker => unreachable!(),
        }
    }

    const fn rank(self) -> usize {
        match self {
            Self::Global(rank) => rank,
            Self::Local(spaces) => spaces.len(),
            Self::Delta => 2,
        }
    }
}

pub(super) struct Term<'a> {
    equation_output: &'a [Orbital],
    term: &'a TensorTerm,
}

impl<'a> Term<'a> {
    pub(super) const fn equation_output(&self) -> &[Orbital] {
        self.equation_output
    }

    pub(super) const fn tensor_term(&self) -> &TensorTerm {
        self.term
    }

    pub(super) fn orbital(&self, axis: usize) -> Orbital {
        self.equation_output
            .get(axis)
            .copied()
            .unwrap_or_else(|| self.term.dummy_spaces[axis - self.equation_output.len()])
    }

    pub(super) fn powers(&self, axes: &[usize]) -> OrbitalPowers {
        powers(axes.iter().map(|&axis| self.orbital(axis)))
    }

    fn validate(
        term_index: usize,
        term: &'a TensorTerm,
        equation_output: &'a [Orbital],
        limits: ContractionLimits,
    ) -> Result<Self, ContractionError> {
        let limit = limits.max_factors;
        if term.factors.len() > limit {
            return Err(ContractionError::FactorLimit {
                term: term_index,
                count: term.factors.len(),
                limit,
            });
        }
        if term.coefficient.denom().is_zero() {
            return Err(ContractionError::ZeroDenominator { term: term_index });
        }
        let limit = limits.max_axes;
        let axis_count = equation_output
            .len()
            .checked_add(term.dummy_spaces.len())
            .filter(|&count| count <= limit)
            .ok_or(ContractionError::AxisLimit { limit })?;
        let checked = Self {
            equation_output,
            term,
        };
        let mut used = vec![false; axis_count];
        for (factor, data) in term.factors.iter().enumerate() {
            let layout = Layout::of(data.tensor);
            if data.axes.len() != layout.rank() {
                return Err(ContractionError::Rank {
                    term: term_index,
                    factor,
                    tensor: data.tensor,
                });
            }
            for (slot, &axis) in data.axes.iter().enumerate() {
                if axis >= axis_count {
                    return Err(ContractionError::Axis {
                        term: term_index,
                        factor,
                        axis,
                    });
                }
                if let Layout::Local(expected) = layout
                    && expected[slot] != checked.orbital(axis)
                {
                    return Err(ContractionError::Space {
                        term: term_index,
                        factor,
                        axis,
                        slot,
                    });
                }
                used[axis] = true;
            }
        }
        if let Some(axis) = (equation_output.len()..axis_count).find(|&axis| !used[axis]) {
            return Err(ContractionError::UnusedDummy {
                term: term_index,
                axis,
            });
        }
        Ok(checked)
    }
}

pub(super) fn validate(
    equation: &TensorEquation,
    limits: ContractionLimits,
) -> Result<Vec<Term<'_>>, ContractionError> {
    let limit = limits.max_axes;
    if equation.output_spaces.len() > limit {
        return Err(ContractionError::AxisLimit { limit });
    }
    equation
        .terms
        .iter()
        .enumerate()
        .map(|(index, term)| Term::validate(index, term, &equation.output_spaces, limits))
        .collect()
}

pub(super) fn powers(spaces: impl IntoIterator<Item = Orbital>) -> OrbitalPowers {
    let mut powers = [0; 2];
    for space in spaces {
        powers[usize::from(space == V)] += 1;
    }
    powers
}
