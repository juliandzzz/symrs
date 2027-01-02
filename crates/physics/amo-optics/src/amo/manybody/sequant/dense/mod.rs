//! Exact dense interpretation of a binary contraction schedule.

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_tensor::TensorError;

use super::super::contraction::ContractionTree;
use super::{Factor, Kind, Network, NetworkError, Planning};

impl Network {
    /// Plan and execute the contraction, returning row-major rational entries
    /// on the output axes. `entry` supplies each input component, including
    /// overlaps and sector projectors (which require basis-specific data).
    /// Its coordinates are indexed by **network axis ID**; only the factor’s
    /// slots and their transitive protoindices are defined. A repeated slot
    /// therefore reads the diagonal. Trace one-vectors need no input.
    ///
    /// # Errors
    /// Propagates planning errors, cancellation, invalid rational entries and
    /// unaddressable dense result or intermediate shapes.
    pub fn contract(
        &self,
        extents: &[usize],
        strategy: Planning,
        mut entry: impl FnMut(&Factor, &[usize]) -> BigRational,
    ) -> Result<Vec<BigRational>, NetworkError> {
        let plan = self.plan(extents, strategy)?;
        let mut stack = vec![(plan.tree.as_ref(), false)];
        let mut values = Vec::new();
        while let Some((tree, visited)) = stack.pop() {
            symrs_core::check_cancelled()?;
            let value = match tree {
                ContractionTree::Unit => Dense {
                    axes: &[],
                    data: vec![BigRational::one()],
                },
                ContractionTree::Factor {
                    factor,
                    kept,
                    reduced,
                } => {
                    let input = &self.factors[*factor];
                    Dense::reduce(extents, kept, reduced, |coords| {
                        if input.kind == Kind::Ones {
                            BigRational::one()
                        } else {
                            entry(input, coords)
                        }
                    })?
                }
                ContractionTree::Contract { left, right, .. } if !visited => {
                    stack.extend([
                        (tree, true),
                        (right.as_ref(), false),
                        (left.as_ref(), false),
                    ]);
                    continue;
                }
                ContractionTree::Contract { kept, reduced, .. } => {
                    let b: Dense = values.pop().expect("right subtree");
                    let a = values.pop().expect("left subtree");
                    Dense::reduce(extents, kept, reduced, |coords| {
                        a.at(extents, coords) * b.at(extents, coords)
                    })?
                }
            };
            values.push(value);
        }
        let result = values.pop().expect("plan has a root");
        if result.axes.len() == self.output_rank {
            return Ok(result.data);
        }
        let outputs: Vec<_> = (0..self.output_rank).collect();
        Ok(Dense::reduce(extents, &outputs, &[], |coords| {
            result.at(extents, coords).clone()
        })?
        .data)
    }
}

struct Dense<'a> {
    axes: &'a [usize],
    data: Vec<BigRational>,
}

impl<'a> Dense<'a> {
    fn reduce(
        extents: &[usize],
        axes: &'a [usize],
        reduced: &[usize],
        mut entry: impl FnMut(&[usize]) -> BigRational,
    ) -> Result<Self, NetworkError> {
        let count = axes
            .iter()
            .try_fold(1usize, |n, &id| n.checked_mul(extents[id]))
            .ok_or(TensorError::SizeOverflow)?;
        let mut data = Vec::new();
        data.try_reserve_exact(count)
            .map_err(|_| TensorError::SizeOverflow)?;
        let mut coords = vec![0; extents.len()];
        for _ in 0..count {
            let mut sum = BigRational::zero();
            loop {
                symrs_core::check_cancelled()?;
                let value = entry(&coords);
                if value.denom().is_zero() {
                    return Err(TensorError::ZeroDenominator.into());
                }
                sum += value;
                if !advance(&mut coords, reduced, extents) {
                    break;
                }
            }
            data.push(sum);
            advance(&mut coords, axes, extents);
        }
        Ok(Self { axes, data })
    }

    fn at(&self, extents: &[usize], coords: &[usize]) -> &BigRational {
        let offset = self
            .axes
            .iter()
            .fold(0, |offset, &id| offset * extents[id] + coords[id]);
        &self.data[offset]
    }
}

fn advance(coords: &mut [usize], axes: &[usize], extents: &[usize]) -> bool {
    for &axis in axes.iter().rev() {
        coords[axis] += 1;
        if coords[axis] < extents[axis] {
            return true;
        }
        coords[axis] = 0;
    }
    false
}
