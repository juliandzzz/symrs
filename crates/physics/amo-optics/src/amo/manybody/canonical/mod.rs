//! Spin tracing and orbital-blocked Butler–Portugal tensor canonicalization.

use std::collections::{BTreeMap, btree_map::Entry};

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_quantum::manybody::second_quant::{Index as SqIndex, OrbitalSpace, SqExpr, SqTerm};
use symrs_tensor::{
    Index, Sign, SignedPermutation, TensorCanonicalizer, TensorFactor as AbstractFactor,
    TensorHead, TensorLimits, TensorProduct, TensorSum, Variance,
};

use super::{DerivationError, Orbital, TensorEquation, TensorFactor, TensorInput, TensorTerm};

pub(super) fn lower(
    expression: &SqExpr,
    output: &[SqIndex],
    spins: Option<&[bool]>,
    limits: TensorLimits,
) -> Result<TensorEquation, DerivationError> {
    let output_spaces = output.iter().map(orbital).collect::<Result<Vec<_>, _>>()?;
    let mut heads = BTreeMap::new();
    let mut products = Vec::new();
    for (term, coefficient) in expression.terms() {
        let raw = lower_term(term, coefficient, output)?;
        let variants = match spins {
            None => vec![raw],
            Some(spins) => spin_trace(&raw, spins),
        };
        for variant in variants {
            products.push(encode(variant, &output_spaces, &mut heads)?);
        }
    }
    let canonical =
        TensorCanonicalizer::new(None, limits).canonicalize(&TensorSum::new(products)?)?;
    let terms = canonical
        .terms()
        .map(|(coefficient, product)| decode(coefficient, product, &heads, output.len()))
        .collect::<Result<_, _>>()?;
    Ok(TensorEquation {
        output_spaces,
        terms,
    })
}

fn lower_term(
    term: &SqTerm,
    coefficient: &BigRational,
    output: &[SqIndex],
) -> Result<TensorTerm, DerivationError> {
    use TensorInput::{Fock, Singles, SpinDoubles, SpinInteraction};
    if term.operator_degree() != 0 || !term.deltas().is_empty() {
        return Err(DerivationError::ProjectionSignature);
    }
    let mut labels: BTreeMap<_, _> = output.iter().cloned().zip(0..).collect();
    let mut dummy_spaces = Vec::new();
    let mut factors = Vec::new();
    for factor in term.tensors() {
        let tensor = match factor.name() {
            "f" => Fock,
            "t1" => Singles,
            "v" => SpinInteraction,
            "t2" => SpinDoubles,
            _ => return Err(DerivationError::ProjectionSignature),
        };
        let mut axes = Vec::new();
        for index in factor.indices() {
            let next = labels.len();
            let id = match labels.entry(index.clone()) {
                Entry::Occupied(entry) => *entry.get(),
                Entry::Vacant(entry) if index.is_dummy() => {
                    dummy_spaces.push(orbital(index)?);
                    *entry.insert(next)
                }
                Entry::Vacant(_) => return Err(DerivationError::ProjectionSignature),
            };
            axes.push(id);
        }
        factors.push(TensorFactor { tensor, axes });
    }
    let mut counts = vec![0; output.len() + dummy_spaces.len()];
    for &axis in factors.iter().flat_map(|factor| &factor.axes) {
        counts[axis] += 1;
    }
    if counts[..output.len()].iter().any(|&count| count != 1)
        || counts[output.len()..].iter().any(|&count| count != 2)
    {
        return Err(DerivationError::ProjectionSignature);
    }
    Ok(TensorTerm {
        coefficient: coefficient.clone(),
        dummy_spaces,
        factors,
    })
}

fn orbital(index: &SqIndex) -> Result<Orbital, DerivationError> {
    match index.space() {
        OrbitalSpace::Occupied => Ok(Orbital::Occupied),
        OrbitalSpace::Virtual => Ok(Orbital::Virtual),
        OrbitalSpace::General => Err(DerivationError::ProjectionSignature),
    }
}

fn spin_trace(term: &TensorTerm, pins: &[bool]) -> Vec<TensorTerm> {
    let choices = term
        .factors
        .iter()
        .filter(|factor| factor.axes.len() == 4)
        .count();
    (0..1usize << choices)
        .filter_map(|mask| trace_branch(term, pins, mask))
        .collect()
}

fn trace_branch(term: &TensorTerm, pins: &[bool], mut mask: usize) -> Option<TensorTerm> {
    use TensorInput::{SpatialDoubles, SpatialInteraction, SpinDoubles, SpinInteraction};
    let mut branch = term.clone();
    let mut classes: Vec<_> = (0..pins.len() + term.dummy_spaces.len()).collect();
    for factor in &mut branch.factors {
        match factor.tensor {
            SpinInteraction | SpinDoubles => {
                if mask & 1 != 0 {
                    factor.axes.swap(2, 3);
                    branch.coefficient = -branch.coefficient;
                }
                mask >>= 1;
                join(&mut classes, factor.axes[0], factor.axes[2]);
                join(&mut classes, factor.axes[1], factor.axes[3]);
                factor.tensor = if factor.tensor == SpinInteraction {
                    SpatialInteraction
                } else {
                    SpatialDoubles
                };
            }
            _ => join(&mut classes, factor.axes[0], factor.axes[1]),
        }
    }
    let mut pinned = BTreeMap::new();
    for (&class, &spin) in classes.iter().zip(pins) {
        if pinned
            .insert(class, spin)
            .is_some_and(|earlier| earlier != spin)
        {
            return None;
        }
    }
    let free_spins = classes
        .iter()
        .enumerate()
        .filter(|&(i, &class)| i == class && !pinned.contains_key(&i))
        .count();
    branch.coefficient *= BigInt::from(1u8) << free_spins;
    Some(branch)
}

pub(super) fn join(classes: &mut [usize], first: usize, second: usize) {
    let from = classes[second];
    let to = classes[first];
    for class in classes.iter_mut().filter(|class| **class == from) {
        *class = to;
    }
}

/// The blocked head records slot spaces so dummy renaming cannot exchange occupied
/// and virtual parts of a contraction, even though the abstract engine has one space.
struct BlockedHead {
    tensor: TensorInput,
    spaces: Vec<Orbital>,
    head: TensorHead,
}

fn encode(
    term: TensorTerm,
    output: &[Orbital],
    heads: &mut BTreeMap<String, BlockedHead>,
) -> Result<(BigRational, TensorProduct), DerivationError> {
    use TensorInput::{SpatialDoubles, SpatialInteraction};
    let spaces: Vec<_> = output.iter().chain(&term.dummy_spaces).copied().collect();
    let mut factors = Vec::new();
    for mut factor in term.factors {
        let mut blocked: Vec<_> = factor.axes.iter().map(|&axis| spaces[axis]).collect();
        if matches!(factor.tensor, SpatialInteraction | SpatialDoubles) {
            let exchanged = [blocked[1], blocked[0], blocked[3], blocked[2]];
            if exchanged.as_slice() < blocked.as_slice() {
                blocked = exchanged.to_vec();
                factor.axes.swap(0, 1);
                factor.axes.swap(2, 3);
            }
        }
        let name = format!(
            "{}_{}",
            factor.tensor as u8,
            blocked
                .iter()
                .map(|&space| if space == Orbital::Occupied { 'o' } else { 'v' })
                .collect::<String>()
        );
        let variances: Vec<_> = (0..blocked.len())
            .map(|slot| {
                if slot < blocked.len() / 2 {
                    Variance::Contravariant
                } else {
                    Variance::Covariant
                }
            })
            .collect();
        let head = match heads.entry(name) {
            Entry::Occupied(slot) => slot.into_mut(),
            Entry::Vacant(slot) => {
                let head = TensorHead::new(
                    slot.key().as_str(),
                    variances.clone(),
                    generators(factor.tensor, &blocked)?,
                )?;
                slot.insert(BlockedHead {
                    tensor: factor.tensor,
                    spaces: blocked,
                    head,
                })
            }
        };
        let indices = factor
            .axes
            .iter()
            .zip(variances)
            .map(|(&axis, variance)| {
                let prefix = if axis < output.len() { 'f' } else { 'd' };
                Index::new(format!("{prefix}{axis}"), variance)
            })
            .collect();
        factors.push(AbstractFactor::new(head.head.clone(), indices)?);
    }
    Ok((term.coefficient, TensorProduct::new(factors)?))
}

fn generators(
    tensor: TensorInput,
    spaces: &[Orbital],
) -> Result<Vec<SignedPermutation>, DerivationError> {
    use TensorInput::{SpatialDoubles, SpatialInteraction, SpinDoubles, SpinInteraction};
    let mut generators = Vec::new();
    if matches!(tensor, SpinInteraction | SpinDoubles) {
        if spaces[0] == spaces[1] {
            generators.push(SignedPermutation::new(vec![1, 0, 2, 3], Sign::Negative)?);
        }
        if spaces[2] == spaces[3] {
            generators.push(SignedPermutation::new(vec![0, 1, 3, 2], Sign::Negative)?);
        }
    } else if matches!(tensor, SpatialInteraction | SpatialDoubles)
        && spaces[0] == spaces[1]
        && spaces[2] == spaces[3]
    {
        generators.push(SignedPermutation::new(vec![1, 0, 3, 2], Sign::Positive)?);
    }
    Ok(generators)
}

fn decode(
    coefficient: &BigRational,
    product: &TensorProduct,
    heads: &BTreeMap<String, BlockedHead>,
    output_rank: usize,
) -> Result<TensorTerm, DerivationError> {
    let mut dummy_map = BTreeMap::new();
    let mut dummy_spaces = Vec::new();
    let mut factors = Vec::new();
    for factor in product.factors() {
        let blocked = &heads[factor.head().name()];
        let mut axes = Vec::new();
        for (index, &space) in factor.indices().iter().zip(&blocked.spaces) {
            let axis = if let Some(id) = index.dummy_id() {
                let axis = *dummy_map.entry(id).or_insert_with(|| {
                    let next = output_rank + dummy_spaces.len();
                    dummy_spaces.push(space);
                    next
                });
                if dummy_spaces[axis - output_rank] != space {
                    return Err(DerivationError::ProjectionSignature);
                }
                axis
            } else {
                index
                    .name()
                    .and_then(|name| name.strip_prefix('f'))
                    .and_then(|id| id.parse().ok())
                    .filter(|&axis| axis < output_rank)
                    .ok_or(DerivationError::ProjectionSignature)?
            };
            axes.push(axis);
        }
        factors.push(TensorFactor {
            tensor: blocked.tensor,
            axes,
        });
    }
    Ok(TensorTerm {
        coefficient: coefficient.clone(),
        dummy_spaces,
        factors,
    })
}
