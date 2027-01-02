//! Fermionic Wick expansion, with spin lines summed by connected components.

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::One;
use symrs::math::Permutation;
use symrs_tensor::{Sign, TensorError};

use super::super::{Reference, canonical::join};
use super::{Expansion, Factor, Kind, LadderKind, Network, NetworkError, Orbital, Vacuum};
use LadderKind::{Annihilate, Create};

/// One reference-normal-ordered word, in physical left-to-right order.
/// Use singleton blocks to expand an un-ordered string. In a restricted
/// closed shell the k-th creator and k-th annihilator from the right share
/// one independent summed spin (a spin-free excitation column).
pub type NormalBlock = Vec<(LadderKind, usize)>;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Contractions {
    /// Vacuum expectation: no open operators.
    Full,
    /// Include the uncontracted product and every partial contraction.
    All,
}

/// Multiply normal blocks on this coefficient network and collect their
/// Wick expansion. In the Fermi vacuum ⟨a† a⟩ projects onto occupied
/// orbitals, ⟨a a†⟩ onto particles. Phases use the physical word, including
/// the permutation needed to close any open spin-free columns.
///
/// # Errors
/// Fails for invalid spaces, auxiliary operator labels, unbalanced closed-
/// shell blocks, a pre-existing residual operator, or cancellation.
pub fn wick(
    network: &Network,
    blocks: &[NormalBlock],
    vacuum: Vacuum,
    reference: Reference,
    contractions: Contractions,
) -> Result<Expansion, NetworkError> {
    network.validate()?;
    if network.factors.iter().any(Factor::is_operator) {
        return Err(NetworkError::OperatorProduct);
    }
    let Some(initial) = State::new(network, blocks, reference, contractions)? else {
        return Ok(Expansion::new());
    };
    let mut terms = Expansion::new();
    let mut stack = vec![initial];
    while let Some(mut state) = stack.pop() {
        symrs_core::check_cancelled()?;
        if state.first == state.word.len() {
            state.emit(network, vacuum, &mut terms)?;
            continue;
        }
        let left = state.word[state.first];
        let mut partners = BTreeMap::new();
        for (pos, right) in state.word.iter().enumerate().skip(state.first + 1) {
            symrs_core::check_cancelled()?;
            if left.block == right.block || left.kind == right.kind {
                continue;
            }
            let (_, count) = partners.entry(right.orbit).or_insert((pos, 0usize));
            *count += 1;
        }
        for (pos, multiplicity) in partners.into_values() {
            if let Some(metric) = network.contraction(left, state.word[pos], vacuum) {
                stack.push(state.pair(pos, metric, multiplicity));
            }
        }
        if contractions == Contractions::All {
            state.first += 1;
            stack.push(state);
        }
    }
    Ok(terms)
}

impl Network {
    fn contraction(&self, left: Letter, right: Letter, vacuum: Vacuum) -> Option<Factor> {
        let sector = match (vacuum, left.kind) {
            (Vacuum::True, Create) => return None,
            (Vacuum::True, Annihilate) => None,
            (Vacuum::Fermi, Create) => Some(Orbital::Occupied),
            (Vacuum::Fermi, Annihilate) => Some(Orbital::Virtual),
        };
        let mut space = self.axes[left.axis]
            .space
            .intersection(&self.axes[right.axis].space);
        if let Some(orbital) = sector {
            space.0.retain(|s| s.orbital() == Some(orbital));
        }
        let axes = if left.kind == Create {
            vec![right.axis, left.axis]
        } else {
            vec![left.axis, right.axis]
        };
        (!space.0.is_empty()).then_some(Factor {
            kind: Kind::Overlap(space),
            axes,
        })
    }
}

#[derive(Clone, Copy)]
struct Letter {
    kind: LadderKind,
    axis: usize,
    block: usize,
    spin: usize,
    orbit: usize,
}

#[derive(Clone)]
struct State {
    word: Vec<Letter>,
    // The prefix is retained forever. Pairing the next letter or extending
    // the prefix visits each partial matching once, independent of pair order.
    first: usize,
    metrics: Vec<Factor>,
    spins: Option<Vec<usize>>,
    weight: BigInt,
}

impl State {
    fn new(
        network: &Network,
        blocks: &[NormalBlock],
        reference: Reference,
        contractions: Contractions,
    ) -> Result<Option<Self>, NetworkError> {
        let closed = reference == Reference::RestrictedClosedShell;
        let mut word = Vec::new();
        let mut lines = 0;
        let mut vanishes = false;
        for (block, ops) in blocks.iter().enumerate() {
            let count = ops.iter().filter(|(kind, _)| *kind == Create).count();
            if closed && count != ops.len() - count {
                return Err(NetworkError::UnbalancedSpin);
            }
            let mut creators = lines..;
            lines += count;
            let mut annihilators = (0..lines).rev();
            let mut multiplicity = BTreeMap::new();
            for &(kind, axis) in ops {
                symrs_core::check_cancelled()?;
                network.validate_orbital(axis)?;
                let occurrences = multiplicity.entry((kind, axis)).or_insert(0usize);
                *occurrences += 1;
                vanishes |= *occurrences > if closed { 2 } else { 1 };
                let spin = match kind {
                    Create => creators.next().expect("creator line"),
                    Annihilate if closed => annihilators.next().expect("balanced spin lines"),
                    Annihilate => 0,
                };
                word.push(Letter {
                    kind,
                    axis,
                    block,
                    spin,
                    orbit: word.len(),
                });
            }
        }
        if vanishes || (contractions == Contractions::Full && lines != word.len() - lines) {
            return Ok(None);
        }
        if !closed && !group_partners(network, &mut word)? {
            return Ok(None);
        }
        Ok(Some(Self {
            word,
            first: 0,
            metrics: Vec::new(),
            spins: closed.then(|| (0..lines).collect()),
            weight: BigInt::one(),
        }))
    }

    fn pair(&self, pos: usize, metric: Factor, multiplicity: usize) -> Self {
        let mut paired = self.clone();
        let right = paired.word.remove(pos);
        let left = paired.word.remove(self.first);
        paired.metrics.push(metric);
        if let Some(spins) = &mut paired.spins {
            join(spins, left.spin, right.spin);
        }
        paired.weight *= multiplicity;
        if (pos - self.first - 1) % 2 == 1 {
            paired.weight = -paired.weight;
        }
        paired
    }

    fn emit(
        mut self,
        network: &Network,
        vacuum: Vacuum,
        terms: &mut Expansion,
    ) -> Result<(), NetworkError> {
        let mut result = network.clone();
        result.factors.append(&mut self.metrics);
        let mut order: Vec<_> = (0..self.word.len())
            .filter(|&i| self.word[i].kind == Create)
            .collect();
        let creators = order.len();
        let annihilators = (0..self.word.len()).filter(|&i| self.word[i].kind == Annihilate);
        let mut coefficient = self.weight;
        let kind = if let Some(spins) = self.spins {
            let endpoints: BTreeMap<_, _> = annihilators
                .map(|i| (spins[self.word[i].spin], i))
                .collect();
            let loops = spins.iter().copied().collect::<BTreeSet<_>>().len() - endpoints.len();
            coefficient <<= loops;
            for column in (0..creators).rev() {
                order.push(endpoints[&spins[self.word[order[column]].spin]]);
            }
            Kind::SpinFree(vacuum)
        } else {
            order.extend(annihilators);
            Kind::Normal { vacuum, creators }
        };
        if !order.is_empty() {
            let permutation = Permutation::new(order).map_err(TensorError::from)?;
            if !permutation.is_even() {
                coefficient = -coefficient;
            }
            let mut axes: Vec<_> = permutation
                .images()
                .iter()
                .map(|&i| self.word[i].axis)
                .collect();
            if matches!(kind, Kind::SpinFree(_)) {
                axes[creators..].reverse();
            }
            result.factors.push(Factor { kind, axes });
        }
        super::collect(result, BigRational::from_integer(coefficient), terms)
    }
}

/// For a private dummy swap within one colon, the fermion sign cancels
/// an alternating tensor sign; symmetric tensor slots instead give zero.
/// This is only a spin-orbital symmetry: in a spin sum such a swap
/// can join or split loops, changing the multiplicity.
fn group_partners(network: &Network, word: &mut [Letter]) -> Result<bool, NetworkError> {
    let mut uses = vec![0usize; network.axes.len()];
    for &axis in network
        .factors
        .iter()
        .flat_map(|f| &f.axes)
        .chain(network.axes.iter().flat_map(|a| &a.parents))
    {
        uses[axis] += 1;
    }
    let mut position = vec![None; network.axes.len()];
    for (pos, letter) in word.iter().enumerate() {
        uses[letter.axis] += 1;
        position[letter.axis] = Some(pos);
    }
    let mut classes: Vec<_> = (0..word.len()).collect();
    for factor in &network.factors {
        let Kind::Tensor { generators, .. } = &factor.kind else {
            continue;
        };
        for exchange in generators {
            symrs_core::check_cancelled()?;
            let mut moved = exchange
                .images()
                .iter()
                .enumerate()
                .filter(|&(i, &image)| i != image);
            let (Some((i, _)), Some((j, _)), None) = (moved.next(), moved.next(), moved.next())
            else {
                continue;
            };
            let [a, b] = [factor.axes[i], factor.axes[j]];
            let (Some(p), Some(q)) = (position[a], position[b]) else {
                continue;
            };
            if a.min(b) < network.output_rank
                || uses[a] != 2
                || uses[b] != 2
                || network.axes[a] != network.axes[b]
                || word[p].block != word[q].block
                || word[p].kind != word[q].kind
            {
                continue;
            }
            if exchange.sign() == Sign::Positive {
                return Ok(false);
            }
            join(&mut classes, p, q);
        }
    }
    for (letter, class) in word.iter_mut().zip(classes) {
        letter.orbit = class;
    }
    Ok(true)
}
