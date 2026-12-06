use std::collections::{BTreeMap, HashMap, btree_map::Entry};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use super::super::integer_partitions;

/// The five classical bases of the ring of symmetric functions over the rationals.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SymmetricBasis {
    /// Monomial symmetric functions m_λ.
    Monomial,
    /// Products p_λ of power sums.
    PowerSum,
    /// Products e_λ of elementary symmetric functions.
    Elementary,
    /// Products h_λ of complete homogeneous symmetric functions.
    Complete,
    /// Schur functions s_λ.
    Schur,
}

pub(super) type Expansion = BTreeMap<Vec<usize>, BigRational>;

pub(super) fn convert(
    terms: &Expansion,
    source: SymmetricBasis,
    target: SymmetricBasis,
) -> Expansion {
    use SymmetricBasis::{Complete, Elementary, Monomial, PowerSum, Schur};

    if source == target || terms.is_empty() {
        return terms.clone();
    }
    let partitions: Vec<_> = (0..=degree(terms)).map(shapes).collect();
    let mut kostka = Kostka {
        partitions: &partitions,
        counts: HashMap::new(),
    };
    let schur = match source {
        Schur => terms.clone(),
        Monomial => kostka.invert(terms),
        PowerSum => expand_characters(terms, &partitions, false),
        Complete | Elementary => kostka.expand_complete(terms, source == Elementary),
    };
    match target {
        Schur => schur,
        Monomial => kostka.expand_schur(&schur),
        PowerSum => expand_characters(&schur, &partitions, true),
        Complete | Elementary => expand_jacobi_trudi(&schur, target == Elementary),
    }
}

pub(super) fn degree(terms: &Expansion) -> usize {
    terms.keys().map(|shape| weight(shape)).max().unwrap_or(0)
}

pub(super) fn weight(shape: &[usize]) -> usize {
    shape.iter().sum()
}

pub(super) fn shapes(degree: usize) -> Vec<Vec<usize>> {
    integer_partitions(degree).expect("symmetric degree is within the partition enumeration limits")
}

pub(super) fn conjugate(shape: &[usize]) -> Vec<usize> {
    let mut height = shape.len();
    (1..=shape.first().copied().unwrap_or(0))
        .map(|column| {
            while shape[height - 1] < column {
                height -= 1;
            }
            height
        })
        .collect()
}

pub(super) fn centralizer_order(shape: &[usize]) -> BigInt {
    shape
        .chunk_by(|a, b| a == b)
        .fold(BigInt::one(), |mut order, run| {
            for multiplicity in 1..=run.len() {
                order *= multiplicity * run[0];
            }
            order
        })
}

pub(super) fn add_term(terms: &mut Expansion, shape: Vec<usize>, coefficient: BigRational) {
    if coefficient.is_zero() {
        return;
    }
    match terms.entry(shape) {
        Entry::Vacant(entry) => {
            entry.insert(coefficient);
        }
        Entry::Occupied(mut entry) => {
            *entry.get_mut() += coefficient;
            if entry.get().is_zero() {
                entry.remove();
            }
        }
    }
}

pub(super) fn multiply_indices(left: &Expansion, right: &Expansion) -> Expansion {
    let mut result = Expansion::new();
    for (first, a) in left {
        for (second, b) in right {
            let mut shape = [first.as_slice(), second.as_slice()].concat();
            shape.sort_unstable_by(|a, b| b.cmp(a));
            add_term(&mut result, shape, a * b);
        }
    }
    result
}

struct Kostka<'a> {
    partitions: &'a [Vec<Vec<usize>>],
    counts: HashMap<(Vec<usize>, Vec<usize>), u64>,
}

impl Kostka<'_> {
    fn invert(&mut self, monomial: &Expansion) -> Expansion {
        let mut schur = Expansion::new();
        let mut residual = monomial.clone();
        for partitions in self.partitions {
            for (index, shape) in partitions.iter().enumerate() {
                let Some(coefficient) = residual.remove(shape) else {
                    continue;
                };
                // K_{λ,μ} is unitriangular in descending lexicographic order.
                for content in &partitions[index + 1..] {
                    let count = self.count(shape, content);
                    if count != 0 {
                        add_term(
                            &mut residual,
                            content.clone(),
                            -(&coefficient * BigInt::from(count)),
                        );
                    }
                }
                schur.insert(shape.clone(), coefficient);
            }
        }
        schur
    }

    fn expand_complete(&mut self, terms: &Expansion, elementary: bool) -> Expansion {
        let mut schur = Expansion::new();
        for (content, coefficient) in terms {
            for shape in &self.partitions[weight(content)] {
                // The Hall pairing makes h and m dual; ω sends h to e and conjugates Schur indices.
                let count = self.count(shape, content);
                if count != 0 {
                    let index = if elementary {
                        conjugate(shape)
                    } else {
                        shape.clone()
                    };
                    add_term(&mut schur, index, coefficient * BigInt::from(count));
                }
            }
        }
        schur
    }

    fn expand_schur(&mut self, schur: &Expansion) -> Expansion {
        let mut monomial = Expansion::new();
        for (shape, coefficient) in schur {
            for content in &self.partitions[weight(shape)] {
                let count = self.count(shape, content);
                if count != 0 {
                    add_term(
                        &mut monomial,
                        content.clone(),
                        coefficient * BigInt::from(count),
                    );
                }
            }
        }
        monomial
    }

    fn count(&mut self, shape: &[usize], content: &[usize]) -> u64 {
        let Some((&last, previous)) = content.split_last() else {
            return u64::from(shape.is_empty());
        };
        if shape < content {
            return 0;
        }
        if shape == content {
            return 1;
        }
        let key = (shape.to_vec(), content.to_vec());
        if let Some(&known) = self.counts.get(&key) {
            return known;
        }
        // Removing the largest entry leaves an interlacing shape (a horizontal strip).
        let count = self.partitions[weight(shape) - last]
            .iter()
            .filter(|lower| interlaces(shape, lower))
            .map(|lower| self.count(lower, previous))
            .sum();
        self.counts.insert(key, count);
        count
    }
}

fn interlaces(upper: &[usize], lower: &[usize]) -> bool {
    lower.len() <= upper.len()
        && upper.iter().enumerate().all(|(row, &end)| {
            let inner = lower.get(row).copied().unwrap_or(0);
            let next = upper.get(row + 1).copied().unwrap_or(0);
            next <= inner && inner <= end
        })
}

fn expand_characters(
    terms: &Expansion,
    partitions: &[Vec<Vec<usize>>],
    to_power: bool,
) -> Expansion {
    let mut result = Expansion::new();
    for (index, coefficient) in terms {
        for output in &partitions[weight(index)] {
            let (shape, cycle_type) = if to_power {
                (index, output)
            } else {
                (output, index)
            };
            let character = character(shape, cycle_type);
            if character != 0 {
                let scalar = coefficient * BigInt::from(character);
                let scalar = if to_power {
                    scalar / centralizer_order(cycle_type)
                } else {
                    scalar
                };
                add_term(&mut result, output.clone(), scalar);
            }
        }
    }
    result
}

fn character(shape: &[usize], cycle_type: &[usize]) -> i64 {
    // A rim-hook removal of length k moves a beta-number down k positions to an
    // unoccupied spot; its leg length is the number of crossed beta-numbers.
    let beads = shape
        .iter()
        .rev()
        .enumerate()
        .fold(0u32, |bits, (i, &part)| bits | (1 << (part + i)));
    remove_rim_hooks(beads, cycle_type, &mut HashMap::new())
}

fn remove_rim_hooks(
    beads: u32,
    cycle_type: &[usize],
    memo: &mut HashMap<(u32, usize), i64>,
) -> i64 {
    let Some((&length, rest)) = cycle_type.split_first() else {
        return 1;
    };
    let key = (beads, cycle_type.len());
    if let Some(&known) = memo.get(&key) {
        return known;
    }
    let mut total = 0;
    let mut candidates = beads;
    while candidates != 0 {
        let start = candidates.trailing_zeros() as usize;
        candidates &= candidates - 1;
        let Some(end) = start.checked_sub(length) else {
            continue;
        };
        let destination = 1u32 << end;
        if beads & destination == 0 {
            let origin = 1u32 << start;
            let crossed = (beads & (origin - destination)).count_ones();
            let value = remove_rim_hooks(beads ^ origin ^ destination, rest, memo);
            total += if crossed.is_multiple_of(2) {
                value
            } else {
                -value
            };
        }
    }
    memo.insert(key, total);
    total
}

fn expand_jacobi_trudi(schur: &Expansion, dual: bool) -> Expansion {
    let mut result = Expansion::new();
    for (shape, coefficient) in schur {
        let determinant = if dual {
            jacobi_trudi(&conjugate(shape))
        } else {
            jacobi_trudi(shape)
        };
        for (index, scalar) in determinant {
            add_term(&mut result, index, scalar * coefficient);
        }
    }
    result
}

fn jacobi_trudi(shape: &[usize]) -> Expansion {
    // Each state collects determinant terms with the same set of used columns.
    let mut states =
        BTreeMap::from([(0usize, Expansion::from([(Vec::new(), BigRational::one())]))]);
    for (row, &part) in shape.iter().enumerate() {
        let mut next = BTreeMap::<usize, Expansion>::new();
        for (used, terms) in states {
            for column in 0..shape.len() {
                let bit = 1usize << column;
                if used & bit != 0 {
                    continue;
                }
                let Some(index) = (part + column).checked_sub(row) else {
                    continue;
                };
                let negative = !(used >> (column + 1)).count_ones().is_multiple_of(2);
                let output = next.entry(used | bit).or_default();
                for (indices, coefficient) in &terms {
                    let mut product = indices.clone();
                    if index != 0 {
                        let position = product.partition_point(|&part| part > index);
                        product.insert(position, index);
                    }
                    let coefficient = if negative {
                        -coefficient
                    } else {
                        coefficient.clone()
                    };
                    add_term(output, product, coefficient);
                }
            }
        }
        states = next;
    }
    states
        .remove(&((1 << shape.len()) - 1))
        .expect("identity determinant term reaches the full column set")
}
