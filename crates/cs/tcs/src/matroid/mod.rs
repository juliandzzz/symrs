//! Exact finite matroids, stored as a bounded table of subset ranks.
//!
//! Ground-set labels are distinct `usize` values. Inputs may list labels in
//! any order; each returned subset is ordered by increasing label. Explicit
//! construction costs `2^n` rank entries for an `n`-element ground set.
//! [`TcsLimits`] caps enumeration and scalar work; the matrix constructors
//! and Tutte computation also account for their entry counts.

mod intersection;

pub use intersection::{MatroidIntersectionCertificate, matroid_intersection};

use crate::graph::UndirectedGraph;
use crate::{Result, TcsError, TcsLimits};
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::linear::matrix::RationalFunctionMatrix;
use symrs_algebra::linear::sparse_zp64::SparseMatrixZp64;
use symrs_algebra::modular::Zp64;
use symrs_algebra::{Monomial, Polynomial, RationalFunction, UniPolynomial};
use symrs_core::Symbol;

/// A finite matroid with a validated rank function on a fixed ground set.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Matroid {
    ground: Box<[usize]>,
    ranks: Box<[u8]>,
}

impl Matroid {
    /// Ground-set labels in increasing order.
    pub fn ground_set(&self) -> &[usize] {
        &self.ground
    }

    /// Rank of the whole ground set.
    pub fn full_rank(&self) -> usize {
        self.rank_of(self.full_mask())
    }

    /// Rank of a subset. Rejects repeated or unknown labels.
    pub fn rank(&self, subset: &[usize]) -> Result<usize> {
        Ok(self.rank_of(subset_mask(&self.ground, subset)?))
    }

    /// Tests independence. Rejects repeated or unknown labels.
    pub fn is_independent(&self, subset: &[usize]) -> Result<bool> {
        Ok(self.independent(subset_mask(&self.ground, subset)?))
    }

    /// Returns the subset and all elements whose addition does not raise its rank.
    pub fn closure(&self, subset: &[usize]) -> Result<Vec<usize>> {
        let mask = subset_mask(&self.ground, subset)?;
        let rank = self.rank_of(mask);
        let mut closure = mask;
        for bit in bits(self.full_mask() ^ mask) {
            if self.rank_of(mask | bit) == rank {
                closure |= bit;
            }
        }
        Ok(labels(&self.ground, closure).collect())
    }

    /// Enumerates the closed subsets (flats).
    pub fn flats(&self, limits: TcsLimits) -> Result<Vec<Vec<usize>>> {
        self.enumerate(limits, |mask| {
            let rank = self.rank_of(mask);
            bits(self.full_mask() ^ mask).all(|bit| self.rank_of(mask | bit) != rank)
        })
    }

    /// Enumerates the minimal dependent subsets (circuits).
    pub fn circuits(&self, limits: TcsLimits) -> Result<Vec<Vec<usize>>> {
        self.enumerate(limits, |mask| self.circuit(mask))
    }

    /// Enumerates the maximal independent subsets (bases).
    pub fn bases(&self, limits: TcsLimits) -> Result<Vec<Vec<usize>>> {
        let rank = self.full_rank();
        self.enumerate(limits, |mask| {
            cardinality(mask) == rank && self.independent(mask)
        })
    }

    /// Returns the matroid whose bases are the complements of the original bases.
    pub fn dual(&self, limits: TcsLimits) -> Result<Self> {
        require_enumeration(limits, self.ranks.len(), 1)?;
        let full = self.full_mask();
        let rank = self.full_rank();
        let ranks = (0..=full)
            .map(|mask| (cardinality(mask) + self.rank_of(full ^ mask) - rank) as u8)
            .collect();
        Ok(Self {
            ground: self.ground.clone(),
            ranks,
        })
    }

    /// Deletes the specified elements and preserves the labels of the others.
    pub fn delete(&self, subset: &[usize], limits: TcsLimits) -> Result<Self> {
        self.build_minor(subset_mask(&self.ground, subset)?, 0, limits)
    }

    /// Contracts the specified elements and preserves the labels of the others.
    pub fn contract(&self, subset: &[usize], limits: TcsLimits) -> Result<Self> {
        let mask = subset_mask(&self.ground, subset)?;
        self.build_minor(mask, mask, limits)
    }

    /// Returns the connectivity function `r(A) + r(E \ A) - r(E)`.
    pub fn connectivity(&self, subset: &[usize]) -> Result<usize> {
        let mask = subset_mask(&self.ground, subset)?;
        Ok(self.rank_of(mask) + self.rank_of(self.full_mask() ^ mask) - self.full_rank())
    }

    /// Returns the ground sets of the connected components (direct-sum factors).
    pub fn components(&self, limits: TcsLimits) -> Result<Vec<Vec<usize>>> {
        let width = self.ground.len() + 1;
        limits.require_states(self.ground.len())?;
        limits.require_work(width * width)?;
        let full = self.full_mask();
        let basis = bits(full).fold(0, |basis, bit| {
            let candidate = basis | bit;
            if self.independent(candidate) {
                candidate
            } else {
                basis
            }
        });
        let mut adjacency = vec![0; self.ground.len()];
        // Fundamental circuits suffice to recover every connected component.
        for outside in bits(full ^ basis) {
            for inside in bits(basis) {
                if self.independent((basis ^ inside) | outside) {
                    adjacency[position(inside)] |= outside;
                    adjacency[position(outside)] |= inside;
                }
            }
        }
        let mut unvisited = full;
        let mut components = Vec::new();
        while let Some(seed) = bits(unvisited).next() {
            let mut component = seed;
            let mut queue = seed;
            unvisited ^= seed;
            while let Some(bit) = bits(queue).next() {
                let neighbors = adjacency[position(bit)] & unvisited;
                queue = (queue ^ bit) | neighbors;
                unvisited ^= neighbors;
                component |= neighbors;
            }
            components.push(labels(&self.ground, component).collect());
        }
        Ok(components)
    }

    /// Tests connectedness (the empty matroid has no connected component).
    pub fn is_connected(&self, limits: TcsLimits) -> Result<bool> {
        Ok(self.components(limits)?.len() == 1)
    }

    /// Constructs from the complete family of bases; rejects invalid or duplicate bases.
    pub fn from_bases(ground: &[usize], bases: &[Vec<usize>], limits: TcsLimits) -> Result<Self> {
        Self::from_family(ground, bases, Family::Bases, limits)
    }

    /// Constructs from all independent sets, including the empty set.
    pub fn from_independent_sets(
        ground: &[usize],
        independent: &[Vec<usize>],
        limits: TcsLimits,
    ) -> Result<Self> {
        Self::from_family(ground, independent, Family::Independent, limits)
    }

    /// Constructs from all circuits. An empty family describes a free matroid.
    pub fn from_circuits(
        ground: &[usize],
        circuits: &[Vec<usize>],
        limits: TcsLimits,
    ) -> Result<Self> {
        Self::from_family(ground, circuits, Family::Circuits, limits)
    }

    /// Samples `rank` in subset-mask order over the sorted labels.
    /// Rejects any sampled rank table that violates the matroid rank axioms.
    pub fn from_rank_oracle(
        ground: &[usize],
        mut rank: impl FnMut(&[usize]) -> usize,
        limits: TcsLimits,
    ) -> Result<Self> {
        let (ground, states) = ground_set(ground)?;
        require_enumeration(limits, states, validation_work(ground.len()) + ground.len())?;
        let mut subset = Vec::with_capacity(ground.len());
        let mut ranks = Vec::with_capacity(states);
        for mask in 0..states {
            subset.clear();
            subset.extend(labels(&ground, mask));
            let rank = rank(&subset);
            if rank > subset.len() {
                return Err(TcsError::InvalidInput(
                    "matroid rank exceeds subset cardinality",
                ));
            }
            ranks.push(rank as u8);
        }
        validate_ranks(&ranks)?;
        Ok(Self {
            ground,
            ranks: ranks.into_boxed_slice(),
        })
    }

    fn from_family(
        ground: &[usize],
        sets: &[Vec<usize>],
        kind: Family,
        limits: TcsLimits,
    ) -> Result<Self> {
        let (ground, states) = ground_set(ground)?;
        limits.require_states(states)?;
        limits.require_states(sets.len())?;
        let n = ground.len();
        let lookup = n.checked_ilog2().map_or(0, |log| log as usize + 1);
        let transforms = if matches!(kind, Family::Independent) {
            1
        } else {
            2
        };
        let width = validation_work(n) + transforms * n + n + 4;
        let work = sets
            .len()
            .checked_mul(n * lookup + 1)
            .and_then(|parse| parse.checked_add(states.checked_mul(width)?))
            .ok_or(TcsError::LimitExceeded("matroid family work"))?;
        limits.require_work(work)?;

        let mut supplied = vec![false; states];
        for subset in sets {
            let mask = subset_mask(&ground, subset)?;
            if std::mem::replace(&mut supplied[mask], true) {
                return Err(TcsError::InvalidInput(
                    "duplicate subset in the matroid family",
                ));
            }
        }
        let ranks = family_ranks(&supplied, kind);
        validate_ranks(&ranks)?;
        let matroid = Self { ground, ranks };
        for (mask, &listed) in supplied.iter().enumerate() {
            let matches = match kind {
                Family::Bases => {
                    matroid.independent(mask) && cardinality(mask) == matroid.full_rank()
                }
                Family::Independent => matroid.independent(mask),
                Family::Circuits => matroid.circuit(mask),
            };
            if listed != matches {
                return Err(TcsError::InvalidInput(
                    "matroid set family does not match the derived ranks",
                ));
            }
        }
        Ok(matroid)
    }

    /// Constructs the cycle matroid of a simple graph, labeled by edge index.
    pub fn from_graph(graph: &UndirectedGraph, limits: TcsLimits) -> Result<Self> {
        let edges = graph.edges();
        Ok(Self::graphic(edges, graphic_states(edges.len(), limits)?))
    }

    /// Constructs a cycle matroid from undirected edges on vertices `0..order`.
    /// Loops and parallel edges are valid, and each edge occurrence has its own
    /// label (its index in `edges`). Isolated vertices do not affect ranks.
    pub fn from_graph_edges(
        order: usize,
        edges: &[(usize, usize)],
        limits: TcsLimits,
    ) -> Result<Self> {
        let states = graphic_states(edges.len(), limits)?;
        if edges.iter().any(|&(u, v)| u >= order || v >= order) {
            return Err(TcsError::InvalidInput(
                "graphic matroid edge endpoint is out of range",
            ));
        }
        Ok(Self::graphic(edges, states))
    }

    /// Constructs the column matroid of a rational matrix.
    /// Every row must have one entry per label in `ground`, in input order.
    pub fn from_rational_matrix(
        ground: &[usize],
        rows: &[Vec<BigRational>],
        limits: TcsLimits,
    ) -> Result<Self> {
        let (ground, columns, states) = matrix_input(ground, rows, limits)?;
        let entries = rows
            .iter()
            .flatten()
            .map(|value| {
                if value.denom().is_zero() {
                    return Err(TcsError::InvalidInput(
                        "rational matrix entry has zero denominator",
                    ));
                }
                let (numerator, denominator) = value.clone().into_raw();
                Ok(RationalFunction::from_rational(BigRational::new(
                    numerator,
                    denominator,
                )))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut ranks = vec![0; states];
        if !entries.is_empty() {
            for (mask, rank) in ranks.iter_mut().enumerate().skip(1) {
                let entries = entries
                    .chunks_exact(ground.len())
                    .flat_map(|row| bits(mask).map(|bit| row[columns[position(bit)]].clone()))
                    .collect();
                let submatrix = RationalFunctionMatrix::new(rows.len(), cardinality(mask), entries)
                    .expect("selected entries form a rectangular matrix");
                *rank = submatrix
                    .rank()
                    .expect("elimination over rational constants") as u8;
            }
        }
        Ok(Self {
            ground,
            ranks: ranks.into_boxed_slice(),
        })
    }

    /// Constructs the column matroid of a matrix over `field`.
    /// Every row must have one entry per label in `ground`, in input order.
    /// Entries are reduced modulo the field characteristic.
    pub fn from_zp64_matrix(
        ground: &[usize],
        field: Zp64,
        rows: &[Vec<u64>],
        limits: TcsLimits,
    ) -> Result<Self> {
        let (ground, columns, states) = matrix_input(ground, rows, limits)?;
        let mut ranks = vec![0; states];
        if !rows.is_empty() {
            for (mask, rank) in ranks.iter_mut().enumerate().skip(1) {
                let columns = &columns;
                let entries = rows.iter().enumerate().flat_map(|(i, row)| {
                    bits(mask)
                        .enumerate()
                        .map(move |(j, bit)| (i, j, row[columns[position(bit)]]))
                });
                let submatrix =
                    SparseMatrixZp64::from_triplets(field, rows.len(), cardinality(mask), entries)
                        .expect("selected entries lie within the submatrix");
                *rank = submatrix.try_rank()? as u8;
            }
        }
        Ok(Self {
            ground,
            ranks: ranks.into_boxed_slice(),
        })
    }

    fn graphic(edges: &[(usize, usize)], states: usize) -> Self {
        let mut vertices: Vec<_> = edges.iter().flat_map(|&(u, v)| [u, v]).collect();
        vertices.sort_unstable();
        vertices.dedup();
        let index = |vertex| {
            vertices
                .binary_search(&vertex)
                .expect("edge endpoint is present")
        };
        let edges: Vec<_> = edges.iter().map(|&(u, v)| (index(u), index(v))).collect();
        let mut component = Vec::with_capacity(vertices.len());
        let ranks = (0..states)
            .map(|mask| {
                component.clear();
                component.extend(0..vertices.len());
                let mut rank = 0;
                for bit in bits(mask) {
                    let (u, v) = edges[position(bit)];
                    let (left, right) = (component[u], component[v]);
                    if left != right {
                        for c in &mut component {
                            if *c == right {
                                *c = left;
                            }
                        }
                        rank += 1;
                    }
                }
                rank
            })
            .collect();
        Self {
            ground: (0..edges.len()).collect(),
            ranks,
        }
    }

    /// Computes `T_M(x, y)` in the ordered ambient ring `Q[x, y]`.
    pub fn tutte_polynomial(&self, limits: TcsLimits) -> Result<Polynomial> {
        let rank = self.full_rank();
        let x_width = rank + 1;
        let y_width = self.ground.len() - rank + 1;
        let cells = x_width * y_width;
        let states = self.ranks.len();
        limits.require_states(states)?;
        limits.require_matrix(x_width, y_width)?;
        let shift_work = cells * (x_width + y_width - 2) / 2;
        let work = states
            .checked_add(shift_work + 2 * cells)
            .ok_or(TcsError::LimitExceeded("matroid Tutte polynomial work"))?;
        limits.require_work(work)?;

        let mut counts = vec![0_usize; cells];
        for mask in 0..states {
            let subset_rank = self.rank_of(mask);
            let corank = rank - subset_rank;
            let nullity = cardinality(mask) - subset_rank;
            counts[corank * y_width + nullity] += 1;
        }
        let mut coefficients: Vec<_> = counts.into_iter().map(BigInt::from).collect();
        shift_by_minus_one(&mut coefficients, y_width);
        for row in coefficients.chunks_exact_mut(y_width) {
            shift_by_minus_one(row, 1);
        }
        let terms = coefficients
            .into_iter()
            .enumerate()
            .filter(|(_, coefficient)| !coefficient.is_zero())
            .map(|(index, coefficient)| {
                let exponents = [(index / y_width) as u32, (index % y_width) as u32];
                (
                    Monomial(Box::new(exponents)),
                    BigRational::from_integer(coefficient),
                )
            })
            .collect();
        Ok(Polynomial {
            variables: vec![Symbol::new("x"), Symbol::new("y")],
            terms,
        })
    }

    /// Computes `χ_M(t) = Σ_{A⊆E} (−1)^|A| t^(r(E)−r(A))`.
    pub fn characteristic_polynomial(&self, limits: TcsLimits) -> Result<UniPolynomial> {
        let rank = self.full_rank();
        let states = self.ranks.len();
        limits.require_states(states)?;
        let work = states.checked_add(rank + 1).ok_or(TcsError::LimitExceeded(
            "matroid characteristic polynomial work",
        ))?;
        limits.require_work(work)?;
        let mut coefficients = vec![BigInt::zero(); rank + 1];
        for mask in 0..states {
            let sign = if cardinality(mask).is_multiple_of(2) {
                1
            } else {
                -1
            };
            coefficients[rank - self.rank_of(mask)] += sign;
        }
        Ok(UniPolynomial::from_coefficients(
            coefficients.into_iter().map(BigRational::from_integer),
        ))
    }

    fn build_minor(&self, removed: usize, contracted: usize, limits: TcsLimits) -> Result<Self> {
        let retained = self.full_mask() ^ removed;
        let states = 1 << cardinality(retained);
        require_enumeration(limits, states, 1)?;
        let offset = self.ranks[contracted];
        let mut parent_mask: usize = 0;
        let ranks = (0..states)
            .map(|_| {
                let rank = self.ranks[parent_mask | contracted] - offset;
                // Increment the packed subset directly in the retained bit positions.
                parent_mask = parent_mask.wrapping_sub(retained) & retained;
                rank
            })
            .collect();
        Ok(Self {
            ground: labels(&self.ground, retained).collect(),
            ranks,
        })
    }

    fn enumerate(
        &self,
        limits: TcsLimits,
        predicate: impl Fn(usize) -> bool,
    ) -> Result<Vec<Vec<usize>>> {
        require_enumeration(limits, self.ranks.len(), self.ground.len() + 1)?;
        Ok((0..self.ranks.len())
            .filter(|&mask| predicate(mask))
            .map(|mask| labels(&self.ground, mask).collect())
            .collect())
    }

    fn full_mask(&self) -> usize {
        self.ranks.len() - 1
    }

    fn rank_of(&self, mask: usize) -> usize {
        usize::from(self.ranks[mask])
    }

    fn independent(&self, mask: usize) -> bool {
        self.rank_of(mask) == cardinality(mask)
    }

    fn circuit(&self, mask: usize) -> bool {
        !self.independent(mask) && bits(mask).all(|bit| self.independent(mask ^ bit))
    }
}

fn ground_set(ground: &[usize]) -> Result<(Box<[usize]>, usize)> {
    let states = table_states(ground.len())?;
    let mut ground: Box<[usize]> = Box::from(ground);
    ground.sort_unstable();
    if ground.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(TcsError::InvalidInput("repeated matroid ground-set label"));
    }
    Ok((ground, states))
}

fn table_states(width: usize) -> Result<usize> {
    u32::try_from(width)
        .ok()
        .and_then(|width| 1_usize.checked_shl(width))
        .filter(|&states| states <= isize::MAX as usize)
        .ok_or(TcsError::LimitExceeded("matroid rank table"))
}

fn subset_mask(ground: &[usize], subset: &[usize]) -> Result<usize> {
    if subset.len() > ground.len() {
        return Err(TcsError::InvalidInput(
            "subset is larger than the ground set",
        ));
    }
    subset.iter().try_fold(0, |mask, label| {
        let index = ground
            .binary_search(label)
            .map_err(|_| TcsError::InvalidInput("unknown matroid ground-set label"))?;
        let bit = 1 << index;
        if mask & bit != 0 {
            return Err(TcsError::InvalidInput("repeated matroid subset label"));
        }
        Ok(mask | bit)
    })
}

fn labels(ground: &[usize], mask: usize) -> impl Iterator<Item = usize> + '_ {
    bits(mask).map(|bit| ground[position(bit)])
}

fn bits(mut mask: usize) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let bit = 1 << mask.trailing_zeros();
        mask ^= bit;
        Some(bit)
    })
}

fn position(bit: usize) -> usize {
    bit.trailing_zeros() as usize
}

fn cardinality(mask: usize) -> usize {
    mask.count_ones() as usize
}

fn require_enumeration(
    limits: TcsLimits,
    states: usize,
    operations_per_state: usize,
) -> Result<()> {
    limits.require_states(states)?;
    let work = states
        .checked_mul(operations_per_state)
        .ok_or(TcsError::LimitExceeded("matroid enumeration work"))?;
    limits.require_work(work)
}

#[derive(Clone, Copy)]
enum Family {
    Bases,
    Independent,
    Circuits,
}

fn family_ranks(supplied: &[bool], kind: Family) -> Box<[u8]> {
    let states = supplied.len();
    let mut candidates = supplied.to_vec();
    match kind {
        Family::Bases => {
            for bit in bits(states - 1) {
                for mask in (0..states).filter(|mask| mask & bit == 0) {
                    candidates[mask] |= candidates[mask | bit];
                }
            }
        }
        Family::Independent => {}
        Family::Circuits => {
            for bit in bits(states - 1) {
                for mask in (0..states).filter(|mask| mask & bit != 0) {
                    candidates[mask] |= candidates[mask ^ bit];
                }
            }
            for candidate in &mut candidates {
                *candidate = !*candidate;
            }
        }
    }
    let mut ranks: Box<[u8]> = candidates
        .into_iter()
        .enumerate()
        .map(|(mask, independent)| {
            if independent {
                cardinality(mask) as u8
            } else {
                0
            }
        })
        .collect();
    for bit in bits(states - 1) {
        for mask in (0..states).filter(|mask| mask & bit != 0) {
            ranks[mask] = ranks[mask].max(ranks[mask ^ bit]);
        }
    }
    ranks
}

fn validate_ranks(ranks: &[u8]) -> Result<()> {
    // The rank at ∅ is already zero: every sampled or derived rank is at most |S|.
    // Edge and square inequalities on the Boolean lattice imply the global axioms.
    for (mask, &rank) in ranks.iter().enumerate() {
        for a in bits(mask) {
            let previous = ranks[mask ^ a];
            if rank < previous || rank > previous + 1 {
                return Err(TcsError::InvalidInput(
                    "matroid rank violates monotonicity or the unit increment bound",
                ));
            }
            for b in bits(mask & (a - 1)) {
                if rank + ranks[mask ^ a ^ b] > previous + ranks[mask ^ b] {
                    return Err(TcsError::InvalidInput("matroid rank is not submodular"));
                }
            }
        }
    }
    Ok(())
}

fn validation_work(width: usize) -> usize {
    1 + width + width * width.saturating_sub(1) / 2
}

fn graphic_states(edge_count: usize, limits: TcsLimits) -> Result<usize> {
    let states = table_states(edge_count)?;
    require_enumeration(limits, states, (edge_count + 1) * (2 * edge_count + 1))?;
    Ok(states)
}

fn matrix_input<T>(
    column_labels: &[usize],
    rows: &[Vec<T>],
    limits: TcsLimits,
) -> Result<(Box<[usize]>, Vec<usize>, usize)> {
    let (ground, states) = ground_set(column_labels)?;
    let (height, width) = (rows.len(), ground.len());
    limits.require_matrix(height, width)?;
    let work_per_subset = height
        .max(1)
        .checked_mul(width + 1)
        .and_then(|entries| entries.checked_mul(height.min(width) + 1))
        .ok_or(TcsError::LimitExceeded("matroid matrix elimination work"))?;
    require_enumeration(limits, states, work_per_subset)?;
    if rows.iter().any(|row| row.len() != width) {
        return Err(TcsError::InvalidInput(
            "matroid matrix row does not match the ground set",
        ));
    }
    let mut columns: Vec<_> = (0..width).collect();
    columns.sort_unstable_by_key(|&column| column_labels[column]);
    Ok((ground, columns, states))
}

fn shift_by_minus_one(coefficients: &mut [BigInt], stride: usize) {
    // Horner substitution along one exponent axis; `stride` groups parallel coefficients.
    let degree = coefficients.len() / stride - 1;
    for start in (0..degree).rev() {
        for term in start..degree {
            let (lower, upper) = coefficients.split_at_mut((term + 1) * stride);
            for (coefficient, next) in lower[term * stride..].iter_mut().zip(&upper[..stride]) {
                *coefficient -= next;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use num_rational::BigRational;
    use num_traits::One;
    use symrs_algebra::modular::Zp64;
    use symrs_algebra::{Monomial, UniPolynomial};

    use super::*;
    use crate::graph::UndirectedGraph;
    use crate::spectral_graph::{WeightedGraph, chromatic_polynomial, tutte_polynomial};

    #[test]
    fn presentations_agree_and_return_canonical_labels() {
        let limits = TcsLimits::default();
        let ground = [20, 10, 30];
        let bases = [vec![30, 20], vec![10, 30], vec![10, 20]];
        let circuits = [vec![30, 20, 10]];
        let independent = [
            vec![],
            vec![10],
            vec![20],
            vec![30],
            vec![10, 20],
            vec![10, 30],
            vec![20, 30],
        ];
        let uniform =
            Matroid::from_rank_oracle(&ground, |subset| subset.len().min(2), limits).unwrap();
        assert_eq!(
            Matroid::from_bases(&ground, &bases, limits).unwrap(),
            uniform
        );
        assert_eq!(
            Matroid::from_independent_sets(&ground, &independent, limits).unwrap(),
            uniform
        );
        assert_eq!(
            Matroid::from_circuits(&ground, &circuits, limits).unwrap(),
            uniform
        );
        assert_eq!(uniform.ground_set(), &[10, 20, 30]);
        assert_eq!(
            uniform.flats(limits).unwrap(),
            [vec![], vec![10], vec![20], vec![30], vec![10, 20, 30]]
        );
        assert_eq!(uniform.closure(&[30, 10]).unwrap(), vec![10, 20, 30]);
        assert_eq!(
            uniform.bases(limits).unwrap(),
            [vec![10, 20], vec![10, 30], vec![20, 30]]
        );
        assert_eq!(uniform.circuits(limits).unwrap(), [vec![10, 20, 30]]);
        assert!(uniform.is_connected(limits).unwrap());
    }

    #[test]
    fn invalid_inputs_and_resource_limits_are_not_matroids() {
        let limits = TcsLimits::default();
        let e = [0, 1, 2, 3];
        let invalid = [
            Matroid::from_bases(&e, &[], limits),
            Matroid::from_bases(&e, &[vec![0, 1], vec![2, 3]], limits),
            Matroid::from_bases(&e, &[vec![0], vec![0, 1]], limits),
            Matroid::from_independent_sets(&e, &[vec![], vec![0, 1]], limits),
            Matroid::from_independent_sets(
                &e,
                &[vec![], vec![0], vec![1], vec![2], vec![1, 2]],
                limits,
            ),
            Matroid::from_circuits(&e, &[vec![]], limits),
            Matroid::from_circuits(&e, &[vec![0], vec![0, 1]], limits),
            Matroid::from_circuits(&e, &[vec![0, 1], vec![1, 2]], limits),
            Matroid::from_circuits(&e, &[vec![0, 1], vec![1, 0]], limits),
            Matroid::from_rank_oracle(&[0, 0], |s| s.len(), limits),
            Matroid::from_rank_oracle(&e, |s| s.len() + 1, limits),
            Matroid::from_rank_oracle(&e, |s| usize::from(s.len() == 1), limits),
            Matroid::from_rank_oracle(&e, |s| usize::from(s.len() >= 2), limits),
            Matroid::from_graph_edges(2, &[(0, 2)], limits),
        ];
        for result in invalid {
            assert!(
                matches!(result, Err(TcsError::InvalidInput(_))),
                "{result:?}"
            );
        }
        let m = Matroid::from_circuits(&e, &[], limits).unwrap();
        assert!(m.rank(&[1, 1]).is_err());
        assert!(m.closure(&[4]).is_err());
        assert!(matches!(
            m.circuits(limits.with_max_states(15)),
            Err(TcsError::LimitExceeded(_))
        ));
        assert!(matches!(
            m.tutte_polynomial(limits.with_max_work(0)),
            Err(TcsError::LimitExceeded(_))
        ));
        let never_called =
            |_: &[usize]| -> usize { panic!("oracle called before checking resource limits") };
        assert!(matches!(
            Matroid::from_rank_oracle(&e, never_called, limits.with_max_states(15)),
            Err(TcsError::LimitExceeded(_))
        ));
        let wide: Vec<_> = (0..usize::BITS as usize).collect();
        assert!(matches!(
            Matroid::from_circuits(&wide, &[], limits),
            Err(TcsError::LimitExceeded(_))
        ));
    }

    #[test]
    fn graphic_minors_track_parallel_edges_loops_and_labels() {
        let limits = TcsLimits::default();
        let m = Matroid::from_graph_edges(4, &[(2, 2), (0, 1), (1, 0), (1, 2)], limits).unwrap();
        assert_eq!(m.full_rank(), 2);
        assert_eq!(m.circuits(limits).unwrap(), [vec![0], vec![1, 2]]);
        assert_eq!(
            m.components(limits).unwrap(),
            [vec![0], vec![1, 2], vec![3]]
        );
        assert_eq!(m.closure(&[1]).unwrap(), vec![0, 1, 2]);
        assert_eq!(m.connectivity(&[1]).unwrap(), 1);
        assert_eq!(m.connectivity(&[0, 1, 2]).unwrap(), 0);
        assert_eq!(
            m.characteristic_polynomial(limits).unwrap(),
            UniPolynomial::zero()
        );
        let deletion = m.delete(&[2, 0], limits).unwrap();
        assert_eq!(deletion.ground_set(), &[1, 3]);
        assert_eq!(deletion.rank(&[3, 1]).unwrap(), 2);
        let contraction = m.contract(&[1], limits).unwrap();
        assert_eq!(contraction.ground_set(), &[0, 2, 3]);
        assert_eq!(contraction.circuits(limits).unwrap(), [vec![0], vec![2]]);
        let dual = m.dual(limits).unwrap();
        assert_eq!(dual.dual(limits).unwrap(), m);
        assert_eq!(
            dual.delete(&[1], limits).unwrap(),
            contraction.dual(limits).unwrap()
        );
        let empty = m.contract(&[0, 1, 2, 3], limits).unwrap();
        assert_eq!(empty.bases(limits).unwrap(), [Vec::<usize>::new()]);
        assert!(!empty.is_connected(limits).unwrap());
        assert_eq!(
            empty.characteristic_polynomial(limits).unwrap(),
            UniPolynomial::one()
        );
    }

    #[test]
    fn k4_tutte_dual_and_chromatic_identity() {
        let limits = TcsLimits::default();
        let edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
        let graph = UndirectedGraph::new(5, &edges, limits).unwrap();
        let weighted = WeightedGraph::new(
            5,
            edges
                .into_iter()
                .map(|(u, v)| (u, v, BigRational::one()))
                .collect(),
        )
        .unwrap();
        let m = Matroid::from_graph(&graph, limits).unwrap();
        let tutte = m.tutte_polynomial(limits).unwrap();
        assert_eq!(
            tutte.terms.values().cloned().sum::<BigRational>(),
            integer(16)
        );
        assert_eq!(tutte, tutte_polynomial(&weighted, limits).unwrap());
        assert_eq!(m.bases(limits).unwrap().len(), 16);
        let characteristic = m.characteristic_polynomial(limits).unwrap();
        assert_eq!(characteristic.coefficients(), [-6, 11, -6, 1].map(integer));
        let q_squared = UniPolynomial::from_coefficients([0, 0, 1].map(integer));
        assert_eq!(
            characteristic.mul(&q_squared),
            chromatic_polynomial(&weighted, limits).unwrap()
        );

        // Use a non-self-dual example so swapping x and y is observable.
        let triangle = Matroid::from_graph_edges(3, &[(0, 1), (1, 2), (2, 0)], limits).unwrap();
        let original = triangle.tutte_polynomial(limits).unwrap();
        let dual = triangle
            .dual(limits)
            .unwrap()
            .tutte_polynomial(limits)
            .unwrap();
        assert_ne!(original, dual);
        assert_eq!(original.terms.len(), dual.terms.len());
        for (monomial, coefficient) in original.terms {
            assert_eq!(
                dual.terms[&Monomial(Box::new([monomial.0[1], monomial.0[0]]))],
                coefficient
            );
        }
    }

    #[test]
    fn exact_representations_respect_order_and_field() {
        let limits = TcsLimits::default();
        let ground = [40, 20, 10, 30];
        let half = BigRational::new(1.into(), 2.into());
        let third = BigRational::new(1.into(), 3.into());
        let rows = [
            vec![half.clone(), third.clone(), integer(0), integer(0)],
            vec![integer(0), third, half, integer(0)],
        ];
        let q = Matroid::from_rational_matrix(&ground, &rows, limits).unwrap();
        let f2 = Zp64::new(2).unwrap();
        let p =
            Matroid::from_zp64_matrix(&ground, f2, &[vec![3, 3, 2, 0], vec![0, 3, 3, 0]], limits)
                .unwrap();
        assert_eq!(p, q);
        assert_eq!(q.circuits(limits).unwrap(), [vec![30], vec![10, 20, 40]]);
        assert_eq!(q.rank(&[20, 40]).unwrap(), 2);
        assert_eq!(q.rank(&[30, 40]).unwrap(), 1);
        assert!(Matroid::from_rational_matrix(&ground, &[vec![integer(1)]], limits).is_err());
        assert!(
            Matroid::from_rational_matrix(
                &[0],
                &[vec![BigRational::new_raw(1.into(), 0.into())]],
                limits
            )
            .is_err()
        );
        let raw = [vec![BigRational::new_raw((-2).into(), (-4).into())]];
        assert_eq!(
            Matroid::from_rational_matrix(&[0], &raw, limits)
                .unwrap()
                .full_rank(),
            1
        );
        assert!(matches!(
            Matroid::from_rational_matrix(&ground, &rows, limits.with_max_matrix_entries(7)),
            Err(TcsError::LimitExceeded(_))
        ));
        assert_eq!(
            Matroid::from_rational_matrix(&ground, &[], limits)
                .unwrap()
                .full_rank(),
            0
        );

        let two = [1, 0];
        let q = Matroid::from_rational_matrix(
            &two,
            &[vec![integer(1), integer(1)], vec![integer(1), integer(-1)]],
            limits,
        )
        .unwrap();
        let p = Matroid::from_zp64_matrix(&two, f2, &[vec![1, 1], vec![1, 1]], limits).unwrap();
        assert_eq!((q.full_rank(), p.full_rank()), (2, 1));
    }

    #[test]
    fn intersection_uses_an_exchange_path_and_certifies_optimality() {
        let limits = TcsLimits::default();
        let e = [0, 1, 2];
        let first = Matroid::from_circuits(&e, &[vec![0, 1]], limits).unwrap();
        let second = Matroid::from_circuits(&e, &[vec![0, 2]], limits).unwrap();
        let certificate = matroid_intersection(&first, &second, limits).unwrap();
        assert_eq!(certificate.common_independent_set, [1, 2]);
        assert!(certificate.verify(&first, &second).unwrap());
        let mut tampered = certificate;
        tampered.common_independent_set.pop();
        assert!(!tampered.verify(&first, &second).unwrap());
        assert!(matches!(
            matroid_intersection(&first, &second, limits.with_max_work(0)),
            Err(TcsError::LimitExceeded(_))
        ));

        let left = Matroid::from_circuits(&e, &[vec![2]], limits).unwrap();
        let right = Matroid::from_circuits(&[2, 1, 0], &[vec![0]], limits).unwrap();
        let mut certificate = matroid_intersection(&left, &right, limits).unwrap();
        assert_eq!(certificate.common_independent_set, [1]);
        assert_eq!(certificate.rank_partition, [1, 2]);
        assert!(certificate.verify(&left, &right).unwrap());
        certificate.rank_partition.clear();
        assert!(!certificate.verify(&left, &right).unwrap());
        certificate.rank_partition = vec![1, 1];
        assert!(!certificate.verify(&left, &right).unwrap());
        let mismatched = Matroid::from_circuits(&[1, 2, 3], &[], limits).unwrap();
        assert!(certificate.verify(&left, &mismatched).is_err());
        assert!(matroid_intersection(&left, &mismatched, limits).is_err());
    }

    #[test]
    fn intersection_matches_exhaustive_search_on_all_three_element_matroids() {
        let limits = TcsLimits::default();
        let ground = [3, 5, 9];
        let subsets: Vec<Vec<_>> = (0..8).map(|mask| labels(&ground, mask).collect()).collect();
        let matroids: Vec<_> = (0..256)
            .filter_map(|family| {
                let sets: Vec<_> = bits(family)
                    .map(|bit| subsets[position(bit)].clone())
                    .collect();
                Matroid::from_independent_sets(&ground, &sets, limits).ok()
            })
            .collect();
        assert_eq!(matroids.len(), 16);
        for first in &matroids {
            for second in &matroids {
                let expected = subsets
                    .iter()
                    .filter(|subset| {
                        first.is_independent(subset).unwrap()
                            && second.is_independent(subset).unwrap()
                    })
                    .map(Vec::len)
                    .max()
                    .unwrap();
                let result = matroid_intersection(first, second, limits).unwrap();
                assert_eq!(result.common_independent_set.len(), expected);
                assert!(result.verify(first, second).unwrap());
            }
        }
    }

    fn integer(value: i32) -> BigRational {
        BigRational::from_integer(value.into())
    }
}
