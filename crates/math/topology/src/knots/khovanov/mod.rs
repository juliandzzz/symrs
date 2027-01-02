//! The integral Khovanov cube, split by quantum grading.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use num_bigint::BigInt;
use symrs_algebra::linear::normal_forms::DenseMatrix;
use symrs_algebra::linear::sparse_zp64::SparseMatrixZp64;
use symrs_core::{BudgetExceeded, WorkGuard, check_cancelled};

use crate::field::Zp64;
use crate::homology::AbelianGroup;
use crate::matrix::{checked_entry_count, matrix};
use crate::{Result, TopologyError};

use super::diagram::Resolution;
use super::polynomial::KauffmanSum;
use super::{KnotsLimits, LaurentPolynomial, LinkDiagram, check_limit};

mod integral;

/// An unreduced Khovanov cochain complex, certified over the integers.
/// Bidegrees `(i, j)` are homological and quantum, respectively.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KhovanovComplex {
    max_i: i32,
    gradings: BTreeMap<i32, Vec<ChainGroup>>,
    matrix_limit: usize,
    euler: LaurentPolynomial<1>,
}

impl LinkDiagram {
    /// Builds the signed cube of resolutions and checks `d² = 0` and the Jones
    /// graded Euler characteristic before returning the complex.
    pub fn khovanov(&self, limits: KnotsLimits) -> Result<KhovanovComplex> {
        let (positive, negative) = self.sign_counts();
        let states = self.checked_cube_size(limits)?;
        check_limit(
            "Khovanov generators",
            states,
            limits.max_khovanov_generators,
        )?;
        let n = self.crossing_count();
        let shift = positive as i32 - 2 * negative as i32;
        let mut cube = Cube::new(limits);
        let mut sum = KauffmanSum::default();
        let mut frontier = BTreeMap::new();
        for state in 0..states {
            check_cancelled()?;
            let resolution = self.resolve(state)?;
            sum.record(n, state, resolution.circles());
            let ones = state.count_ones() as usize;
            let target = cube.index(resolution, n, ones, shift)?;
            let mut incoming = state;
            while incoming != 0 {
                let crossing = incoming.trailing_zeros() as usize;
                let bit = 1_usize << crossing;
                let source = state ^ bit;
                cube.saddle(&frontier[&source], &target, crossing, state, n - ones + 1)?;
                // This was the largest unset bit of the source: no later edge uses it.
                if bit > (states - 1) ^ state {
                    frontier.remove(&source);
                }
                incoming &= incoming - 1;
            }
            frontier.insert(state, target);
        }
        let jones = sum
            .bracket(limits)?
            .normalize_writhe(self.writhe())?
            .in_khovanov_variable();
        let mut euler = LaurentPolynomial::default();
        for ([degree], coefficient) in jones.terms() {
            euler.add_term(
                [degree.checked_add(1).ok_or(TopologyError::SizeOverflow)?],
                coefficient.clone(),
            );
            euler.add_term(
                [degree.checked_sub(1).ok_or(TopologyError::SizeOverflow)?],
                coefficient.clone(),
            );
        }
        let result = KhovanovComplex {
            max_i: positive as i32,
            gradings: cube.gradings,
            matrix_limit: limits.max_matrix_entries,
            euler,
        };
        for groups in result.gradings.values() {
            check_differentials(groups)?;
        }
        result.verify_euler(result.gradings.iter().flat_map(|(&j, groups)| {
            groups.iter().enumerate().map(move |(degree, group)| {
                ((positive as i32 - degree as i32, j), group.columns.len())
            })
        }))?;
        Ok(result)
    }
}

impl KhovanovComplex {
    /// The differential from `(i, j)` to `(i+1, j)`, with target rows and source columns.
    /// Explicit access materializes and caches this entire dense matrix, independent
    /// of the sparse construction budget. Neither homology method needs this view.
    pub fn differential(&self, i: i32, j: i32) -> Option<&DenseMatrix<BigInt>> {
        let degree = usize::try_from(self.max_i.checked_sub(i)?).ok()?;
        let groups = self.gradings.get(&j)?;
        let rows = groups.get(degree.checked_sub(1)?)?.columns.len();
        let group = groups.get(degree)?;
        Some(group.dense.get_or_init(|| {
            let mut dense = matrix(rows, group.columns.len(), |_, _| BigInt::ZERO)
                .expect("differential shape checked when certifying the complex");
            for (col, generator) in group.columns.iter().enumerate() {
                for &(row, sign) in &generator.image {
                    dense[(row, col)] = BigInt::from(sign);
                }
            }
            dense
        }))
    }

    /// The polynomial `χ_q`, checked against `(q + q^-1) V(q²)` with `t^(1/2) = -q`.
    pub fn euler_characteristic(&self) -> &LaurentPolynomial<1> {
        &self.euler
    }

    /// Nonzero integral groups, with free rank and Smith invariant factors.
    pub fn integral_homology(&self) -> Result<BTreeMap<(i32, i32), AbelianGroup>> {
        let mut groups = BTreeMap::new();
        for (&j, grading) in &self.gradings {
            let homology = integral::homology(grading, self.matrix_limit)?;
            for (degree, group) in homology {
                groups.insert((self.max_i - degree as i32, j), group);
            }
        }
        self.verify_euler(
            groups
                .iter()
                .map(|(&degree, group)| (degree, group.betti())),
        )?;
        Ok(groups)
    }

    /// Nonzero graded Betti numbers over the field of the specified prime order.
    pub fn modular_homology(&self, prime: u64) -> Result<BTreeMap<(i32, i32), usize>> {
        let field = Zp64::new(prime).ok_or(TopologyError::InvalidPrime(prime))?;
        let mut groups = BTreeMap::new();
        for (&j, grading) in &self.gradings {
            let mut paired = Vec::new();
            for (degree, group) in grading.iter().enumerate().rev() {
                let rows = degree
                    .checked_sub(1)
                    .map_or(0, |d| grading[d].columns.len());
                let (rank, pivots) = group.reduce(field, &paired, rows)?;
                paired = pivots;
                if rank == 0 {
                    continue;
                }
                let i = self.max_i - degree as i32;
                *groups.entry((i, j)).or_default() += rank;
                if prime == 2 {
                    // Over F₂ the sum ∂ of X → 1 on all circles is a chain map
                    // with ∂² = 0 and ∂x + x∂ = 1 for marked multiplication x.
                    // Thus C = xC ⊕ ∂(xC), with the latter shifted up by two.
                    *groups.entry((i, j + 2)).or_default() += rank;
                }
            }
        }
        self.verify_euler(groups.iter().map(|(&degree, &rank)| (degree, rank)))?;
        Ok(groups)
    }

    fn verify_euler(&self, ranks: impl IntoIterator<Item = ((i32, i32), usize)>) -> Result<()> {
        let mut euler = LaurentPolynomial::default();
        for ((i, j), rank) in ranks {
            let rank = BigInt::from(rank);
            euler.add_term([j], if i % 2 == 0 { rank } else { -rank });
        }
        if euler != self.euler {
            return Err(TopologyError::KnotEulerMismatch);
        }
        Ok(())
    }
}

struct IndexedVertex {
    resolution: Resolution,
    generators: Vec<(i32, usize)>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct Generator {
    marked_x: bool,
    image: Vec<(usize, i8)>,
}

/// One column per enhanced state, including generators with zero image.
/// Different crossings land in distinct resolutions, so every incidence is ±1.
#[derive(Clone, Debug, Default, Eq)]
struct ChainGroup {
    columns: Vec<Generator>,
    dense: OnceLock<DenseMatrix<BigInt>>,
}

impl PartialEq for ChainGroup {
    fn eq(&self, other: &Self) -> bool {
        self.columns == other.columns
    }
}

impl ChainGroup {
    // The incoming pivot rows project its image isomorphically onto those
    // coordinates. The remaining generators therefore span a direct complement;
    // d² = 0 lets us ignore all paired columns of the outgoing map.
    fn reduce(&self, field: Zp64, paired: &[usize], rows: usize) -> Result<(usize, Vec<usize>)> {
        check_cancelled()?;
        let mut active: Vec<_> = self
            .columns
            .iter()
            .map(|g| field.characteristic() != 2 || g.marked_x)
            .collect();
        for &index in paired {
            active[index] = false;
        }
        let dimension = active.iter().filter(|&&keep| keep).count();
        if rows == 0 || dimension == 0 {
            return Ok((dimension, Vec::new()));
        }
        let minus_one = field.neg(1);
        let columns = self
            .columns
            .iter()
            .zip(active)
            .filter_map(|(column, keep)| keep.then_some(column));
        // Form the transpose: its pivot column IDs are precisely the generator
        // indices to clear in the next chain group.
        let entries = columns.enumerate().flat_map(|(col, column)| {
            column
                .image
                .iter()
                .map(move |&(row, sign)| (col, row, if sign < 0 { minus_one } else { 1 }))
        });
        let matrix = SparseMatrixZp64::try_from_triplets(field, dimension, rows, entries)?
            .ok_or(TopologyError::SizeOverflow)?;
        let (_, pivots) = matrix.try_pivot_minor()?;
        Ok((dimension - pivots.len(), pivots))
    }
}

struct Cube {
    gradings: BTreeMap<i32, Vec<ChainGroup>>,
    generators: WorkGuard,
    entries: WorkGuard,
}

impl Cube {
    fn new(limits: KnotsLimits) -> Self {
        Self {
            gradings: BTreeMap::new(),
            generators: WorkGuard::with_limit(Some(limits.max_khovanov_generators)),
            entries: WorkGuard::with_limit(Some(limits.max_matrix_entries)),
        }
    }

    fn index(
        &mut self,
        resolution: Resolution,
        n: usize,
        ones: usize,
        shift: i32,
    ) -> Result<IndexedVertex> {
        let circles =
            u32::try_from(resolution.circles()).map_err(|_| TopologyError::SizeOverflow)?;
        let count = 1_usize
            .checked_shl(circles)
            .ok_or(TopologyError::SizeOverflow)?;
        self.generators
            .charge(count)
            .map_err(|e| budget_error(e, "Khovanov generators"))?;
        let offset = ones as i32 + shift + circles as i32;
        let mut generators = Vec::new();
        generators
            .try_reserve_exact(count)
            .map_err(|_| TopologyError::SizeOverflow)?;
        for labels in 0..count {
            check_cancelled()?;
            let j = offset - 2 * labels.count_ones() as i32;
            let grading = self
                .gradings
                .entry(j)
                .or_insert_with(|| vec![ChainGroup::default(); n + 1]);
            let columns = &mut grading[n - ones].columns;
            generators.push((j, columns.len()));
            columns
                .try_reserve(1)
                .map_err(|_| TopologyError::SizeOverflow)?;
            // Circle zero always contains the same marked point: the first
            // free circle when present, otherwise the first port.
            columns.push(Generator {
                marked_x: labels & 1 != 0,
                image: Vec::new(),
            });
        }
        Ok(IndexedVertex {
            resolution,
            generators,
        })
    }

    fn saddle(
        &mut self,
        source: &IndexedVertex,
        target: &IndexedVertex,
        crossing: usize,
        state: usize,
        degree: usize,
    ) -> Result<()> {
        // The three nonzero structure constants of either Frobenius saddle
        // repeat for each labeling of the unaffected circles.
        let larger = source.generators.len().max(target.generators.len());
        self.entries
            .charge(3 * (larger / 4))
            .map_err(|e| budget_error(e, "Khovanov matrix entries"))?;
        let saddle = source.resolution.saddle_to(&target.resolution, crossing);
        let lower = state & ((1_usize << crossing) - 1);
        let sign = if lower.count_ones().is_multiple_of(2) {
            1
        } else {
            -1
        };
        for (labels, &(j, column)) in source.generators.iter().enumerate() {
            check_cancelled()?;
            for image in saddle.image(labels).into_iter().flatten() {
                let (target_j, row) = target.generators[image];
                assert_eq!(
                    j, target_j,
                    "the Frobenius saddle preserves the shifted grading"
                );
                let grading = self.gradings.get_mut(&j).expect("indexed source");
                grading[degree].columns[column].image.push((row, sign));
            }
        }
        Ok(())
    }
}

fn budget_error(error: BudgetExceeded, resource: &'static str) -> TopologyError {
    match error {
        BudgetExceeded::Cancelled(e) => e.into(),
        BudgetExceeded::Exhausted { limit } => TopologyError::KnotLimit { resource, limit },
        BudgetExceeded::Overflow => TopologyError::SizeOverflow,
    }
}

fn check_differentials(groups: &[ChainGroup]) -> Result<()> {
    for (index, pair) in groups.windows(2).enumerate() {
        let [target, source] = pair else {
            unreachable!()
        };
        checked_entry_count::<BigInt>(target.columns.len(), source.columns.len())?;
        let Some(previous) = index.checked_sub(1) else {
            continue;
        };
        // The composite is zero after each successful column, so the next
        // column can reuse the same row accumulator without clearing it.
        let mut composite = vec![0_i32; groups[previous].columns.len()];
        for column in &source.columns {
            check_cancelled()?;
            let mut nonzero = 0;
            for &(middle, sign) in &column.image {
                for &(row, next) in &target.columns[middle].image {
                    let entry = &mut composite[row];
                    nonzero += usize::from(*entry == 0);
                    *entry += i32::from(sign * next);
                    nonzero -= usize::from(*entry == 0);
                }
            }
            if nonzero != 0 {
                return Err(TopologyError::BoundarySquared { degree: index + 1 });
            }
        }
    }
    Ok(())
}
