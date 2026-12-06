//! The integral Khovanov cube, split by quantum grading.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use symrs_algebra::linear::normal_forms::DenseMatrix;

use crate::complex::CellularChains;
use crate::field::Zp64;
use crate::homology::{AbelianGroup, field_homology, integer_homology};
use crate::matrix::matrix;
use crate::{Result, TopologyError};

use super::diagram::Resolution;
use super::{KnotsLimits, LaurentPolynomial, LinkDiagram, check_limit};

/// An unreduced Khovanov cochain complex, certified over the integers.
/// Bidegrees `(i, j)` are homological and quantum, respectively.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KhovanovComplex {
    max_i: i32,
    gradings: BTreeMap<i32, CellularChains>,
    euler: LaurentPolynomial<1>,
}

impl LinkDiagram {
    /// Builds the signed cube of resolutions and checks `d² = 0` and the Jones
    /// graded Euler characteristic before returning the complex.
    pub fn khovanov(&self, limits: KnotsLimits) -> Result<KhovanovComplex> {
        let (positive, negative) = self.sign_counts();
        let vertices = self.enhanced_vertices(limits)?;
        let n = self.crossing_count();
        let mut counts = BTreeMap::new();
        let indexed = index_cube(
            vertices,
            &mut counts,
            n,
            positive as i32 - 2 * negative as i32,
        );
        let mut matrices = allocate_differentials(&counts, limits)?;
        populate_differentials(&indexed, &mut matrices, n);
        let gradings = matrices
            .into_iter()
            .map(|(j, boundaries)| {
                Ok((
                    j,
                    CellularChains::new(counts.remove(&j).expect("quantum grading"), boundaries)?,
                ))
            })
            .collect::<Result<_>>()?;
        let mut euler = LaurentPolynomial::default();
        for ([degree], coefficient) in self.jones_in_khovanov_variable(limits)?.terms() {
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
            gradings,
            euler,
        };
        result.verify_euler(
            result.graded_ranks(|chains, degree| Ok(chains.cell_counts()[degree]))?,
        )?;
        Ok(result)
    }

    fn enhanced_vertices(&self, limits: KnotsLimits) -> Result<Vec<(Resolution, usize)>> {
        let states = self.checked_cube_size(limits)?;
        let limit = limits.max_khovanov_generators;
        let resource = "Khovanov generators";
        check_limit(resource, states, limit)?;
        let mut total = 0_usize;
        let mut vertices = Vec::with_capacity(states);
        for state in 0..states {
            let resolution = self.resolve(state)?;
            let generators = u32::try_from(resolution.circles())
                .ok()
                .and_then(|count| 1_usize.checked_shl(count))
                .ok_or(TopologyError::KnotLimit { resource, limit })?;
            total = total
                .checked_add(generators)
                .ok_or(TopologyError::KnotLimit { resource, limit })?;
            check_limit(resource, total, limit)?;
            vertices.push((resolution, generators));
        }
        Ok(vertices)
    }
}

impl KhovanovComplex {
    /// The differential from `(i, j)` to `(i+1, j)`, with target rows and source columns.
    pub fn differential(&self, i: i32, j: i32) -> Option<&DenseMatrix<BigInt>> {
        let degree = usize::try_from(self.max_i.checked_sub(i)?).ok()?;
        self.gradings.get(&j)?.boundary(degree)
    }

    /// The polynomial `χ_q`, checked against `(q + q^-1) V(q²)` with `t^(1/2) = -q`.
    pub fn euler_characteristic(&self) -> &LaurentPolynomial<1> {
        &self.euler
    }

    /// Nonzero integral groups, with free rank and Smith invariant factors.
    pub fn integral_homology(&self) -> Result<BTreeMap<(i32, i32), AbelianGroup>> {
        let groups = self.graded_ranks(integer_homology)?;
        self.verify_euler(
            groups
                .iter()
                .map(|(&degree, group)| (degree, group.betti())),
        )?;
        Ok(groups
            .into_iter()
            .filter(|(_, group)| group.betti() != 0 || !group.torsion().is_empty())
            .collect())
    }

    /// Nonzero graded Betti numbers over the field of the specified prime order.
    pub fn modular_homology(&self, prime: u64) -> Result<BTreeMap<(i32, i32), usize>> {
        let field = Zp64::new(prime).ok_or(TopologyError::InvalidPrime(prime))?;
        let groups = self.graded_ranks(|chains, degree| field_homology(chains, degree, field))?;
        self.verify_euler(groups.iter().map(|(&degree, &rank)| (degree, rank)))?;
        Ok(groups.into_iter().filter(|(_, rank)| *rank != 0).collect())
    }

    fn graded_ranks<T>(
        &self,
        mut evaluate: impl FnMut(&CellularChains, usize) -> Result<T>,
    ) -> Result<BTreeMap<(i32, i32), T>> {
        let mut ranks = BTreeMap::new();
        for (&j, chains) in &self.gradings {
            for (degree, &dimension) in chains.cell_counts().iter().enumerate() {
                if dimension != 0 {
                    ranks.insert((self.max_i - degree as i32, j), evaluate(chains, degree)?);
                }
            }
        }
        Ok(ranks)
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

fn index_cube(
    vertices: Vec<(Resolution, usize)>,
    counts: &mut BTreeMap<i32, Vec<usize>>,
    n: usize,
    shift: i32,
) -> Vec<IndexedVertex> {
    vertices
        .into_iter()
        .enumerate()
        .map(|(state, (resolution, generators))| {
            let ones = state.count_ones() as usize;
            let offset = ones as i32 + shift + resolution.circles() as i32;
            let generators = (0..generators)
                .map(|labels| {
                    let j = offset - 2 * labels.count_ones() as i32;
                    let entry = &mut counts.entry(j).or_insert_with(|| vec![0; n + 1])[n - ones];
                    let index = *entry;
                    *entry += 1;
                    (j, index)
                })
                .collect();
            IndexedVertex {
                resolution,
                generators,
            }
        })
        .collect()
}

fn allocate_differentials(
    counts: &BTreeMap<i32, Vec<usize>>,
    limits: KnotsLimits,
) -> Result<BTreeMap<i32, Vec<DenseMatrix<BigInt>>>> {
    let mut total = 0_usize;
    counts
        .iter()
        .map(|(&j, dimensions)| {
            let matrices = dimensions
                .windows(2)
                .map(|pair| {
                    let entries = pair[0]
                        .checked_mul(pair[1])
                        .ok_or(TopologyError::SizeOverflow)?;
                    total = total
                        .checked_add(entries)
                        .ok_or(TopologyError::SizeOverflow)?;
                    check_limit("Khovanov matrix entries", total, limits.max_matrix_entries)?;
                    matrix(pair[0], pair[1], |_, _| BigInt::ZERO)
                })
                .collect::<Result<_>>()?;
            Ok((j, matrices))
        })
        .collect()
}

fn populate_differentials(
    vertices: &[IndexedVertex],
    matrices: &mut BTreeMap<i32, Vec<DenseMatrix<BigInt>>>,
    n: usize,
) {
    for (state, source) in vertices.iter().enumerate() {
        let degree = n - state.count_ones() as usize;
        for crossing in 0..n {
            let bit = 1 << crossing;
            if state & bit != 0 {
                continue;
            }
            let target = &vertices[state | bit];
            let saddle = source.resolution.saddle_to(&target.resolution, crossing);
            let sign = if (state & (bit - 1)).count_ones().is_multiple_of(2) {
                1
            } else {
                -1
            };
            for (labels, &(j, column)) in source.generators.iter().enumerate() {
                for image in saddle.image(labels).into_iter().flatten() {
                    let (target_j, row) = target.generators[image];
                    assert_eq!(
                        j, target_j,
                        "the Frobenius saddle preserves the shifted grading"
                    );
                    matrices.get_mut(&j).expect("quantum grading")[degree - 1][(row, column)] +=
                        sign;
                }
            }
        }
    }
}
