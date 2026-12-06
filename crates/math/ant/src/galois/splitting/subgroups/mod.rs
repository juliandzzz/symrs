//! Bounded subgroup lattices and fixed fields inside a rational splitting field.

use std::collections::{BTreeMap, BTreeSet};

use num_rational::BigRational;
use symrs_algebra::extension::{AlgExtElem, AlgebraicExtension, ExtPoly};

use super::{Automorphism, SplittingField, algebra_error, lift_coordinates};
use crate::{AntError, Result};

/// Work bounds for subgroup enumeration and fixed-field generators.
#[derive(Clone, Copy, Debug)]
pub struct SubgroupLimits {
    max_subgroups: usize,
    max_generator_shifts: usize,
}

impl Default for SubgroupLimits {
    fn default() -> Self {
        Self {
            max_subgroups: 512,
            max_generator_shifts: 64,
        }
    }
}

impl SubgroupLimits {
    /// Bounds the total number of subgroups, including the trivial and full subgroups.
    #[must_use]
    pub const fn with_max_subgroups(mut self, count: usize) -> Self {
        self.max_subgroups = count;
        self
    }

    /// Bounds the number of nonnegative integer shifts tried per fixed-field generator.
    #[must_use]
    pub const fn with_max_generator_shifts(mut self, count: usize) -> Self {
        self.max_generator_shifts = count;
        self
    }
}

/// A subgroup of the automorphisms of a specific splitting field.
#[derive(Clone, Debug)]
pub struct Subgroup {
    members: u64,
    fixed_field_degree: usize,
}

impl Subgroup {
    /// Indices into the lattice’s sorted list of automorphism permutations.
    pub fn member_indices(&self) -> impl Iterator<Item = usize> {
        indices(self.members)
    }

    /// The number of automorphisms in this subgroup.
    pub fn order(&self) -> usize {
        self.members.count_ones() as usize
    }

    /// The degree over Q of the subgroup’s fixed field.
    pub fn fixed_field_degree(&self) -> usize {
        self.fixed_field_degree
    }
}

/// The complete inclusion lattice of automorphism subgroups of a splitting field.
/// Its order is reversed under the correspondence with intermediate fields.
#[derive(Debug)]
pub struct SubgroupLattice<'a> {
    field: &'a AlgebraicExtension,
    automorphisms: Vec<Automorphism>,
    products: Vec<Vec<usize>>,
    subgroups: Vec<Subgroup>,
    covers: Vec<(usize, usize)>,
    max_generator_shifts: usize,
}

impl SubgroupLattice<'_> {
    /// The same lexicographic action as `SplittingField::automorphism_permutations`.
    pub fn automorphism_permutations(&self) -> impl ExactSizeIterator<Item = &[usize]> {
        self.automorphisms
            .iter()
            .map(|element| element.permutation.as_slice())
    }

    /// Subgroups in increasing order of size, with ties ordered by membership mask.
    pub fn subgroups(&self) -> &[Subgroup] {
        &self.subgroups
    }

    /// Pairs `(lower, upper)` of subgroup indices for the immediate inclusions.
    pub fn cover_relations(&self) -> &[(usize, usize)] {
        &self.covers
    }

    /// Generates the fixed field as a subfield of the original splitting field.
    /// Returns an error for an invalid subgroup index or an exhausted shift budget.
    pub fn fixed_field_generator(&self, subgroup_index: usize) -> Result<AlgExtElem> {
        let subgroup = self
            .subgroups
            .get(subgroup_index)
            .ok_or(AntError::InvalidInput("subgroup index out of bounds"))?;
        if self.max_generator_shifts == 0 {
            return Err(AntError::ResourceLimit("fixed-field generator shifts"));
        }
        let orbit = self.generator_orbit_polynomial(subgroup)?;
        let differences = self.conjugate_differences(&orbit, subgroup)?;
        // For each other coset, a nonzero polynomial records its difference from the
        // identity coset. A shift avoiding all their roots yields stabilizer exactly H.
        'shifts: for shift in 0..self.max_generator_shifts {
            let scalar = self
                .field
                .from_rational(BigRational::from_integer(shift.into()));
            for difference in &differences {
                if difference
                    .evaluate(&scalar)
                    .map_err(algebra_error)?
                    .is_zero()
                {
                    continue 'shifts;
                }
            }
            return orbit.evaluate(&scalar).map_err(algebra_error);
        }
        Err(AntError::ResourceLimit("fixed-field generator shifts"))
    }

    fn generator_orbit_polynomial(&self, subgroup: &Subgroup) -> Result<ExtPoly> {
        subgroup
            .member_indices()
            .try_fold(ExtPoly::one(self.field), |orbit, i| {
                let linear = ExtPoly::new(
                    self.field,
                    vec![self.automorphisms[i].image.neg(), self.field.one()],
                )?;
                orbit.mul(&linear)
            })
            .map_err(algebra_error)
    }

    fn conjugate_differences(&self, orbit: &ExtPoly, subgroup: &Subgroup) -> Result<Vec<ExtPoly>> {
        let coordinates: Vec<_> = (0..=subgroup.order())
            .map(|j| lift_coordinates(&orbit.coefficient(j), self.field))
            .collect();
        let mut seen = subgroup.members;
        let mut differences = Vec::new();
        for (i, automorphism) in self.automorphisms.iter().enumerate() {
            if seen & singleton(i) != 0 {
                continue;
            }
            for member in subgroup.member_indices() {
                seen |= singleton(self.products[i][member]);
            }
            let image = coordinates
                .iter()
                .map(|coordinate| coordinate.evaluate(&automorphism.image))
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(algebra_error)?;
            differences.push(
                ExtPoly::new(self.field, image)
                    .and_then(|image| image.sub(orbit))
                    .map_err(algebra_error)?,
            );
        }
        Ok(differences)
    }
}

/// Enumerates all subgroups of the splitting-field automorphisms and their covers.
/// Returns a resource-limit error rather than a partial lattice when the configured
/// number of subgroups is exceeded or the Galois group has more than 64 elements.
pub fn subgroup_lattice(
    splitting: &SplittingField,
    limits: SubgroupLimits,
) -> Result<SubgroupLattice<'_>> {
    let field = splitting.field();
    if field.degree() > u64::BITS as usize {
        return Err(AntError::ResourceLimit("subgroup enumeration group order"));
    }
    if limits.max_subgroups == 0 {
        return Err(AntError::ResourceLimit("subgroup count"));
    }
    let automorphisms = splitting.automorphisms()?;
    let products = multiplication_table(&automorphisms)?;
    let masks = enumerate_subgroups(&products, limits.max_subgroups)?;
    let covers = cover_relations(&masks);
    let subgroups = masks
        .into_iter()
        .map(|members| Subgroup {
            members,
            fixed_field_degree: automorphisms.len() / members.count_ones() as usize,
        })
        .collect();
    Ok(SubgroupLattice {
        field,
        automorphisms,
        products,
        subgroups,
        covers,
        max_generator_shifts: limits.max_generator_shifts,
    })
}

fn multiplication_table(automorphisms: &[Automorphism]) -> Result<Vec<Vec<usize>>> {
    let index: BTreeMap<_, _> = automorphisms
        .iter()
        .enumerate()
        .map(|(i, a)| (a.permutation.as_slice(), i))
        .collect();
    automorphisms
        .iter()
        .map(|a| {
            automorphisms
                .iter()
                .map(|b| {
                    let product: Vec<_> = b.permutation.iter().map(|&i| a.permutation[i]).collect();
                    index
                        .get(product.as_slice())
                        .copied()
                        .ok_or(AntError::Arithmetic(
                            "automorphisms were not closed under composition",
                        ))
                })
                .collect()
        })
        .collect()
}

fn enumerate_subgroups(products: &[Vec<usize>], limit: usize) -> Result<Vec<u64>> {
    // The identity is the lexicographically first permutation.
    let identity = singleton(0);
    let all = u64::MAX >> (u64::BITS as usize - products.len());
    let mut known = BTreeSet::from([identity]);
    let mut groups = vec![identity];
    let mut row = 0;
    // Every subgroup can be built from the identity by adjoining one element at a time.
    while row < groups.len() {
        let subgroup = groups[row];
        for i in indices(all & !subgroup) {
            let generated = generated_subgroup(subgroup | singleton(i), products);
            if known.insert(generated) {
                if groups.len() == limit {
                    return Err(AntError::ResourceLimit("subgroup count"));
                }
                groups.push(generated);
            }
        }
        row += 1;
    }
    groups.sort_unstable_by_key(|mask| (mask.count_ones(), *mask));
    Ok(groups)
}

fn generated_subgroup(generators: u64, products: &[Vec<usize>]) -> u64 {
    let mut frontier = singleton(0);
    let mut seen = frontier;
    while frontier != 0 {
        let mut next = 0;
        for start in indices(frontier) {
            for generator in indices(generators) {
                next |= singleton(products[start][generator]);
            }
        }
        frontier = next & !seen;
        seen |= next;
    }
    seen
}

fn cover_relations(groups: &[u64]) -> Vec<(usize, usize)> {
    let mut edges = Vec::new();
    for (i, &lower) in groups.iter().enumerate() {
        let mut minimal_uppers = Vec::new();
        for (j, &upper) in groups.iter().enumerate().skip(i + 1) {
            if lower & upper == lower
                && !minimal_uppers
                    .iter()
                    .any(|&middle| middle & upper == middle)
            {
                minimal_uppers.push(upper);
                edges.push((i, j));
            }
        }
    }
    edges
}

fn singleton(index: usize) -> u64 {
    1 << index
}

fn indices(mut members: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if members == 0 {
            return None;
        }
        let index = members.trailing_zeros() as usize;
        members &= members - 1;
        Some(index)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::galois::splitting::splitting_field;
    use symrs_algebra::univariate::UniPolynomial;

    #[test]
    fn s3_lattice_and_all_fixed_generators_are_exact() {
        let splitting = s3_splitting();
        let lattice = subgroup_lattice(&splitting, SubgroupLimits::default()).unwrap();
        let degrees: Vec<_> = lattice
            .subgroups()
            .iter()
            .map(Subgroup::fixed_field_degree)
            .collect();
        assert_eq!(degrees, [6, 3, 3, 3, 2, 1]);
        assert_eq!(
            lattice.cover_relations(),
            &[
                (0, 1),
                (0, 2),
                (0, 3),
                (0, 4),
                (1, 5),
                (2, 5),
                (3, 5),
                (4, 5)
            ]
        );
        assert_eq!(
            lattice.automorphism_permutations().collect::<Vec<_>>(),
            splitting.automorphism_permutations().unwrap()
        );
        for (i, subgroup) in lattice.subgroups().iter().enumerate() {
            let generator = lattice.fixed_field_generator(i).unwrap();
            let coordinates = lift_coordinates(&generator, splitting.field());
            let stabilizer: Vec<_> = lattice
                .automorphisms
                .iter()
                .enumerate()
                .filter_map(|(j, a)| {
                    (coordinates.evaluate(&a.image).unwrap() == generator).then_some(j)
                })
                .collect();
            assert_eq!(stabilizer, subgroup.member_indices().collect::<Vec<_>>());
        }
    }

    #[test]
    fn subgroup_and_generator_limits_return_typed_errors() {
        let splitting = s3_splitting();
        let limits = SubgroupLimits::default();
        assert!(matches!(
            subgroup_lattice(&splitting, limits.with_max_subgroups(5)),
            Err(AntError::ResourceLimit("subgroup count"))
        ));
        let lattice = subgroup_lattice(
            &splitting,
            limits.with_max_subgroups(6).with_max_generator_shifts(0),
        )
        .unwrap();
        assert!(matches!(
            lattice.fixed_field_generator(0),
            Err(AntError::ResourceLimit("fixed-field generator shifts"))
        ));
        assert_eq!(
            lattice.fixed_field_generator(6),
            Err(AntError::InvalidInput("subgroup index out of bounds"))
        );
    }

    fn s3_splitting() -> SplittingField {
        let polynomial = UniPolynomial::from_coefficients(
            [-2, 0, 0, 1].map(|n| BigRational::from_integer(n.into())),
        );
        splitting_field(&polynomial).unwrap()
    }
}
