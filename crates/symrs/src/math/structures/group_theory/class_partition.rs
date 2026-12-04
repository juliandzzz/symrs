//! Conjugation orbits shared by group structure and character tables.

use std::collections::HashMap;

use crate::math::permutation_group::Permutation;

use super::bsgs::compose_same_degree;

/// A conjugacy class described by its lexicographically least element and size.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ConjugacyClass {
    representative: Permutation,
    size: usize,
}

impl ConjugacyClass {
    /// Returns the representative of this class.
    pub fn representative(&self) -> &Permutation {
        &self.representative
    }

    /// Returns the number of group elements in this class.
    pub fn size(&self) -> usize {
        self.size
    }
}

#[derive(Debug)]
pub(super) struct ClassPartition {
    classes: Vec<ConjugacyClass>,
    class_by_element: HashMap<Permutation, usize>,
}

impl ClassPartition {
    pub(super) fn new(generators: &[Permutation], mut elements: Vec<Permutation>) -> Self {
        elements.sort_unstable_by(|left, right| left.images().cmp(right.images()));
        let positions: HashMap<_, _> = elements
            .iter()
            .enumerate()
            .map(|(index, element)| (element, index))
            .collect();
        let conjugators: Vec<_> = generators.iter().map(|g| (g, g.inverse())).collect();
        let mut assignments = vec![None; elements.len()];
        let mut classes = Vec::new();
        let mut orbit = Vec::new();
        for (start, representative) in elements.iter().enumerate() {
            if assignments[start].is_some() {
                continue;
            }
            let class = Some(classes.len());
            assignments[start] = class;
            orbit.push(start);
            let mut size = 0;
            while let Some(index) = orbit.pop() {
                size += 1;
                for (by, inverse) in &conjugators {
                    let conjugate = conjugate(by, &elements[index], inverse);
                    let position = positions[&conjugate];
                    if assignments[position].is_none() {
                        assignments[position] = class;
                        orbit.push(position);
                    }
                }
            }
            classes.push(ConjugacyClass {
                representative: representative.clone(),
                size,
            });
        }
        let class_by_element = elements
            .into_iter()
            .zip(
                assignments
                    .into_iter()
                    .map(|class| class.expect("each element was visited by the class partition")),
            )
            .collect();
        Self {
            classes,
            class_by_element,
        }
    }

    pub(super) fn into_classes(self) -> Vec<ConjugacyClass> {
        self.classes
    }

    pub(super) fn classes(&self) -> &[ConjugacyClass] {
        &self.classes
    }

    pub(super) fn class_index(&self, element: &Permutation) -> Option<usize> {
        self.class_by_element.get(element).copied()
    }

    pub(super) fn sizes(&self) -> impl ExactSizeIterator<Item = usize> + '_ {
        self.classes.iter().map(ConjugacyClass::size)
    }

    pub(super) fn order(&self) -> usize {
        self.class_by_element.len()
    }

    pub(super) fn power_maps(&self) -> Vec<Vec<usize>> {
        let identity = self.classes[0].representative();
        self.classes
            .iter()
            .map(|class| {
                let generator = class.representative();
                let mut power = identity.clone();
                let mut map = Vec::new();
                loop {
                    map.push(self.class_by_element[&power]);
                    power = compose_same_degree(&power, generator);
                    if &power == identity {
                        return map;
                    }
                }
            })
            .collect()
    }

    pub(super) fn fusion_into(&self, ambient: &Self) -> Option<Vec<usize>> {
        self.class_by_element
            .keys()
            .all(|element| ambient.class_by_element.contains_key(element))
            .then(|| {
                self.classes
                    .iter()
                    .map(|class| ambient.class_by_element[class.representative()])
                    .collect()
            })
    }

    pub(super) fn multiplication_matrices(&self) -> impl Iterator<Item = Vec<Vec<u64>>> + '_ {
        // Zero is the identity class; its multiplication matrix is the identity.
        (1..self.classes.len()).map(|column| {
            let size = self.classes.len();
            let mut matrix = vec![vec![0; size]; size];
            for (element, &class) in &self.class_by_element {
                if class != column {
                    continue;
                }
                let inverse = element.inverse();
                for (out, class) in self.classes.iter().enumerate() {
                    let other = compose_same_degree(&inverse, class.representative());
                    matrix[self.class_by_element[&other]][out] += 1;
                }
            }
            matrix
        })
    }
}

pub(super) fn conjugate(
    by: &Permutation,
    element: &Permutation,
    inverse: &Permutation,
) -> Permutation {
    compose_same_degree(&compose_same_degree(by, element), inverse)
}
