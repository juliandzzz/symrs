//! Exact permutations and finite permutation groups by bounded enumeration.

use std::collections::HashSet;

use thiserror::Error;

/// Maximum degree accepted by finite-group constructors.
pub const MAX_PERMUTATION_GROUP_DEGREE: usize = 10;

/// Maximum order accepted by finite-group constructors.
pub const MAX_PERMUTATION_GROUP_ORDER: usize = 10_000;

/// A bijection of the zero-based points from 0 to degree - 1.
///
/// The image vector is private and validated at construction, so every value
/// of this type is a permutation.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct Permutation {
    images: Box<[usize]>,
}

/// Errors from permutation construction and operations.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum PermutationError {
    /// An image is outside the permutation's point set.
    #[error("image {image} at point {point} is outside the degree-{degree} point set")]
    ImageOutOfRange {
        point: usize,
        image: usize,
        degree: usize,
    },
    /// Two points were assigned the same image.
    #[error("image {image} at point {point} duplicates an earlier image")]
    DuplicateImage { point: usize, image: usize },
    /// A requested point is outside the permutation's point set.
    #[error("point {point} is outside the degree-{degree} point set")]
    PointOutOfRange { point: usize, degree: usize },
    /// Composition requires permutations of the same degree.
    #[error("cannot compose permutations of degrees {left_degree} and {right_degree}")]
    DegreeMismatch {
        left_degree: usize,
        right_degree: usize,
    },
}

impl Permutation {
    /// Creates a permutation from its images, validating that they form a bijection.
    ///
    /// The input vector position is the point and its value is that point's image.
    pub fn new(images: impl Into<Vec<usize>>) -> Result<Self, PermutationError> {
        let images = images.into();
        let degree = images.len();
        let mut seen = vec![false; degree];
        for (point, &image) in images.iter().enumerate() {
            if image >= degree {
                return Err(PermutationError::ImageOutOfRange {
                    point,
                    image,
                    degree,
                });
            }
            if std::mem::replace(&mut seen[image], true) {
                return Err(PermutationError::DuplicateImage { point, image });
            }
        }
        Ok(Self {
            images: images.into_boxed_slice(),
        })
    }

    /// Returns the identity permutation on a point set of the requested degree.
    pub fn identity(degree: usize) -> Self {
        Self {
            images: (0..degree).collect::<Vec<_>>().into_boxed_slice(),
        }
    }

    /// Returns the number of points permuted.
    pub fn degree(&self) -> usize {
        self.images.len()
    }

    /// Returns the image vector in zero-based point order.
    pub fn images(&self) -> &[usize] {
        &self.images
    }

    /// Applies this permutation to a point.
    ///
    /// # Errors
    ///
    /// Returns an error when point is not in the permutation's point set.
    pub fn apply(&self, point: usize) -> Result<usize, PermutationError> {
        self.images
            .get(point)
            .copied()
            .ok_or(PermutationError::PointOutOfRange {
                point,
                degree: self.degree(),
            })
    }

    /// Composes this permutation after other: the result maps x to self(other(x)).
    ///
    /// # Errors
    ///
    /// Returns an error when the permutations have different degrees.
    pub fn compose(&self, other: &Self) -> Result<Self, PermutationError> {
        if self.degree() != other.degree() {
            return Err(PermutationError::DegreeMismatch {
                left_degree: self.degree(),
                right_degree: other.degree(),
            });
        }
        Ok(self.compose_same_degree(other))
    }

    /// Returns the two-sided inverse permutation.
    pub fn inverse(&self) -> Self {
        let mut images = vec![0; self.degree()];
        for (point, &image) in self.images.iter().enumerate() {
            images[image] = point;
        }
        Self {
            images: images.into_boxed_slice(),
        }
    }

    /// Returns whether the permutation is even.
    pub fn is_even(&self) -> bool {
        let mut seen = vec![false; self.degree()];
        let mut cycles = 0;
        for point in 0..self.degree() {
            if seen[point] {
                continue;
            }
            cycles += 1;
            let mut current = point;
            while !seen[current] {
                seen[current] = true;
                current = self.images[current];
            }
        }
        (self.degree() - cycles).is_multiple_of(2)
    }

    fn compose_same_degree(&self, other: &Self) -> Self {
        Self {
            images: other
                .images
                .iter()
                .map(|&image| self.images[image])
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        }
    }
}

/// Configurable lower resource limits for explicit permutation-group enumeration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PermutationGroupLimits {
    /// Largest point-set degree accepted by a group constructor.
    pub max_degree: usize,
    /// Largest group order the constructor may enumerate.
    pub max_order: usize,
}

impl Default for PermutationGroupLimits {
    fn default() -> Self {
        Self {
            max_degree: MAX_PERMUTATION_GROUP_DEGREE,
            max_order: MAX_PERMUTATION_GROUP_ORDER,
        }
    }
}

/// Errors from constructing or querying an explicitly enumerated group.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum PermutationGroupError {
    /// The requested action exceeds the configured degree limit.
    #[error("group degree {degree} exceeds configured limit {limit}")]
    DegreeLimitExceeded { degree: usize, limit: usize },
    /// Closure enumeration would exceed the configured group-order limit.
    #[error("group order would exceed configured limit {limit}")]
    OrderLimitExceeded { limit: usize },
    /// A supplied generator does not act on the declared point set.
    #[error("generator {index} has degree {actual}, expected degree {expected}")]
    GeneratorDegreeMismatch {
        index: usize,
        expected: usize,
        actual: usize,
    },
    /// A requested degree limit exceeds the hard implementation cap.
    #[error("configured degree limit {limit} exceeds supported maximum {maximum}")]
    InvalidDegreeLimit { limit: usize, maximum: usize },
    /// The requested order limit is zero or exceeds the hard implementation cap.
    #[error("configured order limit {limit} is outside 1..={maximum}")]
    InvalidOrderLimit { limit: usize, maximum: usize },
    /// A requested point is outside the group's action domain.
    #[error("point {point} is outside the degree-{degree} group action")]
    PointOutOfRange { point: usize, degree: usize },
}

/// A finite group of permutations stored as its complete element set.
///
/// Construction closes the supplied generators under right multiplication and
/// succeeds only when every element fits within the configured resource limits.
#[derive(Clone, Debug)]
pub struct PermutationGroup {
    degree: usize,
    elements: Box<[Permutation]>,
    element_set: HashSet<Permutation>,
}

impl PartialEq for PermutationGroup {
    fn eq(&self, other: &Self) -> bool {
        self.degree == other.degree && self.element_set == other.element_set
    }
}

impl Eq for PermutationGroup {}

impl PermutationGroup {
    /// Enumerates the subgroup generated by generators using the default limits.
    ///
    /// # Errors
    ///
    /// Returns an error for a degree mismatch or when the default degree or
    /// order limit would be exceeded.
    pub fn generated(
        degree: usize,
        generators: &[Permutation],
    ) -> Result<Self, PermutationGroupError> {
        Self::generated_with_limits(degree, generators, PermutationGroupLimits::default())
    }

    /// Enumerates the subgroup generated by generators within explicit limits.
    ///
    /// Configured limits may lower, but cannot raise, the implementation caps.
    /// An empty generator list produces the trivial group of the requested degree.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid limits, a degree mismatch, a generator on a
    /// different point set, or when the complete subgroup exceeds max_order.
    pub fn generated_with_limits(
        degree: usize,
        generators: &[Permutation],
        limits: PermutationGroupLimits,
    ) -> Result<Self, PermutationGroupError> {
        Self::validate_request(degree, limits)?;
        for (index, generator) in generators.iter().enumerate() {
            if generator.degree() != degree {
                return Err(PermutationGroupError::GeneratorDegreeMismatch {
                    index,
                    expected: degree,
                    actual: generator.degree(),
                });
            }
        }

        let identity = Permutation::identity(degree);
        let mut elements = vec![identity.clone()];
        let mut element_set = HashSet::with_capacity(limits.max_order.min(128));
        element_set.insert(identity);
        let mut cursor = 0;
        while cursor < elements.len() {
            let current = elements[cursor].clone();
            for generator in generators {
                let candidate = current.compose_same_degree(generator);
                if !element_set.contains(&candidate) {
                    if elements.len() == limits.max_order {
                        return Err(PermutationGroupError::OrderLimitExceeded {
                            limit: limits.max_order,
                        });
                    }
                    element_set.insert(candidate.clone());
                    elements.push(candidate);
                }
            }
            cursor += 1;
        }
        Ok(Self {
            degree,
            elements: elements.into_boxed_slice(),
            element_set,
        })
    }

    /// Constructs the symmetric group on degree points with default limits.
    pub fn symmetric_group(degree: usize) -> Result<Self, PermutationGroupError> {
        Self::symmetric_group_with_limits(degree, PermutationGroupLimits::default())
    }

    /// Constructs the symmetric group on degree points with explicit lower limits.
    pub fn symmetric_group_with_limits(
        degree: usize,
        limits: PermutationGroupLimits,
    ) -> Result<Self, PermutationGroupError> {
        Self::validate_request(degree, limits)?;
        let generators = (0..degree.saturating_sub(1))
            .map(|point| {
                let mut images: Vec<_> = (0..degree).collect();
                images.swap(point, point + 1);
                Permutation {
                    images: images.into_boxed_slice(),
                }
            })
            .collect::<Vec<_>>();
        Self::generated_with_limits(degree, &generators, limits)
    }

    /// Constructs the alternating group on degree points with default limits.
    pub fn alternating_group(degree: usize) -> Result<Self, PermutationGroupError> {
        Self::alternating_group_with_limits(degree, PermutationGroupLimits::default())
    }

    /// Constructs the alternating group on degree points with explicit lower limits.
    pub fn alternating_group_with_limits(
        degree: usize,
        limits: PermutationGroupLimits,
    ) -> Result<Self, PermutationGroupError> {
        Self::validate_request(degree, limits)?;
        let generators = (0..degree.saturating_sub(2))
            .map(|point| {
                let mut images: Vec<_> = (0..degree).collect();
                images[point] = point + 1;
                images[point + 1] = point + 2;
                images[point + 2] = point;
                Permutation {
                    images: images.into_boxed_slice(),
                }
            })
            .collect::<Vec<_>>();
        Self::generated_with_limits(degree, &generators, limits)
    }

    /// Returns the number of points in the action.
    pub fn degree(&self) -> usize {
        self.degree
    }

    /// Returns the exact order of the fully enumerated group.
    pub fn order(&self) -> usize {
        self.elements.len()
    }

    /// Returns the complete enumerated set of group elements.
    ///
    /// Element order is a breadth-first closure order and is not canonical.
    pub fn elements(&self) -> &[Permutation] {
        &self.elements
    }

    /// Tests membership in the exact enumerated group.
    pub fn contains(&self, permutation: &Permutation) -> bool {
        self.element_set.contains(permutation)
    }

    /// Computes the commutator (derived) subgroup `[G, G]` generated by all
    /// pairwise commutators `g h g^-1 h^-1`.
    ///
    /// # Errors
    ///
    /// Returns an error if an underlying exact permutation composition or
    /// subgroup closure fails.
    pub fn commutator_subgroup(&self) -> Result<Self, PermutationGroupError> {
        let inverses = self
            .elements
            .iter()
            .map(Permutation::inverse)
            .collect::<Vec<_>>();
        let mut commutator_set = HashSet::with_capacity(self.elements.len());
        let mut commutator_generators = Vec::with_capacity(self.elements.len());
        for (left_index, left) in self.elements.iter().enumerate() {
            for (right_index, right) in self.elements.iter().enumerate() {
                let commutator = left
                    .compose(right)
                    .expect("group elements share degree")
                    .compose(&inverses[left_index])
                    .expect("group elements share degree")
                    .compose(&inverses[right_index])
                    .expect("group elements share degree");
                if commutator_set.insert(commutator.clone()) {
                    commutator_generators.push(commutator);
                }
            }
        }
        Self::generated(self.degree, &commutator_generators)
    }

    /// Returns the orbit of point, sorted in increasing point order.
    ///
    /// # Errors
    ///
    /// Returns an error when point is outside the group's action domain.
    pub fn orbit(&self, point: usize) -> Result<Vec<usize>, PermutationGroupError> {
        if point >= self.degree {
            return Err(PermutationGroupError::PointOutOfRange {
                point,
                degree: self.degree,
            });
        }
        let mut in_orbit = vec![false; self.degree];
        for element in &self.elements {
            in_orbit[element.images[point]] = true;
        }
        Ok(in_orbit
            .into_iter()
            .enumerate()
            .filter_map(|(point, present)| present.then_some(point))
            .collect())
    }

    /// Returns the subgroup fixing point, with the same exact enumeration limits.
    ///
    /// The stabilizer cannot exceed the already enumerated group's order.
    ///
    /// # Errors
    ///
    /// Returns an error when point is outside the group's action domain.
    pub fn stabilizer(&self, point: usize) -> Result<Self, PermutationGroupError> {
        if point >= self.degree {
            return Err(PermutationGroupError::PointOutOfRange {
                point,
                degree: self.degree,
            });
        }
        let elements = self
            .elements
            .iter()
            .filter(|element| element.images[point] == point)
            .cloned()
            .collect();
        Ok(Self::from_elements(self.degree, elements))
    }

    fn validate_request(
        degree: usize,
        limits: PermutationGroupLimits,
    ) -> Result<(), PermutationGroupError> {
        if limits.max_degree > MAX_PERMUTATION_GROUP_DEGREE {
            return Err(PermutationGroupError::InvalidDegreeLimit {
                limit: limits.max_degree,
                maximum: MAX_PERMUTATION_GROUP_DEGREE,
            });
        }
        if limits.max_order == 0 || limits.max_order > MAX_PERMUTATION_GROUP_ORDER {
            return Err(PermutationGroupError::InvalidOrderLimit {
                limit: limits.max_order,
                maximum: MAX_PERMUTATION_GROUP_ORDER,
            });
        }
        if degree > limits.max_degree {
            return Err(PermutationGroupError::DegreeLimitExceeded {
                degree,
                limit: limits.max_degree,
            });
        }
        Ok(())
    }

    fn from_elements(degree: usize, elements: Vec<Permutation>) -> Self {
        let element_set = elements.iter().cloned().collect();
        Self {
            degree,
            elements: elements.into_boxed_slice(),
            element_set,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all_permutations(degree: usize) -> Vec<Permutation> {
        fn extend(
            point: usize,
            images: &mut [usize],
            used: &mut [bool],
            result: &mut Vec<Permutation>,
        ) {
            if point == images.len() {
                result.push(Permutation::new(images.to_vec()).expect("constructed bijection"));
                return;
            }
            for image in 0..images.len() {
                if !used[image] {
                    used[image] = true;
                    images[point] = image;
                    extend(point + 1, images, used, result);
                    used[image] = false;
                }
            }
        }

        let mut result = Vec::new();
        extend(
            0,
            &mut vec![0; degree],
            &mut vec![false; degree],
            &mut result,
        );
        result
    }

    #[test]
    fn permutation_group_laws_and_action_are_exhaustive_on_s4() {
        let identity = Permutation::identity(4);
        let permutations = all_permutations(4);
        assert_eq!(permutations.len(), 24);

        for left in &permutations {
            assert_eq!(left.compose(&identity).unwrap(), *left);
            assert_eq!(identity.compose(left).unwrap(), *left);
            assert_eq!(left.compose(&left.inverse()).unwrap(), identity);
            assert_eq!(left.inverse().compose(left).unwrap(), identity);
            for right in &permutations {
                let composed = left.compose(right).unwrap();
                for point in 0..4 {
                    assert_eq!(
                        composed.apply(point).unwrap(),
                        left.apply(right.apply(point).unwrap()).unwrap()
                    );
                }
                for third in &permutations {
                    assert_eq!(
                        left.compose(right).unwrap().compose(third).unwrap(),
                        left.compose(&right.compose(third).unwrap()).unwrap()
                    );
                }
            }
        }
    }

    #[test]
    fn construction_checks_bijections_and_degree_sensitive_operations() {
        assert_eq!(
            Permutation::new(vec![0, 2]),
            Err(PermutationError::ImageOutOfRange {
                point: 1,
                image: 2,
                degree: 2
            })
        );
        assert_eq!(
            Permutation::new(vec![1, 1]),
            Err(PermutationError::DuplicateImage { point: 1, image: 1 })
        );
        assert_eq!(
            Permutation::identity(2).apply(2),
            Err(PermutationError::PointOutOfRange {
                point: 2,
                degree: 2
            })
        );
        assert!(matches!(
            Permutation::identity(2).compose(&Permutation::identity(3)),
            Err(PermutationError::DegreeMismatch { .. })
        ));
    }

    #[test]
    fn parity_matches_transpositions_and_three_cycles() {
        assert!(Permutation::identity(4).is_even());
        assert!(!Permutation::new(vec![1, 0, 2, 3]).unwrap().is_even());
        assert!(Permutation::new(vec![1, 2, 0, 3]).unwrap().is_even());
    }

    #[test]
    fn symmetric_and_alternating_group_orders_and_stabilizers_are_exact() {
        let s3 = PermutationGroup::symmetric_group(3).unwrap();
        let s4 = PermutationGroup::symmetric_group(4).unwrap();
        let s5 = PermutationGroup::symmetric_group(5).unwrap();
        let s7 = PermutationGroup::symmetric_group(7).unwrap();
        let a4 = PermutationGroup::alternating_group(4).unwrap();
        let a5 = PermutationGroup::alternating_group(5).unwrap();
        let a7 = PermutationGroup::alternating_group(7).unwrap();
        assert_eq!(s3.order(), 6);
        assert_eq!(s4.order(), 24);
        assert_eq!(s5.order(), 120);
        assert_eq!(s7.order(), 5_040);
        assert_eq!(a4.order(), 12);
        assert_eq!(a5.order(), 60);
        assert_eq!(a7.order(), 2_520);

        assert_eq!(s4.orbit(0).unwrap(), vec![0, 1, 2, 3]);
        assert_eq!(a4.orbit(0).unwrap(), vec![0, 1, 2, 3]);
        assert_eq!(s4.stabilizer(0).unwrap().order(), 6);
        assert_eq!(a4.stabilizer(0).unwrap().order(), 3);

        let first_generator = Permutation::new(vec![1, 0, 2, 3]).unwrap();
        let second_generator = Permutation::new(vec![0, 2, 1, 3]).unwrap();
        let group_in_forward_order =
            PermutationGroup::generated(4, &[first_generator.clone(), second_generator.clone()])
                .unwrap();
        let group_in_reverse_order =
            PermutationGroup::generated(4, &[second_generator, first_generator]).unwrap();
        assert_eq!(group_in_forward_order, group_in_reverse_order);

        for left in s4.elements() {
            assert!(s4.contains(left));
            assert!(s4.contains(&left.inverse()));
            for right in s4.elements() {
                assert!(s4.contains(&left.compose(right).unwrap()));
            }
        }
        assert!(!s4.contains(&Permutation::identity(3)));
    }

    #[test]
    fn group_generation_handles_trivial_groups_and_generator_errors() {
        let degree_zero = PermutationGroup::generated(0, &[]).unwrap();
        let degree_two_trivial = PermutationGroup::alternating_group(2).unwrap();
        let four_cycle = Permutation::new(vec![1, 2, 3, 0]).unwrap();
        let cyclic_group =
            PermutationGroup::generated(4, std::slice::from_ref(&four_cycle)).unwrap();
        assert_eq!(degree_zero.order(), 1);
        assert_eq!(degree_two_trivial.order(), 1);
        assert_eq!(cyclic_group.order(), 4);
        assert!(cyclic_group.contains(&four_cycle.inverse()));
        assert_eq!(
            degree_zero.orbit(0),
            Err(PermutationGroupError::PointOutOfRange {
                point: 0,
                degree: 0
            })
        );
        assert!(matches!(
            PermutationGroup::generated(2, &[Permutation::identity(3)]),
            Err(PermutationGroupError::GeneratorDegreeMismatch { .. })
        ));
    }

    #[test]
    fn group_limits_report_degree_order_and_invalid_limit_outcomes() {
        let too_small_degree = PermutationGroupLimits {
            max_degree: 2,
            max_order: 10,
        };
        assert_eq!(
            PermutationGroup::symmetric_group_with_limits(3, too_small_degree).unwrap_err(),
            PermutationGroupError::DegreeLimitExceeded {
                degree: 3,
                limit: 2
            }
        );

        let too_small_order = PermutationGroupLimits {
            max_degree: 3,
            max_order: 5,
        };
        assert_eq!(
            PermutationGroup::symmetric_group_with_limits(3, too_small_order).unwrap_err(),
            PermutationGroupError::OrderLimitExceeded { limit: 5 }
        );
        assert_eq!(
            PermutationGroup::generated_with_limits(
                0,
                &[],
                PermutationGroupLimits {
                    max_degree: MAX_PERMUTATION_GROUP_DEGREE + 1,
                    max_order: 1,
                }
            )
            .unwrap_err(),
            PermutationGroupError::InvalidDegreeLimit {
                limit: MAX_PERMUTATION_GROUP_DEGREE + 1,
                maximum: MAX_PERMUTATION_GROUP_DEGREE
            }
        );
        assert_eq!(
            PermutationGroup::generated_with_limits(
                0,
                &[],
                PermutationGroupLimits {
                    max_degree: 0,
                    max_order: 0,
                }
            )
            .unwrap_err(),
            PermutationGroupError::InvalidOrderLimit {
                limit: 0,
                maximum: MAX_PERMUTATION_GROUP_ORDER
            }
        );
        assert_eq!(
            PermutationGroup::symmetric_group(8).unwrap_err(),
            PermutationGroupError::OrderLimitExceeded {
                limit: MAX_PERMUTATION_GROUP_ORDER
            }
        );
    }
}
