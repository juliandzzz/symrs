//! Exact tensor signatures of polygonal paths.

use num_rational::BigRational;
use symrs::math::hopf::HopfLimits;
use symrs::math::hopf::core::{GradedConnectedHopf, HopfBudget, HopfElement};
use symrs::math::hopf::shuffle::{ShuffleAlgebra, TensorAlgebra, Word};

use super::{Result, RoughPathError};

/// Truncated signature of a piecewise-linear path, with coordinates numbered from zero.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PathSignature {
    dimension: usize,
    order: usize,
    series: HopfElement<Word>,
}

impl PathSignature {
    /// Forms the ordered tensor product of the straight-segment exponentials.
    ///
    /// A single point gives the unit. The signature is translation invariant and has
    /// no time coordinate unless one is included in `points`. The Hopf limits apply
    /// to each segment exponential and product; computing displacements has a separate
    /// budget with the same limits.
    ///
    /// # Errors
    /// Returns an error for inconsistent point dimensions or an exhausted limit.
    pub fn from_points(
        points: &[impl AsRef<[BigRational]>],
        order: usize,
        limits: HopfLimits,
    ) -> Result<Self> {
        let first = points.first().ok_or(RoughPathError::EmptyPath)?;
        let dimension = first.as_ref().len();
        let algebra = TensorAlgebra::new(dimension);
        let mut budget = HopfBudget::new(limits);
        budget.check_degree(order)?;
        budget.check_terms(1)?;
        let mut series = HopfElement::basis(algebra.unit());
        let mut previous = first.as_ref();
        for (index, point) in points.iter().enumerate().skip(1) {
            let point = point.as_ref();
            if point.len() != dimension {
                return Err(RoughPathError::PointDimension {
                    index,
                    actual: point.len(),
                    expected: dimension,
                });
            }
            budget.step()?;
            if order > 0 {
                budget.spend(dimension)?;
                let displacement: Vec<_> = point.iter().zip(previous).map(|(x, y)| x - y).collect();
                let segment = algebra.segment_signature(&displacement, order, limits)?;
                series = algebra.chen_product(&series, &segment, order, limits)?;
            }
            previous = point;
        }
        Ok(Self {
            dimension,
            order,
            series,
        })
    }

    /// Returns the sparse word-basis representation, including constant coefficient one.
    #[must_use]
    pub const fn series(&self) -> &HopfElement<Word> {
        &self.series
    }

    /// Checks `self = S(first * second)` in the common dimension and order.
    ///
    /// Concatenation is up to translation: signatures do not retain endpoints.
    ///
    /// # Errors
    /// Returns an error for incompatible metadata or an exhausted Hopf limit.
    pub fn verify_chen(&self, first: &Self, second: &Self, limits: HopfLimits) -> Result<bool> {
        if [
            (first.dimension, first.order),
            (second.dimension, second.order),
        ] != [(self.dimension, self.order); 2]
        {
            return Err(RoughPathError::IncompatibleSignatures);
        }
        Ok(TensorAlgebra::new(self.dimension).verify_chen_identity(
            &first.series,
            &second.series,
            &self.series,
            self.order,
            limits,
        )?)
    }

    /// Checks one shuffle identity `S[u] S[v] = S[u ⧢ v]` exactly.
    ///
    /// # Errors
    /// Returns an error for invalid letters, a pair above the truncation, or exhausted limits.
    pub fn verify_shuffle(&self, u: &Word, v: &Word, limits: HopfLimits) -> Result<bool> {
        let level = u.letters().len().saturating_add(v.letters().len());
        self.require_level(level)?;
        let mut budget = HopfBudget::new(limits);
        let shuffles = ShuffleAlgebra::new(self.dimension).multiply_basis(u, v, &mut budget)?;
        let mut expected = BigRational::default();
        for (word, multiplicity) in shuffles.terms() {
            budget.step()?;
            expected += multiplicity * self.series.coefficient(word);
        }
        Ok(expected == self.series.coefficient(u) * self.series.coefficient(v))
    }

    /// Returns `(S[i,j] − S[j,i])/2`, the signed area closed by the endpoint chord.
    ///
    /// # Errors
    /// Returns an error below order two or for a coordinate outside the alphabet.
    pub fn levy_area(&self, i: usize, j: usize) -> Result<BigRational> {
        self.require_level(2)?;
        for coordinate in [i, j] {
            if coordinate >= self.dimension {
                return Err(RoughPathError::InvalidCoordinate {
                    coordinate,
                    dimension: self.dimension,
                });
            }
        }
        Ok((self.series.coefficient(&Word::new(vec![i, j]))
            - self.series.coefficient(&Word::new(vec![j, i])))
            / BigRational::from_integer(2.into()))
    }

    /// Returns the log-signature as a free Lie element in the word-basis embedding.
    ///
    /// # Errors
    /// Returns an error if the Hopf limits are exhausted.
    pub fn log_signature(&self, limits: HopfLimits) -> Result<HopfElement<Word>> {
        Ok(TensorAlgebra::new(self.dimension).log_signature(&self.series, self.order, limits)?)
    }

    fn require_level(&self, requested: usize) -> Result<()> {
        if requested > self.order {
            return Err(RoughPathError::AboveTruncation {
                requested,
                order: self.order,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(n: i64, d: i64) -> BigRational {
        BigRational::new(n.into(), d.into())
    }

    #[test]
    fn corner_signatures_obey_chen_and_shuffle_and_have_exact_area() {
        let limits = HopfLimits::default();
        let points = [[q(0, 1), q(0, 1)], [q(2, 1), q(0, 1)], [q(2, 1), q(3, 1)]];
        let whole = PathSignature::from_points(&points, 3, limits).unwrap();
        let first = PathSignature::from_points(&points[..2], 3, limits).unwrap();
        let second = PathSignature::from_points(&points[1..], 3, limits).unwrap();
        assert!(whole.verify_chen(&first, &second, limits).unwrap());
        assert!(!whole.verify_chen(&second, &first, limits).unwrap());
        assert!(
            whole
                .verify_shuffle(&Word::new(vec![0]), &Word::new(vec![1]), limits)
                .unwrap()
        );
        assert!(
            whole
                .verify_shuffle(&Word::new(vec![0]), &Word::new(vec![0]), limits)
                .unwrap()
        );
        let algebra = TensorAlgebra::new(2);
        assert!(algebra.is_group_like(whole.series(), 3, limits).unwrap());
        assert_eq!(whole.series().coefficient(&Word::new(vec![0, 1])), q(6, 1));
        assert_eq!(whole.series().coefficient(&Word::new(vec![1, 0])), q(0, 1));
        assert_eq!(whole.levy_area(0, 1).unwrap(), q(3, 1));
        assert_eq!(whole.levy_area(1, 0).unwrap(), q(-3, 1));
        let log = whole.log_signature(limits).unwrap();
        assert_eq!(log.coefficient(&Word::new(vec![0, 1])), q(3, 1));
        assert_eq!(log.coefficient(&Word::new(vec![1, 0])), q(-3, 1));
        assert_eq!(log.coefficient(&Word::new(vec![0, 0, 1])), q(1, 1));
        assert_eq!(log.coefficient(&Word::new(vec![1, 1, 0])), q(3, 2));
        assert_eq!(algebra.dynkin_projection(&log, 3, limits).unwrap(), log);
    }

    #[test]
    fn rational_segment_is_invariant_under_subdivision_and_translation() {
        let limits = HopfLimits::default();
        let line = PathSignature::from_points(&[[q(2, 3)], [q(7, 6)]], 3, limits).unwrap();
        let translated =
            PathSignature::from_points(&[[q(0, 1)], [q(1, 4)], [q(1, 2)]], 3, limits).unwrap();
        assert_eq!(line, translated);
        assert_eq!(
            line.series().coefficient(&Word::new(vec![0, 0, 0])),
            q(1, 48)
        );
        assert_eq!(
            line.log_signature(limits).unwrap(),
            HopfElement::from_iter([(Word::new(vec![0]), q(1, 2))])
        );
    }

    #[test]
    fn degenerate_paths_and_invalid_signature_requests_are_explicit() {
        let limits = HopfLimits::default();
        let empty: &[Vec<BigRational>] = &[];
        assert_eq!(
            PathSignature::from_points(empty, 1, limits),
            Err(RoughPathError::EmptyPath)
        );
        let inconsistent = [vec![q(1, 1)], vec![]];
        assert!(matches!(
            PathSignature::from_points(&inconsistent, 0, limits),
            Err(RoughPathError::PointDimension { index: 1, .. })
        ));
        let points = [[q(1, 1)], [q(2, 1)]];
        let identity = HopfElement::basis(Word::new(vec![]));
        let level_zero = PathSignature::from_points(&points, 0, limits).unwrap();
        let singleton = PathSignature::from_points(&points[..1], 2, limits).unwrap();
        assert_eq!(level_zero.series(), &identity);
        assert_eq!(singleton.series(), &identity);
        assert_ne!(level_zero, singleton);
        assert!(matches!(
            level_zero.levy_area(0, 0),
            Err(RoughPathError::AboveTruncation { .. })
        ));
        assert!(matches!(
            singleton.levy_area(0, 1),
            Err(RoughPathError::InvalidCoordinate { .. })
        ));
        assert!(matches!(
            singleton.verify_chen(&level_zero, &singleton, limits),
            Err(RoughPathError::IncompatibleSignatures)
        ));
        assert!(matches!(
            PathSignature::from_points(&points, 2, limits.with_max_degree(1)),
            Err(RoughPathError::Hopf(_))
        ));
    }
}
