//! Finite nonnegative free chain complexes, chain maps, and cone exact sequences.

use symrs_algebra::linear::normal_forms::DenseMatrix;

use crate::matrix::matrix;
use crate::{Result, TopologyError};

use super::module::{Module, ModuleMap};
use super::ring::{ChainRing, checked_normalize, inverse, rank};

/// A finite free chain complex with d_n: C_n -> C_(n-1).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ChainComplex<R: ChainRing> {
    ring: R,
    dimensions: Vec<usize>,
    boundaries: Vec<DenseMatrix<R::Scalar>>,
}

impl<R: ChainRing> ChainComplex<R> {
    /// Validates all shapes and d²=0. Matrices start at d_1; d_0 is implicit.
    pub fn new(
        ring: R,
        dimensions: Vec<usize>,
        boundaries: Vec<DenseMatrix<R::Scalar>>,
    ) -> Result<Self> {
        if boundaries.len() != dimensions.len().saturating_sub(1) {
            return Err(TopologyError::IncompatibleDimensions);
        }
        let mut normalized = Vec::with_capacity(boundaries.len());
        for (i, boundary) in boundaries.iter().enumerate() {
            let expected = (dimensions[i], dimensions[i + 1]);
            let actual = (boundary.rows(), boundary.cols());
            if expected != actual {
                return Err(TopologyError::BoundaryShape {
                    degree: i + 1,
                    expected,
                    actual,
                });
            }
            normalized.push(checked_normalize(ring, boundary)?);
        }
        let zero = ring.zero();
        for (i, pair) in normalized.windows(2).enumerate() {
            if ring
                .product(&pair[0], &pair[1])?
                .as_slice()
                .iter()
                .any(|entry| *entry != zero)
            {
                return Err(TopologyError::BoundarySquared { degree: i + 2 });
            }
        }
        Ok(Self {
            ring,
            dimensions,
            boundaries: normalized,
        })
    }

    pub fn ring(&self) -> R {
        self.ring
    }

    /// Number of supported degrees, counting any intervening zero groups.
    pub fn degree_count(&self) -> usize {
        self.dimensions.len()
    }

    pub fn dimension(&self, degree: usize) -> usize {
        self.dimensions.get(degree).copied().unwrap_or(0)
    }

    /// Returns d_n, including zero maps just outside the stored range.
    pub fn boundary(&self, degree: usize) -> Result<DenseMatrix<R::Scalar>> {
        if let Some(prior) = degree.checked_sub(1) {
            match self.boundaries.get(prior) {
                Some(boundary) => Ok(boundary.clone()),
                None => matrix(self.dimension(prior), 0, |_, _| unreachable!()),
            }
        } else {
            matrix(0, self.dimension(0), |_, _| unreachable!())
        }
    }

    /// Computes H_n with cycle representatives for the invariant-factor generators.
    pub fn homology(&self, degree: usize) -> Result<Homology<R>> {
        let outgoing = self.boundary(degree)?;
        let incoming = match degree.checked_add(1) {
            Some(next) => self.boundary(next)?,
            None => matrix(0, 0, |_, _| unreachable!())?,
        };
        let ring = self.ring;
        let (diagonal, _, right) = ring.smith(&outgoing)?;
        let pivots = rank(&diagonal, &ring.zero());
        let space = right.cols() - pivots;
        let inverse_right = inverse(ring, &right)?;
        let kernel = matrix(right.rows(), space, |r, c| right[(r, pivots + c)].clone())?;
        let coordinates = matrix(space, right.cols(), |r, c| {
            inverse_right[(pivots + r, c)].clone()
        })?;
        let relations = ring.product(&coordinates, &incoming)?;
        let (diagonal, left, _) = ring.smith(&relations)?;
        let (module, units) = Module::from_diagonal(ring, &diagonal);
        let left_inverse = inverse(ring, &left)?;
        let lift = matrix(space, module.generators(), |r, c| {
            left_inverse[(r, units + c)].clone()
        })?;
        let cycles = ring.product(&kernel, &lift)?;
        let quotient = matrix(module.generators(), space, |r, c| {
            left[(units + r, c)].clone()
        })?;
        let project = ring.product(&quotient, &coordinates)?;
        Ok(Homology {
            ring,
            module,
            cycles,
            project,
        })
    }
}

/// Homology with chosen cycle representatives. The representatives are not canonical.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Homology<R: ChainRing> {
    ring: R,
    module: Module<R>,
    cycles: DenseMatrix<R::Scalar>,
    project: DenseMatrix<R::Scalar>,
}

impl<R: ChainRing> Homology<R> {
    pub fn module(&self) -> &Module<R> {
        &self.module
    }

    /// Each column is a cycle, ordered as in the module decomposition.
    pub fn generator_cycles(&self) -> &DenseMatrix<R::Scalar> {
        &self.cycles
    }

    fn map(&self, target: &Self, linear: &DenseMatrix<R::Scalar>) -> Result<ModuleMap<R>> {
        let images = self.ring.product(linear, &self.cycles)?;
        let coordinates = self.ring.product(&target.project, &images)?;
        ModuleMap::from_induced(&self.module, &target.module, &coordinates)
    }
}

/// A validated degree-zero chain map between complexes over the same ring.
#[derive(Clone, Debug)]
pub struct ChainMap<'a, R: ChainRing> {
    source: &'a ChainComplex<R>,
    target: &'a ChainComplex<R>,
    components: Vec<DenseMatrix<R::Scalar>>,
}

impl<'a, R: ChainRing> ChainMap<'a, R> {
    /// Validates one matrix for each degree from zero through the longer input.
    pub fn new(
        source: &'a ChainComplex<R>,
        target: &'a ChainComplex<R>,
        components: Vec<DenseMatrix<R::Scalar>>,
    ) -> Result<Self> {
        let ring = source.ring;
        if ring != target.ring {
            return Err(TopologyError::IncompatibleCoefficients);
        }
        if components.len() != source.degree_count().max(target.degree_count()) {
            return Err(TopologyError::IncompatibleDimensions);
        }
        let mut normalized = Vec::with_capacity(components.len());
        for (degree, component) in components.iter().enumerate() {
            if (component.rows(), component.cols())
                != (target.dimension(degree), source.dimension(degree))
            {
                return Err(TopologyError::InvalidChainMap { degree });
            }
            let component = checked_normalize(ring, component)?;
            if let Some(previous) = normalized.last()
                && ring.product(&target.boundary(degree)?, &component)?
                    != ring.product(previous, &source.boundary(degree)?)?
            {
                return Err(TopologyError::InvalidChainMap { degree });
            }
            normalized.push(component);
        }
        Ok(Self {
            source,
            target,
            components: normalized,
        })
    }

    pub fn components(&self) -> &[DenseMatrix<R::Scalar>] {
        &self.components
    }

    pub fn induced(&self, degree: usize) -> Result<ModuleMap<R>> {
        self.source
            .homology(degree)?
            .map(&self.target.homology(degree)?, &self.component(degree)?)
    }

    /// Cone_n(f) = B_n ⊕ A_(n-1), differential [[d_B, f], [0, -d_A]].
    pub fn mapping_cone(&self) -> Result<ChainComplex<R>> {
        let ring = self.source.ring;
        let shifted_len = match self.source.degree_count() {
            0 => 0,
            count => count.checked_add(1).ok_or(TopologyError::SizeOverflow)?,
        };
        let len = self.target.degree_count().max(shifted_len);
        let dimensions = (0..len)
            .map(|degree| {
                let shifted = degree
                    .checked_sub(1)
                    .map_or(0, |n| self.source.dimension(n));
                self.target
                    .dimension(degree)
                    .checked_add(shifted)
                    .ok_or(TopologyError::SizeOverflow)
            })
            .collect::<Result<Vec<_>>>()?;
        let boundaries = (1..len)
            .map(|degree| {
                let db = self.target.boundary(degree)?;
                let da = self.source.boundary(degree - 1)?;
                let f = self.component(degree - 1)?;
                matrix(dimensions[degree - 1], dimensions[degree], |r, c| {
                    match (r < db.rows(), c < db.cols()) {
                        (true, true) => db[(r, c)].clone(),
                        (true, false) => f[(r, c - db.cols())].clone(),
                        (false, true) => ring.zero(),
                        (false, false) => ring.neg(&da[(r - db.rows(), c - db.cols())]),
                    }
                })
            })
            .collect::<Result<Vec<_>>>()?;
        ChainComplex::new(ring, dimensions, boundaries)
    }

    /// Computes all induced and connecting maps in the cone long exact sequence.
    pub fn cone_sequence(&self) -> Result<ConeSequence<R>> {
        let cone = self.mapping_cone()?;
        let ring = self.source.ring;
        let mut degrees = Vec::with_capacity(cone.degree_count());
        let mut previous = self.source.homology(self.source.degree_count())?;
        for n in 0..cone.degree_count() {
            let dim = cone.dimension(n);
            let source = self.source.homology(n)?;
            let target = self.target.homology(n)?;
            let middle = cone.homology(n)?;
            let target_dim = self.target.dimension(n);
            let inclusion = matrix(dim, target_dim, |r, c| {
                if r == c { ring.one() } else { ring.zero() }
            })?;
            let projection = matrix(dim - target_dim, dim, |r, c| {
                if c == r + target_dim {
                    ring.one()
                } else {
                    ring.zero()
                }
            })?;
            degrees.push(ConeDegree {
                induced: source.map(&target, &self.component(n)?)?,
                inclusion: target.map(&middle, &inclusion)?,
                connecting: middle.map(&previous, &projection)?,
            });
            previous = source;
        }
        Ok(ConeSequence { degrees })
    }

    fn component(&self, degree: usize) -> Result<DenseMatrix<R::Scalar>> {
        match self.components.get(degree) {
            Some(component) => Ok(component.clone()),
            None => matrix(0, 0, |_, _| unreachable!()),
        }
    }
}

/// Three consecutive maps indexed by the degree on the target and cone.
#[derive(Clone, Debug)]
pub struct ConeDegree<R: ChainRing> {
    pub induced: ModuleMap<R>,
    pub inclusion: ModuleMap<R>,
    pub connecting: ModuleMap<R>,
}

/// The sequence H_n(A) -> H_n(B) -> H_n(Cone f) -> H_(n-1)(A).
#[derive(Clone, Debug)]
pub struct ConeSequence<R: ChainRing> {
    degrees: Vec<ConeDegree<R>>,
}

impl<R: ChainRing> ConeSequence<R> {
    /// Degree chunks in ascending order.
    pub fn degrees(&self) -> &[ConeDegree<R>] {
        &self.degrees
    }

    /// Checks exactness at each module by comparing images with kernels.
    pub fn is_exact(&self) -> Result<bool> {
        for (n, degree) in self.degrees.iter().enumerate() {
            if !degree.induced.is_exact_at(&degree.inclusion)?
                || !degree.inclusion.is_exact_at(&degree.connecting)?
                || (n > 0
                    && !degree
                        .connecting
                        .is_exact_at(&self.degrees[n - 1].induced)?)
            {
                return Ok(false);
            }
        }
        Ok(true)
    }
}
