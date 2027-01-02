//! Path words and their lifted link indices on a periodic lattice.

use super::GaugeError;
use super::geometry::{Geometry, OrientedLink, Step};
use super::matrix::{GaugeField, GaugeMatrix};

/// Multiplication side for `U(t) = exp(tH) U` or `U(t) = U exp(tH)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MultiplicationSide {
    Left,
    Right,
}

/// A signed generator insertion into an otherwise unchanged matrix word.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DerivativeTerm {
    pub sign: i8,
    pub insertion: usize,
}

/// Ordered nearest-neighbor path with signed one-based directions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinkPath {
    start: Vec<i64>,
    word: PathWord,
}

impl LinkPath {
    /// Constructs a path; its initial site is wrapped when placed on a lattice.
    pub fn new(start: Vec<i64>, steps: &[i32]) -> Result<Self, GaugeError> {
        Ok(Self {
            word: PathWord::new(steps, start.len())?,
            start,
        })
    }

    /// Starting coordinates before periodic reduction.
    pub fn start(&self) -> &[i64] {
        &self.start
    }

    /// Path directions in multiplication order.
    pub fn steps(&self) -> impl ExactSizeIterator<Item = i32> + '_ {
        self.word.steps.iter().map(|step| step.signed())
    }

    /// Resolves the path to oriented dense link indices.
    pub fn oriented_links(&self, shape: &[usize]) -> Result<Vec<OrientedLink>, GaugeError> {
        self.resolve(&Geometry::new(shape.to_vec())?)
    }

    /// Evaluates the ordered matrix product, with identity for an empty word.
    pub fn evaluate(&self, field: &GaugeField) -> Result<GaugeMatrix, GaugeError> {
        field.product(self.resolve(field.geometry())?).checked()
    }

    /// Exact product-rule terms for a single forward link, including all aliases.
    pub fn derivative_terms(
        &self,
        shape: &[usize],
        site: &[i64],
        axis: usize,
        side: MultiplicationSide,
    ) -> Result<Vec<DerivativeTerm>, GaugeError> {
        let geometry = Geometry::new(shape.to_vec())?;
        let target = geometry.link(site, axis)?;
        Ok(insertions(&self.resolve(&geometry)?, target, side).collect())
    }

    /// Directional derivative for a traceless anti-Hermitian generator.
    pub fn derivative(
        &self,
        field: &GaugeField,
        site: &[i64],
        axis: usize,
        generator: &GaugeMatrix,
        side: MultiplicationSide,
    ) -> Result<GaugeMatrix, GaugeError> {
        field.validate_generator(generator)?;
        let target = field.geometry().link(site, axis)?;
        let word = self.resolve(field.geometry())?;
        let mut result = GaugeMatrix::zero(field.colors());
        let mut prefix = GaugeMatrix::identity(field.colors());
        for link in word {
            let factor = field.oriented(link);
            let next_prefix = prefix.multiply(&factor);
            result = result.multiply(&factor);
            if link.index == target {
                let derivative = if insert_after(link, side) {
                    next_prefix.multiply(generator)
                } else {
                    prefix.multiply(generator).multiply(&factor)
                };
                result.add_scaled(&derivative, if link.dagger { -1.0 } else { 1.0 });
            }
            prefix = next_prefix;
        }
        result.checked()
    }

    fn resolve(&self, geometry: &Geometry) -> Result<Vec<OrientedLink>, GaugeError> {
        let start = geometry.site(&self.start)?;
        Ok(self.word.walk(geometry, start).collect())
    }
}

/// Clover field strength `(1/4) P_su(sum of four oriented plaquettes)` at one site.
/// This is the anti-Hermitian, unit-lattice-spacing convention.
pub fn clover_tensor(
    field: &GaugeField,
    site: &[i64],
    mu: usize,
    nu: usize,
) -> Result<GaugeMatrix, GaugeError> {
    let geometry = field.geometry();
    geometry.validate_axis(mu)?;
    geometry.validate_axis(nu)?;
    if mu == nu {
        return Err(GaugeError::DegeneratePlane);
    }
    let start = geometry.site(site)?;
    let (a, b) = ((mu + 1) as i32, (nu + 1) as i32);
    let mut sum = GaugeMatrix::zero(field.colors());
    for (m, n) in [(a, b), (b, -a), (-a, -b), (-b, a)] {
        let word = PathWord::new(&[m, n, -m, -n], geometry.dimensions()).expect("validated axes");
        sum.add_scaled(&field.product(word.walk(geometry, start)), 0.25);
    }
    sum.project().checked()
}

fn insertions(
    word: &[OrientedLink],
    target: usize,
    side: MultiplicationSide,
) -> impl Iterator<Item = DerivativeTerm> + '_ {
    word.iter()
        .enumerate()
        .filter_map(move |(position, &link)| {
            (link.index == target).then_some(DerivativeTerm {
                sign: if link.dagger { -1 } else { 1 },
                insertion: position + usize::from(insert_after(link, side)),
            })
        })
}

fn insert_after(link: OrientedLink, side: MultiplicationSide) -> bool {
    link.dagger ^ (side == MultiplicationSide::Right)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct PathWord {
    steps: Vec<Step>,
}

impl PathWord {
    pub(super) fn new(steps: &[i32], dimensions: usize) -> Result<Self, GaugeError> {
        let steps = steps
            .iter()
            .map(|&direction| Step::new(direction, dimensions))
            .collect::<Result<_, _>>()?;
        Ok(Self { steps })
    }

    pub(super) fn walk<'a>(
        &'a self,
        geometry: &'a Geometry,
        start: usize,
    ) -> impl Iterator<Item = OrientedLink> + 'a {
        self.steps
            .iter()
            .scan(start, move |site, &step| Some(geometry.advance(site, step)))
    }

    pub(super) fn is_nonempty_closed(&self, geometry: &Geometry) -> bool {
        let mut site = 0;
        for &step in &self.steps {
            geometry.advance(&mut site, step);
        }
        !self.steps.is_empty() && site == 0
    }
}
