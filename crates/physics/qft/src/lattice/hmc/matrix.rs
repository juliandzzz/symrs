//! Dense complex matrix storage and gauge-field evaluation.

use symrs_algebra::linear::normal_forms::DenseMatrix;

use super::GaugeError;
use super::geometry::{Geometry, OrientedLink};

/// A square binary64 matrix of complex entries `[real, imaginary]`.
#[derive(Debug, Clone, PartialEq)]
pub struct GaugeMatrix(DenseMatrix<[f64; 2]>);

impl GaugeMatrix {
    /// Constructs a matrix from finite complex entries in row-major order.
    pub fn new(colors: usize, entries: Vec<[f64; 2]>) -> Result<Self, GaugeError> {
        if colors < 2 {
            return Err(GaugeError::MatrixData);
        }
        let matrix =
            DenseMatrix::new(colors, colors, entries).map_err(|_| GaugeError::MatrixData)?;
        Self(matrix).checked().map_err(|_| GaugeError::MatrixData)
    }

    /// Number of colors.
    pub fn colors(&self) -> usize {
        self.0.rows()
    }

    /// Complex entries in row-major order, with real part first.
    pub fn entries(&self) -> &[[f64; 2]] {
        self.0.as_slice()
    }

    pub(super) fn zero(n: usize) -> Self {
        Self::from_fn(n, |_, _| [0.0, 0.0])
    }

    pub(super) fn identity(n: usize) -> Self {
        Self::from_fn(n, |r, c| [f64::from(r == c), 0.0])
    }

    pub(super) fn adjoint(&self) -> Self {
        Self::from_fn(self.colors(), |r, c| {
            let [re, im] = self.0[(c, r)];
            [re, -im]
        })
    }

    pub(super) fn multiply(&self, rhs: &Self) -> Self {
        let n = self.colors();
        debug_assert_eq!(n, rhs.colors());
        Self::from_fn(n, |r, c| {
            let mut out = [0.0, 0.0];
            for k in 0..n {
                let [a, b] = self.0[(r, k)];
                let [x, y] = rhs.0[(k, c)];
                out[0] += a * x - b * y;
                out[1] += a * y + b * x;
            }
            out
        })
    }

    pub(super) fn add_scaled(&mut self, rhs: &Self, factor: f64) {
        let n = self.colors();
        debug_assert_eq!(n, rhs.colors());
        for r in 0..n {
            for c in 0..n {
                let [re, im] = rhs.0[(r, c)];
                let entry = &mut self.0[(r, c)];
                entry[0] += factor * re;
                entry[1] += factor * im;
            }
        }
    }

    pub(super) fn scale(self, factor: f64) -> Self {
        Self::from_fn(self.colors(), |r, c| {
            let [re, im] = self.0[(r, c)];
            [factor * re, factor * im]
        })
    }

    pub(super) fn real_trace(&self) -> f64 {
        (0..self.colors()).map(|r| self.0[(r, r)][0]).sum()
    }

    pub(super) fn project(&self) -> Self {
        let n = self.colors();
        let mean = (0..n).map(|r| self.0[(r, r)][1] / n as f64).sum::<f64>();
        Self::from_fn(n, |r, c| {
            let [a, b] = self.0[(r, c)];
            if r == c {
                [0.0, b - mean]
            } else {
                let [x, y] = self.0[(c, r)];
                [0.5 * a - 0.5 * x, 0.5 * b + 0.5 * y]
            }
        })
    }

    pub(super) fn checked(self) -> Result<Self, GaugeError> {
        if self.entries().iter().flatten().all(|x| x.is_finite()) {
            Ok(self)
        } else {
            Err(GaugeError::NonFiniteResult)
        }
    }

    fn from_fn(n: usize, entries: impl FnMut(usize, usize) -> [f64; 2]) -> Self {
        Self(DenseMatrix::from_fn(n, n, entries).expect("dimension comes from an allocated matrix"))
    }
}

/// Projects onto traceless anti-Hermitian matrices: `(M−M†)/2 − i Im Tr(M) I/N`.
pub fn project_su(matrix: &GaugeMatrix) -> Result<GaugeMatrix, GaugeError> {
    matrix.project().checked()
}

/// Forward links ordered by lexicographic site (last coordinate fastest), then axis.
/// Matrix shape and finiteness are checked; group membership is a caller invariant.
#[derive(Debug, Clone)]
pub struct GaugeField {
    geometry: Geometry,
    links: Vec<GaugeMatrix>,
}

impl GaugeField {
    /// Constructs a field from one matrix per forward link.
    pub fn new(shape: Vec<usize>, links: Vec<GaugeMatrix>) -> Result<Self, GaugeError> {
        let geometry = Geometry::new(shape)?;
        if geometry.link_count() != links.len() {
            return Err(GaugeError::FieldLinkCount {
                expected: geometry.link_count(),
                actual: links.len(),
            });
        }
        let colors = links[0].colors();
        if links.iter().any(|link| link.colors() != colors) {
            return Err(GaugeError::Colors);
        }
        Ok(Self { geometry, links })
    }

    /// Extents of the periodic lattice.
    pub fn shape(&self) -> &[usize] {
        self.geometry.shape()
    }

    /// Common dimension of all link matrices.
    pub fn colors(&self) -> usize {
        self.links[0].colors()
    }

    /// All forward links in dense field order.
    pub fn links(&self) -> &[GaugeMatrix] {
        &self.links
    }

    pub(super) fn geometry(&self) -> &Geometry {
        &self.geometry
    }

    pub(super) fn oriented(&self, link: OrientedLink) -> GaugeMatrix {
        let matrix = &self.links[link.index];
        if link.dagger {
            matrix.adjoint()
        } else {
            matrix.clone()
        }
    }

    pub(super) fn product(&self, word: impl IntoIterator<Item = OrientedLink>) -> GaugeMatrix {
        let mut word = word.into_iter();
        let Some(first) = word.next() else {
            return GaugeMatrix::identity(self.colors());
        };
        word.fold(self.oriented(first), |product, link| {
            if link.dagger {
                product.multiply(&self.links[link.index].adjoint())
            } else {
                product.multiply(&self.links[link.index])
            }
        })
    }

    pub(super) fn validate_generator(&self, generator: &GaugeMatrix) -> Result<(), GaugeError> {
        if self.colors() != generator.colors() {
            return Err(GaugeError::Colors);
        }
        let scale = generator
            .entries()
            .iter()
            .flatten()
            .fold(0.0_f64, |m, x| m.max(x.abs()));
        let tolerance = (8.0 * self.colors() as f64 * f64::EPSILON) * scale;
        if generator
            .entries()
            .iter()
            .flatten()
            .zip(generator.project().entries().iter().flatten())
            .any(|(x, y)| (x - y).abs() > tolerance)
        {
            return Err(GaugeError::Generator);
        }
        Ok(())
    }
}
