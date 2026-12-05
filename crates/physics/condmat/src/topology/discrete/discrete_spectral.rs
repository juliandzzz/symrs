use super::discrete_matrix::{Complex64, Matrix};

pub(super) struct Rotation {
    cosine: f64,
    sine: f64,
    phase: Complex64,
}

pub(super) const MAX_SWEEPS: usize = 64;
pub(super) const JACOBI_TOLERANCE: f64 = 8.0 * f64::EPSILON;

/// Diagonalizes a bounded, explicitly Hermitian matrix by cyclic unitary Jacobi sweeps.
pub(super) fn hermitian_eigen(mut matrix: Matrix) -> Option<(Vec<f64>, Matrix)> {
    let (size, _) = matrix.shape();
    let mut vectors = Matrix::identity(size);
    let tolerance = JACOBI_TOLERANCE * matrix.max_component();
    for _ in 0..MAX_SWEEPS {
        let mut rotated = false;
        for p in 0..size {
            for q in p + 1..size {
                let z = matrix[(p, q)];
                if z.abs() <= tolerance {
                    continue;
                }
                let a = matrix[(p, p)].parts().0;
                let d = matrix[(q, q)].parts().0;
                let rotation = Rotation::new(a, d, z);
                rotate_hermitian(&mut matrix, p, q, &rotation, a, d, z.abs());
                rotation.apply(&mut vectors, p, q);
                rotated = true;
            }
        }
        if !rotated {
            let diagonal = |i| matrix[(i, i)].parts().0;
            let mut permutation: Vec<_> = (0..size).collect();
            permutation.sort_by(|&a, &b| diagonal(a).total_cmp(&diagonal(b)));
            let values = permutation.iter().copied().map(diagonal).collect();
            return Some((values, vectors.select_columns(&permutation)));
        }
    }
    None
}

impl Rotation {
    pub(super) fn new(a: f64, d: f64, z: Complex64) -> Self {
        let magnitude = z.abs();
        let half_difference = 0.5 * (d - a);
        let tangent = (magnitude / (half_difference.abs() + half_difference.hypot(magnitude)))
            .copysign(half_difference);
        let cosine = 1.0 / tangent.hypot(1.0);
        Self {
            cosine,
            sine: tangent * cosine,
            phase: z / magnitude,
        }
    }

    pub(super) fn apply(&self, target: &mut Matrix, p: usize, q: usize) {
        let (rows, _) = target.shape();
        for i in 0..rows {
            (target[(i, p)], target[(i, q)]) = self.mix(target[(i, p)], target[(i, q)]);
        }
    }

    fn mix(&self, x: Complex64, y: Complex64) -> (Complex64, Complex64) {
        let off = self.phase * self.sine;
        (x * self.cosine - off.conj() * y, off * x + y * self.cosine)
    }
}

fn rotate_hermitian(
    matrix: &mut Matrix,
    p: usize,
    q: usize,
    rotation: &Rotation,
    a: f64,
    d: f64,
    magnitude: f64,
) {
    let (size, _) = matrix.shape();
    for i in 0..size {
        if i != p && i != q {
            let (ip, iq) = rotation.mix(matrix[(i, p)], matrix[(i, q)]);
            matrix[(i, p)] = ip;
            matrix[(i, q)] = iq;
            matrix[(p, i)] = ip.conj();
            matrix[(q, i)] = iq.conj();
        }
    }
    let shift = rotation.sine / rotation.cosine * magnitude;
    matrix[(p, p)] = (a - shift).into();
    matrix[(q, q)] = (d + shift).into();
    matrix[(p, q)] = Complex64::default();
    matrix[(q, p)] = Complex64::default();
}
