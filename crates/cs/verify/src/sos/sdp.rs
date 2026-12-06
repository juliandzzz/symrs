//! Dense phase-I SDP for numerical Gram candidates, not certificates.

/// Find an affine candidate; neither a candidate nor its absence proves feasibility.
pub(super) fn solve(
    dimensions: &[usize],
    constant: &[f64],
    directions: &[Vec<f64>],
    max_iterations: usize,
    tolerance: f64,
) -> Option<Vec<f64>> {
    assert!(dimensions.iter().all(|&n| n > 0));
    let entries = dimensions
        .iter()
        .try_fold(0usize, |total, &n| total.checked_add(n.checked_mul(n)?));
    assert_eq!(entries, Some(constant.len()));
    assert!(directions.iter().all(|a| a.len() == constant.len()));

    let phase = PhaseOne::new(dimensions, constant, directions)?;
    let mut iterate = phase.initial_iterate();
    for _ in 0..max_iterations {
        if phase.near_feasible(&iterate, tolerance) {
            break;
        }
        iterate = phase.advance(&iterate)?;
    }
    if !phase.near_feasible(&iterate, tolerance) {
        return None;
    }
    let result: Vec<_> = iterate
        .parameters
        .iter()
        .zip(&phase.direction_scales)
        .map(|(&y, &scale)| undo_scale(y, phase.constant_scale, scale))
        .collect();
    result.iter().all(|y| y.is_finite()).then_some(result)
}

struct PhaseOne {
    cone: Cone,
    constant: Vec<f64>,
    directions: Vec<Vec<f64>>,
    constant_scale: f64,
    direction_scales: Vec<f64>,
}

struct Iterate {
    parameters: Vec<f64>,
    primal: Vec<f64>,
    dual: Vec<f64>,
}

impl PhaseOne {
    fn new(dimensions: &[usize], constant: &[f64], directions: &[Vec<f64>]) -> Option<Self> {
        let constant_scale = max_abs(constant).max(f64::MIN_POSITIVE);
        let direction_scales: Vec<_> = directions.iter().map(|a| max_abs(a)).collect();
        if direction_scales.iter().any(|&s| s <= 0.0) {
            return None; // A direction can vanish in the exact-to-f64 conversion.
        }
        let mut constant: Vec<_> = constant.iter().map(|v| v / constant_scale).collect();
        let mut directions: Vec<Vec<_>> = directions
            .iter()
            .zip(&direction_scales)
            .map(|(a, scale)| a.iter().map(|v| v / scale).chain([0.0]).collect())
            .collect();

        // Minimize t with F(x) + t I ≽ 0 and 1 + t ≥ 0. The scalar block leaves
        // feasibility at t ≤ 0 unchanged and makes the shift direction independent.
        constant.push(1.0);
        let cone = Cone {
            dimensions: dimensions.iter().copied().chain([1]).collect(),
        };
        directions.push(cone.identity());
        Some(Self {
            cone,
            constant,
            directions,
            constant_scale,
            direction_scales,
        })
    }

    fn initial_iterate(&self) -> Iterate {
        let mut parameters = vec![0.0; self.directions.len()];
        // Strict diagonal dominance gives a positive definite primal slack.
        *parameters.last_mut().unwrap() = self.cone.max_row_sum(&self.constant) + 1.0;
        let primal = self.affine(&parameters);
        let dual = self
            .cone
            .identity()
            .into_iter()
            .map(|v| v / self.cone.rank())
            .collect();
        Iterate {
            parameters,
            primal,
            dual,
        }
    }

    fn near_feasible(&self, iterate: &Iterate, tolerance: f64) -> bool {
        let (shift, parameters) = iterate.parameters.split_last().unwrap();
        *shift <= tolerance || self.cone.cholesky(self.affine(parameters)).is_some()
    }

    fn advance(&self, iterate: &Iterate) -> Option<Iterate> {
        let cone = &self.cone;
        let system = NewtonSystem::new(self, iterate)?;
        let gap = dot(&iterate.primal, &iterate.dual);
        if !gap.is_finite() || gap <= 0.0 {
            return None;
        }

        let affine = system.direction(vec![0.0; self.constant.len()])?;
        let affine_primal = cone.interior_step(&iterate.primal, &affine.primal);
        let affine_dual = cone.interior_step(&iterate.dual, &affine.dual);
        let affine_gap = dot(
            &add_scaled(&iterate.primal, &affine.primal, affine_primal),
            &add_scaled(&iterate.dual, &affine.dual, affine_dual),
        );
        let mu = (affine_gap / gap).clamp(0.0, 1.0).powi(3) * gap / cone.rank();

        // Mehrotra correction: include the neglected affine quadratic term.
        let quadratic = cone.multiply(&affine.primal, &affine.dual);
        let correction = cone.multiply(&system.primal_inverse, &quadratic);
        let target = system
            .primal_inverse
            .iter()
            .zip(cone.symmetric_part(&correction))
            .map(|(inv, corr)| mu * inv - corr)
            .collect();
        let direction = system.direction(target)?;

        let step = 0.99
            * cone
                .interior_step(&iterate.primal, &direction.primal)
                .min(cone.interior_step(&iterate.dual, &direction.dual));
        if step <= 0.0 {
            return None;
        }
        let parameters = add_scaled(&iterate.parameters, &direction.parameters, step);
        let primal = self.affine(&parameters);
        let dual = add_scaled(&iterate.dual, &direction.dual, step);
        // Re-evaluate the affine slack instead of accumulating an equality residual.
        cone.cholesky(primal.clone())?;
        Some(Iterate {
            parameters,
            primal,
            dual,
        })
    }

    fn affine(&self, parameters: &[f64]) -> Vec<f64> {
        self.map(self.constant.clone(), parameters)
    }

    fn map(&self, mut offset: Vec<f64>, parameters: &[f64]) -> Vec<f64> {
        for (a, &y) in self.directions.iter().zip(parameters) {
            for (p, &v) in offset.iter_mut().zip(a) {
                *p += y * v;
            }
        }
        offset
    }
}

struct NewtonSystem<'a> {
    phase: &'a PhaseOne,
    iterate: &'a Iterate,
    primal_inverse: Vec<f64>,
    schur_factor: Vec<f64>,
    schur_scales: Vec<f64>,
}

impl<'a> NewtonSystem<'a> {
    fn new(phase: &'a PhaseOne, iterate: &'a Iterate) -> Option<Self> {
        let cone = &phase.cone;
        let lx = cone.cholesky(iterate.primal.clone())?;
        let lz = cone.cholesky(iterate.dual.clone())?;
        let lx_inverse = cone.solve_lower(&lx, cone.identity());
        let primal_inverse = cone.multiply(&cone.transpose(&lx_inverse), &lx_inverse);

        // Primal HKM scaling gives the Schur matrix as the Gram matrix of
        // W_i = L_X^{-1} A_i L_Z, where X = L_X L_X^T and Z = L_Z L_Z^T.
        let mut weights = Vec::with_capacity(phase.directions.len());
        let mut schur_scales = Vec::with_capacity(phase.directions.len());
        for a in &phase.directions {
            let mut weight = cone.multiply(&cone.solve_lower(&lx, a.clone()), &lz);
            let scale = dot(&weight, &weight).sqrt();
            if !scale.is_finite() || scale <= 0.0 {
                return None;
            }
            for entry in &mut weight {
                *entry /= scale;
            }
            weights.push(weight);
            schur_scales.push(scale);
        }
        let n = weights.len();
        let mut schur = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                let value = dot(&weights[i], &weights[j]);
                schur[i * n + j] = value;
                schur[j * n + i] = value;
            }
        }
        cholesky_in_place(n, &mut schur)?;
        Some(Self {
            phase,
            iterate,
            primal_inverse,
            schur_factor: schur,
            schur_scales,
        })
    }

    fn direction(&self, mut target: Vec<f64>) -> Option<Iterate> {
        // ΔZ = target - Z - sym(X^{-1} ΔX Z), with A*ΔZ = c - A*Z.
        let directions = &self.phase.directions;
        let n = directions.len();
        let mut parameters: Vec<_> = directions
            .iter()
            .zip(&self.schur_scales)
            .enumerate()
            .map(|(i, (a, &s))| {
                let cost = if i + 1 == n { 1.0 } else { 0.0 };
                (dot(a, &target) - cost) / s
            })
            .collect();
        solve_cholesky(&self.schur_factor, &mut parameters);
        for (value, &scale) in parameters.iter_mut().zip(&self.schur_scales) {
            *value /= scale;
        }
        if parameters.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let primal = self.phase.map(vec![0.0; target.len()], &parameters);
        let cone = &self.phase.cone;
        let product = cone.multiply(&primal, &self.iterate.dual);
        let product = cone.symmetric_part(&cone.multiply(&self.primal_inverse, &product));
        for ((entry, &dual), term) in target.iter_mut().zip(&self.iterate.dual).zip(product) {
            *entry -= dual + term;
        }
        Some(Iterate {
            parameters,
            primal,
            dual: target,
        })
    }
}

struct Cone {
    dimensions: Vec<usize>,
}

impl Cone {
    fn blocks(&self) -> impl Iterator<Item = (usize, std::ops::Range<usize>)> + '_ {
        self.dimensions.iter().scan(0, |offset, &n| {
            let start = *offset;
            *offset += n * n;
            Some((n, start..*offset))
        })
    }

    fn rank(&self) -> f64 {
        self.dimensions.iter().sum::<usize>() as f64
    }

    fn identity(&self) -> Vec<f64> {
        let entries = self.dimensions.iter().map(|&n| n * n).sum();
        let mut identity = vec![0.0; entries];
        for (n, range) in self.blocks() {
            for value in identity[range].iter_mut().step_by(n + 1) {
                *value = 1.0;
            }
        }
        identity
    }

    fn max_row_sum(&self, matrix: &[f64]) -> f64 {
        self.blocks()
            .flat_map(|(n, range)| matrix[range].chunks_exact(n))
            .map(|row| row.iter().map(|v| v.abs()).sum())
            .fold(0.0, f64::max)
    }

    fn cholesky(&self, mut matrix: Vec<f64>) -> Option<Vec<f64>> {
        for (n, range) in self.blocks() {
            cholesky_in_place(n, &mut matrix[range])?;
        }
        Some(matrix)
    }

    fn interior_step(&self, matrix: &[f64], direction: &[f64]) -> f64 {
        let feasible = |step| self.cholesky(add_scaled(matrix, direction, step)).is_some();
        if feasible(1.0) {
            return 1.0;
        }
        let (mut lo, mut hi) = (0.0, 1.0);
        // The small dense search gives up if the interior step is below 2^-24.
        for _ in 0..24 {
            let step = (lo + hi) * 0.5;
            if feasible(step) {
                lo = step;
            } else {
                hi = step;
            }
        }
        lo
    }

    fn multiply(&self, a: &[f64], b: &[f64]) -> Vec<f64> {
        let mut product = vec![0.0; a.len()];
        for (n, range) in self.blocks() {
            let (a, b) = (&a[range.clone()], &b[range.clone()]);
            for (row, out) in a.chunks_exact(n).zip(product[range].chunks_exact_mut(n)) {
                for (&a_ik, b_row) in row.iter().zip(b.chunks_exact(n)) {
                    for (c_ij, &b_kj) in out.iter_mut().zip(b_row) {
                        *c_ij += a_ik * b_kj;
                    }
                }
            }
        }
        product
    }

    fn solve_lower(&self, lower: &[f64], mut rhs: Vec<f64>) -> Vec<f64> {
        for (n, range) in self.blocks() {
            let lower = &lower[range.clone()];
            let rhs = &mut rhs[range];
            for i in 0..n {
                let (previous, current) = rhs.split_at_mut(i * n);
                let row = &mut current[..n];
                for (&l_ik, rhs_k) in lower[i * n..i * n + i].iter().zip(previous.chunks_exact(n)) {
                    for (rhs_ij, &rhs_kj) in row.iter_mut().zip(rhs_k) {
                        *rhs_ij -= l_ik * rhs_kj;
                    }
                }
                for value in row {
                    *value /= lower[i * n + i];
                }
            }
        }
        rhs
    }

    fn transpose(&self, matrix: &[f64]) -> Vec<f64> {
        let mut transposed = vec![0.0; matrix.len()];
        for (n, range) in self.blocks() {
            let matrix = &matrix[range.clone()];
            for (i, row) in transposed[range].chunks_exact_mut(n).enumerate() {
                for (j, val) in row.iter_mut().enumerate() {
                    *val = matrix[j * n + i];
                }
            }
        }
        transposed
    }

    fn symmetric_part(&self, matrix: &[f64]) -> Vec<f64> {
        matrix
            .iter()
            .zip(self.transpose(matrix))
            .map(|(a, b)| 0.5 * a + 0.5 * b)
            .collect()
    }
}

fn cholesky_in_place(n: usize, matrix: &mut [f64]) -> Option<()> {
    for i in 0..n {
        for j in 0..=i {
            let value =
                matrix[i * n + j] - dot(&matrix[i * n..i * n + j], &matrix[j * n..j * n + j]);
            matrix[i * n + j] = if i == j {
                if !value.is_finite() || value <= 0.0 {
                    return None;
                }
                value.sqrt()
            } else {
                value / matrix[j * n + j]
            };
        }
        matrix[i * n + i + 1..(i + 1) * n].fill(0.0);
    }
    Some(())
}

fn solve_cholesky(lower: &[f64], rhs: &mut [f64]) {
    let n = rhs.len();
    for i in 0..n {
        rhs[i] = (rhs[i] - dot(&lower[i * n..i * n + i], &rhs[..i])) / lower[i * n + i];
    }
    for i in (0..n).rev() {
        let tail: f64 = (i + 1..n).map(|j| lower[j * n + i] * rhs[j]).sum();
        rhs[i] = (rhs[i] - tail) / lower[i * n + i];
    }
}

fn undo_scale(value: f64, constant_scale: f64, direction_scale: f64) -> f64 {
    let ratio = constant_scale / direction_scale;
    if ratio.is_finite() && ratio > 0.0 {
        value * ratio
    } else if constant_scale < 1.0 {
        (value * constant_scale) / direction_scale
    } else {
        (value / direction_scale) * constant_scale
    }
}

fn max_abs(matrix: &[f64]) -> f64 {
    matrix.iter().map(|v| v.abs()).fold(0.0, f64::max)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(&a, &b)| a * b).sum()
}

fn add_scaled(value: &[f64], direction: &[f64], step: f64) -> Vec<f64> {
    value
        .iter()
        .zip(direction)
        .map(|(&x, &dx)| x + step * dx)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::solve;

    #[test]
    fn finds_interior_in_coupled_blocks() {
        let x = solve(
            &[1, 2],
            &[-2.0, 4.0, 0.0, 0.0, 1.0],
            &[vec![1.0, -1.0, 0.0, 0.0, 0.0]],
            60,
            1e-10,
        )
        .unwrap()[0];
        assert!(2.0 < x && x < 4.0, "x = {x}");
    }

    #[test]
    fn rescales_parameters_for_mismatched_magnitudes() {
        let x = solve(&[1, 1], &[-2e-90, 4e-90], &[vec![1e90, -1e90]], 60, 1e-10).unwrap()[0];
        let scaled = x * 1e180;
        assert!(2.0 < scaled && scaled < 4.0, "scaled x = {scaled}");
    }

    #[test]
    fn approaches_a_singular_point_without_strict_feasibility() {
        // Both 2×2 blocks must be singular: their determinants are
        // -(x - 1)^2 and -(y + 3/4)^2. The scalar block couples x and y.
        let x = solve(
            &[2, 2, 1],
            &[0.0, 1.0, 1.0, 2.0, 1.0, 0.75, 0.75, 0.0, 3.0],
            &[
                vec![1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0],
            ],
            60,
            1e-10,
        )
        .unwrap();
        assert!(
            (x[0] - 1.0).abs() < 3e-5 && (x[1] + 0.75).abs() < 3e-5,
            "x = {x:?}"
        );
    }

    #[test]
    fn finds_no_candidate_for_inconsistent_determinant() {
        // The determinant is at most 1 - 1.25^2 < 0 for every x.
        assert!(
            solve(
                &[2],
                &[0.0, 1.25, 1.25, 2.0],
                &[vec![1.0, 0.0, 0.0, -1.0]],
                60,
                1e-10
            )
            .is_none()
        );
    }

    #[test]
    fn handles_a_direction_parallel_to_the_identity_shift() {
        let x = solve(&[1], &[-2.0], &[vec![1.0]], 60, 1e-10).unwrap()[0];
        assert!(x > 2.0, "x = {x}");
    }
}
