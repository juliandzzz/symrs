//! Dense, real symmetric semidefinite programming with primal and dual witnesses.

use thiserror::Error;

mod gram;
mod matrix;
mod npa_model;
pub mod sdpa;

pub use npa_model::{NpaConstraint, solve_npa_bound, solve_npa_bound_with_constraints};
pub use sdpa::{SdpaError, SdpaSolution, npa_to_sdpa_sparse, parse_sdpa_solution};

use gram::GramFactor;
use matrix::{Cholesky, Coefficients, Matrix, norm};

/// Minimize ⟨C, X⟩ subject to ⟨Aᵢ, X⟩ = bᵢ and X positive semidefinite.
/// The matrix product here is the Frobenius inner product, including both
/// off-diagonal entries. Equality coefficient matrices must be independent.
#[derive(Debug)]
pub struct SdpProblem {
    objective: Matrix,
    equalities: Vec<Coefficients>,
    rhs: Vec<f64>,
    blocks: Vec<SdpBlock>,
}

/// Stopping parameters for the infeasible-start predictor–corrector method.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdpOptions {
    /// Absolute tolerance on each feasibility residual, the gap and complementarity.
    pub tolerance: f64,
    /// Maximum number of predictor–corrector updates.
    pub max_iterations: usize,
}

/// Primal and dual witnesses for a minimization problem. The dual maximizes
/// bᵀy subject to C − A*y = Z positive semidefinite.
#[derive(Clone, Debug, PartialEq)]
pub struct SdpSolution {
    pub dimension: usize,
    /// Row-major primal matrix X.
    pub primal: Vec<f64>,
    /// Dual equality multipliers y in input order.
    pub dual: Vec<f64>,
    /// Row-major dual slack Z.
    pub slack: Vec<f64>,
    pub primal_objective: f64,
    pub dual_objective: f64,
    /// Absolute primal–dual objective difference.
    pub duality_gap: f64,
    /// Euclidean equality residual ‖A(X) − b‖₂.
    pub primal_residual: f64,
    /// Frobenius dual feasibility residual ‖C − A*y − Z‖_F.
    pub dual_residual: f64,
    pub iterations: usize,
}

/// Malformed inputs or failure to meet the requested numerical tolerance.
#[derive(Clone, Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum SdpError {
    #[error("SDP dimension {dimension} or equality count {equalities} exceeds dense solver limits")]
    Size { dimension: usize, equalities: usize },
    #[error("expected a finite symmetric row-major matrix for the objective")]
    Objective,
    #[error("expected a finite symmetric row-major matrix and finite target for equality {0}")]
    Equality(usize),
    #[error("SDP tolerance and update limit must be positive, and tolerance must be finite")]
    Options,
    #[error("NPA moment is absent from the matrix: {0:?}")]
    MissingMoment(super::npa::NpaWord),
    #[error("NPA objective coefficients must be finite")]
    NpaObjective,
    #[error(
        "SDP Newton system lost positive definiteness at update {0} (dependent or ill-conditioned equalities)"
    )]
    SingularNewtonSystem(usize),
    #[error(
        "SDP did not converge in {iterations} updates (primal residual {primal_residual:e}, dual residual {dual_residual:e}, gap {duality_gap:e})"
    )]
    NoConvergence {
        iterations: usize,
        primal_residual: f64,
        dual_residual: f64,
        duality_gap: f64,
    },
}

impl SdpProblem {
    /// Build an SDP from dense real symmetric matrices of the given dimension.
    /// Each equality pairs a row-major matrix with its right-hand side.
    pub fn new(
        dimension: usize,
        objective: &[f64],
        constraints: &[(Vec<f64>, f64)],
    ) -> Result<Self, SdpError> {
        check_size(dimension, constraints.len())?;
        let objective = Matrix::symmetric(dimension, objective).ok_or(SdpError::Objective)?;
        let (equalities, rhs) = constraints
            .iter()
            .enumerate()
            .map(|(i, (matrix, target))| {
                let matrix = Matrix::symmetric(dimension, matrix)
                    .filter(|_| target.is_finite())
                    .ok_or(SdpError::Equality(i))?;
                Ok((Coefficients::from_matrix(&matrix), *target))
            })
            .collect::<Result<_, SdpError>>()?;
        Ok(Self {
            objective,
            equalities,
            rhs,
            blocks: vec![SdpBlock::Dense(dimension)],
        })
    }

    /// Solve using the HKM direction and Mehrotra predictor–corrector updates.
    /// This solver targets problems with strictly feasible primal and dual
    /// interiors; it does not produce infeasibility or unboundedness certificates.
    pub fn solve(&self, options: SdpOptions) -> Result<SdpSolution, SdpError> {
        if !options.tolerance.is_finite() || options.tolerance <= 0.0 || options.max_iterations == 0
        {
            return Err(SdpError::Options);
        }
        solve_ipm(self, options)
    }
}

impl Default for SdpOptions {
    fn default() -> Self {
        Self {
            tolerance: 1e-8,
            max_iterations: 100,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SdpBlock {
    Dense(usize),
    Diagonal(usize),
}

impl SdpBlock {
    fn size(self) -> usize {
        match self {
            Self::Dense(size) | Self::Diagonal(size) => size,
        }
    }
}

const MAX_DIMENSION: usize = 512;
const MAX_EQUALITIES: usize = 2048;

fn check_size(dimension: usize, equalities: usize) -> Result<(), SdpError> {
    // B stores one vectorized scaled symmetric coefficient per equality.
    let workspace = dimension.saturating_pow(2).saturating_mul(equalities);
    if dimension == 0
        || dimension > MAX_DIMENSION
        || equalities > MAX_EQUALITIES
        || workspace > (1 << 24)
    {
        return Err(SdpError::Size {
            dimension,
            equalities,
        });
    }
    Ok(())
}

struct Iterate {
    x: Matrix,
    y: Vec<f64>,
    z: Matrix,
}

struct Residuals {
    primal: Vec<f64>,
    dual: Matrix,
    primal_cost: f64,
    dual_cost: f64,
    complementarity: f64,
}

struct NewtonSystem<'a> {
    problem: &'a SdpProblem,
    x: &'a Matrix,
    primal_scale: Matrix,
    dual_scale: Matrix,
    z_inverse: Matrix,
    residuals: &'a Residuals,
    gram: GramFactor,
}

fn solve_ipm(problem: &SdpProblem, options: SdpOptions) -> Result<SdpSolution, SdpError> {
    let dimension = problem.objective.order();
    let mut point = Iterate {
        x: Matrix::eye(dimension, 1.0),
        y: vec![0.0; problem.rhs.len()],
        z: Matrix::eye(
            dimension,
            (problem.objective.frobenius_norm() / (dimension as f64).sqrt()).max(1.0),
        ),
    };
    for iterations in 0..=options.max_iterations {
        let residuals = point.residuals(problem);
        let primal_residual = norm(&residuals.primal);
        let dual_residual = residuals.dual.frobenius_norm();
        let duality_gap = (residuals.primal_cost - residuals.dual_cost).abs();
        if [
            primal_residual,
            dual_residual,
            duality_gap,
            residuals.complementarity.abs(),
        ]
        .into_iter()
        .all(|value| value <= options.tolerance)
        {
            return Ok(SdpSolution {
                dimension,
                primal: point.x.into_data(),
                dual: point.y,
                slack: point.z.into_data(),
                primal_objective: residuals.primal_cost,
                dual_objective: residuals.dual_cost,
                duality_gap,
                primal_residual,
                dual_residual,
                iterations,
            });
        }
        if iterations == options.max_iterations {
            return Err(SdpError::NoConvergence {
                iterations,
                primal_residual,
                dual_residual,
                duality_gap,
            });
        }
        let system = NewtonSystem::new(problem, &point, &residuals)
            .ok_or(SdpError::SingularNewtonSystem(iterations))?;
        let direction = system.predict_correct(&point);
        point.update(&direction);
    }
    unreachable!("iteration limit always returns residuals")
}

impl Iterate {
    fn residuals(&self, problem: &SdpProblem) -> Residuals {
        let primal = problem
            .equalities
            .iter()
            .zip(&problem.rhs)
            .map(|(a, b)| b - a.apply(&self.x))
            .collect();
        let mut dual = problem.objective.clone();
        dual.axpy(-1.0, &self.z);
        for (a, &y) in problem.equalities.iter().zip(&self.y) {
            a.accumulate(-y, &mut dual);
        }
        Residuals {
            primal,
            dual,
            primal_cost: problem.objective.dot(&self.x),
            dual_cost: self.y.iter().zip(&problem.rhs).map(|(y, b)| y * b).sum(),
            complementarity: self.x.dot(&self.z),
        }
    }

    fn update(&mut self, step: &Self) {
        let primal = interior_step(&self.x, &step.x, 0.995);
        let dual = interior_step(&self.z, &step.z, 0.995);
        self.x.axpy(primal, &step.x);
        self.z.axpy(dual, &step.z);
        for (y, dy) in self.y.iter_mut().zip(&step.y) {
            *y = dy.mul_add(dual, *y);
        }
    }
}

impl<'a> NewtonSystem<'a> {
    fn new(problem: &'a SdpProblem, point: &'a Iterate, residuals: &'a Residuals) -> Option<Self> {
        let x = &point.x;
        let primal_scale = Cholesky::factor(point.x.clone())?.lower();
        let dual_scale = Cholesky::factor(point.z.clone())?.inverse_transposed();
        let z_inverse = dual_scale.mul(&dual_scale.transpose());
        let columns = problem
            .equalities
            .iter()
            .map(|row| row.sandwich(&primal_scale, &dual_scale).into_data())
            .collect();
        let gram = GramFactor::factor(columns, x.order().pow(2))?;
        Some(Self {
            problem,
            x,
            primal_scale,
            dual_scale,
            z_inverse,
            residuals,
            gram,
        })
    }

    fn predict_correct(&self, point: &Iterate) -> Iterate {
        let mut affine_rhs = Matrix::zero(self.x.order());
        affine_rhs.axpy(-1.0, self.x);
        let affine = self.direction(affine_rhs.clone());
        let mut predicted_x = point.x.clone();
        let mut predicted_z = point.z.clone();
        predicted_x.axpy(interior_step(&point.x, &affine.x, 1.0), &affine.x);
        predicted_z.axpy(interior_step(&point.z, &affine.z, 1.0), &affine.z);
        let ratio =
            (predicted_x.dot(&predicted_z) / self.residuals.complementarity).clamp(0.0, 1.0);
        let target = ratio.powi(3) * self.residuals.complementarity / self.x.order() as f64;
        affine_rhs.axpy(target, &self.z_inverse);
        let mut second_order = affine.x.mul(&affine.z).mul(&self.z_inverse);
        second_order.symmetric_part();
        affine_rhs.axpy(-1.0, &second_order);
        self.direction(affine_rhs)
    }

    // HKM linearization: dX + sym(X dZ Z⁻¹) = centrality, dZ + A*dY = r_d.
    fn direction(&self, centrality: Matrix) -> Iterate {
        let mut offset = centrality;
        offset.axpy(
            -1.0,
            &self.scale_back(
                &self
                    .primal_scale
                    .transpose()
                    .mul(&self.residuals.dual)
                    .mul(&self.dual_scale),
            ),
        );
        let a = &self.problem.equalities;
        let rhs: Vec<_> = a
            .iter()
            .zip(&self.residuals.primal)
            .map(|(row, rp)| rp - row.apply(&offset))
            .collect();
        let (y, image) = self.gram.solve(&rhs);
        let mut z = self.residuals.dual.clone();
        for (&dy, row) in y.iter().zip(a) {
            row.accumulate(-dy, &mut z);
        }
        let mut x = offset;
        x.axpy(
            1.0,
            &self.scale_back(&Matrix::from_data(self.x.order(), image)),
        );
        Iterate { x, y, z }
    }

    // M(D) = sym(Lₓ (Lₓᵀ D L_z⁻ᵀ) L_z⁻¹); A M A* is the Gram of
    // the vectorized inner factors, not formed explicitly near the cone boundary.
    fn scale_back(&self, scaled_direction: &Matrix) -> Matrix {
        let mut image = self
            .primal_scale
            .mul(scaled_direction)
            .mul(&self.dual_scale.transpose());
        image.symmetric_part();
        image
    }
}

fn interior_step(matrix: &Matrix, direction: &Matrix, fraction: f64) -> f64 {
    let mut trial = matrix.clone();
    trial.axpy(fraction.recip(), direction);
    if Cholesky::factor(trial).is_some() {
        return 1.0;
    }
    let mut lower = 0.0;
    let mut upper = fraction.recip();
    // Convexity of the positive definite cone gives one feasible line interval.
    for _ in 0..24 {
        let mid = 0.5 * (lower + upper);
        let mut trial = matrix.clone();
        trial.axpy(mid, direction);
        if Cholesky::factor(trial).is_some() {
            lower = mid;
        } else {
            upper = mid;
        }
    }
    fraction * lower
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::super::npa::{
        NpaLevel, NpaMatrix, NpaWord, Observable, chsh_terms, i3322_terms, tilted_chsh_terms,
    };
    use super::matrix::{Cholesky, Matrix};
    use super::{
        NpaConstraint, SdpError, SdpOptions, SdpProblem, SdpSolution, SdpaError,
        npa_to_sdpa_sparse, parse_sdpa_solution, solve_npa_bound, solve_npa_bound_with_constraints,
    };

    #[test]
    fn primal_dual_witness_for_trace_one_off_diagonal_problem() {
        let problem =
            SdpProblem::new(2, &[0.0, 1.0, 1.0, 0.0], &[(vec![1.0, 0.0, 0.0, 1.0], 1.0)]).unwrap();
        let result = problem.solve(SdpOptions::default()).unwrap();
        verify_witness(&result, -1.0);
        assert!((result.primal[1] + 0.5).abs() < 1e-8);
        assert!((result.primal[2] + 0.5).abs() < 1e-8);
        assert!((result.dual[0] + 1.0).abs() < 1e-8);
        assert!((result.slack[0] - 1.0).abs() < 1e-8);
    }

    #[test]
    fn chsh_reaches_the_tsirelson_bound_at_each_available_level() {
        let terms = chsh_terms().map(|(word, coefficient)| (word, f64::from(coefficient)));
        for level in [NpaLevel::One, NpaLevel::OnePlusAb, NpaLevel::Two] {
            let matrix = NpaMatrix::for_chsh(level).unwrap();
            let result = solve_npa_bound(&matrix, &terms, SdpOptions::default()).unwrap();
            verify_witness(&result, -2.0 * 2.0_f64.sqrt());
            let mut values = BTreeMap::new();
            for row in 0..matrix.dimension() {
                for col in 0..matrix.dimension() {
                    let value = result.primal[row * matrix.dimension() + col];
                    let word = matrix.entry(row, col).unwrap();
                    if row == col {
                        assert!((value - 1.0).abs() < 1e-7);
                    }
                    if let Some(previous) = values.insert(word, value) {
                        assert!((value - previous).abs() < 1e-7);
                    }
                }
            }
            let reconstructed: f64 = terms
                .iter()
                .map(|(word, weight)| values[word] * weight)
                .sum();
            assert!((reconstructed + result.primal_objective).abs() < 1e-7);
        }
    }

    #[test]
    fn tilted_chsh_uses_marginals_in_a_stronger_relaxation() {
        let tilt = 1.0;
        let matrix = NpaMatrix::for_chsh(NpaLevel::OnePlusAb).unwrap();
        let result =
            solve_npa_bound(&matrix, &tilted_chsh_terms(tilt), SdpOptions::default()).unwrap();
        verify_witness(&result, -(8.0 + 2.0 * tilt * tilt).sqrt());
    }

    #[test]
    fn i3322_matches_local_normalization_and_nonlocal_npa_bound() {
        let matrix = NpaMatrix::new(NpaLevel::OnePlusAb, 3, 3).unwrap();
        let terms = i3322_terms();
        let local = (0_u8..64)
            .map(|bits| {
                terms
                    .iter()
                    .map(|(word, value)| {
                        value
                            * word
                                .observables()
                                .map(|op| {
                                    let setting = match op {
                                        Observable::Alice(i) => i,
                                        Observable::Bob(i) => 3 + i,
                                    };
                                    if (bits >> setting) & 1 == 0 {
                                        1.0
                                    } else {
                                        -1.0
                                    }
                                })
                                .product::<f64>()
                    })
                    .sum::<f64>()
            })
            .fold(f64::NEG_INFINITY, f64::max);
        assert_eq!(local, 0.0);
        let result = solve_npa_bound(&matrix, &terms, SdpOptions::default()).unwrap();
        verify_witness(&result, -0.251_470_9);
    }

    #[test]
    fn observed_correlator_conditions_a_bell_bound() {
        let matrix = NpaMatrix::for_chsh(NpaLevel::One).unwrap();
        let terms = chsh_terms().map(|(word, coefficient)| (word, f64::from(coefficient)));
        let a0b0 = NpaWord::new(&[Observable::Alice(0), Observable::Bob(0)]).unwrap();
        let observed = NpaConstraint {
            terms: vec![(a0b0, 1.0)],
            value: 0.0,
        };
        let result =
            solve_npa_bound_with_constraints(&matrix, &terms, &[observed], SdpOptions::default())
                .unwrap();
        verify_witness(&result, -1.5 * 3.0_f64.sqrt());
    }

    #[test]
    fn error_for_malformed_objective_or_missing_moment() {
        assert!(matches!(
            SdpProblem::new(2, &[0.0, 1.0, 0.0, 0.0], &[]),
            Err(SdpError::Objective)
        ));
        let matrix = NpaMatrix::for_chsh(NpaLevel::One).unwrap();
        let absent = NpaWord::new(&[Observable::Alice(5)]).unwrap();
        assert_eq!(
            solve_npa_bound(&matrix, &[(absent.clone(), 1.0)], SdpOptions::default()),
            Err(SdpError::MissingMoment(absent))
        );
    }

    #[test]
    fn detects_dependent_equalities_without_claiming_a_certificate() {
        let row = vec![1.0, 0.0, 0.0, 1.0];
        let problem =
            SdpProblem::new(2, &[1.0, 0.0, 0.0, 1.0], &[(row.clone(), 1.0), (row, 2.0)]).unwrap();
        assert!(matches!(
            problem.solve(SdpOptions::default()),
            Err(SdpError::SingularNewtonSystem(0))
        ));
    }

    #[test]
    fn handles_an_empty_equality_operator() {
        let problem = SdpProblem::new(1, &[2.0], &[]).unwrap();
        let result = problem.solve(SdpOptions::default()).unwrap();
        verify_witness(&result, 0.0);
        assert!(result.dual.is_empty());
        assert!((result.slack[0] - 2.0).abs() < 1e-8);
        let sparse = problem.to_sdpa_sparse();
        assert_eq!(
            SdpProblem::from_sdpa_sparse(&sparse)
                .unwrap()
                .to_sdpa_sparse(),
            sparse,
        );
    }

    #[test]
    fn sdpa_sparse_round_trip_uses_official_signs_and_upper_triangle() {
        let problem = SdpProblem::new(
            2,
            &[2.0, -1.0, -1.0, 4.0],
            &[(vec![1.0, 0.5, 0.5, 1.0], 3.0)],
        )
        .unwrap();
        let sparse = problem.to_sdpa_sparse();
        assert_eq!(
            sparse,
            concat!(
                "1\n1\n2\n-3e0\n",
                "0 1 1 1 -2e0\n0 1 1 2 1e0\n0 1 2 2 -4e0\n",
                "1 1 1 1 -1e0\n1 1 1 2 -5e-1\n1 1 2 2 -1e0\n",
            )
        );
        assert_eq!(
            SdpProblem::from_sdpa_sparse(&sparse)
                .unwrap()
                .to_sdpa_sparse(),
            sparse
        );
    }

    #[test]
    fn sdpa_sparse_preserves_mixed_blocks_and_their_optimization() {
        let text = concat!(
            "* Example with a full PSD block and a diagonal block\n",
            "\"objective matrices follow\"\n",
            "1 = mDIM\n2 = nBLOCK\n{2, -2} = bLOCKsTRUCT\n(-1)\n",
            "0 1 1 1 -2\n0 1 2 1 1\n0 1 2 2 -2\n",
            "0 2 1 1 -3\n0 2 2 2 -4\n",
            "1 1 1 1 -1\n1 1 2 2 -1\n1 2 1 1 -1\n1 2 2 2 -1\n",
        );
        let problem = SdpProblem::from_sdpa_sparse(text).unwrap();
        let canonical = problem.to_sdpa_sparse();
        assert!(canonical.starts_with("1\n2\n2 -2\n-1e0\n"));
        assert!(canonical.contains("0 1 1 2 1e0\n"));
        assert!(canonical.contains("0 2 2 2 -4e0\n"));
        let imported = SdpProblem::from_sdpa_sparse(&canonical).unwrap();
        assert_eq!(imported.to_sdpa_sparse(), canonical);
        verify_witness(&imported.solve(SdpOptions::default()).unwrap(), 1.0);
    }

    #[test]
    fn sdpa_sparse_rejects_malformed_input_and_duplicate_coordinates() {
        let duplicate = "1\n1\n2\n-1\n0 1 1 2 0\n0 1 2 1 -1\n";
        assert!(matches!(
            SdpProblem::from_sdpa_sparse(duplicate),
            Err(SdpaError::DuplicateEntry { line: 6 })
        ));
        for text in [
            "",
            "1\n0\n",
            "1\n1\n0\n",
            "1\n1\n1\nNaN\n",
            "1\n1\n1\n1\n2 1 1 1 1\n",
            "1\n1\n1\n1\n0 2 1 1 1\n",
            "1\n1\n1\n1\n0 1 0 1 1\n",
            "1\n1\n1\n1\n0 1 1 2 1\n",
            "1\n1\n1\n1\n0 1 1 1 inf\n",
            "1\n1\n1\n1\n0 1 1 1\n",
            "1\n1\n-2\n1\n0 1 1 2 1\n",
            "1\n2\n512 512\n1\n",
        ] {
            assert!(
                SdpProblem::from_sdpa_sparse(text).is_err(),
                "accepted {text:?}"
            );
        }
    }

    #[test]
    fn npa_sdpa_round_trip_preserves_chsh_and_observations() {
        let moments = NpaMatrix::for_chsh(NpaLevel::One).unwrap();
        let terms = chsh_terms().map(|(word, weight)| (word, f64::from(weight)));
        let observations = [NpaConstraint {
            terms: vec![terms[0].clone()],
            value: std::f64::consts::FRAC_1_SQRT_2,
        }];
        for constraints in [&[][..], &observations[..]] {
            let sparse = npa_to_sdpa_sparse(&moments, &terms, constraints).unwrap();
            let imported = SdpProblem::from_sdpa_sparse(&sparse).unwrap();
            assert_eq!(sparse, imported.to_sdpa_sparse());
            let result = imported.solve(SdpOptions::default()).unwrap();
            verify_witness(&result, -2.0 * 2.0_f64.sqrt());
            let direct = solve_npa_bound_with_constraints(
                &moments,
                &terms,
                constraints,
                SdpOptions::default(),
            )
            .unwrap();
            assert_eq!(result, direct);
        }
    }

    const SDPA_MIXED_REPORT: &str = concat!(
        "SDPA start at [test fixture]\n",
        "phase.value  = pdOPT\n   Iteration = 12\n        gap  = +3.0e-1\n",
        "objValPrimal = -5.7e0\nobjValDual = -6.0e0\n",
        "p.feas.error = +1.0e-8\nd.feas.error = +2.0e-8\n",
        "xVec =\n{+1.9e0,-2.0e0}\n",
        "xMat =\n{\n{ {+0.1,+0.0},\n  {+0.0,+1.0} }\n{+2.0,+3.0}\n}\n",
        "yMat =\n{\n{ {+3.0,+1.0},\n  {+1.0,+4.0} }\n{+4.0,+5.0}\n}\n",
        "SDPA end at [test fixture]\n",
    );

    #[test]
    fn sdpa_solution_maps_cli_witness_to_symrs_conventions() {
        let solution = parse_sdpa_solution(SDPA_MIXED_REPORT).unwrap();
        assert_eq!(solution.dimension, 4);
        assert_eq!(
            solution.primal,
            [
                3., 1., 0., 0., 1., 4., 0., 0., 0., 0., 4., 0., 0., 0., 0., 5.
            ]
        );
        assert_eq!(solution.dual, [1.9, -2.]);
        assert_eq!(
            solution.slack,
            [
                0.1, 0., 0., 0., 0., 1., 0., 0., 0., 0., 2., 0., 0., 0., 0., 3.
            ]
        );
        assert_eq!(solution.primal_objective, 6.0);
        assert_eq!(solution.dual_objective, 5.7);
        assert_eq!(solution.duality_gap, 0.3);
        assert_eq!(solution.primal_feasibility_error, 2e-8);
        assert_eq!(solution.dual_feasibility_error, 1e-8);
        assert_eq!(solution.iterations, 12);
    }

    #[test]
    fn sdpa_solution_rejects_wrong_phase_and_malformed_witnesses() {
        assert_eq!(
            parse_sdpa_solution(&SDPA_MIXED_REPORT.replace("pdOPT", "pINF_dFEAS")),
            Err(SdpaError::SolverPhase("pINF_dFEAS".into()))
        );
        for (before, after) in [
            ("xVec =", "xVec -"),
            ("{+4.0,+5.0}", "{+4.0}"),
            ("{+1.0,+4.0}", "{+1.0}"),
            ("{+1.0,+4.0}", "{+1.0,+4.0"),
            ("-6.0e0", "NaN"),
            ("+2.0e-8", "-2.0e-8"),
        ] {
            let malformed = SDPA_MIXED_REPORT.replace(before, after);
            assert!(
                parse_sdpa_solution(&malformed).is_err(),
                "accepted {malformed:?}"
            );
        }
    }

    fn verify_witness(solution: &SdpSolution, optimal: f64) {
        assert!(
            (solution.primal_objective - optimal).abs() < 1e-7,
            "{} != {optimal}",
            solution.primal_objective
        );
        assert!((solution.dual_objective - optimal).abs() < 1e-7);
        assert!(solution.duality_gap < 1e-7);
        assert!(solution.primal_residual < 1e-7);
        assert!(solution.dual_residual < 1e-7);
        for data in [&solution.primal, &solution.slack] {
            let matrix = Matrix::symmetric(solution.dimension, data).unwrap();
            assert!(Cholesky::factor(matrix).is_some());
        }
    }
}
