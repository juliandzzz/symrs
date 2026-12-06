//! Numerical model and sparse condensed primal–dual Newton equations.

use std::collections::BTreeMap;

use symrs_core::Symbol;

use crate::ad::{SparsityPattern, bounded_free_symbols};
use crate::kkt::NlpProblem;

use super::expression::{Program, fresh_auxiliary_symbols, validate_parameters};
use super::linear::{LinearFailure, SparseSystem};
use super::{KktResiduals, NlpError, NlpSolution, NlpStatus};

pub(super) struct Model {
    layout: Layout,
    program: Program,
    hessian: SparsityPattern,
    jacobian: SparsityPattern,
}

pub(super) struct Point {
    layout: Layout,
    unknowns: Vec<f64>,
    slacks: Vec<f64>,
}

pub(super) struct Evaluation {
    layout: Layout,
    outputs: Vec<f64>,
    inequality: Vec<f64>,
    complementarity: Vec<f64>,
}

#[derive(Clone, Copy)]
struct Layout {
    primal: usize,
    equality_end: usize,
    unknowns: usize,
}

impl Model {
    pub(super) fn new(
        problem: &NlpProblem,
        parameters: &BTreeMap<Symbol, f64>,
    ) -> Result<Self, NlpError> {
        let primal = problem.variables().len();
        let equality_end = primal + problem.equalities().len();
        let unknowns = equality_end + problem.inequalities().len();
        let layout = Layout {
            primal,
            equality_end,
            unknowns,
        };
        let sources: Vec<_> = std::iter::once(problem.objective())
            .chain(problem.equalities())
            .chain(problem.inequalities())
            .cloned()
            .collect();
        let symbols = bounded_free_symbols(&sources)?;
        validate_parameters(problem.variables(), &symbols, parameters)?;
        let duals = fresh_auxiliary_symbols(symbols, problem.variables(), unknowns - primal);
        let (equalities, inequalities) = duals.split_at(equality_end - primal);
        let kkt = problem.kkt(equalities, inequalities)?;
        let hessian = kkt.lagrangian_hessian()?;
        let jacobian = kkt.constraint_jacobian()?;
        let program = Program::compile(
            std::iter::once(problem.objective())
                .chain(&kkt.residual()[..equality_end])
                .chain(kkt.inequalities())
                .chain(hessian.values())
                .chain(jacobian.values()),
            kkt.variables(),
            parameters,
        )?;
        Ok(Self {
            layout,
            program,
            hessian: hessian.pattern().clone(),
            jacobian: jacobian.pattern().clone(),
        })
    }

    pub(super) fn initialize(&self, initial: &[f64]) -> Option<(Point, Evaluation)> {
        let mut unknowns = vec![0.0; self.layout.unknowns];
        unknowns[..self.layout.primal].copy_from_slice(initial);
        unknowns[self.layout.equality_end..].fill(1.0);
        let outputs = self.program.evaluate(&unknowns)?;
        let slacks = outputs[1 + self.layout.equality_end..1 + self.layout.unknowns]
            .iter()
            .map(|&g| 1.0_f64.max(-g))
            .collect();
        let point = Point {
            layout: self.layout,
            unknowns,
            slacks,
        };
        let evaluation = Evaluation::new(&point, outputs)?;
        Some((point, evaluation))
    }

    pub(super) fn evaluate(&self, point: &Point) -> Option<Evaluation> {
        Evaluation::new(point, self.program.evaluate(&point.unknowns)?)
    }

    pub(super) fn direction(
        &self,
        point: &Point,
        eval: &Evaluation,
        barrier: f64,
    ) -> Option<Point> {
        let (hessian, jacobian) = eval.derivatives(self.hessian.column_indices().len());
        match self.solve_newton(point, eval, barrier, hessian, jacobian, 0.0) {
            Ok(direction) if self.curvature(point, &direction, hessian) >= 0.0 => Some(direction),
            Ok(_) | Err(LinearFailure::Singular) => {
                let shift = self.positive_definite_shift(hessian);
                self.solve_newton(point, eval, barrier, hessian, jacobian, shift)
                    .ok()
            }
            Err(
                LinearFailure::Inconsistent | LinearFailure::Nonfinite | LinearFailure::FillLimit,
            ) => None,
        }
    }

    fn solve_newton(
        &self,
        point: &Point,
        eval: &Evaluation,
        barrier: f64,
        hessian: &[f64],
        jacobian: &[f64],
        shift: f64,
    ) -> Result<Point, LinearFailure> {
        let n = self.layout.primal;
        let ne = self.layout.equality_end;
        let mut rhs: Vec<_> = eval
            .stationarity()
            .iter()
            .chain(eval.equalities())
            .map(|x| -x)
            .collect();
        let mut scale = Vec::with_capacity(point.slacks.len());
        let mut diagonal = Vec::with_capacity(point.slacks.len());
        // Eliminate Δs only and symmetrically scale Δz by sqrt(z / (z+s)).
        // Unlike forming Gᵀ diag(z/s) G, this does not create cliques in wide rows.
        for ((&s, &z), (&rg, &sz)) in point.slack_and_dual().zip(eval.slack_residuals()) {
            let zroot = z.sqrt();
            let sroot = s.sqrt();
            let norm = zroot.hypot(sroot);
            let q = zroot / norm;
            rhs.push((sz - barrier) / zroot / norm - q * rg);
            scale.push(q);
            diagonal.push(-(sroot / norm).powi(2));
        }
        let mut system = SparseSystem::new(rhs);
        for (row, entries) in rows(&self.hessian, hessian).enumerate() {
            let mut diagonal = shift;
            for (&column, &value) in entries {
                if row == column {
                    diagonal += value;
                } else {
                    system.set(row, column, value);
                }
            }
            system.set(row, row, diagonal);
        }
        for (row, entries) in (n..self.layout.unknowns).zip(rows(&self.jacobian, jacobian)) {
            let q = if row < ne { 1.0 } else { scale[row - ne] };
            for (&column, &value) in entries {
                system.set(row, column, q * value);
                system.set(column, row, q * value);
            }
        }
        for (row, value) in (ne..self.layout.unknowns).zip(diagonal) {
            system.set(row, row, value);
        }
        let mut unknowns = system.solve()?;
        for (dz, q) in unknowns[ne..].iter_mut().zip(scale) {
            *dz *= q;
        }
        let slacks: Vec<_> = rows(&self.jacobian, jacobian)
            .skip(ne - n)
            .zip(eval.inequalities())
            .map(|(entries, &rg)| {
                entries.fold(-rg, |ds, (&column, &value)| {
                    (-value).mul_add(unknowns[column], ds)
                })
            })
            .collect();
        if slacks.iter().any(|ds| !ds.is_finite()) {
            return Err(LinearFailure::Nonfinite);
        }
        Ok(Point {
            layout: self.layout,
            unknowns,
            slacks,
        })
    }

    fn curvature(&self, point: &Point, direction: &Point, hessian: &[f64]) -> f64 {
        let dx = direction.primal();
        let primal: f64 = rows(&self.hessian, hessian)
            .zip(dx)
            .map(|(row, &d)| d * row.map(|(&j, &value)| value * dx[j]).sum::<f64>())
            .sum();
        let slack: f64 = point
            .slack_and_dual()
            .zip(&direction.slacks)
            .map(|((&s, &z), &ds)| (ds / s.sqrt() * z.sqrt()).powi(2))
            .sum();
        primal + slack
    }

    fn positive_definite_shift(&self, hessian: &[f64]) -> f64 {
        // A Gershgorin shift is used only when unshifted Newton cannot supply
        // a nonnegative-curvature direction. It preserves the sparsity pattern.
        let lower_bound = rows(&self.hessian, hessian)
            .enumerate()
            .map(|(i, row)| {
                row.map(|(&j, &value)| if i == j { value } else { -value.abs() })
                    .sum::<f64>()
            })
            .fold(0.0, f64::min);
        -lower_bound + 1e-6 * lower_bound.abs().max(1.0)
    }
}

impl Point {
    pub(super) fn initial_barrier(&self) -> f64 {
        let weight = 0.1 / self.slacks.len().max(1) as f64;
        self.slack_and_dual().map(|(&s, &z)| (s * z) * weight).sum()
    }

    pub(super) fn interior_step(&self, direction: &Self) -> f64 {
        const FRACTION: f64 = 0.995;
        self.slacks
            .iter()
            .chain(self.inequality_multipliers())
            .zip(
                direction
                    .slacks
                    .iter()
                    .chain(direction.inequality_multipliers()),
            )
            .filter(|&(_, &dx)| dx < 0.0)
            .map(|(&x, &dx)| FRACTION * (x / -dx))
            .fold(1.0, f64::min)
    }

    pub(super) fn step(&self, direction: &Self, length: f64) -> Option<Self> {
        let step = |values: &[f64], deltas: &[f64]| {
            values
                .iter()
                .zip(deltas)
                .map(|(&x, &dx)| length.mul_add(dx, x))
                .collect()
        };
        let trial = Self {
            layout: self.layout,
            unknowns: step(&self.unknowns, &direction.unknowns),
            slacks: step(&self.slacks, &direction.slacks),
        };
        let interior = trial.slack_and_dual().all(|(&s, &z)| s > 0.0 && z > 0.0);
        interior.then_some(trial)
    }

    pub(super) fn into_solution(
        mut self,
        objective: f64,
        status: NlpStatus,
        iterations: usize,
        residuals: KktResiduals,
    ) -> NlpSolution {
        let inequality_multipliers = self.unknowns.split_off(self.layout.equality_end);
        let equality_multipliers = self.unknowns.split_off(self.layout.primal);
        NlpSolution {
            primal: self.unknowns,
            equality_multipliers,
            inequality_multipliers,
            slacks: self.slacks,
            objective,
            status,
            iterations,
            residuals,
        }
    }

    pub(super) fn dual_norm(&self) -> f64 {
        infinity_norm(&self.unknowns[self.layout.primal..])
    }

    pub(super) fn log_slacks(&self) -> f64 {
        self.slacks.iter().map(|s| s.ln()).sum()
    }

    fn primal(&self) -> &[f64] {
        &self.unknowns[..self.layout.primal]
    }

    fn equality_multipliers(&self) -> &[f64] {
        &self.unknowns[self.layout.primal..self.layout.equality_end]
    }

    fn slack_and_dual(&self) -> impl Iterator<Item = (&f64, &f64)> {
        self.slacks.iter().zip(self.inequality_multipliers())
    }

    fn inequality_multipliers(&self) -> &[f64] {
        &self.unknowns[self.layout.equality_end..]
    }
}

impl Evaluation {
    fn new(point: &Point, outputs: Vec<f64>) -> Option<Self> {
        let layout = point.layout;
        let g = &outputs[1 + layout.equality_end..1 + layout.unknowns];
        let inequality: Vec<_> = g.iter().zip(&point.slacks).map(|(&g, &s)| g + s).collect();
        let complementarity: Vec<_> = point
            .slacks
            .iter()
            .zip(point.inequality_multipliers())
            .map(|(&s, &z)| s * z)
            .collect();
        if inequality
            .iter()
            .chain(&complementarity)
            .any(|x| !x.is_finite())
        {
            return None;
        }
        Some(Self {
            layout,
            outputs,
            inequality,
            complementarity,
        })
    }

    pub(super) fn objective(&self) -> f64 {
        self.outputs[0]
    }

    pub(super) fn residuals(&self) -> KktResiduals {
        KktResiduals {
            stationarity: infinity_norm(self.stationarity()),
            equality: infinity_norm(self.equalities()),
            inequality: infinity_norm(&self.inequality),
            complementarity: infinity_norm(&self.complementarity),
        }
    }

    pub(super) fn feasibility(&self) -> f64 {
        self.equalities()
            .iter()
            .chain(self.inequalities())
            .map(|x| x.abs())
            .sum()
    }

    pub(super) fn barrier_slope(&self, point: &Point, direction: &Point, barrier: f64) -> f64 {
        // A·Δx = -h and G·Δx + Δs = -(g+s) convert ∇L·Δx to
        // the directional derivative of f - μ Σ log(s).
        let primal = dot(self.stationarity(), direction.primal());
        let equality = dot(self.equalities(), point.equality_multipliers());
        let inequality = dot(self.inequalities(), point.inequality_multipliers());
        let slack: f64 = point
            .slacks
            .iter()
            .zip(&direction.slacks)
            .zip(&self.complementarity)
            .map(|((&s, &ds), &sz)| (sz - barrier) * (ds / s))
            .sum();
        primal + equality + inequality + slack
    }

    pub(super) fn barrier_residual_max(&self, barrier: f64) -> f64 {
        self.barrier_residual(barrier)
            .map(f64::abs)
            .fold(0.0, f64::max)
    }

    pub(super) fn merit(&self, barrier: f64, scale: f64) -> f64 {
        self.barrier_residual(barrier)
            .map(|residual| residual / scale)
            .fold(0.0, f64::hypot)
    }

    fn barrier_residual(&self, barrier: f64) -> impl Iterator<Item = f64> {
        self.stationarity()
            .iter()
            .chain(self.equalities())
            .chain(&self.inequality)
            .copied()
            .chain(self.complementarity.iter().map(move |sz| sz - barrier))
    }

    fn derivatives(&self, hessian_entries: usize) -> (&[f64], &[f64]) {
        self.outputs[1 + self.layout.unknowns..].split_at(hessian_entries)
    }

    fn inequalities(&self) -> &[f64] {
        &self.inequality
    }

    fn slack_residuals(&self) -> impl Iterator<Item = (&f64, &f64)> {
        self.inequalities().iter().zip(&self.complementarity)
    }

    fn stationarity(&self) -> &[f64] {
        &self.outputs[1..1 + self.layout.primal]
    }

    fn equalities(&self) -> &[f64] {
        &self.outputs[1 + self.layout.primal..1 + self.layout.equality_end]
    }
}

fn rows<'a>(
    pattern: &'a SparsityPattern,
    values: &'a [f64],
) -> impl Iterator<Item = impl Iterator<Item = (&'a usize, &'a f64)>> {
    pattern.row_offsets().windows(2).map(move |ends| {
        let span = ends[0]..ends[1];
        pattern.column_indices()[span.clone()]
            .iter()
            .zip(&values[span])
    })
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

fn infinity_norm(values: &[f64]) -> f64 {
    values.iter().map(|x| x.abs()).fold(0.0, f64::max)
}
