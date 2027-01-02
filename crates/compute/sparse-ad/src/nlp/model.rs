//! Numerical model and sparse condensed primal–dual Newton equations.

use std::collections::BTreeMap;

use symrs_core::Symbol;

use crate::ad::{SparsityPattern, bounded_free_symbols};
use crate::kkt::NlpProblem;

use super::expression::{Program, fresh_auxiliary_symbols, validate_parameters};
use super::symmetric::SymmetricKktSolver;
use super::{KktResiduals, NlpError, NlpSolution, NlpStatus};

pub(super) struct Model {
    layout: Layout,
    program: Program,
    hessian: SparsityPattern,
    jacobian: SparsityPattern,
}

#[derive(Clone)]
pub(super) struct Point {
    layout: Layout,
    unknowns: Vec<f64>,
    slacks: Vec<f64>,
}

#[derive(Clone)]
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

    pub(super) fn trial(&self, point: &Point, eval: &Evaluation) -> Trial<'_> {
        Trial {
            program: &self.program,
            point: point.clone(),
            eval: eval.clone(),
            registers: self.program.registers(),
        }
    }

    pub(super) fn newton(&self, point: &Point) -> Newton<'_> {
        let n = self.layout.unknowns;
        let constraints = n - self.layout.primal;
        Newton {
            model: self,
            solver: SymmetricKktSolver::new(&self.hessian, &self.jacobian),
            direction: point.clone(),
            rhs: vec![0.0; n],
            scales: vec![1.0; constraints],
            diagonal: vec![0.0; constraints],
        }
    }
}

pub(super) struct Newton<'a> {
    model: &'a Model,
    solver: SymmetricKktSolver,
    direction: Point,
    rhs: Vec<f64>,
    scales: Vec<f64>,
    diagonal: Vec<f64>,
}

impl Newton<'_> {
    pub(super) fn direction(
        &mut self,
        point: &Point,
        eval: &Evaluation,
        barrier: f64,
    ) -> Option<&Point> {
        let n = point.layout.primal;
        let ne = point.layout.equality_end;
        let (hessian, jacobian) = eval.derivatives(self.model.hessian.column_indices().len());
        for (rhs, &value) in self
            .rhs
            .iter_mut()
            .zip(eval.stationarity().iter().chain(eval.equalities()))
        {
            *rhs = -value;
        }
        // Eliminate Δs only and symmetrically scale Δz by sqrt(z / (z+s)).
        // Unlike forming Gᵀ diag(z/s) G, this does not create cliques in wide rows.
        for (i, ((&s, &z), (&rg, &sz))) in point
            .slack_and_dual()
            .zip(eval.slack_residuals())
            .enumerate()
        {
            let zroot = z.sqrt();
            let sroot = s.sqrt();
            let norm = zroot.hypot(sroot);
            let q = zroot / norm;
            self.rhs[ne + i] = (sz - barrier) / zroot / norm - q * rg;
            self.scales[ne - n + i] = q;
            self.diagonal[ne - n + i] = -(sroot / norm).powi(2);
        }
        self.solver
            .assemble(hessian, jacobian, &self.scales, &self.diagonal);
        let unknowns = &mut self.direction.unknowns;
        self.solver.solve(&self.rhs, unknowns, barrier).ok()?;
        for (dz, q) in unknowns[ne..].iter_mut().zip(&self.scales[ne - n..]) {
            *dz *= q;
        }
        for ((entries, &rg), ds) in rows(&self.model.jacobian, jacobian)
            .skip(ne - n)
            .zip(eval.inequalities())
            .zip(&mut self.direction.slacks)
        {
            *ds = entries.fold(-rg, |ds, (&column, &value)| {
                (-value).mul_add(unknowns[column], ds)
            });
            if !ds.is_finite() {
                return None;
            }
        }
        Some(&self.direction)
    }
}

pub(super) struct Trial<'a> {
    program: &'a Program,
    point: Point,
    eval: Evaluation,
    registers: Vec<f64>,
}

impl Trial<'_> {
    pub(super) fn evaluate(
        &mut self,
        point: &Point,
        direction: &Point,
        length: f64,
    ) -> Option<(&Point, &Evaluation)> {
        let step = |values: &[f64], deltas: &[f64], trial: &mut [f64]| {
            for ((&x, &dx), next) in values.iter().zip(deltas).zip(trial) {
                *next = length.mul_add(dx, x);
            }
        };
        step(
            &point.unknowns,
            &direction.unknowns,
            &mut self.point.unknowns,
        );
        step(&point.slacks, &direction.slacks, &mut self.point.slacks);
        if !self
            .point
            .slack_and_dual()
            .all(|(&s, &z)| s > 0.0 && z > 0.0)
        {
            return None;
        }
        self.eval
            .refresh(&self.point, self.program, &mut self.registers)?;
        Some((&self.point, &self.eval))
    }

    pub(super) fn accept(&mut self, point: &mut Point, eval: &mut Evaluation) {
        std::mem::swap(&mut self.point, point);
        std::mem::swap(&mut self.eval, eval);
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
        let mut eval = Self {
            layout: point.layout,
            outputs,
            inequality: vec![0.0; point.slacks.len()],
            complementarity: vec![0.0; point.slacks.len()],
        };
        eval.update(point)?;
        Some(eval)
    }

    fn refresh(
        &mut self,
        point: &Point,
        program: &Program,
        registers: &mut Vec<f64>,
    ) -> Option<()> {
        program.evaluate_into(|i| point.unknowns[i], registers, &mut self.outputs)?;
        self.update(point)
    }

    fn update(&mut self, point: &Point) -> Option<()> {
        let g = &self.outputs[1 + self.layout.equality_end..1 + self.layout.unknowns];
        for (i, (&s, &z)) in point.slack_and_dual().enumerate() {
            self.inequality[i] = g[i] + s;
            self.complementarity[i] = s * z;
            if !self.inequality[i].is_finite() || !self.complementarity[i].is_finite() {
                return None;
            }
        }
        Some(())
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
