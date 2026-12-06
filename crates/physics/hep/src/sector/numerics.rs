//! Deterministic real cubature of the endpoint-subtracted Laurent integrands.

#![allow(clippy::mutable_key_type)] // Expr keys only cache their derived hash.

use std::collections::{BTreeMap, HashMap};
use std::f64::consts::PI;

use num_traits::ToPrimitive;
use rayon::prelude::*;
use symrs_core::{Expr, ExprView, Symbol};

use super::{SectorError, SectorLaurent};

impl SectorLaurent {
    /// Integrates all available coefficients using tensor Gauss–Legendre quadrature.
    ///
    /// `quadrature_order` is the number of nodes per coordinate (2–256).
    /// A fourth-power coordinate map clusters nodes near logarithmic endpoints.
    /// This is a fixed-order estimate, not an error bound; compare two orders
    /// to check convergence. Cost is exponential in the cube dimension.
    ///
    /// The numerical specialization is checked for nonnegative residual
    /// coefficients and positive constant terms, sufficient for absence of
    /// zeros on the closed cube. If a specialization removes a constant,
    /// rebuild the decomposition at that point.
    pub fn evaluate(
        &self,
        kinematics: &BTreeMap<Symbol, f64>,
        quadrature_order: usize,
    ) -> Result<BTreeMap<i32, f64>, SectorError> {
        if !(2..=256).contains(&quadrature_order) {
            return Err(SectorError::InvalidQuadratureOrder(quadrature_order));
        }
        if self.coefficients().is_empty() {
            return Ok(BTreeMap::new());
        }
        self.validate_kinematics(kinematics)?;
        let mut budget = 100_000_000_usize;
        for terms in self.coefficients().values() {
            for term in terms {
                let count = quadrature_order
                    .checked_pow(term.variables().len() as u32)
                    .ok_or(SectorError::ResourceLimit(
                        "quadrature exceeds 100 million points",
                    ))?;
                budget = budget.checked_sub(count).ok_or(SectorError::ResourceLimit(
                    "quadrature exceeds 100 million points",
                ))?;
            }
        }
        let nodes = gauss_legendre(quadrature_order)?;
        self.coefficients()
            .iter()
            .map(|(&order, terms)| {
                let integrate = |term: &super::SectorIntegrand| {
                    let program =
                        Program::compile(term.expression(), term.variables(), kinematics)?;
                    finite(program.integrate(&nodes))
                };
                let parallel = terms.len() > 1
                    && terms.iter().any(|term| {
                        quadrature_order.saturating_pow(term.variables().len() as u32) > 4096
                    });
                let values: Vec<_> = if parallel {
                    terms.par_iter().map(integrate).collect()
                } else {
                    terms.iter().map(integrate).collect()
                };
                let mut sum = CompensatedSum::default();
                for value in values {
                    sum.add(value?);
                }
                Ok((order, finite(sum.value)?))
            })
            .collect()
    }

    fn validate_kinematics(&self, kinematics: &BTreeMap<Symbol, f64>) -> Result<(), SectorError> {
        let mut compiler = Compiler::new(&[], kinematics);
        for (coefficient, constant) in self.euclidean_coefficients() {
            let index = compiler.compile(coefficient)?;
            let value = compiler
                .constant(index)
                .expect("no chart axes in coefficients");
            if value < 0.0 || (*constant && value == 0.0) {
                return Err(SectorError::NonEuclidean);
            }
        }
        Ok(())
    }
}

struct Program {
    ops: Vec<Op>,
    dimension: usize,
    result: usize,
}

impl Program {
    fn compile(
        expression: &Expr,
        axes: &[Symbol],
        kinematics: &BTreeMap<Symbol, f64>,
    ) -> Result<Self, SectorError> {
        let mut compiler = Compiler::new(axes, kinematics);
        let result = compiler.compile(expression)?;
        Ok(Self {
            ops: compiler.ops,
            dimension: axes.len(),
            result,
        })
    }

    fn integrate(&self, nodes: &[(f64, f64)]) -> f64 {
        let mut cubature = Cubature {
            program: self,
            nodes,
            point: vec![0.0; self.dimension],
            values: vec![0.0; self.ops.len()],
            sum: CompensatedSum::default(),
        };
        cubature.visit(0, 1.0);
        cubature.sum.value
    }
}

struct Cubature<'a> {
    program: &'a Program,
    nodes: &'a [(f64, f64)],
    point: Vec<f64>,
    values: Vec<f64>,
    sum: CompensatedSum,
}

impl Cubature<'_> {
    fn visit(&mut self, axis: usize, weight: f64) {
        if axis == self.point.len() {
            for (i, op) in self.program.ops.iter().enumerate() {
                self.values[i] = op.evaluate(&self.point, &self.values);
            }
            self.sum.add(weight * self.values[self.program.result]);
            return;
        }
        for &(x, w) in self.nodes {
            self.point[axis] = x;
            self.visit(axis + 1, weight * w);
        }
    }
}

#[derive(Default)]
struct CompensatedSum {
    value: f64,
    correction: f64,
}

impl CompensatedSum {
    fn add(&mut self, term: f64) {
        let corrected = term - self.correction;
        let sum = self.value + corrected;
        self.correction = (sum - self.value) - corrected;
        self.value = sum;
    }
}

struct Compiler<'a> {
    axes: &'a [Symbol],
    kinematics: &'a BTreeMap<Symbol, f64>,
    cache: HashMap<Expr, usize>,
    ops: Vec<Op>,
}

impl<'a> Compiler<'a> {
    fn new(axes: &'a [Symbol], kinematics: &'a BTreeMap<Symbol, f64>) -> Self {
        Self {
            axes,
            kinematics,
            cache: HashMap::new(),
            ops: Vec::new(),
        }
    }

    fn compile(&mut self, expression: &Expr) -> Result<usize, SectorError> {
        if let Some(&index) = self.cache.get(expression) {
            return Ok(index);
        }
        let op = match expression.view() {
            ExprView::Rational(r) => Op::Constant(r.to_f64().ok_or(SectorError::NonFinite)?),
            ExprView::Symbol(symbol) => {
                if let Some(index) = self.axes.iter().position(|v| v == symbol) {
                    Op::Input(index)
                } else {
                    Op::Constant(
                        *self
                            .kinematics
                            .get(symbol)
                            .ok_or_else(|| SectorError::MissingKinematics(symbol.clone()))?,
                    )
                }
            }
            ExprView::Add(terms) => self.folding_op(terms, Op::Add)?,
            ExprView::Mul(factors) => self.folding_op(factors, Op::Multiply)?,
            ExprView::Pow { base, exponent } => {
                let base = self.compile(base)?;
                if let Some(exponent) = exponent.to_i32() {
                    self.fold_unary(base, |x| x.powi(exponent), Op::IntegerPower(base, exponent))
                } else {
                    let e = exponent.to_f64().ok_or(SectorError::NonFinite)?;
                    self.fold_unary(base, |x| x.powf(e), Op::RealPower(base, e))
                }
            }
            ExprView::RationalPow { base, exponent } => {
                let base = self.compile(base)?;
                let exponent = exponent.to_f64().ok_or(SectorError::NonFinite)?;
                self.fold_unary(base, |x| x.powf(exponent), Op::RealPower(base, exponent))
            }
            ExprView::Function { function, args } => match (function.name(), args) {
                ("Pi", []) => Op::Constant(PI),
                ("Log", [arg]) => {
                    let arg = self.compile(arg)?;
                    self.fold_unary(arg, f64::ln, Op::Log(arg))
                }
                ("Zeta", [arg]) => {
                    let n = arg
                        .as_rational()
                        .and_then(ToPrimitive::to_i32)
                        .expect("integer zeta order");
                    Op::Constant(zeta(n))
                }
                _ => unreachable!(
                    "sector integrands contain only elementary operations and zeta constants"
                ),
            },
        };
        if let Op::Constant(value) = op {
            finite(value)?;
        }
        let index = self.ops.len();
        self.ops.push(op);
        self.cache.insert(expression.clone(), index);
        Ok(index)
    }

    fn folding_op(
        &mut self,
        args: &[Expr],
        op: impl FnOnce(Vec<usize>) -> Op,
    ) -> Result<Op, SectorError> {
        let inputs = args
            .iter()
            .map(|e| self.compile(e))
            .collect::<Result<Vec<_>, _>>()?;
        let constant = inputs.iter().all(|&i| self.constant(i).is_some());
        let op = op(inputs);
        Ok(if constant {
            Op::Constant(op.aggregate(|i| self.constant(i).expect("constant input")))
        } else {
            op
        })
    }

    fn fold_unary(&self, index: usize, f: impl FnOnce(f64) -> f64, op: Op) -> Op {
        self.constant(index).map_or(op, |x| Op::Constant(f(x)))
    }

    fn constant(&self, index: usize) -> Option<f64> {
        match self.ops[index] {
            Op::Constant(value) => Some(value),
            _ => None,
        }
    }
}

enum Op {
    Constant(f64),
    Input(usize),
    Add(Vec<usize>),
    Multiply(Vec<usize>),
    IntegerPower(usize, i32),
    RealPower(usize, f64),
    Log(usize),
}

impl Op {
    fn evaluate(&self, point: &[f64], values: &[f64]) -> f64 {
        match *self {
            Self::Constant(value) => value,
            Self::Input(i) => point[i],
            Self::Add(_) | Self::Multiply(_) => self.aggregate(|i| values[i]),
            Self::IntegerPower(i, p) => values[i].powi(p),
            Self::RealPower(i, p) => values[i].powf(p),
            Self::Log(i) => values[i].ln(),
        }
    }

    fn aggregate(&self, value: impl Fn(usize) -> f64) -> f64 {
        match self {
            Self::Add(inputs) => inputs.iter().copied().map(value).sum(),
            Self::Multiply(inputs) => inputs.iter().copied().map(value).product(),
            _ => unreachable!("aggregate called on non-associative instruction"),
        }
    }
}

fn finite(value: f64) -> Result<f64, SectorError> {
    value
        .is_finite()
        .then_some(value)
        .ok_or(SectorError::NonFinite)
}

fn gauss_legendre(order: usize) -> Result<Vec<(f64, f64)>, SectorError> {
    let mut nodes = vec![(0.0, 0.0); order];
    for i in 0..order.div_ceil(2) {
        let mut x = (PI * (i as f64 + 0.75) / (order as f64 + 0.5)).cos();
        let mut converged = false;
        for _ in 0..32 {
            let (value, derivative) = legendre(order, x);
            let step = value / derivative;
            x -= step;
            if step.abs() <= 4.0 * f64::EPSILON {
                converged = true;
                break;
            }
        }
        if !converged {
            return Err(SectorError::NonFinite);
        }
        let (_, derivative) = legendre(order, x);
        let weight = 1.0 / ((1.0 - x * x) * derivative * derivative);
        let transform = |t: f64| (t.powi(4), 4.0 * weight * t.powi(3));
        nodes[i] = transform((1.0 - x) * 0.5);
        nodes[order - i - 1] = transform((1.0 + x) * 0.5);
    }
    Ok(nodes)
}

fn legendre(order: usize, x: f64) -> (f64, f64) {
    let (mut previous, mut current) = (1.0, x);
    for k in 2..=order {
        let k = k as f64;
        (previous, current) = (
            current,
            ((2.0 * k - 1.0) * x * current - (k - 1.0) * previous) / k,
        );
    }
    (
        current,
        order as f64 * (previous - x * current) / (1.0 - x * x),
    )
}

fn zeta(n: i32) -> f64 {
    // Euler–Maclaurin tail after summing 1 <= k < 32; n lies in 2..=16.
    let x = 32_f64;
    let tail = x.powi(1 - n) / f64::from(n - 1) + 0.5 * x.powi(-n);
    let mut bernoulli = 0.0;
    let mut rising = f64::from(n);
    for (j, c) in [1.0 / 12.0, -1.0 / 720.0, 1.0 / 30_240.0, -1.0 / 1_209_600.0]
        .into_iter()
        .enumerate()
    {
        let p = n + 2 * j as i32 + 1;
        bernoulli += c * rising * x.powi(-p);
        rising *= f64::from(p * (p + 1));
    }
    (1..32).map(|k| f64::from(k).powi(-n)).sum::<f64>() + tail + bernoulli
}
