//! Executable BLT. Eliminate scalar affine assignments in dependency order;
//! differentiate through the assignments by sparse forward substitution.
//! Only the tear Schur complement needs a dense Newton factorization.

use std::collections::{BTreeMap, BTreeSet};

use crate::ad::{SparseMatrix, sparse_jacobian};
use symrs::math::linear::{DenseMatrix, numeric::Lu};
use symrs::numerics::eval_engine::stage::{StageInput, StageProgram};
use symrs::{Expr, Symbol, check_cancelled};

use super::blt::{BltBlock, BltDecomposition};
use super::pantelides::{PantelidesError as Error, PantelidesLimits};

#[derive(Clone, Debug)]
pub(super) struct TornSystem {
    slots: Vec<Symbol>,
    dimension: usize,
    blt: BltDecomposition,
    blocks: Vec<Block>,
    verify: StageProgram,
    recovered: Vec<Symbol>,
}

#[derive(Clone, Debug)]
struct Block {
    assignments: Vec<(usize, StageProgram)>,
    tears: Vec<usize>,
    feedback: StageProgram,
    // Rows and columns: tears first, then the causal triangular system.
    partials: Vec<Vec<(usize, usize)>>,
}

type Slots = BTreeMap<Symbol, usize>;

impl TornSystem {
    pub(super) fn compile(
        rows: &[Expr],
        unknowns: &[Symbol],
        aliases: &BTreeMap<Symbol, Expr>,
        seed: &BTreeMap<Symbol, f64>,
        limits: PantelidesLimits,
    ) -> Result<Self, Error> {
        let mut slots = unknowns.to_vec();
        let mut indices: Slots = slots
            .iter()
            .cloned()
            .enumerate()
            .map(|(i, x)| (x, i))
            .collect();
        let outputs = rows
            .iter()
            .chain(aliases.values())
            .cloned()
            .collect::<Vec<_>>();
        for symbol in outputs.iter().flat_map(Expr::free_symbols_iter) {
            indices.entry(symbol.clone()).or_insert_with(|| {
                slots.push(symbol.clone());
                slots.len() - 1
            });
        }
        let jacobian = sparse_jacobian(rows, unknowns)?;
        let blt = decompose(rows, unknowns, &indices, &jacobian, seed, limits)?;
        let blocks = blt
            .blocks()
            .iter()
            .map(|block| Block::compile(block, rows, &indices, &jacobian))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            slots,
            dimension: unknowns.len(),
            blt,
            blocks,
            verify: compile(&outputs, &indices)?,
            recovered: aliases.keys().cloned().collect(),
        })
    }

    pub(super) fn blt(&self) -> &BltDecomposition {
        &self.blt
    }

    pub(super) fn solve(
        &self,
        point: &mut BTreeMap<Symbol, f64>,
        tolerance: f64,
    ) -> Result<(), Error> {
        check_cancelled()?;
        if !tolerance.is_finite() || tolerance <= 0.0 {
            return Err(Error::InvalidTolerance);
        }
        let mut input = Vec::with_capacity(self.slots.len());
        for (i, symbol) in self.slots.iter().enumerate() {
            let value = point
                .get(symbol)
                .copied()
                .or_else(|| (i < self.dimension).then_some(0.0));
            input.push(
                value
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| Error::InvalidValue(symbol.clone()))?,
            );
        }
        let mut scratch = Vec::new();
        for (index, block) in self.blocks.iter().enumerate() {
            check_cancelled()?;
            block.solve(index, &mut input, tolerance, &mut scratch)?;
        }
        let mut result = vec![0.0; self.verify.output_len()];
        self.verify
            .evaluate(&input, &mut result)
            .map_err(Error::Numeric)?;
        let (residuals, aliases) = result.split_at(self.dimension);
        if norm(residuals) > tolerance {
            return Err(Error::Numeric(format!(
                "residual {} exceeds tolerance {tolerance}",
                norm(residuals)
            )));
        }
        point.extend(self.slots.iter().take(self.dimension).cloned().zip(input));
        point.extend(self.recovered.iter().cloned().zip(aliases.iter().copied()));
        Ok(())
    }
}

fn decompose(
    rows: &[Expr],
    unknowns: &[Symbol],
    slots: &Slots,
    jacobian: &SparseMatrix,
    point: &BTreeMap<Symbol, f64>,
    limits: PantelidesLimits,
) -> Result<BltDecomposition, Error> {
    let n = rows.len();
    let sampled = sample(jacobian.values(), point)?;
    // Match only live pivots, but include every possible dependency (even
    // guards and zeros at the seed) when ordering the blocks.
    let live = (0..n).flat_map(|i| {
        let sampled = &sampled;
        entries(jacobian, i).filter_map(move |(j, k)| (sampled[k] != 0.0).then_some((i, j)))
    });
    let matching = limits.incidence_graph(n, n, live)?.try_matching()?;
    if matching.cardinality() != n {
        return Err(Error::SingularChart(0));
    }
    let dependencies = rows.iter().enumerate().flat_map(|(i, row)| {
        row.free_symbols_iter()
            .map(|s| slots[s])
            .filter(move |&j| j < n)
            .map(move |j| (i, j))
    });
    let graph = limits.incidence_graph(n, n, dependencies)?;
    let implicit = |i| {
        let j = matching.variable_for(i).expect("full transversal");
        let derivative = entries(jacobian, i)
            .find(|&(col, _)| col == j)
            .expect("live pivot")
            .1;
        jacobian.values()[derivative].contains_symbol(&unknowns[j])
            || rows[i].domain_conditions().iter().any(|guard| match guard {
                symrs::DomainCondition::NonZero(x) => x.contains_symbol(&unknowns[j]),
                symrs::DomainCondition::Predicate { args, .. } => {
                    args.iter().any(|x| x.contains_symbol(&unknowns[j]))
                }
            })
    };
    Ok(graph.partition(&matching, implicit, check_cancelled)?)
}

impl Block {
    fn compile(
        blt: &BltBlock,
        rows: &[Expr],
        slots: &Slots,
        jacobian: &SparseMatrix,
    ) -> Result<Self, Error> {
        check_cancelled()?;
        let tears = blt
            .tear_residuals()
            .iter()
            .map(|&(_, j)| j)
            .collect::<Vec<_>>();
        let mut assignments = Vec::new();
        for &(i, j) in blt.evaluation_order() {
            let (_, k) = entries(jacobian, i)
                .find(|&(col, _)| col == j)
                .expect("live pivot");
            assignments.push((
                j,
                compile(&[rows[i].clone(), jacobian.values()[k].clone()], slots)?,
            ));
        }
        let mut outputs = blt
            .tear_residuals()
            .iter()
            .map(|&(i, _)| rows[i].clone())
            .collect::<Vec<_>>();
        let mut partials = Vec::new();
        if !tears.is_empty() {
            let pairs = blt.tear_residuals().iter().chain(blt.evaluation_order());
            let local = pairs
                .clone()
                .enumerate()
                .map(|(index, &(_, j))| (j, index))
                .collect::<BTreeMap<_, _>>();
            for &(i, _) in pairs {
                let mut row = Vec::new();
                for (j, k) in entries(jacobian, i) {
                    if let Some(&column) = local.get(&j) {
                        row.push((column, outputs.len()));
                        outputs.push(jacobian.values()[k].clone());
                    }
                }
                partials.push(row);
            }
        }
        Ok(Self {
            assignments,
            tears,
            feedback: compile(&outputs, slots)?,
            partials,
        })
    }

    fn evaluate(
        &self,
        input: &mut [f64],
        out: &mut [f64],
        scratch: &mut Vec<f64>,
    ) -> Result<(), Error> {
        for (column, program) in &self.assignments {
            let mut affine = [0.0; 2];
            input[*column] = 0.0;
            scratch.resize(program.scratch_len(), 0.0);
            program
                .evaluate_with_scratch(input, &mut affine, scratch)
                .map_err(Error::Numeric)?;
            let value = -affine[0] / affine[1];
            if !value.is_finite() {
                return Err(Error::SingularChart(0));
            }
            input[*column] = value;
        }
        scratch.resize(self.feedback.scratch_len(), 0.0);
        self.feedback
            .evaluate_with_scratch(input, out, scratch)
            .map_err(Error::Numeric)
    }

    fn solve(
        &self,
        index: usize,
        input: &mut [f64],
        tolerance: f64,
        scratch: &mut Vec<f64>,
    ) -> Result<(), Error> {
        let m = self.tears.len();
        let mut out = vec![0.0; self.feedback.output_len()];
        self.evaluate(input, &mut out, scratch)?;
        if m == 0 {
            return Ok(());
        }
        loop {
            check_cancelled()?;
            let residual = norm(&out[..m]);
            let mut jacobian = self.schur(&out)?;
            let lu = Lu::factor(jacobian.view_mut()).map_err(numeric)?;
            if residual <= tolerance {
                return Ok(());
            }
            let mut step = out[..m].iter().map(|x| -x).collect::<Vec<_>>();
            lu.solve_in_place(&mut step).map_err(numeric)?;
            let initial = self.tears.iter().map(|&j| input[j]).collect::<Vec<_>>();
            let mut damping = 1.0;
            loop {
                check_cancelled()?;
                let mut changed = false;
                for ((&j, &x), &delta) in self.tears.iter().zip(&initial).zip(&step) {
                    input[j] = delta.mul_add(damping, x);
                    changed |= input[j] != x;
                }
                if !changed {
                    return Err(Error::NoDescent(index));
                }
                if self.evaluate(input, &mut out, scratch).is_ok() && norm(&out[..m]) < residual {
                    break;
                }
                damping *= 0.5;
            }
        }
    }

    fn schur(&self, out: &[f64]) -> Result<DenseMatrix<f64>, Error> {
        let m = self.tears.len();
        let mut tangent = DenseMatrix::from_fn(self.partials.len(), m, |i, j| f64::from(i == j))
            .map_err(numeric)?;
        for (i, row) in self.partials.iter().enumerate().skip(m) {
            check_cancelled()?;
            let mut pivot = 0.0;
            for &(j, k) in row {
                if i == j {
                    pivot = out[k];
                    continue;
                }
                for l in 0..m {
                    tangent[(i, l)] -= out[k] * tangent[(j, l)];
                }
            }
            if pivot == 0.0 {
                return Err(Error::SingularChart(0));
            }
            for l in 0..m {
                tangent[(i, l)] /= pivot;
            }
        }
        let mut jacobian = DenseMatrix::from_fn(m, m, |_, _| 0.0).map_err(numeric)?;
        for (i, row) in self.partials.iter().take(m).enumerate() {
            check_cancelled()?;
            for &(j, k) in row {
                for l in 0..m {
                    jacobian[(i, l)] += out[k] * tangent[(j, l)];
                }
            }
        }
        Ok(jacobian)
    }
}

fn entries(matrix: &SparseMatrix, row: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
    let pattern = matrix.pattern();
    (pattern.row_offsets()[row]..pattern.row_offsets()[row + 1])
        .map(|k| (pattern.column_indices()[k], k))
}

fn numeric(error: impl ToString) -> Error {
    Error::Numeric(error.to_string())
}

fn norm(row: &[f64]) -> f64 {
    row.iter().map(|x| x.abs()).fold(0.0, f64::max)
}

pub(super) fn sample(
    expressions: &[Expr],
    point: &BTreeMap<Symbol, f64>,
) -> Result<Vec<f64>, Error> {
    let mut indices = BTreeMap::new();
    let mut input = Vec::new();
    for x in expressions.iter().flat_map(Expr::free_symbols_iter) {
        if let std::collections::btree_map::Entry::Vacant(slot) = indices.entry(x.clone()) {
            let value = point
                .get(x)
                .filter(|v| v.is_finite())
                .ok_or_else(|| Error::InvalidValue(x.clone()))?;
            slot.insert(input.len());
            input.push(*value);
        }
    }
    let mut output = vec![0.0; expressions.len()];
    compile(expressions, &indices)?
        .evaluate(&input, &mut output)
        .map_err(Error::Numeric)?;
    Ok(output)
}

fn compile(outputs: &[Expr], indices: &Slots) -> Result<StageProgram, Error> {
    let variables = outputs
        .iter()
        .flat_map(Expr::free_symbols_iter)
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    let inputs = variables
        .iter()
        .map(|x| StageInput {
            offset: indices[x],
            stride: 0,
        })
        .collect::<Vec<_>>();
    StageProgram::compile(&variables, outputs, &inputs, 1).map_err(Error::Numeric)
}
