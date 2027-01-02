//! A fixed, affine map of one expression DAG over a flat input buffer.
//!
//! The loop trip count never participates in scalar lowering. The preheader
//! evaluates invariant loads and their dependents once. One scalar body then
//! stores a row of outputs per stage; overlapping input windows need no copies.

mod aegraph;
mod emit;
mod guards;
#[cfg(unix)]
mod native;
#[cfg(all(test, unix))]
mod tests;

use super::{
    batch,
    ir::{Func, LoweringContext},
};
use crate::{Expr, Symbol};
use aegraph::{Instruction, Operation};
use guards::Guard;
#[cfg(unix)]
pub use native::NativeStage;

/// Read `input[offset + stage * stride]`. Zero stride broadcasts a parameter.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct StageInput {
    pub offset: usize,
    pub stride: usize,
}

/// Explicit preheader, scalar loop and row stores. All sizes are in doubles.
#[derive(Clone, Debug)]
pub struct StageProgram {
    stages: usize,
    input_len: usize,
    output_len: usize,
    instructions: Vec<Instruction>,
    preheader: usize,
    stores: Vec<usize>,
    guards: Vec<(Guard, usize)>,
}

impl StageProgram {
    /// Lower one stage to finite real binary64 arithmetic. The compiler contracts
    /// single-use multiply-adds (one rounding) and shares integer power chains.
    /// Source restrictions are checked in binary64, not with interval arithmetic.
    /// Unknown domain predicates and unsupported operations fail compilation.
    pub fn compile(
        variables: &[Symbol],
        outputs: &[Expr],
        inputs: &[StageInput],
        stages: usize,
    ) -> Result<Self, String> {
        if variables.len() != inputs.len() {
            return Err("expected one affine load per stage variable".into());
        }
        let mut input_len = 0;
        if let Some(last) = stages.checked_sub(1) {
            for input in inputs {
                let end = last
                    .checked_mul(input.stride)
                    .and_then(|i| i.checked_add(input.offset))
                    .and_then(|i| i.checked_add(1));
                input_len = input_len.max(buffer_len(end)?);
            }
        }
        let output_len = buffer_len(stages.checked_mul(outputs.len()))?;
        let mut expressions = outputs.to_vec();
        let conditions = guards::append(&mut expressions)?;
        let callbacks = aegraph::INTRINSICS.map(str::to_owned);
        let program = LoweringContext {
            variables,
            functions: &[],
            custom_names: &callbacks,
        }
        .lower(&expressions)?;
        let mut plan = aegraph::extract(&program, inputs)?;
        let guards = conditions
            .into_iter()
            .zip(plan.outputs.drain(outputs.len()..))
            .collect();
        Ok(Self {
            stages,
            input_len,
            output_len,
            instructions: plan.instructions,
            preheader: plan.preheader,
            stores: plan.outputs,
            guards,
        })
    }

    pub fn input_len(&self) -> usize {
        self.input_len
    }
    pub fn output_len(&self) -> usize {
        self.output_len
    }
    /// Scalar definitions, including affine loads, before any loop replication.
    pub fn instruction_count(&self) -> usize {
        self.instructions.len()
    }
    pub fn scratch_len(&self) -> usize {
        self.instructions.len()
    }

    /// Execute with a single stage-sized allocation, independent of the horizon.
    pub fn evaluate(&self, input: &[f64], output: &mut [f64]) -> Result<(), String> {
        self.evaluate_with_scratch(input, output, &mut vec![0.0; self.scratch_len()])
    }

    /// Allocation-free on success. A failure may leave earlier rows written.
    pub fn evaluate_with_scratch(
        &self,
        input: &[f64],
        output: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), String> {
        check_buffers(self.input_len, self.output_len, input, output)?;
        if scratch.len() < self.scratch_len() {
            return Err("insufficient stage scratch space".into());
        }
        if self.stages == 0 || self.stores.is_empty() {
            return Ok(());
        }
        let (prefix, body) = self.instructions.split_at(self.preheader);
        run(prefix, input, scratch, 0)?;
        for (k, row) in output.chunks_exact_mut(self.stores.len()).enumerate() {
            symrs_core::check_cancelled().map_err(|e| e.to_string())?;
            run(body, input, scratch, k)?;
            if self
                .guards
                .iter()
                .any(|&(guard, slot)| !guard.accepts(scratch[slot]))
            {
                return Err(format!("stage {k}: invalid domain"));
            }
            for (dst, &src) in row.iter_mut().zip(&self.stores) {
                *dst = scratch[src];
            }
        }
        Ok(())
    }
}

fn buffer_len(len: Option<usize>) -> Result<usize, String> {
    len.filter(|&n| std::alloc::Layout::array::<f64>(n).is_ok())
        .ok_or_else(|| "stage buffer size overflow".into())
}

fn check_buffers(
    inputs: usize,
    outputs: usize,
    input: &[f64],
    output: &[f64],
) -> Result<(), String> {
    if input.len() < inputs || output.len() != outputs {
        return Err(format!(
            "expected at least {inputs} stage inputs and exactly {outputs} outputs"
        ));
    }
    Ok(())
}

fn run(code: &[Instruction], input: &[f64], r: &mut [f64], k: usize) -> Result<(), String> {
    for &Instruction { dst, op } in code {
        use Operation::*;
        let value = match op {
            Load(i) => input[i.offset + k * i.stride],
            Literal(bits) => f64::from_bits(bits),
            Add(a, b) => r[a] + r[b],
            Mul(a, b) => r[a] * r[b],
            Fma(a, b, c) => r[a].mul_add(r[b], r[c]),
            Recip(a) => r[a].recip(),
            Unary(f, a) => batch::apply(f, [r[a]])[0],
            Min(a, b) => r[a].min(r[b]),
            Max(a, b) => r[a].max(r[b]),
            Atan2(y, x) => r[y].atan2(r[x]),
            CopySign(a, b) => r[a].copysign(r[b]),
            Power(a, b) => r[a].powf(r[b]),
        };
        if !value.is_finite() {
            return Err(format!("stage {k}: nonfinite scalar"));
        }
        r[dst] = value;
    }
    Ok(())
}
