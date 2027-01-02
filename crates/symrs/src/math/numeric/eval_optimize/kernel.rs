//! Binary64 execution of the register-recycled program.

use rayon::prelude::*;

use super::OptFunction;

// Retain a bounded window of operands without changing the order of the fold.
const SUM_WINDOW: usize = 2_048;

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Kernel {
    instructions: Vec<Instruction>,
    inputs: Vec<usize>,
    execution: Execution,
    slots: usize,
}

#[derive(Clone, Debug, PartialEq)]
enum Execution {
    Linear(Region),
    Partitioned(Box<Partition>),
}

impl Kernel {
    pub(super) fn linear(
        inputs: Vec<usize>,
        instructions: Vec<Instruction>,
        region: Region,
        slots: usize,
    ) -> Self {
        Self {
            inputs,
            instructions,
            execution: Execution::Linear(region),
            slots,
        }
    }

    pub(super) fn partitioned(
        inputs: Vec<usize>,
        instructions: Vec<Instruction>,
        partition: Partition,
        slots: usize,
    ) -> Self {
        Self {
            inputs,
            instructions,
            execution: Execution::Partitioned(Box::new(partition)),
            slots,
        }
    }

    pub(super) fn scratch_slots(&self) -> usize {
        self.slots
    }

    pub(super) fn register_count(&self) -> usize {
        self.inputs.len() + self.slots
    }

    // Count the lowered binary steps, not SSA nodes: one n-ary operation
    // can span many instructions or a fold over independently compiled regions.
    pub(super) fn work_per_point(&self) -> usize {
        let steps = match &self.execution {
            Execution::Linear(_) => self.instructions.len(),
            Execution::Partitioned(partition) => partition.work_per_point(&self.instructions),
        };
        self.inputs.len() + steps
    }

    #[cfg(test)]
    pub(super) fn partition_shape(&self) -> Option<(usize, usize, bool)> {
        match &self.execution {
            Execution::Linear(_) => None,
            Execution::Partitioned(partition) => Some((
                partition.prelude.exports,
                partition.regions.len(),
                partition.epilogue.is_some(),
            )),
        }
    }

    pub(super) fn eval_point(
        &self,
        registers: &mut [[f64; 1]],
        read: impl Fn(usize) -> f64,
    ) -> f64 {
        load(&self.inputs, registers, |index| [read(index)]);
        match &self.execution {
            Execution::Linear(region) => region.eval(&self.instructions, registers)[0],
            Execution::Partitioned(partition) => {
                let threads = rayon::current_num_threads();
                if threads > 1 {
                    partition.eval_parallel(&self.instructions, registers, threads)
                } else {
                    partition.eval_block(&self.instructions, registers)[0]
                }
            }
        }
    }

    pub(super) fn eval_block<const B: usize>(
        &self,
        registers: &mut [[f64; B]],
        read: impl Fn(usize) -> [f64; B],
    ) -> [f64; B] {
        load(&self.inputs, registers, read);
        match &self.execution {
            Execution::Linear(region) => region.eval(&self.instructions, registers),
            Execution::Partitioned(partition) => {
                partition.eval_block(&self.instructions, registers)
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct MultiKernel {
    instructions: Vec<Instruction>,
    inputs: Vec<usize>,
    output_registers: Vec<usize>,
    slots: usize,
}

impl MultiKernel {
    pub(super) fn new(
        inputs: Vec<usize>,
        instructions: Vec<Instruction>,
        output_registers: Vec<usize>,
        slots: usize,
    ) -> Self {
        Self {
            inputs,
            instructions,
            output_registers,
            slots,
        }
    }

    pub(super) fn output_count(&self) -> usize {
        self.output_registers.len()
    }
    pub(super) fn scratch_slots(&self) -> usize {
        self.slots
    }
    pub(super) fn register_count(&self) -> usize {
        self.inputs.len() + self.slots
    }
    pub(super) fn work_per_point(&self) -> usize {
        self.inputs.len() + self.instructions.len() + self.output_count()
    }

    pub(super) fn eval_block<const B: usize>(
        &self,
        registers: &mut [[f64; B]],
        read: impl Fn(usize) -> [f64; B],
        mut emit: impl FnMut(usize, &[f64; B]),
    ) {
        load(&self.inputs, registers, read);
        execute(&self.instructions, registers);
        for (index, &slot) in self.output_registers.iter().enumerate() {
            emit(index, &registers[slot]);
        }
    }
}

fn load<const B: usize>(
    inputs: &[usize],
    registers: &mut [[f64; B]],
    read: impl Fn(usize) -> [f64; B],
) {
    for (slot, &index) in registers.iter_mut().zip(inputs) {
        *slot = read(index);
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Partition {
    prelude: Prelude,
    regions: Vec<Region>,
    region_slots: usize,
    fold: Fold,
    epilogue: Option<Region>,
}

impl Partition {
    pub(super) fn new(
        prelude: Prelude,
        regions: Vec<Region>,
        region_slots: usize,
        fold: Fold,
        epilogue: Option<Region>,
    ) -> Self {
        Self {
            prelude,
            regions,
            region_slots,
            fold,
            epilogue,
        }
    }

    fn work_per_point(&self, instructions: &[Instruction]) -> usize {
        // Even a region that returns an input or a literal incurs a fold step.
        instructions.len() + self.regions.len()
    }

    fn eval_block<const B: usize>(
        &self,
        instructions: &[Instruction],
        registers: &mut [[f64; B]],
    ) -> [f64; B] {
        execute(&instructions[..self.prelude.end], registers);
        let mut result = [self.fold.identity(); B];
        for region in &self.regions {
            result = self
                .fold
                .combine(result, region.eval(instructions, registers));
        }
        self.finish(instructions, registers, result)
    }

    fn eval_parallel(
        &self,
        instructions: &[Instruction],
        registers: &mut [[f64; 1]],
        threads: usize,
    ) -> f64 {
        execute(&instructions[..self.prelude.end], registers);
        let shared = &registers[..self.prelude.shared_slots()];
        // Copy the prefix once per worker, not once per work-stealing task
        // or per reduction window. Large DAGs may export many shared values.
        let workers = threads.min(self.regions.len()).min(SUM_WINDOW);
        let mut local = Vec::with_capacity(shared.len() + self.region_slots);
        local.extend_from_slice(shared);
        local.resize(shared.len() + self.region_slots, [0.0]);
        let mut buffers = vec![local; workers];
        let mut values = [[0.0]; SUM_WINDOW];
        let mut result = [self.fold.identity()];
        for regions in self.regions.chunks(SUM_WINDOW) {
            let results = &mut values[..regions.len()];
            let grain = regions.len().div_ceil(workers);
            regions
                .par_chunks(grain)
                .zip(results.par_chunks_mut(grain))
                .zip(buffers.par_iter_mut())
                .for_each(|((regions, results), local)| {
                    for (region, result) in regions.iter().zip(results) {
                        *result = region.eval(instructions, local);
                    }
                });
            for &operand in results.iter() {
                result = self.fold.combine(result, operand);
            }
        }
        self.finish(instructions, registers, result)[0]
    }

    fn finish<const B: usize>(
        &self,
        instructions: &[Instruction],
        registers: &mut [[f64; B]],
        result: [f64; B],
    ) -> [f64; B] {
        let Some(region) = self.epilogue else {
            return result;
        };
        registers[self.prelude.shared_slots()] = result;
        region.eval(instructions, registers)
    }
}

// Registers start with the live inputs followed by the prelude exports. The
// remaining slots are recycled independently by each region.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Prelude {
    end: usize,
    inputs: usize,
    exports: usize,
}

impl Prelude {
    pub(super) fn new(end: usize, inputs: usize, exports: usize) -> Self {
        Self {
            end,
            inputs,
            exports,
        }
    }

    pub(super) fn shared_slots(self) -> usize {
        self.inputs + self.exports
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Region {
    start: usize,
    end: usize,
    output: Value,
}

impl Region {
    pub(super) fn new(start: usize, end: usize, output: Value) -> Self {
        Self { start, end, output }
    }

    fn eval<const B: usize>(
        self,
        instructions: &[Instruction],
        registers: &mut [[f64; B]],
    ) -> [f64; B] {
        execute(&instructions[self.start..self.end], registers);
        match self.output {
            Value::Literal(value) => [value; B],
            Value::Input(slot) | Value::Register(slot) => registers[slot],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Fold {
    Add,
    Multiply,
}

impl Fold {
    pub(super) fn identity(self) -> f64 {
        match self {
            // Unlike +0, -0 preserves either sign of a first zero operand (atan2 cuts).
            Self::Add => -0.0,
            Self::Multiply => 1.0,
        }
    }

    pub(super) fn operation(self, left: Value, right: Value) -> Operation {
        match self {
            Self::Add => Operation::Add(left, right),
            Self::Multiply => Operation::Multiply(left, right),
        }
    }

    fn combine<const B: usize>(self, left: [f64; B], right: [f64; B]) -> [f64; B] {
        match self {
            Self::Add => std::array::from_fn(|lane| left[lane] + right[lane]),
            Self::Multiply => std::array::from_fn(|lane| left[lane] * right[lane]),
        }
    }
}

// All operand resolution happens during allocation. The SSA and step bounds
// keep physical register indices well within u32, even with broadcast slots.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Instruction {
    Broadcast(u32, f64),
    Add(u32, u32, u32),
    Multiply(u32, u32, u32),
    Power(u32, u32, i32),
    Unary(u32, OptFunction, u32),
    Atan2(u32, u32, u32),
}

const _: () = assert!(size_of::<Instruction>() <= 16);

impl Instruction {
    pub(super) fn new(destination: usize, operation: Operation) -> Self {
        let dst = destination as u32;
        let slot = |value| match value {
            Value::Input(index) | Value::Register(index) => index as u32,
            Value::Literal(_) => unreachable!("literal not materialized"),
        };
        match operation {
            Operation::Broadcast(value) => Self::Broadcast(dst, value),
            Operation::Add(a, b) => Self::Add(dst, slot(a), slot(b)),
            Operation::Multiply(a, b) => Self::Multiply(dst, slot(a), slot(b)),
            Operation::Power(a, exponent) => Self::Power(dst, slot(a), exponent),
            Operation::Unary(function, a) => Self::Unary(dst, function, slot(a)),
            Operation::Atan2(a, b) => Self::Atan2(dst, slot(a), slot(b)),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Operation {
    Broadcast(f64),
    Add(Value, Value),
    Multiply(Value, Value),
    Power(Value, i32),
    Unary(OptFunction, Value),
    Atan2(Value, Value),
}

impl Operation {
    pub(super) fn map_inputs(self, mut map: impl FnMut(Value) -> Value) -> Self {
        match self {
            Self::Broadcast(_) => self,
            Self::Add(left, right) => Self::Add(map(left), map(right)),
            Self::Multiply(left, right) => Self::Multiply(map(left), map(right)),
            Self::Power(base, exponent) => Self::Power(map(base), exponent),
            Self::Unary(function, input) => Self::Unary(function, map(input)),
            Self::Atan2(y, x) => Self::Atan2(map(y), map(x)),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Value {
    Literal(f64),
    Input(usize),
    Register(usize),
}

fn execute<const B: usize>(instructions: &[Instruction], registers: &mut [[f64; B]]) {
    for &instruction in instructions {
        match instruction {
            Instruction::Broadcast(dst, value) => registers[dst as usize] = [value; B],
            Instruction::Add(dst, a, b) => {
                let (x, y) = (registers[a as usize], registers[b as usize]);
                registers[dst as usize] = std::array::from_fn(|i| x[i] + y[i]);
            }
            Instruction::Multiply(dst, a, b) => {
                let (x, y) = (registers[a as usize], registers[b as usize]);
                registers[dst as usize] = std::array::from_fn(|i| x[i] * y[i]);
            }
            Instruction::Power(dst, a, exponent) => {
                registers[dst as usize] = registers[a as usize]
                    .map(|x| super::super::eval::binary64_integer_power(x, exponent));
            }
            Instruction::Unary(dst, function, a) => {
                registers[dst as usize] = evaluate_unary(function, registers[a as usize]);
            }
            Instruction::Atan2(dst, a, b) => {
                let (y, x) = (registers[a as usize], registers[b as usize]);
                registers[dst as usize] = std::array::from_fn(|i| y[i].atan2(x[i]));
            }
        }
    }
}

fn evaluate_unary<const B: usize>(function: OptFunction, first: [f64; B]) -> [f64; B] {
    match function {
        OptFunction::Exp => first.map(f64::exp),
        OptFunction::Log => first.map(f64::ln),
        OptFunction::LogAbs => first.map(|value| value.abs().ln()),
        OptFunction::Sqrt => first.map(f64::sqrt),
        OptFunction::Sin => first.map(f64::sin),
        OptFunction::Cos => first.map(f64::cos),
        OptFunction::Tan => first.map(f64::tan),
        OptFunction::ArcSin => first.map(f64::asin),
        OptFunction::ArcCos => first.map(f64::acos),
        OptFunction::ArcTan => first.map(f64::atan),
        OptFunction::Sinh => first.map(f64::sinh),
        OptFunction::Cosh => first.map(f64::cosh),
        OptFunction::Tanh => first.map(f64::tanh),
        OptFunction::ArcSinh => first.map(f64::asinh),
        OptFunction::ArcCosh => first.map(f64::acosh),
        OptFunction::ArcTanh => first.map(f64::atanh),
        OptFunction::Atan2 => unreachable!("binary call has a dedicated instruction"),
    }
}
