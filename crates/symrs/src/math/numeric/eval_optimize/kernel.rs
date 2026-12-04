//! Binary64 execution of the register-recycled program.

use rayon::prelude::*;

use super::OptFunction;

// Retain a bounded window of operands without changing the order of the fold.
const SUM_WINDOW: usize = 2_048;
const TERM_GRAIN: usize = 32;

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Kernel {
    instructions: Vec<Instruction>,
    execution: Execution,
    slots: usize,
}

#[derive(Clone, Debug, PartialEq)]
enum Execution {
    Linear(Region),
    Partitioned(Box<Partition>),
}

impl Kernel {
    pub(super) fn linear(instructions: Vec<Instruction>, region: Region, slots: usize) -> Self {
        Self {
            instructions,
            execution: Execution::Linear(region),
            slots,
        }
    }

    pub(super) fn partitioned(
        instructions: Vec<Instruction>,
        partition: Partition,
        slots: usize,
    ) -> Self {
        Self {
            instructions,
            execution: Execution::Partitioned(Box::new(partition)),
            slots,
        }
    }

    pub(super) fn scratch_slots(&self) -> usize {
        self.slots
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

    pub(super) fn eval(&self, registers: &mut [[f64; 1]], read: impl Fn(usize) -> f64) -> f64 {
        self.eval_block(registers, |index| [read(index)])[0]
    }

    pub(super) fn eval_point(
        &self,
        registers: &mut [[f64; 1]],
        read: impl Fn(usize) -> f64 + Sync,
    ) -> f64 {
        if let Execution::Partitioned(partition) = &self.execution {
            let threads = rayon::current_num_threads();
            if threads > 1 {
                return partition.eval_parallel(
                    &self.instructions,
                    registers,
                    |i| [read(i)],
                    threads,
                );
            }
        }
        self.eval(registers, read)
    }

    pub(super) fn eval_block<const B: usize>(
        &self,
        registers: &mut [[f64; B]],
        read: impl Fn(usize) -> [f64; B],
    ) -> [f64; B] {
        match &self.execution {
            Execution::Linear(region) => region.eval(&self.instructions, registers, &read),
            Execution::Partitioned(partition) => {
                partition.eval_block(&self.instructions, registers, read)
            }
        }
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

    fn eval_block<const B: usize>(
        &self,
        instructions: &[Instruction],
        registers: &mut [[f64; B]],
        read: impl Fn(usize) -> [f64; B],
    ) -> [f64; B] {
        let (exports, scratch) = self.prelude.run(instructions, registers, &read);
        let read = |index| self.prelude.read(exports, &read, index);
        let mut result = [self.fold.identity(); B];
        for region in &self.regions {
            let operand = region.eval(instructions, scratch, &read);
            result = self.fold.combine(result, operand);
        }
        self.finish(instructions, scratch, &read, result)
    }

    fn eval_parallel(
        &self,
        instructions: &[Instruction],
        registers: &mut [[f64; 1]],
        read: impl Fn(usize) -> [f64; 1] + Sync,
        threads: usize,
    ) -> f64 {
        let (exports, scratch) = self.prelude.run(instructions, registers, &read);
        let read = |index| self.prelude.read(exports, &read, index);
        let mut values = [[0.0]; SUM_WINDOW];
        let mut result = [self.fold.identity()];
        for regions in self.regions.chunks(SUM_WINDOW) {
            let results = &mut values[..regions.len()];
            let grain = (regions.len() / (4 * threads)).clamp(1, TERM_GRAIN);
            regions
                .par_iter()
                .zip(results.par_iter_mut())
                .with_min_len(grain)
                .for_each_init(
                    || vec![[0.0]; self.region_slots],
                    |registers, (region, result)| {
                        *result = region.eval(instructions, registers, &read);
                    },
                );
            for &operand in results.iter() {
                result = self.fold.combine(result, operand);
            }
        }
        self.finish(instructions, scratch, &read, result)[0]
    }

    fn finish<const B: usize>(
        &self,
        instructions: &[Instruction],
        scratch: &mut [[f64; B]],
        read: &impl Fn(usize) -> [f64; B],
        result: [f64; B],
    ) -> [f64; B] {
        match self.epilogue {
            Some(region) => region.eval(instructions, scratch, &|index| {
                if index == self.prelude.input_base + self.prelude.exports {
                    result
                } else {
                    read(index)
                }
            }),
            None => result,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Prelude {
    end: usize,
    input_base: usize,
    exports: usize,
}

impl Prelude {
    pub(super) fn new(end: usize, input_base: usize, exports: usize) -> Self {
        Self {
            end,
            input_base,
            exports,
        }
    }

    fn run<'a, const B: usize>(
        self,
        instructions: &[Instruction],
        registers: &'a mut [[f64; B]],
        read: &impl Fn(usize) -> [f64; B],
    ) -> (&'a [[f64; B]], &'a mut [[f64; B]]) {
        execute(&instructions[..self.end], registers, read);
        let (exports, scratch) = registers.split_at_mut(self.exports);
        (exports, scratch)
    }

    fn read<const B: usize>(
        self,
        exports: &[[f64; B]],
        read: &impl Fn(usize) -> [f64; B],
        index: usize,
    ) -> [f64; B] {
        if index < self.input_base {
            read(index)
        } else {
            exports[index - self.input_base]
        }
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
        read: &impl Fn(usize) -> [f64; B],
    ) -> [f64; B] {
        execute(&instructions[self.start..self.end], registers, read);
        self.output.read(registers, read)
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
            Self::Add => 0.0,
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

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Instruction {
    destination: usize,
    operation: Operation,
}

impl Instruction {
    pub(super) fn new(destination: usize, operation: Operation) -> Self {
        Self {
            destination,
            operation,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Operation {
    Add(Value, Value),
    Multiply(Value, Value),
    Power(Value, i32),
    Call(OptFunction, Value, Value),
}

impl Operation {
    pub(super) fn map_inputs(self, mut map: impl FnMut(Value) -> Value) -> Self {
        match self {
            Self::Add(left, right) => Self::Add(map(left), map(right)),
            Self::Multiply(left, right) => Self::Multiply(map(left), map(right)),
            Self::Power(base, exponent) => Self::Power(map(base), exponent),
            Self::Call(function, first, second) => Self::Call(function, map(first), map(second)),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Value {
    Literal(f64),
    Input(usize),
    Register(usize),
}

impl Value {
    fn read<const B: usize>(
        self,
        registers: &[[f64; B]],
        read: &impl Fn(usize) -> [f64; B],
    ) -> [f64; B] {
        match self {
            Self::Literal(value) => [value; B],
            Self::Input(index) => read(index),
            Self::Register(slot) => registers[slot],
        }
    }
}

fn execute<const B: usize>(
    instructions: &[Instruction],
    registers: &mut [[f64; B]],
    read: &impl Fn(usize) -> [f64; B],
) {
    // Dispatch once per instruction; lanes are independent, never reduced together.
    for instruction in instructions {
        let get = |value: Value| value.read(registers, read);
        let value = match instruction.operation {
            Operation::Add(left, right) => Fold::Add.combine(get(left), get(right)),
            Operation::Multiply(left, right) => Fold::Multiply.combine(get(left), get(right)),
            Operation::Power(base, exponent) => {
                get(base).map(|base| powi_reciprocal_first(base, exponent))
            }
            Operation::Call(function, first, second) => {
                evaluate_call(function, get(first), || get(second))
            }
        };
        registers[instruction.destination] = value;
    }
}

fn powi_reciprocal_first(base: f64, exponent: i32) -> f64 {
    if exponent >= 0 {
        base.powi(exponent)
    } else if exponent == i32::MIN {
        let inv = 1.0 / base;
        inv.powi(i32::MAX) * inv
    } else {
        (1.0 / base).powi(-exponent)
    }
}

fn evaluate_call<const B: usize>(
    function: OptFunction,
    first: [f64; B],
    second: impl FnOnce() -> [f64; B],
) -> [f64; B] {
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
        OptFunction::Atan2 => {
            let second = second();
            std::array::from_fn(|lane| first[lane].atan2(second[lane]))
        }
    }
}
