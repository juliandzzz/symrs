//! Stable SSA emission and liveness allocation of evaluation scratch slots.

use std::collections::HashMap;

use super::graph::{Node, postorder};
use super::kernel::{Fold, Instruction, Kernel, Operation, Partition, Prelude, Region, Value};
use super::{MAX_OPTIMIZED_EVALUATION_INSTRUCTIONS, OptOp, OptimizationError};

const PARALLEL_EXPRESSION_WORK: usize = 32_768;

pub(super) fn ssa(nodes: &[Node], root: usize) -> Result<(Vec<OptOp>, usize), OptimizationError> {
    let mut emitter = Ssa {
        instructions: Vec::new(),
        powers: HashMap::new(),
    };
    let mut registers = vec![0; nodes.len()];
    for node in postorder(nodes, root) {
        let operands = |children: &[usize]| children.iter().map(|&id| registers[id]).collect();
        let register = match &nodes[node] {
            Node::Power(base, exponent) if *exponent > 0 => {
                emitter.power(registers[*base], *exponent as u32)?
            }
            node => emitter.push(match node {
                Node::Constant(value) => OptOp::Constant(*value),
                Node::Variable(index) => OptOp::Variable(*index),
                Node::Add(children) => OptOp::Add(operands(children)),
                Node::Multiply(children) => OptOp::Multiply(operands(children)),
                Node::Power(base, exponent) => OptOp::Power {
                    base: registers[*base],
                    exponent: *exponent,
                },
                Node::Call(function, arguments) => OptOp::Call {
                    function: *function,
                    arguments: operands(arguments),
                },
            })?,
        };
        registers[node] = register;
    }
    Ok((emitter.instructions, registers[root]))
}

pub(super) fn compile(
    instructions: &[OptOp],
    output: usize,
    variables: usize,
) -> Result<Kernel, OptimizationError> {
    Schedule::new(instructions).compile(output, variables)
}

struct Ssa {
    instructions: Vec<OptOp>,
    powers: HashMap<(usize, u32), usize>,
}

impl Ssa {
    fn push(&mut self, instruction: OptOp) -> Result<usize, OptimizationError> {
        let register = self.instructions.len();
        check_limit(register, "instruction count")?;
        self.instructions.push(instruction);
        Ok(register)
    }

    fn power(&mut self, base: usize, mut exponent: u32) -> Result<usize, OptimizationError> {
        let mut pending = [0; 2 * u32::BITS as usize];
        let mut depth = 0;
        let mut value = loop {
            if exponent == 1 {
                break base;
            }
            if let Some(&known) = self.powers.get(&(base, exponent)) {
                break known;
            }
            pending[depth] = exponent;
            depth += 1;
            exponent = if exponent.is_multiple_of(2) {
                exponent / 2
            } else {
                exponent - 1
            };
        };
        for &exponent in pending[..depth].iter().rev() {
            let factor = if exponent.is_multiple_of(2) {
                value
            } else {
                base
            };
            value = self.push(OptOp::Multiply(vec![value, factor]))?;
            self.powers.insert((base, exponent), value);
        }
        Ok(value)
    }
}

fn parallel_reduction(instructions: &[OptOp]) -> Option<usize> {
    let total_work: usize = instructions.iter().map(|op| operands(op).len()).sum();
    let minimum_work = PARALLEL_EXPRESSION_WORK.max(total_work.div_ceil(2));
    if total_work < minimum_work {
        return None;
    }

    // Charge a shared subtree to its first SSA consumer to avoid counting its
    // work repeatedly through the DAG. Prefer real work outside the heaviest
    // operand: a small wrapper around a huge sum otherwise looks just as large.
    let mut unclaimed = vec![0; instructions.len()];
    let mut best = None;
    let mut best_savings = 0;
    for (id, instruction) in instructions.iter().enumerate() {
        let inputs = operands(instruction);
        let mut work = 0;
        let mut largest = 0;
        for &input in inputs {
            let claimed = std::mem::take(&mut unclaimed[input]);
            work += claimed;
            largest = largest.max(claimed);
        }
        unclaimed[id] = work + inputs.len();
        let savings = work - largest;
        if unclaimed[id] >= minimum_work
            && savings > best_savings
            && matches!(instruction, OptOp::Add(_) | OptOp::Multiply(_))
        {
            best = Some(id);
            best_savings = savings;
        }
    }
    best
}

fn prelude_exports(
    instructions: &[OptOp],
    output: usize,
    reduction: usize,
    roots: &[usize],
) -> Vec<usize> {
    let mut owners = vec![Owner::Unused; instructions.len()];
    owners[reduction] = Owner::Reduction;
    let mut pending = Vec::new();
    for (root, phase) in std::iter::once((output, Owner::Epilogue)).chain(
        roots
            .iter()
            .enumerate()
            .map(|(i, &id)| (id, Owner::Operand(i))),
    ) {
        pending.push(root);
        while let Some(id) = pending.pop() {
            let inputs = operands(&instructions[id]);
            let owner = owners[id];
            if inputs.is_empty()
                || owner == phase
                || matches!(owner, Owner::Reduction | Owner::Prelude)
            {
                continue;
            }
            // Promotion traverses dependencies as well, so each computed node is
            // visited at most once as private and once as shared.
            owners[id] = if owner == Owner::Unused {
                phase
            } else {
                Owner::Prelude
            };
            pending.extend(inputs);
        }
    }

    let mut exports = vec![false; instructions.len()];
    for (op, owner) in instructions.iter().zip(&owners) {
        if matches!(
            owner,
            Owner::Operand(_) | Owner::Reduction | Owner::Epilogue
        ) {
            for &id in operands(op) {
                exports[id] |= owners[id] == Owner::Prelude;
            }
        }
    }
    exports
        .iter()
        .enumerate()
        .filter_map(|(id, &needed)| needed.then_some(id))
        .collect()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Owner {
    Unused,
    Reduction,
    Epilogue,
    Operand(usize),
    Prelude,
}

#[derive(Default)]
struct SlotAllocator {
    instructions: Vec<Instruction>,
    last_use: Vec<usize>,
    slots: Vec<Option<usize>>,
    available: Vec<usize>,
}

impl SlotAllocator {
    fn region(&mut self, operations: &mut Vec<Operation>, value: Value) -> (Region, usize) {
        let start = self.instructions.len();
        let slots = self.append(operations, &[]);
        let output = match value {
            Value::Register(register) => Value::Register(self.slots[register].unwrap()),
            value => value,
        };
        (Region::new(start, self.instructions.len(), output), slots)
    }

    fn append(&mut self, operations: &mut Vec<Operation>, exports: &[usize]) -> usize {
        self.last_use.clear();
        self.last_use.resize(operations.len(), usize::MAX);
        self.slots.clear();
        self.slots.resize(operations.len(), None);
        self.available.clear();
        for (slot, &register) in exports.iter().enumerate() {
            self.slots[register] = Some(slot);
        }
        for (position, operation) in operations.iter().enumerate() {
            operation.map_inputs(|input| {
                if let Value::Register(register) = input {
                    self.last_use[register] = position;
                }
                input
            });
        }

        let mut next_slot = exports.len();
        for (position, operation) in operations.drain(..).enumerate() {
            let operation = operation.map_inputs(|input| {
                let Value::Register(register) = input else {
                    return input;
                };
                let slot = self.slots[register].expect("allocated operand");
                if slot >= exports.len() && self.last_use[register] == position {
                    self.available.push(slot);
                    // A binary operation may reference the same register twice.
                    self.last_use[register] = usize::MAX;
                }
                Value::Register(slot)
            });
            let slot = self.slots[position].unwrap_or_else(|| {
                self.available.pop().unwrap_or_else(|| {
                    let slot = next_slot;
                    next_slot += 1;
                    slot
                })
            });
            self.slots[position] = Some(slot);
            self.instructions.push(Instruction::new(slot, operation));
        }
        next_slot - exports.len()
    }
}

struct Schedule<'a> {
    instructions: &'a [OptOp],
    values: Vec<Option<Value>>,
    operations: Vec<Operation>,
    stack: Vec<Task<'a>>,
    emitted: usize,
}

enum Task<'a> {
    Visit(usize),
    Apply(usize),
    Fold {
        id: usize,
        operands: &'a [usize],
        accumulator: Value,
        combine: Fold,
    },
}

impl<'a> Schedule<'a> {
    fn compile(mut self, output: usize, variables: usize) -> Result<Kernel, OptimizationError> {
        let instructions = self.instructions;
        let mut allocator = SlotAllocator::default();
        let Some(reduction) = parallel_reduction(instructions) else {
            let value = self.emit(output)?;
            let (region, slots) = allocator.region(&mut self.operations, value);
            return Ok(Kernel::linear(allocator.instructions, region, slots));
        };

        let (fold, operands) = match &instructions[reduction] {
            OptOp::Add(operands) => (Fold::Add, operands),
            OptOp::Multiply(operands) => (Fold::Multiply, operands),
            _ => unreachable!("partitioned reductions are sums or products"),
        };
        let exports = prelude_exports(instructions, output, reduction, operands);
        let mut export_registers = Vec::with_capacity(exports.len());
        for &id in &exports {
            let Value::Register(register) = self.emit(id)? else {
                unreachable!("only computed values are exported by the prelude");
            };
            export_registers.push(register);
        }
        let prelude_slots = allocator.append(&mut self.operations, &export_registers);
        let prelude = Prelude::new(allocator.instructions.len(), variables, exports.len());
        for (slot, &id) in exports.iter().enumerate() {
            self.values[id] = Some(Value::Input(variables + slot));
        }

        let mut regions = Vec::with_capacity(operands.len());
        let mut region_slots = 0;
        for &operand in operands {
            let value = self.emit(operand)?;
            let (region, slots) = allocator.region(&mut self.operations, value);
            regions.push(region);
            region_slots = region_slots.max(slots);
        }

        let mut scratch_slots = prelude_slots.max(region_slots);
        let epilogue = if output == reduction {
            None
        } else {
            self.values[reduction] = Some(Value::Input(variables + exports.len()));
            let value = self.emit(output)?;
            let (region, slots) = allocator.region(&mut self.operations, value);
            scratch_slots = scratch_slots.max(slots);
            Some(region)
        };
        let partition = Partition::new(prelude, regions, region_slots, fold, epilogue);
        Ok(Kernel::partitioned(
            allocator.instructions,
            partition,
            exports.len() + scratch_slots,
        ))
    }
    fn new(instructions: &'a [OptOp]) -> Self {
        Self {
            instructions,
            values: vec![None; instructions.len()],
            operations: Vec::new(),
            stack: Vec::new(),
            emitted: 0,
        }
    }

    fn emit(&mut self, root: usize) -> Result<Value, OptimizationError> {
        self.stack.push(Task::Visit(root));
        while let Some(task) = self.stack.pop() {
            match task {
                Task::Visit(id) if self.values[id].is_some() => {}
                Task::Visit(id) => self.visit(id),
                Task::Apply(id) => {
                    let get = |id: usize| self.values[id].expect("visited operand");
                    let operation = match &self.instructions[id] {
                        OptOp::Power { base, exponent } => Operation::Power(get(*base), *exponent),
                        OptOp::Call {
                            function,
                            arguments,
                        } => Operation::Call(
                            *function,
                            get(arguments[0]),
                            arguments.get(1).map_or(Value::Literal(0.0), |&id| get(id)),
                        ),
                        _ => unreachable!("only powers and calls apply as a single operation"),
                    };
                    self.values[id] = Some(self.push(operation)?);
                }
                Task::Fold {
                    id,
                    operands,
                    accumulator,
                    combine,
                } => {
                    if let Some((&child, rest)) = operands.split_first() {
                        if let Some(value) = self.values[child] {
                            let accumulator = self.push(combine.operation(accumulator, value))?;
                            self.stack.push(Task::Fold {
                                id,
                                operands: rest,
                                accumulator,
                                combine,
                            });
                        } else {
                            self.stack.push(task);
                            self.stack.push(Task::Visit(child));
                        }
                    } else {
                        self.values[id] = Some(accumulator);
                    }
                }
            }
        }
        Ok(self.values[root].expect("visited output"))
    }

    fn visit(&mut self, id: usize) {
        match &self.instructions[id] {
            OptOp::Constant(value) => self.values[id] = Some(Value::Literal(*value)),
            OptOp::Variable(index) => self.values[id] = Some(Value::Input(*index)),
            OptOp::Add(operands) => self.stack.push(Task::Fold {
                id,
                operands,
                accumulator: Value::Literal(Fold::Add.identity()),
                combine: Fold::Add,
            }),
            OptOp::Multiply(operands) => self.stack.push(Task::Fold {
                id,
                operands,
                accumulator: Value::Literal(Fold::Multiply.identity()),
                combine: Fold::Multiply,
            }),
            instruction => {
                self.stack.push(Task::Apply(id));
                self.stack.extend(
                    operands(instruction)
                        .iter()
                        .rev()
                        .map(|&id| Task::Visit(id)),
                );
            }
        }
    }

    fn push(&mut self, operation: Operation) -> Result<Value, OptimizationError> {
        let register = self.operations.len();
        check_limit(self.emitted, "evaluation step count")?;
        self.emitted += 1;
        self.operations.push(operation);
        Ok(Value::Register(register))
    }
}

fn operands(op: &OptOp) -> &[usize] {
    match op {
        OptOp::Constant(_) | OptOp::Variable(_) => &[],
        OptOp::Add(operands)
        | OptOp::Multiply(operands)
        | OptOp::Call {
            arguments: operands,
            ..
        } => operands,
        OptOp::Power { base, .. } => std::slice::from_ref(base),
    }
}

fn check_limit(index: usize, resource: &'static str) -> Result<(), OptimizationError> {
    if index < MAX_OPTIMIZED_EVALUATION_INSTRUCTIONS {
        Ok(())
    } else {
        Err(OptimizationError::ResourceLimit {
            resource,
            limit: MAX_OPTIMIZED_EVALUATION_INSTRUCTIONS,
        })
    }
}
