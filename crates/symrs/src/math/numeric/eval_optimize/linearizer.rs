//! Stable SSA emission and liveness allocation of evaluation scratch slots.

use std::collections::HashMap;

use super::graph::{Node, postorder};
use super::kernel::{
    Fold, Instruction, Kernel, MultiKernel, Operation, Partition, Prelude, Region, Value,
};
use super::{MAX_OPTIMIZED_EVALUATION_INSTRUCTIONS, OptOp, OptimizationError};

const PARALLEL_EXPRESSION_WORK: usize = 32_768;

pub(super) fn ssa(
    nodes: &[Node],
    roots: &[usize],
) -> Result<(Vec<OptOp>, Vec<usize>), OptimizationError> {
    let mut emitter = Ssa {
        instructions: Vec::new(),
        powers: HashMap::new(),
    };
    let mut registers = vec![0; nodes.len()];
    for node in postorder(nodes, roots) {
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
    Ok((
        emitter.instructions,
        roots.iter().map(|&id| registers[id]).collect(),
    ))
}

pub(super) fn compile(instructions: &[OptOp], output: usize) -> Result<Kernel, OptimizationError> {
    Schedule::new(instructions).compile(output)
}

pub(super) fn compile_many(
    instructions: &[OptOp],
    outputs: &[usize],
) -> Result<MultiKernel, OptimizationError> {
    Schedule::new(instructions).compile_many(outputs)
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
    registers: Vec<Register>,
    pending: Vec<usize>,
    available: Vec<usize>,
}

#[derive(Default)]
struct Register {
    pressure: usize,
    uses: usize,
    consumer_xor: usize,
    slot: Option<usize>,
}

impl SlotAllocator {
    fn region(
        &mut self,
        operations: &mut Vec<Operation>,
        value: Value,
        base: usize,
    ) -> (Region, usize) {
        let start = self.instructions.len();
        let slots = self.append(operations, &[], base);
        let output = match value {
            Value::Register(register) => {
                Value::Register(base + self.registers[register].slot.unwrap())
            }
            value => value,
        };
        (Region::new(start, self.instructions.len(), output), slots)
    }

    fn append(&mut self, operations: &mut Vec<Operation>, exports: &[usize], base: usize) -> usize {
        self.measure(operations);
        self.available.clear();
        for (slot, &register) in exports.iter().enumerate() {
            self.registers[register].slot = Some(slot);
        }

        let mut next_slot = exports.len();
        // The prelude may have multiple roots. Within each region, change
        // only evaluation order, never the operands of a binary operation.
        for root in (0..operations.len()).rev() {
            if self.registers[root].pressure == 0 {
                continue;
            }
            self.pending.push(root);
            while let Some(id) = self.pending.pop() {
                if self.registers[id].pressure == 0 || self.defer(id, operations[id]) {
                    continue;
                }
                let operation = operations[id].map_inputs(|input| match input {
                    Value::Register(register) => {
                        let slot = self.consume(register, id, operations, exports.len());
                        Value::Register(base + slot)
                    }
                    value => value,
                });
                let register = &mut self.registers[id];
                let slot = *register.slot.get_or_insert_with(|| {
                    self.available.pop().unwrap_or_else(|| {
                        let slot = next_slot;
                        next_slot += 1;
                        slot
                    })
                });
                register.pressure = 0;
                self.instructions
                    .push(Instruction::new(base + slot, operation));
            }
        }
        operations.clear();
        next_slot - exports.len()
    }

    // Sethi-Ullman numbers on the binary operations, including the implicit
    // partial sums/products. Inputs live in a separate, permanent prefix.
    fn measure(&mut self, operations: &[Operation]) {
        self.registers.clear();
        self.registers.reserve(operations.len());
        for (id, &operation) in operations.iter().enumerate() {
            let inputs = dependencies(operation);
            let [left, right] = inputs.map(|input| {
                let Some(child) = input else { return 0 };
                let register = &mut self.registers[child];
                register.uses += 1;
                register.consumer_xor ^= id;
                register.pressure
            });
            let tie = left == right && inputs[0] != inputs[1];
            self.registers.push(Register {
                pressure: (left.max(right) + usize::from(tie)).max(1),
                ..Register::default()
            });
        }
    }

    fn defer(&mut self, id: usize, operation: Operation) -> bool {
        let [left, right] = dependencies(operation)
            .map(|child| child.filter(|&index| self.registers[index].pressure != 0));
        let priority = |index: usize| {
            let register = &self.registers[index];
            (register.pressure, std::cmp::Reverse(register.uses))
        };
        match (left, right) {
            (None, None) => return false,
            (Some(a), Some(b)) if a != b => {
                let (first, second) = if priority(a) >= priority(b) {
                    (a, b)
                } else {
                    (b, a)
                };
                self.pending.extend([id, second, first]);
            }
            (Some(child), _) | (_, Some(child)) => self.pending.extend([id, child]),
        }
        true
    }

    fn consume(
        &mut self,
        input: usize,
        id: usize,
        operations: &[Operation],
        exports: usize,
    ) -> usize {
        let register = &mut self.registers[input];
        register.uses -= 1;
        register.consumer_xor ^= id;
        let slot = register.slot.expect("allocated operand");
        if register.uses == 0 && slot >= exports {
            self.available.push(slot);
        } else if register.uses == 1 {
            // XOR leaves the sole remaining consumer without a fan-out list.
            // Interleaving ready sibling folds lets both release shared terms.
            let last = register.consumer_xor;
            if last != id
                && dependencies(operations[last])
                    .into_iter()
                    .flatten()
                    .all(|child| self.registers[child].pressure == 0)
            {
                self.pending.push(last);
            }
        }
        slot
    }
}

fn dependencies(operation: Operation) -> [Option<usize>; 2] {
    let mut inputs = [None; 2];
    let mut index = 0;
    operation.map_inputs(|input| {
        if let Value::Register(register) = input {
            inputs[index] = Some(register);
            index += 1;
        }
        input
    });
    inputs
}

struct Schedule<'a> {
    inputs: Vec<usize>,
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
        accumulator: Option<Value>,
        combine: Fold,
    },
}

impl<'a> Schedule<'a> {
    fn compile_many(mut self, outputs: &[usize]) -> Result<MultiKernel, OptimizationError> {
        let base = self.inputs.len();
        let mut output_registers = Vec::with_capacity(outputs.len());
        let mut exports = Vec::new();
        let mut exported = HashMap::new();
        for &id in outputs {
            let register = match self.emit(id)? {
                Value::Input(slot) => {
                    output_registers.push(slot);
                    continue;
                }
                Value::Register(register) => register,
                Value::Literal(value) => {
                    let register = self.operations.len();
                    self.operations.push(Operation::Broadcast(value));
                    self.values[id] = Some(Value::Register(register));
                    register
                }
            };
            // Exported intermediates stay live even after the last internal use.
            let slot = exported.entry(register).or_insert_with(|| {
                exports.push(register);
                base + exports.len() - 1
            });
            output_registers.push(*slot);
        }
        let mut allocator = SlotAllocator::default();
        let scratch = allocator.append(&mut self.operations, &exports, base);
        Ok(MultiKernel::new(
            self.inputs,
            allocator.instructions,
            output_registers,
            exports.len() + scratch,
        ))
    }

    fn compile(mut self, output: usize) -> Result<Kernel, OptimizationError> {
        let variables = self.inputs.len();
        let instructions = self.instructions;
        let mut allocator = SlotAllocator::default();
        let Some(reduction) = parallel_reduction(instructions) else {
            let value = self.emit(output)?;
            let (region, slots) = allocator.region(&mut self.operations, value, variables);
            return Ok(Kernel::linear(
                self.inputs,
                allocator.instructions,
                region,
                slots,
            ));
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
        let prelude_slots = allocator.append(&mut self.operations, &export_registers, variables);
        let prelude = Prelude::new(allocator.instructions.len(), variables, exports.len());
        for (slot, &id) in exports.iter().enumerate() {
            self.values[id] = Some(Value::Input(variables + slot));
        }

        let mut regions = Vec::with_capacity(operands.len());
        let mut region_slots = 0;
        for &operand in operands {
            let value = self.emit(operand)?;
            let (region, slots) =
                allocator.region(&mut self.operations, value, prelude.shared_slots());
            regions.push(region);
            region_slots = region_slots.max(slots);
        }

        let mut scratch_slots = prelude_slots.max(region_slots);
        let epilogue = if output == reduction {
            None
        } else {
            self.values[reduction] = Some(Value::Input(variables + exports.len()));
            let value = self.emit(output)?;
            let (region, slots) =
                allocator.region(&mut self.operations, value, prelude.shared_slots() + 1);
            scratch_slots = scratch_slots.max(slots + 1);
            Some(region)
        };
        let partition = Partition::new(prelude, regions, region_slots, fold, epilogue);
        Ok(Kernel::partitioned(
            self.inputs,
            allocator.instructions,
            partition,
            exports.len() + scratch_slots,
        ))
    }

    fn new(instructions: &'a [OptOp]) -> Self {
        // An explicitly declared variable list may contain unused inputs. Only
        // reserve slots for the dense set referenced by this SSA program.
        let mut inputs = Vec::new();
        let values = instructions
            .iter()
            .map(|op| match op {
                OptOp::Variable(index) => {
                    let slot = inputs.len();
                    inputs.push(*index);
                    Some(Value::Input(slot))
                }
                _ => None,
            })
            .collect();
        Self {
            inputs,
            instructions,
            values,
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
                        } => match *function {
                            super::OptFunction::Atan2 => {
                                Operation::Atan2(get(arguments[0]), get(arguments[1]))
                            }
                            unary => Operation::Unary(unary, get(arguments[0])),
                        },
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
                            let accumulator = match accumulator {
                                Some(left) => self.push(combine.operation(left, value))?,
                                None => {
                                    // Keep the original step budget, but start the fold with
                                    // its first term instead of multiplying by 1 or adding -0.
                                    self.charge_step()?;
                                    value
                                }
                            };
                            self.stack.push(Task::Fold {
                                id,
                                operands: rest,
                                accumulator: Some(accumulator),
                                combine,
                            });
                        } else {
                            self.stack.push(task);
                            self.stack.push(Task::Visit(child));
                        }
                    } else {
                        self.values[id] = accumulator;
                    }
                }
            }
        }
        Ok(self.values[root].expect("visited output"))
    }

    fn visit(&mut self, id: usize) {
        match &self.instructions[id] {
            OptOp::Constant(value) => self.values[id] = Some(Value::Literal(*value)),
            OptOp::Variable(_) => unreachable!("input already bound"),
            OptOp::Add(operands) => self.stack.push(Task::Fold {
                id,
                operands,
                accumulator: None,
                combine: Fold::Add,
            }),
            OptOp::Multiply(operands) => self.stack.push(Task::Fold {
                id,
                operands,
                accumulator: None,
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
        self.charge_step()?;
        let operation = operation.map_inputs(|input| match input {
            Value::Literal(value) => {
                let slot = self.operations.len();
                self.operations.push(Operation::Broadcast(value));
                Value::Register(slot)
            }
            other => other,
        });
        let register = self.operations.len();
        self.operations.push(operation);
        Ok(Value::Register(register))
    }

    fn charge_step(&mut self) -> Result<(), OptimizationError> {
        check_limit(self.emitted, "evaluation step count")?;
        self.emitted += 1;
        Ok(())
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
