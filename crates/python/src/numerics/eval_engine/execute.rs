//! Binary64 interpretation and ordered batch execution of [`super::ir::Program`].

use std::ops::{Add, Mul};

use num_complex::Complex64;
use rayon::prelude::*;

use super::ir::{Func, Op, Program};
use super::power::{self, PowerBranch};

const MIN_PARALLEL_POINTS: usize = 4096;

/// Precomputed live SSA schedule for branch- and callback-free programs.
pub(crate) struct LinearProgram(Vec<usize>);

impl LinearProgram {
    pub(crate) fn new(program: &Program) -> Option<Self> {
        if program
            .instructions
            .iter()
            .any(|instruction| matches!(instruction.op, Op::If(..) | Op::Call(..) | Op::Custom(..)))
        {
            return None;
        }
        let mut live = vec![false; program.register_count()];
        for &output in &program.outputs {
            live[output as usize] = true;
        }
        for (index, instruction) in program.instructions.iter().enumerate().rev() {
            if live[program.input_count + index] {
                for operand in instruction.op.operands() {
                    live[operand as usize] = true;
                }
            }
        }
        Some(Self(
            (program.input_count..live.len())
                .filter(|&i| live[i])
                .collect(),
        ))
    }

    pub(crate) fn evaluate<T: EvaluationScalar + Send>(
        &self,
        program: &Program,
        count: usize,
        load: impl Fn(usize, &mut [T]) -> Result<(), String> + Sync,
    ) -> Result<Vec<T>, String> {
        let mut outputs = vec![T::from(0.0); count * program.output_count];
        if count == 0 {
            return Ok(outputs);
        }
        let run_chunk = |start, points, chunk: &mut [T]| {
            let mut registers = vec![T::from(0.0); program.register_count()];
            for offset in 0..points {
                load(start + offset, &mut registers[..program.input_count])?;
                for &destination in &self.0 {
                    let op = &program.instructions[destination - program.input_count].op;
                    registers[destination] = scalar_op(
                        op,
                        &program.constants,
                        |i| registers[i as usize],
                        || unreachable!("linear schedule contains a call"),
                    )?;
                }
                for (column, &source) in program.outputs.iter().enumerate() {
                    chunk[offset * program.output_count + column] = registers[source as usize];
                }
            }
            Ok(())
        };

        if count < MIN_PARALLEL_POINTS || program.output_count == 0 {
            run_chunk(0, count, &mut outputs)?;
        } else {
            let chunks = rayon::current_num_threads().min(8);
            let points_per_chunk = count.div_ceil(chunks);
            let error = outputs
                .par_chunks_mut(points_per_chunk * program.output_count)
                .enumerate()
                .filter_map(|(index, chunk)| {
                    run_chunk(
                        index * points_per_chunk,
                        chunk.len() / program.output_count,
                        chunk,
                    )
                    .err()
                })
                .find_first(|_| true);
            if let Some(error) = error {
                return Err(error);
            }
        }
        Ok(outputs)
    }
}

/// Use the same point kernel on both paths; keep results and errors in input order.
pub(crate) fn map_batch<T: Send, E: Send>(
    count: usize,
    evaluate: impl Fn(usize) -> Result<T, E> + Sync,
) -> Result<Vec<T>, E> {
    if count < MIN_PARALLEL_POINTS {
        return (0..count).map(evaluate).collect();
    }
    (0..count)
        .into_par_iter()
        .with_min_len(256)
        .map(&evaluate)
        .collect::<Vec<_>>()
        .into_iter()
        .collect()
}

/// Sink for Python-registered numeric callbacks during interpretation.
pub(crate) trait CustomCalls<T = f64> {
    fn call(&mut self, function: u32, arguments: &[T]) -> Result<T, String>;
}

/// Rejects programs that contain callback instructions.
pub(crate) struct NoCustomCalls;

impl<T> CustomCalls<T> for NoCustomCalls {
    fn call(&mut self, function: u32, _arguments: &[T]) -> Result<T, String> {
        Err(format!(
            "numeric callback {function} cannot be evaluated outside Python"
        ))
    }
}

/// Evaluates one point, returning the program outputs.
pub(crate) fn evaluate<T: EvaluationScalar>(
    program: &Program,
    inputs: &[T],
    calls: &mut dyn CustomCalls<T>,
) -> Result<Vec<T>, String> {
    run(
        program,
        inputs,
        |value| value.is_nonzero(),
        |op, registers| eval_op(op, program, registers, calls),
    )
}

/// Evaluates only registers needed by the outputs, selecting each conditional branch
/// before visiting its dependencies. One register file shares work across outputs.
pub(crate) fn run<T: Clone>(
    program: &Program,
    inputs: &[T],
    truth: impl Fn(&T) -> bool,
    mut compute: impl FnMut(&Op, &[Option<T>]) -> Result<T, String>,
) -> Result<Vec<T>, String> {
    if inputs.len() != program.input_count {
        return Err(input_count_error(program.input_count, inputs.len()));
    }
    let mut registers = vec![None; program.register_count()];
    for (register, value) in registers.iter_mut().zip(inputs) {
        *register = Some(value.clone());
    }
    let mut pending = Vec::new();
    for &output in &program.outputs {
        pending.push((output as usize, false));
        while let Some((register, ready)) = pending.pop() {
            if registers[register].is_some() {
                continue;
            }
            let op = &program.instructions[register - program.input_count].op;
            if let Op::If(condition, yes, no) = op {
                let condition = *condition as usize;
                if let Some(value) = &registers[condition] {
                    let branch = if truth(value) { *yes } else { *no } as usize;
                    if let Some(value) = &registers[branch] {
                        registers[register] = Some(value.clone());
                    } else {
                        pending.extend([(register, false), (branch, false)]);
                    }
                } else {
                    pending.extend([(register, false), (condition, false)]);
                }
            } else if ready {
                registers[register] = Some(compute(op, &registers)?);
            } else {
                pending.push((register, true));
                pending.extend(
                    op.operands()
                        .into_iter()
                        .rev()
                        .map(|operand| (operand as usize, false)),
                );
            }
        }
    }
    Ok(program
        .outputs
        .iter()
        .map(|&output| register(&registers, output).clone())
        .collect())
}

pub(crate) fn input_count_error(expected: usize, actual: usize) -> String {
    format!("evaluator expects {expected} values but received {actual}")
}

pub(crate) fn register<T>(registers: &[Option<T>], index: u32) -> &T {
    registers[index as usize]
        .as_ref()
        .expect("executed operand")
}

fn eval_op<T: EvaluationScalar>(
    op: &Op,
    program: &Program,
    registers: &[Option<T>],
    calls: &mut dyn CustomCalls<T>,
) -> Result<T, String> {
    let read = |index| *register(registers, index);
    scalar_op(op, &program.constants, read, || match op {
        Op::Call(index, arguments) => {
            let sub = &program.sub_evaluators[*index as usize];
            let values = arguments
                .iter()
                .map(|&argument| read(argument))
                .collect::<Vec<_>>();
            evaluate(&sub.program, &values, calls).map(|outputs| outputs[0])
        }
        Op::Custom(index, arguments) => {
            let values = arguments
                .iter()
                .map(|&argument| read(argument))
                .collect::<Vec<_>>();
            calls.call(*index, &values)
        }
        _ => unreachable!("non-call handled by scalar_op"),
    })
}

#[inline]
fn scalar_op<T: EvaluationScalar>(
    op: &Op,
    constants: &[f64],
    read: impl Fn(u32) -> T,
    call: impl FnOnce() -> Result<T, String>,
) -> Result<T, String> {
    let constant = |index: u32| constants[index as usize];
    Ok(match op {
        Op::Constant(index) => T::from(constant(*index)),
        Op::Add(left, right) => read(*left) + read(*right),
        Op::Mul(left, right) => read(*left) * read(*right),
        Op::Pow(base, exponent) => read(*base).integer_power(*exponent),
        Op::PowConst(base, index, branch) => {
            read(*base).power(T::from(constant(*index)), *branch)?
        }
        Op::Power(base, exponent, branch) => read(*base).power(read(*exponent), *branch)?,
        Op::Func(function, argument) => read(*argument).elementary(*function)?,
        Op::If(..) => unreachable!("conditional register handled by the scheduler"),
        Op::Call(..) | Op::Custom(..) => return call(),
        Op::ImaginaryUnit => T::imaginary_unit()?,
    })
}

pub(crate) trait EvaluationScalar:
    Copy + From<f64> + Add<Output = Self> + Mul<Output = Self>
{
    fn is_nonzero(self) -> bool;
    fn integer_power(self, exponent: i32) -> Self;
    fn power(self, exponent: Self, branch: PowerBranch) -> Result<Self, String>;
    fn elementary(self, function: Func) -> Result<Self, String>;
    fn imaginary_unit() -> Result<Self, String>;
}

impl EvaluationScalar for f64 {
    fn is_nonzero(self) -> bool {
        self != 0.0
    }
    fn integer_power(self, exponent: i32) -> Self {
        self.powi(exponent)
    }
    fn power(self, exponent: Self, branch: PowerBranch) -> Result<Self, String> {
        branch
            .binary_real(self, exponent)
            .map_err(|error| error.message())
    }
    fn elementary(self, function: Func) -> Result<Self, String> {
        apply(function, self)
    }
    fn imaginary_unit() -> Result<Self, String> {
        Err("the imaginary unit is not a real number".to_owned())
    }
}

impl EvaluationScalar for Complex64 {
    fn is_nonzero(self) -> bool {
        self.re != 0.0 || self.im != 0.0
    }
    fn integer_power(self, exponent: i32) -> Self {
        self.powi(exponent)
    }
    fn power(self, exponent: Self, _branch: PowerBranch) -> Result<Self, String> {
        power::binary_complex(self, exponent).map_err(|error| error.message())
    }
    fn elementary(self, function: Func) -> Result<Self, String> {
        Ok(match function {
            Func::Sin => self.sin(),
            Func::Cos => self.cos(),
            Func::Tan => self.tan(),
            Func::Exp => self.exp(),
            Func::Log => self.ln(),
            Func::Sqrt => self.sqrt(),
            Func::Sinh => self.sinh(),
            Func::Cosh => self.cosh(),
            Func::Tanh => self.tanh(),
            Func::ArcTan => self.atan(),
            Func::ArcSin => self.asin(),
            Func::ArcCos => self.acos(),
            Func::Abs => self.norm().into(),
            Func::LogAbs => self.norm().ln().into(),
        })
    }
    fn imaginary_unit() -> Result<Self, String> {
        Ok(Self::i())
    }
}

/// Applies an elementary real function.
pub(crate) fn apply(function: Func, value: f64) -> Result<f64, String> {
    Ok(match function {
        Func::Sin => value.sin(),
        Func::Cos => value.cos(),
        Func::Tan => value.tan(),
        Func::Exp => value.exp(),
        Func::Log => value.ln(),
        Func::Sqrt => value.sqrt(),
        Func::Sinh => value.sinh(),
        Func::Cosh => value.cosh(),
        Func::Tanh => value.tanh(),
        Func::ArcTan => value.atan(),
        Func::ArcSin => value.asin(),
        Func::ArcCos => value.acos(),
        Func::Abs => value.abs(),
        Func::LogAbs => value.abs().ln(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numerics::eval_engine::ir::Instr;

    fn program(instructions: Vec<Op>, outputs: Vec<u32>) -> Program {
        Program {
            input_count: 2,
            output_count: outputs.len(),
            constants: Vec::new(),
            exact_constants: Vec::new(),
            instructions: instructions.into_iter().map(|op| Instr { op }).collect(),
            outputs,
            sub_evaluators: Vec::new(),
        }
    }

    #[test]
    fn linear_batch_matches_lazy_point_bits() {
        let program = program(
            vec![
                Op::ImaginaryUnit,
                Op::Mul(0, 1),
                Op::Func(Func::Sin, 0),
                Op::Add(3, 4),
                Op::Pow(0, 3),
            ],
            vec![0, 5, 6, 5],
        );
        let linear = LinearProgram::new(&program).unwrap();
        let count = MIN_PARALLEL_POINTS + 7;
        let inputs = |index: usize| {
            let x = if index == 0 {
                -0.0
            } else {
                (index as f64) / 1234.0 - 1.7
            };
            [x, 0.125 - x]
        };
        let actual = linear
            .evaluate::<f64>(&program, count, |index, destination| {
                destination.copy_from_slice(&inputs(index));
                Ok(())
            })
            .unwrap();
        let expected = (0..count)
            .flat_map(|index| evaluate(&program, &inputs(index), &mut NoCustomCalls).unwrap());
        assert!(
            actual
                .into_iter()
                .zip(expected)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }

    #[test]
    fn linear_batch_reports_first_row_error() {
        let program = program(vec![], vec![0]);
        let linear = LinearProgram::new(&program).unwrap();
        let result =
            linear.evaluate::<f64>(&program, 2 * MIN_PARALLEL_POINTS, |index, _| match index {
                100 => Err("first".to_owned()),
                MIN_PARALLEL_POINTS => Err("later".to_owned()),
                _ => Ok(()),
            });
        assert_eq!(result.unwrap_err(), "first");
    }
}
