//! Binary64 interpretation and ordered batch execution of [`super::ir::Program`].

use std::ops::{Add, Mul};

use crate::math::numeric::eval::binary64_work_precision;
use crate::math::{HighPrecisionComplex, HighPrecisionReal};
use num_complex::Complex64;
use rayon::prelude::*;

pub use super::batch::PackedBatch;
use super::batch::{self, PackedProgram};
use super::ir::{Func, Op, Program};
use super::power::{self, PowerBranch};

const MIN_PARALLEL_POINTS: usize = 4096;

/// An immutable program paired with its own live register schedule and optional JIT.
pub struct Evaluator {
    program: Program,
    linear: Option<LinearProgram>,
    callbacks: bool,
}

impl Evaluator {
    pub fn new(program: Program) -> Self {
        let linear = LinearProgram::new(&program);
        let callbacks = linear.is_none() && program.uses_callbacks();
        Self {
            program,
            linear,
            callbacks,
        }
    }

    /// Rebuilds the schedule without source guards, enabling packed batches for
    /// supported straight-line programs. The caller must ensure valid inputs.
    #[must_use]
    pub fn without_domain_checks(&self) -> Self {
        Self::new(self.program.without_conditions())
    }

    pub fn program(&self) -> &Program {
        &self.program
    }

    /// Executes contiguous rows encoded in native-endian binary64 or complex128.
    pub fn packed(&self, complex: bool, count: usize) -> Option<PackedBatch<'_>> {
        self.linear.as_ref()?.packed(complex, count)
    }

    /// Load contiguous rows directly into registers on a linear schedule.
    pub fn evaluate_with<T: EvaluationScalar + Send + Sync>(
        &self,
        count: usize,
        load: impl Fn(usize, &mut [T]) -> Result<(), String> + Sync,
        calls: &mut dyn CustomCalls<T>,
    ) -> Result<Vec<T>, String> {
        if let Some(linear) = &self.linear {
            return linear.evaluate(&self.program, count, load);
        }
        self.evaluate_non_linear(
            count,
            |index, calls| {
                let mut row = vec![T::from(0.0); self.program.input_count];
                load(index, &mut row)?;
                evaluate(&self.program, &row, calls)
            },
            calls,
        )
    }

    /// Rows with callbacks execute serially in input order. Pure rows can run in parallel.
    pub fn evaluate_rows<'a, T: EvaluationScalar + Send + Sync + 'a>(
        &self,
        count: usize,
        row_at: impl Fn(usize) -> &'a [T] + Sync,
        calls: &mut dyn CustomCalls<T>,
    ) -> Result<Vec<T>, String> {
        if let Some(linear) = &self.linear {
            return linear.evaluate(&self.program, count, |index, inputs| {
                let row = row_at(index);
                if row.len() != inputs.len() {
                    return Err(input_count_error(inputs.len(), row.len()));
                }
                inputs.copy_from_slice(row);
                Ok(())
            });
        }
        self.evaluate_non_linear(
            count,
            |index, calls| evaluate(&self.program, row_at(index), calls),
            calls,
        )
    }

    fn evaluate_non_linear<T: EvaluationScalar + Send>(
        &self,
        count: usize,
        point: impl Fn(usize, &mut dyn CustomCalls<T>) -> Result<Vec<T>, String> + Sync,
        calls: &mut dyn CustomCalls<T>,
    ) -> Result<Vec<T>, String> {
        let rows = if self.callbacks {
            (0..count)
                .map(|index| point(index, calls))
                .collect::<Result<Vec<_>, _>>()?
        } else {
            map_batch(count, |index| point(index, &mut NoCustomCalls))?
        };
        Ok(rows.into_iter().flatten().collect())
    }
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for f64 {}
    impl Sealed for num_complex::Complex64 {}
}

/// Precomputed live SSA schedule for branch- and callback-free programs.
pub(super) struct LinearProgram {
    live: Vec<usize>,
    packed: Option<PackedProgram>,
}

impl LinearProgram {
    pub(super) fn new(program: &Program) -> Option<Self> {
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
        let live: Vec<_> = (program.input_count..live.len())
            .filter(|&i| live[i])
            .collect();
        Some(Self {
            packed: PackedProgram::compile(program, &live),
            live,
        })
    }

    pub(super) fn packed(&self, complex: bool, count: usize) -> Option<PackedBatch<'_>> {
        self.packed.as_ref()?.bind(complex, count)
    }

    pub(super) fn evaluate<T: EvaluationScalar + Send>(
        &self,
        program: &Program,
        count: usize,
        load: impl Fn(usize, &mut [T]) -> Result<(), String> + Sync,
    ) -> Result<Vec<T>, String> {
        let length = count
            .checked_mul(program.output_count)
            .ok_or("evaluator output is too large")?;
        let mut outputs = Vec::new();
        outputs
            .try_reserve_exact(length)
            .map_err(|e| e.to_string())?;
        outputs.resize(length, T::from(0.0));
        if count == 0 {
            return Ok(outputs);
        }
        let run_chunk = |start, points, chunk: &mut [T]| {
            let mut registers = vec![T::from(0.0); program.register_count()];
            for offset in 0..points {
                symrs_core::check_cancelled().map_err(|e| e.to_string())?;
                load(start + offset, &mut registers[..program.input_count])?;
                program.check_domain(|index| registers[index].exact_value())?;
                for &destination in &self.live {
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

        if count < batch::parallel_min_points(self.live.len()) || program.output_count == 0 {
            run_chunk(0, count, &mut outputs)?;
        } else {
            let active = symrs_core::ActiveCancellation::snapshot();
            let chunks = rayon::current_num_threads().min(8);
            let points_per_chunk = count.div_ceil(chunks);
            let error = outputs
                .par_chunks_mut(points_per_chunk * program.output_count)
                .enumerate()
                .filter_map(|(index, chunk)| {
                    active
                        .enter(|| {
                            run_chunk(
                                index * points_per_chunk,
                                chunk.len() / program.output_count,
                                chunk,
                            )
                        })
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
pub(super) fn map_batch<T: Send, E: Send>(
    count: usize,
    evaluate: impl Fn(usize) -> Result<T, E> + Sync,
) -> Result<Vec<T>, E> {
    if count < MIN_PARALLEL_POINTS {
        return (0..count).map(evaluate).collect();
    }
    let active = symrs_core::ActiveCancellation::snapshot();
    (0..count)
        .into_par_iter()
        .with_min_len(256)
        .map(|index| active.enter(|| evaluate(index)))
        .collect::<Vec<_>>()
        .into_iter()
        .collect()
}

/// Sink for user-registered numeric callbacks during interpretation.
pub trait CustomCalls<T = f64> {
    fn call(&mut self, function: u32, arguments: &[T]) -> Result<T, String>;
}

/// Rejects programs that contain callback instructions.
pub struct NoCustomCalls;

impl<T> CustomCalls<T> for NoCustomCalls {
    fn call(&mut self, function: u32, _arguments: &[T]) -> Result<T, String> {
        Err(format!(
            "numeric callback {function} cannot be evaluated outside Python"
        ))
    }
}

/// Evaluates one point, returning the program outputs.
pub fn evaluate<T: EvaluationScalar>(
    program: &Program,
    inputs: &[T],
    calls: &mut dyn CustomCalls<T>,
) -> Result<Vec<T>, String> {
    if inputs.len() != program.input_count {
        return Err(input_count_error(program.input_count, inputs.len()));
    }
    program.check_domain(|index| inputs[index].exact_value())?;
    run(
        program,
        inputs,
        |value| value.is_nonzero(),
        |op, registers| eval_op(op, program, registers, calls),
    )
}

/// Evaluates only registers needed by the outputs, selecting each conditional branch
/// before visiting its dependencies. One register file shares work across outputs.
pub(super) fn run<T: Clone>(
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
        symrs_core::check_cancelled().map_err(|e| e.to_string())?;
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
                pending.extend(op.operands().rev().map(|operand| (operand as usize, false)));
            }
        }
    }
    Ok(program
        .outputs
        .iter()
        .map(|&output| register(&registers, output).clone())
        .collect())
}

pub fn input_count_error(expected: usize, actual: usize) -> String {
    format!("evaluator expects {expected} values but received {actual}")
}

pub(super) fn register<T>(registers: &[Option<T>], index: u32) -> &T {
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
        Op::Min(a, b) => T::from(batch::minimum(
            read(*a).real_value()?,
            read(*b).real_value()?,
        )),
        Op::Max(a, b) => T::from(batch::maximum(
            read(*a).real_value()?,
            read(*b).real_value()?,
        )),
        Op::Pow(base, exponent) => read(*base).integer_power(*exponent),
        Op::PowConst(base, index, branch) => {
            read(*base).power(T::from(constant(*index)), *branch)?
        }
        Op::Power(base, exponent, branch) => read(*base).power(read(*exponent), *branch)?,
        Op::Func(function, argument) => read(*argument).elementary(*function)?,
        Op::RealFunc(function, argument) => {
            T::from(function.evaluate(read(*argument).real_value()?)?)
        }
        Op::If(..) => unreachable!("conditional register handled by the scheduler"),
        Op::Call(..) | Op::Custom(..) => return call(),
        Op::ImaginaryUnit => T::imaginary_unit()?,
    })
}

pub trait EvaluationScalar:
    sealed::Sealed + Copy + From<f64> + Add<Output = Self> + Mul<Output = Self>
{
    fn is_nonzero(self) -> bool;
    fn integer_power(self, exponent: i32) -> Self;
    fn power(self, exponent: Self, branch: PowerBranch) -> Result<Self, String>;
    fn elementary(self, function: Func) -> Result<Self, String>;
    fn real_value(self) -> Result<f64, String>;
    fn exact_value(self) -> Result<HighPrecisionComplex, String>;
    fn imaginary_unit() -> Result<Self, String>;
}

impl EvaluationScalar for f64 {
    fn real_value(self) -> Result<f64, String> {
        Ok(self)
    }
    fn exact_value(self) -> Result<HighPrecisionComplex, String> {
        Complex64::from(self).exact_value()
    }
    fn is_nonzero(self) -> bool {
        self != 0.0
    }
    fn integer_power(self, exponent: i32) -> Self {
        crate::math::numeric::eval::binary64_integer_power(self, exponent)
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
    fn exact_value(self) -> Result<HighPrecisionComplex, String> {
        let precision = binary64_work_precision();
        let real =
            HighPrecisionReal::from_f64(self.re, precision).map_err(|error| error.to_string())?;
        let imaginary =
            HighPrecisionReal::from_f64(self.im, precision).map_err(|error| error.to_string())?;
        HighPrecisionComplex::new(real, imaginary).map_err(|error| error.to_string())
    }
    fn real_value(self) -> Result<f64, String> {
        if self.im == 0.0 {
            Ok(self.re)
        } else {
            Err("special function requires a real-valued argument".to_owned())
        }
    }
    fn is_nonzero(self) -> bool {
        self.re != 0.0 || self.im != 0.0
    }
    fn integer_power(self, exponent: i32) -> Self {
        batch::complex_power(self, exponent)
    }
    fn power(self, exponent: Self, _branch: PowerBranch) -> Result<Self, String> {
        power::binary_complex(self, exponent).map_err(|error| error.message())
    }
    fn elementary(self, function: Func) -> Result<Self, String> {
        Ok(batch::apply_complex(function, self))
    }
    fn imaginary_unit() -> Result<Self, String> {
        Ok(Self::i())
    }
}

/// Applies an elementary real function.
pub(super) fn apply(function: Func, value: f64) -> Result<f64, String> {
    Ok(batch::apply(function, [value])[0])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::numeric::eval_engine::ir::Instr;

    fn program(instructions: Vec<Op>, outputs: Vec<u32>) -> Program {
        Program {
            input_count: 2,
            inputs: super::super::ir::InputSlots::new(
                &[crate::Symbol::new("x"), crate::Symbol::new("y")],
                "input variable",
            )
            .unwrap(),
            conditions: Vec::new(),
            output_count: outputs.len(),
            constants: Vec::new(),
            exact_constants: Vec::new(),
            instructions: instructions.into_iter().map(|op| Instr { op }).collect(),
            outputs,
            sub_evaluators: Vec::new(),
        }
    }

    #[test]
    fn rejects_duplicate_inputs_before_guard_or_horner_lowering() {
        use crate::math::numeric::eval_engine::ir::LoweringContext;
        use crate::{Expr, Symbol};
        let x = Expr::symbol("x");
        let quotient = Expr::mul([x.clone(), Expr::pow(x.clone(), -1).unwrap()]);
        let polynomial = Expr::add([
            Expr::integer(1),
            x.clone(),
            Expr::pow(x.clone(), 2).unwrap(),
            Expr::pow(x.clone(), 3).unwrap(),
        ]);
        let variables = [Symbol::new("x"), Symbol::new("x")];
        let context = LoweringContext {
            variables: &variables,
            functions: &[],
            custom_names: &[],
        };
        for expression in [x, quotient, polynomial] {
            assert!(
                context
                    .lower(&[expression])
                    .unwrap_err()
                    .contains("duplicate input variable")
            );
        }
    }

    #[test]
    fn rejects_duplicate_function_formals_even_when_unused() {
        use crate::math::numeric::eval_engine::ir::{FunctionDef, Inlining, LoweringContext};
        use crate::{Expr, Symbol};
        for inlining in [Inlining::Always, Inlining::Never] {
            let functions = [FunctionDef {
                name: "f".to_owned(),
                params: vec![Symbol::new("u"), Symbol::new("u")],
                body: Expr::symbol("u"),
                inlining,
                tags: vec![],
            }];
            let context = LoweringContext {
                variables: &[],
                functions: &functions,
                custom_names: &[],
            };
            let error = context.lower(&[Expr::integer(1)]).unwrap_err();
            assert!(
                error.contains("duplicate parameter") && error.contains("f"),
                "{error}"
            );
        }
    }

    #[test]
    fn permuted_inputs_bind_guards_polynomials_and_function_calls_to_the_same_slot() {
        use crate::math::numeric::eval_engine::ir::{FunctionDef, Inlining, LoweringContext};
        use crate::{Expr, Symbol};
        let variables = [Symbol::new("y"), Symbol::new("x")];
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let polynomial = Expr::add([
            Expr::integer(1),
            x.clone(),
            Expr::pow(x.clone(), 2).unwrap(),
            Expr::pow(x.clone(), 3).unwrap(),
        ]);
        let quotient = Expr::mul([x.clone(), Expr::pow(x.clone(), -1).unwrap()]);
        for inlining in [Inlining::Always, Inlining::Never] {
            let functions = [FunctionDef {
                name: "f".to_owned(),
                params: vec![Symbol::new("x"), Symbol::new("y")],
                body: Expr::add([x.clone(), Expr::mul([Expr::integer(2), y.clone()])]),
                inlining,
                tags: vec![],
            }];
            let program = LoweringContext {
                variables: &variables,
                functions: &functions,
                custom_names: &[],
            }
            .lower(&[
                x.clone(),
                polynomial.clone(),
                quotient.clone(),
                Expr::apply("f", [x.clone(), y.clone()]),
            ])
            .unwrap();
            assert_eq!(
                evaluate(&program, &[5.0, 2.0], &mut NoCustomCalls).unwrap(),
                [2.0, 15.0, 1.0, 12.0]
            );
            assert!(evaluate(&program, &[5.0, 0.0], &mut NoCustomCalls).is_err());
        }
    }

    #[test]
    fn extrema_compare_real_values_without_arithmetic_or_nan_elision() {
        use crate::math::numeric::eval_engine::ir::LoweringContext;
        use crate::{Expr, Symbol};
        let variables = [Symbol::new("x"), Symbol::new("y")];
        let program = LoweringContext {
            variables: &variables,
            functions: &[],
            custom_names: &[],
        }
        .lower(
            &["Min", "Max"].map(|head| Expr::apply(head, [Expr::symbol("x"), Expr::symbol("y")])),
        )
        .unwrap();
        let evaluator = Evaluator::new(program);
        let rows = [
            [1e20_f64, 1.0],
            [1e308, 1e308],
            [f64::NAN, 1.0],
            [1.0, f64::NAN],
        ];
        let batch = evaluator
            .evaluate_rows(rows.len(), |i| &rows[i], &mut NoCustomCalls)
            .unwrap();
        let inputs = rows
            .as_flattened()
            .iter()
            .flat_map(|x| x.to_ne_bytes())
            .collect::<Vec<_>>();
        let mut packed = vec![0; inputs.len()];
        evaluator
            .packed(false, rows.len())
            .unwrap()
            .run(&inputs, &mut packed)
            .unwrap();
        let lanes = packed
            .as_chunks::<8>()
            .0
            .iter()
            .copied()
            .map(f64::from_ne_bytes)
            .collect::<Vec<_>>();
        let scalar = rows
            .iter()
            .flat_map(|row| evaluate(evaluator.program(), row, &mut NoCustomCalls).unwrap())
            .collect::<Vec<_>>();
        for result in [scalar, batch, lanes] {
            assert_eq!(result[..4], [1.0, 1e20, 1e308, 1e308]);
            assert!(result[4..].iter().all(|v| v.is_nan()));
        }
        let nonreal = [Complex64::new(1.0, 2.0), Complex64::from(1.0)];
        assert!(evaluate(evaluator.program(), &nonreal, &mut NoCustomCalls).is_err());
        assert!(
            evaluator
                .evaluate_rows(1, |_| &nonreal, &mut NoCustomCalls)
                .is_err()
        );
        assert!(evaluator.packed(true, 1).is_none());
    }

    #[test]
    fn log_abs_has_no_complex_phase_on_scalar_and_packed_inputs() {
        let evaluator = Evaluator::new(program(vec![Op::Func(Func::LogAbs, 0)], vec![2]));
        let rows = [Complex64::from(-2.0), Complex64::new(3.0, 4.0)];
        let inputs = rows
            .iter()
            .flat_map(|z| [z.re, z.im, 0.0, 0.0])
            .flat_map(f64::to_ne_bytes)
            .collect::<Vec<_>>();
        let mut out = [0; 32];
        evaluator
            .packed(true, rows.len())
            .unwrap()
            .run(&inputs, &mut out)
            .unwrap();
        for ((z, expected), bytes) in rows
            .into_iter()
            .zip([2f64.ln(), 5f64.ln()])
            .zip(out.as_chunks::<16>().0)
        {
            let point = evaluate(
                evaluator.program(),
                &[z, Complex64::default()],
                &mut NoCustomCalls,
            )
            .unwrap();
            assert_eq!(point, [Complex64::from(expected)]);
            assert_eq!(
                bytes.as_chunks::<8>().0,
                [expected.to_ne_bytes(), 0f64.to_ne_bytes()]
            );
        }
    }

    #[test]
    fn rayon_workers_inherit_scoped_cancellation_on_both_schedules() {
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        let linear = Evaluator::new(program(vec![Op::Mul(0, 1)], vec![2]));
        let branched = Evaluator::new(program(vec![Op::If(0, 0, 1)], vec![2]));
        for evaluator in [linear, branched] {
            let result = symrs_core::with_cancellation(&token, || {
                evaluator.evaluate_rows(MIN_PARALLEL_POINTS, |_| &[1.0, 2.0], &mut NoCustomCalls)
            });
            assert_eq!(result.unwrap_err(), "computation cancelled");
        }
    }

    #[test]
    fn complex_arccos_uses_both_signed_zero_cut_lips() {
        let program = program(vec![Op::Func(Func::ArcCos, 0)], vec![2]);
        let rows = [
            Complex64::new(2.0, 0.0),
            Complex64::new(2.0, -0.0),
            Complex64::new(-2.0, 0.0),
            Complex64::new(-2.0, -0.0),
        ];
        let linear = LinearProgram::new(&program).unwrap();
        let batch = linear
            .evaluate(&program, rows.len(), |index, destination| {
                destination[0] = rows[index];
                Ok(())
            })
            .unwrap();
        for (input, value) in rows.into_iter().zip(batch) {
            let scalar =
                evaluate(&program, &[input, Complex64::default()], &mut NoCustomCalls).unwrap()[0];
            assert_eq!(value, scalar);
            let expected = 1.316_957_896_924_816_6_f64.copysign(-input.im);
            assert!((value.im - expected).abs() <= f64::EPSILON);
            assert_eq!(
                value.re,
                if input.re > 0.0 {
                    0.0
                } else {
                    std::f64::consts::PI
                }
            );
        }
    }

    #[test]
    fn interpreted_negative_integer_power_preserves_subnormals() {
        let program = program(vec![Op::Pow(0, -2)], vec![2]);
        let value = evaluate(&program, &[1e155_f64, 0.0], &mut NoCustomCalls).unwrap()[0];
        assert_eq!(value.to_bits(), 1e-310_f64.to_bits());
    }

    #[test]
    fn register_lowering_preserves_a_cancelled_quotient_condition() {
        use crate::math::numeric::eval_engine::ir::LoweringContext;
        use crate::{Expr, Symbol};
        let x = Expr::symbol("x");
        let quotient = Expr::mul([x.clone(), Expr::pow(x, -1).unwrap()]);
        let lowered = LoweringContext {
            variables: &[Symbol::new("x")],
            functions: &[],
            custom_names: &[],
        }
        .lower(&[quotient])
        .unwrap();
        let linear = LinearProgram::new(&lowered).unwrap();
        let point = |input| evaluate(&lowered, &[input], &mut NoCustomCalls);
        let row = |input| {
            linear.evaluate(&lowered, 1, |_, dst| {
                dst[0] = input;
                Ok(())
            })
        };
        for result in [point(0.0), row(-0.0)] {
            assert!(
                result
                    .unwrap_err()
                    .contains("source domain condition is false")
            );
        }
        assert_eq!(point(f64::from_bits(1)).unwrap(), vec![1.0]);
        assert_eq!(row(2.0).unwrap(), vec![1.0]);
    }

    #[test]
    fn register_lowers_real_bessel_and_heaviside() {
        use crate::math::numeric::eval_engine::ir::LoweringContext;
        use crate::{Expr, Symbol};
        let x = Expr::symbol("x");
        let program = LoweringContext {
            variables: &[Symbol::new("x")],
            functions: &[],
            custom_names: &[],
        }
        .lower(&[
            Expr::apply("BesselJ", [Expr::integer(0), x.clone()]),
            Expr::apply("Heaviside", [x]),
        ])
        .unwrap();
        let values = evaluate(&program, &[1.0], &mut NoCustomCalls).unwrap();
        assert!((values[0] - 0.765_197_686_557_966_6).abs() <= 2.0 * f64::EPSILON);
        assert_eq!(values[1], 1.0);
        assert_eq!(
            evaluate(&program, &[0.0], &mut NoCustomCalls).unwrap(),
            [1.0, 0.5]
        );
        assert_eq!(
            evaluate(&program, &[-1.0], &mut NoCustomCalls).unwrap()[1],
            0.0
        );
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
    fn packed_real_blocks_match_lazy_cse_for_odd_sizes_and_ieee_edges() {
        let mut program = program(
            vec![
                Op::Func(Func::Sin, 0),
                Op::Func(Func::Cos, 1),
                Op::Mul(2, 3),
                Op::Mul(0, 1),
                Op::Func(Func::Exp, 5),
                Op::Add(4, 6),
                Op::Constant(0),
                Op::Mul(8, 6),
                Op::Add(4, 9),
                Op::Pow(0, -2),
                Op::ImaginaryUnit, // Unused, so it must not force complex evaluation.
            ],
            vec![7, 10, 11, 0, 7],
        );
        program.constants.push(-1.0);
        let linear = LinearProgram::new(&program).unwrap();
        let batch = linear.packed.as_ref().unwrap();
        let edges = [
            -0.0,
            0.0,
            f64::from_bits(1),
            1e155,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NAN,
        ];
        for count in [0, 1, 7, 8, 9, 17, 16_387] {
            let rows: Vec<_> = (0..count)
                .map(|i| {
                    let x = edges.get(i).copied().unwrap_or(i as f64 / 16384.0);
                    [x, 0.125 - x]
                })
                .collect();
            let inputs: Vec<_> = rows
                .as_flattened()
                .iter()
                .flat_map(|x| x.to_ne_bytes())
                .collect();
            let mut out = vec![0; count * program.output_count * 8];
            batch.evaluate_real(&inputs, &mut out).unwrap();
            let expected = rows
                .iter()
                .flat_map(|row| evaluate(&program, row, &mut NoCustomCalls).unwrap());
            for (bytes, value) in out.as_chunks::<8>().0.iter().zip(expected) {
                let actual = f64::from_ne_bytes(*bytes);
                if value.is_nan() {
                    assert!(actual.is_nan());
                } else {
                    assert_eq!(actual.to_bits(), value.to_bits());
                }
            }
        }
    }

    #[test]
    fn large_live_dag_recycles_slots_and_parallelizes_two_hundred_points() {
        use crate::math::numeric::eval_engine::batch::{chunk_size, parallel_min_points};

        let mut operations = vec![Op::Mul(0, 1), Op::Mul(2, 2), Op::Add(0, 1), Op::Mul(3, 4)];
        for dst in 6..=5_005 {
            operations.push(if dst % 2 == 0 {
                Op::Add(dst - 1, 0)
            } else {
                Op::Mul(dst - 1, 1)
            });
        }
        let program = program(operations, vec![5, 5_005, 0, 5]);
        program.validate().unwrap();
        let linear = LinearProgram::new(&program).unwrap();
        let batch = linear.packed.as_ref().unwrap();
        let (_, slots) = program.allocate_slots(linear.live.iter().copied());
        assert_eq!(slots, 4);

        let rows: Vec<_> = (0..200)
            .map(|i| [f64::from(i - 90) / 123.0, 0.99997])
            .collect();
        let inputs: Vec<_> = rows
            .as_flattened()
            .iter()
            .flat_map(|x| x.to_ne_bytes())
            .collect();
        let mut output = vec![0; rows.len() * program.output_count * 8];
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        pool.install(|| {
            assert!(parallel_min_points(linear.live.len()) <= rows.len());
            assert!(parallel_min_points(1) > rows.len());
            assert!(chunk_size(rows.len()) < rows.len());
            batch.evaluate_real(&inputs, &mut output).unwrap();
        });
        let expected = rows
            .iter()
            .flat_map(|row| evaluate(&program, row, &mut NoCustomCalls).unwrap());
        for (bytes, value) in output.as_chunks::<8>().0.iter().zip(expected) {
            assert_eq!(f64::from_ne_bytes(*bytes).to_bits(), value.to_bits());
        }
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
