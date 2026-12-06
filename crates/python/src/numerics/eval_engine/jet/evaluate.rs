use crate::numerics::eval_engine::{
    execute::{self, CustomCalls, EvaluationScalar},
    ir::{Func, Op, Program},
};

use super::{Jet, JetAlgebra};

/// Evaluates a program over jets, returning one jet per output.
pub(crate) fn evaluate(
    program: &Program,
    algebra: &JetAlgebra,
    inputs: &[Jet],
    calls: &mut dyn CustomCalls,
) -> Result<Vec<Jet>, String> {
    if inputs.len() != program.input_count {
        return Err(execute::input_count_error(
            program.input_count,
            inputs.len(),
        ));
    }
    program.check_domain(|index| inputs[index][algebra.constant].exact_value())?;
    execute::run(
        program,
        inputs,
        |jet| jet[algebra.constant] != 0.0,
        |op, registers| eval_op(op, program, algebra, registers, calls),
    )
}

fn eval_op(
    op: &Op,
    program: &Program,
    algebra: &JetAlgebra,
    registers: &[Option<Jet>],
    calls: &mut dyn CustomCalls,
) -> Result<Jet, String> {
    let read = |index| execute::register(registers, index);
    let result = match op {
        Op::Constant(index) => {
            let index = usize::try_from(*index).map_err(|_| "constant overflow")?;
            let value = *program
                .constants
                .get(index)
                .ok_or_else(|| "instruction reads an undefined constant".to_owned())?;
            let mut jet = algebra.zero();
            jet[algebra.constant] = value;
            jet
        }
        Op::Add(left, right) => algebra.add(read(*left), read(*right)),
        Op::Mul(left, right) => algebra.multiply(read(*left), read(*right)),
        Op::Pow(base, exponent) => algebra.pow_integer(read(*base), *exponent)?,
        Op::PowConst(base, index, branch) => {
            let exponent = program.constants[*index as usize];
            if exponent == 0.5 {
                algebra.compose(Func::Sqrt, read(*base))?
            } else if exponent == -0.5 {
                algebra.reciprocal(&algebra.compose(Func::Sqrt, read(*base))?)?
            } else {
                let mut value = algebra.zero();
                value[algebra.constant] = exponent;
                algebra.power(read(*base), &value, *branch)?
            }
        }
        Op::Power(base, exponent, branch) => {
            algebra.power(read(*base), read(*exponent), *branch)?
        }
        Op::Func(function, argument) => algebra.compose(*function, read(*argument))?,
        Op::RealFunc(_, _) => {
            return Err("real special functions are not supported over jets".to_owned());
        }
        Op::If(..) => unreachable!("conditional register handled by the scheduler"),
        Op::Call(index, arguments) => {
            let index = usize::try_from(*index).map_err(|_| "call overflow")?;
            let sub = program
                .sub_evaluators
                .get(index)
                .ok_or_else(|| "call refers to an unknown sub-evaluator".to_owned())?;
            let mut values = Vec::with_capacity(arguments.len());
            for argument in arguments {
                values.push(read(*argument).clone());
            }
            let outputs = evaluate(&sub.program, algebra, &values, calls)?;
            outputs
                .into_iter()
                .next()
                .ok_or_else(|| "sub-evaluator produced no output".to_owned())?
        }
        Op::Custom(index, arguments) => {
            let mut values = Vec::with_capacity(arguments.len());
            for argument in arguments {
                values.push(read(*argument)[algebra.constant]);
            }
            let value = calls.call(*index, &values)?;
            let mut jet = algebra.zero();
            jet[algebra.constant] = value;
            jet
        }
        Op::ImaginaryUnit => {
            return Err("the imaginary unit is not supported by the jet backend".to_owned());
        }
    };
    Ok(result)
}
