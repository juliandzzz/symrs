//! Arbitrary-precision real and complex execution of [`super::ir::Program`].

use crate::math::{BinaryPrecision, HighPrecisionComplex, HighPrecisionReal};
use num_bigint::BigInt;
use symrs_algebra::ball::BallSpecial;

use super::execute::{self, register};
use super::ir::{ExactConstant, Func, Op, Program};
use super::power::{self, PowerBranch};
use super::precision::{arccoth, arctan2, decimal_pi, halve};

/// High-precision scalar carried through SSA execution.
#[derive(Clone, Debug)]
pub enum HighPrecScalar {
    Real(HighPrecisionReal),
    Complex(HighPrecisionComplex),
}

impl HighPrecScalar {
    fn is_nonzero(&self) -> bool {
        match self {
            Self::Real(value) => !value.is_zero(),
            Self::Complex(value) => !value.is_zero(),
        }
    }

    fn real_argument(&self, name: &str) -> Result<&HighPrecisionReal, String> {
        match self {
            Self::Real(value) => Ok(value),
            Self::Complex(value) if value.imaginary().is_zero() => Ok(value.real()),
            Self::Complex(_) => Err(format!("{name} requires a real-valued argument")),
        }
    }

    fn to_complex(&self) -> HighPrecisionComplex {
        match self {
            Self::Real(value) => HighPrecisionComplex::from_real(value.clone()),
            Self::Complex(value) => value.clone(),
        }
    }
}

/// Evaluates every output of `program` at `precision`, sharing all CSE registers.
pub fn evaluate_program(
    program: &Program,
    inputs: &[HighPrecScalar],
    precision: BinaryPrecision,
) -> Result<Vec<HighPrecScalar>, String> {
    if inputs.len() != program.input_count {
        return Err(execute::input_count_error(
            program.input_count,
            inputs.len(),
        ));
    }
    program.check_domain(|index| Ok(inputs[index].to_complex()))?;
    execute::run(program, inputs, HighPrecScalar::is_nonzero, |op, regs| {
        eval_op(op, program, regs, precision)
    })
}

fn eval_op(
    op: &Op,
    program: &Program,
    registers: &[Option<HighPrecScalar>],
    precision: BinaryPrecision,
) -> Result<HighPrecScalar, String> {
    let read = |index| register(registers, index);
    match op {
        Op::Constant(index) => {
            let constant = program
                .exact_constants
                .get(*index as usize)
                .ok_or_else(|| "instruction reads an undefined constant".to_owned())?;
            eval_constant(constant, precision)
        }
        Op::ImaginaryUnit => {
            let value = HighPrecisionComplex::new(
                HighPrecisionReal::zero(precision),
                HighPrecisionReal::one(precision),
            )
            .map_err(|error| error.to_string())?;
            Ok(HighPrecScalar::Complex(value))
        }
        Op::Add(left, right) => add(read(*left), read(*right)),
        Op::Mul(left, right) => mul(read(*left), read(*right)),
        Op::Min(left, right) | Op::Max(left, right) => {
            let is_max = matches!(op, Op::Max(..));
            let name = if is_max { "Max" } else { "Min" };
            let left = read(*left).real_argument(name)?;
            let right = read(*right).real_argument(name)?;
            let order = left.compare(right).map_err(|error| error.to_string())?;
            let selected = if order.is_gt() == is_max { left } else { right };
            Ok(HighPrecScalar::Real(selected.clone()))
        }
        Op::Pow(base, exponent) => pow_int(read(*base), *exponent),
        Op::PowConst(base, index, branch) => {
            let exponent = eval_constant(&program.exact_constants[*index as usize], precision)?;
            pow(read(*base), &exponent, *branch, precision)
        }
        Op::Power(base, exponent, branch) => pow(read(*base), read(*exponent), *branch, precision),
        Op::Func(function, arg) => apply_func(*function, read(*arg), precision),
        Op::RealFunc(super::ir::RealFunction::BesselJ(order), arg) => {
            let argument = read(*arg).real_argument("BesselJ")?;
            let points = [
                (BigInt::from(*order).into(), BigInt::from(0).into()),
                (argument.to_rational(), BigInt::from(0).into()),
            ];
            let result = super::super::eval::certified::special_point(
                "BesselJ",
                BallSpecial::BesselJ,
                &points,
                precision,
            )
            .map_err(|error| error.to_string())?;
            Ok(HighPrecScalar::Real(result.real().clone()))
        }
        Op::RealFunc(super::ir::RealFunction::Heaviside, arg) => {
            let value = read(*arg).real_argument("Heaviside")?;
            let step = if value.is_negative() {
                0.0
            } else if value.is_positive() {
                1.0
            } else {
                0.5
            };
            HighPrecisionReal::from_f64(step, precision)
                .map(HighPrecScalar::Real)
                .map_err(|error| error.to_string())
        }
        Op::Call(index, args) => {
            let sub = program
                .sub_evaluators
                .get(*index as usize)
                .ok_or_else(|| "call refers to an unknown sub-evaluator".to_owned())?;
            let sub_inputs: Vec<_> = args.iter().map(|&idx| read(idx).clone()).collect();
            let outputs = evaluate_program(&sub.program, &sub_inputs, precision)?;
            outputs
                .into_iter()
                .next()
                .ok_or_else(|| "sub-evaluator produced no output".to_owned())
        }
        Op::Custom(..) => {
            Err("high-precision evaluation does not support Python numeric callbacks".to_owned())
        }
        Op::If(..) => unreachable!("conditionals are resolved before eval_op"),
    }
}

fn eval_constant(
    constant: &ExactConstant,
    precision: BinaryPrecision,
) -> Result<HighPrecScalar, String> {
    let real = match constant {
        ExactConstant::Rational(value) => {
            HighPrecisionReal::from_rational(value, precision).map_err(|e| e.to_string())?
        }
        ExactConstant::Pi => decimal_pi(precision).map_err(|e| e.message())?,
        ExactConstant::E => HighPrecisionReal::one(precision)
            .exp()
            .map_err(|e| e.to_string())?,
    };
    Ok(HighPrecScalar::Real(real))
}

fn add(left: &HighPrecScalar, right: &HighPrecScalar) -> Result<HighPrecScalar, String> {
    match (left, right) {
        (HighPrecScalar::Real(a), HighPrecScalar::Real(b)) => Ok(HighPrecScalar::Real(
            a.checked_add(b).map_err(|e| e.to_string())?,
        )),
        _ => Ok(HighPrecScalar::Complex(
            left.to_complex()
                .checked_add(&right.to_complex())
                .map_err(|e| e.to_string())?,
        )),
    }
}

fn mul(left: &HighPrecScalar, right: &HighPrecScalar) -> Result<HighPrecScalar, String> {
    match (left, right) {
        (HighPrecScalar::Real(a), HighPrecScalar::Real(b)) => Ok(HighPrecScalar::Real(
            a.checked_mul(b).map_err(|e| e.to_string())?,
        )),
        _ => Ok(HighPrecScalar::Complex(
            left.to_complex()
                .checked_mul(&right.to_complex())
                .map_err(|e| e.to_string())?,
        )),
    }
}

fn pow_int(base: &HighPrecScalar, exponent: i32) -> Result<HighPrecScalar, String> {
    let exp = BigInt::from(exponent);
    match base {
        HighPrecScalar::Real(real) => Ok(HighPrecScalar::Real(
            real.checked_pow(&exp).map_err(|e| e.to_string())?,
        )),
        HighPrecScalar::Complex(complex) => Ok(HighPrecScalar::Complex(
            complex.checked_pow(&exp).map_err(|e| e.to_string())?,
        )),
    }
}

fn pow(
    base: &HighPrecScalar,
    exponent: &HighPrecScalar,
    branch: PowerBranch,
    precision: BinaryPrecision,
) -> Result<HighPrecScalar, String> {
    if let (HighPrecScalar::Real(base), HighPrecScalar::Real(exponent)) = (base, exponent)
        && !(branch == PowerBranch::Principal && base.is_negative())
    {
        branch
            .precise_real(base, exponent)
            .map(HighPrecScalar::Real)
            .map_err(|error| error.message())
    } else {
        power::precise_complex(&base.to_complex(), &exponent.to_complex(), precision)
            .map(HighPrecScalar::Complex)
            .map_err(|error| error.message())
    }
}

fn apply_func(
    function: Func,
    arg: &HighPrecScalar,
    precision: BinaryPrecision,
) -> Result<HighPrecScalar, String> {
    match arg {
        HighPrecScalar::Real(real) => apply_real_func(function, real, precision),
        HighPrecScalar::Complex(complex) => apply_complex_func(function, complex, precision),
    }
}

fn apply_real_func(
    function: Func,
    value: &HighPrecisionReal,
    precision: BinaryPrecision,
) -> Result<HighPrecScalar, String> {
    let real = |result: Result<HighPrecisionReal, _>| {
        result
            .map(HighPrecScalar::Real)
            .map_err(|e: crate::math::HighPrecisionError| e.to_string())
    };
    match function {
        Func::Sin => real(value.sin()),
        Func::Cos => real(value.cos()),
        Func::Tan => {
            let s = value.sin().map_err(|e| e.to_string())?;
            let c = value.cos().map_err(|e| e.to_string())?;
            real(s.checked_div(&c))
        }
        Func::Exp => real(value.exp()),
        Func::Log => {
            if value.is_positive() {
                real(value.ln())
            } else if value.is_negative() {
                let re = value.abs().ln().map_err(|e| e.to_string())?;
                let im = decimal_pi(precision).map_err(|e| e.message())?;
                let c = HighPrecisionComplex::new(re, im).map_err(|e| e.to_string())?;
                Ok(HighPrecScalar::Complex(c))
            } else {
                Err("logarithm is undefined at zero".to_owned())
            }
        }
        Func::LogAbs => real(value.abs().ln()),
        Func::Sqrt => {
            if !value.is_negative() {
                real(value.sqrt())
            } else {
                let im = value.negated().sqrt().map_err(|e| e.to_string())?;
                let c = HighPrecisionComplex::new(HighPrecisionReal::zero(precision), im)
                    .map_err(|e| e.to_string())?;
                Ok(HighPrecScalar::Complex(c))
            }
        }
        Func::Sinh | Func::Cosh | Func::Tanh => {
            let pos = value.exp().map_err(|e| e.to_string())?;
            let neg = value.negated().exp().map_err(|e| e.to_string())?;
            let sinh = halve(&pos.checked_sub(&neg).map_err(|e| e.to_string())?)
                .map_err(|e| e.message())?;
            let cosh = halve(&pos.checked_add(&neg).map_err(|e| e.to_string())?)
                .map_err(|e| e.message())?;
            match function {
                Func::Sinh => Ok(HighPrecScalar::Real(sinh)),
                Func::Cosh => Ok(HighPrecScalar::Real(cosh)),
                _ => real(sinh.checked_div(&cosh)),
            }
        }
        Func::Abs => Ok(HighPrecScalar::Real(value.abs())),
        Func::ArcTan => real(value.atan()),
        Func::ArcSin => real(value.asin()),
        Func::ArcCos => real(value.acos()),
        Func::ArcSinh => real(value.asinh()),
        Func::ArcCosh => real(value.acosh()),
        Func::ArcTanh => real(value.atanh()),
        Func::ArcCoth => arccoth(value, precision)
            .map(HighPrecScalar::Real)
            .map_err(|e| e.message()),
    }
}

fn apply_complex_func(
    function: Func,
    value: &HighPrecisionComplex,
    precision: BinaryPrecision,
) -> Result<HighPrecScalar, String> {
    let re = value.real();
    let im = value.imaginary();
    let mk = |r: HighPrecisionReal, i: HighPrecisionReal| {
        HighPrecisionComplex::new(r, i)
            .map(HighPrecScalar::Complex)
            .map_err(|e| e.to_string())
    };
    let modulus_sq = || -> Result<HighPrecisionReal, String> {
        let r2 = re.checked_mul(re).map_err(|e| e.to_string())?;
        let i2 = im.checked_mul(im).map_err(|e| e.to_string())?;
        r2.checked_add(&i2).map_err(|e| e.to_string())
    };
    match function {
        Func::Sqrt => {
            let r = modulus_sq()?.sqrt().map_err(|e| e.to_string())?;
            let rx = halve(&r.checked_add(re).map_err(|e| e.to_string())?)
                .map_err(|e| e.message())?
                .sqrt()
                .map_err(|e| e.to_string())?;
            let ry = halve(&r.checked_sub(re).map_err(|e| e.to_string())?)
                .map_err(|e| e.message())?
                .sqrt()
                .map_err(|e| e.to_string())?;
            mk(rx, if im.is_negative() { ry.negated() } else { ry })
        }
        Func::Exp => {
            let scale = re.exp().map_err(|e| e.to_string())?;
            let cos = im.cos().map_err(|e| e.to_string())?;
            let sin = im.sin().map_err(|e| e.to_string())?;
            mk(
                scale.checked_mul(&cos).map_err(|e| e.to_string())?,
                scale.checked_mul(&sin).map_err(|e| e.to_string())?,
            )
        }
        Func::Log | Func::LogAbs => {
            let r = modulus_sq()?.sqrt().map_err(|e| e.to_string())?;
            if r.is_zero() {
                return Err("logarithm is undefined at zero".to_owned());
            }
            let ln_r = r.ln().map_err(|e| e.to_string())?;
            if function == Func::LogAbs {
                return Ok(HighPrecScalar::Real(ln_r));
            }
            let arg = arctan2(&im.to_rational(), &re.to_rational(), precision)
                .map_err(|e| e.message())?;
            let arg_hp =
                HighPrecisionReal::from_rational(&arg, precision).map_err(|e| e.to_string())?;
            mk(ln_r, arg_hp)
        }
        Func::Sin | Func::Cos | Func::Tan => {
            let sin_r = re.sin().map_err(|e| e.to_string())?;
            let cos_r = re.cos().map_err(|e| e.to_string())?;
            let ep = im.exp().map_err(|e| e.to_string())?;
            let em = im.negated().exp().map_err(|e| e.to_string())?;
            let sinh_i =
                halve(&ep.checked_sub(&em).map_err(|e| e.to_string())?).map_err(|e| e.message())?;
            let cosh_i =
                halve(&ep.checked_add(&em).map_err(|e| e.to_string())?).map_err(|e| e.message())?;
            let sin_z = HighPrecisionComplex::new(
                sin_r.checked_mul(&cosh_i).map_err(|e| e.to_string())?,
                cos_r.checked_mul(&sinh_i).map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;
            let cos_z = HighPrecisionComplex::new(
                cos_r.checked_mul(&cosh_i).map_err(|e| e.to_string())?,
                sin_r
                    .checked_mul(&sinh_i)
                    .map_err(|e| e.to_string())?
                    .negated(),
            )
            .map_err(|e| e.to_string())?;
            match function {
                Func::Sin => Ok(HighPrecScalar::Complex(sin_z)),
                Func::Cos => Ok(HighPrecScalar::Complex(cos_z)),
                _ => sin_z
                    .checked_div(&cos_z)
                    .map(HighPrecScalar::Complex)
                    .map_err(|e| e.to_string()),
            }
        }
        Func::Sinh | Func::Cosh | Func::Tanh => {
            let pos = match apply_complex_func(Func::Exp, value, precision)? {
                HighPrecScalar::Complex(c) => c,
                HighPrecScalar::Real(r) => HighPrecisionComplex::from_real(r),
            };
            let neg_in =
                HighPrecisionComplex::new(re.negated(), im.negated()).map_err(|e| e.to_string())?;
            let neg = match apply_complex_func(Func::Exp, &neg_in, precision)? {
                HighPrecScalar::Complex(c) => c,
                HighPrecScalar::Real(r) => HighPrecisionComplex::from_real(r),
            };
            let diff = pos.checked_sub(&neg).map_err(|e| e.to_string())?;
            let sum = pos.checked_add(&neg).map_err(|e| e.to_string())?;
            let sinh_z = HighPrecisionComplex::new(
                halve(diff.real()).map_err(|e| e.message())?,
                halve(diff.imaginary()).map_err(|e| e.message())?,
            )
            .map_err(|e| e.to_string())?;
            let cosh_z = HighPrecisionComplex::new(
                halve(sum.real()).map_err(|e| e.message())?,
                halve(sum.imaginary()).map_err(|e| e.message())?,
            )
            .map_err(|e| e.to_string())?;
            match function {
                Func::Sinh => Ok(HighPrecScalar::Complex(sinh_z)),
                Func::Cosh => Ok(HighPrecScalar::Complex(cosh_z)),
                _ => sinh_z
                    .checked_div(&cosh_z)
                    .map(HighPrecScalar::Complex)
                    .map_err(|e| e.to_string()),
            }
        }
        Func::Abs => {
            let r = modulus_sq()?.sqrt().map_err(|e| e.to_string())?;
            Ok(HighPrecScalar::Real(r))
        }
        Func::ArcSinh | Func::ArcCosh | Func::ArcTanh | Func::ArcCoth => {
            inverse_hyperbolic_complex(function, value, precision).map(HighPrecScalar::Complex)
        }
        Func::ArcTan | Func::ArcSin | Func::ArcCos => Err(format!(
            "{} is not supported for complex high-precision evaluation",
            function.name()
        )),
    }
}

pub(super) fn inverse_hyperbolic_complex(
    function: Func,
    value: &HighPrecisionComplex,
    precision: BinaryPrecision,
) -> Result<HighPrecisionComplex, String> {
    let real = value.real();
    let imaginary = value.imaginary();
    let one = HighPrecisionComplex::from_real(HighPrecisionReal::one(precision));
    let complex =
        |real, imaginary| HighPrecisionComplex::new(real, imaginary).map_err(|e| e.to_string());
    let apply = |function, input: &HighPrecisionComplex| {
        apply_complex_func(function, input, precision).map(|result| result.to_complex())
    };
    let sqrt = |input: &HighPrecisionComplex| apply(Func::Sqrt, input);
    let log = |input: &HighPrecisionComplex| apply(Func::Log, input);
    let result = match function {
        Func::ArcSinh => {
            let z = complex(real.abs(), imaginary.abs())?;
            let squared = z.checked_mul(&z).map_err(|e| e.to_string())?;
            let root = sqrt(&one.checked_add(&squared).map_err(|e| e.to_string())?)?;
            let positive = log(&z.checked_add(&root).map_err(|e| e.to_string())?)?;
            complex(
                if real.is_negative() {
                    positive.real().negated()
                } else {
                    positive.real().clone()
                },
                if imaginary.is_negative() {
                    positive.imaginary().negated()
                } else {
                    positive.imaginary().clone()
                },
            )?
        }
        Func::ArcCosh => {
            let z = complex(real.clone(), imaginary.abs())?;
            let plus = sqrt(&z.checked_add(&one).map_err(|e| e.to_string())?)?;
            let minus = sqrt(&z.checked_sub(&one).map_err(|e| e.to_string())?)?;
            let product = plus.checked_mul(&minus).map_err(|e| e.to_string())?;
            let upper = log(&z.checked_add(&product).map_err(|e| e.to_string())?)?;
            complex(
                upper.real().clone(),
                if imaginary.is_negative() {
                    upper.imaginary().negated()
                } else {
                    upper.imaginary().clone()
                },
            )?
        }
        Func::ArcTanh => {
            let plus = log(&one.checked_add(value).map_err(|e| e.to_string())?)?;
            let minus_arg = one.checked_sub(value).map_err(|e| e.to_string())?;
            let mut minus = log(&minus_arg)?;
            if imaginary.is_zero() && minus_arg.real().is_negative() {
                minus = complex(minus.real().clone(), minus.imaginary().negated())?;
            }
            let diff = plus.checked_sub(&minus).map_err(|e| e.to_string())?;
            complex(
                halve(diff.real()).map_err(|e| e.message())?,
                halve(diff.imaginary()).map_err(|e| e.message())?,
            )?
        }
        Func::ArcCoth => {
            let reciprocal = one.checked_div(value).map_err(|e| e.to_string())?;
            let tanh = inverse_hyperbolic_complex(Func::ArcTanh, &reciprocal, precision)?;
            complex(
                tanh.real().clone(),
                if imaginary.is_zero() {
                    tanh.imaginary().negated()
                } else {
                    tanh.imaginary().clone()
                },
            )?
        }
        _ => unreachable!("inverse hyperbolic dispatch"),
    };
    Ok(result)
}

#[cfg(test)]
mod tests {
    use num_complex::Complex64;
    use num_traits::ToPrimitive;

    use super::*;
    use crate::math::numeric::eval_engine::execute::EvaluationScalar;
    use crate::math::numeric::eval_engine::ir::LoweringContext;
    use crate::{Expr, Symbol};

    #[test]
    fn min_max_compare_real_registers_beyond_binary64_and_reject_nonreal_inputs() {
        let precision = BinaryPrecision::new(192).unwrap();
        let variables = [Symbol::new("x"), Symbol::new("y")];
        let context = LoweringContext {
            variables: &variables,
            functions: &[],
            custom_names: &[],
        };
        let small = HighPrecisionReal::from_integer(&(BigInt::from(1) << 100), precision).unwrap();
        let large = small
            .checked_add(&HighPrecisionReal::one(precision))
            .unwrap();
        let inputs = [
            HighPrecScalar::Real(large.clone()),
            HighPrecScalar::Complex(HighPrecisionComplex::from_real(small.clone())),
        ];
        let nonreal = HighPrecScalar::Complex(
            HighPrecisionComplex::new(small.clone(), HighPrecisionReal::one(precision)).unwrap(),
        );
        for (name, expected) in [("Min", &small), ("Max", &large)] {
            let expr = Expr::apply(name, [Expr::symbol("x"), Expr::symbol("y")]);
            let program = context.lower(&[expr]).unwrap();
            for pair in [inputs.clone(), [inputs[1].clone(), inputs[0].clone()]] {
                let values = evaluate_program(&program, &pair, precision).unwrap();
                assert!(matches!(&values[0], HighPrecScalar::Real(value) if value == expected));
            }
            for index in 0..2 {
                let mut pair = inputs.clone();
                pair[index] = nonreal.clone();
                let error = evaluate_program(&program, &pair, precision).unwrap_err();
                assert!(error.contains("real-valued"), "{name}: {error}");
            }
        }
    }

    #[test]
    fn log_abs_register_returns_real_log_modulus_without_phase() {
        let variables = [Symbol::new("z")];
        let context = LoweringContext {
            variables: &variables,
            functions: &[],
            custom_names: &[],
        };
        let program = context.lower(&[Expr::log_abs(Expr::symbol("z"))]).unwrap();
        for bits in [80, 192] {
            let precision = BinaryPrecision::new(bits).unwrap();
            let real = |x| HighPrecisionReal::from_f64(x, precision).unwrap();
            for (re, im, modulus) in [(-2.0, 0.0, 2.0), (3.0, 4.0, 5.0)] {
                let input = HighPrecisionComplex::new(real(re), real(im)).unwrap();
                let values =
                    evaluate_program(&program, &[HighPrecScalar::Complex(input)], precision)
                        .unwrap();
                let expected = real(modulus).ln().unwrap();
                assert!(matches!(&values[0], HighPrecScalar::Real(value) if value == &expected));
            }
        }
    }

    #[test]
    fn inverse_hyperbolic_register_program_matches_complex_principal_values() {
        let precision = BinaryPrecision::new(192).unwrap();
        let variables = [Symbol::new("z")];
        let context = LoweringContext {
            variables: &variables,
            functions: &[],
            custom_names: &[],
        };
        let functions = [Func::ArcSinh, Func::ArcCosh, Func::ArcTanh, Func::ArcCoth];
        // The capitalized constructors carry real-only guards; lowercase heads
        // with no source restrictions evaluate the principal complex functions.
        let exprs =
            ["asinh", "acosh", "atanh", "acoth"].map(|name| Expr::apply(name, [Expr::symbol("z")]));
        let program = context.lower(&exprs).unwrap();
        for input in [
            Complex64::new(-1.25, 0.5),
            Complex64::new(1.25, -0.5),
            Complex64::new(-1.25, 0.0),
            Complex64::new(0.75, 0.0),
            Complex64::new(1.25, 0.0),
        ] {
            let value = HighPrecisionComplex::new(
                HighPrecisionReal::from_f64(input.re, precision).unwrap(),
                HighPrecisionReal::from_f64(input.im, precision).unwrap(),
            )
            .unwrap();
            let outputs =
                evaluate_program(&program, &[HighPrecScalar::Complex(value)], precision).unwrap();
            for (function, output) in functions.into_iter().zip(outputs) {
                let output = output.to_complex();
                let expected = input.elementary(function).unwrap();
                assert!(
                    (output.real().to_rational().to_f64().unwrap() - expected.re).abs() < 4e-15,
                    "{function:?} real"
                );
                assert!(
                    (output.imaginary().to_rational().to_f64().unwrap() - expected.im).abs()
                        < 4e-15,
                    "{function:?} imaginary"
                );
            }
        }
    }
}
