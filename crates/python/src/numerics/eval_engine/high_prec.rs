//! Arbitrary-precision real and complex execution of [`super::ir::Program`].

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::One;
use symrs::{BinaryPrecision, HighPrecisionComplex, HighPrecisionReal};

use super::execute::{self, register};
use super::ir::{ExactConstant, Func, Op, Program};
use super::precision::{arctan, arctan2, decimal_pi, halve};

/// High-precision scalar carried through SSA execution.
#[derive(Clone, Debug)]
pub(crate) enum HighPrecScalar {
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

    fn to_complex(&self) -> HighPrecisionComplex {
        match self {
            Self::Real(value) => HighPrecisionComplex::from_real(value.clone()),
            Self::Complex(value) => value.clone(),
        }
    }
}

/// Evaluates every output of `program` at `precision`, sharing all CSE registers.
pub(crate) fn evaluate_program(
    program: &Program,
    inputs: &[HighPrecScalar],
    precision: BinaryPrecision,
) -> Result<Vec<HighPrecScalar>, String> {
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
        Op::Inv(value) => inv(read(*value), precision),
        Op::Pow(base, exponent) => pow_int(read(*base), *exponent),
        Op::PowConst(base, index) => {
            let constant = program
                .exact_constants
                .get(*index as usize)
                .ok_or_else(|| "instruction reads an undefined constant".to_owned())?;
            pow_const(read(*base), constant, precision)
        }
        Op::Func(function, arg) => apply_func(*function, read(*arg), precision),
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

fn inv(value: &HighPrecScalar, precision: BinaryPrecision) -> Result<HighPrecScalar, String> {
    match value {
        HighPrecScalar::Real(real) => Ok(HighPrecScalar::Real(
            HighPrecisionReal::one(precision)
                .checked_div(real)
                .map_err(|e| e.to_string())?,
        )),
        HighPrecScalar::Complex(complex) => Ok(HighPrecScalar::Complex(
            HighPrecisionComplex::one(precision)
                .checked_div(complex)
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

fn pow_const(
    base: &HighPrecScalar,
    exponent: &ExactConstant,
    precision: BinaryPrecision,
) -> Result<HighPrecScalar, String> {
    if let ExactConstant::Rational(q) = exponent {
        if q.is_integer()
            && let Ok(n) = i32::try_from(q.numer().clone())
        {
            return pow_int(base, n);
        }
        let half = BigRational::new(BigInt::one(), BigInt::from(2));
        if q == &half {
            return apply_func(Func::Sqrt, base, precision);
        }
        if q == &(-half) {
            let root = apply_func(Func::Sqrt, base, precision)?;
            return inv(&root, precision);
        }
    }
    let exp_scalar = eval_constant(exponent, precision)?;
    let logged = apply_func(Func::Log, base, precision)?;
    let scaled = mul(&exp_scalar, &logged)?;
    apply_func(Func::Exp, &scaled, precision)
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
            .map_err(|e: symrs::HighPrecisionError| e.to_string())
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
        Func::ArcTan => arctan(value, precision)
            .map(HighPrecScalar::Real)
            .map_err(|e| e.message()),
        Func::ArcSin | Func::ArcCos => {
            let one = HighPrecisionReal::one(precision);
            let sq = value.checked_mul(value).map_err(|e| e.to_string())?;
            let rem = one.checked_sub(&sq).map_err(|e| e.to_string())?;
            if rem.is_negative() {
                return Err(format!("{} input must lie in [-1, 1]", function.name()));
            }
            let half_pi =
                halve(&decimal_pi(precision).map_err(|e| e.message())?).map_err(|e| e.message())?;
            let asin = if rem.is_zero() {
                if value.is_negative() {
                    half_pi.negated()
                } else {
                    half_pi.clone()
                }
            } else {
                let root = rem.sqrt().map_err(|e| e.to_string())?;
                let ratio = value.checked_div(&root).map_err(|e| e.to_string())?;
                arctan(&ratio, precision).map_err(|e| e.message())?
            };
            if matches!(function, Func::ArcSin) {
                Ok(HighPrecScalar::Real(asin))
            } else {
                real(half_pi.checked_sub(&asin))
            }
        }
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
        Func::ArcTan | Func::ArcSin | Func::ArcCos => Err(format!(
            "{} is not supported for complex high-precision evaluation",
            function.name()
        )),
    }
}
