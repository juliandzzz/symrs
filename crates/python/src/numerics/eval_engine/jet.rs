//! Truncated multivariate Taylor arithmetic ("jets") over the evaluation IR.
//!
//! A jet stores the derivatives indexed by a downward-closed set of
//! multi-indices: slot `s` holds `d^alpha f / alpha!` for `multi_indices[s]`.
//! Products are truncated convolutions and elementary functions are evaluated
//! through their Taylor expansion in the nilpotent part of the argument.

use std::collections::HashMap;

use super::execute::CustomCalls;
use super::ir::{Func, Op, Program};

/// One truncated Taylor expansion.
pub(crate) type Jet = Vec<f64>;

/// The index set of a jet expansion with its multiplication table.
#[derive(Clone, Debug)]
pub(crate) struct JetAlgebra {
    indices: Vec<Vec<u32>>,
    requested: usize,
    slots: HashMap<Vec<u32>, usize>,
    constant: usize,
    /// Slot order sorted by total degree, so divisors are solved in order.
    order: Vec<usize>,
    /// `sum[a][b]` is the slot of `index[a] + index[b]` when present.
    sums: Vec<Vec<Option<usize>>>,
    /// Highest total degree present.
    degree: u32,
}

impl JetAlgebra {
    /// Builds the algebra for a list of multi-indices.
    pub(crate) fn new(indices: &[Vec<u32>]) -> Result<Self, String> {
        if indices.is_empty() {
            return Err("dualize needs at least one multi-index".to_owned());
        }
        const MAX_SLOTS: usize = 2048;
        if indices.len() > MAX_SLOTS {
            return Err(format!(
                "dualize supports at most {MAX_SLOTS} Taylor coefficients"
            ));
        }
        let mut slots = HashMap::new();
        for (slot, index) in indices.iter().enumerate() {
            if index.len() != indices[0].len() {
                return Err("dualize multi-indices must have the same dimension".to_owned());
            }
            if slots.insert(index.clone(), slot).is_some() {
                return Err("dualize multi-indices must be distinct".to_owned());
            }
        }
        let Some(&constant) = slots.get(&vec![0; indices[0].len()]) else {
            return Err("dualize multi-indices must include the zero index".to_owned());
        };
        if indices
            .iter()
            .any(|index| index.iter().map(|&entry| u64::from(entry)).sum::<u64>() > 256)
        {
            return Err("dualize total degree exceeds 256".to_owned());
        }
        let requested = indices.len();
        let mut indices = indices.to_vec();
        let mut cursor = 0;
        while cursor < indices.len() {
            let index = indices[cursor].clone();
            for (dim, entry) in index.iter().enumerate() {
                if *entry != 0 {
                    let mut predecessor = index.clone();
                    predecessor[dim] -= 1;
                    if let std::collections::hash_map::Entry::Vacant(slot) =
                        slots.entry(predecessor.clone())
                    {
                        if indices.len() == MAX_SLOTS {
                            return Err(format!(
                                "dualize index closure exceeds {MAX_SLOTS} Taylor coefficients"
                            ));
                        }
                        slot.insert(indices.len());
                        indices.push(predecessor);
                    }
                }
            }
            cursor += 1;
        }
        let mut order = (0..indices.len()).collect::<Vec<_>>();
        order.sort_by_key(|slot| (total_degree(&indices[*slot]), *slot));
        let mut sums = vec![vec![None; indices.len()]; indices.len()];
        for (left, left_index) in indices.iter().enumerate() {
            for (right, right_index) in indices.iter().enumerate() {
                let mut combined = Vec::with_capacity(left_index.len());
                for (left_entry, right_entry) in left_index.iter().zip(right_index) {
                    combined.push(left_entry + right_entry);
                }
                sums[left][right] = slots.get(&combined).copied();
            }
        }
        let degree = indices
            .iter()
            .map(|index| total_degree(index))
            .max()
            .unwrap_or(0);
        Ok(Self {
            indices,
            requested,
            slots,
            constant,
            order,
            sums,
            degree,
        })
    }

    /// Expands a packed input row into one jet per variable.
    pub(crate) fn pack(&self, values: &[f64], variables: usize) -> Result<Vec<Jet>, String> {
        let width = self.requested;
        if values.len() != variables * width {
            return Err(format!(
                "dual evaluator expects {} values per point but received {}",
                variables * width,
                values.len()
            ));
        }
        Ok((0..variables)
            .map(|variable| {
                let start = variable * width;
                let mut jet = self.zero();
                jet[..width].copy_from_slice(&values[start..start + width]);
                jet
            })
            .collect())
    }

    fn zero(&self) -> Jet {
        vec![0.0; self.indices.len()]
    }

    fn add(&self, left: &[f64], right: &[f64]) -> Jet {
        left.iter().zip(right).map(|(a, b)| a + b).collect()
    }

    fn sub(&self, left: &[f64], right: &[f64]) -> Jet {
        left.iter().zip(right).map(|(a, b)| a - b).collect()
    }

    fn scale(&self, value: &[f64], factor: f64) -> Jet {
        value.iter().map(|entry| entry * factor).collect()
    }

    fn multiply(&self, left: &[f64], right: &[f64]) -> Jet {
        let mut product = self.zero();
        for (a, left_value) in left.iter().enumerate() {
            if *left_value == 0.0 {
                continue;
            }
            for (b, right_value) in right.iter().enumerate() {
                if let Some(sum) = self.sums[a][b] {
                    product[sum] += left_value * right_value;
                }
            }
        }
        product
    }

    fn reciprocal(&self, value: &[f64]) -> Result<Jet, String> {
        let constant = self.constant;
        let denominator = value[constant];
        if denominator == 0.0 {
            return Err("division by a jet with zero constant term".to_owned());
        }
        let mut inverse = self.zero();
        inverse[constant] = 1.0 / denominator;
        for &slot in &self.order {
            if slot == constant {
                continue;
            }
            let mut accumulated = 0.0;
            for &other in &self.order {
                if other == constant || total_degree(&self.indices[other]) == 0 {
                    continue;
                }
                let difference = subtract_index(&self.indices[slot], &self.indices[other]);
                if let Some(difference) = difference
                    && let Some(&difference_slot) = self.slots.get(&difference)
                {
                    accumulated += value[other] * inverse[difference_slot];
                }
            }
            inverse[slot] = -accumulated / denominator;
        }
        Ok(inverse)
    }

    fn pow_integer(&self, value: &[f64], exponent: i32) -> Result<Jet, String> {
        if exponent == 0 {
            let mut one = self.zero();
            one[self.constant] = 1.0;
            return Ok(one);
        }
        if exponent < 0 {
            let positive =
                u32::try_from(-i64::from(exponent)).map_err(|_| "exponent magnitude overflow")?;
            let inverse = self.reciprocal(value)?;
            return self.pow_unsigned(&inverse, positive);
        }
        let positive = u32::try_from(exponent).map_err(|_| "exponent overflow")?;
        self.pow_unsigned(value, positive)
    }

    fn pow_unsigned(&self, value: &[f64], exponent: u32) -> Result<Jet, String> {
        let mut result = self.zero();
        result[self.constant] = 1.0;
        let mut square = value.to_vec();
        let mut remaining = exponent;
        while remaining > 0 {
            if remaining & 1 == 1 {
                result = self.multiply(&result, &square);
            }
            remaining >>= 1;
            if remaining > 0 {
                square = self.multiply(&square, &square);
            }
        }
        Ok(result)
    }

    /// Composes an analytic function with a jet.
    fn compose(&self, function: Func, value: &[f64]) -> Result<Jet, String> {
        match function {
            Func::Tan => {
                let sine = self.compose(Func::Sin, value)?;
                let cosine = self.compose(Func::Cos, value)?;
                let inverse = self.reciprocal(&cosine)?;
                return Ok(self.multiply(&sine, &inverse));
            }
            Func::Sinh | Func::Cosh | Func::Tanh => {
                let positive = self.compose(Func::Exp, value)?;
                let negative = self.compose(Func::Exp, &self.scale(value, -1.0))?;
                let hyperbolic_sine = self.scale(&self.sub(&positive, &negative), 0.5);
                let hyperbolic_cosine = self.scale(&self.add(&positive, &negative), 0.5);
                if function == Func::Sinh {
                    return Ok(hyperbolic_sine);
                }
                if function == Func::Cosh {
                    return Ok(hyperbolic_cosine);
                }
                let inverse = self.reciprocal(&hyperbolic_cosine)?;
                return Ok(self.multiply(&hyperbolic_sine, &inverse));
            }
            Func::Abs => {
                let constant = self.constant;
                if value[constant] > 0.0 {
                    return Ok(value.to_vec());
                }
                if value[constant] < 0.0 {
                    return Ok(self.scale(value, -1.0));
                }
                return Err("absolute value is not differentiable at zero".to_owned());
            }
            Func::ArcTan | Func::ArcSin | Func::ArcCos => {
                return Err(format!(
                    "{} is not supported by the multivariate jet backend",
                    function.name()
                ));
            }
            _ => {}
        }
        let constant = self.constant;
        let argument = value[constant];
        let mut delta = value.to_vec();
        delta[constant] = 0.0;
        let coefficients = self.taylor_coefficients(function, argument)?;
        let mut result = self.zero();
        let mut power = self.zero();
        power[constant] = 1.0;
        for coefficient in &coefficients {
            for (slot, entry) in power.iter().enumerate() {
                result[slot] += coefficient * entry;
            }
            power = self.multiply(&power, &delta);
        }
        Ok(result)
    }
    fn taylor_coefficients(&self, function: Func, argument: f64) -> Result<Vec<f64>, String> {
        let count = self.degree as usize + 1;
        let mut coefficients = Vec::with_capacity(count);
        match function {
            Func::Exp => {
                let value = argument.exp();
                let mut factorial = 1.0;
                for order in 0..count {
                    if order > 0 {
                        factorial *= order as f64;
                    }
                    coefficients.push(value / factorial);
                }
            }
            Func::Sin | Func::Cos => {
                let (sine, cosine) = (argument.sin(), argument.cos());
                let mut factorial = 1.0;
                for order in 0..count {
                    if order > 0 {
                        factorial *= order as f64;
                    }
                    let derivative = match (function, order % 4) {
                        (Func::Sin, 0) => sine,
                        (Func::Sin, 1) => cosine,
                        (Func::Sin, 2) => -sine,
                        (Func::Sin, 3) => -cosine,
                        (Func::Cos, 0) => cosine,
                        (Func::Cos, 1) => -sine,
                        (Func::Cos, 2) => -cosine,
                        (Func::Cos, 3) => sine,
                        _ => 0.0,
                    };
                    coefficients.push(derivative / factorial);
                }
            }
            Func::Log | Func::LogAbs => {
                let magnitude = if function == Func::LogAbs {
                    argument.abs()
                } else {
                    argument
                };
                if magnitude <= 0.0 {
                    return Err("logarithm of a non-positive jet constant term".to_owned());
                }
                coefficients.push(magnitude.ln());
                for order in 1..count {
                    let squared = magnitude.powi(i32::try_from(order).unwrap_or(i32::MAX));
                    let mut value = 1.0 / squared / order as f64;
                    if order % 2 == 0 {
                        value = -value;
                    }
                    coefficients.push(value);
                }
            }
            Func::Sqrt => {
                if argument <= 0.0 {
                    return Err("square root of a non-positive jet constant term".to_owned());
                }
                let root = argument.sqrt();
                coefficients.push(root);
                let mut binomial = 1.0f64;
                for order in 1..count {
                    let previous = order as f64 - 1.0;
                    binomial *= (0.5 - previous) / order as f64;
                    let power = argument.powi(i32::try_from(order).unwrap_or(i32::MAX));
                    coefficients.push(binomial * root / power);
                }
            }
            Func::Tan
            | Func::Sinh
            | Func::Cosh
            | Func::Tanh
            | Func::Abs
            | Func::ArcTan
            | Func::ArcSin
            | Func::ArcCos => {
                return Err(format!(
                    "{} has no Taylor coefficient backend",
                    function.name()
                ));
            }
        }
        Ok(coefficients)
    }
}

fn total_degree(index: &[u32]) -> u32 {
    index.iter().sum()
}

fn subtract_index(left: &[u32], right: &[u32]) -> Option<Vec<u32>> {
    let mut difference = Vec::with_capacity(left.len());
    for (left, right) in left.iter().zip(right) {
        difference.push(left.checked_sub(*right)?);
    }
    Some(difference)
}

/// Evaluates a program over jets, returning one jet per output.
pub(crate) fn evaluate(
    program: &Program,
    algebra: &JetAlgebra,
    inputs: &[Jet],
    calls: &mut dyn CustomCalls,
) -> Result<Vec<Jet>, String> {
    super::execute::run(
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
    let read = |index| super::execute::register(registers, index);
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
        Op::Inv(value) => algebra.reciprocal(read(*value))?,
        Op::Pow(base, exponent) => algebra.pow_integer(read(*base), *exponent)?,
        Op::PowConst(_, _) => {
            return Err("non-integer powers are not supported by the jet backend".to_owned());
        }
        Op::Func(function, argument) => algebra.compose(*function, read(*argument))?,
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
