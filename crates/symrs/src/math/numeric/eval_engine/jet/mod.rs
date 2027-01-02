//! Truncated multivariate Taylor arithmetic ("jets") over the evaluation IR.
//!
//! A jet stores the derivatives indexed by a downward-closed set of
//! multi-indices: slot `s` holds `d^alpha f / alpha!` for `multi_indices[s]`.
//! Products are truncated convolutions and elementary functions are evaluated
//! through their Taylor expansion in the nilpotent part of the argument.

mod evaluate;
pub use evaluate::evaluate_rows;

use std::collections::HashMap;

use super::ir::Func;
use super::power::PowerBranch;

/// One truncated Taylor expansion.
pub(crate) type Jet = Vec<f64>;

/// The index set of a jet expansion with its multiplication table.
#[derive(Clone, Debug)]
pub struct JetAlgebra {
    indices: Vec<Vec<u32>>,
    requested: usize,
    slots: HashMap<Vec<u32>, usize>,
    constant: usize,
    /// Slot order sorted by total degree, so divisors are solved in order.
    order: Vec<usize>,
    /// (right operand, destination) pairs indexed by the left operand.
    sums: Vec<Vec<(usize, usize)>>,
    /// Highest total degree present.
    degree: u32,
}

impl JetAlgebra {
    /// Builds the algebra for a list of multi-indices.
    pub fn new(indices: &[Vec<u32>]) -> Result<Self, String> {
        if indices.is_empty() {
            return Err("dualize needs at least one multi-index".to_owned());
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
        for index in indices {
            index
                .iter()
                .try_fold(0i32, |degree, &entry| {
                    degree.checked_add(i32::try_from(entry).ok()?)
                })
                .ok_or("jet total degree overflow")?;
        }
        let requested = indices.len();
        let mut indices = indices.to_vec();
        let mut cursor = 0;
        while cursor < indices.len() {
            symrs_core::check_cancelled().map_err(|e| e.to_string())?;
            let index = indices[cursor].clone();
            for (dim, entry) in index.iter().enumerate() {
                if *entry != 0 {
                    let mut predecessor = index.clone();
                    predecessor[dim] -= 1;
                    if let std::collections::hash_map::Entry::Vacant(slot) =
                        slots.entry(predecessor.clone())
                    {
                        indices.try_reserve(1).map_err(|error| error.to_string())?;
                        slot.insert(indices.len());
                        indices.push(predecessor);
                    }
                }
            }
            cursor += 1;
        }
        let mut order = (0..indices.len()).collect::<Vec<_>>();
        order.sort_by_key(|slot| (total_degree(&indices[*slot]), *slot));
        let degree = order.last().map_or(0, |&i| total_degree(&indices[i]));
        // Store only admissible products. High-dimensional first-order jets
        // have linear support even though their Cartesian product is quadratic.
        let mut sums = vec![Vec::new(); indices.len()];
        let mut combined = vec![0; indices[0].len()];
        for (left, index) in indices.iter().enumerate() {
            symrs_core::check_cancelled().map_err(|e| e.to_string())?;
            let remaining = degree - total_degree(index);
            for &right in &order {
                if total_degree(&indices[right]) > remaining {
                    break;
                }
                for ((entry, a), b) in combined.iter_mut().zip(index).zip(&indices[right]) {
                    *entry = a + b;
                }
                if let Some(&sum) = slots.get(&combined) {
                    sums[left].push((right, sum));
                }
            }
            sums[left].sort_unstable();
        }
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

    pub fn width(&self) -> usize {
        self.requested
    }

    /// Expands a packed input row into one jet per variable.
    fn pack(&self, values: &[f64], variables: usize) -> Result<Vec<Jet>, String> {
        let width = self.requested;
        let expected = variables.checked_mul(width).ok_or("jet input overflow")?;
        if values.len() != expected {
            return Err(format!(
                "dual evaluator expects {} values per point but received {}",
                expected,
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

    fn scale(&self, value: &[f64], factor: f64) -> Jet {
        value.iter().map(|entry| entry * factor).collect()
    }

    fn multiply(&self, left: &[f64], right: &[f64]) -> Jet {
        let mut product = self.zero();
        for (a, left_value) in left.iter().enumerate() {
            if *left_value == 0.0 {
                continue;
            }
            for &(b, sum) in &self.sums[a] {
                product[sum] += left_value * right[b];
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
    fn power(&self, base: &[f64], exponent: &[f64], branch: PowerBranch) -> Result<Jet, String> {
        let value = base[self.constant];
        if value == 0.0 {
            return Err("non-integral jet power requires a nonzero base".to_owned());
        }
        let (logarithm, sign) = if value > 0.0 {
            (self.compose(Func::Log, base)?, 1.0)
        } else {
            let sign = branch
                .negative_sign()
                .ok_or_else(|| "jet power has no real branch".to_owned())?;
            (
                self.compose(Func::Log, &self.scale(base, -1.0))?,
                f64::from(sign),
            )
        };
        Ok(self.scale(
            &self.compose(Func::Exp, &self.multiply(&logarithm, exponent))?,
            sign,
        ))
    }

    fn compose(&self, function: Func, value: &[f64]) -> Result<Jet, String> {
        match function {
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
            symrs_core::check_cancelled().map_err(|e| e.to_string())?;
            for (slot, entry) in power.iter().enumerate() {
                result[slot] += coefficient * entry;
            }
            power = self.multiply(&power, &delta);
        }
        Ok(result)
    }

    fn inverse_hyperbolic_coefficients(
        &self,
        function: Func,
        argument: f64,
    ) -> Result<Vec<f64>, String> {
        let (q0, q1_half, q2, power, first) = match function {
            Func::ArcSinh => {
                let radius = argument.hypot(1.0);
                (radius * radius, argument, 1.0, -0.5, radius.recip())
            }
            Func::ArcCosh if argument > 1.0 => {
                let radius = (argument - 1.0).sqrt() * (argument + 1.0).sqrt();
                (
                    (argument - 1.0) * (argument + 1.0),
                    argument,
                    1.0,
                    -0.5,
                    radius.recip(),
                )
            }
            Func::ArcTanh | Func::ArcCoth
                if (function == Func::ArcTanh && argument.abs() < 1.0)
                    || (function == Func::ArcCoth && argument.abs() > 1.0) =>
            {
                let q0 = (1.0 - argument) * (1.0 + argument);
                (q0, -argument, -1.0, -1.0, q0.recip())
            }
            _ => {
                return Err(format!(
                    "{} has no real analytic jet at {argument}",
                    function.name()
                ));
            }
        };
        let mut coefficients = vec![super::execute::apply(function, argument)?];
        // The derivative g satisfies q*g' = power*q'*g for a quadratic q.
        let (mut previous, mut current) = (0.0, first);
        for n in 0..self.degree {
            let k = f64::from(n);
            coefficients.push(current / (k + 1.0));
            let next = ((power - k) * (2.0 * (q1_half / q0)) * current
                + (2.0 * power - k + 1.0) * (q2 / q0) * previous)
                / (k + 1.0);
            (previous, current) = (current, next);
        }
        Ok(coefficients)
    }

    fn taylor_coefficients(&self, function: Func, argument: f64) -> Result<Vec<f64>, String> {
        let count = self.degree as usize + 1;
        let mut coefficients = Vec::with_capacity(count);
        match function {
            Func::Exp => {
                let mut coefficient = argument.exp();
                coefficients.push(coefficient);
                for n in 1..=self.degree {
                    coefficient /= f64::from(n);
                    coefficients.push(coefficient);
                }
            }
            Func::Sin | Func::Cos | Func::Sinh | Func::Cosh => {
                // y'' = ±y, so the two parity streams advance independently.
                let (mut current, mut next, sign) = match function {
                    Func::Sin => (argument.sin(), argument.cos(), -1.0),
                    Func::Cos => (argument.cos(), -argument.sin(), -1.0),
                    Func::Sinh => (argument.sinh(), argument.cosh(), 1.0),
                    Func::Cosh => (argument.cosh(), argument.sinh(), 1.0),
                    _ => unreachable!(),
                };
                for n in 0..=self.degree {
                    coefficients.push(current);
                    let k = f64::from(n);
                    (current, next) = (next, sign * current / ((k + 1.0) * (k + 2.0)));
                }
            }
            Func::Tan | Func::Tanh => {
                // y' = 1 ± y². Seed sech² directly: 1 - tanh² rounds to zero
                // long before the derivative underflows.
                let (value, first, sign) = if function == Func::Tanh {
                    let tail = (-argument.abs()).exp();
                    let sech = 2.0 * tail / (1.0 + tail * tail);
                    (argument.tanh(), sech * sech, -1.0)
                } else {
                    (argument.tan(), argument.cos().recip().powi(2), 1.0)
                };
                coefficients.push(value);
                if self.degree > 0 {
                    coefficients.push(first);
                }
                for n in 2..=self.degree {
                    symrs_core::check_cancelled().map_err(|e| e.to_string())?;
                    let square = coefficients
                        .iter()
                        .zip(coefficients.iter().rev())
                        .map(|(a, b)| a * b)
                        .sum::<f64>();
                    coefficients.push(sign * square / f64::from(n));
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
                // On either side of zero, d log|x| / dx = 1/x.
                let mut coefficient = argument.recip();
                for n in 1..=self.degree {
                    coefficients.push(coefficient);
                    let k = f64::from(n);
                    coefficient = -coefficient * (k / (k + 1.0)) / argument;
                }
            }
            Func::Sqrt => {
                if argument <= 0.0 {
                    return Err("square root of a non-positive jet constant term".to_owned());
                }
                let mut coefficient = argument.sqrt();
                coefficients.push(coefficient);
                for n in 1..=self.degree {
                    let k = f64::from(n);
                    coefficient = coefficient * ((1.5 - k) / k) / argument;
                    coefficients.push(coefficient);
                }
            }
            Func::ArcSinh | Func::ArcCosh | Func::ArcTanh | Func::ArcCoth => {
                return self.inverse_hyperbolic_coefficients(function, argument);
            }
            Func::Abs | Func::ArcTan | Func::ArcSin | Func::ArcCos => {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_closure_handles_high_degree_and_many_slots() {
        let algebra = JetAlgebra::new(&[vec![0], vec![257]]).unwrap();
        assert_eq!(algebra.indices.len(), 258);
        let x = algebra.pack(&[2.0, 1.0], 1).unwrap();
        assert_eq!(&algebra.multiply(&x[0], &x[0])[..2], &[4.0, 4.0]);
        assert!(JetAlgebra::new(&[vec![0], vec![u32::MAX]]).is_err());
    }

    #[test]
    fn log_abs_uses_the_signed_argument_for_derivatives() {
        let algebra = JetAlgebra::new(&[vec![0], vec![1], vec![2], vec![3]]).unwrap();
        let x = [-2.0, 1.0, 0.0, 0.0];
        let y = algebra.compose(Func::LogAbs, &x).unwrap();
        assert_eq!(y, [2.0_f64.ln(), -0.5, -0.125, -1.0 / 24.0]);
        assert!(algebra.compose(Func::Log, &x).is_err());
        assert!(
            algebra
                .compose(Func::LogAbs, &[0.0, 1.0, 0.0, 0.0])
                .is_err()
        );
    }

    #[test]
    fn normalized_coefficients_survive_factorial_overflow() {
        let algebra = JetAlgebra::new(&[vec![0], vec![1], vec![171], vec![172]]).unwrap();
        let x = algebra.pack(&[0.0, 1.0, 0.0, 0.0], 1).unwrap();
        let odd = 8.057_900_396_443_12e-310;
        let even = 4.684_825_811_886e-312;
        for (function, slot, expected) in [
            (Func::Exp, 2, odd),
            (Func::Sin, 2, -odd),
            (Func::Cos, 3, even),
            (Func::Sinh, 2, odd),
            (Func::Cosh, 3, even),
        ] {
            let actual = algebra.compose(function, &x[0]).unwrap()[slot];
            assert!(
                (actual / expected - 1.0).abs() < 2e-12,
                "{function:?}: {actual:e}"
            );
        }
    }

    #[test]
    fn large_log_and_sqrt_centers_preserve_second_order_terms() {
        let algebra = JetAlgebra::new(&[vec![0], vec![1], vec![2]]).unwrap();
        let log = algebra.compose(Func::Log, &[1e155, 1.0, 0.0]).unwrap();
        let sqrt = algebra.compose(Func::Sqrt, &[1e160, 1.0, 0.0]).unwrap();
        assert!((log[2] / -5e-311 - 1.0).abs() < 1e-12);
        assert!((sqrt[2] / -1.25e-241 - 1.0).abs() < 1e-12);
    }

    #[test]
    fn tangent_series_have_opposite_cubic_coefficients() {
        let algebra = JetAlgebra::new(&[vec![0], vec![1], vec![2], vec![3]]).unwrap();
        let x = [0.0, 1.0, 0.0, 0.0];
        assert_eq!(
            algebra.compose(Func::Tan, &x).unwrap(),
            [0.0, 1.0, 0.0, 1.0 / 3.0]
        );
        assert_eq!(
            algebra.compose(Func::Tanh, &x).unwrap(),
            [0.0, 1.0, 0.0, -1.0 / 3.0]
        );
    }

    #[test]
    fn tanh_saturates_without_losing_representable_derivatives() {
        let algebra = JetAlgebra::new(&[vec![0], vec![1], vec![2]]).unwrap();
        for sign in [-1.0, 1.0] {
            let saturated = algebra
                .compose(Func::Tanh, &[sign * 1000.0, 1.0, 0.0])
                .unwrap();
            assert_eq!(saturated, [sign, 0.0, 0.0]);
            let y = algebra
                .compose(Func::Tanh, &[sign * 20.0, 1.0, 0.0])
                .unwrap();
            let slope = 20.0_f64.cosh().recip().powi(2);
            assert!((y[1] / slope - 1.0).abs() < 1e-14);
            assert!((y[2] / slope + sign).abs() < 1e-14);
        }
    }

    #[test]
    fn jet_derivatives_for_inverse_hyperbolic_functions() {
        let algebra = JetAlgebra::new(&[vec![0], vec![1], vec![2]]).unwrap();
        let x = |v: f64| vec![v, 1.0, 0.0];

        let asinh = algebra.compose(Func::ArcSinh, &x(0.75)).unwrap();
        let d1 = 1.0 / (1.0_f64 + 0.75 * 0.75).sqrt();
        let d2 = -0.75 / (1.0_f64 + 0.75 * 0.75).powf(1.5);
        assert!((asinh[0] - 0.75_f64.asinh()).abs() < 1e-12);
        assert!((asinh[1] - d1).abs() < 1e-12);
        assert!((asinh[2] - 0.5 * d2).abs() < 1e-12);

        let asinh_neg = algebra.compose(Func::ArcSinh, &x(-0.75)).unwrap();
        assert!((asinh_neg[0] + asinh[0]).abs() < 1e-12);
        assert!((asinh_neg[1] - asinh[1]).abs() < 1e-12);
        assert!((asinh_neg[2] + asinh[2]).abs() < 1e-12);

        let acosh = algebra.compose(Func::ArcCosh, &x(1.25)).unwrap();
        let d1 = 1.0 / (1.25_f64 * 1.25 - 1.0).sqrt();
        let d2 = -1.25 / (1.25_f64 * 1.25 - 1.0).powf(1.5);
        assert!((acosh[0] - 1.25_f64.acosh()).abs() < 1e-12);
        assert!((acosh[1] - d1).abs() < 1e-12);
        assert!((acosh[2] - 0.5 * d2).abs() < 1e-12);

        let atanh = algebra.compose(Func::ArcTanh, &x(0.8)).unwrap();
        let d1 = 1.0 / (1.0 - 0.8 * 0.8);
        let d2 = 2.0 * 0.8 / (1.0_f64 - 0.8 * 0.8).powi(2);
        assert!((atanh[0] - 0.8_f64.atanh()).abs() < 1e-12);
        assert!((atanh[1] - d1).abs() < 1e-12);
        assert!((atanh[2] - 0.5 * d2).abs() < 1e-12);

        let acoth = algebra.compose(Func::ArcCoth, &x(1.25)).unwrap();
        let d1 = 1.0 / (1.0 - 1.25 * 1.25);
        let d2 = 2.0 * 1.25 / (1.0_f64 - 1.25 * 1.25).powi(2);
        assert!((acoth[0] - (1.0 / 1.25_f64).atanh()).abs() < 1e-12);
        assert!((acoth[1] - d1).abs() < 1e-12);
        assert!((acoth[2] - 0.5 * d2).abs() < 1e-12);
    }
}
