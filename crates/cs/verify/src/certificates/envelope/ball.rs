//! Exact rational interval replay, independent of the producer’s binary rounding grid.

use std::collections::BTreeMap;

use num_rational::BigRational as Q;
use num_traits::Zero;
use symrs::io::json::{Json, JsonCodec};
use symrs::{Polynomial, Symbol};
use symrs_algebra::ball::RealBall;

use super::{CertificateError, Result, SparsePolynomial, validate_rational};

/// `polynomial(inputs) ⊆ bounds` on a closed box in witness variable order.
/// Endpoints are stored exactly, so no ambient machine precision is trusted.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BallWitness {
    pub polynomial: SparsePolynomial,
    pub inputs: Vec<(Q, Q)>,
    pub bounds: (Q, Q),
}

impl BallWitness {
    /// Bind an external RealBall result to a polynomial and its input box.
    pub fn from_balls(
        polynomial: &Polynomial,
        variables: &[Symbol],
        inputs: &[RealBall],
        output: &RealBall,
    ) -> Result<Self> {
        let proof = Self {
            polynomial: SparsePolynomial::from_polynomial(polynomial, variables)?,
            inputs: inputs.iter().map(|x| (x.lower(), x.upper())).collect(),
            bounds: (output.lower(), output.upper()),
        };
        proof.verify(variables.len())?;
        Ok(proof)
    }

    pub(super) fn to_json_value(&self) -> Json {
        Json::object([
            ("polynomial", self.polynomial.to_json_value()),
            ("inputs", self.inputs.to_json_value()),
            ("bounds", self.bounds.to_json_value()),
        ])
    }

    pub(super) fn decode(value: &Json) -> Result<Self> {
        let [polynomial, inputs, bounds] = value.fields(["polynomial", "inputs", "bounds"])?;
        Ok(Self {
            polynomial: SparsePolynomial::from_json_value(polynomial)?,
            inputs: Vec::from_json_value(inputs)?,
            bounds: <(Q, Q)>::from_json_value(bounds)?,
        })
    }

    pub(super) fn verify(&self, width: usize) -> Result<()> {
        if self.inputs.len() != width {
            return Err(CertificateError::ConstraintCount);
        }
        self.polynomial.validate(width)?;
        for (lo, hi) in self.inputs.iter().chain([&self.bounds]) {
            symrs_core::check_cancelled()?;
            validate_rational(lo)?;
            validate_rational(hi)?;
            if lo > hi {
                return Err(CertificateError::InvalidWitness("inverted interval"));
            }
        }
        let trace = self.trace()?;
        let value = &trace.steps[trace.sum];
        if self.bounds.0 > value.lo || value.hi > self.bounds.1 {
            return Err(CertificateError::InvalidWitness("insufficient enclosure"));
        }
        Ok(())
    }

    pub(super) fn trace(&self) -> Result<Trace> {
        let mut trace = Trace {
            steps: self
                .inputs
                .iter()
                .map(|(lo, hi)| Step {
                    op: Op::Input,
                    lo: lo.clone(),
                    hi: hi.clone(),
                })
                .collect(),
            sum: 0,
        };
        trace.sum = trace.constant(Q::zero());
        let mut cache = BTreeMap::new();
        for term in &self.polynomial.0 {
            symrs_core::check_cancelled()?;
            let mut product = trace.constant(term.c.0.clone());
            for &(slot, exponent) in &term.e {
                symrs_core::check_cancelled()?;
                let factor = *cache
                    .entry((slot, exponent))
                    .or_insert_with(|| trace.power(slot, exponent));
                product = trace.multiply(product, factor);
            }
            let left = &trace.steps[trace.sum];
            let right = &trace.steps[product];
            trace.sum = trace.push(
                Op::Add(trace.sum, product),
                &left.lo + &right.lo,
                &left.hi + &right.hi,
            );
        }
        Ok(trace)
    }
}

pub(super) struct Trace {
    pub steps: Vec<Step>,
    pub sum: usize,
}
pub(super) struct Step {
    pub op: Op,
    pub lo: Q,
    pub hi: Q,
}
pub(super) enum Op {
    Input,
    Constant,
    Add(usize, usize),
    Mul(usize, usize),
}

impl Trace {
    fn push(&mut self, op: Op, lo: Q, hi: Q) -> usize {
        let id = self.steps.len();
        self.steps.push(Step { op, lo, hi });
        id
    }

    fn constant(&mut self, q: Q) -> usize {
        self.push(Op::Constant, q.clone(), q)
    }

    fn multiply(&mut self, i: usize, j: usize) -> usize {
        let x = &self.steps[i];
        let y = &self.steps[j];
        let corners = [&x.lo * &y.lo, &x.lo * &y.hi, &x.hi * &y.lo, &x.hi * &y.hi];
        let mut lo = corners.iter().min().expect("four products").clone();
        let hi = corners.into_iter().max().expect("four products");
        if i == j && lo < Q::zero() {
            lo = Q::zero();
        }
        self.push(Op::Mul(i, j), lo, hi)
    }

    fn power(&mut self, variable: usize, exponent: u32) -> usize {
        let mut result = variable;
        for bit in (0..exponent.ilog2()).rev() {
            result = self.multiply(result, result);
            if exponent & (1 << bit) != 0 {
                result = self.multiply(result, variable);
            }
        }
        result
    }
}
