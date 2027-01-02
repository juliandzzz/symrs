//! Prebuilt inputs for serial and Rayon measurements of formal integration.

use rayon::prelude::*;
use symrs::math::cert::{FormalPrimitive, integrate_formal};
use symrs::math::parse_expr;
use symrs_core::{Expr, Symbol};

pub struct Batch {
    inputs: Vec<Expr>,
    variable: Symbol,
}

pub fn suites() -> [(&'static str, Batch); 2] {
    let mut algebraic = Vec::new();
    let mut transcendental = Vec::new();
    for n in 1..=25 {
        algebraic.extend(
            [
                format!("x^{n} + {n}*x + 1"),
                format!("({n}*x + 2)^5"),
                format!("({n}*x + 1)^-3"),
                format!("2*x*(x^2 + {n})^-1"),
            ]
            .map(|s| parse_expr(&s).expect("algebraic integrand")),
        );
        transcendental.extend(
            [
                format!("sin({n}*x)"),
                format!("exp({n}*x + 1)"),
                format!("x*exp({n}*x^2)"),
                format!("(3*x^2 + {n})*cos(x^3 + {n}*x)"),
            ]
            .map(|s| parse_expr(&s).expect("transcendental integrand")),
        );
    }
    let batch = |inputs| Batch {
        inputs,
        variable: Symbol::new("x"),
    };
    [
        ("Algebraic", batch(algebraic)),
        ("Transcendental", batch(transcendental)),
    ]
}

impl Batch {
    fn solve(&self, input: &Expr) -> FormalPrimitive {
        integrate_formal(input, &self.variable)
            .unwrap_or_else(|error| panic!("unsolved: {input}: {error:?}"))
    }

    pub fn serial(&self) -> Vec<FormalPrimitive> {
        self.inputs.iter().map(|input| self.solve(input)).collect()
    }

    pub fn parallel(&self) -> Vec<FormalPrimitive> {
        self.inputs
            .par_iter()
            .map(|input| self.solve(input))
            .collect()
    }

    pub fn verify(&self, results: &[FormalPrimitive]) {
        assert_eq!(results.len(), self.inputs.len());
        for (input, primitive) in self.inputs.iter().zip(results) {
            assert_eq!(primitive.integrand(), input);
            assert!(primitive.verify(), "certificate replay failed: {input}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::suites;

    #[test]
    fn batches_replay_and_preserve_order_in_parallel() {
        for (_, batch) in suites() {
            let results = batch.serial();
            assert_eq!(results.len(), 100);
            batch.verify(&results);
            assert_eq!(batch.parallel(), results);
        }
    }
}
