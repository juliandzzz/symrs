//! Export only data and the claim. Lean computes both sides, including the S-polynomials.

use symrs::Symbol;
use symrs_core::check_cancelled;

use super::{IdealWitness, Result, SparsePolynomial, powers};

impl IdealWitness {
    /// Emits a self-contained Lean 4 module proving the concrete cofactor checks
    /// by kernel reduction. The general Buchberger criterion is not formalized here.
    ///
    /// # Errors
    /// Returns the same errors as [`Self::verify`] or a cancellation during export.
    pub fn to_lean4(&self, variables: &[Symbol]) -> Result<String> {
        self.verify(variables)?;
        let width = variables.len();
        let mut source = String::from(include_str!("Replay.lean"));
        let poly = |p: &SparsePolynomial| {
            list(&p.0, |term| {
                let exps = numbers(&powers(term, width))?;
                let c = &term.c.0;
                Ok(format!("({exps}, ({} / {}))", c.numer(), c.denom()))
            })
        };
        let mut define = |name: &str, polys: &[SparsePolynomial]| -> Result<()> {
            let data = list(polys, poly)?;
            source.push_str(&format!("\ndef {name} : List Poly := {data}\n"));
            Ok(())
        };
        define("pool", self.cofactors())?;
        let claim = match self {
            Self::Membership {
                generators,
                target,
                row,
                ..
            } => {
                define("generators", generators)?;
                format!(
                    "membership {width} generators pool {} {}",
                    poly(target)?,
                    numbers(row)?
                )
            }
            Self::Radical {
                generators,
                target,
                power,
                row,
                ..
            } => {
                define("generators", generators)?;
                format!(
                    "radical {width} generators pool {} {power} {}",
                    poly(target)?,
                    numbers(row)?
                )
            }
            Self::Nullstellensatz {
                generators, row, ..
            } => {
                define("generators", generators)?;
                format!("nullstellensatz {width} generators pool {}", numbers(row)?)
            }
            Self::Equality {
                left,
                right,
                left_in_right,
                right_in_left,
                ..
            } => {
                define("lhs", left)?;
                define("rhs", right)?;
                format!(
                    "equalIdeals {width} lhs rhs pool {} {}",
                    rows(left_in_right)?,
                    rows(right_in_left)?
                )
            }
            Self::Groebner {
                basis,
                order,
                pairs,
                ..
            } => {
                define("basis", basis)?;
                format!(
                    "groebner {width} .{} basis pool {}",
                    order.name(),
                    rows(pairs)?
                )
            }
        };
        source.push_str(&format!(
            "\ntheorem symrs_ideal : {claim} = true := by decide +kernel\n"
        ));
        Ok(source)
    }
}

fn rows(indices: &[Vec<usize>]) -> Result<String> {
    list(indices, |row| numbers(row))
}

fn numbers<T: ToString>(values: &[T]) -> Result<String> {
    list(values, |v| Ok(v.to_string()))
}

fn list<T>(values: &[T], render: impl Fn(&T) -> Result<String>) -> Result<String> {
    let mut text = String::from("[");
    for (i, value) in values.iter().enumerate() {
        check_cancelled()?;
        if i != 0 {
            text.push_str(", ");
        }
        text.push_str(&render(value)?);
    }
    text.push(']');
    Ok(text)
}
