//! Alethe-style refutations of conjunctive nonlinear real arithmetic.
//!
//! A conflict refutes one atom at a sample. A cover lifts its premises over
//! the next real coordinate: each premise applies on the section or sector
//! around its sample cut out by its own support. The sign-invariant lower
//! support is projected from the **union** of premise supports, so roots of
//! different premises cannot cross unnoticed. This transports the entire
//! covering over the connected lower cell, not just individual conflicts.
//!
//! JSON `constraints` are `[sparse_polynomial, relation]` pairs comparing
//! with zero (`eq`, `ne`, `lt`, `le`, `gt`, `ge`). In `steps`, `conflict`
//! cites an `atom`; `cover` supplies a `projection` and `cells`. Each cell
//! has a `premise` step index, a `sample` (a `rational` or the `root` of a
//! univariate `polynomial` using local slot zero), and `signs` (-1, 0, 1)
//! for the cited atom or projection factors in order. All indices start at
//! zero and distinct real roots are numbered from left to right.

mod codec;
mod prove;
mod replay;

use std::collections::HashSet;

use num_traits::Signed;
use symrs::math::real_geometry::CadLimits;
use symrs::math::real_geometry::calc::cover::Cell;
use symrs::math::real_geometry::formula::{PolyConstraint, RealFormula, RelationOp};
use symrs::math::solving::real_algebraic::RealAlgebraicLimits;
use symrs::{Polynomial, RealAlgebraic, Symbol};

use super::{CertificateError::InvalidWitness, Rational, Result, SparsePolynomial};
use crate::nlsat::{NlsatLimits, fiber, projection};

const EXACT: RealAlgebraicLimits = RealAlgebraicLimits::unbounded();
type Point = [(Symbol, RealAlgebraic)];

/// A real-unsatisfiability claim and a flat tree of inference steps.
/// The last step concludes the proof. Each other step is used once, by a
/// later step, in the sample context determined by that path from the root.
#[derive(Clone, Debug, PartialEq)]
pub struct CellCover {
    constraints: Vec<Atom>,
    steps: Vec<Step>,
}

#[derive(Clone, Debug, PartialEq)]
struct Atom(SparsePolynomial, RelationOp);

#[derive(Clone, Debug, PartialEq)]
enum Step {
    Conflict {
        atom: usize,
    },
    Cover {
        projection: Vec<SparsePolynomial>,
        cells: Vec<Branch>,
    },
}

#[derive(Clone, Debug, PartialEq)]
struct Branch {
    premise: usize,
    sample: Sample,
    signs: Vec<i32>,
}

#[derive(Clone, Debug, PartialEq)]
enum Sample {
    Rational(Rational),
    // Local variable zero; distinct real roots in increasing order from zero.
    Root {
        polynomial: SparsePolynomial,
        root: usize,
    },
}

impl CellCover {
    /// The conjunction refuted by this proof, in input order. Compare it to
    /// the intended claim before relying on an externally supplied proof.
    pub fn constraints(&self, variables: &[Symbol]) -> Result<Vec<PolyConstraint>> {
        super::sparse::variable_slots(variables)?;
        self.constraints
            .iter()
            .map(|Atom(polynomial, relation)| {
                symrs_core::check_cancelled()?;
                Ok(PolyConstraint::new(
                    polynomial.to_polynomial(variables)?,
                    *relation,
                ))
            })
            .collect()
    }
}

#[derive(Default)]
struct Kernel {
    fibers: fiber::Cache,
    projection: projection::Cache,
}

impl Kernel {
    fn cell(
        &mut self,
        support: &[Polynomial],
        axis: &Symbol,
        prefix: &Point,
        sample: &RealAlgebraic,
    ) -> Result<Cell> {
        let roots = support
            .iter()
            .map(|p| self.fibers.roots(p, axis, prefix, NlsatLimits::unbounded()))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(Cell::around(
            sample,
            roots.iter().map(AsRef::as_ref),
            EXACT,
        )?)
    }

    fn project(
        &mut self,
        support: &[Polynomial],
        axis: &Symbol,
        prefix: &Point,
    ) -> Result<Vec<Polynomial>> {
        if prefix.is_empty() {
            return Ok(Vec::new());
        }
        let factors = self
            .projection
            .project(support, axis, prefix, NlsatLimits::unbounded())?;
        // Reversing a cached pair can flip the resultant. The proof must not
        // depend on cache history (search and replay visit different orders).
        let mut seen = HashSet::new();
        let mut lower = Vec::new();
        for p in factors {
            symrs_core::check_cancelled()?;
            let negative = p.terms().next_back().is_some_and(|(_, c)| c.is_negative());
            let factor = if negative { -p } else { p };
            if seen.insert(factor.clone()) {
                lower.push(factor);
            }
        }
        Ok(lower)
    }
}

fn encode(factors: &[Polynomial], variables: &[Symbol]) -> Result<Vec<SparsePolynomial>> {
    factors
        .iter()
        .map(|p| SparsePolynomial::from_polynomial(p, variables))
        .collect()
}

fn holds(atom: &PolyConstraint, point: &Point) -> Result<bool> {
    Ok(RealFormula::Atom(atom.clone()).evaluate(point, CadLimits::unbounded())?)
}

#[cfg(test)]
mod tests;
