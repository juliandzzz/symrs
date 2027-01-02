//! Reconstruct proof terms from indexed data, never from producer-supplied code.

use std::fmt::Write;

use num_rational::BigRational;
use num_traits::Signed;
use symrs::Symbol;
use symrs::math::real_geometry::formula::RelationOp;

use super::ball::{Op, Step};
use super::{BallWitness, CellCover, Result, SparsePolynomial};

pub(super) fn cover(proof: &CellCover, variables: &[Symbol]) -> Result<String> {
    let mut source = String::from("import Mathlib\n\ntheorem symrs_cover");
    for i in 0..variables.len() {
        write!(source, " (z{i} : ℝ)").unwrap();
    }
    for (i, c) in proof.constraints(variables)?.into_iter().enumerate() {
        let (p, r) = c.into_parts();
        let poly = polynomial(&SparsePolynomial::from_polynomial(&p, variables)?);
        let op = match r {
            RelationOp::Eq => "=",
            RelationOp::Ne => "≠",
            RelationOp::Lt => "<",
            RelationOp::Le => "≤",
            RelationOp::Gt => ">",
            RelationOp::Ge => "≥",
        };
        write!(source, " (h{i} : {poly} {op} 0)").unwrap();
    }
    source.push_str(" : False := by\n  nlinarith\n");
    Ok(source)
}

impl BallWitness {
    pub(super) fn to_lean4(&self) -> Result<String> {
        let trace = self.trace()?;
        let mut source = String::from(include_str!("box.lean"));
        source.push_str("\ntheorem symrs_enclosure");
        for (i, (a, b)) in self.inputs.iter().enumerate() {
            write!(
                source,
                " (z{i} : ℝ) (h{i} : {} ≤ z{i} ∧ z{i} ≤ {})",
                q(a),
                q(b)
            )
            .unwrap();
        }
        let p = polynomial(&self.polynomial);
        writeln!(
            source,
            " : {} ≤ {p} ∧ {p} ≤ {} := by",
            q(&self.bounds.0),
            q(&self.bounds.1)
        )
        .unwrap();
        for (i, step) in trace.steps.iter().enumerate() {
            symrs_core::check_cancelled()?;
            write_step(&mut source, &trace.steps, i, step);
        }
        let end = trace.sum;
        let names = (self.inputs.len()..=end)
            .map(|i| format!("z{i}"))
            .collect::<Vec<_>>()
            .join(", ");
        writeln!(
            source,
            "  have identity : {p} = z{end} := by dsimp only [{names}]; ring"
        )
        .unwrap();
        writeln!(source,"  rw [identity]\n  exact ⟨le_trans (by norm_num) h{end}.1, le_trans h{end}.2 (by norm_num)⟩").unwrap();
        Ok(source)
    }
}

fn write_step(out: &mut String, steps: &[Step], i: usize, step: &Step) {
    let (a, b) = (q(&step.lo), q(&step.hi));
    let (expr, proof) = match step.op {
        Op::Input => return,
        Op::Constant => (a.clone(), "⟨le_rfl, le_rfl⟩".into()),
        Op::Add(x, y) => (
            format!("z{x} + z{y}"),
            format!(
                "⟨le_trans (by norm_num) (add_le_add h{x}.1 h{y}.1), le_trans (add_le_add h{x}.2 h{y}.2) (by norm_num)⟩"
            ),
        ),
        Op::Mul(x, y) => {
            let proof = if x == y && steps[x].lo.is_negative() && steps[x].hi.is_positive() {
                let raw = q(&(&steps[x].lo * &steps[x].hi));
                format!(
                    "⟨by simpa only [zero_div] using mul_self_nonneg z{x}, (box_mul (l := {raw}) (u := {b}) h{x} h{y} (by norm_num)).2⟩"
                )
            } else {
                format!("box_mul h{x} h{y} (by norm_num)")
            };
            (format!("z{x} * z{y}"), proof)
        }
    };
    writeln!(
        out,
        "  let z{i} : ℝ := {expr}\n  have h{i} : {a} ≤ z{i} ∧ z{i} ≤ {b} := {proof}"
    )
    .unwrap();
}

fn polynomial(p: &SparsePolynomial) -> String {
    if p.0.is_empty() {
        return "(0 : ℝ)".into();
    }
    let terms =
        p.0.iter()
            .map(|t| {
                let mut term = q(&t.c.0);
                for (i, exp) in &t.e {
                    write!(term, " * z{i} ^ {exp}").unwrap();
                }
                term
            })
            .collect::<Vec<_>>();
    format!("({})", terms.join(" + "))
}

fn q(value: &BigRational) -> String {
    format!("({} / {} : ℝ)", value.numer(), value.denom())
}
