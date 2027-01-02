use std::fmt::Write as _;

use num_rational::BigRational;
use num_traits::One as _;

#[derive(Clone, Copy)]
pub(super) enum Dialect {
    Lean,
    Coq,
    Isabelle,
}

impl Dialect {
    pub(super) fn rational(self, value: &BigRational) -> String {
        let ty = match self {
            Self::Lean => "ℝ",
            Self::Coq => "R",
            Self::Isabelle => "real",
        };
        let numerator = value.numer();
        let scalar = match self {
            Self::Lean => format!("({numerator} : {ty})"),
            Self::Isabelle => format!("({numerator} :: {ty})"),
            Self::Coq => format!("({numerator})%R"),
        };
        if value.denom().is_one() {
            scalar
        } else {
            format!("({scalar} / {})", value.denom())
        }
    }

    pub(super) fn relation(self, left: &str, relation: Relation, right: &str) -> String {
        let op = match (self, relation) {
            (_, Relation::Eq) => "=",
            (Self::Lean, Relation::Ne) => "≠",
            (Self::Coq, Relation::Ne) => "<>",
            (Self::Isabelle, Relation::Ne) => r"\<noteq>",
            (_, Relation::Lt) => "<",
            (Self::Lean, Relation::Le) => "≤",
            (Self::Coq, Relation::Le) => "<=",
            (Self::Isabelle, Relation::Le) => r"\<le>",
        };
        format!("{left} {op} {right}")
    }

    pub(super) fn conjunction(self, statements: &[String]) -> String {
        let and = match self {
            Self::Lean => " ∧ ",
            Self::Coq => r" /\ ",
            Self::Isabelle => r" \<and> ",
        };
        if statements.is_empty() {
            "True".into()
        } else {
            statements.join(and)
        }
    }

    pub(super) fn exists(self, variables: &[String], goal: &str) -> String {
        if variables.is_empty() {
            return goal.into();
        }
        let variables = variables.join(" ");
        match self {
            Self::Lean => format!("∃ ({variables} : ℝ), {goal}"),
            Self::Coq => format!("exists ({variables} : R), {goal}"),
            Self::Isabelle => format!(r"\<exists>{variables} :: real. {goal}"),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum Relation {
    Eq,
    Ne,
    Lt,
    Le,
}

pub(super) struct Script {
    dialect: Dialect,
    source: String,
}

impl Script {
    pub(super) fn new(dialect: Dialect) -> Self {
        let header = match dialect {
            Dialect::Lean => "import Mathlib\n\n",
            Dialect::Coq => {
                "From Coq Require Import Reals QArith Psatz Ring Field.\nOpen Scope R_scope.\n\n"
            }
            Dialect::Isabelle => {
                "theory Symrs_Certificate\n  imports Complex_Main \"HOL-Library.Sum_of_Squares\"\nbegin\n\n"
            }
        };
        Self {
            dialect,
            source: header.into(),
        }
    }

    pub(super) fn theorem(
        &mut self,
        name: &str,
        variables: &[String],
        assumptions: &[(String, String)],
        goal: &str,
    ) -> Theorem<'_> {
        let vars = variables.join(" ");
        let out = &mut self.source;
        match self.dialect {
            Dialect::Lean => {
                let _ = write!(out, "theorem {name}");
                if !variables.is_empty() {
                    let _ = write!(out, " ({vars} : ℝ)");
                }
                for (id, statement) in assumptions {
                    let _ = write!(out, "\n    ({id} : {statement})");
                }
                let _ = writeln!(out, " : {goal} := by");
            }
            Dialect::Coq => {
                let _ = write!(out, "Theorem {name} : ");
                if !variables.is_empty() {
                    let _ = write!(out, "forall ({vars} : R), ");
                }
                for (_, statement) in assumptions {
                    let _ = write!(out, "\n    ({statement}) -> ");
                }
                let _ = writeln!(out, "{goal}.\nProof.");
                if !variables.is_empty() || !assumptions.is_empty() {
                    out.push_str("  intros");
                    for var in variables {
                        let _ = write!(out, " {var}");
                    }
                    for (id, _) in assumptions {
                        let _ = write!(out, " {id}");
                    }
                    out.push_str(".\n");
                }
            }
            Dialect::Isabelle => {
                let _ = writeln!(out, "theorem {name}:");
                if !variables.is_empty() {
                    let _ = writeln!(out, "  fixes {vars} :: real");
                }
                for (i, (id, statement)) in assumptions.iter().enumerate() {
                    let keyword = if i == 0 { "assumes" } else { "    and" };
                    let _ = writeln!(out, "  {keyword} {id}: \"{statement}\"");
                }
                let _ = writeln!(out, "  shows \"{goal}\"\nproof -");
            }
        }
        Theorem {
            dialect: self.dialect,
            out,
        }
    }

    pub(super) fn finish(mut self) -> String {
        if matches!(self.dialect, Dialect::Isabelle) {
            self.source.push_str("end\n");
        }
        self.source
    }
}

pub(super) struct Theorem<'a> {
    dialect: Dialect,
    out: &'a mut String,
}

pub(super) enum Rule<'a> {
    Ring,
    Field(&'a [String]),
    Number,
    Square(&'a str),
    AddNonnegative(&'a str, &'a str),
    MulNonnegative(&'a str, &'a str),
    VanishingProduct(&'a str, &'a str),
    VanishingSum(&'a str, &'a str),
    Contradiction(&'a str),
    PositiveIdentity {
        fact: &'a str,
        expression: &'a str,
        zeros: &'a str,
    },
    Witness(&'a [String]),
}

impl Theorem<'_> {
    pub(super) fn have(&mut self, name: &str, statement: &str, rule: Rule<'_>) {
        let tactic = self.tactic(rule);
        let out = &mut self.out;
        match self.dialect {
            Dialect::Lean => {
                let _ = writeln!(out, "  have {name} : {statement} := by\n    {tactic}");
            }
            Dialect::Coq => {
                let _ = writeln!(out, "  assert ({name} : {statement}) by ({tactic}).");
            }
            Dialect::Isabelle => {
                let _ = writeln!(out, "  have {name}: \"{statement}\" {tactic}");
            }
        }
    }

    pub(super) fn conclude(self, rule: Rule<'_>) {
        let tactic = self.tactic(rule);
        let out = self.out;
        match self.dialect {
            Dialect::Lean => {
                let _ = writeln!(out, "  {tactic}\n");
            }
            Dialect::Coq => {
                let _ = writeln!(out, "  {tactic}.\nQed.\n");
            }
            Dialect::Isabelle => {
                let _ = writeln!(out, "  show ?thesis {tactic}\nqed\n");
            }
        }
    }

    fn tactic(&self, rule: Rule<'_>) -> String {
        match self.dialect {
            Dialect::Lean => lean_tactic(rule),
            Dialect::Coq => coq_tactic(rule),
            Dialect::Isabelle => isabelle_tactic(rule),
        }
    }
}

fn lean_tactic(rule: Rule<'_>) -> String {
    match rule {
        Rule::Ring => "ring".into(),
        Rule::Field(h) => format!("field_simp [{}] <;> ring", h.join(", ")),
        Rule::Number => "norm_num".into(),
        Rule::Square(term) => format!("exact sq_nonneg {term}"),
        Rule::AddNonnegative(a, b) => format!("exact add_nonneg {a} {b}"),
        Rule::MulNonnegative(a, b) => format!("exact mul_nonneg {a} {b}"),
        Rule::VanishingProduct(value, premise) => {
            format!("exact (congrArg (fun z : ℝ => {value} * z) {premise}).trans (mul_zero _)")
        }
        Rule::VanishingSum(a, b) => format!("exact (congrArg₂ (· + ·) {a} {b}).trans (add_zero _)"),
        Rule::Contradiction(zeros) => {
            format!("have impossible := {zeros}.symm.trans h_identity; norm_num at impossible")
        }
        Rule::PositiveIdentity { fact, zeros, .. } => {
            format!("linarith only [h_identity, {zeros}, {fact}]")
        }
        Rule::Witness([]) => "norm_num".into(),
        Rule::Witness(values) => format!("refine ⟨{}, ?_⟩; norm_num", values.join(", ")),
    }
}

fn coq_tactic(rule: Rule<'_>) -> String {
    match rule {
        Rule::Ring => "field; try nra".into(),
        Rule::Field(_) => "field; intuition (auto with real; nra)".into(),
        Rule::Number | Rule::Square(_) => "nra".into(),
        Rule::AddNonnegative(a, b) => format!("exact (Rplus_le_le_0_compat _ _ {a} {b})"),
        Rule::MulNonnegative(a, b) => format!("exact (Rmult_le_pos _ _ {a} {b})"),
        Rule::VanishingProduct(value, premise) => format!(
            "exact (eq_trans (f_equal (fun z : R => {value} * z) {premise}) (Rmult_0_r {value}))"
        ),
        Rule::VanishingSum(a, b) => {
            format!("exact (eq_trans (f_equal2 Rplus {a} {b}) (Rplus_0_r 0))")
        }
        Rule::Contradiction(zeros) => {
            format!("pose proof (eq_trans (eq_sym {zeros}) h_identity) as impossible; lra")
        }
        Rule::PositiveIdentity {
            fact,
            expression,
            zeros,
        } => format!(
            "exact (eq_ind_r (fun value : R => 0 <= value) {fact} (eq_trans h_identity (eq_trans (f_equal (fun value : R => {expression} + value) {zeros}) (Rplus_0_r {expression}))))"
        ),
        Rule::Witness(values) => {
            let mut proof = String::new();
            for value in values {
                let _ = write!(proof, "exists {value}.\n  ");
            }
            proof.push_str(
                r"repeat match goal with |- _ /\ _ => split end; first [ exact I | nra ]",
            );
            proof
        }
    }
}

fn isabelle_tactic(rule: Rule<'_>) -> String {
    match rule {
        Rule::Ring => "by (simp add: field_simps; algebra)".into(),
        Rule::Field([]) => "by (simp add: field_simps; algebra)".into(),
        Rule::Field(h) => format!("using {} by (simp add: field_simps; algebra)", h.join(" ")),
        Rule::Number => "by (simp add: divide_simps; sos)".into(),
        Rule::Square(_) => "by (simp add: zero_le_power)".into(),
        Rule::AddNonnegative(a, b) => format!("by (rule add_nonneg_nonneg[OF {a} {b}])"),
        Rule::MulNonnegative(a, b) => format!("by (rule mult_nonneg_nonneg[OF {a} {b}])"),
        Rule::VanishingProduct(_, premise) => format!("using {premise} by (metis mult_zero_right)"),
        Rule::VanishingSum(a, b) => format!("using {a} {b} by (metis add.right_neutral)"),
        Rule::Contradiction(zeros) => format!("using h_identity {zeros} by (metis zero_neq_one)"),
        Rule::PositiveIdentity { fact, zeros, .. } => {
            format!("using h_identity {zeros} {fact} by (metis add.right_neutral)")
        }
        Rule::Witness(values) => {
            let mut proof = String::new();
            for value in values {
                let _ = write!(proof, "apply (rule exI[where x=\"{value}\"])\n    ");
            }
            proof.push_str("by (simp add: divide_simps power_numeral; sos)");
            proof
        }
    }
}
