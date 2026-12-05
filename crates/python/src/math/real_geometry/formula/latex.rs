//! LaTeX rendering for first-order real formulas.

use symrs::real_geometry::formula::{RealFormula, RelationOp};

use crate::core::latex::{latex, symbol_latex};

pub(super) fn real_formula_latex(formula: &RealFormula) -> String {
    match formula {
        RealFormula::True => r"\top".to_owned(),
        RealFormula::False => r"\bot".to_owned(),
        RealFormula::Atom(constraint) => {
            let (polynomial, relation) = constraint.clone().into_parts();
            let relation = match relation {
                RelationOp::Eq => "=",
                RelationOp::Ne => r"\ne",
                RelationOp::Lt => "<",
                RelationOp::Le => r"\le",
                RelationOp::Gt => ">",
                RelationOp::Ge => r"\ge",
            };
            format!("{} {relation} 0", latex(&polynomial.to_expr()))
        }
        RealFormula::Not(inner) => format!(r"\neg\left({}\right)", real_formula_latex(inner)),
        RealFormula::And(parts) => connective_latex(parts, r" \land "),
        RealFormula::Or(parts) => connective_latex(parts, r" \lor "),
        RealFormula::Implies(left, right) => format!(
            r"\left({}\right) \Rightarrow \left({}\right)",
            real_formula_latex(left),
            real_formula_latex(right)
        ),
        RealFormula::Exists(symbol, inner) => format!(
            r"\exists {}\colon \left({}\right)",
            symbol_latex(symbol.name()),
            real_formula_latex(inner)
        ),
        RealFormula::ForAll(symbol, inner) => format!(
            r"\forall {}\colon \left({}\right)",
            symbol_latex(symbol.name()),
            real_formula_latex(inner)
        ),
    }
}

fn connective_latex(parts: &[RealFormula], operator: &str) -> String {
    parts
        .iter()
        .map(|part| format!(r"\left({}\right)", real_formula_latex(part)))
        .collect::<Vec<_>>()
        .join(operator)
}
