use std::{collections::BTreeMap, fmt::Write};

use num_rational::BigRational;
use num_traits::{One, Signed};
use symrs::Polynomial;

use crate::smt::{Formula, RelationOp, SmtFormula};

use super::syntax::{unquoted_symbol, valid_quoted_symbol};
use super::{Logic, SmtLib2Error, SmtLib2Sort, is_linear};

/// Emits a standalone SMT-LIB 2 script for the conjunction of `formulas`.
///
/// Variables and propositions are declared once, in name order. QF_LIA interprets
/// all arithmetic variables as integers and requires integral affine polynomials.
/// All numbers are emitted exactly, and powers use only standard multiplication
/// and `let`, not a solver-specific power operator.
///
/// # Errors
/// Rejects unsupported logics, nonlinear QF_LRA/QF_LIA formulas, over-nested formulas,
/// and names that cannot be represented faithfully in a single SMT-LIB namespace.
pub fn export_smtlib2(
    formulas: &[SmtFormula],
    logic: &str,
    include_get_model: bool,
) -> Result<String, SmtLib2Error> {
    symrs_core::check_cancelled()?;
    let mut render = Render {
        logic: if logic == "QF_LIA" {
            Logic::Lia
        } else {
            Logic::parse(logic)?
        },
        declarations: BTreeMap::new(),
    };
    let mut assertions = String::new();
    for formula in formulas {
        assertions.push_str("(assert ");
        render.formula(&mut assertions, formula, 0)?;
        assertions.push_str(")\n");
    }
    let mut output = format!("(set-logic {})\n", render.logic.name());
    if include_get_model {
        output.push_str("(set-option :produce-models true)\n");
    }
    for (name, sort) in render.declarations {
        symrs_core::check_cancelled()?;
        output.push_str("(declare-const ");
        symbol(&mut output, name);
        if render.logic == Logic::Lia && sort == SmtLib2Sort::Real {
            output.push_str(" Int)\n");
        } else {
            writeln!(output, " {sort})").expect("writing to String");
        }
    }
    output.push_str(&assertions);
    output.push_str("(check-sat)\n");
    if include_get_model {
        output.push_str("(get-model)\n");
    }
    Ok(output)
}

struct Render<'f> {
    logic: Logic,
    declarations: BTreeMap<&'f str, SmtLib2Sort>,
}

impl<'f> Render<'f> {
    fn formula(
        &mut self,
        out: &mut String,
        formula: &'f Formula,
        depth: usize,
    ) -> Result<(), SmtLib2Error> {
        symrs_core::check_cancelled()?;
        if depth > super::syntax::MAX_NESTING {
            return Err(SmtLib2Error::Nesting);
        }
        match formula {
            Formula::True => out.push_str("true"),
            Formula::False => out.push_str("false"),
            Formula::Prop(name) => {
                self.declare(name, SmtLib2Sort::Bool)?;
                symbol(out, name);
            }
            Formula::Atom(poly, relation) => {
                if self.logic != Logic::Nra && !is_linear(poly) {
                    return Err(SmtLib2Error::Nonlinear);
                }
                if self.logic == Logic::Lia && poly.terms().any(|(_, c)| !c.is_integer()) {
                    return Err(SmtLib2Error::NonintegerCoefficient);
                }
                for var in poly.variables() {
                    self.declare(var.name(), SmtLib2Sort::Real)?;
                }
                let op = match relation {
                    RelationOp::Eq => "(= ",
                    RelationOp::Ne => "(distinct ",
                    RelationOp::Lt => "(< ",
                    RelationOp::Le => "(<= ",
                    RelationOp::Gt => "(> ",
                    RelationOp::Ge => "(>= ",
                };
                out.push_str(op);
                polynomial(out, poly)?;
                out.push_str(" 0)");
            }
            Formula::And(children) | Formula::Or(children) => {
                let disjunction = matches!(formula, Formula::Or(_));
                match children.as_slice() {
                    [] => out.push_str(if disjunction { "false" } else { "true" }),
                    [child] => self.formula(out, child, depth + 1)?,
                    _ => self.application(
                        out,
                        if disjunction { "or" } else { "and" },
                        children,
                        depth,
                    )?,
                }
            }
            Formula::Not(child) => self.application(out, "not", [child.as_ref()], depth)?,
            Formula::Implies(left, right) | Formula::Iff(left, right) => {
                let op = if matches!(formula, Formula::Implies(..)) {
                    "=>"
                } else {
                    "="
                };
                self.application(out, op, [left.as_ref(), right.as_ref()], depth)?;
            }
        }
        Ok(())
    }

    fn application(
        &mut self,
        out: &mut String,
        op: &str,
        children: impl IntoIterator<Item = &'f Formula>,
        depth: usize,
    ) -> Result<(), SmtLib2Error> {
        out.push('(');
        out.push_str(op);
        for child in children {
            out.push(' ');
            self.formula(out, child, depth + 1)?;
        }
        out.push(')');
        Ok(())
    }

    fn declare(&mut self, name: &'f str, sort: SmtLib2Sort) -> Result<(), SmtLib2Error> {
        if !valid_quoted_symbol(name)
            || matches!(
                name,
                "true"
                    | "false"
                    | "not"
                    | "and"
                    | "or"
                    | "xor"
                    | "=>"
                    | "="
                    | "distinct"
                    | "ite"
                    | "+"
                    | "-"
                    | "*"
                    | "/"
                    | "^"
                    | "<"
                    | "<="
                    | ">"
                    | ">="
            )
        {
            return Err(SmtLib2Error::Symbol(name.to_owned()));
        }
        if self
            .declarations
            .insert(name, sort)
            .is_some_and(|prior| prior != sort)
        {
            return Err(SmtLib2Error::SortConflict(name.to_owned()));
        }
        Ok(())
    }
}

fn polynomial(out: &mut String, polynomial: &Polynomial) -> Result<(), SmtLib2Error> {
    let multiple = polynomial.term_count() > 1;
    if polynomial.is_zero() {
        out.push('0');
        return Ok(());
    }
    if multiple {
        out.push_str("(+");
    }
    for (powers, coefficient) in polynomial.terms() {
        symrs_core::check_cancelled()?;
        if multiple {
            out.push(' ');
        }
        let variables = polynomial
            .variables()
            .iter()
            .zip(powers)
            .filter(|&(_, &power)| power != 0);
        let variable_count = variables.clone().count();
        let has_coefficient = variable_count == 0 || !coefficient.is_one();
        let product = variable_count + usize::from(has_coefficient) > 1;
        if product {
            out.push_str("(*");
        }
        if has_coefficient {
            if product {
                out.push(' ');
            }
            rational(out, coefficient);
        }
        for (variable, &power) in variables {
            if product {
                out.push(' ');
            }
            monomial_factor(out, variable.name(), power);
        }
        if product {
            out.push(')');
        }
    }
    if multiple {
        out.push(')');
    }
    Ok(())
}

fn monomial_factor(out: &mut String, name: &str, power: u32) {
    match power {
        1 => symbol(out, name),
        2..=8 => {
            out.push_str("(*");
            for _ in 0..power {
                out.push(' ');
                symbol(out, name);
            }
            out.push(')');
        }
        _ => large_power(out, name, power),
    }
}

fn large_power(out: &mut String, name: &str, power: u32) {
    // The only free name is referenced before any of the generated bindings is in scope.
    let bits = u32::BITS - power.leading_zeros();
    out.push_str("(let ((symrs.pow0 ");
    symbol(out, name);
    out.push_str(")) ");
    for i in 1..bits {
        let previous = i - 1;
        write!(
            out,
            "(let ((symrs.pow{i} (* symrs.pow{previous} symrs.pow{previous}))) "
        )
        .expect("writing to String");
    }
    let product = power.count_ones() > 1;
    if product {
        out.push_str("(*");
    }
    for i in (0..bits).filter(|i| (power >> i) & 1 == 1) {
        if product {
            out.push(' ');
        }
        write!(out, "symrs.pow{i}").expect("writing to String");
    }
    if product {
        out.push(')');
    }
    for _ in 0..bits {
        out.push(')');
    }
}

fn rational(out: &mut String, value: &BigRational) {
    if value.is_negative() {
        out.push_str("(- ");
    }
    let numerator = value.numer().magnitude();
    if value.is_integer() {
        write!(out, "{numerator}").expect("writing to String");
    } else {
        write!(out, "(/ {numerator} {})", value.denom()).expect("writing to String");
    }
    if value.is_negative() {
        out.push(')');
    }
}

fn symbol(out: &mut String, name: &str) {
    if unquoted_symbol(name) {
        out.push_str(name);
    } else {
        out.push('|');
        out.push_str(name);
        out.push('|');
    }
}
