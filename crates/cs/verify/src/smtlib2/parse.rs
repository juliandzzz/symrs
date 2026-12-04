use std::collections::btree_map::Entry;

use super::syntax::{Form, Reader};
use super::terms::Lowerer;
use super::{Logic, SmtLib2Error, SmtLib2Script, SmtLib2Sort};

/// Parses a single non-incremental problem with `Real` and `Bool` constants.
///
/// Without `set-logic`, the accepted terms are those of QF_NRA. A script may
/// omit `check-sat` when it is only meant to carry a set of assertions.
/// Decimal and fractional constants are exact. Division is limited to
/// nonzero constant divisors; powers require nonnegative integer exponents.
///
/// # Errors
/// Returns an error for malformed or unsupported commands or terms,
/// sort mismatches, or input exceeding the parser's resource limits.
pub fn parse_smtlib2(script: &str) -> Result<SmtLib2Script, SmtLib2Error> {
    let mut reader = Reader::new(script);
    let mut parser = Problem::default();
    while let Some(command) = reader.next()? {
        parser.command(&command)?;
    }
    Ok(parser.script)
}

#[derive(Default)]
struct Problem {
    script: SmtLib2Script,
    lowerer: Lowerer,
    produce_models: Option<bool>,
    exited: bool,
}

impl Problem {
    fn command(&mut self, form: &Form<'_>) -> Result<(), SmtLib2Error> {
        if self.exited {
            return Err(form.error("unexpected command after exit"));
        }
        let (head, args) = form.call()?;
        let name = head
            .simple()
            .ok_or_else(|| head.error("expected a command name"))?;
        match (name, args) {
            ("set-logic", [logic]) if self.before_constraints() => {
                if self.script.logic.is_some() {
                    return Err(form.error("set-logic may only appear once"));
                }
                self.script.logic = Some(Logic::parse(logic.symbol()?)?);
            }
            ("set-info", [key] | [key, _]) if key.is_keyword() => {}
            ("set-option", [key, value]) if key.keyword() == Some("produce-models") => {
                if !self.before_constraints() {
                    return Err(form.error(
                        "set-option :produce-models must precede declarations and assertions",
                    ));
                }
                self.produce_models = Some(match value.simple() {
                    Some("true") => true,
                    Some("false") => false,
                    _ => return Err(value.error("expected true or false for :produce-models")),
                });
            }
            ("declare-const", [symbol, sort]) if !self.script.check_sat => {
                self.declare(symbol, sort)?;
            }
            ("declare-fun", [symbol, parameters, sort]) if !self.script.check_sat => {
                if !parameters.list()?.is_empty() {
                    return Err(parameters.error("only zero-argument declarations are supported"));
                }
                self.declare(symbol, sort)?;
            }
            ("assert", [term]) if !self.script.check_sat => {
                let formula = self.lowerer.assertion(
                    term,
                    self.script.logic.unwrap_or_default(),
                    &self.script.declarations,
                )?;
                self.script.assertions.push(formula);
            }
            ("check-sat", []) if !self.script.check_sat => self.script.check_sat = true,
            ("get-model", []) if self.script.check_sat && !self.script.include_get_model => {
                if self.produce_models == Some(false) {
                    return Err(form.error("get-model conflicts with :produce-models false"));
                }
                self.script.include_get_model = true;
            }
            ("exit", []) => self.exited = true,
            _ => {
                return Err(head.error(format!(
                    "unsupported, malformed, or misplaced command {name:?}"
                )));
            }
        }
        Ok(())
    }

    fn before_constraints(&self) -> bool {
        self.script.declarations.is_empty()
            && self.script.assertions.is_empty()
            && !self.script.check_sat
    }

    fn declare(&mut self, symbol: &Form<'_>, sort: &Form<'_>) -> Result<(), SmtLib2Error> {
        let name = symbol.symbol()?;
        let sort = match sort.symbol()? {
            "Real" => SmtLib2Sort::Real,
            "Bool" => SmtLib2Sort::Bool,
            name => return Err(sort.error(format!("unsupported sort {name:?}"))),
        };
        match self.script.declarations.entry(name.to_owned()) {
            Entry::Vacant(entry) => {
                entry.insert(sort);
                Ok(())
            }
            Entry::Occupied(_) => Err(symbol.error(format!("duplicate declaration of {name:?}"))),
        }
    }
}
