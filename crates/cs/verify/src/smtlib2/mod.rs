//! SMT-LIB 2 interchange for quantifier-free real polynomial arithmetic.

use std::{collections::BTreeMap, fmt};

use symrs::Polynomial;
use thiserror::Error;

use crate::smt::{SmtFormula, SmtResult, SmtSolver, SmtUnknown};

mod export;
mod parse;
mod syntax;
mod terms;

pub use export::export_smtlib2;
pub use parse::parse_smtlib2;

impl SmtSolver {
    /// Solves the parsed assertions with this solver's backend and limits.
    ///
    /// Missing `check-sat` and `get-model` commands do not change this API's
    /// result: it decides the conjunction and returns a model on SAT.
    ///
    /// # Errors
    /// Returns an error if the script cannot be parsed. Solver resource limits
    /// are reported as [`SmtResult::Unknown`], not as parse errors or UNSAT.
    pub fn solve_smtlib2(&self, script: &str) -> Result<SmtResult, SmtLib2Error> {
        let script = parse_smtlib2(script)?;
        let outcome = self.solve_all(script.assertions()).and_then(|mut outcome| {
            if let SmtResult::Sat(model) = &mut outcome {
                let names = |target| {
                    script
                        .declarations()
                        .iter()
                        .filter_map(move |(name, &sort)| (sort == target).then_some(name.as_str()))
                };
                model
                    .complete_constants(names(SmtLib2Sort::Real), names(SmtLib2Sort::Bool))
                    .map_err(SmtUnknown::Theory)?;
            }
            Ok(outcome)
        });
        Ok(outcome.unwrap_or_else(SmtResult::Unknown))
    }
}

/// A supported SMT-LIB sort.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SmtLib2Sort {
    Bool,
    Real,
}

impl fmt::Display for SmtLib2Sort {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Bool => "Bool",
            Self::Real => "Real",
        })
    }
}

/// A single, non-incremental SMT-LIB problem, with declarations and assertions.
#[derive(Clone, Debug, Default)]
pub struct SmtLib2Script {
    logic: Option<Logic>,
    declarations: BTreeMap<String, SmtLib2Sort>,
    assertions: Vec<SmtFormula>,
    check_sat: bool,
    include_get_model: bool,
}

impl SmtLib2Script {
    /// The explicitly selected logic, if the script contains `set-logic`.
    pub fn logic(&self) -> Option<&'static str> {
        self.logic.map(Logic::name)
    }

    pub fn declarations(&self) -> &BTreeMap<String, SmtLib2Sort> {
        &self.declarations
    }

    pub fn assertions(&self) -> &[SmtFormula] {
        &self.assertions
    }

    pub fn check_sat(&self) -> bool {
        self.check_sat
    }

    pub fn include_get_model(&self) -> bool {
        self.include_get_model
    }
}

/// Invalid or unsupported SMT-LIB input, or a formula that cannot be exported.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum SmtLib2Error {
    #[error("SMT-LIB input at byte {offset}: {message}")]
    Input { offset: usize, message: String },
    #[error("unsupported SMT-LIB logic {0:?}; expected QF_NRA or QF_LRA")]
    Logic(String),
    #[error("cannot export SMT-LIB symbol {0:?} without changing its meaning")]
    Symbol(String),
    #[error("cannot use {0:?} as both Bool and Real in SMT-LIB")]
    SortConflict(String),
    #[error("cannot export a nonlinear polynomial in QF_LRA")]
    Nonlinear,
    #[error("formula exceeds the SMT-LIB nesting limit")]
    Nesting,
}

impl SmtLib2Error {
    fn input(offset: usize, message: impl Into<String>) -> Self {
        Self::Input {
            offset,
            message: message.into(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Logic {
    Lra,
    #[default]
    Nra,
}

impl Logic {
    fn parse(name: &str) -> Result<Self, SmtLib2Error> {
        match name {
            "QF_LRA" => Ok(Self::Lra),
            "QF_NRA" => Ok(Self::Nra),
            _ => Err(SmtLib2Error::Logic(name.to_owned())),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Lra => "QF_LRA",
            Self::Nra => "QF_NRA",
        }
    }
}

fn is_linear(polynomial: &Polynomial) -> bool {
    polynomial.terms().all(|(powers, _)| {
        let mut nonzero = powers.iter().copied().filter(|&power| power != 0);
        nonzero.next().is_none_or(|power| power == 1) && nonzero.next().is_none()
    })
}

#[cfg(test)]
mod tests;
