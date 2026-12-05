//! Symbol declarations belong to a binding scope, not to an atomic relation.

use std::collections::BTreeMap;

use pyo3::{exceptions::PyValueError, prelude::*};
use symrs::{
    Expr, Polynomial, Symbol,
    real_geometry::formula::{RealFormula, RelationOp},
};

use crate::core::assumptions::symbol_declarations;

#[derive(Clone, Default)]
pub(super) struct Domains(BTreeMap<Symbol, Signs>);

impl Domains {
    pub(super) fn read<'a>(expressions: impl IntoIterator<Item = &'a Expr>) -> PyResult<Self> {
        let declarations =
            symbol_declarations(expressions.into_iter().map(Expr::domain_conditions))?;
        let mut domains = Self::default();
        for (name, flags) in declarations {
            let mut signs = Signs::ALL;
            for (flag, truth) in flags {
                let allowed = Signs::from_flag(&flag).ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "CAD does not support the symbol assumption {flag:?}"
                    ))
                })?;
                signs &= if truth { allowed } else { Signs::ALL ^ allowed };
            }
            if signs != Signs::ALL {
                domains.0.insert(Symbol::new(name), Signs(signs));
            }
        }
        Ok(domains)
    }

    pub(super) fn merge(&mut self, other: &Self) {
        for (variable, &signs) in &other.0 {
            self.0
                .entry(variable.clone())
                .and_modify(|current| current.0 &= signs.0)
                .or_insert(signs);
        }
    }

    pub(super) fn take_guard(&mut self, variable: &Symbol) -> Option<RealFormula> {
        self.0.remove(variable).map(|signs| signs.guard(variable))
    }

    pub(super) fn guards(&self) -> impl Iterator<Item = RealFormula> + '_ {
        self.0.iter().map(|(variable, signs)| signs.guard(variable))
    }

    pub(super) fn len(&self) -> usize {
        self.0.len()
    }
}

#[derive(Clone, Copy)]
struct Signs(u8);

impl Signs {
    const NEGATIVE: u8 = 0b001;
    const ZERO: u8 = 0b010;
    const POSITIVE: u8 = 0b100;
    const NONPOSITIVE: u8 = Self::NEGATIVE | Self::ZERO;
    const NONNEGATIVE: u8 = Self::POSITIVE | Self::ZERO;
    const NONZERO: u8 = Self::NEGATIVE | Self::POSITIVE;
    const ALL: u8 = Self::NONZERO | Self::ZERO;

    fn from_flag(flag: &str) -> Option<u8> {
        Some(match flag {
            "positive" => Self::POSITIVE,
            "negative" => Self::NEGATIVE,
            "nonnegative" => Self::NONNEGATIVE,
            "nonpositive" => Self::NONPOSITIVE,
            "nonzero" => Self::NONZERO,
            "real" => Self::ALL,
            _ => return None,
        })
    }

    fn guard(self, variable: &Symbol) -> RealFormula {
        let relation = match self.0 {
            Self::NEGATIVE => RelationOp::Lt,
            Self::ZERO => RelationOp::Eq,
            Self::POSITIVE => RelationOp::Gt,
            Self::NONPOSITIVE => RelationOp::Le,
            Self::NONNEGATIVE => RelationOp::Ge,
            Self::NONZERO => RelationOp::Ne,
            Self::ALL => return RealFormula::True,
            0 => return RealFormula::False,
            _ => unreachable!("sign mask has only three bits"),
        };
        let polynomial = Polynomial::from_expr(&Expr::symbol(variable.name()))
            .expect("a bare symbol is a polynomial");
        RealFormula::atom(polynomial, relation)
    }
}
