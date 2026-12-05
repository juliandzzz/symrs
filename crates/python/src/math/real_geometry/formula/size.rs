//! Cached formula construction cost.

use pyo3::{exceptions::PyValueError, prelude::*};
use symrs::real_geometry::formula::RealFormula;

// Match the native depth limit and minimum per-node work before cloning Python trees.
const MAX_CONSTRUCTION_DEPTH: usize = 256;
const MAX_CONSTRUCTION_NODES: usize = 1_000_000;

#[derive(Clone, Copy)]
pub(super) struct FormulaSize {
    depth: usize,
    pub(super) nodes: usize,
}

impl FormulaSize {
    pub(super) const LEAF: Self = Self { depth: 0, nodes: 1 };

    pub(super) fn branch(children: impl IntoIterator<Item = Self>) -> Self {
        children.into_iter().fold(Self::LEAF, |size, child| Self {
            depth: size.depth.max(child.depth + 1),
            nodes: size.nodes.saturating_add(child.nodes),
        })
    }

    pub(super) fn check_with_domains(self, conditions: usize) -> PyResult<()> {
        if conditions == 0 {
            self.check()
        } else {
            Self::branch([
                Self {
                    depth: 0,
                    nodes: conditions,
                },
                self,
            ])
            .check()
        }
    }

    fn check(self) -> PyResult<()> {
        if self.depth > MAX_CONSTRUCTION_DEPTH {
            return Err(PyValueError::new_err(format!(
                "formula depth exceeds {MAX_CONSTRUCTION_DEPTH}"
            )));
        }
        if self.nodes > MAX_CONSTRUCTION_NODES {
            return Err(PyValueError::new_err(format!(
                "formula size exceeds {MAX_CONSTRUCTION_NODES} nodes"
            )));
        }
        Ok(())
    }

    pub(super) fn of(formula: &RealFormula) -> Self {
        match formula {
            RealFormula::True | RealFormula::False | RealFormula::Atom(_) => Self::LEAF,
            RealFormula::Not(body)
            | RealFormula::Exists(_, body)
            | RealFormula::ForAll(_, body) => Self::branch([Self::of(body)]),
            RealFormula::And(children) | RealFormula::Or(children) => {
                Self::branch(children.iter().map(Self::of))
            }
            RealFormula::Implies(left, right) => Self::branch([Self::of(left), Self::of(right)]),
        }
    }
}
