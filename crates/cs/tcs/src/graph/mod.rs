//! Exact algorithms and verifiable certificates for structural graph theory.

pub mod chordal;
pub mod flow;
pub mod isomorphism;
pub mod matching;
pub mod planarity;
mod simple;
pub mod treewidth;

pub use simple::UndirectedGraph;

use crate::{Result, TcsLimits};

fn spend_work(limits: &mut TcsLimits, operations: usize) -> Result<()> {
    limits.require_work(operations)?;
    limits.max_work -= operations;
    Ok(())
}

#[cfg(test)]
mod tests;
