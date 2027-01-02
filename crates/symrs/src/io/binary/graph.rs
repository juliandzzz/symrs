//! Structural keys are shallow: a large shared child costs one integer to hash.

use num_rational::BigRational;
use std::{collections::HashMap, sync::Arc};
use symrs_algebra::{Polynomial, polynomial::Monomial};
use symrs_core::{DomainCondition, Expr, Symbol, check_cancelled};

use super::{
    Result,
    StreamError::{Capacity, Invalid},
    StreamStats,
};

pub(super) const NAME: u8 = 0;
pub(super) const RATIONAL: u8 = 1;
pub(super) const SYMBOL: u8 = 2;
pub(super) const ADD: u8 = 3;
pub(super) const MUL: u8 = 4;
pub(super) const POW: u8 = 5;
pub(super) const RATIONAL_POW: u8 = 6;
pub(super) const FUNCTION: u8 = 7;
pub(super) const NONZERO: u8 = 8;
pub(super) const PREDICATE: u8 = 9;
pub(super) const TERM: u8 = 10;
pub(super) const POLYNOMIAL: u8 = 11;
pub(super) const ATOM: u8 = 12;
pub(super) const ARRAY: u8 = 13;
pub(super) const OBJECT: u8 = 14;
pub(super) const STRING: u8 = 15;

#[derive(Default)]
pub(super) struct Dictionary {
    nodes: Vec<Arc<Node>>,
    index: HashMap<Arc<Node>, usize>,
    symbols: usize,
    frames: usize,
    previous: u32,
}

#[derive(PartialEq, Eq, Hash)]
pub(super) struct Node {
    pub tag: u8,
    pub children: Vec<usize>,
    pub data: Vec<u8>,
}

pub(super) enum Value {
    Name(Symbol),
    Expr(Expr),
    Guard(DomainCondition),
    Term(Monomial, BigRational),
    Polynomial(Polynomial),
    Json { bytes: usize, key: Option<Symbol> },
}

impl Dictionary {
    pub fn stats(&self) -> StreamStats {
        StreamStats {
            frames: self.frames,
            nodes: self.nodes.len(),
            symbols: self.symbols,
        }
    }

    pub fn since(&self, start: usize) -> &[Arc<Node>] {
        &self.nodes[start..]
    }

    pub fn node(&self, id: usize) -> &Node {
        &self.nodes[id]
    }

    pub fn transaction<T>(
        &mut self,
        f: impl FnOnce(&mut Self, usize, u32) -> Result<(T, u32)>,
    ) -> Result<T> {
        symrs_core::check_cancelled_now()?;
        let start = self.nodes.len();
        let frames = self.frames.checked_add(1).ok_or(Capacity)?;
        match f(self, start, self.previous) {
            Ok((value, checksum)) => {
                self.previous = checksum;
                self.frames = frames;
                Ok(value)
            }
            Err(error) => {
                for node in self.nodes.drain(start..) {
                    self.index.remove(&node);
                    self.symbols -= usize::from(node.tag == NAME);
                }
                Err(error)
            }
        }
    }

    pub(super) fn name(&mut self, name: &str) -> Result<usize> {
        self.intern(Node {
            tag: NAME,
            children: Vec::new(),
            data: name.as_bytes().to_vec(),
        })
    }

    pub fn intern(&mut self, node: Node) -> Result<usize> {
        check_cancelled()?;
        if let Some(&known) = self.index.get(&node) {
            return Ok(known);
        }
        let id = self.nodes.len();
        self.index.try_reserve(1).map_err(|_| Capacity)?;
        self.nodes.try_reserve(1).map_err(|_| Capacity)?;
        self.symbols += usize::from(node.tag == NAME);
        let node = Arc::new(node);
        self.index.insert(node.clone(), id);
        self.nodes.push(node);
        Ok(id)
    }

    /// Require every newly defined record exactly once, in first-use order.
    pub fn validate_order(&self, start: usize, root: usize) -> Result<()> {
        if root >= self.nodes.len() {
            return Err(Invalid("missing root"));
        }
        let mut next = start;
        let mut stack = vec![(root, false)];
        while let Some((id, exit)) = stack.pop() {
            check_cancelled()?;
            if id < next {
                continue;
            }
            if exit {
                if id != next {
                    return Err(Invalid("definitions out of order"));
                }
                next += 1;
            } else {
                stack.push((id, true));
                stack.extend(self.node(id).children.iter().rev().map(|&id| (id, false)));
            }
        }
        if next != self.nodes.len() {
            return Err(Invalid("unreachable definition"));
        }
        Ok(())
    }
}

impl Value {
    pub fn expr(&self) -> Result<Expr> {
        match self {
            Self::Expr(expr) => Ok(expr.clone()),
            _ => Err(Invalid("expected expression")),
        }
    }

    pub(super) fn name(&self) -> Result<&Symbol> {
        match self {
            Self::Name(name) => Ok(name),
            _ => Err(Invalid("expected name")),
        }
    }
}

impl Node {
    pub fn text(&self) -> Result<&str> {
        std::str::from_utf8(&self.data).map_err(|_| Invalid("invalid UTF-8"))
    }
}
