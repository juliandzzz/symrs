//! Stack-safe, left-to-right traversal of Boolean formula trees.

use crate::math::solving::real_geometry::formula::{Matrix, RealFormula};

/// Children are visited in order, starting at index zero. Quantifiers are leaves.
pub trait Tree {
    fn child(&self, index: usize) -> Option<&Self>;
}

impl Tree for RealFormula {
    fn child(&self, index: usize) -> Option<&Self> {
        match self {
            Self::And(children) | Self::Or(children) => children.get(index),
            Self::Not(child) if index == 0 => Some(child),
            Self::Implies(a, b) => [a.as_ref(), b.as_ref()].get(index).copied(),
            _ => None,
        }
    }
}

impl Tree for Matrix {
    fn child(&self, index: usize) -> Option<&Self> {
        match self {
            Self::And(children) | Self::Or(children) => children.get(index),
            Self::Constant(_) | Self::Atom(_) => None,
        }
    }
}

/// Entry reports node depth; exit reports the number of visited children.
pub enum Visit<'a, T> {
    Enter(&'a T, usize),
    Leave(&'a T, usize), // number of children actually visited, after short-circuiting
}

/// Iterative depth-first traversal with optional sibling short-circuiting.
pub struct Walk<'a, T> {
    next: Option<&'a T>,
    parents: Vec<(&'a T, usize)>,
    skip: bool,
}

impl<'a, T> Walk<'a, T> {
    pub fn new(root: &'a T) -> Self {
        Self {
            next: Some(root),
            parents: Vec::new(),
            skip: false,
        }
    }

    pub fn skip_siblings_if(&mut self, done: impl FnOnce(&T) -> bool) {
        self.skip = self.parents.last().is_some_and(|(node, _)| done(node));
    }
}

impl<'a, T: Tree> Iterator for Walk<'a, T> {
    type Item = Visit<'a, T>;

    fn next(&mut self) -> Option<Self::Item> {
        if let Some(node) = self.next.take() {
            self.parents.push((node, 0));
            return Some(Visit::Enter(node, 0));
        }
        let (node, visited) = self.parents.last_mut()?;
        if !std::mem::take(&mut self.skip)
            && let Some(child) = (*node).child(*visited)
        {
            *visited += 1;
            let depth = self.parents.len();
            self.parents.push((child, 0));
            return Some(Visit::Enter(child, depth));
        }
        self.parents
            .pop()
            .map(|(node, visited)| Visit::Leave(node, visited))
    }
}
