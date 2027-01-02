//! Shared optimized-expression DAG nodes consumed by the builder and linearizer.

use std::ops::Deref;

use super::OptFunction;

// Horner steps and function calls fit inline in both the DAG and its CSE keys.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(super) enum Operands {
    Empty,
    One([usize; 1]),
    Pair([usize; 2]),
    Wide(Vec<usize>),
}

impl Operands {
    pub(super) fn push(&mut self, id: usize, capacity: usize) {
        match self {
            Self::Empty => *self = Self::One([id]),
            Self::One([first]) => *self = Self::Pair([*first, id]),
            Self::Pair(pair) => {
                let mut ids = Vec::with_capacity(capacity);
                ids.extend_from_slice(pair);
                ids.push(id);
                *self = Self::Wide(ids);
            }
            Self::Wide(ids) => ids.push(id),
        }
    }

    pub(super) fn sort(&mut self) {
        match self {
            Self::Pair(ids) => ids.sort_unstable(),
            Self::Wide(ids) => ids.sort_unstable(),
            _ => {}
        }
    }
}

impl Deref for Operands {
    type Target = [usize];

    fn deref(&self) -> &[usize] {
        match self {
            Self::Empty => &[],
            Self::One(ids) => ids,
            Self::Pair(ids) => ids,
            Self::Wide(ids) => ids,
        }
    }
}

#[derive(Clone, Debug)]
pub(super) enum Node {
    Constant(f64),
    Variable(usize),
    Add(Operands),
    Multiply(Operands),
    Power(usize, i32),
    Call(OptFunction, Operands),
}

impl Node {
    pub(super) fn replace_prefix(&mut self, prefix: usize) {
        let (Self::Add(Operands::Wide(operands)) | Self::Multiply(Operands::Wide(operands))) = self
        else {
            unreachable!("only wide sums and products have fold prefixes");
        };
        operands[1] = prefix;
        operands.remove(0);
    }

    pub(super) fn children(&self) -> &[usize] {
        match self {
            Self::Constant(_) | Self::Variable(_) => &[],
            Self::Add(children) | Self::Multiply(children) | Self::Call(_, children) => children,
            Self::Power(base, _) => std::slice::from_ref(base),
        }
    }
}

pub(super) fn postorder(nodes: &[Node], roots: &[usize]) -> Vec<usize> {
    let mut seen = vec![false; nodes.len()];
    let mut order = Vec::with_capacity(nodes.len());
    let mut stack = Vec::new();
    for &root in roots {
        if std::mem::replace(&mut seen[root], true) {
            continue;
        }
        stack.push((root, nodes[root].children().iter()));
        while let Some((id, children)) = stack.last_mut() {
            if let Some(&child) = children.next() {
                if !std::mem::replace(&mut seen[child], true) {
                    stack.push((child, nodes[child].children().iter()));
                }
            } else {
                order.push(*id);
                stack.pop();
            }
        }
    }
    order
}
