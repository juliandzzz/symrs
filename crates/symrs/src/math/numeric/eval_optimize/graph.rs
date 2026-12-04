//! Shared optimized-expression DAG nodes consumed by the builder and linearizer.

use super::OptFunction;

#[derive(Clone, Debug)]
pub(super) enum Node {
    Constant(f64),
    Variable(usize),
    Add(Vec<usize>),
    Multiply(Vec<usize>),
    Power(usize, i32),
    Call(OptFunction, Vec<usize>),
}

impl Node {
    pub(super) fn children(&self) -> &[usize] {
        match self {
            Self::Constant(_) | Self::Variable(_) => &[],
            Self::Add(children) | Self::Multiply(children) | Self::Call(_, children) => children,
            Self::Power(base, _) => std::slice::from_ref(base),
        }
    }
}

pub(super) fn postorder(nodes: &[Node], root: usize) -> Vec<usize> {
    let mut seen = vec![false; nodes.len()];
    let mut order = Vec::new();
    let mut stack = vec![(root, nodes[root].children().iter())];
    seen[root] = true;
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
    order
}
