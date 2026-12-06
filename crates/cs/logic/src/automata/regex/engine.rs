//! Interned expression DAG, canonical Boolean constructors, and derivatives.
//!
//! Union and intersection are flattened, sorted, and deduplicated. A
//! concatenation derivative is a union of terms with one varying derivative
//! and a fixed suffix; keeping nested concatenations grouped preserves that
//! finite family. Star uses the original star as its fixed suffix.

use std::{collections::HashMap, sync::Arc};

use crate::{Budget, LogicError};

pub(super) type Id = usize;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) enum Op {
    Concat,
    Union,
    Intersection,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(super) enum Kind {
    Empty,
    Epsilon,
    Literal(char),
    Universal,
    Nary(Op, Arc<[Id]>),
    Star(Id),
    Complement(Id),
}

#[derive(Debug)]
pub(super) struct Node {
    pub(super) kind: Kind,
    depth: usize,
    pub(super) nullable: bool,
}

#[derive(Default)]
pub(super) struct Engine {
    nodes: Vec<Node>,
    interned: HashMap<Kind, Id>,
    derivatives: HashMap<(Id, char), Id>,
}

impl Engine {
    pub(super) fn import(&mut self, nodes: &[Node], budget: &mut Budget) -> Result<Id, LogicError> {
        budget.nodes(nodes.len())?;
        budget.charge(nodes.len())?;
        let mut ids = Vec::with_capacity(nodes.len());
        for node in nodes {
            budget.charge(node.kind.children().len())?;
            let kind = match &node.kind {
                Kind::Nary(op, children) if *op != Op::Concat => {
                    self.combine(*op, children.iter().map(|&child| ids[child]), budget)?
                }
                kind => self.intern(kind.remap(|child| ids[child]), budget)?,
            };
            ids.push(kind);
        }
        Ok(ids[ids.len() - 1])
    }

    pub(super) fn export(self, root: Id, budget: &mut Budget) -> Result<Arc<[Node]>, LogicError> {
        budget.charge(root + 1)?;
        let mut ids = vec![None; root + 1];
        ids[root] = Some(0);
        for id in (0..=root).rev() {
            if ids[id].is_some() {
                let children = self.nodes[id].kind.children();
                budget.charge(children.len())?;
                for &child in children {
                    ids[child] = Some(0);
                }
            }
        }
        let mut nodes = Vec::new();
        for id in 0..=root {
            if ids[id].is_some() {
                let node = &self.nodes[id];
                budget.charge(node.kind.children().len() + 1)?;
                let kind = node.kind.remap(|child| ids[child].expect("marked child"));
                ids[id] = Some(nodes.len());
                nodes.push(Node {
                    kind,
                    depth: node.depth,
                    nullable: node.nullable,
                });
            }
        }
        Ok(nodes.into())
    }

    pub(super) fn combine(
        &mut self,
        op: Op,
        children: impl IntoIterator<Item = Id>,
        budget: &mut Budget,
    ) -> Result<Id, LogicError> {
        let identity = op.identity();
        let mut terms = Vec::new();
        for child in children {
            budget.tick()?;
            let kind = &self.nodes[child].kind;
            if op.absorbs(kind) {
                return Ok(child);
            }
            if *kind == identity {
                continue;
            }
            match kind {
                Kind::Nary(child_op, nested) if *child_op == op && op != Op::Concat => {
                    budget.nodes(terms.len() + nested.len())?;
                    budget.charge(nested.len())?;
                    terms.extend_from_slice(nested);
                }
                _ => {
                    budget.nodes(terms.len() + 1)?;
                    terms.push(child);
                }
            }
        }
        if op != Op::Concat {
            budget.charge(
                terms
                    .len()
                    .saturating_mul(terms.len().max(1).ilog2() as usize + 1),
            )?;
            terms.sort_unstable();
            terms.dedup();
        }
        match terms.as_slice() {
            [] => self.intern(identity, budget),
            [child] => Ok(*child),
            _ => self.intern(Kind::Nary(op, terms.into()), budget),
        }
    }

    pub(super) fn star(&mut self, body: Id, budget: &mut Budget) -> Result<Id, LogicError> {
        match self.nodes[body].kind {
            Kind::Empty | Kind::Epsilon => self.intern(Kind::Epsilon, budget),
            _ => self.intern(Kind::Star(body), budget),
        }
    }

    pub(super) fn complement(&mut self, body: Id, budget: &mut Budget) -> Result<Id, LogicError> {
        match self.nodes[body].kind {
            Kind::Empty => self.intern(Kind::Universal, budget),
            Kind::Universal => self.intern(Kind::Empty, budget),
            Kind::Complement(child) => Ok(child),
            _ => self.intern(Kind::Complement(body), budget),
        }
    }

    pub(super) fn nullable(&self, id: Id) -> bool {
        self.nodes[id].nullable
    }

    pub(super) fn literal_symbols(&self, budget: &mut Budget) -> Result<Vec<char>, LogicError> {
        budget.charge(self.nodes.len())?;
        Ok(self
            .nodes
            .iter()
            .filter_map(|node| match node.kind {
                Kind::Literal(ch) => Some(ch),
                _ => None,
            })
            .collect())
    }

    pub(super) fn derive(
        &mut self,
        root: Id,
        ch: char,
        budget: &mut Budget,
    ) -> Result<Id, LogicError> {
        budget.tick()?;
        if let Some(&result) = self.derivatives.get(&(root, ch)) {
            return Ok(result);
        }
        let mut stack = vec![(root, 0)];
        while let Some((id, next)) = stack.last_mut() {
            budget.tick()?;
            let kind = &self.nodes[*id].kind;
            let children = kind.children();
            let child = children.get(*next).copied().filter(|_| {
                !matches!(kind, Kind::Nary(Op::Concat, _))
                    || *next == 0
                    || self.nullable(children[*next - 1])
            });
            if let Some(child) = child {
                *next += 1;
                if !self.derivatives.contains_key(&(child, ch)) {
                    stack.push((child, 0));
                }
            } else {
                let id = *id;
                budget.nodes(self.derivatives.len() + 1)?;
                let result = self.derive_node(id, ch, budget)?;
                self.derivatives.insert((id, ch), result);
                stack.pop();
            }
        }
        Ok(self.derivatives[&(root, ch)])
    }

    fn derive_node(&mut self, id: Id, ch: char, budget: &mut Budget) -> Result<Id, LogicError> {
        match self.nodes[id].kind.clone() {
            Kind::Empty | Kind::Universal => Ok(id),
            Kind::Literal(literal) if ch == literal => self.intern(Kind::Epsilon, budget),
            Kind::Epsilon | Kind::Literal(_) => self.intern(Kind::Empty, budget),
            Kind::Complement(body) => self.complement(self.derivatives[&(body, ch)], budget),
            Kind::Star(body) => {
                self.combine(Op::Concat, [self.derivatives[&(body, ch)], id], budget)
            }
            Kind::Nary(Op::Concat, children) => self.derive_concat(&children, ch, budget),
            Kind::Nary(op, children) => {
                budget.charge(children.len())?;
                let derivatives = children
                    .iter()
                    .map(|&child| self.derivatives[&(child, ch)])
                    .collect::<Vec<_>>();
                self.combine(op, derivatives, budget)
            }
        }
    }

    fn derive_concat(
        &mut self,
        children: &[Id],
        ch: char,
        budget: &mut Budget,
    ) -> Result<Id, LogicError> {
        let mut summands = Vec::new();
        for (index, &child) in children.iter().enumerate() {
            budget.tick()?;
            let derivative = self.derivatives[&(child, ch)];
            if self.nodes[derivative].kind != Kind::Empty {
                let suffix = children[index + 1..].iter().copied();
                let term = self.combine(
                    Op::Concat,
                    std::iter::once(derivative).chain(suffix),
                    budget,
                )?;
                summands.push(term);
            }
            if !self.nullable(child) {
                break;
            }
        }
        self.combine(Op::Union, summands, budget)
    }

    fn intern(&mut self, kind: Kind, budget: &mut Budget) -> Result<Id, LogicError> {
        budget.charge(kind.children().len() + 1)?;
        if let Some(&id) = self.interned.get(&kind) {
            return Ok(id);
        }
        let id = self.nodes.len();
        budget.nodes(id + 1)?;
        let node = Node::new(kind.clone(), &self.nodes);
        budget.layer(node.depth)?;
        self.nodes.push(node);
        self.interned.insert(kind, id);
        Ok(id)
    }
}

impl Node {
    pub(super) fn new(kind: Kind, nodes: &[Self]) -> Self {
        let nullable = match &kind {
            Kind::Empty | Kind::Literal(_) => false,
            Kind::Universal | Kind::Epsilon | Kind::Star(_) => true,
            Kind::Complement(child) => !nodes[*child].nullable,
            Kind::Nary(Op::Union, children) => children.iter().any(|&child| nodes[child].nullable),
            Kind::Nary(_, children) => children.iter().all(|&child| nodes[child].nullable),
        };
        let depth = kind
            .children()
            .iter()
            .map(|&child| nodes[child].depth)
            .max()
            .unwrap_or(0)
            + 1;
        Self {
            kind,
            nullable,
            depth,
        }
    }
}

impl Kind {
    fn children(&self) -> &[Id] {
        match self {
            Self::Nary(_, children) => children,
            Self::Star(child) | Self::Complement(child) => std::slice::from_ref(child),
            _ => &[],
        }
    }

    fn remap(&self, to_id: impl Fn(Id) -> Id) -> Self {
        match *self {
            Self::Nary(op, ref children) => {
                Self::Nary(op, children.iter().copied().map(to_id).collect())
            }
            Self::Star(child) => Self::Star(to_id(child)),
            Self::Complement(child) => Self::Complement(to_id(child)),
            ref atom => atom.clone(),
        }
    }
}

impl Op {
    fn identity(self) -> Kind {
        match self {
            Self::Concat => Kind::Epsilon,
            Self::Union => Kind::Empty,
            Self::Intersection => Kind::Universal,
        }
    }

    fn absorbs(self, kind: &Kind) -> bool {
        matches!(
            (self, kind),
            (Self::Union, Kind::Universal) | (Self::Concat | Self::Intersection, Kind::Empty)
        )
    }
}
