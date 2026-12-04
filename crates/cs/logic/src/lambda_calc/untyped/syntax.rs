//! Immutable lambda and combinator syntax with bounded unfolded tree sizes.

use std::sync::Arc;

use crate::{Budget, LogicError, LogicLimits};

/// A named untyped lambda term. Cloning shares its immutable syntax.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LambdaTerm(Arc<(LambdaNode, Shape)>);

/// A borrowed view of the named syntax, before any reduction.
#[derive(Clone, Copy, Debug)]
pub enum LambdaView<'a> {
    Var(&'a str),
    Abs(&'a str, &'a LambdaTerm),
    App(&'a LambdaTerm, &'a LambdaTerm),
}

/// An open or closed expression over the S, K, and I combinators.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SkiTerm(Arc<(SkiNode, Shape)>);

/// A borrowed view of combinator syntax.
#[derive(Clone, Copy, Debug)]
pub enum SkiView<'a> {
    S,
    K,
    I,
    Var(&'a str),
    App(&'a SkiTerm, &'a SkiTerm),
}

impl LambdaTerm {
    /// Constructs a variable, free unless placed inside a matching abstraction.
    pub fn var(name: impl Into<Arc<str>>) -> Self {
        Self(Arc::new((LambdaNode::Var(name.into()), Shape::LEAF)))
    }

    /// Constructs an abstraction binding free occurrences of `parameter` in `body`.
    ///
    /// # Errors
    /// Returns a limit error if the resulting tree exceeds the supplied limits.
    pub fn abs(
        parameter: impl Into<Arc<str>>,
        body: Self,
        limits: &LogicLimits,
    ) -> Result<Self, LogicError> {
        Self::abstract_with(parameter, body, &mut Budget::new(limits))
    }

    /// Constructs an application of `function` to `argument`.
    ///
    /// # Errors
    /// Returns a limit error if the resulting tree exceeds the supplied limits.
    pub fn app(function: Self, argument: Self, limits: &LogicLimits) -> Result<Self, LogicError> {
        Self::apply_with(function, argument, &mut Budget::new(limits))
    }

    pub fn view(&self) -> LambdaView<'_> {
        match &self.0.0 {
            LambdaNode::Var(name) => LambdaView::Var(name),
            LambdaNode::Abs(parameter, body) => LambdaView::Abs(parameter, body),
            LambdaNode::App(function, argument) => LambdaView::App(function, argument),
        }
    }

    pub(super) fn abstract_with(
        parameter: impl Into<Arc<str>>,
        body: Self,
        budget: &mut Budget,
    ) -> Result<Self, LogicError> {
        let shape = Shape::parent(body.0.1, None, budget)?;
        Ok(Self(Arc::new((
            LambdaNode::Abs(parameter.into(), body),
            shape,
        ))))
    }

    pub(super) fn apply_with(
        function: Self,
        argument: Self,
        budget: &mut Budget,
    ) -> Result<Self, LogicError> {
        let shape = Shape::parent(function.0.1, Some(argument.0.1), budget)?;
        Ok(Self(Arc::new((LambdaNode::App(function, argument), shape))))
    }

    pub(super) fn node(&self) -> &LambdaNode {
        &self.0.0
    }

    pub(super) fn same_node(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    pub(super) fn check(&self, budget: &Budget) -> Result<(), LogicError> {
        self.0.1.check(budget)
    }
}

impl SkiTerm {
    pub fn s() -> Self {
        Self::leaf(SkiNode::S)
    }
    pub fn k() -> Self {
        Self::leaf(SkiNode::K)
    }
    pub fn i() -> Self {
        Self::leaf(SkiNode::I)
    }
    pub fn var(name: impl Into<Arc<str>>) -> Self {
        Self::leaf(SkiNode::Var(name.into()))
    }

    /// Constructs an application of `function` to `argument`.
    ///
    /// # Errors
    /// Returns a limit error if the resulting tree exceeds the supplied limits.
    pub fn app(function: Self, argument: Self, limits: &LogicLimits) -> Result<Self, LogicError> {
        Self::apply_with(function, argument, &mut Budget::new(limits))
    }

    pub fn view(&self) -> SkiView<'_> {
        match &self.0.0 {
            SkiNode::S => SkiView::S,
            SkiNode::K => SkiView::K,
            SkiNode::I => SkiView::I,
            SkiNode::Var(name) => SkiView::Var(name),
            SkiNode::App(function, argument) => SkiView::App(function, argument),
        }
    }

    pub(super) fn apply_with(
        function: Self,
        argument: Self,
        budget: &mut Budget,
    ) -> Result<Self, LogicError> {
        let shape = Shape::parent(function.0.1, Some(argument.0.1), budget)?;
        Ok(Self(Arc::new((SkiNode::App(function, argument), shape))))
    }

    pub(super) fn node(&self) -> &SkiNode {
        &self.0.0
    }

    pub(super) fn check(&self, budget: &Budget) -> Result<(), LogicError> {
        self.0.1.check(budget)
    }

    fn leaf(node: SkiNode) -> Self {
        Self(Arc::new((node, Shape::LEAF)))
    }
}

#[derive(Debug, Eq, PartialEq)]
pub(super) enum LambdaNode {
    Var(Arc<str>),
    Abs(Arc<str>, LambdaTerm),
    App(LambdaTerm, LambdaTerm),
}

#[derive(Debug, Eq, PartialEq)]
pub(super) enum SkiNode {
    S,
    K,
    I,
    Var(Arc<str>),
    App(SkiTerm, SkiTerm),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Shape {
    nodes: usize,
    depth: usize,
}

impl Shape {
    const LEAF: Self = Self { nodes: 1, depth: 1 };

    fn parent(left: Self, right: Option<Self>, budget: &mut Budget) -> Result<Self, LogicError> {
        budget.tick()?;
        let nodes = left
            .nodes
            .checked_add(right.map_or(0, |shape| shape.nodes))
            .and_then(|nodes| nodes.checked_add(1))
            .ok_or(LogicError::LimitExceeded("structure size"))?;
        let depth = left.depth.max(right.map_or(0, |shape| shape.depth)) + 1;
        let shape = Self { nodes, depth };
        shape.check(budget)?;
        Ok(shape)
    }

    fn check(self, budget: &Budget) -> Result<(), LogicError> {
        budget.nodes(self.nodes)?;
        budget.depth(self.depth)
    }
}
