//! Canonical index-bearing factors, including the graph annotation on each endpoint.

use std::sync::Arc;

use symrs_core::Expr;

use super::{IndexSpace, PropagatorFlavor, Vertex, WickField, WickIndex, WickTensor};

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Endpoint<I> {
    pub(super) vertex: Vertex,
    site: Arc<str>,
    spin: I,
    color: I,
}

impl<I> Endpoint<I> {
    pub(super) fn from_field(
        field: &WickField,
        vertex: Vertex,
        mut map: impl FnMut(IndexSpace, &WickIndex) -> I,
    ) -> Self {
        Self {
            vertex,
            site: field.site().clone(),
            spin: map(IndexSpace::Spin, field.spin()),
            color: map(IndexSpace::Color, field.color()),
        }
    }

    fn map<J>(&self, map: &mut impl FnMut(IndexSpace, &I) -> J) -> Endpoint<J> {
        Endpoint {
            vertex: self.vertex.clone(),
            site: self.site.clone(),
            spin: map(IndexSpace::Spin, &self.spin),
            color: map(IndexSpace::Color, &self.color),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Factor<I> {
    Propagator(PropagatorFlavor, Endpoint<I>, Endpoint<I>),
    Tensor(WickTensor<I>),
}

impl<I> Factor<I> {
    pub(super) fn map<J>(&self, mut map: impl FnMut(IndexSpace, &I) -> J) -> Factor<J> {
        match self {
            Self::Propagator(flavor, q, bar) => {
                Factor::Propagator(flavor.clone(), q.map(&mut map), bar.map(&mut map))
            }
            Self::Tensor(tensor) => Factor::Tensor(tensor.map(map)),
        }
    }
}

impl<I> WickTensor<I> {
    pub(super) fn map<J>(&self, mut map: impl FnMut(IndexSpace, &I) -> J) -> WickTensor<J> {
        match self {
            Self::Delta(space, indices) => {
                WickTensor::Delta(*space, indices.each_ref().map(|index| map(*space, index)))
            }
            Self::Epsilon(indices) => WickTensor::Epsilon(
                indices
                    .each_ref()
                    .map(|index| map(IndexSpace::Color, index)),
            ),
            Self::SpinMatrix(name, indices) => WickTensor::SpinMatrix(
                name.clone(),
                indices.each_ref().map(|index| map(IndexSpace::Spin, index)),
            ),
        }
    }
}

impl<I: Ord> Factor<I> {
    /// Reorder locally symmetric slots. Duplicate epsilon slots are zero only after exact labeling.
    pub(super) fn canonical_slots(&mut self) -> i8 {
        match self {
            Self::Tensor(WickTensor::Delta(_, indices)) => {
                indices.sort_unstable();
                1
            }
            Self::Tensor(WickTensor::Epsilon(indices)) => {
                let odd = (indices[0] > indices[1])
                    ^ (indices[0] > indices[2])
                    ^ (indices[1] > indices[2]);
                indices.sort_unstable();
                if indices[0] == indices[1] || indices[1] == indices[2] {
                    0
                } else if odd {
                    -1
                } else {
                    1
                }
            }
            _ => 1,
        }
    }
}

impl<I> WickTensor<WickIndex<I>> {
    pub(super) fn component_is_scalar(&self) -> bool {
        match self {
            Self::Delta(_, idx) => idx.iter().all(|i| matches!(i, WickIndex::Fixed(_))),
            Self::Epsilon(idx) => idx.iter().all(|i| matches!(i, WickIndex::Fixed(_))),
            Self::SpinMatrix(..) => false,
        }
    }
}

impl Factor<WickIndex<usize>> {
    pub(super) fn as_expr(&self) -> Expr {
        match self {
            Self::Propagator(flavor, q, bar) => {
                let f = match flavor {
                    PropagatorFlavor::Exact(name) => Expr::symbol(name),
                    PropagatorFlavor::Light => Expr::apply("WickIsospinLight", []),
                };
                Expr::apply(
                    "WickS",
                    [
                        f,
                        Expr::symbol(&q.site),
                        index_expr(IndexSpace::Spin, &q.spin),
                        index_expr(IndexSpace::Color, &q.color),
                        Expr::symbol(&bar.site),
                        index_expr(IndexSpace::Spin, &bar.spin),
                        index_expr(IndexSpace::Color, &bar.color),
                    ],
                )
            }
            Self::Tensor(WickTensor::Delta(space, indices)) => {
                let name = match space {
                    IndexSpace::Spin => "WickSpinDelta",
                    IndexSpace::Color => "WickColorDelta",
                };
                Expr::apply(name, indices.each_ref().map(|i| index_expr(*space, i)))
            }
            Self::Tensor(WickTensor::Epsilon(indices)) => Expr::apply(
                "WickEpsilon",
                indices.each_ref().map(|i| index_expr(IndexSpace::Color, i)),
            ),
            Self::Tensor(WickTensor::SpinMatrix(name, [row, col])) => Expr::apply(
                "WickSpinMatrix",
                [
                    Expr::symbol(name),
                    index_expr(IndexSpace::Spin, row),
                    index_expr(IndexSpace::Spin, col),
                ],
            ),
        }
    }
}

fn index_expr(space: IndexSpace, index: &WickIndex<usize>) -> Expr {
    match index {
        WickIndex::Fixed(value) => Expr::integer(*value),
        WickIndex::Free(name) => Expr::symbol(name),
        WickIndex::Dummy(id) => Expr::apply(
            match space {
                IndexSpace::Spin => "WickSpinDummy",
                IndexSpace::Color => "WickColorDummy",
            },
            [Expr::integer(*id)],
        ),
    }
}
