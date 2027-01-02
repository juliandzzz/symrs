//! Exact algebra and combinatorics of finite ordered sets.
mod incidence;
mod lattice;
mod poset;
mod relation;
pub use incidence::IncidenceElement;
pub use lattice::{
    BirkhoffRepresentation, Concept, ConceptLattice, DEFAULT_MAX_CONCEPTS, FixedPoint,
    FormalContext, GaloisConnection, HeytingAlgebra, HeytingFormula, Lattice,
};
pub use poset::{DilworthDecomposition, LinearExtensionLimits, Poset};
pub use relation::{EquivalenceQuotient, FiniteRelation};
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum OrderError {
    #[error("duplicate carrier labels")]
    DuplicateLabels,
    #[error("unknown element {0}")]
    UnknownElement(usize),
    #[error("carrier mismatch")]
    DifferentCarriers,
    #[error("relation is not an equivalence")]
    NotEquivalence,
    #[error("relation is not a partial order")]
    NotPartialOrder,
    #[error("linear extension limit exhausted")]
    ExtensionLimit,
    #[error("chain or antichain enumeration exhausted its result budget")]
    SubsetLimit,
    #[error("formal context dimension limit or row allocation capacity exceeded")]
    ContextLimit,
    #[error("formal concept enumeration limit exceeded")]
    ConceptLimit,
    #[error("poset is empty or some pair lacks a meet or join")]
    NotLattice,
    #[error("lattice is not distributive")]
    NotDistributive,
    #[error("invalid map domain length or codomain element")]
    InvalidMap,
    #[error("map is not monotone")]
    NotMonotone,
    #[error("maps are not adjoint")]
    NotAdjoint,
    #[error("formula refers to unassigned variable {0}")]
    UnassignedVariable(usize),
}
