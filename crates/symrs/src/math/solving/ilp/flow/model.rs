use num_rational::BigRational;
use num_traits::Signed;
use thiserror::Error;

/// A directed edge; parallel edges and self-loops are allowed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FlowEdge {
    /// The tail vertex.
    pub from: usize,
    /// The head vertex.
    pub to: usize,
    /// The finite nonnegative capacity.
    pub capacity: BigRational,
    /// The (possibly negative) cost per unit of flow.
    pub cost: BigRational,
}

/// A finite directed network with distinct terminals and exact rational edge data.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FlowNetwork {
    pub(super) vertices: usize,
    pub(super) source: usize,
    pub(super) sink: usize,
    pub(super) edges: Vec<FlowEdge>,
}

impl FlowNetwork {
    /// Constructs a network whose vertices are numbered from `0` to `vertices - 1`.
    ///
    /// # Errors
    /// Returns an error for invalid terminals, out-of-range endpoints, or negative capacities.
    pub fn new(
        vertices: usize,
        source: usize,
        sink: usize,
        edges: Vec<FlowEdge>,
    ) -> Result<Self, FlowError> {
        if source == sink || source >= vertices || sink >= vertices {
            return Err(FlowError::InvalidTerminals);
        }
        for (index, edge) in edges.iter().enumerate() {
            if edge.from >= vertices || edge.to >= vertices {
                return Err(FlowError::InvalidEndpoint(index));
            }
            if edge.capacity.is_negative() {
                return Err(FlowError::NegativeCapacity(index));
            }
        }
        Ok(Self {
            vertices,
            source,
            sink,
            edges,
        })
    }

    pub(super) fn check(&self, limits: FlowLimits) -> Result<(), FlowError> {
        if self.vertices > limits.max_vertices {
            return Err(FlowError::limit(
                FlowResource::Vertices,
                limits.max_vertices,
            ));
        }
        if self.edges.len() > limits.max_edges {
            return Err(FlowError::limit(FlowResource::Edges, limits.max_edges));
        }
        for edge in &self.edges {
            limits.check_coefficient(&edge.capacity)?;
            limits.check_coefficient(&edge.cost)?;
        }
        Ok(())
    }
}

/// Finite dimension, augmentation, and arithmetic limits for network flow.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FlowLimits {
    max_vertices: usize,
    max_edges: usize,
    pub(super) max_augmentations: usize,
    max_coefficient_bits: u64,
}

impl Default for FlowLimits {
    fn default() -> Self {
        Self {
            max_vertices: 256,
            max_edges: 1024,
            max_augmentations: 16_384,
            max_coefficient_bits: 8192,
        }
    }
}

impl FlowLimits {
    /// Sets the maximum number of vertices.
    #[must_use]
    pub const fn with_max_vertices(mut self, max_vertices: usize) -> Self {
        self.max_vertices = max_vertices;
        self
    }

    /// Sets the maximum number of input edges.
    #[must_use]
    pub const fn with_max_edges(mut self, max_edges: usize) -> Self {
        self.max_edges = max_edges;
        self
    }

    /// Sets the combined limit on augmenting paths and negative-cycle cancellations.
    #[must_use]
    pub const fn with_max_augmentations(mut self, max_augmentations: usize) -> Self {
        self.max_augmentations = max_augmentations;
        self
    }

    /// Sets the maximum numerator or denominator bit length of rationals.
    #[must_use]
    pub const fn with_max_coefficient_bits(mut self, max_coefficient_bits: u64) -> Self {
        self.max_coefficient_bits = max_coefficient_bits;
        self
    }

    pub(super) fn check_coefficient(self, value: &BigRational) -> Result<(), FlowError> {
        if value.numer().bits().max(value.denom().bits()) > self.max_coefficient_bits {
            return Err(FlowError::ResourceLimit {
                resource: FlowResource::CoefficientBits,
                limit: self.max_coefficient_bits,
            });
        }
        Ok(())
    }

    pub(super) fn checked(self, value: BigRational) -> Result<BigRational, FlowError> {
        self.check_coefficient(&value)?;
        Ok(value)
    }
}

/// A resource bound reached by the exact flow algorithm or verifier.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum FlowResource {
    /// Input vertex count.
    #[error("vertex count")]
    Vertices,
    /// Input edge count.
    #[error("edge count")]
    Edges,
    /// Combined number of augmenting paths and negative-cycle cancellations.
    #[error("augmentation count")]
    Augmentations,
    /// Numerator or denominator bit size.
    #[error("coefficient bit length")]
    CoefficientBits,
}

/// Invalid network input or an exhausted exact-flow resource.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum FlowError {
    /// The source and sink must be distinct vertices of the network.
    #[error("expected distinct, in-range flow terminals")]
    InvalidTerminals,
    /// An edge has an endpoint outside the vertex set.
    #[error("edge {0} has an out-of-range endpoint")]
    InvalidEndpoint(usize),
    /// An edge has a negative capacity.
    #[error("edge {0} has a negative capacity")]
    NegativeCapacity(usize),
    /// The solver or verifier exceeded a configured finite bound.
    #[error("network flow reached its {resource} limit ({limit})")]
    ResourceLimit {
        /// The exhausted resource.
        resource: FlowResource,
        /// The configured bound.
        limit: u64,
    },
}

impl FlowError {
    pub(super) fn limit(resource: FlowResource, limit: usize) -> Self {
        Self::ResourceLimit {
            resource,
            limit: u64::try_from(limit).unwrap_or(u64::MAX),
        }
    }
}
