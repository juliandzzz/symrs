//! Exact symbolic and numerical methods for quantum models and protocols.
//!
//! - [`manybody`] provides second quantization, fermion-to-Pauli encodings,
//!   perturbative block diagonalization, and coupled-cluster equations.
//! - [`qinfo`] provides open-system generators, stabilizer codes, and exact
//!   tensor verification for Clifford+T ZX rewrites, with OpenQASM 3, PyZX,
//!   and Stim interchange.
//! - [`qkd`] provides symbolic channels, key rates, and numerical SDP bounds
//!   over exactly identified NPA moments, including sparse SDPA interchange.

pub mod manybody;
pub mod qinfo;
pub mod qkd;

mod pauli;

pub use qinfo::{
    LogicalBasis, PyzxError, QasmError, StimError, circuit::Circuit, qec::StabilizerCode,
    zx::ZxDiagram,
};
pub use qkd::sdp::{SdpProblem, SdpaError, SdpaSolution, npa_to_sdpa_sparse, parse_sdpa_solution};
