//! Symbolic reasoning and certificate engine for asymptotic tensor spectral geometry.
//!
//! Organizes spectral-geometry inference into four decoupled layers:
//! - [`ir`]: weighted hypergraph tensors, linear spectral forms, and explicit tagged [`AxiomProfile`]s.
//! - [`primal`]: stratified lower-bound certification (`d = 1` exact cuts, `d = 2` exact convex hulls,
//!   `d = 3` certified `RealBall` dihedral intrinsic volumes, and calibrated non-Euclidean trees).
//! - [`dual`]: exact rational LP Farkas proofs, nonlinear CAT(0)/Euclidean SMT-NRA & SOS proofs,
//!   and CEGAR separation.
//! - [`export`]: deterministic JSON certificates and standalone Lean 4 tactic scripts.

pub mod dual;
pub mod export;
pub mod ir;
pub mod primal;

pub use dual::{
    CegarOutcome, DualLpCertificate, LinearConstraintMeta, LinearProofOutcome, LpExtremalWitness,
    MetricAxiom, MetricCounterexample, MetricProofOutcome, NonlinearMetricCertificate,
    NonlinearProofMethod, NonlinearViolation, build_metric_polynomial_axioms,
    prove_linear_bound_lp, prove_linear_or_separate_cegar, prove_metric_inequality_smt,
    prove_quadratic_cat0_inequality_sos,
};
pub use export::{
    dual_lp_to_json, dual_lp_to_lean4, nonlinear_metric_to_json, nonlinear_metric_to_lean4,
};
pub use ir::{
    AxiomId, AxiomProfile, LinearSpectralExpr, MAX_SUPPORTED_SITES, SpectralGeomLimits,
    WeightedHypergraphTensor, full_mask, mask_vertices, pair_mask, rectangular_mm_exponent,
    subset_mask, subset_symbol, subset_var_name, subsets_ge2,
};
pub use primal::{
    Placement, PrimalLowerBoundCertificate, certify_euclidean_placement,
    evaluate_calibrated_star_tree, evaluate_calibrated_star_tree_with_subset_costs,
    evaluate_calibrated_tripod, intrinsic_volume_1d, intrinsic_volume_2d, intrinsic_volume_3d,
    optimize_1d_exact, search_euclidean_lower_bound,
};
