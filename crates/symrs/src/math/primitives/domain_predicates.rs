//! Shared math-layer domain predicate names.
//!
//! Kept in a leaf module so calculus and special-function modules share
//! predicate identifiers without introducing circular module dependencies.

/// Name of the Math-owned predicate used for real logarithm domains.
///
/// A condition with this name and the single argument u means that u is
/// defined and strictly positive as a real value. It is a requirement, not a
/// proof: this API does not discharge the predicate for general expressions.
pub const REAL_POSITIVE_DOMAIN_PREDICATE: &str = "symrs::math::real_positive";

/// Opaque domain predicate requiring every lower pFq parameter to avoid
/// non-positive integers.
pub const HYPERGEOMETRIC_LOWER_PARAMETERS_DOMAIN_PREDICATE: &str =
    "symrs::math::hypergeometric_lower_parameters_regular";

/// Requires nonnegative integer order and a strictly positive real argument.
pub const REAL_POLYGAMMA_DOMAIN_PREDICATE: &str = "symrs::math::real_polygamma_domain";

/// Principal real ProductLog source domain: x >= -1/e.
pub const REAL_PRODUCT_LOG_DOMAIN_PREDICATE: &str = "symrs::math::real_product_log_domain";

/// Open principal ProductLog branch required for its derivative: x > -1/e.
pub const REAL_PRODUCT_LOG_DERIVATIVE_DOMAIN_PREDICATE: &str =
    "symrs::math::real_product_log_derivative_domain";
