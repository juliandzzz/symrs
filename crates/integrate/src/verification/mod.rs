use symrs::math::simplify_elementary;
use symrs_core::{Expr, Symbol};

use crate::rule::algebraic;

mod derivative;
mod exact;
mod sampling;

pub(crate) use exact::proves_zero as proves_exact_zero;

/// Verification is post-hoc; it never changes the chosen rule or outcome.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum VerificationMode {
    /// No evidence is collected.
    #[default]
    Off,
    /// Differentiate the primitive and prove `F' - f = 0` exactly.
    Symbolic,
    /// Compare finite differences at deterministic real points.
    Numeric,
    /// Run the symbolic and numerical checks independently.
    Both,
}

/// Numerical evidence from deterministic, real-domain sample points.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NumericVerification {
    Passed {
        /// Number of usable sample points.
        samples: usize,
        /// Largest residual, scaled to the local magnitude.
        max_scaled_error: f64,
    },
    Mismatch {
        /// The sample point with the excessive residual.
        point: f64,
        expected: f64,
        observed: f64,
    },
    Inconclusive {
        samples: usize,
    },
}

/// Derivative evidence for one solved result. Failure to establish the symbolic
/// identity is not proof of a counterexample; a numerical mismatch is reported
/// separately from insufficient samples.
#[derive(Clone, Debug, PartialEq)]
pub struct VerificationReport {
    symbolic: Option<bool>,
    numeric: Option<NumericVerification>,
}

impl VerificationReport {
    /// `None` when symbolic checking was not requested.
    pub fn symbolic_certified(&self) -> Option<bool> {
        self.symbolic
    }
    /// Numerical evidence, when numerical checking was requested.
    pub fn numeric(&self) -> Option<NumericVerification> {
        self.numeric
    }

    /// True if at least one check passed and no numerical mismatch was found.
    /// A sampling pass is evidence, not an exact proof.
    pub fn is_verified(&self) -> bool {
        !matches!(self.numeric, Some(NumericVerification::Mismatch { .. }))
            && (self.symbolic == Some(true)
                || matches!(self.numeric, Some(NumericVerification::Passed { .. })))
    }
}

/// Checks a claimed primitive independently of integration, under the same
/// unchecked algebraic and real-branch conventions as the integrator.
pub fn verify(
    integrand: &Expr,
    primitive: &Expr,
    variable: &Symbol,
    mode: VerificationMode,
) -> Option<VerificationReport> {
    if mode == VerificationMode::Off {
        return None;
    }
    let symbolic = matches!(mode, VerificationMode::Symbolic | VerificationMode::Both)
        .then(|| symbolic(integrand, primitive, variable));
    let numeric = matches!(mode, VerificationMode::Numeric | VerificationMode::Both)
        .then(|| sampling::check(integrand, primitive, variable));
    Some(VerificationReport { symbolic, numeric })
}

fn symbolic(integrand: &Expr, primitive: &Expr, variable: &Symbol) -> bool {
    let Some(derived) = derivative::with_witness(integrand, primitive, variable) else {
        return false;
    };
    let residual = Expr::add([derived, Expr::mul([Expr::integer(-1), integrand.clone()])]);
    let Ok(residual) = algebraic(&residual) else {
        return false;
    };
    let zero = Expr::integer(0);
    if residual == zero {
        return true;
    }
    proves_exact_zero(&residual)
        || simplify_elementary(&residual).is_ok_and(|candidate| {
            candidate == zero || (candidate != residual && proves_exact_zero(&candidate))
        })
}
