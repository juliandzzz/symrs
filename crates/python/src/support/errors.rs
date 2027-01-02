//! Python exception policy for kernel errors. Cancellation takes precedence over
//! the domain fallback, including errors returned after a detached scope ends.

use std::fmt::Display;

use pyo3::PyErr;
use pyo3::exceptions::{
    PyIndexError, PyNotImplementedError, PyOSError, PyOverflowError, PyRuntimeError, PyTypeError,
    PyValueError, PyZeroDivisionError,
};
use symrs::holonomic::HypergeometricTermError;
use symrs::math::declarations::DeclarationError;
use symrs::math::diffeq::coefficients::LinearDeError;
use symrs::math::diffeq::diff_algebra::{DiffAlgebraError, eds::EdsError};
use symrs::math::exact_sums::SummationError;
use symrs::math::higher_order_ode::HigherOrderOdeError;
use symrs::math::hopf::decorated::RenormalizationError;
use symrs::math::multivariate_ore;
use symrs::math::multivariate_series::{AsymptoticSeriesError, MultivariateTaylorError};
use symrs::math::pde::PdeAnalysisError;
use symrs::math::recurrence_solver::RecurrenceSolveError;
use symrs::math::residue::ResidueError;
use symrs::math::simplify::polynomial::PolynomialExprError;
use symrs::math::solving::{
    diophantine::DiophantineError, equations::SolveError, homotopy::HomotopyError,
    parametric_lp::ParametricLpError,
};
use symrs::math::transcendental_solver::TranscendentalSolveError;
use symrs::math::{
    CreativeTelescopingError, DefiniteIntegralUnsupported, FiniteSumCertificateError,
    FiniteSumError, GosperError, GosperUnsupported, GroebnerBasisError, LaurentError,
    LinearOdeSystemError, LinearProgramError, OdeError, PdeError, RealAlgebraicError,
    SecondOrderOdeError, SeriesError,
};
use symrs::math::{DefiniteIntegralError, ElementarySimplifyError, IntervalError};
use symrs::q_hypergeom::QHypergeometricError;
use symrs::real_geometry::GeometryError as CadError;
use symrs::summation::SumError;
use symrs_algebra::{ExtensionError, ball::Error as BallError};
use symrs_ant::AntError;
use symrs_continuum::integrable_pde::zero_curvature::CurvatureError;
use symrs_crypto::{
    boolean_gb::GroebnerError,
    coding::LinearCodeError,
    cyclotomic::CyclotomicError,
    ecc::EccError,
    ext_field::ExtFieldError,
    lattice::LatticeError,
    zk::{TableAuditError, ZkError},
};
use symrs_diffgeom::{
    AdmError, FormError, GeometryError, KillingConservedQuantityError, PetrovError,
};
use symrs_hep::{flow::CacheError, graph::renormalization::MsError, ibp::IbpCacheError};
use symrs_logic::rewriting::UnificationError;
use symrs_ml::matrix_calc::witness::MatrixWitnessError;
use symrs_qft::lattice::irreps::IrrepError;

use self::Exception::*;
use super::cancel;

/// For native types with a more specific contract than the default `ValueError`.
pub(crate) trait PyErrorMapping {
    fn into_py_err(self) -> PyErr;
}

pub(crate) fn symrs_error(error: impl Display) -> PyErr {
    Value.raise(error)
}

enum Exception {
    Value,
    Overflow,
    Runtime,
    Unsupported,
    Type,
    Index,
    ZeroDivision,
}

impl Exception {
    fn raise(self, error: impl Display) -> PyErr {
        cancel::map_error(error.to_string(), |message| match self {
            Value => PyValueError::new_err(message),
            Overflow => PyOverflowError::new_err(message),
            Runtime => PyRuntimeError::new_err(message),
            Unsupported => PyNotImplementedError::new_err(message),
            Type => PyTypeError::new_err(message),
            Index => PyIndexError::new_err(message),
            ZeroDivision => PyZeroDivisionError::new_err(message),
        })
    }
}

// Preserve the native Display message unless an arm delegates to an inner error.
macro_rules! map_errors {
    ($ty:ty { $($pattern:pat => $kind:expr),+ $(,)? }) => {
        impl PyErrorMapping for $ty {
            fn into_py_err(self) -> PyErr {
                let exception = match self { $($pattern => $kind),+ };
                exception.raise(self)
            }
        }
    };
}

map_errors!(ExtensionError {
    Self::ResourceLimit => Overflow,
    _ => Value,
});

map_errors!(PolynomialExprError {
    Self::DenseSize | Self::Allocation(_) => Overflow,
    _ => Value,
});

map_errors!(DeclarationError {
    Self::UnaryArity | Self::EqualityArity => Type,
    _ => Value,
});

map_errors!(IntervalError {
    Self::Definite(error) => return error.into_py_err(),
    Self::NonReal | Self::DiscontinuousDomain | Self::IncompatiblePiBounds
    | Self::UnverifiedPrimitive => Unsupported,
    _ => Value,
});

map_errors!(DefiniteIntegralError {
    Self::Divergent(reason) => return symrs_error(reason),
    Self::Unsupported(reason @ (DefiniteIntegralUnsupported::InvalidInterval
        | DefiniteIntegralUnsupported::OtherVariables)) => return symrs_error(reason),
    Self::Unsupported(DefiniteIntegralUnsupported::CertificateMismatch) => Runtime,
    Self::ResourceLimit(_)
    | Self::Simplification(ElementarySimplifyError::ResourceLimit { .. }) => Overflow,
    Self::Assumptions(_) => Value,
    _ => Unsupported,
});

map_errors!(ResidueError {
    Self::ExpansionLimit => Overflow,
    Self::UnsupportedExpression(_) | Self::UncertifiedGerm(_) | Self::UncertifiedDomain(_) => Unsupported,
    Self::Laurent(error) => return error.into_py_err(),
    Self::Cancelled(_) | Self::UnsupportedPoint | Self::Expression(_) => Value,
});

map_errors!(MultivariateTaylorError {
    Self::WorkLimit => Overflow,
    Self::UnsupportedExpression(_) | Self::UncertifiedDomain | Self::Differentiation(_) => Unsupported,
    Self::Cancelled(_) | Self::InvalidVariables | Self::DependentCenter
    | Self::Gamma(_) | Self::PolyGamma(_) | Self::Expression(_) => Value,
});

map_errors!(LaurentError {
    Self::Cancelled(_) | Self::Taylor(SeriesError::Cancelled(_)) => Value,
    Self::OrderLimitExceeded { .. } | Self::PowerLimitExceeded { .. }
    | Self::ExpressionLimitExceeded { .. } | Self::ExponentLimitExceeded { .. }
    | Self::TermLimitExceeded { .. } | Self::InsufficientExpansionOrder { .. }
    | Self::LeadingTermUndetermined { .. }
    | Self::Taylor(SeriesError::OrderLimitExceeded { .. }
        | SeriesError::PowerLimitExceeded { .. } | SeriesError::AllocationFailed { .. }) => Overflow,
    _ => Unsupported,
});

map_errors!(AsymptoticSeriesError {
    Self::ExponentOverflow => Overflow,
    Self::NonInvertibleDivisor => ZeroDivision,
    _ => Value,
});

map_errors!(SummationError {
    Self::Gosper(inner) => return inner.into_py_err(),
    Self::Hypergeometric(inner) => return inner.into_py_err(),
    Self::Creative(inner) => return inner.into_py_err(),
    Self::Finite(inner) => return inner.into_py_err(),
    Self::PowerSum(inner) => return inner.into_py_err(),
    Self::IndexBits | Self::ExponentRange | Self::PowerDegree | Self::PowerBits
    | Self::NodeLimit | Self::Traversal | Self::Degree | Self::CoefficientBits => Overflow,
    Self::InfiniteEndpoints | Self::InfiniteStart | Self::NonconstantNumerator
    | Self::NotPSeries | Self::MultivariateSeries | Self::DivergentSeries
    | Self::NoClosedForm | Self::UnsupportedExpression(_) => Unsupported,
    _ => Value,
});

map_errors!(GosperError {
    Self::ResourceLimit(_) => Overflow,
    Self::Unsupported(GosperUnsupported::ZeroShiftQuotient) => Value,
    Self::Unsupported(_) => Unsupported,
    Self::InvalidCertificate => Runtime,
    _ => Value,
});

map_errors!(HypergeometricTermError {
    Self::ZeroTerm => Value,
    Self::ResourceLimit { .. } => Overflow,
    Self::RationalFunction(inner) => return symrs_error(inner),
    _ => Unsupported,
});

map_errors!(FiniteSumError {
    Self::ResourceLimit(_) => Overflow,
    Self::OtherVariable(_) => Unsupported,
    Self::InvalidCertificate => Runtime,
    Self::Gosper(error) => return error.into_py_err(),
    _ => Value,
});

map_errors!(SumError {
    Self::DegreeLimit { .. } => Overflow,
    _ => Value,
});

map_errors!(FiniteSumCertificateError {
    Self::PowerSum(error) => return error.into_py_err(),
    Self::FiniteSum(error) => return error.into_py_err(),
    Self::NoTelescopingClosedForm => Unsupported,
    Self::InvalidPowerSumCertificate | Self::InvalidFiniteDifferenceCertificate => Runtime,
    _ => Value,
});

map_errors!(CreativeTelescopingError {
    Self::InvalidCertificate => Runtime,
    Self::FiniteSum(error) => return error.into_py_err(),
    Self::Gosper(error) => return error.into_py_err(),
    _ => Value,
});

map_errors!(AntError {
    Self::Cancelled(reason) => return symrs_error(reason),
    Self::Unsupported(_) => Unsupported,
    Self::ResourceLimit(_) | Self::Arithmetic(_) | Self::Numeric(_) => Runtime,
    Self::InvalidInput(_) | Self::NotPrime(_) => Value,
});

map_errors!(GeometryError {
    Self::Index { .. } | Self::TensorSlot { .. } => Index,
    _ => Value,
});

map_errors!(AdmError {
    Self::Geometry(error) => return error.into_py_err(),
    _ => Value,
});

map_errors!(FormError {
    Self::Geometry(error) => return error.into_py_err(),
    _ => Value,
});

map_errors!(PetrovError {
    Self::Geometry(error) => return error.into_py_err(),
    _ => Value,
});

map_errors!(KillingConservedQuantityError {
    Self::Geometry(error) => return error.into_py_err(),
    _ => Value,
});

map_errors!(multivariate_ore::Error {
    Self::ResourceLimit(_) | Self::ExponentOverflow => Overflow,
    Self::VerificationFailed => Runtime,
    _ => Value,
});

map_errors!(QHypergeometricError {
    Self::ResourceLimit { .. } | Self::TelescoperOrderLimit(_) => Overflow,
    Self::InvalidCertificate => Runtime,
    _ => Value,
});

map_errors!(ParametricLpError {
    Self::Limit(_) | Self::LinearProgram(LinearProgramError::ResourceLimit { .. })
    | Self::Algebraic(RealAlgebraicError::ResourceLimit { .. })
    | Self::Geometry(CadError::ResourceLimit { .. }) => Overflow,
    Self::Invariant(_) | Self::LinearProgram(LinearProgramError::InvariantViolation(_))
    | Self::Algebraic(RealAlgebraicError::InvariantViolation(_))
    | Self::Geometry(CadError::Invariant(_)) => Runtime,
    _ => Value,
});

map_errors!(HomotopyError {
    Self::ResourceLimit(_) | Self::DegenerateLifting | Self::ExponentOverflow
    | Self::Ball(BallError::Limit(_)) => Overflow,
    Self::PathTracking { .. } | Self::OverlappingRoots => Runtime,
    _ => Value,
});

map_errors!(LinearDeError {
    Self::ExpressionLimit => Overflow,
    Self::NotApplied => Type,
    Self::Cancelled(_) | Self::InvalidArguments | Self::RepeatedSymbol => Value,
    Self::UnsupportedDomain | Self::UnknownVariable | Self::InvalidOrder(_) | Self::Nonlinear => Unsupported,
});

map_errors!(HigherOrderOdeError {
    Self::ResourceLimit(_) => Overflow,
    Self::UnsupportedForcing | Self::UnsupportedDomain | Self::IrregularSingularPoint => Unsupported,
    _ => Value,
});

map_errors!(LinearProgramError {
    Self::ResourceLimit { .. } => Overflow,
    Self::InvariantViolation(_) => Runtime,
    _ => Value,
});

map_errors!(SolveError {
    Self::ResourceLimit(reason) => return Overflow.raise(reason),
    Self::Unsupported(reason) => return Unsupported.raise(reason),
    _ => Value,
});

impl PyErrorMapping for DiophantineError {
    fn into_py_err(self) -> PyErr {
        Unsupported.raise(self)
    }
}

map_errors!(DiffAlgebraError {
    Self::StepLimit(_) | Self::OrderLimit { .. }
    | Self::Groebner(GroebnerBasisError::ResourceLimit { .. }) => Overflow,
    Self::Groebner(GroebnerBasisError::InvariantViolation(_)) => Runtime,
    _ => Value,
});

map_errors!(EdsError {
    Self::WorkLimit(_) => Overflow,
    _ => Value,
});

map_errors!(PdeAnalysisError {
    Self::Unsupported(_) => Unsupported,
    Self::ResourceLimit => Overflow,
    Self::VerificationFailed(_) => Runtime,
    _ => Value,
});

map_errors!(SecondOrderOdeError {
    Self::ResourceLimit => Overflow,
    Self::UnsupportedEquation | Self::UnsupportedForcing | Self::UncertifiedBoundarySystem => Unsupported,
    Self::VerificationFailed => Runtime,
    _ => Value,
});

map_errors!(LinearOdeSystemError {
    Self::UnsupportedCoupledBlock { .. } => Unsupported,
    Self::SpectralResourceLimit { .. } => Overflow,
    Self::VerificationFailed => Runtime,
    _ => Value,
});

map_errors!(OdeError {
    Self::VerificationFailed => Runtime,
    Self::VerificationResourceLimit => Overflow,
    _ => Value,
});

map_errors!(PdeError {
    Self::VerificationFailed | Self::InitialConditionVerificationFailed => Runtime,
    Self::VerificationResourceLimit => Overflow,
    Self::Analysis(error) => return error.into_py_err(),
    _ => Value,
});

map_errors!(RecurrenceSolveError {
    Self::DegreeLimit(_) | Self::Characteristic(HigherOrderOdeError::ResourceLimit(_)) => Overflow,
    Self::UnsupportedForcing => Unsupported,
    _ => Value,
});

map_errors!(TranscendentalSolveError {
    Self::ResourceLimit => Overflow,
    Self::UnsupportedEquation | Self::UnsupportedPolynomial => Unsupported,
    Self::UndeterminedDomain | Self::Cancelled(_) => Value,
});

map_errors!(IrrepError {
    Self::ElementIndex { .. } => Index,
    Self::DimensionOverflow => Overflow,
    _ => Value,
});

map_errors!(MatrixWitnessError {
    Self::NonRationalSample(_) | Self::InvalidCandidate | Self::Solver(_)
    | Self::Model(_) | Self::Factorization(_) | Self::Evaluation(_) => Runtime,
    _ => Value,
});

map_errors!(UnificationError {
    Self::Logic(error) => return symrs_error(error),
    _ => Value,
});

map_errors!(EccError {
    Self::PointOrderLimit { .. } => Runtime,
    _ => Value,
});

map_errors!(GroebnerError {
    Self::WorkLimit { .. } => Runtime,
    _ => Value,
});

map_errors!(LatticeError {
    Self::LllStepLimitExceeded { .. } | Self::EnumerationLimitExceeded { .. } => Runtime,
    _ => Value,
});

map_errors!(TableAuditError {
    Self::Groebner(error) => return error.into_py_err(),
    _ => Value,
});

map_errors!(ZkError {
    Self::Groebner(error) => return error.into_py_err(),
    _ => Value,
});

map_errors!(LinearCodeError {
    Self::DistanceBudgetExceeded { .. } => Runtime,
    _ => Value,
});

map_errors!(ExtFieldError {
    Self::InverseOfZero => ZeroDivision,
    _ => Value,
});

map_errors!(CyclotomicError {
    Self::SchoolbookLimit { .. } | Self::RootSearchExhausted { .. } => Runtime,
    _ => Value,
});

impl PyErrorMapping for CurvatureError<PyErr> {
    fn into_py_err(self) -> PyErr {
        match self {
            Self::Derivative(error) => error,
            Self::Normalization(error) => symrs_error(error),
        }
    }
}

impl<E: Display> PyErrorMapping for RenormalizationError<E> {
    fn into_py_err(self) -> PyErr {
        match self {
            Self::Hopf(error) => symrs_error(error),
            Self::Target(error) => symrs_error(error),
        }
    }
}

impl PyErrorMapping for MsError<PyErr> {
    fn into_py_err(self) -> PyErr {
        match self {
            Self::Rule(error) => error,
            other => symrs_error(other),
        }
    }
}

impl PyErrorMapping for CacheError {
    fn into_py_err(self) -> PyErr {
        match self {
            Self::Io(error) => PyOSError::new_err(error.to_string()),
            Self::InvalidData(message) => symrs_error(message),
            Self::Series(error) => symrs_error(error),
        }
    }
}

impl PyErrorMapping for IbpCacheError {
    fn into_py_err(self) -> PyErr {
        match self {
            Self::Io(error) if error.kind() != std::io::ErrorKind::InvalidData => error.into(),
            error => symrs_error(error),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::{Python, exceptions::PyTimeoutError};
    use symrs::cancel::Cancelled;

    #[test]
    fn preserves_domain_exceptions_and_cancelled_causes() {
        Python::initialize();
        Python::attach(|py| {
            let timeout = AntError::Cancelled(Cancelled::timeout()).into_py_err();
            assert!(timeout.is_instance_of::<PyTimeoutError>(py));
            let unsupported = AntError::Unsupported("operation").into_py_err();
            assert!(unsupported.is_instance_of::<PyNotImplementedError>(py));
            assert_eq!(
                unsupported.value(py).to_string(),
                "unsupported operation: operation"
            );
            let limit = AntError::ResourceLimit("work").into_py_err();
            assert!(limit.is_instance_of::<PyRuntimeError>(py));
            let overflow = ExtensionError::ResourceLimit.into_py_err();
            assert!(overflow.is_instance_of::<PyOverflowError>(py));
            let invalid = ExtensionError::FieldMismatch.into_py_err();
            assert!(invalid.is_instance_of::<PyValueError>(py));
        });
    }
}
