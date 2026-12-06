//! Exact symbolic algebra, calculus, equation solving, and numerical evaluation.

#![allow(clippy::mutable_key_type)]

mod elementary;
mod expr_ext;
mod io;

/// Mathematical algorithms and their domain-specific types.
pub mod math;
/// Everyday exact symbolic algebra and calculus.
pub mod prelude;
/// Goal-directed simplification of symbolic expressions.
pub mod simplification;
mod summation;
mod transform;

// Symbolic expressions.
pub use elementary::{abs, cos, exp, ln, pi, sin, sqrt, tan};
pub use expr::{DomainCondition, Expr, ExprError, ExprView, FunctionSymbol, Symbol};
pub use expr_ext::{ExprExt, FactorExprError, SeriesAtPointError, compile, diff};
pub use polynomial::{Polynomial, PolynomialError};
pub use symrs_algebra::polynomial;
pub use symrs_algebra::*;
pub use symrs_core::expr;
pub use symrs_core::pattern;
pub use symrs_core::rewrite;
pub use symrs_core::traversal;
pub use symrs_core::*;
pub use traversal::{free_symbols, substitute};

// Reasoning and rewriting.
pub use math::{
    AssumptionError, Assumptions, BranchCondition, EquationRootCertainty, MAX_ASSUMPTION_FACTS,
    MAX_PIECEWISE_BRANCHES, MAX_PIECEWISE_EQUATION_ROOTS, Piecewise, PiecewiseBranch,
    PiecewiseEquationError, PiecewiseEquationRoot, PiecewiseError, PiecewiseEvaluation, Predicate,
    UnresolvedBranchResult, UnresolvedPiecewiseBranch, solve_piecewise_polynomial_equation,
};
pub use math::{
    BranchAwareSimplificationCertificate, BranchAwareSimplifyError,
    simplify_nonnegative_square_root, verify_branch_aware_simplification_certificate,
};
pub use math::{
    DEFAULT_TRIG_IDENTITY_EXPRESSION_NODE_LIMIT, DEFAULT_TRIG_IDENTITY_REWRITE_LIMIT,
    DomainImplication, GuardResult, MAX_DOMAIN_REASONING_CONDITIONS, MAX_DOMAIN_REASONING_STEPS,
    PredicateDecision, REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE,
    REAL_OUTSIDE_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE,
    TrigIdentityError, TrigIdentityGoal, TrigIdentityLimits, TrigIdentityResource,
    TrigIdentityResult, all_exact_fractions, all_exact_integers, all_exact_rationals, exact_equal,
    exact_greater_or_equal, exact_integer_greater_than, exact_integer_less_or_equal,
    exact_integer_less_than, exact_less_or_equal, exact_less_than, exact_not_equal,
    implies_condition, is_exact_fraction, is_exact_integer, is_exact_negative, is_exact_positive,
    is_exact_rational, remove_redundant_conditions, trig_identity, trig_identity_with_limits,
};
pub use math::{
    ElementarySimplifyError, EquivalenceOutcome, decide_equivalence, is_zero_expression,
    simplify_elementary,
};
pub use math::{
    ExprBindings, ExprMatchError, ExprMatchLimits, ExprMatchResult, ExprPattern, ExprPatternError,
    PatternRewriteRule, RewriteError, RewriteLimits, RewriteOutcome, RewritePass, RewriteResource,
    RewriteTermination, match_expr, rewrite_once, rewrite_to_fixed_point,
};
pub use math::{
    GoalSimplificationCertificate, GoalSimplificationError, GoalSimplificationFailure,
    GoalSimplificationGoal, simplify_for_goal, verify_goal_simplification_certificate,
};
pub use math::{
    GuardedCancellationCertificate, GuardedCancellationError, GuardedCancellationResource,
    GuardedCancellationRuleId, certify_guarded_cancellation,
    verify_guarded_cancellation_certificate,
};
pub use math::{
    INVERSE_HYPERBOLIC_REAL_POSITIVE_DOMAIN_PREDICATE, InverseHyperbolicError,
    REAL_NONNEGATIVE_DOMAIN_PREDICATE, expand_real_inverse_hyperbolic,
    rewrite_inverse_hyperbolic_reciprocal_argument,
};
pub use math::{
    RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, REAL_RATIONAL_POWER_DOMAIN_PREDICATE,
    real_rational_power,
};
pub use math::{RationalContinuityDomainCheck, RationalContinuityHead};
pub use rewrite::{RewriteRule, SimplifyResult, rewrite_bottom_up, simplify};
pub use simplification::{
    SimplificationError, SimplificationResult, SimplifyGoal, SimplifyLimits, SimplifyResource,
    SimplifyUnsupported, combine_fractional_powers, complex_conjugate, complex_expand, complex_im,
    complex_re, expand_log, logcombine, radsimp, simplify_full, sqrtdenest, trigsimp,
};
pub use transform::{
    CheckedEvidence, CheckedTransformation, InvalidCandidateReason, RationalPolynomialEvidence,
    ResourceLimit, TransformCandidate, TransformError, TransformLimits, UnsupportedFeature,
    check_transform_candidate, check_transform_candidate_with_limits,
    compose_checked_transformations, propose_rational_cancellation,
    propose_rational_cancellation_with_limits, rational_cancellation,
    rational_cancellation_with_limits,
};

// Algebra.
pub use self::math::{
    DEFAULT_NONCOMMUTATIVE_LIMITS, FreeAssociativePolynomial, FreeAssociativeWord,
    NoncommutativeError, NoncommutativeLimits, NoncommutativeResource,
};
pub use math::{
    AlgebraicInverseCertificate, AlgebraicNumber, AlgebraicNumberError, AlgebraicNumberField,
    MAX_ALGEBRAIC_ELEMENT_INPUT_DEGREE, MAX_ALGEBRAIC_FIELD_COEFFICIENT_BITS,
    MAX_ALGEBRAIC_FIELD_DEGREE, MAX_IRREDUCIBILITY_CERTIFICATE_PRIME,
};
pub use math::{CoefficientDomain, RationalField, RationalFieldError, RationalFunctionField};
pub use math::{ComplexSemantic, ComplexSemanticError, GaussianRational, GaussianRationalError};
pub use math::{
    CrtSolution, MAX_CRT_COMBINED_MODULUS_BITS, MAX_MODULAR_EXPONENT_BITS,
    MAX_MODULAR_MODULUS_BITS, MAX_MODULAR_OPERAND_BITS, ModularArithmeticError,
    ModularArithmeticResource, chinese_remainder_pair, modular_inverse, modular_pow,
    modular_remainder, symmetric_residue,
};
pub use math::{
    EliminationError, EliminationLimits, EliminationResource, GroebnerBasis, GroebnerBasisError,
    GroebnerLimits, GroebnerResource, GroebnerStats, ParametricPartialFractionDecomposition,
    ParametricPartialFractionTerm, ParametricRationalDecompositionError,
    PartialFractionDecomposition, PartialFractionTerm, RationalDecompositionError,
    RationalFunction, RationalFunctionError, RationalFunctionMatrix, RationalFunctionMatrixError,
    discriminant, discriminant_with_limits, resultant, resultant_with_limits,
};
pub use math::{
    FactorizationError, FactorizationLimits, FactorizationOutcome, FactorizationResource,
    FactorizationResourceLimit, FactorizationUnsupported, PolynomialFactor,
    PolynomialFactorization, factor_univariate_polynomial,
    factor_univariate_polynomial_with_limits,
};
pub use math::{
    FiniteFieldError, FiniteFieldPolynomial, MAX_FINITE_FIELD_CHARACTERISTIC,
    MAX_FINITE_FIELD_DEGREE, MAX_SQUAREFREE_FACTOR_CHARACTERISTIC, MAX_SQUAREFREE_FACTOR_DEGREE,
    PrimeField, integer_gcd, integer_lcm, is_prime_u64,
};
pub use math::{
    ModuleIdealError, ModuleIdealLimits, ModuleIdealResource, PolynomialIdeal,
    univariate_syzygy_generators, univariate_syzygy_generators_with_limits,
};
pub use math::{
    PolynomialDivision, PolynomialUtilityError, PolynomialUtilityOutcome,
    PolynomialUtilityUnsupported, coefficient_in_variable, coefficient_of_form,
    leading_coefficient_in_variable, polynomial_in_all_variables, polynomial_in_variable,
    polynomial_q, polynomial_q_in, polynomial_q_in_degree_at_most, polynomial_quotient,
    polynomial_quotient_remainder, polynomial_remainder,
};
pub use math::{
    RrefResult, SymbolicExprMatrix, SymbolicMatrixError, SymbolicMatrixLimits,
    SymbolicMatrixResource,
};
pub use math::{
    SparseEliminationStatistics, SparseMatrixError, SparseMatrixLimits, SparseMatrixResource,
    SparseRationalFunctionMatrix,
};

// Solvers.
pub use math::radical_roots;
pub use math::{
    ApproximateRoot, ExactComplexResidual, MAX_NUMERICAL_ROOT_DEGREE,
    MAX_NUMERICAL_ROOT_EXPRESSION_DEPTH, MAX_NUMERICAL_ROOT_EXPRESSION_NODES,
    MAX_NUMERICAL_ROOT_ITERATIONS, MAX_NUMERICAL_ROOT_TERMS, NUMERICAL_ROOT_GUARD_BITS,
    NumericalRootError, NumericalRootFailure, NumericalRootResource, NumericalRootResult,
    ProvedGaussianRationalRoot, RootPrecisionEvidence, nsolve,
};
pub use math::{
    BoundednessCertificate, CertifiedRealAlgebraic, CertifiedRealAlgebraicError,
    InfeasibilityCertificate, LinearProgramError, LinearProgramLimits, LinearProgramOutcome,
    LinearProgramResource, OptimalityCertificate, PolynomialConstraint, PolynomialRelation,
    PolynomialSolutionSet, PolynomialSolveError, PolynomialSolverLimits, PolynomialSolverResource,
    PolynomialSolverStats, RationalInequalityError, RationalInequalityLimits,
    RationalInequalitySolution, RationalInterval, RationalSolutionInterval, RealAlgebraic,
    RealAlgebraicError, RealAlgebraicLimits, RealAlgebraicResource, RealPolynomialSolutionSet,
    RealPolynomialSolveError, RealPolynomialSolverLimits, RealPolynomialSolverResource, RootOf,
    RurCertificate, RurError, RurLimits, RurResource, RurSolutionSet, RurStatistics,
    StandardFormLinearProgram, UnboundednessCertificate, compare_real_algebraics,
    count_real_roots_in_open_interval, real_roots, real_roots_with_limits,
    refine_real_algebraic_to_width, sign_of_real_algebraic, solve_polynomial_system,
    solve_polynomial_system_with_limits, solve_rational_inequalities,
    solve_rational_inequalities_with_limits, solve_real_polynomial_system,
    solve_real_polynomial_system_rur, solve_real_polynomial_system_rur_with_limits,
    solve_real_polynomial_system_with_limits,
};
pub use math::{
    Equation, EquationRelation, FiniteRoot, MAX_SOLVE_SET_COEFFICIENT_BITS, MAX_SOLVE_SET_DEGREE,
    MAX_SOLVE_SET_DOMAIN_CHECKS, MAX_SOLVE_SET_ELIMINATION_CHECKS, MAX_SOLVE_SET_EQUATIONS,
    MAX_SOLVE_SET_EXPRESSION_NODES, MAX_SOLVE_SET_ROOTS, MAX_SOLVE_SET_SYMBOLS,
    MAX_SOLVE_SET_TERMS, ParametricBranch, ParametricBranchResult, ParametricSolutionSet,
    PositiveDimensionalSet, RootMultiplicity, SolveSet, SolveSetError, SolveSetLimits,
    SolveSetResource, SolveSetUnsupported, solve_equation_set, solve_equation_set_with_assumptions,
    solve_equation_set_with_assumptions_and_limits, solve_equation_set_with_limits,
};
pub use math::{
    EquationResidualCertificate, VerifiedRealSolution, ZeroDimensionalResourceError,
    ZeroDimensionalSolutionSet, ZeroDimensionalSolveOutcome, ZeroDimensionalSolverError,
    ZeroDimensionalSolverLimits, ZeroDimensionalSolverMethod, ZeroDimensionalUnsupported,
    solve_zero_dimensional_real_system, solve_zero_dimensional_real_system_with_limits,
};
pub use math::{
    FirstOrderOde, MAX_ODE_EXPRESSION_NODES, MAX_ODE_POWER_MAGNITUDE, OdeError,
    OdeInitialCondition, OdeResourceLimit, OdeSolution, OdeSolveOutcome, OdeUnsupported,
    solve_first_order_ode, solve_first_order_ode_with_initial_condition,
    verify_first_order_ode_solution,
};
pub use math::{
    FirstOrderPde, MAX_PDE_EXPRESSION_NODES, MAX_PDE_RATIONAL_BITS, PdeError, PdeInitialCondition,
    PdeResourceLimit, PdeSolution, PdeSolveOutcome, PdeUnsupported,
    solve_exponential_transport_pde, verify_first_order_pde_solution,
};
pub use math::{
    LinearOdeSystemError, LinearOdeSystemSolution, MAX_LINEAR_ODE_SYSTEM_DIMENSION,
    solve_linear_ode_system,
};
pub use math::{
    SecondOrderForcing, SecondOrderOde, SecondOrderOdeError, SecondOrderOdeKind,
    SecondOrderOdeSolution, solve_second_order_ode, solve_second_order_ode_ivp,
};

// Calculus and integration.
pub use math::ArcTanTerm;
pub use math::{
    AsymptoticSeries, LaurentDomain, LaurentError, LaurentSeries, MAX_LAURENT_EXPONENT_MAGNITUDE,
    MAX_LAURENT_EXPRESSION_NODES, MAX_LAURENT_SERIES_ORDER, MAX_LAURENT_SERIES_TERMS,
    asymptotic_series, laurent_series,
};
pub use math::{
    CertifiedAntiderivative, CheckedReduction, IntegrationReductionLimits,
    IntegrationReductionResource, NativeIntegrationExecution, NativeIntegrationFailure,
    NativeIntegrationStrategy, NativeIntegrationTrace, ReductionCandidate, ReductionCheckError,
    ReductionEvidence, ResidualIntegral, ResidualResolutionMethod, check_reduction,
    check_reduction_with_limits, integrate_native, integrate_native_with_limits,
    replace_residual_with_reduction, resolve_checked_reduction,
};
pub use math::{
    CertifiedLimit, DEFAULT_LIMIT_EXPRESSION_NODE_LIMIT, DifferentiationError,
    FiniteDifferenceCertificate, GeneralLimitOutcome, IntegrationError, IntegrationResource,
    LimitCertificate, LimitCertificateEvidence, LimitCoordinateChange, LimitDirection, LimitError,
    LimitLeadingTerm, LimitLimits, LimitOutcome, LimitSign, LimitTarget, LimitValue, LogAbsTerm,
    MAX_LIMIT_TAYLOR_ORDER, MAX_RATIONAL_INTEGRATION_COEFFICIENT_BITS,
    MAX_RATIONAL_INTEGRATION_DEGREE, MAX_RATIONAL_PARTIAL_FRACTION_DIMENSION,
    MAX_TAYLOR_SERIES_ORDER, MAX_TAYLOR_SERIES_POWER_EXPONENT, RationalIntegral,
    RationalIntegrationLimits, RationalIntegrationTimings, SeriesError, TaylorSeries,
    TaylorSeriesStatistics, differentiate, differentiate_with_symbolic_functions,
    integrate_rational, integrate_rational_with_limits, integrate_rational_with_limits_and_timings,
    integrate_rational_with_timings, limit, limit_at, limit_at_with_assumptions, taylor_series,
};
pub use math::{
    CompositeTransformError, FactoredLogRatioCertificate, certify_factored_logarithmic_ratio,
    verify_factored_logarithmic_ratio_certificate,
};
pub use math::{
    DefiniteIntegralCertificate, DefiniteIntegralDivergence, DefiniteIntegralEndpoint,
    DefiniteIntegralLimits, DefiniteIntegralMethod, DefiniteIntegralOutcome,
    DefiniteIntegralResourceLimit, DefiniteIntegralUnsupported, FiniteDefiniteIntegral,
    LAPLACE_CONVERGENCE_DOMAIN_PREDICATE, LAPLACE_TIME_DOMAIN_PREDICATE, LaplaceTermCertificate,
    LaplaceTransformCertificate, LaplaceTransformDirection, LaplaceTransformOutcome,
    LaplaceTransformValue, definite_integral, definite_integral_with_limits,
    inverse_laplace_transform, inverse_laplace_transform_with_limits, laplace_transform,
    laplace_transform_with_limits,
};
pub use math::{
    LogPowerMonomialError, LogPowerMonomialLimits, LogPowerMonomialResource,
    MAX_LOG_POWER_MONOMIAL_DEGREE, MAX_LOG_POWER_MONOMIAL_EXPONENT, integrate_log_power_monomial,
    integrate_log_power_monomial_with_limits,
};
pub use math::{
    MAX_RATIONAL_TAYLOR_POINT_COEFFICIENT_BITS,
    MAX_RATIONAL_TAYLOR_POINT_ESTIMATED_COEFFICIENT_BITS,
    MAX_RATIONAL_TAYLOR_POINT_EXPRESSION_NODES, MAX_RATIONAL_TAYLOR_POINT_ORDER,
    MAX_RATIONAL_TAYLOR_POINT_POWER_EXPONENT, MAX_RATIONAL_TAYLOR_POINT_WORK_UNITS,
    RationalTaylorSeriesAtPoint, RationalTaylorSeriesAtPointError, rational_taylor_series_at_point,
};

// Summation.
pub use math::{
    CertifiedFiniteSum, EndpointCertificate, FiniteSumCertificateError, IntegerIndexDomain,
    IntegerIndexRange, PowerSumEndpointCertificate, SymbolicPowerSumFormula,
    certified_hypergeometric_sum, certified_hypergeometric_sum_with_limits, symbolic_power_sum,
};
pub use math::{
    CreativeTelescopingCertificate, CreativeTelescopingError, creative_telescoping_geometric_sum,
};
pub use math::{
    DifferentialOreOperator, FiniteSumError, FiniteSumLimits, FiniteSumMethod, FiniteSumResource,
    FiniteSumResult, GosperCertificate, GosperError, GosperLimits, GosperResource,
    GosperUnsupported, MAX_ORE_ACTION_INPUT_DEGREE, MAX_ORE_COEFFICIENT_BITS, MAX_ORE_INPUT_TERMS,
    MAX_ORE_TERMS, MAX_ORE_TOTAL_DEGREE, MAX_ORE_WORK_STEPS, OreError,
    finite_polynomial_geometric_sum, finite_rational_geometric_sum,
    finite_rational_geometric_sum_with_limits, gosper_antidifference,
    gosper_antidifference_with_limits, normalize_shift_quotient,
};
pub use summation::{MAX_POWER_SUM_DEGREE, SumError, finite_power_sum, power_sum_polynomial};

// Special functions.
pub use math::{
    BesselError, BesselResource, HYPERGEOMETRIC_LOWER_PARAMETERS_DOMAIN_PREDICATE,
    HypergeometricError, HypergeometricResource, MAX_BESSEL_ORDER,
    MAX_HYPERGEOMETRIC_PARAMETER_COUNT, MAX_SPECIAL_FUNCTION_EXPRESSION_NODES, bessel_i,
    bessel_i_derivative, bessel_i_recurrence_rhs, bessel_j, bessel_j_derivative,
    bessel_j_recurrence_rhs, bessel_k, bessel_k_derivative, bessel_k_recurrence_rhs, bessel_y,
    bessel_y_derivative, bessel_y_recurrence_rhs, hypergeometric_pfq,
    hypergeometric_pfq_derivative,
};
pub use math::{
    GAMMA_DUPLICATION_DOMAIN_PREDICATE, GAMMA_REFLECTION_DOMAIN_PREDICATE,
    MAX_GAMMA_HALF_INTEGER_STEPS, SpecialFunctionError, SpecialFunctionRequest,
    gamma_duplication_rhs, gamma_reflection_rhs, normalize_special_function,
};
pub use math::{
    GammaError, MAX_GAMMA_INTEGER_ARGUMENT, REAL_ERF_DOMAIN_PREDICATE, REAL_GAMMA_DOMAIN_PREDICATE,
    digamma, digamma_successor, erf, gamma, gamma_derivative, gamma_successor,
};
pub use math::{
    MAX_EXACT_NEGATIVE_POLYLOG_ORDER, MAX_EXACT_NEGATIVE_ZETA_ORDER,
    POLYLOG_POWER_SERIES_DOMAIN_PREDICATE, PolylogError, REAL_POLYLOG_ORDER_ONE_DOMAIN_PREDICATE,
    ZetaError, polylog, polylog_with_order, zeta,
};
pub use math::{
    MAX_LEGENDRE_DEGREE, OrthogonalPolynomialError, PolyGammaError,
    REAL_POLYGAMMA_DOMAIN_PREDICATE, associated_laguerre_polynomial, chebyshev_t_polynomial,
    chebyshev_u_polynomial, hermite_h_polynomial, hermite_he_polynomial, laguerre_l_polynomial,
    legendre_inner_product, legendre_polynomial, polygamma, polygamma_derivative,
};
pub use math::{
    SpecialEvalError, SpecialFunction, eval_bessel_i_f64, eval_bessel_j_f64, eval_bessel_k_f64,
    eval_bessel_y_f64, eval_cos_integral_f64, eval_digamma_f64, eval_dilog_f64,
    eval_elliptic_e_f64, eval_elliptic_k_f64, eval_erf_f64, eval_erfc_f64, eval_erfi_f64,
    eval_exp_integral_ei_f64, eval_fresnel_c_f64, eval_fresnel_s_f64, eval_gamma_f64,
    eval_lgamma_f64, eval_polygamma_f64, eval_sin_integral_f64, eval_special_batch_f64,
    eval_zeta_f64,
};

// Numeric evaluation and expression I/O.
pub use math::CacheGeometry;
pub use math::{
    BinaryPrecision, HighPrecisionComplex, HighPrecisionError, HighPrecisionReal,
    MAX_BINARY_PRECISION_BITS, MAX_NUMERIC_EVALUATION_DEPTH, MAX_NUMERIC_EVALUATION_NODES,
    MAX_NUMERIC_MAGNITUDE_BITS, MAX_NUMERIC_POWER_EXPONENT, MAX_NUMERIC_RATIONAL_BITS,
    MAX_NUMERIC_SERIES_ITERATIONS, MAX_NUMERIC_TRIG_ARGUMENT, MIN_BINARY_PRECISION_BITS,
    NumericEvaluationError, evaluate_complex, evaluate_real,
};
pub use math::{
    CodegenError, emit_optimized_c, emit_optimized_rust, generate_c_source, generate_rust_source,
};
pub use math::{
    CompiledEvaluator, CompiledEvaluatorCompileError, MAX_COMPILED_EVALUATION_DEPTH,
    MAX_COMPILED_EVALUATION_INSTRUCTIONS, MAX_COMPILED_EVALUATION_VISITS,
};
pub use math::{
    ContinuousGrid, DiscreteGrid, IterationEstimate, NumericalIntegrator, Sample, VegasError,
    VegasResult, VegasRng,
};
pub use math::{
    DEFAULT_EXPR_IO_MAX_NUMERIC_POWER_EXPONENT, ExprIoError, ExprIoLimits, ExprIoResource,
    FormatOptions, ParseMode, deserialize_expr, deserialize_expr_with_limits, format_expr,
    parse_expr, parse_expr_with_limits, parse_expr_with_mode, parse_mathematica, pretty_expr,
    pretty_expr_with_limits, serialize_expr, serialize_expr_with_limits, to_mathematica, to_mathml,
};
pub use math::{
    MAX_NUMERICAL_IVP_ATTEMPTS, MAX_NUMERICAL_IVP_DIMENSION, MAX_NUMERICAL_IVP_PARAMETERS,
    MAX_NUMERICAL_IVP_PRECISION_BITS, NUMERICAL_IVP_GUARD_BITS, NumericalIvp, NumericalIvpError,
    NumericalIvpOptions, NumericalIvpResult, NumericalIvpStatistics, integrate_ivp,
};
pub use math::{
    MAX_OPTIMIZED_EVALUATION_DEPTH, MAX_OPTIMIZED_EVALUATION_INSTRUCTIONS,
    MAX_OPTIMIZED_EVALUATION_VISITS, OpCounts, OptFunction, OptOp, OptimizationError,
    OptimizedEvaluationError, OptimizedProgram, optimize_for_evaluation,
    optimize_for_evaluation_with_variables,
};
pub use math::{
    MAX_PLOT_EXPRESSION_DEPTH, MAX_PLOT_EXPRESSION_NODES, MAX_PLOT_PRECISION_BITS,
    MAX_PLOT_SAMPLES, MAX_PLOT_TITLE_BYTES, PLOT_SVG_HEIGHT, PLOT_SVG_WIDTH, PlotError,
    PlotInterval, PlotSample, PlotSampleOutcome, PlotSeries, sample_real_expression,
    sample_serialized_real_expression,
};

// Mathematical structures.
pub use self::math::{
    DEFAULT_QUANTUM_LIMITS, FockState, LadderKind, LadderOperator, QuantumAlgebra, QuantumLimits,
    QuantumOperator, QuantumOperatorError, QuantumResource, QuantumStatistics,
};
pub use math::{BaseDimension, Dimension, DimensionError, Quantity, Unit, UnitError};
pub use math::{
    ClassicalMechanicsError, ClassicalMechanicsUnsupported, ClassicalSystem1D, Equilibria,
    SmallOscillationFrequency,
};
pub use math::{
    CombinatoricsError, CombinatoricsLimits, MAX_ENUMERATED_PARTITIONS, MAX_OGF_DEGREE,
    MAX_PARTITION_DEGREE, OrdinaryGeneratingFunction, integer_partitions,
    integer_partitions_with_limits, partition_generating_function,
    partition_generating_function_with_limits, partition_number, partition_number_with_limits,
};
pub use math::{
    DiscreteDistribution, ExactMoment, ExactVariance, MAX_STATISTICS_BINOMIAL_TRIALS,
    MAX_STATISTICS_MOMENT_ORDER, MAX_STATISTICS_PARAMETER_BITS, MAX_STATISTICS_SAMPLE_SIZE,
    MAX_STATISTICS_SUPPORT_SIZE, StatisticsError, combination_count,
};
pub use math::{GeometryError, Line2, LineIntersection, MAX_GEOMETRY_DIMENSION, Point, Vector};
pub use math::{GroupTheoryError, MAX_DERIVED_SUBGROUP_INPUT_ORDER, derived_subgroup};
pub use math::{
    MAX_PERMUTATION_GROUP_DEGREE, MAX_PERMUTATION_GROUP_ORDER, Permutation, PermutationError,
    PermutationGroup, PermutationGroupError, PermutationGroupLimits,
};

// Domain entrypoints.
pub use math::{
    calculus, clifford, holonomic, lie, logic, numeric as numerics, pde, q_hypergeom,
    real_geometry, solving as solvers, special, vector_calculus,
};

// PDE discretization (stencils & FEM weak-form assembly).
pub use math::discretize;
