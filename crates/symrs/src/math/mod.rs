//! Exact mathematical algorithms over expression and specialized algebraic types.

pub use symrs_algebra::*;
pub use symrs_algebra::{
    algebraic_number_field, ball, coefficient_domain, complex_exact, elimination, factorization,
    finite_field, groebner, high_precision, ideals, matrix, modular_arithmetic, modular_coprime,
    multivariate_factorization, number_theory, parametric_polynomial, polynomial_utilities,
    rational_decomposition, rational_function, sparse_matrix, structured_coprime, univariate,
};

// Expression import composes scalar arithmetic with the real-root solver.
#[path = "structures/algebraic_field/expression.rs"]
mod algebraic_scalar_import;
pub use algebraic_scalar_import::AlgebraicScalarImportError;

mod analysis;
pub mod assumption_oracle;
pub use assumption_oracle::{RealGeometryOracle, assumptions_with_real_geometry};
/// Symbolic asymptotic analysis and perturbation methods.
/// Symbolic approximation theory and Gaussian/Newton-Cotes quadrature.
pub mod approximation;
pub mod asymptotics;
/// Symbolic ordinary and partial differential equation solvers.
pub mod diffeq;
mod integration;
/// Numerical evaluation, optimization, and code generation.
pub mod numeric;
mod primitives;
mod reasoning;
pub mod simplify;
/// Symbolic equation solving and related algorithms.
pub mod solving;
/// Exact special functions and their defining identities.
pub mod special;
// Combine special heads, calculus rules and Ore actions without a dependency back-edge.
#[path = "special/registry/mod.rs"]
mod special_function_registry;
pub mod structures;
mod summation;

pub use analysis::calculus;
use analysis::{laurent, limits, taylor_series_extensions};
pub use diffeq::pde;
use integration::{breadth, composite_transforms, definite, reduction};
pub use integration::{cert, risch, structure};
use numeric::{codegen, compiled_eval, eval_optimize, plotting, roots};
use primitives::{complex_branch, domain_predicates, rational_power};
pub use reasoning::elementary_simplification;
pub use reasoning::logic;
pub use reasoning::radical_roots::{radical_roots, radical_roots_with_assumptions};
pub use reasoning::scoped_substitution;
use reasoning::{assumptions, domain_reasoning, numeric_predicates, piecewise, solve_set};
pub use simplify::full_simplification::declarations;
use simplify::{
    bounded_rewrite, branch_aware_simplify, goal_simplification, guarded_cancellation,
    inverse_hyperbolic, trig_identity,
};
use solving::{
    certified_real_algebraic, linear_program, polynomial_solver, rational_inequalities,
    real_algebraic, real_polynomial_solver, real_rur, zero_dimensional_solver,
};
use special::{bessel_hypergeometric, orthogonal_polynomials};
pub use structures::algebraic_field::{MinimalPolynomialError, expr_minimal_polynomial};
use structures::{
    classical_mechanics, geometry, permutation_group, quantum_operators, statistics,
    symbolic_expr_matrix, vector,
};
pub use structures::{
    clifford, combinatorics, fusion, group_theory, hopf, lie, order, quantum_group, superalgebra,
    tensor_ir, units,
};
pub use summation::exact_sums;
pub use summation::multivariate_ore;
use summation::{bounded_finite_sums, creative_telescoping, gosper, hypergeometric_sum, ore};

pub use crate::expr::{
    REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE, REAL_OUTSIDE_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE,
};
pub use crate::io::{
    DEFAULT_EXPR_IO_MAX_NUMERIC_POWER_EXPONENT, ExprIoError, ExprIoLimits, ExprIoResource,
    FormatOptions, ParseMode, ParseOptions, deserialize_expr, deserialize_expr_with_limits,
    format_expr, parse_expr, parse_expr_with, pretty_expr, pretty_expr_with_limits, serialize_expr,
    serialize_expr_with_limits, to_mathematica, to_mathml,
};
pub use algebraic_number_field::{
    AlgebraicInverseCertificate, AlgebraicNumber, AlgebraicNumberError, AlgebraicNumberField,
    MAX_ALGEBRAIC_ELEMENT_INPUT_DEGREE, MAX_ALGEBRAIC_FIELD_COEFFICIENT_BITS,
    MAX_ALGEBRAIC_FIELD_DEGREE, MAX_IRREDUCIBILITY_CERTIFICATE_PRIME,
};
pub use analysis::complex::RiemannPoint;
pub(crate) use analysis::series::taylor_series_with_center;
pub use analysis::series::{
    MAX_TAYLOR_SERIES_ORDER, MAX_TAYLOR_SERIES_POWER_EXPONENT, SeriesError, TaylorSeries,
    TaylorSeriesStatistics, taylor_series,
};
pub use analysis::{
    complex, distributions, fourier_series, integral_transforms, multivariate_series, radii_poly,
    residue,
};
pub use analysis::{transseries, vector_calculus};
pub use assumptions::{
    AssumptionError, AssumptionOracle, Assumptions, GuardResult, LocalFacts, Predicate, refine,
};
pub use bessel_hypergeometric::{
    BesselError, BesselResource, HYPERGEOMETRIC_LOWER_PARAMETERS_DOMAIN_PREDICATE,
    HypergeometricError, HypergeometricResource, MAX_BESSEL_ORDER,
    MAX_HYPERGEOMETRIC_PARAMETER_COUNT, MAX_SPECIAL_FUNCTION_EXPRESSION_NODES, bessel_i,
    bessel_i_derivative, bessel_i_recurrence_rhs, bessel_j, bessel_j_derivative,
    bessel_j_recurrence_rhs, bessel_k, bessel_k_derivative, bessel_k_recurrence_rhs, bessel_y,
    bessel_y_derivative, bessel_y_recurrence_rhs, hypergeometric_pfq,
    hypergeometric_pfq_derivative,
};
pub use bounded_finite_sums::{
    CertifiedFiniteSum, EndpointCertificate, FiniteSumCertificateError, IntegerIndexDomain,
    IntegerIndexRange, PowerSumEndpointCertificate, SymbolicPowerSumFormula,
    certified_hypergeometric_sum, certified_hypergeometric_sum_with_limits, symbolic_power_sum,
};
pub use bounded_rewrite::{
    ExprBindings, ExprMatchError, ExprMatchLimits, ExprMatchResult, ExprPattern, ExprPatternError,
    PatternRewriteRule, RewriteError, RewriteLimits, RewriteOutcome, RewritePass, RewriteResource,
    RewriteTermination, match_expr, rewrite_once, rewrite_to_fixed_point,
};
pub use branch_aware_simplify::{
    BranchAwareSimplificationCertificate, BranchAwareSimplifyError,
    simplify_nonnegative_square_root, verify_branch_aware_simplification_certificate,
};
pub use breadth::{
    LogPowerMonomialError, LogPowerMonomialLimits, LogPowerMonomialResource,
    MAX_LOG_POWER_MONOMIAL_DEGREE, MAX_LOG_POWER_MONOMIAL_EXPONENT, integrate_log_power_monomial,
    integrate_log_power_monomial_with_limits,
};
pub use calculus::REAL_ARCTAN2_DERIVATIVE_DOMAIN_PREDICATE;
pub use calculus::{
    DifferentiationError, REAL_ARCCOSH_DOMAIN_PREDICATE, REAL_ARCSEC_DOMAIN_PREDICATE,
    REAL_ARCSECH_DOMAIN_PREDICATE, REAL_ARCSINH_DOMAIN_PREDICATE,
    REAL_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE,
    REAL_POWER_DOMAIN_PREDICATE, differentiate, differentiate_with_symbolic_functions, real_arccos,
    real_arccosh, real_arcsin, real_arcsinh, real_power, rubi_function,
};
pub use certified_real_algebraic::{
    CertifiedRealAlgebraic, CertifiedRealAlgebraicError, compare_real_algebraics,
    count_real_roots_in_open_interval, refine_real_algebraic_to_width, sign_of_real_algebraic,
};
pub use classical_mechanics::{
    ClassicalMechanicsError, ClassicalMechanicsUnsupported, ClassicalSystem1D, Equilibria,
    SmallOscillationFrequency,
};
pub use codegen::{
    CodegenError, emit_optimized_c, emit_optimized_rust, generate_c_source, generate_rust_source,
};
pub use coefficient_domain::{
    CoefficientDomain, RationalField, RationalFieldError, RationalFunctionField,
};
pub use combinatorics::{
    CombinatoricsError, CombinatoricsLimits, MAX_OGF_DEGREE, OrdinaryGeneratingFunction,
    integer_partitions, integer_partitions_with_limits, partition_generating_function,
    partition_generating_function_with_limits, partition_number, partition_number_with_limits,
};
pub use compiled_eval::{
    CompiledEvaluator, CompiledEvaluatorCompileError, MAX_COMPILED_EVALUATION_DEPTH,
    MAX_COMPILED_EVALUATION_INSTRUCTIONS, MAX_COMPILED_EVALUATION_VISITS,
};
pub use complex_branch::{
    COMPLEX_LOG_BRANCH_PREDICATE, COMPLEX_POWER_BRANCH_PREDICATE, COMPLEX_SQRT_BRANCH_PREDICATE,
    ComplexBranchError, is_exact_nonreal_gaussian, principal_log, principal_power,
    principal_real_arctan2, principal_sqrt,
};
pub use complex_exact::{
    ComplexSemantic, ComplexSemanticError, GaussianRational, GaussianRationalError,
};
pub use composite_transforms::{
    CompositeTransformError, FactoredLogRatioCertificate, certify_factored_logarithmic_ratio,
    verify_factored_logarithmic_ratio_certificate,
};
pub use creative_telescoping::{
    CreativeTelescopingCertificate, CreativeTelescopingError, creative_telescoping_geometric_sum,
};
pub use definite::{
    DefiniteIntegralBound, DefiniteIntegralCertificate, DefiniteIntegralDivergence,
    DefiniteIntegralEndpoint, DefiniteIntegralError, DefiniteIntegralLimits,
    DefiniteIntegralMethod, DefiniteIntegralOutcome, DefiniteIntegralResourceLimit,
    DefiniteIntegralUnsupported, FiniteDefiniteIntegral, IntervalError,
    LAPLACE_CONVERGENCE_DOMAIN_PREDICATE, LAPLACE_TIME_DOMAIN_PREDICATE, LaplaceTermCertificate,
    LaplaceTransformCertificate, LaplaceTransformDirection, LaplaceTransformOutcome,
    LaplaceTransformValue, definite_integral, definite_integral_with_bounds,
    definite_integral_with_limits, integrate_interval, inverse_laplace_transform,
    inverse_laplace_transform_with_limits, laplace_transform, laplace_transform_with_limits,
};
pub use diffeq::higher_order_ode;
pub use diffeq::linear_ode_system::{
    LinearOdeSystemError, LinearOdeSystemSolution, solve_linear_ode_system,
};
pub use diffeq::ode::{
    FirstOrderOde, OdeError, OdeInitialCondition, OdeResourceLimit, OdeSolution, OdeSolveOutcome,
    OdeUnsupported, solve_first_order_ode, solve_first_order_ode_with_initial_condition,
    verify_first_order_ode_solution,
};
pub use diffeq::second_order_ode::{
    SecondOrderForcing, SecondOrderOde, SecondOrderOdeError, SecondOrderOdeKind,
    SecondOrderOdeSolution, solve_second_order_ode, solve_second_order_ode_ivp,
};
pub use diffeq::{DsolveError, DsolveSolution, dsolve, dsolve_with_ics};
pub use domain_reasoning::{
    DomainImplication, MAX_DOMAIN_REASONING_CONDITIONS, MAX_DOMAIN_REASONING_STEPS,
    implies_condition, remove_redundant_conditions,
};
pub use elementary_simplification::{
    ElementarySimplifyError, EquivalenceOutcome, decide_equivalence, is_zero_expression,
    simplify_elementary,
};
pub use elimination::{
    EliminationError, EliminationLimits, EliminationResource, discriminant,
    discriminant_with_limits, resultant, resultant_with_limits,
};
pub use eval_optimize::{
    CacheGeometry, MAX_OPTIMIZED_EVALUATION_DEPTH, MAX_OPTIMIZED_EVALUATION_INSTRUCTIONS,
    MAX_OPTIMIZED_EVALUATION_VISITS, OpCounts, OptFunction, OptOp, OptimizationError,
    OptimizedEvaluationError, OptimizedMultiProgram, OptimizedProgram, optimize_for_evaluation,
    optimize_for_evaluation_with_variables, optimize_many_for_evaluation_with_variables,
};
pub use factorization::{
    FactorizationError, FactorizationLimits, FactorizationOutcome, FactorizationResource,
    FactorizationResourceLimit, FactorizationUnsupported, PolynomialFactor,
    PolynomialFactorization, factor_univariate_polynomial,
    factor_univariate_polynomial_with_limits,
};
pub use finite_field::{
    FiniteFieldError, FiniteFieldPolynomial, MAX_FINITE_FIELD_CHARACTERISTIC,
    MAX_FINITE_FIELD_DEGREE, MAX_SQUAREFREE_FACTOR_CHARACTERISTIC, MAX_SQUAREFREE_FACTOR_DEGREE,
    PrimeField,
};
pub use geometry::{Line2, LineIntersection, Point};
pub use goal_simplification::{
    GoalSimplificationCertificate, GoalSimplificationError, GoalSimplificationFailure,
    GoalSimplificationGoal, simplify_for_goal, verify_goal_simplification_certificate,
};
pub use gosper::{
    GosperCertificate, GosperError, GosperLimits, GosperResource, GosperUnsupported,
    gosper_antidifference, gosper_antidifference_with_limits, normalize_shift_quotient,
};
pub use groebner::{
    GroebnerBasis, GroebnerBasisError, GroebnerLimits, GroebnerResource, GroebnerStats,
};
pub use group_theory::{GroupTheoryError, MAX_DERIVED_SUBGROUP_INPUT_ORDER, derived_subgroup};
pub use guarded_cancellation::{
    GuardedCancellationCertificate, GuardedCancellationError, GuardedCancellationResource,
    GuardedCancellationRuleId, certify_guarded_cancellation,
    verify_guarded_cancellation_certificate,
};
pub use high_precision::{
    BinaryPrecision, HighPrecisionComplex, HighPrecisionError, HighPrecisionReal,
    MAX_BINARY_PRECISION_BITS, MAX_NUMERIC_MAGNITUDE_BITS, MAX_NUMERIC_POWER_EXPONENT,
    MAX_NUMERIC_RATIONAL_BITS, MAX_NUMERIC_SERIES_ITERATIONS, MAX_NUMERIC_TRIG_ARGUMENT,
    MIN_BINARY_PRECISION_BITS,
};
pub use hypergeometric_sum::{
    FiniteDifferenceCertificate, FiniteSumError, FiniteSumLimits, FiniteSumMethod,
    FiniteSumResource, FiniteSumResult, finite_polynomial_geometric_sum,
    finite_rational_geometric_sum, finite_rational_geometric_sum_with_limits,
};
pub use ideals::{
    ModuleIdealError, ModuleIdealLimits, ModuleIdealResource, PolynomialIdeal,
    univariate_syzygy_generators, univariate_syzygy_generators_with_limits,
};
pub use integration::rational::{
    ArcTanTerm, IntegrationError, IntegrationResource, LogAbsTerm, RationalIntegral,
    RationalIntegrationLimits, RationalIntegrationTimings, integrate_rational,
    integrate_rational_with_limits, integrate_rational_with_limits_and_timings,
    integrate_rational_with_timings,
};
pub use inverse_hyperbolic::{
    InverseHyperbolicError, REAL_NONNEGATIVE_DOMAIN_PREDICATE,
    REAL_POSITIVE_DOMAIN_PREDICATE as INVERSE_HYPERBOLIC_REAL_POSITIVE_DOMAIN_PREDICATE,
    expand_real_inverse_hyperbolic, rewrite_inverse_hyperbolic_reciprocal_argument,
};
pub use laurent::{
    AlgebraicSeriesError, LaurentDomain, LaurentError, LaurentSeries,
    MAX_LAURENT_EXPONENT_MAGNITUDE, MAX_LAURENT_EXPRESSION_NODES, MAX_LAURENT_SERIES_ORDER,
    MAX_LAURENT_SERIES_TERMS, SymbolicSeries, SymbolicSeriesError, algebraic_puiseux_branches,
    asymptotic_series, laurent_series, puiseux_power_series, puiseux_series_at,
    symbolic_laurent_series, symbolic_taylor_series,
};
pub use limits::{
    AccumBounds, CertifiedLimit, ComplexLimit, DEFAULT_LIMIT_EXPRESSION_NODE_LIMIT,
    GeneralLimitOutcome, LimitCertificate, LimitCertificateEvidence, LimitCoordinateChange,
    LimitDirection, LimitError, LimitLeadingTerm, LimitLimits, LimitOutcome, LimitSign,
    LimitTarget, LimitValue, MAX_LIMIT_TAYLOR_ORDER, PiecewiseLimitOutcome, complex_limit_at,
    complex_limit_at_angle, limit, limit_at, limit_at_with_assumptions, piecewise_limit_at,
    piecewise_limit_at_with_assumptions,
};
pub use limits::{RationalContinuityDomainCheck, RationalContinuityHead};
pub use linear_program::{
    BoundednessCertificate, InfeasibilityCertificate, LinearProgramError, LinearProgramLimits,
    LinearProgramOutcome, LinearProgramResource, OptimalityCertificate, StandardFormLinearProgram,
    UnboundednessCertificate,
};
pub use matrix::{RationalFunctionMatrix, RationalFunctionMatrixError};
pub use modular_arithmetic::{
    CrtSolution, MAX_CRT_COMBINED_MODULUS_BITS, MAX_MODULAR_EXPONENT_BITS,
    MAX_MODULAR_MODULUS_BITS, MAX_MODULAR_OPERAND_BITS, ModularArithmeticError,
    ModularArithmeticResource, chinese_remainder_pair, modular_inverse, modular_pow,
    modular_remainder, symmetric_residue,
};
pub use multivariate_series::{AsymptoticSeries, AsymptoticSeriesError, BigO};
pub use number_theory::{integer_gcd, integer_lcm, is_prime_u64};
pub use numeric::discretize;
pub use numeric::eval::{
    MAX_NUMERIC_EVALUATION_DEPTH, MAX_NUMERIC_EVALUATION_NODES, NumericEvaluationError,
    evaluate_complex, evaluate_real,
};
pub use numeric::ode::{
    MAX_NUMERICAL_IVP_ATTEMPTS, MAX_NUMERICAL_IVP_DIMENSION, MAX_NUMERICAL_IVP_PARAMETERS,
    MAX_NUMERICAL_IVP_PRECISION_BITS, NUMERICAL_IVP_GUARD_BITS, NumericalIvp, NumericalIvpError,
    NumericalIvpOptions, NumericalIvpResult, NumericalIvpStatistics, integrate_ivp,
};
pub use numeric::special_eval::{
    SpecialEvalError, SpecialFunction, eval_bessel_i_f64, eval_bessel_j_f64, eval_bessel_k_f64,
    eval_bessel_y_f64, eval_cos_integral_f64, eval_digamma_f64, eval_dilog_f64,
    eval_elliptic_e_f64, eval_elliptic_k_f64, eval_erf_f64, eval_erfc_f64, eval_erfi_f64,
    eval_exp_integral_e_f64, eval_exp_integral_ei_f64, eval_fresnel_c_f64, eval_fresnel_s_f64,
    eval_gamma_f64, eval_lgamma_f64, eval_polygamma_f64, eval_product_log_branch_f64,
    eval_product_log_f64, eval_sin_integral_f64, eval_special_batch_f64, eval_zeta_f64,
};
pub use numeric::vegas::{
    ContinuousGrid, DiscreteGrid, IterationEstimate, NumericalIntegrator, Sample, VegasError,
    VegasResult, VegasRng,
};
pub use numeric_predicates::{
    PredicateDecision, all_exact_fractions, all_exact_integers, all_exact_rationals, exact_equal,
    exact_greater_or_equal, exact_greater_than, exact_integer_greater_or_equal,
    exact_integer_greater_than, exact_integer_less_or_equal, exact_integer_less_than,
    exact_less_or_equal, exact_less_than, exact_not_equal, is_exact_fraction, is_exact_integer,
    is_exact_negative, is_exact_positive, is_exact_rational,
};
pub use ore::{DifferentialOreOperator, OreError};
pub use orthogonal_polynomials::{
    MAX_LEGENDRE_DEGREE, OrthogonalPolynomialError, associated_laguerre_polynomial,
    chebyshev_t_polynomial, chebyshev_u_polynomial, hermite_h_polynomial, hermite_he_polynomial,
    laguerre_l_polynomial, legendre_inner_product, legendre_polynomial,
};
pub use pde::{
    CharacteristicCurves, CharacteristicSolution, CharacteristicSystem, JetAxis, JetCoordinate,
    JetSpace, LiePointSymmetry, LieProlongation, PdeAnalysisError, SeparablePde, SeparatedEquation,
    SeparatedMode, SimilarityAnsatz, SimilarityReduction, SolvedJetEquation,
    polynomial_point_symmetries,
};
pub use pde::{
    FirstOrderPde, MAX_PDE_EXPRESSION_NODES, MAX_PDE_RATIONAL_BITS, PdeError, PdeInitialCondition,
    PdeResourceLimit, PdeSolution, PdeSolveOutcome, PdeUnsupported,
    solve_exponential_transport_pde, verify_first_order_pde_solution,
};
pub use permutation_group::{
    MAX_PERMUTATION_GROUP_DEGREE, MAX_PERMUTATION_GROUP_ORDER, Permutation, PermutationError,
    PermutationGroup, PermutationGroupError, PermutationGroupLimits,
};
pub use piecewise::{
    BranchCondition, EquationRootCertainty, Piecewise, PiecewiseBranch, PiecewiseEquationError,
    PiecewiseEquationRoot, PiecewiseError, PiecewiseEvaluation, UnresolvedBranchResult,
    UnresolvedPiecewiseBranch, solve_piecewise_polynomial_equation,
};
pub use plotting::{
    MAX_PLOT_EXPRESSION_DEPTH, MAX_PLOT_EXPRESSION_NODES, MAX_PLOT_PRECISION_BITS,
    MAX_PLOT_SAMPLES, MAX_PLOT_TITLE_BYTES, PLOT_SVG_HEIGHT, PLOT_SVG_WIDTH, PlotError,
    PlotInterval, PlotSample, PlotSampleOutcome, PlotSeries, sample_real_expression,
    sample_serialized_real_expression,
};
pub use polynomial_solver::{
    AlgebraicExpressionRootError, PolynomialSolutionSet, PolynomialSolveError,
    PolynomialSolverLimits, PolynomialSolverResource, PolynomialSolverStats,
    evaluate_real_algebraic_expression, real_roots_of_algebraic_expression,
    solve_polynomial_system, solve_polynomial_system_with_limits,
};
pub use polynomial_utilities::{
    PolynomialDivision, PolynomialUtilityError, PolynomialUtilityOutcome,
    PolynomialUtilityUnsupported, coefficient_in_variable, coefficient_of_form,
    leading_coefficient_in_variable, polynomial_in_all_variables, polynomial_in_variable,
    polynomial_q, polynomial_q_in, polynomial_q_in_degree_at_most, polynomial_quotient,
    polynomial_quotient_remainder, polynomial_remainder,
};
pub use primitives::domain_predicates::{
    SYMBOL_ASSUMPTION_DOMAIN_PREDICATE, SymbolAssumptionKind, decode_symbol_assumption_code,
};
pub use quantum_operators::{
    DEFAULT_QUANTUM_LIMITS, FockState, LadderKind, LadderOperator, QuantumAlgebra, QuantumLimits,
    QuantumOperator, QuantumOperatorError, QuantumResource, QuantumStatistics,
};
pub use rational_decomposition::{
    MAX_PARTIAL_FRACTION_DEGREE, ParametricPartialFractionDecomposition,
    ParametricPartialFractionTerm, ParametricRationalDecompositionError,
    PartialFractionDecomposition, PartialFractionTerm, RationalDecompositionError,
    expressions_equivalent_as_rational_functions, partial_fraction_decomposition,
    partial_fraction_decomposition_parametric, rational_function_matches_expr,
};
pub use rational_function::{RationalFunction, RationalFunctionError};
pub use rational_inequalities::{
    PolynomialConstraint, PolynomialRelation, RationalInequalityError, RationalInequalityLimits,
    RationalInequalitySolution, RationalSolutionInterval, solve_rational_inequalities,
    solve_rational_inequalities_with_limits,
};
pub use rational_power::{
    REAL_NONNEGATIVE_DOMAIN_PREDICATE as RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
    REAL_RATIONAL_POWER_DOMAIN_PREDICATE, RationalPowerError, real_rational_power,
};
pub use real_algebraic::{
    RationalInterval, RealAlgebraic, RealAlgebraicError, RealAlgebraicLimits,
    RealAlgebraicResource, RootOf, real_roots, real_roots_with_limits,
    real_roots_with_multiplicities_with_limits,
};
pub use real_polynomial_solver::{
    RealPolynomialSolutionSet, RealPolynomialSolveError, RealPolynomialSolverLimits,
    RealPolynomialSolverResource,
};
pub use real_rur::{
    RurCertificate, RurError, RurLimits, RurOptions, RurResource, RurSolutionSet, RurStatistics,
    solve_algebraic_system, solve_rur, solve_rur_with,
};
pub use reduction::{
    CertifiedAntiderivative, CheckedReduction, IntegrationReductionLimits,
    IntegrationReductionResource, NativeIntegrationExecution, NativeIntegrationFailure,
    NativeIntegrationStrategy, NativeIntegrationTrace, ReductionCandidate, ReductionCheckError,
    ReductionEvidence, ResidualIntegral, ResidualResolutionMethod, check_reduction,
    check_reduction_with_limits, integrate_native, integrate_native_with_limits,
    replace_residual_with_reduction, resolve_checked_reduction,
};
pub use roots::{
    ApproximateRoot, ExactComplexResidual, MAX_NUMERICAL_ROOT_DEGREE,
    MAX_NUMERICAL_ROOT_EXPRESSION_DEPTH, MAX_NUMERICAL_ROOT_EXPRESSION_NODES,
    MAX_NUMERICAL_ROOT_ITERATIONS, MAX_NUMERICAL_ROOT_TERMS, NUMERICAL_ROOT_GUARD_BITS,
    NumericalRootError, NumericalRootFailure, NumericalRootResource, NumericalRootResult,
    ProvedGaussianRationalRoot, RootPrecisionEvidence, nsolve,
};
pub use simplify::complex_simplification::{
    complex_conjugate, complex_expand, complex_im, complex_re,
};
pub use simplify::full_simplification::simplify_full;
pub use simplify::log_simplification::{expand_log, logcombine, simplify_reciprocal_logs};
pub use simplify::radical_simplification::{combine_fractional_powers, radsimp, sqrtdenest};
pub use simplify::targeted;
pub use simplify::trig_identity::trigsimp;
pub use solve_set::{
    Equation, EquationRelation, FiniteRoot, MAX_SOLVE_SET_COEFFICIENT_BITS, MAX_SOLVE_SET_DEGREE,
    MAX_SOLVE_SET_DOMAIN_CHECKS, MAX_SOLVE_SET_ELIMINATION_CHECKS, MAX_SOLVE_SET_EQUATIONS,
    MAX_SOLVE_SET_EXPRESSION_NODES, MAX_SOLVE_SET_ROOTS, MAX_SOLVE_SET_SYMBOLS,
    MAX_SOLVE_SET_TERMS, ParametricBranch, ParametricBranchResult, ParametricSolutionSet,
    PositiveDimensionalSet, RootMultiplicity, SolveSet, SolveSetError, SolveSetLimits,
    SolveSetOptions, SolveSetResource, SolveSetUnsupported, solve_equation_set,
    solve_equation_set_with,
};
pub use solving::real_geometry;
pub use solving::transcendental_solver;
pub use solving::{RealSystemMethod, solve_real_system};
pub use sparse_matrix::{
    SparseEliminationStatistics, SparseMatrixError, SparseMatrixLimits, SparseMatrixResource,
    SparseRationalFunctionMatrix,
};
pub use special::elliptic::{
    ELLIPTIC_INTEGRAL_REAL_DOMAIN_PREDICATE, ELLIPTIC_PI_REAL_DOMAIN_PREDICATE,
    SpecialEllipticError, appell_f1, appell_f1_x_derivative, appell_f1_y_derivative, elliptic_e,
    elliptic_e_derivative, elliptic_f, elliptic_f_derivative, elliptic_pi, elliptic_pi_derivative,
    hypergeometric_2f1, hypergeometric_2f1_chain_derivative, hypergeometric_2f1_x_derivative,
};
pub use special::erf::{REAL_ERF_DOMAIN_PREDICATE, erf};
pub use special::gamma::{
    GammaError, MAX_GAMMA_INTEGER_ARGUMENT, REAL_GAMMA_DOMAIN_PREDICATE, digamma,
    digamma_successor, gamma, gamma_derivative, gamma_successor, log_gamma, upper_incomplete_gamma,
};
pub use special::integrals::{
    ProductLogError, REAL_PRODUCT_LOG_DERIVATIVE_DOMAIN_PREDICATE,
    REAL_PRODUCT_LOG_DOMAIN_PREDICATE, cos_integral, cosh_integral, erfc, erfi, exp_integral_e,
    exp_integral_ei, fresnel_c, fresnel_s, product_log, sin_integral, sinh_integral,
};
pub use special::log_integral::{
    LogIntegralError, REAL_LOG_INTEGRAL_DOMAIN_PREDICATE, log_integral,
};
pub use special::polylog::{
    MAX_EXACT_NEGATIVE_POLYLOG_ORDER, POLYLOG_POWER_SERIES_DOMAIN_PREDICATE, PolylogError,
    REAL_POLYLOG_ORDER_ONE_DOMAIN_PREDICATE, polylog, polylog_with_order,
};
pub use special::unified::{
    GAMMA_DUPLICATION_DOMAIN_PREDICATE, GAMMA_REFLECTION_DOMAIN_PREDICATE,
    MAX_GAMMA_HALF_INTEGER_STEPS, SpecialFunctionError, SpecialFunctionRequest,
    gamma_duplication_rhs, gamma_reflection_rhs, normalize_special_function,
};
pub use special::zeta::{MAX_EXACT_NEGATIVE_ZETA_ORDER, ZetaError, hurwitz_zeta, zeta};
pub use special::{
    PolyGammaError, REAL_POLYGAMMA_DOMAIN_PREDICATE, polygamma, polygamma_derivative,
};
pub use square_free::{
    SquareFreeError, SquareFreeFactor, SquareFreeFactorization, square_free_factorization,
};
pub use statistics::{
    DiscreteDistribution, ExactMoment, ExactVariance, MAX_STATISTICS_BINOMIAL_TRIALS,
    MAX_STATISTICS_MOMENT_ORDER, MAX_STATISTICS_PARAMETER_BITS, MAX_STATISTICS_SAMPLE_SIZE,
    MAX_STATISTICS_SUPPORT_SIZE, StatisticsError, combination_count,
};
pub use structures::noncommutative::{
    DEFAULT_NONCOMMUTATIVE_LIMITS, FreeAssociativePolynomial, FreeAssociativeWord,
    NoncommutativeError, NoncommutativeLimits, NoncommutativeResource,
};
pub use subresultant::{
    SubresultantError, SubresultantTerm, subresultant_gcd, subresultant_sequence,
};
pub use summation::recurrence_solver;
pub use summation::{holonomic, q_hypergeom};
pub use symbolic_expr_matrix::{
    RrefResult, SymbolicExprMatrix, SymbolicMatrixError, SymbolicMatrixLimits,
    SymbolicMatrixResource,
};
pub use taylor_series_extensions::{
    MAX_RATIONAL_TAYLOR_POINT_COEFFICIENT_BITS,
    MAX_RATIONAL_TAYLOR_POINT_ESTIMATED_COEFFICIENT_BITS,
    MAX_RATIONAL_TAYLOR_POINT_EXPRESSION_NODES, MAX_RATIONAL_TAYLOR_POINT_ORDER,
    MAX_RATIONAL_TAYLOR_POINT_POWER_EXPONENT, MAX_RATIONAL_TAYLOR_POINT_WORK_UNITS,
    RationalTaylorSeriesAtPoint, RationalTaylorSeriesAtPointError, rational_taylor_series_at_point,
};
pub use trig_identity::{
    DEFAULT_TRIG_IDENTITY_EXPRESSION_NODE_LIMIT, DEFAULT_TRIG_IDENTITY_REWRITE_LIMIT,
    TrigIdentityError, TrigIdentityGoal, TrigIdentityLimits, TrigIdentityResource,
    TrigIdentityResult, trig_identity, trig_identity_with_limits,
};
pub use units::{BaseDimension, Dimension, DimensionError, Quantity, Unit, UnitError};
pub use vector::{GeometryError, MAX_GEOMETRY_DIMENSION, Vector};
pub use zero_dimensional_solver::{
    EquationResidualCertificate, VerifiedRealSolution, ZeroDimensionalResourceError,
    ZeroDimensionalSolutionSet, ZeroDimensionalSolveOutcome, ZeroDimensionalSolverError,
    ZeroDimensionalSolverLimits, ZeroDimensionalSolverMethod, ZeroDimensionalUnsupported,
};
