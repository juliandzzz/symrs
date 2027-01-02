//! Exact finite-dimensional convex analysis over real expressions.

mod calculus;
mod conjugate;
pub mod dcp;
mod elementary;
mod norms;
mod polynomial;
pub mod pontryagin;

pub use calculus::{
    ProximalPoint, Subdifferential, infimal_convolution, perspective, proximal, subdifferential,
};
pub use conjugate::fenchel_conjugate;
pub use polynomial::{hessian_is_psd, is_strongly_convex};

use std::collections::{BTreeSet, HashMap};

use num_rational::BigRational;
use symrs_core::traversal::substitute_symbols;
use symrs_core::{DomainCondition, Expr, ExprError, ExprView, Symbol, WorkGuard};
use thiserror::Error;

use super::real_geometry::{CadLimits, GeometryError, formula::RealFormula};
use crate::math::analysis::calculus::DifferentiationError;
use crate::math::vector_calculus::VectorCalculusError;
use crate::math::{SymbolicMatrixError, SymbolicMatrixLimits};

/// Supported exact representations of a convex function on real coordinates.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ConvexFunction<'a> {
    /// An expression with no free parameters besides the declared coordinates.
    Expression(&'a Expr),
    /// The indicator of a closed nonempty axis-aligned box.
    BoxIndicator {
        lower: &'a [BigRational],
        upper: &'a [BigRational],
    },
    /// The indicator of the closed unit probability simplex.
    SimplexIndicator,
    /// An unweighted norm.
    Norm(Norm),
    /// The indicator of the closed unit ball of a norm.
    UnitBallIndicator(Norm),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Norm {
    L1,
    L2,
    LInf,
}

/// An exact extended-real function, represented by finite branches or a graph.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ConvexValue {
    /// Each expression applies on its guard; no branch means +∞.
    Explicit(Vec<ConvexBranch>),
    /// The supplied formula relates free argument symbols to the finite value.
    Graph {
        value: Symbol,
        formula: RealFormula,
        otherwise: ExtendedInfinity,
    },
}

/// Value outside the finite graph.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExtendedInfinity {
    Positive,
    Negative,
}

/// An exact value on a semialgebraic region.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ConvexBranch {
    pub guard: RealFormula,
    pub value: Expr,
}

const UNBOUNDED_MATRIX: SymbolicMatrixLimits = SymbolicMatrixLimits {
    max_rows: usize::MAX,
    max_columns: usize::MAX,
    max_nonzero_entries: usize::MAX,
    max_input_entries: usize::MAX,
    max_scalar_operations: usize::MAX,
    max_expression_nodes: usize::MAX,
    max_domain_conditions: usize::MAX,
    max_exponent_bits: u64::MAX,
    max_determinant_dimension: usize::MAX,
    max_polynomial_terms: usize::MAX,
    max_polynomial_operations: usize::MAX,
};

/// Bounds on exact convex analysis. Nested algorithms retain their own budgets.
#[derive(Clone, Copy, Debug)]
pub struct ConvexLimits {
    max_dimension: usize,
    max_nodes: usize,
    max_degree: usize,
    max_bits: u64,
    max_branches: usize,
    cad: CadLimits,
    matrix: SymbolicMatrixLimits,
}

impl Default for ConvexLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl ConvexLimits {
    /// Removes work limits, including nested CAD and matrix budgets.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_dimension: usize::MAX,
            max_nodes: usize::MAX,
            max_degree: usize::MAX,
            max_bits: u64::MAX,
            max_branches: usize::MAX,
            cad: CadLimits::unbounded(),
            matrix: UNBOUNDED_MATRIX,
        }
    }

    #[must_use]
    pub const fn with_max_dimension(mut self, maximum: usize) -> Self {
        self.max_dimension = maximum;
        self
    }
    #[must_use]
    pub const fn with_max_nodes(mut self, maximum: usize) -> Self {
        self.max_nodes = maximum;
        self
    }
    #[must_use]
    pub const fn with_max_degree(mut self, maximum: usize) -> Self {
        self.max_degree = maximum;
        self
    }
    #[must_use]
    pub const fn with_max_bits(mut self, maximum: u64) -> Self {
        self.max_bits = maximum;
        self
    }
    #[must_use]
    pub const fn with_max_branches(mut self, maximum: usize) -> Self {
        self.max_branches = maximum;
        self
    }
    #[must_use]
    pub const fn with_cad_limits(mut self, limits: CadLimits) -> Self {
        self.cad = limits;
        self
    }
    #[must_use]
    pub const fn with_matrix_limits(mut self, limits: SymbolicMatrixLimits) -> Self {
        self.matrix = limits;
        self
    }
}

#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum ConvexError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("coordinate dimensions do not match or are empty")]
    Dimension,
    #[error("coordinate symbol {0} is repeated")]
    RepeatedSymbol(Symbol),
    #[error("undeclared expression symbol {0}")]
    UndeclaredSymbol(Symbol),
    #[error("a rational input is not normalized with a positive denominator")]
    InvalidRational,
    #[error("a box lower bound exceeds its upper bound")]
    InvalidBox,
    #[error("the scale or strong convexity modulus must be positive")]
    NonPositiveParameter,
    #[error("the expression is not convex on its real domain")]
    NonConvex,
    #[error("the operation does not support this expression or its domain")]
    UnsupportedExpression,
    #[error("convex analysis exceeded its {0} limit")]
    ResourceLimit(ConvexResource),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    #[error(transparent)]
    VectorCalculus(#[from] VectorCalculusError),
    #[error(transparent)]
    Geometry(#[from] GeometryError),
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
}

#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum ConvexResource {
    #[error("dimension")]
    Dimension,
    #[error("expression nodes")]
    Nodes,
    #[error("polynomial degree")]
    Degree,
    #[error("coefficient bits")]
    Bits,
    #[error("explicit branches")]
    Branches,
}

impl ConvexLimits {
    fn coordinates(
        self,
        dimension: usize,
        symbols: impl IntoIterator<Item = Symbol>,
    ) -> Result<(), ConvexError> {
        symrs_core::check_cancelled()?;
        if dimension == 0 {
            return Err(ConvexError::Dimension);
        }
        if dimension > self.max_dimension {
            return Err(ConvexError::ResourceLimit(ConvexResource::Dimension));
        }
        let mut seen = BTreeSet::new();
        for symbol in symbols {
            symrs_core::check_cancelled()?;
            if !seen.insert(symbol.clone()) {
                return Err(ConvexError::RepeatedSymbol(symbol));
            }
        }
        Ok(())
    }

    fn function(
        self,
        function: ConvexFunction<'_>,
        variables: &[Symbol],
    ) -> Result<(), ConvexError> {
        match function {
            ConvexFunction::Expression(expression) => self.expression(expression, variables),
            ConvexFunction::BoxIndicator { lower, upper } => {
                if lower.len() != variables.len() || upper.len() != variables.len() {
                    return Err(ConvexError::Dimension);
                }
                for (a, b) in lower.iter().zip(upper) {
                    symrs_core::check_cancelled()?;
                    self.rational(a)?;
                    self.rational(b)?;
                    if a > b {
                        return Err(ConvexError::InvalidBox);
                    }
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn expression(self, expression: &Expr, variables: &[Symbol]) -> Result<(), ConvexError> {
        let mut nodes = WorkGuard::with_limit(Some(self.max_nodes));
        let mut charge = |count| {
            nodes.charge(count).map_err(|error| {
                error.into_error(|_| ConvexError::ResourceLimit(ConvexResource::Nodes))
            })
        };
        charge(1)?;
        let mut pending = vec![expression];
        while let Some(node) = pending.pop() {
            charge(node.children().len())?;
            pending.extend(node.children());
            for guard in node.domain_conditions() {
                charge(1)?;
                let operands = match guard {
                    DomainCondition::NonZero(operand) => std::slice::from_ref(operand),
                    DomainCondition::Predicate { args, .. } => args,
                };
                charge(operands.len())?;
                pending.extend(operands);
            }
            match node.view() {
                ExprView::Rational(r) | ExprView::RationalPow { exponent: r, .. } => {
                    self.rational(r)?
                }
                ExprView::Pow { exponent, .. } if exponent.bits() > self.max_bits => {
                    return Err(ConvexError::ResourceLimit(ConvexResource::Bits));
                }
                ExprView::Symbol(symbol) if !variables.contains(symbol) => {
                    return Err(ConvexError::UndeclaredSymbol(symbol.clone()));
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn rational(self, rational: &BigRational) -> Result<(), ConvexError> {
        if rational.denom().sign() != num_bigint::Sign::Plus {
            return Err(ConvexError::InvalidRational);
        }
        if rational.numer().bits().max(rational.denom().bits()) > self.max_bits {
            return Err(ConvexError::ResourceLimit(ConvexResource::Bits));
        }
        let reduced = rational.reduced();
        if reduced.numer() != rational.numer() || reduced.denom() != rational.denom() {
            return Err(ConvexError::InvalidRational);
        }
        Ok(())
    }
}

// Traverse on the heap: an unrestricted node count does not bound recursion depth.
fn fold_expression<T>(
    root: &Expr,
    mut reduce: impl FnMut(&Expr, std::vec::Drain<'_, T>) -> Result<T, ConvexError>,
) -> Result<T, ConvexError> {
    let mut pending = vec![(root, false)];
    let mut values = Vec::new();
    while let Some((node, visited)) = pending.pop() {
        symrs_core::check_cancelled()?;
        let children = node.children();
        if !visited && !children.is_empty() {
            pending.push((node, true));
            pending.extend(children.iter().rev().map(|child| (child, false)));
        } else {
            let start = values.len() - children.len();
            let result = reduce(node, values.drain(start..))?;
            values.push(result);
        }
    }
    Ok(values.pop().expect("root has one result"))
}

fn replace(expression: &Expr, variables: &[Symbol], values: &[Expr]) -> Result<Expr, ExprError> {
    let map: HashMap<_, _> = variables
        .iter()
        .cloned()
        .zip(values.iter().cloned())
        .collect();
    substitute_symbols(expression, &map, |head, args| Ok(Expr::apply(head, args)))
}

fn symbols(variables: &[Symbol]) -> Vec<Expr> {
    variables
        .iter()
        .map(|symbol| Expr::symbol(symbol.clone()))
        .collect()
}

fn fresh(occupied: impl IntoIterator<Item = Symbol>, count: usize) -> Vec<Symbol> {
    let occupied = occupied.into_iter().collect::<BTreeSet<_>>();
    (0..)
        .map(|i| Symbol::new(format!("__convex_{i}")))
        .filter(|symbol| !occupied.contains(symbol))
        .take(count)
        .collect()
}

fn dot(left: &[Expr], right: &[Expr]) -> Expr {
    Expr::add(
        left.iter()
            .zip(right)
            .map(|(a, b)| Expr::mul([a.clone(), b.clone()])),
    )
}

fn subtract(left: Expr, right: Expr) -> Expr {
    Expr::add([left, Expr::mul([Expr::integer(-1), right])])
}

fn square(value: Expr) -> Expr {
    Expr::pow(value, 2).expect("square is defined for every real base")
}

fn sqrt(value: Expr) -> Expr {
    Expr::pow_rational(value, BigRational::new(1.into(), 2.into()))
        .expect("square root argument is nonnegative")
}

fn everywhere(value: Expr) -> ConvexValue {
    ConvexValue::Explicit(vec![ConvexBranch {
        guard: RealFormula::True,
        value,
    }])
}

#[cfg(test)]
mod tests {
    use num_rational::BigRational;
    use symrs_core::{Expr, Symbol};

    use super::dcp::{Curvature, Monotonicity, Sign, analyze_dcp};
    use super::*;
    use crate::math::reasoning::elementary_simplification::simplify_elementary;
    use crate::math::simplify_full;

    fn q(value: i32) -> BigRational {
        BigRational::from_integer(value.into())
    }
    fn ratio(numerator: i32, denominator: i32) -> BigRational {
        BigRational::new(numerator.into(), denominator.into())
    }
    fn limits() -> ConvexLimits {
        ConvexLimits::default()
    }

    fn holds(formula: &RealFormula, variables: &[Symbol], values: &[BigRational]) -> bool {
        let equalities = variables.iter().zip(values).map(|(variable, value)| {
            RealFormula::expr_eq(
                &Expr::symbol(variable.clone()),
                &Expr::from_normalized_rational(value.clone()),
            )
            .unwrap()
        });
        let pinned = formula.clone() & RealFormula::and_all(equalities);
        let closed = variables.iter().cloned().fold(pinned, |formula, variable| {
            RealFormula::exists(variable, formula)
        });
        closed.decide_with_limits(limits().cad).unwrap().is_true()
    }

    fn explicit_at(
        conjugate: &ConvexValue,
        variables: &[Symbol],
        values: &[BigRational],
    ) -> Option<Expr> {
        let ConvexValue::Explicit(branches) = conjugate else {
            panic!("expected an explicit conjugate: {conjugate:?}")
        };
        let values_expr: Vec<_> = values
            .iter()
            .cloned()
            .map(Expr::from_normalized_rational)
            .collect();
        let selected: Vec<_> = branches
            .iter()
            .filter(|branch| holds(&branch.guard, variables, values))
            .collect();
        assert!(selected.len() <= 1);
        selected.first().map(|branch| {
            let value = replace(&branch.value, variables, &values_expr).unwrap();
            let elementary = simplify_elementary(&value).unwrap();
            simplify_full(&elementary, None).without_conditions()
        })
    }

    fn explicit_prox(
        function: ConvexFunction<'_>,
        variables: &[Symbol],
        point: &[BigRational],
        step: &BigRational,
    ) -> Vec<Expr> {
        let ProximalPoint::Explicit(result) =
            proximal(function, variables, point, step, limits()).unwrap()
        else {
            panic!("expected an explicit proximal map")
        };
        result
    }

    #[test]
    fn coupled_singular_quadratic_conjugate_has_exact_range() {
        let primal = [Symbol::new("x"), Symbol::new("y")];
        let dual = [Symbol::new("s"), Symbol::new("t")];
        let x = symbols(&primal);
        let f = Expr::add([
            square(Expr::add(x.iter().cloned())),
            Expr::mul([Expr::integer(2), x[0].clone()]),
            Expr::integer(1),
        ]);
        let result =
            fenchel_conjugate(ConvexFunction::Expression(&f), &primal, &dual, limits()).unwrap();
        assert_eq!(
            explicit_at(&result, &dual, &[q(6), q(4)]),
            Some(Expr::integer(3))
        );
        assert_eq!(explicit_at(&result, &dual, &[q(6), q(3)]), None);
    }

    #[test]
    fn exponential_conjugate_keeps_the_unattained_finite_boundary() {
        let primal = [Symbol::new("x"), Symbol::new("y")];
        let dual = [Symbol::new("s"), Symbol::new("t")];
        let [x, y] = symbols(&primal).try_into().unwrap();
        let argument = Expr::add([Expr::mul([Expr::integer(-2), x]), Expr::integer(4)]);
        let f = Expr::add([
            Expr::mul([Expr::integer(3), Expr::apply("exp", [argument])]),
            y,
            Expr::integer(5),
        ]);
        let result =
            fenchel_conjugate(ConvexFunction::Expression(&f), &primal, &dual, limits()).unwrap();
        assert_eq!(
            explicit_at(&result, &dual, &[q(0), q(1)]),
            Some(Expr::integer(-5))
        );
        assert_eq!(
            explicit_at(&result, &dual, &[q(-6), q(1)]),
            Some(Expr::integer(-20))
        );
        assert_eq!(explicit_at(&result, &dual, &[q(1), q(1)]), None);
        assert_eq!(explicit_at(&result, &dual, &[q(0), q(0)]), None);
    }

    #[test]
    fn log_entropy_and_half_line_power_preserve_the_real_domain() {
        let primal = [Symbol::new("x")];
        let dual = [Symbol::new("s")];
        let x = Expr::symbol(primal[0].clone());
        let log = Expr::apply("log", [x.clone()]);
        let barrier = Expr::mul([Expr::integer(-1), log.clone()]);
        let entropy = Expr::mul([x.clone(), log]);
        let power = Expr::pow_rational(x, ratio(3, 2)).unwrap();
        for (f, cases) in [
            (barrier, vec![(-1, Some(q(-1))), (0, None)]),
            (entropy, vec![(1, Some(q(1)))]),
            (power, vec![(-2, Some(q(0))), (3, Some(q(4)))]),
        ] {
            let result =
                fenchel_conjugate(ConvexFunction::Expression(&f), &primal, &dual, limits())
                    .unwrap();
            for (s, expected) in cases {
                assert_eq!(
                    explicit_at(&result, &dual, &[q(s)]),
                    expected.map(Expr::from_normalized_rational)
                );
            }
        }
    }

    #[test]
    fn higher_degree_conjugate_returns_a_certified_inverse_gradient_graph() {
        let primal = [Symbol::new("x"), Symbol::new("y")];
        let dual = [Symbol::new("s"), Symbol::new("t")];
        let x = symbols(&primal);
        let f = Expr::add([
            Expr::pow(x[0].clone(), 4).unwrap(),
            square(x[0].clone()),
            square(x[1].clone()),
        ]);
        let ConvexValue::Graph {
            value,
            formula,
            otherwise: ExtendedInfinity::Positive,
        } = fenchel_conjugate(ConvexFunction::Expression(&f), &primal, &dual, limits()).unwrap()
        else {
            panic!("expected a gradient graph")
        };
        assert!(holds(
            &formula,
            &[dual[0].clone(), dual[1].clone(), value.clone()],
            &[q(6), q(2), q(5)]
        ));
        assert!(!holds(
            &formula,
            &[dual[0].clone(), dual[1].clone(), value],
            &[q(6), q(2), q(6)]
        ));
    }

    #[test]
    fn support_functions_and_subgradients_track_faces() {
        let primal = [Symbol::new("x"), Symbol::new("y")];
        let dual = [Symbol::new("s"), Symbol::new("t")];
        let box_fun = ConvexFunction::BoxIndicator {
            lower: &[q(-1), q(0)],
            upper: &[q(3), q(5)],
        };
        let box_conjugate = fenchel_conjugate(box_fun, &primal, &dual, limits()).unwrap();
        assert_eq!(
            explicit_at(&box_conjugate, &dual, &[q(-2), q(3)]),
            Some(Expr::integer(17))
        );
        let simplex = ConvexFunction::SimplexIndicator;
        let simplex_conjugate = fenchel_conjugate(simplex, &primal, &dual, limits()).unwrap();
        assert_eq!(
            explicit_at(&simplex_conjugate, &dual, &[q(-2), q(-3)]),
            Some(Expr::integer(-2))
        );
        let Subdifferential::Region(normal) =
            subdifferential(simplex, &primal, &[q(1), q(0)], &dual, limits()).unwrap()
        else {
            panic!("expected simplex normal cone")
        };
        assert!(holds(&normal, &dual, &[q(-1), q(-2)]));
        assert!(!holds(&normal, &dual, &[q(-2), q(-1)]));
        assert_eq!(
            subdifferential(box_fun, &primal, &[q(4), q(0)], &dual, limits()).unwrap(),
            Subdifferential::Empty
        );
    }

    #[test]
    fn moreau_decomposition_holds_exactly_for_dual_norm_balls() {
        let primal = [Symbol::new("x"), Symbol::new("y"), Symbol::new("z")];
        let dual = [Symbol::new("s"), Symbol::new("t"), Symbol::new("u")];
        let point = [q(3), q(-4), q(0)];
        let lambda = q(2);
        let dual_point: Vec<_> = point.iter().map(|x| x / &lambda).collect();
        for norm in [Norm::L1, Norm::L2, Norm::LInf] {
            let f = ConvexFunction::Norm(norm);
            let conjugate = fenchel_conjugate(f, &primal, &dual, limits()).unwrap();
            assert_eq!(
                explicit_at(&conjugate, &dual, &[q(0), q(0), q(0)]),
                Some(Expr::integer(0))
            );
            assert_eq!(explicit_at(&conjugate, &dual, &[q(2), q(0), q(0)]), None);
            let left = explicit_prox(f, &primal, &point, &lambda);
            let right = explicit_prox(
                ConvexFunction::UnitBallIndicator(norm.dual()),
                &dual,
                &dual_point,
                &lambda.recip(),
            );
            for (i, (a, b)) in left.into_iter().zip(right).enumerate() {
                assert_eq!(
                    Expr::add([
                        a,
                        Expr::mul([Expr::from_normalized_rational(lambda.clone()), b])
                    ]),
                    Expr::from_normalized_rational(point[i].clone())
                );
            }
        }
    }

    #[test]
    fn proximal_perspective_and_convolution_preserve_exact_arithmetic() {
        let primal = [Symbol::new("x")];
        let scale = Symbol::new("t");
        let x = Expr::symbol(primal[0].clone());
        let f = square(x.clone());
        let g = Expr::mul([Expr::integer(2), f.clone()]);
        let result = infimal_convolution(&f, &g, &primal, limits()).unwrap();
        assert_eq!(
            explicit_at(&result, &primal, &[q(3)]),
            Some(Expr::integer(6))
        );
        assert_eq!(
            explicit_prox(
                ConvexFunction::Expression(&f),
                &primal,
                &[q(4)],
                &ratio(1, 2)
            ),
            vec![Expr::integer(2)]
        );
        let bound = perspective(&f, &primal, &scale, limits()).unwrap();
        let input = [primal[0].clone(), scale];
        assert!(holds(&bound.guard, &input, &[q(4), q(2)]));
        assert!(!holds(&bound.guard, &input, &[q(4), q(0)]));
        assert_eq!(
            replace(&bound.value, &input, &[Expr::integer(4), Expr::integer(2)])
                .unwrap()
                .without_conditions(),
            Expr::integer(8)
        );
        let ConvexValue::Graph {
            value,
            formula,
            otherwise: ExtendedInfinity::Negative,
        } = infimal_convolution(&x, &Expr::integer(0), &primal, limits()).unwrap()
        else {
            panic!("expected an improper convolution graph")
        };
        assert!(formula.free_variables().is_empty());
        assert!(!holds(&formula, &[value], &[q(0)]));
    }

    #[test]
    fn dcp_composition_and_hessian_certification_distinguish_curvature_from_sign() {
        let primal = [Symbol::new("x"), Symbol::new("y")];
        let x = symbols(&primal);
        let f = Expr::add([
            Expr::apply("exp", [square(x[0].clone())]),
            Expr::apply("exp", [subtract(Expr::integer(0), x[1].clone())]),
        ]);
        let dcp = analyze_dcp(&f, &primal, limits()).unwrap();
        assert_eq!(dcp.curvature, Curvature::Convex);
        assert_eq!(dcp.sign, Sign::Nonnegative);
        assert_eq!(
            dcp.monotonicity,
            vec![Monotonicity::Unknown, Monotonicity::Nonincreasing]
        );
        let polynomial = Expr::add([
            Expr::pow(x[0].clone(), 4).unwrap(),
            square(x[0].clone()),
            square(x[1].clone()),
        ]);
        assert!(hessian_is_psd(&polynomial, &primal, limits()).unwrap());
        assert!(is_strongly_convex(&polynomial, &primal, &q(2), limits()).unwrap());
        assert!(!is_strongly_convex(&polynomial, &primal, &q(3), limits()).unwrap());
        let cross = Expr::mul([x[0].clone(), x[1].clone()]);
        assert!(!hessian_is_psd(&cross, &primal, limits()).unwrap());
    }

    #[test]
    fn larger_dcp_inputs_honor_limits_and_cancellation() {
        const OPEN: ConvexLimits = ConvexLimits::unbounded();
        let vars: Vec<_> = (0..12).map(|i| Symbol::new(format!("x{i}"))).collect();
        let expr = Expr::add(symbols(&vars));
        assert_eq!(
            analyze_dcp(&expr, &vars, limits()).unwrap().curvature,
            Curvature::Affine
        );
        assert_eq!(
            analyze_dcp(&expr, &vars, OPEN.with_max_dimension(8)),
            Err(ConvexError::ResourceLimit(ConvexResource::Dimension))
        );
        let power = Expr::pow(Expr::symbol(vars[0].clone()), 20).unwrap();
        assert_eq!(
            polynomial::validate_polynomial(&power, limits()).unwrap(),
            20
        );
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        symrs_core::with_cancellation(&token, || {
            assert!(matches!(
                analyze_dcp(&expr, &vars, OPEN),
                Err(ConvexError::Cancelled(_))
            ));
        });
    }

    #[test]
    fn resource_and_input_boundaries_report_typed_errors() {
        let primal = [Symbol::new("x")];
        let dual = [Symbol::new("s")];
        let x = Expr::symbol(primal[0].clone());
        assert!(matches!(
            hessian_is_psd(
                &Expr::pow(x.clone(), 20).unwrap(),
                &primal,
                limits().with_max_degree(12)
            ),
            Err(ConvexError::ResourceLimit(ConvexResource::Degree))
        ));
        assert!(matches!(
            fenchel_conjugate(ConvexFunction::Expression(&x), &primal, &primal, limits()),
            Err(ConvexError::RepeatedSymbol(_))
        ));
        assert!(matches!(
            fenchel_conjugate(
                ConvexFunction::Expression(&Expr::apply("exp", [x])),
                &primal,
                &dual,
                limits().with_max_branches(1)
            ),
            Err(ConvexError::ResourceLimit(ConvexResource::Branches))
        ));
        assert!(matches!(
            proximal(
                ConvexFunction::Norm(Norm::L1),
                &primal,
                &[q(2)],
                &q(0),
                limits()
            ),
            Err(ConvexError::NonPositiveParameter)
        ));
    }

    #[test]
    fn nested_domain_conditions_are_not_lost_during_recognition() {
        use symrs_core::{ExprStructure, FunctionSymbol};
        let primal = [Symbol::new("x")];
        let dual = [Symbol::new("y")];
        let x = Expr::symbol(primal[0].clone());
        let guarded_x = x.with_domain_condition(DomainCondition::NonZero(x.clone()));
        let raw = Expr::from_structure(
            ExprStructure::Function {
                function: FunctionSymbol::new("exp"),
                args: vec![guarded_x.clone()],
            },
            vec![],
        )
        .unwrap();
        assert!(matches!(
            fenchel_conjugate(ConvexFunction::Expression(&raw), &primal, &dual, limits()),
            Err(ConvexError::UnsupportedExpression)
        ));
        assert_eq!(
            analyze_dcp(&raw, &primal, limits()).unwrap().curvature,
            Curvature::Unknown
        );
        let polynomial = Expr::from_structure(
            ExprStructure::Pow {
                base: guarded_x,
                exponent: 2.into(),
            },
            vec![],
        )
        .unwrap();
        assert_eq!(
            hessian_is_psd(&polynomial, &primal, limits()),
            Err(ConvexError::UnsupportedExpression)
        );
    }
}
