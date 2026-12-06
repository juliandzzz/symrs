//! Exact rational networks and robustness checks for inclusive linear output bounds.
//!
//! Interval propagation and Lipschitz bounds give sound enclosures, not necessarily exact
//! ranges. Exact SMT search instead asks whether a strictly violating input exists in the
//! given intersection of closed halfspaces, subject to the solver's resource limits.

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs::{Expr, RealAlgebraic, Symbol};
use symrs_verify::smt::Model;
use symrs_verify::{SmtFormula, SmtResult, SmtSolver, SmtUnknown};
use thiserror::Error;

/// Invalid network dimensions, bounds, or rational data.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum RobustnessError {
    /// The network has no layers.
    #[error("a network must have at least one layer")]
    EmptyNetwork,
    /// A layer has no inputs or outputs.
    #[error("a layer must have at least one input and one output")]
    EmptyLayer,
    /// A supplied vector or adjacent layer has the wrong width.
    #[error("{context} has dimension {actual}, expected {expected}")]
    Dimension {
        /// The mismatched part of the input.
        context: &'static str,
        /// Required dimension.
        expected: usize,
        /// Supplied dimension.
        actual: usize,
    },
    /// The interval endpoints are in decreasing order.
    #[error("the interval lower endpoint exceeds its upper endpoint")]
    InvertedInterval,
    /// An L-infinity radius was negative.
    #[error("the L-infinity radius must be nonnegative")]
    NegativeRadius,
    /// A raw rational value has a zero denominator.
    #[error("a rational value has a zero denominator")]
    ZeroDenominator,
}

/// Componentwise activation after a layer's affine map.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    /// Leave the affine outputs unchanged.
    Identity,
    /// Apply `max(0, z)` to each affine output `z`.
    Relu,
}

/// A rectangular rational affine map followed by an optional ReLU.
#[derive(Clone, Debug)]
pub struct Layer {
    rows: Vec<AffineRow>,
    activation: Activation,
}

/// A sequential feedforward network with matching adjacent layer dimensions.
#[derive(Clone, Debug)]
pub struct Network {
    layers: Vec<Layer>,
}

/// A nonempty closed interval with rational endpoints.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Interval {
    lower: BigRational,
    upper: BigRational,
}

/// An inclusive bound `coefficients · point <= bound`.
///
/// The same representation describes either an input halfspace or the output property.
#[derive(Clone, Debug)]
pub struct Halfspace {
    coefficients: Vec<BigRational>,
    bound: BigRational,
}

/// A sufficient check of an inclusive linear bound on network output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BoundOutcome {
    /// The upper endpoint of this conservative range proves the property.
    Certified(Interval),
    /// This conservative range does not prove the property or exhibit a counterexample.
    Unknown(Interval),
}

/// The result of exact SMT search for a strictly violating input.
#[derive(Debug)]
pub enum ExactOutcome {
    /// No violating input exists in the supplied domain, which may be empty.
    Certified,
    /// An exact violating point, in input coordinate order.
    Counterexample(Vec<RealAlgebraic>),
    /// The solver did not certify either result.
    Unknown(SmtUnknown),
}

impl Layer {
    /// Constructs a layer with one weight row and one bias per output.
    ///
    /// # Errors
    /// Returns an error for zero dimensions, inconsistent shapes, or zero denominators.
    pub fn new(
        weights: Vec<Vec<BigRational>>,
        biases: Vec<BigRational>,
        activation: Activation,
    ) -> Result<Self, RobustnessError> {
        let Some(first) = weights.first() else {
            return Err(RobustnessError::EmptyLayer);
        };
        let width = first.len();
        if width == 0 {
            return Err(RobustnessError::EmptyLayer);
        }
        require_dimension("bias vector", weights.len(), biases.len())?;
        let rows = weights
            .into_iter()
            .zip(biases)
            .map(|(weights, bias)| {
                require_dimension("weight row", width, weights.len())?;
                Ok(AffineRow {
                    weights: normalize_vector(weights)?,
                    bias: normalize(bias)?,
                })
            })
            .collect::<Result<_, RobustnessError>>()?;
        Ok(Self { rows, activation })
    }
}

impl Interval {
    /// Constructs the closed interval `[lower, upper]`, allowing equality.
    ///
    /// # Errors
    /// Returns an error for reversed endpoints or zero denominators.
    pub fn new(lower: BigRational, upper: BigRational) -> Result<Self, RobustnessError> {
        let lower = normalize(lower)?;
        let upper = normalize(upper)?;
        if lower > upper {
            return Err(RobustnessError::InvertedInterval);
        }
        Ok(Self { lower, upper })
    }

    /// Returns the lower and upper endpoints in that order.
    pub fn endpoints(&self) -> (&BigRational, &BigRational) {
        (&self.lower, &self.upper)
    }
}

impl Halfspace {
    /// Constructs the closed halfspace with the given coefficients and bound.
    /// Dimension compatibility is checked when the halfspace is used with a network.
    ///
    /// # Errors
    /// Returns an error if any coefficient or the bound has a zero denominator.
    pub fn new(
        coefficients: Vec<BigRational>,
        bound: BigRational,
    ) -> Result<Self, RobustnessError> {
        Ok(Self {
            coefficients: normalize_vector(coefficients)?,
            bound: normalize(bound)?,
        })
    }
}

impl Network {
    /// Constructs a network whose layers run in the supplied order.
    ///
    /// # Errors
    /// Returns an error if the layer list is empty or adjacent layer widths disagree.
    pub fn new(layers: Vec<Layer>) -> Result<Self, RobustnessError> {
        if layers.is_empty() {
            return Err(RobustnessError::EmptyNetwork);
        }
        for pair in layers.windows(2) {
            require_dimension("layer input", pair[0].rows.len(), pair[1].input_dimension())?;
        }
        Ok(Self { layers })
    }

    /// Number of input coordinates.
    pub fn input_dimension(&self) -> usize {
        self.layers[0].input_dimension()
    }

    /// Number of output coordinates.
    pub fn output_dimension(&self) -> usize {
        self.layers
            .last()
            .expect("a validated network is nonempty")
            .rows
            .len()
    }

    /// Evaluates every layer using exact rational arithmetic.
    ///
    /// # Errors
    /// Returns an error if the input has the wrong width or a zero denominator.
    pub fn evaluate(&self, input: &[BigRational]) -> Result<Vec<BigRational>, RobustnessError> {
        require_dimension("network input", self.input_dimension(), input.len())?;
        let mut values = normalize_vector(input.iter().cloned())?;
        for layer in &self.layers {
            values = layer
                .rows
                .iter()
                .map(|row| {
                    let z = &row.bias + dot(&row.weights, &values);
                    match layer.activation {
                        Activation::Identity => z,
                        Activation::Relu => z.max(BigRational::zero()),
                    }
                })
                .collect();
        }
        Ok(values)
    }

    /// Propagates an exact interval enclosure for the output property on a closed box.
    /// This does not preserve dependencies between coordinates, so it may overestimate the range.
    ///
    /// # Errors
    /// Returns an error if the box or output property has the wrong dimension.
    pub fn certify_box(
        &self,
        input: &[Interval],
        property: &Halfspace,
    ) -> Result<BoundOutcome, RobustnessError> {
        require_dimension("input box", self.input_dimension(), input.len())?;
        self.check_property(property)?;
        let mut intervals = input.to_vec();
        for layer in &self.layers {
            intervals = layer
                .rows
                .iter()
                .map(|row| {
                    let mut range = linear_interval(&row.weights, &intervals);
                    range.lower += &row.bias;
                    range.upper += &row.bias;
                    match layer.activation {
                        Activation::Identity => range,
                        Activation::Relu => Interval {
                            lower: range.lower.max(BigRational::zero()),
                            upper: range.upper.max(BigRational::zero()),
                        },
                    }
                })
                .collect();
        }
        Ok(property.check_enclosure(linear_interval(&property.coefficients, &intervals)))
    }

    /// Uses a global Lipschitz bound to enclose `coefficients · network(x)` on the
    /// closed L-infinity ball about `center`. The bound is the product of the layers'
    /// induced infinity norms and the coefficients' one-norm; ReLU is nonexpansive.
    ///
    /// # Errors
    /// Returns an error for dimension mismatches, a negative radius, or zero denominators.
    pub fn certify_l_infinity_ball(
        &self,
        center: &[BigRational],
        radius: BigRational,
        property: &Halfspace,
    ) -> Result<BoundOutcome, RobustnessError> {
        self.check_property(property)?;
        let radius = normalize(radius)?;
        if radius.is_negative() {
            return Err(RobustnessError::NegativeRadius);
        }
        let value = dot(&property.coefficients, &self.evaluate(center)?);
        let deviation = self
            .layers
            .iter()
            .fold(radius * one_norm(&property.coefficients), |bound, layer| {
                bound * layer.infinity_norm()
            });
        Ok(property.check_enclosure(Interval {
            lower: &value - &deviation,
            upper: value + deviation,
        }))
    }

    /// Checks the output property over the real intersection of `domain`'s closed
    /// rational halfspaces. An empty list denotes the whole input space; the
    /// intersection need not be bounded or nonempty.
    ///
    /// The exact query is satisfiability of the domain, network graph, and strict
    /// violation `coefficients · network(x) > bound`. Solver limits yield
    /// [`ExactOutcome::Unknown`], not a certificate.
    ///
    /// # Errors
    /// Returns an error if a domain halfspace or output property has the wrong dimension.
    pub fn verify_polytope(
        &self,
        domain: &[Halfspace],
        property: &Halfspace,
        solver: &SmtSolver,
    ) -> Result<ExactOutcome, RobustnessError> {
        self.check_property(property)?;
        for halfspace in domain {
            require_dimension(
                "input halfspace",
                self.input_dimension(),
                halfspace.coefficients.len(),
            )?;
        }
        let inputs: Vec<_> = (0..self.input_dimension())
            .map(|axis| Symbol::new(format!("x_{axis}")))
            .collect();
        let formula = self.encode_violation(&inputs, domain, property);
        Ok(match solver.solve(&formula) {
            Ok(SmtResult::Unsat) => ExactOutcome::Certified,
            Ok(SmtResult::Sat(model)) => {
                ExactOutcome::Counterexample(exact_input(&formula, &inputs, &model))
            }
            Ok(SmtResult::Unknown(reason)) | Err(reason) => ExactOutcome::Unknown(reason),
        })
    }

    fn check_property(&self, property: &Halfspace) -> Result<(), RobustnessError> {
        require_dimension(
            "output property",
            self.output_dimension(),
            property.coefficients.len(),
        )
    }

    fn encode_violation(
        &self,
        inputs: &[Symbol],
        domain: &[Halfspace],
        property: &Halfspace,
    ) -> SmtFormula {
        let mut current: Vec<_> = inputs
            .iter()
            .map(|symbol| Expr::symbol(symbol.name()))
            .collect();
        let mut constraints: Vec<_> = domain
            .iter()
            .map(|halfspace| {
                SmtFormula::expr_le(
                    &affine_expr(
                        &halfspace.coefficients,
                        &current,
                        rational_expr(&BigRational::zero()),
                    ),
                    &rational_expr(&halfspace.bound),
                )
                .expect("a validated input halfspace is a total rational polynomial")
            })
            .collect();
        for (index, layer) in self.layers.iter().enumerate() {
            current = layer
                .rows
                .iter()
                .enumerate()
                .map(|(node, row)| {
                    let pre = affine_expr(&row.weights, &current, rational_expr(&row.bias));
                    let post = Expr::symbol(format!("h_{index}_{node}"));
                    constraints.push(activation_constraint(layer.activation, &pre, &post));
                    post
                })
                .collect();
        }
        constraints.push(
            SmtFormula::expr_gt(
                &affine_expr(
                    &property.coefficients,
                    &current,
                    rational_expr(&BigRational::zero()),
                ),
                &rational_expr(&property.bound),
            )
            .expect("a validated output property is a total rational polynomial"),
        );
        SmtFormula::and_all(constraints)
    }
}

#[derive(Clone, Debug)]
struct AffineRow {
    weights: Vec<BigRational>,
    bias: BigRational,
}

impl Layer {
    fn input_dimension(&self) -> usize {
        self.rows[0].weights.len()
    }

    fn infinity_norm(&self) -> BigRational {
        self.rows
            .iter()
            .map(|row| one_norm(&row.weights))
            .max()
            .expect("a validated layer has at least one row")
    }
}

impl Halfspace {
    fn check_enclosure(&self, range: Interval) -> BoundOutcome {
        if range.upper <= self.bound {
            BoundOutcome::Certified(range)
        } else {
            BoundOutcome::Unknown(range)
        }
    }
}

fn require_dimension(
    context: &'static str,
    expected: usize,
    actual: usize,
) -> Result<(), RobustnessError> {
    if actual == expected {
        Ok(())
    } else {
        Err(RobustnessError::Dimension {
            context,
            expected,
            actual,
        })
    }
}

fn normalize_vector(
    values: impl IntoIterator<Item = BigRational>,
) -> Result<Vec<BigRational>, RobustnessError> {
    values.into_iter().map(normalize).collect()
}

fn normalize(value: BigRational) -> Result<BigRational, RobustnessError> {
    let (numerator, denominator) = value.into_raw();
    if denominator.is_zero() {
        return Err(RobustnessError::ZeroDenominator);
    }
    Ok(BigRational::new(numerator, denominator))
}

fn dot(coefficients: &[BigRational], values: &[BigRational]) -> BigRational {
    coefficients.iter().zip(values).map(|(c, x)| c * x).sum()
}

fn linear_interval(coefficients: &[BigRational], values: &[Interval]) -> Interval {
    let mut lower = BigRational::zero();
    let mut upper = BigRational::zero();
    for (coefficient, interval) in coefficients.iter().zip(values) {
        let (lo, hi) = if coefficient.is_negative() {
            (&interval.upper, &interval.lower)
        } else {
            (&interval.lower, &interval.upper)
        };
        lower += coefficient * lo;
        upper += coefficient * hi;
    }
    Interval { lower, upper }
}

fn one_norm(values: &[BigRational]) -> BigRational {
    values.iter().map(Signed::abs).sum()
}

fn rational_expr(value: &BigRational) -> Expr {
    Expr::from_normalized_rational(value.clone())
}

fn affine_expr(coefficients: &[BigRational], values: &[Expr], bias: Expr) -> Expr {
    Expr::add(
        coefficients
            .iter()
            .zip(values)
            .filter(|(coefficient, _)| !coefficient.is_zero())
            .map(|(coefficient, value)| Expr::mul([rational_expr(coefficient), value.clone()]))
            .chain([bias]),
    )
}

fn activation_constraint(activation: Activation, pre: &Expr, post: &Expr) -> SmtFormula {
    let equal = SmtFormula::expr_eq(post, pre).expect("affine equality is polynomial");
    match activation {
        Activation::Identity => equal,
        Activation::Relu => {
            let zero = Expr::integer(0);
            let nonnegative =
                SmtFormula::expr_ge(pre, &zero).expect("affine sign test is polynomial");
            let nonpositive =
                SmtFormula::expr_le(pre, &zero).expect("affine sign test is polynomial");
            let inactive = SmtFormula::expr_eq(post, &zero).expect("zero equality is polynomial");
            SmtFormula::or_all([
                SmtFormula::and_all([nonnegative, equal]),
                SmtFormula::and_all([nonpositive, inactive]),
            ])
        }
    }
}

fn exact_input(formula: &SmtFormula, inputs: &[Symbol], model: &Model) -> Vec<RealAlgebraic> {
    inputs
        .iter()
        .map(|symbol| match model.real(symbol) {
            Some(value) => value.clone(),
            None => {
                // A coordinate absent from the query is free; choosing zero completes the point.
                assert!(
                    !occurs_in(formula, symbol),
                    "SAT model omitted an encoded input coordinate"
                );
                RealAlgebraic::from_rational(BigRational::zero())
                    .expect("zero has an exact algebraic representation")
            }
        })
        .collect()
}

fn occurs_in(formula: &SmtFormula, symbol: &Symbol) -> bool {
    match formula {
        SmtFormula::True | SmtFormula::False => false,
        SmtFormula::Atom(polynomial, _) => polynomial.variables().binary_search(symbol).is_ok(),
        SmtFormula::And(children) | SmtFormula::Or(children) => {
            children.iter().any(|child| occurs_in(child, symbol))
        }
        _ => unreachable!("robustness encodes only conjunctions and disjunctions of real atoms"),
    }
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use symrs::math::real_geometry::CadLimits;
    use symrs_verify::{SmtBackend, SmtLimits};

    use super::*;

    fn q(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(numerator.into(), denominator.into())
    }

    fn z(value: i64) -> BigRational {
        q(value, 1)
    }

    fn unary(activation: Activation) -> Network {
        Network::new(vec![
            Layer::new(vec![vec![z(3)]], vec![z(-1)], activation).unwrap(),
        ])
        .unwrap()
    }

    fn halfspace<const N: usize>(coefficients: [i64; N], bound: BigRational) -> Halfspace {
        Halfspace::new(coefficients.into_iter().map(z).collect(), bound).unwrap()
    }

    fn exact_rational(value: BigRational) -> RealAlgebraic {
        RealAlgebraic::from_rational(value).unwrap()
    }

    #[test]
    fn interval_uses_signed_coefficients_and_nonnegative_relu_ranges() {
        let network = Network::new(vec![
            Layer::new(
                vec![vec![q(-3, 2), z(1)], vec![z(0), z(-1)]],
                vec![q(1, 2), z(0)],
                Activation::Relu,
            )
            .unwrap(),
        ])
        .unwrap();
        let input = [
            Interval::new(z(-1), z(2)).unwrap(),
            Interval::new(z(-1), q(1, 2)).unwrap(),
        ];
        let property = Halfspace::new(vec![z(2), q(-1, 2)], z(5)).unwrap();

        assert_eq!(
            network.evaluate(&[z(-1), q(1, 2)]).unwrap(),
            [q(5, 2), z(0)]
        );
        let BoundOutcome::Certified(range) = network.certify_box(&input, &property).unwrap() else {
            panic!("the inclusive upper endpoint should be certified");
        };
        assert_eq!(range.endpoints(), (&q(-1, 2), &z(5)));
    }

    #[test]
    fn lipschitz_composes_induced_norms_and_uses_the_exact_center_value() {
        let hidden = Layer::new(
            vec![vec![z(-2), z(1)], vec![q(1, 2), z(0)]],
            vec![z(3), z(0)],
            Activation::Relu,
        )
        .unwrap();
        let output =
            Layer::new(vec![vec![q(-1, 2), z(1)]], vec![z(2)], Activation::Identity).unwrap();
        let network = Network::new(vec![hidden, output]).unwrap();
        let center = [z(1), z(1)];
        let enclosure = Interval::new(z(-6), z(0)).unwrap();

        assert_eq!(network.evaluate(&center).unwrap(), [q(3, 2)]);
        assert_eq!(
            network
                .certify_l_infinity_ball(&center, q(1, 3), &halfspace([-2], z(0)))
                .unwrap(),
            BoundOutcome::Certified(enclosure.clone())
        );
        assert_eq!(
            network
                .certify_l_infinity_ball(&center, q(1, 3), &halfspace([-2], z(-1)))
                .unwrap(),
            BoundOutcome::Unknown(enclosure)
        );
        assert_eq!(
            network
                .certify_l_infinity_ball(&center, z(0), &halfspace([-2], z(-3)))
                .unwrap(),
            BoundOutcome::Certified(Interval::new(z(-3), z(-3)).unwrap())
        );
    }

    #[test]
    fn exact_search_recovers_dependencies_lost_by_intervals() {
        let layer = Layer::new(
            vec![vec![z(1)], vec![z(1)]],
            vec![z(0), z(0)],
            Activation::Relu,
        )
        .unwrap();
        let network = Network::new(vec![layer]).unwrap();
        let property = halfspace([1, -1], z(0));
        let input = [Interval::new(z(-1), z(1)).unwrap()];
        let domain = [halfspace([1], z(1)), halfspace([-1], z(1))];

        assert_eq!(
            network.certify_box(&input, &property).unwrap(),
            BoundOutcome::Unknown(Interval::new(z(-1), z(1)).unwrap())
        );
        assert!(matches!(
            network
                .verify_polytope(&domain, &property, &SmtSolver::default())
                .unwrap(),
            ExactOutcome::Certified
        ));
    }

    #[test]
    fn exact_search_preserves_strict_violation_and_closed_input_faces() {
        let hidden = Layer::new(vec![vec![z(3)]], vec![z(-1)], Activation::Relu).unwrap();
        let output = Layer::new(vec![vec![q(-1, 2)]], vec![z(1)], Activation::Identity).unwrap();
        let network = Network::new(vec![hidden, output]).unwrap();
        let solver = SmtSolver::default();
        let domain = [halfspace([1], q(1, 2)), halfspace([-1], q(-1, 2))];
        let ExactOutcome::Counterexample(point) = network
            .verify_polytope(&domain, &halfspace([-2], z(-2)), &solver)
            .unwrap()
        else {
            panic!("the point on both closed faces strictly violates the bound");
        };
        assert_eq!(point.len(), 1);
        assert!(point[0].equals(&exact_rational(q(1, 2))).unwrap());
        assert!(matches!(
            network
                .verify_polytope(&domain, &halfspace([-2], q(-3, 2)), &solver)
                .unwrap(),
            ExactOutcome::Certified
        ));

        let kink = [halfspace([1], q(1, 3)), halfspace([-1], q(-1, 3))];
        assert!(matches!(
            network
                .verify_polytope(&kink, &halfspace([-2], z(-2)), &solver)
                .unwrap(),
            ExactOutcome::Certified
        ));
    }

    #[test]
    fn nlsat_finds_a_counterexample_on_the_inactive_relu_branch() {
        let network = unary(Activation::Relu);
        let domain = [halfspace([1], z(-1)), halfspace([-1], z(1))];
        let solver = SmtSolver::default().with_backend(SmtBackend::Nlsat);
        let ExactOutcome::Counterexample(point) = network
            .verify_polytope(&domain, &halfspace([-1], z(-1)), &solver)
            .unwrap()
        else {
            panic!("the inactive ReLU returns zero, strictly above the bound of negative one");
        };
        assert_eq!(point.len(), 1);
        assert!(point[0].equals(&exact_rational(z(-1))).unwrap());
    }

    #[test]
    fn infeasible_domain_is_vacuously_certified() {
        let domain = [halfspace([1], z(0)), halfspace([-1], z(-1))];
        let result = unary(Activation::Relu)
            .verify_polytope(&domain, &halfspace([1], z(-1)), &SmtSolver::default())
            .unwrap();
        assert!(matches!(result, ExactOutcome::Certified));
    }

    #[test]
    fn exact_point_completes_only_unconstrained_input_coordinates() {
        let layer = Layer::new(vec![vec![z(1), z(0)]], vec![z(0)], Activation::Identity).unwrap();
        let network = Network::new(vec![layer]).unwrap();
        let domain = [halfspace([1, 0], q(1, 2)), halfspace([-1, 0], q(-1, 2))];
        let ExactOutcome::Counterexample(point) = network
            .verify_polytope(&domain, &halfspace([1], z(0)), &SmtSolver::default())
            .unwrap()
        else {
            panic!("the unbounded domain contains a violating point");
        };
        assert_eq!(point.len(), 2);
        assert!(point[0].equals(&exact_rational(q(1, 2))).unwrap());
        assert!(point[1].equals(&exact_rational(z(0))).unwrap());
    }

    #[test]
    fn solver_budget_exhaustion_remains_unknown() {
        let solver = SmtSolver::new(SmtLimits::new(0, 0, CadLimits::default()));
        let result = unary(Activation::Relu)
            .verify_polytope(&[], &halfspace([1], z(0)), &solver)
            .unwrap();
        assert!(matches!(
            result,
            ExactOutcome::Unknown(SmtUnknown::FormulaSize)
        ));
    }

    #[test]
    fn rejects_invalid_dimensions_and_bounds_at_public_boundaries() {
        let activation = Activation::Identity;
        assert!(matches!(
            Network::new(vec![]),
            Err(RobustnessError::EmptyNetwork)
        ));
        assert!(matches!(
            Layer::new(vec![], vec![], activation),
            Err(RobustnessError::EmptyLayer)
        ));
        assert!(matches!(
            Layer::new(vec![vec![]], vec![z(0)], activation),
            Err(RobustnessError::EmptyLayer)
        ));
        assert!(matches!(
            Layer::new(vec![vec![z(0)]], vec![], activation),
            Err(RobustnessError::Dimension {
                context: "bias vector",
                ..
            })
        ));
        assert!(matches!(
            Layer::new(vec![vec![z(0)], vec![]], vec![z(0), z(0)], activation),
            Err(RobustnessError::Dimension {
                context: "weight row",
                ..
            })
        ));
        let wide = Layer::new(vec![vec![z(0), z(0)]], vec![z(0)], activation).unwrap();
        let narrow = Layer::new(vec![vec![z(0)]], vec![z(0)], activation).unwrap();
        let network = unary(activation);
        assert!(matches!(
            Network::new(vec![narrow, wide]),
            Err(RobustnessError::Dimension {
                context: "layer input",
                ..
            })
        ));
        assert!(matches!(
            network.evaluate(&[]),
            Err(RobustnessError::Dimension {
                context: "network input",
                ..
            })
        ));
        assert!(matches!(
            network.certify_box(&[], &halfspace([1], z(0))),
            Err(RobustnessError::Dimension {
                context: "input box",
                ..
            })
        ));
        assert!(matches!(
            network.verify_polytope(&[], &halfspace([], z(0)), &SmtSolver::default()),
            Err(RobustnessError::Dimension {
                context: "output property",
                ..
            })
        ));
        assert!(matches!(
            network.verify_polytope(
                &[halfspace([], z(0))],
                &halfspace([1], z(0)),
                &SmtSolver::default()
            ),
            Err(RobustnessError::Dimension {
                context: "input halfspace",
                ..
            })
        ));
        assert_eq!(
            Interval::new(z(1), z(-1)),
            Err(RobustnessError::InvertedInterval)
        );
        assert_eq!(
            network.certify_l_infinity_ball(&[z(0)], z(-1), &halfspace([1], z(0))),
            Err(RobustnessError::NegativeRadius)
        );
    }

    #[test]
    fn raw_ratios_are_checked_and_normalized_before_arithmetic() {
        let invalid = BigRational::new_raw(1.into(), BigInt::ZERO);
        let raw_half = BigRational::new_raw((-2).into(), (-4).into());
        let network = unary(Activation::Identity);
        assert_eq!(
            network.evaluate(std::slice::from_ref(&raw_half)).unwrap(),
            [q(1, 2)]
        );
        assert_eq!(
            Interval::new(raw_half, q(3, 4)).unwrap().endpoints(),
            (&q(1, 2), &q(3, 4))
        );
        assert!(matches!(
            Halfspace::new(vec![invalid.clone()], z(0)),
            Err(RobustnessError::ZeroDenominator)
        ));
        assert_eq!(
            Interval::new(z(0), invalid.clone()),
            Err(RobustnessError::ZeroDenominator)
        );
        assert_eq!(
            network.evaluate(std::slice::from_ref(&invalid)),
            Err(RobustnessError::ZeroDenominator)
        );
        assert_eq!(
            network.certify_l_infinity_ball(&[z(0)], invalid, &halfspace([1], z(0))),
            Err(RobustnessError::ZeroDenominator)
        );
    }
}
