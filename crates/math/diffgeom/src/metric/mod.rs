//! Coordinate charts and exact pseudo-Riemannian metrics.

use std::cmp::Ordering;
use std::collections::HashMap;

use num_rational::BigRational;
use symrs::math::{PredicateDecision, exact_equal};
use symrs::{
    Assumptions, DomainCondition, Expr, ExprExt, ExprView, Predicate, Symbol, SymbolicExprMatrix,
    substitute,
};

pub use crate::chart::Chart;
use crate::scalar::{check_expression, is_zero, negate, normalize, scale};
use crate::tensor::{CoordinateTensor, check_vector_values, zero_components};
use crate::{DiffgeomLimits, GeometryError};

mod indices;
mod matrix;
mod named;
mod pde;

pub(crate) use matrix::{FieldBlock, determinant};
use matrix::{exact_sign, inertia, invert_blocks, validate_square};

/// Inertia written as the number of positive and negative directions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Signature {
    positive: usize,
    negative: usize,
}

impl Signature {
    pub const fn new(positive: usize, negative: usize) -> Self {
        Self { positive, negative }
    }

    pub const fn positive(self) -> usize {
        self.positive
    }

    pub const fn negative(self) -> usize {
        self.negative
    }
}

/// Symmetric nondegenerate metric on its regular locus, with exact inverse.
#[derive(Clone, Debug)]
pub struct MetricTensor {
    chart: Chart,
    metric: SymbolicExprMatrix,
    inverse: SymbolicExprMatrix,
    determinant: Expr,
    limits: DiffgeomLimits,
    signature: Option<Signature>,
}

/// The torsion-free metric-compatible connection of a coordinate metric.
#[derive(Clone, Debug)]
pub struct Connection {
    metric: MetricTensor,
    first: CoordinateTensor,
    second: CoordinateTensor,
}

/// Curvature with mixed Riemann, Ricci and scalar contractions already computed.
#[derive(Clone, Debug)]
pub struct Curvature {
    metric: MetricTensor,
    mixed: CoordinateTensor,
    ricci: CoordinateTensor,
    scalar: Expr,
}

impl MetricTensor {
    /// Sets the scalar work budget for subsequent connection and curvature
    /// computations, including tensor derivatives and scalar invariants.
    #[must_use]
    pub const fn with_limits(mut self, limits: DiffgeomLimits) -> Self {
        self.limits = limits;
        self
    }

    pub fn dimension(&self) -> usize {
        self.chart.dimension()
    }

    pub(crate) fn require_chart(&self, chart: &Chart) -> Result<(), GeometryError> {
        if &self.chart != chart {
            return Err(GeometryError::ChartMismatch);
        }
        Ok(())
    }

    pub(crate) fn require_same_chart(&self, other: &Self) -> Result<(), GeometryError> {
        self.require_chart(&other.chart)
    }

    /// Constructs a metric on the common domain of its entries where its determinant is nonzero.
    /// Opaque unary profiles are treated as smooth functions and differentiated formally.
    pub fn new(chart: Chart, rows: Vec<Vec<Expr>>) -> Result<Self, GeometryError> {
        Self::build(chart, rows, None)
    }

    /// Declares the signature on the chosen connected regular chart domain.
    /// Rejects inconsistent dimensions and any contradiction decidable without this declaration.
    /// Opaque unary profiles are treated as in [`Self::new`].
    pub fn with_signature(
        chart: Chart,
        rows: Vec<Vec<Expr>>,
        signature: Signature,
    ) -> Result<Self, GeometryError> {
        let metric = Self::build(chart, rows, Some(signature))?;
        if let Some(sign) = exact_sign(&metric.determinant)
            && (sign == Ordering::Less) != (signature.negative() % 2 == 1)
        {
            return Err(GeometryError::InvalidSignature);
        }
        match metric.infer_signature() {
            Ok(found) if found != signature => Err(GeometryError::InvalidSignature),
            Ok(_) | Err(GeometryError::UndeterminedSignature) => Ok(metric),
            Err(error) => Err(error),
        }
    }

    pub fn chart(&self) -> &Chart {
        &self.chart
    }

    pub fn component(&self, row: usize, column: usize) -> Result<Expr, GeometryError> {
        self.chart.coordinate(row)?;
        self.chart.coordinate(column)?;
        Ok(self.metric.entry(row, column)?)
    }

    pub fn inverse_component(&self, row: usize, column: usize) -> Result<Expr, GeometryError> {
        self.chart.coordinate(row)?;
        self.chart.coordinate(column)?;
        Ok(self.inverse.entry(row, column)?)
    }

    pub(crate) fn inverse_entries(&self) -> impl Iterator<Item = (usize, usize, &Expr)> {
        self.inverse.iter_stored()
    }

    pub fn determinant(&self) -> &Expr {
        &self.determinant
    }

    /// The common regular-locus restrictions of coordinate metric calculations.
    pub fn domain_conditions(&self) -> &[DomainCondition] {
        self.determinant.domain_conditions()
    }

    /// Returns the declared signature or computes inertia by exact congruence.
    pub fn signature(&self) -> Result<Signature, GeometryError> {
        match self.signature {
            Some(signature) => Ok(signature),
            None => self.infer_signature(),
        }
    }

    /// Computes inertia independently of the declaration after exact coordinate substitution.
    /// Rejects singular points and proven nonzero-guard violations; unproved or
    /// opaque source predicates remain the caller’s domain obligations.
    pub fn signature_at(&self, coordinates: &[Expr]) -> Result<Signature, GeometryError> {
        let n = self.chart.dimension();
        if coordinates.len() != n {
            return Err(GeometryError::Shape {
                expected: n,
                actual: coordinates.len(),
            });
        }
        for value in coordinates {
            check_expression(value)?;
        }
        let replacements: HashMap<_, _> = self
            .chart
            .coordinates()
            .iter()
            .zip(coordinates)
            .map(|(coordinate, value)| (Expr::symbol(coordinate.name()), value.clone()))
            .collect();
        let determinant =
            substitute(&self.determinant, &replacements).map_err(|error| match error {
                symrs::ExprError::UndefinedZeroPower => GeometryError::OutsideMetricDomain,
                error => error.into(),
            })?;
        let zero = Expr::integer(0);
        if exact_equal(&determinant, &zero) == PredicateDecision::True {
            return Err(GeometryError::SingularMetric);
        }
        if determinant.domain_conditions().iter().any(|guard| {
            matches!(guard, DomainCondition::NonZero(value) if exact_equal(value, &zero) == PredicateDecision::True)
        }) {
            return Err(GeometryError::OutsideMetricDomain);
        }
        inertia(self.rows(|row, column| {
            self.limits
                .normalize(substitute(&self.component(row, column)?, &replacements)?)
        })?)
    }

    /// The positive coordinate volume density √|det g| on the chosen regular domain.
    pub fn volume_density(&self) -> Result<Expr, GeometryError> {
        let determinant = self.determinant.clone();
        let negative = exact_sign(&determinant)
            .map(|sign| sign == Ordering::Less)
            .or_else(|| {
                self.signature
                    .map(|signature| signature.negative() % 2 == 1)
            });
        let radicand = match negative {
            Some(true) => negate(determinant),
            Some(false) => determinant,
            None => Expr::apply("abs", [determinant]),
        };
        // Cancel before factoring: block determinants can have removable poles.
        // A square can only lose its outer root on the nonnegative branch.
        let radicand = self.limits.normalize(radicand)?;
        if let Ok(factored) = radicand.factor()
            && let ExprView::Pow { base, exponent } = factored.view()
            && *exponent == 2.into()
            && Assumptions::new().decide(&Predicate::nonnegative(base.clone()))
                == PredicateDecision::True
        {
            return Ok(base
                .clone()
                .with_conditions(radicand.domain_conditions().iter().cloned()));
        }
        Ok(Expr::pow_rational(
            radicand,
            BigRational::new(1.into(), 2.into()),
        )?)
    }

    /// Coordinate tensor with components g_{μν}.
    pub fn covariant_tensor(&self) -> Result<CoordinateTensor, GeometryError> {
        self.tensor_from_fn(0, 2, |indices| self.component(indices[0], indices[1]))
    }

    /// Computes the torsion-free metric-compatible connection.
    pub fn connection(&self) -> Result<Connection, GeometryError> {
        Connection::new(self)
    }

    /// Computes curvature and its Ricci contractions. Reuse the result when
    /// computing several invariants of the same metric.
    pub fn curvature(&self) -> Result<Curvature, GeometryError> {
        self.connection()?.curvature()
    }

    /// Computes the covariant Ricci tensor.
    pub fn ricci_tensor(&self) -> Result<CoordinateTensor, GeometryError> {
        Ok(self.curvature()?.ricci)
    }

    /// Computes the Ricci scalar.
    pub fn ricci_scalar(&self) -> Result<Expr, GeometryError> {
        Ok(self.curvature()?.scalar)
    }

    /// Computes the covariant Einstein tensor.
    pub fn einstein_tensor(&self) -> Result<CoordinateTensor, GeometryError> {
        self.curvature()?.einstein()
    }

    /// Computes the contraction Rᵢⱼₖₗ Rⁱʲᵏˡ.
    pub fn kretschmann_scalar(&self) -> Result<Expr, GeometryError> {
        self.curvature()?.kretschmann()
    }

    /// Returns geodesic residuals along coordinate functions of an affine parameter.
    /// Each coordinate `x` and its derivatives are represented as `Derivative(n, x, parameter)`.
    pub fn geodesic_equations(&self, parameter: &Symbol) -> Result<Vec<Expr>, GeometryError> {
        self.connection()?.geodesic_equations_along(parameter)
    }

    /// Lie derivative of the metric, whose vanishing is Killing’s equation.
    pub fn killing_equations(
        &self,
        vector: &CoordinateTensor,
    ) -> Result<CoordinateTensor, GeometryError> {
        self.covariant_tensor()?.lie_derivative(vector)
    }

    /// True if every Killing-equation component normalizes to exact zero.
    /// False can also indicate an identity outside the scalar normalizer.
    pub fn is_killing(&self, vector: &CoordinateTensor) -> Result<bool, GeometryError> {
        Ok(self.killing_equations(vector)?.is_zero())
    }

    /// Signed density derivative: sign(det g) ρ ∂ᵢ(ρ f), with ρ = √|det g|.
    pub(crate) fn density_weighted_partial(
        &self,
        value: &Expr,
        axis: usize,
    ) -> Result<Expr, GeometryError> {
        let coordinate = self.chart.coordinate(axis)?;
        let determinant = &self.determinant;
        self.limits.normalize(Expr::add([
            Expr::mul([determinant.clone(), self.limits.partial(value, coordinate)?]),
            scale(
                Expr::mul([value.clone(), self.limits.partial(determinant, coordinate)?]),
                1,
                2,
            ),
        ]))
    }

    pub(crate) fn coordinate(&self, index: usize) -> Result<&Symbol, GeometryError> {
        self.chart.coordinate(index)
    }

    pub(crate) fn subchart(&self, axes: &[usize]) -> Result<Chart, GeometryError> {
        let coordinates = axes
            .iter()
            .map(|&axis| self.coordinate(axis).cloned())
            .collect::<Result<_, _>>()?;
        Chart::new(coordinates)
    }

    pub(crate) fn chart_substitution(
        &self,
        values: &[Expr],
    ) -> Result<HashMap<Expr, Expr>, GeometryError> {
        check_vector_values(self.dimension(), values)?;
        Ok(self
            .chart
            .coordinates()
            .iter()
            .zip(values)
            .map(|(coordinate, value)| (Expr::symbol(coordinate.name()), value.clone()))
            .collect())
    }

    fn same_geometry(&self, other: &Self) -> Result<bool, GeometryError> {
        Ok(self.chart == other.chart
            && self.metric == other.metric
            && self.signature()? == other.signature()?)
    }

    pub(crate) fn validate_tensor_chart(
        &self,
        tensor: &CoordinateTensor,
    ) -> Result<(), GeometryError> {
        tensor.require_chart(&self.chart)
    }

    pub(crate) fn tensor_from_fn(
        &self,
        upper: usize,
        lower: usize,
        component: impl Fn(&[usize]) -> Result<Expr, GeometryError> + Sync,
    ) -> Result<CoordinateTensor, GeometryError> {
        CoordinateTensor::try_from_fn(self.chart.clone(), upper, lower, |indices| {
            let value = component(indices)?;
            self.limits.check_expression(&value)?;
            Ok(value)
        })
    }

    fn build(
        chart: Chart,
        mut rows: Vec<Vec<Expr>>,
        signature: Option<Signature>,
    ) -> Result<Self, GeometryError> {
        let n = chart.dimension();
        validate_square(&rows, n)?;
        if signature.is_some_and(|s| s.positive().checked_add(s.negative()) != Some(n)) {
            return Err(GeometryError::InvalidSignature);
        }
        for row in &rows {
            for value in row {
                check_expression(value)?;
            }
        }
        for i in 0..n {
            rows[i][i] = normalize(rows[i][i].clone())?;
            for j in i + 1..n {
                let left = normalize(rows[i][j].clone())?;
                let right = &rows[j][i];
                if left != *right
                    && !is_zero(&normalize(Expr::add([
                        left.clone(),
                        negate(right.clone()),
                    ]))?)
                {
                    return Err(GeometryError::AsymmetricMetric { row: i, column: j });
                }
                let value = left.with_conditions(right.domain_conditions().iter().cloned());
                rows[i][j] = value.clone();
                rows[j][i] = value;
            }
        }
        let (det, inverse) = invert_blocks(&rows)?;
        let det = det.with_conditions(
            rows.iter()
                .flatten()
                .flat_map(|x| x.domain_conditions().iter().cloned()),
        );
        let determinant = if det.as_rational().is_some() {
            det
        } else {
            det.with_domain_condition(DomainCondition::NonZero(det.clone()))
        };
        Ok(Self {
            chart,
            metric: SymbolicExprMatrix::from_rows_with_limits(
                rows,
                symrs::math::SymbolicMatrixLimits::unbounded(),
            )?,
            inverse,
            determinant,
            limits: DiffgeomLimits::default(),
            signature,
        })
    }

    fn infer_signature(&self) -> Result<Signature, GeometryError> {
        inertia(self.rows(|row, column| self.component(row, column))?)
    }

    fn rows(
        &self,
        mut entry: impl FnMut(usize, usize) -> Result<Expr, GeometryError>,
    ) -> Result<Vec<Vec<Expr>>, GeometryError> {
        let n = self.chart.dimension();
        (0..n)
            .map(|i| (0..n).map(|j| entry(i, j)).collect())
            .collect()
    }
}

impl Connection {
    pub fn new(metric: &MetricTensor) -> Result<Self, GeometryError> {
        let first = first_kind(metric)?;
        let n = metric.dimension();
        let second = symmetric_connection(metric, 1, |rho, mu, nu| {
            let sum = (0..n)
                .map(|a| {
                    Ok(Expr::mul([
                        metric.inverse_component(rho, a)?,
                        first.at(&[a, mu, nu]).clone(),
                    ]))
                })
                .sum::<Result<Expr, GeometryError>>()?;
            metric.limits.normalize(sum)
        })?;
        Ok(Self {
            metric: metric.clone(),
            first,
            second,
        })
    }

    pub fn metric(&self) -> &MetricTensor {
        &self.metric
    }

    pub(crate) fn chart_substitution(
        &self,
        values: &[Expr],
    ) -> Result<HashMap<Expr, Expr>, GeometryError> {
        self.metric.chart_substitution(values)
    }

    pub(crate) fn domain_conditions(&self) -> &[DomainCondition] {
        self.metric.domain_conditions()
    }

    pub(crate) fn transport_coefficients(
        &self,
        velocity: &[Expr],
        pull_back: impl Fn(&Expr) -> Result<Expr, GeometryError>,
    ) -> Result<Vec<Vec<Expr>>, GeometryError> {
        let n = velocity.len();
        (0..n)
            .map(|rho| {
                (0..n)
                    .map(|sigma| {
                        let terms = velocity.iter().enumerate().map(|(mu, v)| {
                            let gamma = pull_back(self.second.at(&[rho, mu, sigma]))?;
                            Ok(Expr::mul([gamma, v.clone()]))
                        });
                        self.metric
                            .limits
                            .normalize(terms.sum::<Result<Expr, GeometryError>>()?)
                    })
                    .collect()
            })
            .collect()
    }

    /// Christoffel symbols Γ_{ρμν}, indexed in this order; not a tensor under chart changes.
    pub fn christoffel_first(&self) -> &CoordinateTensor {
        &self.first
    }

    /// Christoffel symbols Γ^ρ_{μν}, indexed in this order; not a tensor under chart changes.
    pub fn christoffel_second(&self) -> &CoordinateTensor {
        &self.second
    }

    /// Appends the derivative slot **last**: a tensor of variance `(p, q)` becomes
    /// `(p, q + 1)`. For example, `result[i, j, k]` represents ∇ₖTᵢⱼ.
    pub fn covariant_derivative(
        &self,
        tensor: &CoordinateTensor,
    ) -> Result<CoordinateTensor, GeometryError> {
        self.metric.validate_tensor_chart(tensor)?;
        let (upper, lower) = tensor.variance();
        let n = self.metric.dimension();
        self.metric.tensor_from_fn(upper, lower + 1, |indices| {
            let (&mu, slots) = indices.split_last().expect("derivative adds one slot");
            let mut terms = vec![
                self.metric
                    .limits
                    .partial(tensor.at(slots), self.metric.coordinate(mu)?)?,
            ];
            let mut replaced = slots.to_vec();
            for (slot, &index) in slots.iter().enumerate() {
                for a in 0..n {
                    replaced[slot] = a;
                    let raised = slot < upper;
                    let gamma = if raised {
                        self.second.at(&[index, mu, a])
                    } else {
                        self.second.at(&[a, mu, index])
                    };
                    let term = Expr::mul([gamma.clone(), tensor.at(&replaced).clone()]);
                    terms.push(if raised { term } else { negate(term) });
                }
                replaced[slot] = index;
            }
            self.metric.limits.normalize(Expr::add(terms))
        })
    }

    pub(crate) fn covariant_divergence(
        &self,
        tensor: &CoordinateTensor,
    ) -> Result<CoordinateTensor, GeometryError> {
        self.metric.validate_tensor_chart(tensor)?;
        let (actual_upper, actual_lower) = tensor.variance();
        if (actual_upper, actual_lower) != (0, 2) {
            return Err(GeometryError::Variance {
                expected_upper: 0,
                expected_lower: 2,
                actual_upper,
                actual_lower,
            });
        }
        let derivative = self.covariant_derivative(tensor)?;
        let n = self.metric.dimension();
        self.metric.tensor_from_fn(0, 1, |indices| {
            let sum = (0..n)
                .flat_map(|mu| (0..n).map(move |rho| (mu, rho)))
                .map(|(mu, rho)| {
                    Ok(Expr::mul([
                        self.metric.inverse_component(mu, rho)?,
                        derivative.at(&[mu, indices[0], rho]).clone(),
                    ]))
                })
                .sum::<Result<Expr, GeometryError>>()?;
            self.metric.limits.normalize(sum)
        })
    }

    /// Parameterizes each chart coordinate as a formal function of `parameter`.
    /// Returns the left sides of the affinely parameterized geodesic equations.
    pub fn geodesic_equations_along(&self, parameter: &Symbol) -> Result<Vec<Expr>, GeometryError> {
        let coordinates = self.metric.chart().coordinates();
        let parameter = Expr::symbol(parameter.name());
        let jet = |order, coordinate: &Symbol| {
            Expr::apply(
                "Derivative",
                [
                    Expr::integer(order),
                    Expr::symbol(coordinate.name()),
                    parameter.clone(),
                ],
            )
        };
        let position: HashMap<_, _> = coordinates
            .iter()
            .map(|coordinate| (Expr::symbol(coordinate.name()), jet(0, coordinate)))
            .collect();
        let velocity = coordinates
            .iter()
            .map(|coordinate| jet(1, coordinate))
            .collect::<Vec<_>>();
        let acceleration = coordinates
            .iter()
            .map(|coordinate| jet(2, coordinate))
            .collect::<Vec<_>>();
        self.geodesic_residuals(&velocity, &acceleration, |gamma| {
            Ok(substitute(gamma, &position)?)
        })
    }

    /// Generates the left sides of the affinely parameterized geodesic equations.
    /// Each residual must be set equal to zero; input jets are in chart order.
    pub fn geodesic_equations(
        &self,
        velocity: &[Expr],
        acceleration: &[Expr],
    ) -> Result<Vec<Expr>, GeometryError> {
        let n = self.metric.dimension();
        check_vector_values(n, velocity)?;
        check_vector_values(n, acceleration)?;
        self.geodesic_residuals(velocity, acceleration, |gamma| Ok(gamma.clone()))
    }

    /// Computes the Riemann and Ricci contractions of this connection.
    pub fn curvature(&self) -> Result<Curvature, GeometryError> {
        Curvature::from_mixed(&self.metric, self.mixed_riemann()?)
    }

    pub(crate) fn geodesic_residuals(
        &self,
        velocity: &[Expr],
        acceleration: &[Expr],
        evaluate_connection: impl Fn(&Expr) -> Result<Expr, GeometryError>,
    ) -> Result<Vec<Expr>, GeometryError> {
        acceleration
            .iter()
            .enumerate()
            .map(|(rho, ddot)| {
                let mut terms = vec![ddot.clone()];
                for (mu, v) in velocity.iter().enumerate() {
                    for (nu, w) in velocity.iter().enumerate().skip(mu) {
                        let term = Expr::mul([
                            evaluate_connection(self.second.at(&[rho, mu, nu]))?,
                            v.clone(),
                            w.clone(),
                        ]);
                        terms.push(if mu == nu { term } else { scale(term, 2, 1) });
                    }
                }
                self.metric.limits.normalize(Expr::add(terms))
            })
            .collect()
    }

    fn mixed_riemann(&self) -> Result<CoordinateTensor, GeometryError> {
        let n = self.metric.dimension();
        let gamma = &self.second;
        let offset = |a, b, c, d| ((a * n + b) * n + c) * n + d;
        let mut derivatives = zero_components(n, 4)?;
        for rho in 0..n {
            for mu in 0..n {
                for nu in mu..n {
                    for axis in 0..n {
                        let value = self
                            .metric
                            .limits
                            .partial(gamma.at(&[rho, mu, nu]), self.metric.coordinate(axis)?)?;
                        derivatives[offset(rho, mu, nu, axis)] = value.clone();
                        derivatives[offset(rho, nu, mu, axis)] = value;
                    }
                }
            }
        }
        let mut components = zero_components(n, 4)?;
        for rho in 0..n {
            for sigma in 0..n {
                for mu in 0..n {
                    for nu in mu + 1..n {
                        let dd = [
                            derivatives[offset(rho, nu, sigma, mu)].clone(),
                            negate(derivatives[offset(rho, mu, sigma, nu)].clone()),
                        ];
                        let products = (0..n).flat_map(|a| {
                            let forward = Expr::mul([
                                gamma.at(&[rho, mu, a]).clone(),
                                gamma.at(&[a, nu, sigma]).clone(),
                            ]);
                            let reverse = Expr::mul([
                                gamma.at(&[rho, nu, a]).clone(),
                                gamma.at(&[a, mu, sigma]).clone(),
                            ]);
                            [forward, negate(reverse)]
                        });
                        let value = self
                            .metric
                            .limits
                            .normalize(Expr::add(dd.into_iter().chain(products)))?;
                        components[offset(rho, sigma, mu, nu)] = value.clone();
                        components[offset(rho, sigma, nu, mu)] = negate(value);
                    }
                }
            }
        }
        self.metric.tensor_from_fn(1, 3, |indices| {
            Ok(components[offset(indices[0], indices[1], indices[2], indices[3])].clone())
        })
    }
}

impl Curvature {
    pub fn new(metric: &MetricTensor) -> Result<Self, GeometryError> {
        Self::from_connection(&Connection::new(metric)?)
    }

    pub fn from_connection(connection: &Connection) -> Result<Self, GeometryError> {
        connection.curvature()
    }

    pub(crate) fn matches_metric(&self, metric: &MetricTensor) -> Result<bool, GeometryError> {
        self.metric.same_geometry(metric)
    }

    /// R^ρ{}_{σμν}, in that slot order.
    pub fn riemann(&self) -> &CoordinateTensor {
        &self.mixed
    }

    /// R_{ρσμν}, with both antisymmetric pairs and pair exchange accounted for.
    pub fn riemann_covariant(&self) -> Result<CoordinateTensor, GeometryError> {
        let pairs = Pairs::new(self.metric.dimension());
        let values = self.riemann_pairs(&pairs)?;
        self.tensor_from_pairs(&pairs, &values)
    }

    fn tensor_from_pairs(
        &self,
        pairs: &Pairs,
        values: &[Expr],
    ) -> Result<CoordinateTensor, GeometryError> {
        let dim = pairs.len();
        self.metric.tensor_from_fn(0, 4, |indices| {
            let (Some((i, first_negative)), Some((j, second_negative))) = (
                pairs.oriented(indices[0], indices[1]),
                pairs.oriented(indices[2], indices[3]),
            ) else {
                return Ok(Expr::integer(0));
            };
            let (i, j) = ordered_pair(i, j);
            let value = values[i * dim + j].clone();
            Ok(if first_negative == second_negative {
                value
            } else {
                negate(value)
            })
        })
    }

    pub fn ricci(&self) -> &CoordinateTensor {
        &self.ricci
    }

    pub fn ricci_scalar(&self) -> &Expr {
        &self.scalar
    }

    pub fn einstein(&self) -> Result<CoordinateTensor, GeometryError> {
        self.weighted_ricci(&Expr::integer(1), &scale(self.scalar.clone(), -1, 2))
    }

    pub(crate) fn evaluate_at_ricci_scalar(
        &self,
        expression: &Expr,
        argument: &Symbol,
    ) -> Result<Expr, GeometryError> {
        let substitution = [(Expr::symbol(argument.name()), self.scalar.clone())].into();
        self.metric
            .limits
            .normalize(substitute(expression, &substitution)?)
    }

    pub(crate) fn weighted_ricci(
        &self,
        ricci_weight: &Expr,
        metric_weight: &Expr,
    ) -> Result<CoordinateTensor, GeometryError> {
        self.metric.tensor_from_fn(0, 2, |indices| {
            let component = self.metric.component(indices[0], indices[1])?;
            self.metric.limits.normalize(Expr::add([
                Expr::mul([ricci_weight.clone(), self.ricci.at(indices).clone()]),
                Expr::mul([metric_weight.clone(), component]),
            ]))
        })
    }

    pub(crate) fn jacobi_component(
        &self,
        velocity: &[Expr],
        field: &[Expr],
        rho: usize,
        derivative: Expr,
        pull_back: impl Fn(&Expr) -> Result<Expr, GeometryError>,
    ) -> Result<Expr, GeometryError> {
        let mut terms = Vec::new();
        let count = velocity
            .len()
            .checked_pow(3)
            .and_then(|n| n.checked_add(1))
            .ok_or(GeometryError::SizeOverflow)?;
        terms.try_reserve_exact(count)?;
        terms.push(derivative);
        for (sigma, v_sigma) in velocity.iter().enumerate() {
            for (mu, j_mu) in field.iter().enumerate() {
                for (nu, v_nu) in velocity.iter().enumerate() {
                    let r = pull_back(self.mixed.at(&[rho, sigma, mu, nu]))?;
                    terms.push(Expr::mul([r, v_sigma.clone(), j_mu.clone(), v_nu.clone()]));
                }
            }
        }
        self.metric.limits.normalize(Expr::add(terms))
    }

    /// Fully covariant Weyl tensor; identically zero in dimension three.
    pub fn weyl(&self) -> Result<CoordinateTensor, GeometryError> {
        let n = self.metric.dimension();
        if n < 3 {
            return Err(GeometryError::WeylDimension(n));
        }
        if n == 3 {
            return self.metric.tensor_from_fn(0, 4, |_| Ok(Expr::integer(0)));
        }
        if self.ricci.is_zero() {
            // Vacuum: the Weyl projection is the identity on the common domain.
            return self.riemann_covariant()?.try_map_components(|_, value| {
                Ok(value
                    .clone()
                    .with_conditions(self.scalar.domain_conditions().iter().cloned()))
            });
        }
        let pairs = Pairs::new(n);
        let mut values = self.riemann_pairs(&pairs)?;
        for (i, &(a, b)) in pairs.iter().enumerate() {
            for (j, &(c, d)) in pairs.iter().enumerate().skip(i) {
                let value = &mut values[i * pairs.len() + j];
                *value = self.weyl_component(a, b, c, d, value.clone())?;
            }
        }
        self.tensor_from_pairs(&pairs, &values)
    }

    fn weyl_component(
        &self,
        a: usize,
        b: usize,
        c: usize,
        d: usize,
        riemann: Expr,
    ) -> Result<Expr, GeometryError> {
        let n = self.metric.dimension();
        let denominator = (n - 2) as i64;
        let ac = self.metric.component(a, c)?;
        let ad = self.metric.component(a, d)?;
        let bc = self.metric.component(b, c)?;
        let bd = self.metric.component(b, d)?;
        let trace = Expr::add([
            Expr::mul([ac.clone(), self.ricci.at(&[b, d]).clone()]),
            negate(Expr::mul([ad.clone(), self.ricci.at(&[b, c]).clone()])),
            negate(Expr::mul([bc.clone(), self.ricci.at(&[a, d]).clone()])),
            Expr::mul([bd.clone(), self.ricci.at(&[a, c]).clone()]),
        ]);
        let scalar_trace = Expr::mul([
            self.scalar.clone(),
            Expr::add([Expr::mul([ac, bd]), negate(Expr::mul([ad, bc]))]),
        ]);
        self.metric.limits.normalize(Expr::add([
            riemann,
            scale(trace, -1, denominator),
            scale(scalar_trace, 1, denominator * (n - 1) as i64),
        ]))
    }

    /// R_{ρσμν}R^{ρσμν}, using the exact inverse metric on unordered index pairs.
    pub fn kretschmann(&self) -> Result<Expr, GeometryError> {
        let pairs = Pairs::new(self.metric.dimension());
        let dimension = pairs.len();
        let lowered = self.riemann_pairs(&pairs)?;
        let inverse = self.inverse_bivector_metric(&pairs)?;
        // On bivectors the complete contraction is 4 tr((G⁻¹R)²).
        // Forming R with both pairs raised would require another matrix product.
        let raised = pair_product(&inverse, &lowered, dimension, self.metric.limits)?;
        let mut terms = Vec::new();
        for i in 0..dimension {
            for j in i..dimension {
                let a = &raised[i * dimension + j];
                let b = &raised[j * dimension + i];
                terms.push(scale(
                    Expr::mul([a.clone(), b.clone()]),
                    if i == j { 4 } else { 8 },
                    1,
                ));
            }
        }
        self.metric.limits.normalize(Expr::add(terms))
    }

    fn from_mixed(metric: &MetricTensor, mixed: CoordinateTensor) -> Result<Self, GeometryError> {
        let n = metric.dimension();
        let ricci = metric.tensor_from_fn(0, 2, |indices| {
            let (i, j) = ordered_pair(indices[0], indices[1]);
            metric
                .limits
                .normalize((0..n).map(|a| mixed.at(&[a, i, a, j])).sum())
        })?;
        let trace = (0..n)
            .flat_map(|i| (i..n).map(move |j| (i, j)))
            .map(|(i, j)| {
                let term = Expr::mul([metric.inverse_component(i, j)?, ricci.at(&[i, j]).clone()]);
                Ok(if i == j { term } else { scale(term, 2, 1) })
            })
            .sum::<Result<Expr, GeometryError>>()?;
        let scalar = metric.limits.normalize(trace)?;
        Ok(Self {
            metric: metric.clone(),
            mixed,
            ricci,
            scalar,
        })
    }

    fn riemann_pairs(&self, pairs: &Pairs) -> Result<Vec<Expr>, GeometryError> {
        let m = pairs.len();
        let n = self.metric.dimension();
        let mut components = zero_components(m, 2)?;
        for (i, &(a, b)) in pairs.iter().enumerate() {
            for (j, &(c, d)) in pairs.iter().enumerate().skip(i) {
                let sum = (0..n)
                    .map(|rho| {
                        Ok(Expr::mul([
                            self.metric.component(a, rho)?,
                            self.mixed.at(&[rho, b, c, d]).clone(),
                        ]))
                    })
                    .sum::<Result<Expr, GeometryError>>()?;
                let value = self.metric.limits.normalize(sum)?;
                components[i * m + j] = value.clone();
                components[j * m + i] = value;
            }
        }
        Ok(components)
    }

    fn inverse_bivector_metric(&self, pairs: &Pairs) -> Result<Vec<Expr>, GeometryError> {
        let mut components = Vec::new();
        for &(a, b) in pairs.iter() {
            for &(c, d) in pairs.iter() {
                let ac = self.metric.inverse_component(a, c)?;
                let ad = self.metric.inverse_component(a, d)?;
                let bc = self.metric.inverse_component(b, c)?;
                let bd = self.metric.inverse_component(b, d)?;
                components.push(self.metric.limits.normalize(Expr::add([
                    Expr::mul([ac, bd]),
                    negate(Expr::mul([ad, bc])),
                ]))?);
            }
        }
        Ok(components)
    }
}

fn first_kind(metric: &MetricTensor) -> Result<CoordinateTensor, GeometryError> {
    let n = metric.dimension();
    let mut derivatives = zero_components(n, 3)?;
    let offset = |axis, row, col| (axis * n + row) * n + col;
    for axis in 0..n {
        let coordinate = metric.coordinate(axis)?;
        for i in 0..n {
            for j in i..n {
                let derivative = metric
                    .limits
                    .partial(&metric.component(i, j)?, coordinate)?;
                derivatives[offset(axis, i, j)] = derivative.clone();
                derivatives[offset(axis, j, i)] = derivative;
            }
        }
    }
    symmetric_connection(metric, 0, |rho, mu, nu| {
        let terms = Expr::add([
            derivatives[offset(mu, rho, nu)].clone(),
            derivatives[offset(nu, rho, mu)].clone(),
            negate(derivatives[offset(rho, mu, nu)].clone()),
        ]);
        metric.limits.normalize(scale(terms, 1, 2))
    })
}

fn symmetric_connection(
    metric: &MetricTensor,
    upper: usize,
    mut component: impl FnMut(usize, usize, usize) -> Result<Expr, GeometryError>,
) -> Result<CoordinateTensor, GeometryError> {
    let n = metric.dimension();
    let mut data = zero_components(n, 3)?;
    for rho in 0..n {
        for mu in 0..n {
            for nu in mu..n {
                let value = component(rho, mu, nu)?;
                data[(rho * n + mu) * n + nu] = value.clone();
                data[(rho * n + nu) * n + mu] = value;
            }
        }
    }
    metric.tensor_from_fn(upper, 3 - upper, |indices| {
        Ok(data[(indices[0] * n + indices[1]) * n + indices[2]].clone())
    })
}

fn pair_product(
    left: &[Expr],
    right: &[Expr],
    n: usize,
    limits: DiffgeomLimits,
) -> Result<Vec<Expr>, GeometryError> {
    (0..n)
        .flat_map(|i| {
            (0..n).map(move |j| {
                let terms = (0..n).filter_map(|k| {
                    let a = &left[i * n + k];
                    let b = &right[k * n + j];
                    (!is_zero(a) && !is_zero(b)).then(|| Expr::mul([a.clone(), b.clone()]))
                });
                limits.normalize(Expr::add(terms))
            })
        })
        .collect()
}

struct Pairs {
    coordinates: Vec<(usize, usize)>,
    dimension: usize,
}

impl Pairs {
    fn new(dimension: usize) -> Self {
        let coordinates = (0..dimension)
            .flat_map(|a| (a + 1..dimension).map(move |b| (a, b)))
            .collect();
        Self {
            coordinates,
            dimension,
        }
    }

    fn len(&self) -> usize {
        self.coordinates.len()
    }

    fn iter(&self) -> impl Iterator<Item = &(usize, usize)> {
        self.coordinates.iter()
    }

    fn oriented(&self, a: usize, b: usize) -> Option<(usize, bool)> {
        if a == b {
            return None;
        }
        let (i, j) = ordered_pair(a, b);
        let prefix = i * (2 * self.dimension - i - 1) / 2;
        Some((prefix + j - i - 1, a > b))
    }
}

fn ordered_pair(a: usize, b: usize) -> (usize, usize) {
    (a.min(b), a.max(b))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn null_coordinates_and_general_inverse_are_exact() {
        let chart = Chart::new(["u", "v", "x"].into_iter().map(Symbol::new).collect()).unwrap();
        let h = Expr::symbol("h");
        let zero = Expr::integer(0);
        let one = Expr::integer(1);
        let matrix = vec![
            vec![zero.clone(), one.clone(), one.clone()],
            vec![one.clone(), zero.clone(), zero.clone()],
            vec![one.clone(), zero, h],
        ];
        let metric = MetricTensor::new(chart, matrix).unwrap();
        for i in 0..3 {
            for j in 0..3 {
                let multiply = Expr::add((0..3).map(|k| {
                    Expr::mul([
                        metric.component(i, k).unwrap(),
                        metric.inverse_component(k, j).unwrap(),
                    ])
                }));
                assert!(is_zero(
                    &normalize(Expr::add([multiply, Expr::integer(-i64::from(i == j))])).unwrap()
                ));
            }
        }
    }

    #[test]
    fn validates_symmetry_nondegeneracy_and_signature_at_exact_points() {
        let chart = Chart::new(vec![Symbol::new("x"), Symbol::new("y")]).unwrap();
        let x = Expr::symbol("x");
        let zero = Expr::integer(0);
        let one = Expr::integer(1);
        let negative = Expr::integer(-1);
        let matrix = |a| vec![vec![a, zero.clone()], vec![zero.clone(), one.clone()]];
        let metric = MetricTensor::new(chart.clone(), matrix(x)).unwrap();
        assert!(matches!(
            metric.signature(),
            Err(GeometryError::UndeterminedSignature)
        ));
        assert_eq!(
            metric
                .signature_at(&[negative.clone(), zero.clone()])
                .unwrap(),
            Signature::new(1, 1)
        );
        assert!(matches!(
            metric.signature_at(&[zero.clone(), zero.clone()]),
            Err(GeometryError::SingularMetric)
        ));
        assert!(matches!(
            MetricTensor::with_signature(chart.clone(), matrix(negative), Signature::new(2, 0)),
            Err(GeometryError::InvalidSignature)
        ));
        assert!(matches!(
            MetricTensor::new(
                chart,
                vec![vec![one.clone(), zero.clone()], vec![one.clone(), one]]
            ),
            Err(GeometryError::AsymmetricMetric { row: 0, column: 1 })
        ));
        assert!(matches!(
            Chart::new(vec![Symbol::new("x"), Symbol::new("x")]),
            Err(GeometryError::DuplicateCoordinate(_))
        ));
    }

    #[test]
    fn named_metrics_construct_with_expected_signatures() {
        let m = Expr::symbol("M");
        let a = Expr::symbol("a");
        let ell = Expr::integer(3);
        for metric in [
            MetricTensor::minkowski(4),
            MetricTensor::schwarzschild(m.clone()),
            MetricTensor::reissner_nordstrom(m.clone(), Expr::symbol("Q")),
            MetricTensor::kerr(m, a),
            MetricTensor::anti_de_sitter(ell.clone()),
            MetricTensor::de_sitter(ell.clone()),
            MetricTensor::godel(ell),
            MetricTensor::pp_wave(Expr::symbol("u")),
        ] {
            assert_eq!(metric.unwrap().signature().unwrap(), Signature::new(3, 1));
        }
        assert_eq!(
            MetricTensor::sphere3(Expr::integer(1))
                .unwrap()
                .signature()
                .unwrap(),
            Signature::new(3, 0)
        );
    }

    #[test]
    fn null_pivot_and_domain_guards_do_not_require_a_signature_declaration() {
        let chart = Chart::new(vec![Symbol::new("x"), Symbol::new("y")]).unwrap();
        let x = Expr::symbol("x");
        let zero = Expr::integer(0);
        let one = Expr::integer(1);
        let null = MetricTensor::new(
            chart.clone(),
            vec![
                vec![x.clone(), one.clone()],
                vec![one.clone(), zero.clone()],
            ],
        )
        .unwrap();
        assert_eq!(null.signature().unwrap(), Signature::new(1, 1));
        assert_eq!(
            null.volume_density().unwrap().as_rational().unwrap(),
            &BigRational::from_integer(1.into())
        );
        let guard = DomainCondition::NonZero(x);
        let guarded = MetricTensor::new(
            chart,
            vec![
                vec![one.with_domain_condition(guard), zero.clone()],
                vec![zero.clone(), one],
            ],
        )
        .unwrap();
        assert!(matches!(
            guarded.signature_at(&[zero.clone(), zero]),
            Err(GeometryError::OutsideMetricDomain)
        ));
    }
}
