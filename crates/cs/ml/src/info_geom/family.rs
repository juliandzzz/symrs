//! Log-partition duality and covariance geometry of minimal finite exponential families.

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs::math::REAL_ERF_DOMAIN_PREDICATE;
use symrs::{DomainCondition, Expr, ExprError, SymbolicExprMatrix, exp};
use symrs_diffgeom::{Chart, MetricTensor, Signature};

use super::{InformationGeometryError, ln_positive, normalize};

/// The full natural parameter space ℝᵈ of a minimal finite exponential family.
/// The carrier masses are not required to sum to one.
#[derive(Clone, Debug)]
pub struct ExponentialFamily {
    chart: Chart,
    support: Vec<Atom>,
}

/// The exact symbolic law and moments at a rational natural parameter.
#[derive(Debug)]
pub struct ExponentialPoint<'family> {
    family: &'family ExponentialFamily,
    natural: Vec<Expr>,
    log_partition: Expr,
    probabilities: Vec<Expr>,
}

impl ExponentialFamily {
    /// Each atom is `(positive carrier mass, sufficient-statistic vector)`.
    /// Statistic vectors must affinely span the chart to ensure positive Fisher information.
    pub fn new(
        chart: Chart,
        support: impl IntoIterator<Item = (BigRational, Vec<BigRational>)>,
    ) -> Result<Self, InformationGeometryError> {
        let support = support
            .into_iter()
            .map(|(mass, statistics)| Atom::new(chart.dimension(), mass, statistics))
            .collect::<Result<Vec<_>, _>>()?;
        require_minimal(&support, chart.dimension())?;
        Ok(Self { chart, support })
    }

    /// A(θ) = log(∑ᵢ hᵢ exp(θ·Tᵢ)) as a function of the real chart coordinates.
    pub fn log_partition(&self) -> Expr {
        ln_positive(Expr::add(self.unnormalized(&self.coordinate_expressions())))
    }

    /// Evaluate the law at exact rational natural coordinates.
    pub fn at(
        &self,
        natural: &[BigRational],
    ) -> Result<ExponentialPoint<'_>, InformationGeometryError> {
        check_dimension(self.chart.dimension(), natural.len())?;
        let natural = natural
            .iter()
            .map(|value| Ok(Expr::from_normalized_rational(normalize(value)?)))
            .collect::<Result<Vec<_>, ExprError>>()?;
        Ok(self.evaluate(natural)?)
    }

    /// D_A(first, second) = A(first) − A(second) − ∇A(second)·(first − second).
    /// This is KL(P_second || P_first), not the reverse.
    pub fn bregman(
        &self,
        first: &[BigRational],
        second: &[BigRational],
    ) -> Result<Expr, InformationGeometryError> {
        let first = self.at(first)?;
        let second = self.at(second)?;
        let displacement = first
            .natural
            .iter()
            .zip(&second.natural)
            .map(|(x, y)| x - y);
        Ok(first.log_partition()
            - second.log_partition()
            - dot(&second.expectation(), displacement))
    }

    /// D_A*(η(first), η(second)) = D_A(second, first), where η = ∇A.
    /// Takes natural preimages; it does not solve the inverse moment problem.
    pub fn dual_bregman(
        &self,
        first: &[BigRational],
        second: &[BigRational],
    ) -> Result<Expr, InformationGeometryError> {
        self.bregman(second, first)
    }

    /// The Fisher–Rao metric field in natural coordinates: ∇²A = Cov_θ(T).
    /// The affine-span check proves positive-definiteness throughout the real chart.
    pub fn fisher_rao_metric(&self) -> Result<MetricTensor, InformationGeometryError> {
        self.evaluate(self.coordinate_expressions())?
            .covariance_metric()
    }

    fn coordinate_expressions(&self) -> Vec<Expr> {
        self.chart
            .coordinates()
            .iter()
            .map(|coordinate| {
                let expression = Expr::symbol(coordinate.name());
                expression
                    .clone()
                    .with_domain_condition(DomainCondition::predicate(
                        REAL_ERF_DOMAIN_PREDICATE,
                        [expression],
                    ))
            })
            .collect()
    }

    fn unnormalized(&self, natural: &[Expr]) -> Vec<Expr> {
        self.support
            .iter()
            .map(|atom| {
                let exponent = dot(
                    natural,
                    atom.statistics
                        .iter()
                        .cloned()
                        .map(Expr::from_normalized_rational),
                );
                let weight = Expr::from_normalized_rational(atom.mass.clone());
                if exponent.as_rational().is_some_and(Zero::is_zero) {
                    weight.with_conditions(exponent.domain_conditions().iter().cloned())
                } else {
                    weight * exp(exponent)
                }
            })
            .collect()
    }

    fn evaluate(&self, natural: Vec<Expr>) -> Result<ExponentialPoint<'_>, ExprError> {
        let weights = self.unnormalized(&natural);
        let partition = Expr::add(weights.iter().cloned());
        let reciprocal = partition.pow_i64(-1)?;
        Ok(ExponentialPoint {
            family: self,
            natural,
            log_partition: ln_positive(partition),
            probabilities: weights
                .into_iter()
                .map(|weight| weight * &reciprocal)
                .collect(),
        })
    }
}

impl ExponentialPoint<'_> {
    pub fn log_partition(&self) -> &Expr {
        &self.log_partition
    }

    /// Probability masses in the order of the input support.
    pub fn probabilities(&self) -> &[Expr] {
        &self.probabilities
    }

    /// Expectation coordinates `η = ∇A = E_θ[T]`.
    pub fn expectation(&self) -> Vec<Expr> {
        (0..self.family.chart.dimension())
            .map(|i| self.moment(|stat| stat[i].clone()))
            .collect()
    }

    /// The Legendre dual potential A*(η) = θ·η − A(θ) at this point's expectation coordinates.
    pub fn dual_potential(&self) -> Expr {
        dot(&self.natural, self.expectation()) - self.log_partition()
    }

    /// Raise the supplied gradient covector in the natural chart by the inverse Fisher metric.
    pub fn natural_gradient(
        &self,
        gradient: &[Expr],
    ) -> Result<Vec<Expr>, InformationGeometryError> {
        let dimension = self.family.chart.dimension();
        check_dimension(dimension, gradient.len())?;
        let metric = self.covariance_metric()?;
        (0..dimension)
            .map(|row| {
                let inverse_row = (0..dimension)
                    .map(|column| metric.inverse_component(row, column))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(dot(gradient, inverse_row))
            })
            .collect()
    }

    fn covariance_metric(&self) -> Result<MetricTensor, InformationGeometryError> {
        let eta = self.expectation();
        let rows = eta
            .iter()
            .enumerate()
            .map(|(i, m_i)| {
                eta.iter()
                    .enumerate()
                    .map(|(j, m_j)| self.moment(|stat| &stat[i] * &stat[j]) - m_i * m_j)
                    .collect()
            })
            .collect();
        Ok(MetricTensor::with_signature(
            self.family.chart.clone(),
            rows,
            Signature::new(eta.len(), 0),
        )?)
    }

    fn moment(&self, statistic: impl Fn(&[BigRational]) -> BigRational) -> Expr {
        let statistics = self
            .family
            .support
            .iter()
            .map(|atom| Expr::from_normalized_rational(statistic(&atom.statistics)));
        dot(self.probabilities(), statistics)
    }
}

#[derive(Clone, Debug)]
struct Atom {
    mass: BigRational,
    statistics: Vec<BigRational>,
}

impl Atom {
    fn new(
        dimension: usize,
        mass: BigRational,
        statistics: Vec<BigRational>,
    ) -> Result<Self, InformationGeometryError> {
        check_dimension(dimension, statistics.len())?;
        let mass = normalize(&mass)?;
        if !mass.is_positive() {
            return Err(InformationGeometryError::InvalidInput(
                "exponential-family carrier masses must be strictly positive",
            ));
        }
        let statistics = statistics.iter().map(normalize).collect::<Result<_, _>>()?;
        Ok(Self { mass, statistics })
    }
}

fn require_minimal(support: &[Atom], dimension: usize) -> Result<(), InformationGeometryError> {
    let error = InformationGeometryError::InvalidInput(
        "sufficient statistics must affinely span the natural chart",
    );
    if support.len() <= dimension {
        return Err(error);
    }
    let origin = &support[0].statistics;
    let offsets = support[1..]
        .iter()
        .map(|atom| {
            atom.statistics
                .iter()
                .zip(origin)
                .map(|(x, y)| Expr::from_normalized_rational(x - y))
                .collect()
        })
        .collect();
    if SymbolicExprMatrix::from_rows(offsets)?.rank()? != dimension {
        return Err(error);
    }
    Ok(())
}

fn check_dimension(expected: usize, actual: usize) -> Result<(), InformationGeometryError> {
    if actual != expected {
        return Err(InformationGeometryError::Dimension { expected, actual });
    }
    Ok(())
}

fn dot(left: &[Expr], right: impl IntoIterator<Item = Expr>) -> Expr {
    Expr::add(left.iter().zip(right).map(|(x, y)| x * y))
}
