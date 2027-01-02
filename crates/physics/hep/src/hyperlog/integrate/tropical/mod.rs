//! Exact tropical subtraction for positive Euler integrals (arXiv:2604.20954, §3).
//!
//! Input uses the logarithmic measure `∏ dx_i/x_i` on the positive orthant.
//! Each output is a *sum* of counterterms in ordinary Lebesgue measure. Never
//! integrate the summands separately: only their sum is locally finite.
//! Coefficients and regulator slopes are exact; branch cuts, nonpositive
//! coefficients and unregulated scaling directions are not inferred.

mod geometry;
#[cfg(test)]
mod tests;

use std::collections::BTreeSet;
use std::convert::Infallible;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs::math::solving::{homotopy::HomotopyError, polyhedra::PolyhedronError};
use symrs_algebra::{
    Polynomial,
    linear::{CanonicalField, CanonicalRing, MatrixShapeError, exact_field::FieldError},
    series::{SeriesError, TruncatedPowerSeries},
};
use symrs_core::{Expr, Symbol, check_cancelled};
use thiserror::Error;

use super::{IntegrationError, IntegrationSettings, chart, integrate_certified};
use crate::graph::{ExternalLeg, FeynmanGraph, GraphError};
use crate::hyperlog::fubini::{LinearOrder, LinearReducibilityOptions};
pub use geometry::Facet;
use geometry::{Face, Fan, Projection};

/// One factor `polynomial^(power + slope ε)` of the Euler integrand.
#[derive(Clone, Debug)]
pub struct EulerFactor {
    pub polynomial: Polynomial,
    pub power: BigInt,
    pub slope: BigInt,
}

/// Reusable Newton analysis. Coefficient expansion needs only task-local storage.
#[derive(Clone, Debug)]
pub struct TropicalSubtraction {
    variables: Vec<Symbol>,
    factors: Vec<Factor>,
    shift: Vec<BigInt>,
    facets: Vec<Facet>,
}

/// A convergent integral over `[0, ∞)` in each of the listed variables.
/// An empty variable list denotes a constant, including a localized residue.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FaceIntegral {
    pub variables: Vec<Symbol>,
    pub integrand: Expr,
}

impl FaceIntegral {
    /// Searches the grouped rational/logarithmic alphabet once, returning a
    /// common integration order or an exact obstruction in this chart.
    pub fn linear_order(&self) -> std::result::Result<LinearOrder, IntegrationError> {
        chart::search_order(
            &self.integrand,
            &self.variables,
            &LinearReducibilityOptions::unbounded(),
        )
    }
}

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum TropicalError {
    #[error(
        "expected distinct variables and nonzero polynomials with positive rational coefficients in those variables"
    )]
    InvalidInput,
    #[error("expected an even positive dimension and at least one internal edge")]
    InvalidGraph,
    #[error("Newton support has a free scaling direction after gauge fixing")]
    Scaleless,
    #[error("epsilon does not regulate the logarithmic ray {0:?}")]
    Unregulated(Vec<BigInt>),
    #[error("tropical expansion exceeds addressable storage")]
    Capacity,
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error(transparent)]
    Graph(#[from] GraphError),
    #[error(transparent)]
    Newton(#[from] HomotopyError),
    #[error(transparent)]
    Polyhedron(#[from] PolyhedronError),
    #[error(transparent)]
    Matrix(#[from] MatrixShapeError),
    #[error(transparent)]
    Elimination(#[from] FieldError<Infallible>),
    #[error(transparent)]
    Series(#[from] SeriesError<Infallible>),
    #[error(transparent)]
    Expression(#[from] symrs_core::ExprError),
    #[error(transparent)]
    Integration(#[from] IntegrationError),
}

type Result<T> = std::result::Result<T, TropicalError>;

impl TropicalSubtraction {
    /// Analyzes `∏ P_j^(a_j + b_j ε) ∏ dx_i/x_i` in the given coordinate order.
    /// Rejects kinematic symbols, mixed signs and lower-dimensional Newton hulls.
    pub fn new(variables: &[Symbol], factors: &[EulerFactor]) -> Result<Self> {
        Self::prepare(variables, factors, BigInt::zero())
    }

    /// Unit propagators in `D = dimension − 2ε`, last edge fixed to one.
    /// Returns the projective kernel only: multiply the resulting series by
    /// `Γ(n − L D/2)` separately. Supply numeric Euclidean cut invariants.
    pub fn from_graph(
        graph: &FeynmanGraph,
        dimension: u32,
        cut_invariant: impl Fn(&[&ExternalLeg]) -> Expr,
    ) -> Result<Self> {
        check_cancelled()?;
        if dimension == 0 || !dimension.is_multiple_of(2) || graph.internal_edge_count() == 0 {
            return Err(TropicalError::InvalidGraph);
        }
        let symanzik = graph.symanzik(cut_invariant)?;
        let (variables, [u, f]) = symanzik
            .last_edge_chart()
            .ok_or(TropicalError::InvalidGraph)?;
        let loops = BigInt::from(graph.loop_number());
        let half = dimension / 2;
        let scale = BigInt::from(graph.internal_edge_count()) - &loops * half;
        let factors = [
            EulerFactor {
                polynomial: u,
                power: &scale - half,
                slope: &loops + 1,
            },
            EulerFactor {
                polynomial: f,
                power: -scale,
                slope: -loops,
            },
        ];
        Self::prepare(&variables, &factors, BigInt::one())
    }

    /// Primitive outward normals and the affine tropical degree on every facet.
    #[must_use]
    pub fn facets(&self) -> &[Facet] {
        &self.facets
    }

    /// Extracts the coefficient of `ε^order`. A negative order selects a pole.
    /// Nilsson–Passare continuation handles power divergences and non-dualizable
    /// rays; work can grow exponentially in the number of divergent facets.
    pub fn coefficient(&self, order: i32) -> Result<Vec<FaceIntegral>> {
        check_cancelled()?;
        let mut pending = vec![Branch {
            powers: self.factors.iter().map(|p| p.power.clone()).collect(),
            shift: self.shift.clone(),
            degrees: self.facets.iter().map(|f| f.degree.clone()).collect(),
            scale: BigRational::one(),
            ratios: Vec::new(),
            order: BigInt::from(order),
        }];
        let mut output = Vec::new();
        while let Some(branch) = pending.pop() {
            check_cancelled()?;
            let minimum = (-&branch.order).max(BigInt::zero());
            let minimum = minimum.to_usize().ok_or(TropicalError::Capacity)?;
            match Fan::build(&self.facets, &branch.degrees, &self.factors, minimum)? {
                Fan::Continue(ray) => self.continue_along(&branch, ray, &mut pending)?,
                Fan::Subtract { faces, duals } => {
                    for face in &faces {
                        check_cancelled()?;
                        let precision = &branch.order + face.rays.len() + BigInt::one();
                        let weights =
                            branch.weights(precision.to_usize().ok_or(TropicalError::Capacity)?)?;
                        let projection =
                            Projection::new(face, &self.facets, &duals, &self.variables)?;
                        let mut terms = Vec::new();
                        for other in &faces {
                            check_cancelled()?;
                            if face.contains(other) {
                                terms.push(self.counterterm(
                                    &branch,
                                    &projection,
                                    face,
                                    other,
                                    &duals,
                                    &weights,
                                )?);
                            }
                        }
                        output.try_reserve(1).map_err(|_| TropicalError::Capacity)?;
                        output.push(FaceIntegral {
                            variables: projection.variables,
                            integrand: Expr::add(terms),
                        });
                    }
                }
            }
        }
        Ok(output)
    }

    /// Integrates the grouped, locally finite coefficients by the hyperlog engine.
    /// Each face gets one Fubini order for the full sum. Failure of this sufficient
    /// linear-reducibility test need not obstruct a different chart.
    pub fn integrate_coefficient(&self, order: i32) -> Result<Expr> {
        let mut terms = Vec::new();
        let settings = IntegrationSettings {
            max_weight: usize::MAX,
            check_divergences: true,
            rationalize: false,
        };
        for face in self.coefficient(order)? {
            check_cancelled()?;
            let order = face.linear_order()?;
            terms.push(integrate_certified(
                face.integrand,
                order,
                &settings,
                (&settings).into(),
            )?);
        }
        Ok(Expr::add(terms))
    }

    fn prepare(variables: &[Symbol], factors: &[EulerFactor], shift: BigInt) -> Result<Self> {
        check_cancelled()?;
        if variables.iter().collect::<BTreeSet<_>>().len() != variables.len() {
            return Err(TropicalError::InvalidInput);
        }
        let factors = factors
            .iter()
            .filter(|factor| !factor.power.is_zero() || !factor.slope.is_zero())
            .map(|factor| Factor::new(factor, variables))
            .collect::<Result<Vec<_>>>()?;
        let shift = vec![shift; variables.len()];
        let facets = geometry::analyze(&factors, &shift)?;
        Ok(Self {
            variables: variables.to_vec(),
            factors,
            shift,
            facets,
        })
    }

    // Differentiating a scaled polynomial contributes (hρ − ρ·m) x^m/P.
    // Keeping monomial numerators separate preserves the original normal fan,
    // and strictly decreases the chosen degree without increasing any other.
    fn continue_along(&self, branch: &Branch, ray: usize, pending: &mut Vec<Branch>) -> Result<()> {
        let facet = &self.facets[ray];
        for (j, factor) in self.factors.iter().enumerate() {
            if branch.powers[j].is_zero() && factor.slope.is_zero() {
                continue;
            }
            for (monomial, coefficient) in factor.support.iter().zip(&factor.coefficients) {
                check_cancelled()?;
                let gap = facet.gap(j, monomial);
                if gap.is_zero() {
                    continue;
                }
                let mut next = branch.clone();
                next.scale *= coefficient * gap;
                next.ratio(
                    [branch.powers[j].clone(), factor.slope.clone()],
                    [branch.degrees[ray].clone(), facet.slope.clone()],
                );
                next.powers[j] -= 1;
                for (shift, &power) in next.shift.iter_mut().zip(monomial) {
                    *shift += power;
                }
                for (degree, other) in next.degrees.iter_mut().zip(&self.facets) {
                    *degree -= other.gap(j, monomial);
                }
                pending
                    .try_reserve(1)
                    .map_err(|_| TropicalError::Capacity)?;
                pending.push(next);
            }
        }
        Ok(())
    }

    fn counterterm(
        &self,
        branch: &Branch,
        projection: &Projection,
        face: &Face,
        other: &Face,
        duals: &[Vec<BigInt>],
        weights: &[BigRational],
    ) -> Result<Expr> {
        let mut product = Vec::new();
        let mut logs = Vec::new();
        let sign = if (other.rays.len() - face.rays.len()).is_multiple_of(2) {
            1
        } else {
            -1
        };
        product.push(Expr::from(&projection.volume * BigInt::from(sign)));
        for (i, x) in projection.coordinates.iter().enumerate() {
            if x.as_rational().is_some_and(One::is_one) {
                continue;
            }
            product.push(Expr::pow(x.clone(), &branch.shift[i] - 1)?);
            add_log(&mut logs, x, &projection.correction[i]);
        }
        for (j, factor) in self.factors.iter().enumerate() {
            check_cancelled()?;
            let base = factor.restrict(&other.terms[j], &projection.coordinates)?;
            product.push(Expr::pow(base.clone(), branch.powers[j].clone())?);
            add_log(&mut logs, &base, &factor.slope);
        }
        for &ray in &other.rays {
            if face.rays.contains(&ray) {
                continue;
            }
            self.facets[ray].damp(
                &projection.coordinates,
                &duals[ray],
                &mut product,
                &mut logs,
            )?;
        }
        let log = Expr::add(logs);
        let mut factorial = BigInt::one();
        let mut expansion = Vec::new();
        for (k, weight) in weights.iter().rev().enumerate() {
            check_cancelled()?;
            if k != 0 {
                factorial *= k;
            }
            if !weight.is_zero() {
                expansion.push(Expr::mul([
                    Expr::from(weight / &factorial),
                    if k == 0 {
                        Expr::integer(1)
                    } else {
                        Expr::pow(log.clone(), k)?
                    },
                ]));
            }
        }
        product.push(Expr::add(expansion));
        Ok(Expr::mul(product))
    }
}

impl Facet {
    // (1 + x^w)^(-1 + Trop(ρ)) damps the opposite endpoint.
    fn damp(
        &self,
        coordinates: &[Expr],
        dual: &[BigInt],
        product: &mut Vec<Expr>,
        logs: &mut Vec<Expr>,
    ) -> Result<()> {
        let base = Expr::add([
            Expr::integer(1),
            monomial(coordinates, dual.iter().cloned())?,
        ]);
        product.push(Expr::pow(base.clone(), -1)?);
        add_log(logs, &base, &self.slope);
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct Factor {
    support: Vec<Vec<u32>>,
    coefficients: Vec<BigRational>,
    power: BigInt,
    slope: BigInt,
}

impl Factor {
    fn new(input: &EulerFactor, variables: &[Symbol]) -> Result<Self> {
        let polynomial = &input.polynomial;
        if polynomial.is_zero()
            || !polynomial
                .variables()
                .windows(2)
                .all(|pair| pair[0] < pair[1])
        {
            return Err(TropicalError::InvalidInput);
        }
        let slots = polynomial
            .variables()
            .iter()
            .map(|variable| {
                variables
                    .iter()
                    .position(|v| v == variable)
                    .ok_or(TropicalError::InvalidInput)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut support = Vec::new();
        let mut coefficients = Vec::new();
        for (powers, coefficient) in polynomial.terms() {
            check_cancelled()?;
            if powers.len() != slots.len()
                || !coefficient.numer().is_positive()
                || !coefficient.denom().is_positive()
            {
                return Err(TropicalError::InvalidInput);
            }
            let mut row = vec![0; variables.len()];
            for (&slot, &power) in slots.iter().zip(powers) {
                row[slot] = power;
            }
            support.push(row);
            coefficients.push(coefficient.clone());
        }
        Ok(Self {
            support,
            coefficients,
            power: input.power.clone(),
            slope: input.slope.clone(),
        })
    }

    fn restrict(&self, terms: &[usize], coordinates: &[Expr]) -> Result<Expr> {
        let mut summands = Vec::new();
        for &i in terms {
            check_cancelled()?;
            let powers = self.support[i].iter().copied().map(BigInt::from);
            summands.push(Expr::mul([
                Expr::from(self.coefficients[i].clone()),
                monomial(coordinates, powers)?,
            ]));
        }
        Ok(Expr::add(summands))
    }
}

fn monomial(coordinates: &[Expr], powers: impl Iterator<Item = BigInt>) -> Result<Expr> {
    let mut factors = Vec::new();
    for (x, p) in coordinates.iter().zip(powers) {
        if !p.is_zero() && !x.as_rational().is_some_and(One::is_one) {
            factors.push(Expr::pow(x.clone(), p)?);
        }
    }
    Ok(Expr::mul(factors))
}

fn add_log(logs: &mut Vec<Expr>, base: &Expr, slope: &BigInt) {
    if !slope.is_zero() && !base.as_rational().is_some_and(One::is_one) {
        logs.push(Expr::mul([
            Expr::integer(slope.clone()),
            Expr::apply("Log", [base.clone()]),
        ]));
    }
}

#[derive(Clone)]
struct Branch {
    powers: Vec<BigInt>,
    shift: Vec<BigInt>,
    degrees: Vec<BigInt>,
    scale: BigRational,
    ratios: Vec<([BigInt; 2], [BigInt; 2])>,
    order: BigInt,
}

impl Branch {
    // Strip pure ε factors before taking the quotient of unit series.
    fn ratio(&mut self, mut numerator: [BigInt; 2], mut denominator: [BigInt; 2]) {
        if numerator[0].is_zero() {
            numerator.swap(0, 1);
            self.order -= 1;
        }
        if denominator[0].is_zero() {
            denominator.swap(0, 1);
            self.order += 1;
        }
        if numerator[1].is_zero() && denominator[1].is_zero() {
            self.scale *= BigRational::new(numerator[0].clone(), denominator[0].clone());
        } else {
            self.ratios.push((numerator, denominator));
        }
    }

    fn weights(&self, precision: usize) -> Result<Vec<BigRational>> {
        let series = |coefficients: &[BigRational]| {
            let mut values = Vec::new();
            values
                .try_reserve_exact(precision)
                .map_err(|_| TropicalError::Capacity)?;
            values.extend(coefficients.iter().take(precision).cloned());
            values.resize(precision, BigRational::zero());
            Ok::<_, TropicalError>(TruncatedPowerSeries::new(values))
        };
        let mut result = series(std::slice::from_ref(&self.scale))?;
        for (num, den) in &self.ratios {
            check_cancelled()?;
            let numerator = series(&num.clone().map(BigRational::from_integer))?;
            let denominator = series(&den.clone().map(BigRational::from_integer))?;
            result = result
                .mul(&numerator, &CanonicalRing)?
                .div(&denominator, &CanonicalField::new())?;
        }
        Ok(result.into_coefficients())
    }
}
