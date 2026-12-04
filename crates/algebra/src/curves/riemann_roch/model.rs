use num_rational::BigRational;
use num_traits::{One, Zero};

use super::coordinates::{Coordinates, Exponents, monomial};
use super::jet::LocalChart;
use super::nodal::{Node, certify_nodes, projection_slope};
use super::place::{Divisor, Place};
use crate::curves::CurveError;
use crate::factorization::{FactorizationOutcome, factor_univariate_polynomial};
use crate::ideal::groebner::{GroebnerBasis, GroebnerBasisError};
use crate::rational::univariate::UniPolynomial;
use crate::{Polynomial, RationalFunction, Symbol};

/// Bounds the equation and search degrees, jet precision, and constraint matrix size.
#[derive(Clone, Copy, Debug)]
pub struct RiemannRochLimits {
    pub(super) max_degree: usize,
    pub(super) max_jet_order: usize,
    pub(super) max_matrix_entries: usize,
}

impl Default for RiemannRochLimits {
    fn default() -> Self {
        Self {
            max_degree: 32,
            max_jet_order: 128,
            max_matrix_entries: 250_000,
        }
    }
}

impl RiemannRochLimits {
    /// Limits equation and numerator degrees (weighted for hyperelliptic numerators).
    #[must_use]
    pub const fn with_max_degree(mut self, max_degree: usize) -> Self {
        self.max_degree = max_degree;
        self
    }

    /// Limits the number of local series coefficients computed per place.
    #[must_use]
    pub const fn with_max_jet_order(mut self, max_jet_order: usize) -> Self {
        self.max_jet_order = max_jet_order;
        self
    }

    /// Limits entries in dense constraint matrices and nullspace workspace.
    #[must_use]
    pub const fn with_max_matrix_entries(mut self, max_matrix_entries: usize) -> Self {
        self.max_matrix_entries = max_matrix_entries;
        self
    }
}

/// An exact function field model with certified local charts.
#[derive(Clone, Debug)]
pub struct RiemannRochCurve {
    x: Symbol,
    y: Symbol,
    genus: usize,
    canonical_weight: i64,
    leading_monomial: Exponents,
    projected: Coordinates,
    chart_at_infinity: Coordinates,
    infinity: Vec<Branch>,
    nodes: Vec<Node>,
    pub(super) slope: BigRational,
    pub(super) y_weight: usize,
    pub(super) limits: RiemannRochLimits,
}

impl RiemannRochCurve {
    /// Certifies the projective closure of `equation(x,y)=0` as geometrically
    /// integral, with no singularities except ordinary affine nodes over Q.
    pub fn plane(
        equation: &Polynomial,
        x: &Symbol,
        y: &Symbol,
        limits: RiemannRochLimits,
    ) -> Result<Self, CurveError> {
        check_axes(x, y)?;
        let original = Coordinates::from_polynomial(equation, x, y, degree_cap(limits))?;
        let leading_monomial = original
            .leading_monomial()
            .filter(|powers| *powers != [0, 0])
            .ok_or(CurveError::InvalidInput(
                "plane equation must have positive degree",
            ))?;
        let degree = leading_monomial.iter().sum::<usize>();
        let nodes = certify_nodes(&original, x, y, degree, limits.max_matrix_entries)?;
        let slope = projection_slope(&original, degree, &nodes);
        let projected = original.shear(&(-&slope));
        let chart_at_infinity = projected.infinity_chart(degree, 1);
        let infinity = infinity_branches(&chart_at_infinity, y)?;
        let genus = degree.saturating_sub(1) * degree.saturating_sub(2) / 2 - nodes.len();
        Ok(Self {
            x: x.clone(),
            y: y.clone(),
            genus,
            canonical_weight: degree as i64 - 3,
            leading_monomial,
            projected,
            chart_at_infinity,
            infinity,
            nodes,
            slope,
            y_weight: 1,
            limits,
        })
    }

    /// Constructs the smooth completion of `y²=f(x)` for square-free `f`
    /// of positive degree. Both odd and even degrees are supported.
    pub fn hyperelliptic(
        f: &UniPolynomial,
        x: &Symbol,
        y: &Symbol,
        limits: RiemannRochLimits,
    ) -> Result<Self, CurveError> {
        check_axes(x, y)?;
        let degree = f
            .degree()
            .filter(|d| *d > 0)
            .ok_or(CurveError::InvalidInput(
                "hyperelliptic polynomial must have positive degree",
            ))?;
        if degree.max(2) > degree_cap(limits) {
            return Err(CurveError::LimitExceeded("hyperelliptic model degree"));
        }
        if f.gcd(&f.derivative()).degree() != Some(0) {
            return Err(CurveError::InvalidInput(
                "hyperelliptic polynomial must be square-free",
            ));
        }
        let genus = (degree - 1) / 2;
        let y_weight = genus + 1;
        let projected = Coordinates::new(
            f.coefficients()
                .iter()
                .enumerate()
                .map(|(i, coefficient)| ([i, 0], -coefficient))
                .chain([([0, 2], BigRational::one())]),
        );
        let chart_at_infinity = projected.infinity_chart(2 * y_weight, y_weight);
        let infinity = infinity_branches(&chart_at_infinity, y)?;
        Ok(Self {
            x: x.clone(),
            y: y.clone(),
            genus,
            canonical_weight: genus as i64 - 1,
            leading_monomial: [0, 2],
            projected,
            chart_at_infinity,
            infinity,
            nodes: Vec::new(),
            slope: BigRational::zero(),
            y_weight,
            limits,
        })
    }

    /// The genus of the smooth projective curve.
    pub fn genus(&self) -> usize {
        self.genus
    }

    /// The affine projection polynomial `u = x + c y` used to label finite fibers.
    pub fn projection(&self) -> Polynomial {
        self.polynomial(&monomial([1, 0]).shear(&self.slope))
    }

    /// Enumerates every closed place at this rational projection value.
    pub fn finite_places(&self, value: &BigRational) -> Result<Vec<Place>, CurveError> {
        Ok(self
            .finite_branches(value)?
            .into_iter()
            .map(|branch| branch.place)
            .collect())
    }

    /// Locates a smooth rational affine place in the original coordinates.
    /// At a node use [`Self::finite_places`] to distinguish its branches.
    pub fn place_at(&self, x: &BigRational, y: &BigRational) -> Result<Place, CurveError> {
        if self.nodes.iter().any(|node| node.x() == x && node.y() == y) {
            return Err(CurveError::InvalidInput(
                "a node has multiple geometric branches",
            ));
        }
        let value = x + &self.slope * y;
        if !self.projected.restrict(&value).evaluate(y).is_zero() {
            return Err(CurveError::InvalidInput("point is not on the curve"));
        }
        let residue = UniPolynomial::from_coefficients([-y, BigRational::one()]);
        Ok(Place::new(Some(value), &residue))
    }

    /// Enumerates every closed place over the line at infinity.
    pub fn infinity_places(&self) -> impl ExactSizeIterator<Item = &Place> {
        self.infinity.iter().map(|branch| &branch.place)
    }

    /// The divisor of the differential `du / (∂F/∂y at fixed u)`.
    pub fn canonical_divisor(&self) -> Result<Divisor, CurveError> {
        let mut terms: Vec<_> = self
            .infinity
            .iter()
            .map(|branch| {
                (
                    branch.place.clone(),
                    self.canonical_weight * branch.ramification as i64,
                )
            })
            .collect();
        for node in &self.nodes {
            let fiber = node.x() + &self.slope * node.y();
            let factors = self.node_tangents(node)?;
            terms.extend(factors.iter().map(|(tangent, _)| {
                (Place::at_node(fiber.clone(), node.y().clone(), tangent), -1)
            }));
        }
        Divisor::from_terms(terms)
    }

    /// Gives a basis of regular one-forms, returned as coefficients of `du`,
    /// where `u` is [`Self::projection`]. Plane numerators are adjoints.
    pub fn holomorphic_differentials(&self) -> Result<Vec<RationalFunction>, CurveError> {
        if self.canonical_weight < 0 {
            return Ok(Vec::new());
        }
        let monomials = self.monomials(self.canonical_weight as usize)?;
        let rows = self
            .nodes
            .iter()
            .map(|node| {
                monomials
                    .iter()
                    .map(|[i, j]| node.x().pow(*i as i32) * node.y().pow(*j as i32))
                    .collect()
            })
            .collect();
        let denominator = self.projected.derivative(1).shear(&self.slope);
        super::nullspace::solve(monomials.len(), rows, self.limits.max_matrix_entries)?
            .into_iter()
            .map(|vector| {
                let numerator = Coordinates::new(monomials.iter().copied().zip(vector));
                self.ratio(&numerator, &denominator)
            })
            .collect()
    }

    pub(super) fn monomials(&self, degree: usize) -> Result<Vec<Exponents>, CurveError> {
        let mut monomials = Vec::new();
        let [a, b] = self.leading_monomial;
        for weight in 0..=degree {
            for j in 0..=weight / self.y_weight {
                let i = weight - self.y_weight * j;
                if i < a || j < b {
                    if monomials.len() == self.limits.max_matrix_entries {
                        return Err(CurveError::LimitExceeded("Riemann–Roch basis columns"));
                    }
                    monomials.push([i, j]);
                }
            }
        }
        Ok(monomials)
    }

    pub(super) fn finite_branches(&self, value: &BigRational) -> Result<Vec<Branch>, CurveError> {
        let factors = factors(&self.projected.restrict(value), &self.y)?;
        let mut branches = Vec::new();
        for (residue, ramification) in factors {
            if let Some(node) = self.nodes.iter().find(|node| {
                node.x() + &self.slope * node.y() == *value && residue.evaluate(node.y()).is_zero()
            }) {
                for (tangent, _) in self.node_tangents(node)? {
                    branches.push(Branch {
                        place: Place::at_node(value.clone(), node.y().clone(), &tangent),
                        ramification: 1,
                    });
                }
            } else {
                branches.push(Branch {
                    place: Place::new(Some(value.clone()), &residue),
                    ramification,
                });
            }
        }
        Ok(branches)
    }

    pub(super) fn node_fibers(&self) -> impl Iterator<Item = BigRational> {
        self.nodes
            .iter()
            .map(|node| node.x() + &self.slope * node.y())
    }

    pub(super) fn infinity_branches(&self) -> &[Branch] {
        &self.infinity
    }

    pub(super) fn local_chart<'a>(&'a self, place: &'a Place) -> LocalChart<'a> {
        place.with_chart(
            &self.projected,
            &self.chart_at_infinity,
            |equation, center, residue| {
                LocalChart::new(equation, center, residue, &self.slope, self.y_weight)
            },
        )
    }

    pub(super) fn ramification_at(&self, place: &Place) -> Result<usize, CurveError> {
        let finite;
        let branches = if let Some(value) = place.projection_value() {
            finite = self.finite_branches(value)?;
            &finite
        } else {
            &self.infinity
        };
        branches
            .iter()
            .find(|branch| &branch.place == place)
            .map(|branch| branch.ramification)
            .ok_or(CurveError::InvalidInput("place is not on this curve model"))
    }

    pub(super) fn valuation_inputs(
        &self,
        function: &RationalFunction,
    ) -> Result<Option<[Coordinates; 2]>, CurveError> {
        let (numerator, denominator) = (function.numerator(), function.denominator());
        let cap = degree_cap(self.limits);
        let n = Coordinates::from_polynomial(numerator, &self.x, &self.y, cap)?;
        let d = Coordinates::from_polynomial(denominator, &self.x, &self.y, cap)?;
        let equation = self.polynomial(&self.projected.shear(&self.slope));
        let basis = GroebnerBasis::compute([equation]).map_err(valuation_reduction_error)?;
        if basis
            .normal_form(denominator)
            .map_err(valuation_reduction_error)?
            .is_zero()
        {
            return Err(CurveError::InvalidInput(
                "function denominator vanishes identically on the curve",
            ));
        }
        if basis
            .normal_form(numerator)
            .map_err(valuation_reduction_error)?
            .is_zero()
        {
            return Ok(None);
        }
        Ok(Some([n, d]))
    }

    pub(super) fn ratio(
        &self,
        numerator: &Coordinates,
        denominator: &Coordinates,
    ) -> Result<RationalFunction, CurveError> {
        RationalFunction::new(self.polynomial(numerator), self.polynomial(denominator))
            .map_err(|_| CurveError::Arithmetic("curve rational function"))
    }

    fn node_tangents(&self, node: &Node) -> Result<Vec<(UniPolynomial, usize)>, CurveError> {
        factors(&node.tangents(&self.slope), &self.y)
    }

    fn polynomial(&self, value: &Coordinates) -> Polynomial {
        value.to_polynomial(&self.x, &self.y)
    }
}

#[derive(Clone, Debug)]
pub(super) struct Branch {
    pub(super) place: Place,
    pub(super) ramification: usize,
}

fn valuation_reduction_error(error: GroebnerBasisError) -> CurveError {
    match error {
        GroebnerBasisError::ResourceLimit { .. } => {
            CurveError::LimitExceeded("curve polynomial reduction")
        }
        _ => CurveError::Arithmetic("curve polynomial reduction"),
    }
}

pub(super) fn degree_cap(limits: RiemannRochLimits) -> usize {
    limits.max_degree.min(i32::MAX as usize - 1)
}

fn check_axes(x: &Symbol, y: &Symbol) -> Result<(), CurveError> {
    if x == y {
        Err(CurveError::InvalidInput(
            "curve coordinates must be distinct",
        ))
    } else {
        Ok(())
    }
}

fn infinity_branches(chart: &Coordinates, y: &Symbol) -> Result<Vec<Branch>, CurveError> {
    let zero = BigRational::zero();
    let transverse = chart.derivative(0).restrict(&zero);
    factors(&chart.restrict(&zero), y)?
        .into_iter()
        .map(|(residue, ramification)| {
            if ramification > 1 && transverse.gcd(&residue).degree() != Some(0) {
                return Err(CurveError::Unsupported("singular plane model at infinity"));
            }
            Ok(Branch {
                place: Place::new(None, &residue),
                ramification,
            })
        })
        .collect()
}

fn factors(poly: &UniPolynomial, y: &Symbol) -> Result<Vec<(UniPolynomial, usize)>, CurveError> {
    let outcome = factor_univariate_polynomial(&poly.to_polynomial(y))
        .map_err(|_| CurveError::Arithmetic("curve fiber factorization"))?;
    match outcome {
        FactorizationOutcome::Complete(result) => result
            .factors()
            .iter()
            .map(|factor| {
                let residue = UniPolynomial::from_polynomial(factor.polynomial(), y, usize::MAX)
                    .map_err(|_| CurveError::Arithmetic("curve residue polynomial"))?;
                Ok((residue, factor.multiplicity() as usize))
            })
            .collect(),
        FactorizationOutcome::ResourceExhausted(_) => {
            Err(CurveError::LimitExceeded("curve fiber factorization"))
        }
        _ => Err(CurveError::Arithmetic(
            "curve fiber is not a nonzero univariate polynomial",
        )),
    }
}
