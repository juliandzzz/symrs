use std::collections::{BTreeMap, BTreeSet};

use num_rational::BigRational;
use num_traits::{One, Zero};

use super::coordinates::{Coordinates, Exponents, monomial};
use super::jet::LocalChart;
use super::nodal::{Node, certify_nodes, projection_slope};
use super::nullspace::{check_shape, solve};
use super::place::{Divisor, Place};
use crate::curves::CurveError;
use crate::curves::closed_points::ClosedPointLimits;
use crate::factorization::{
    FactorizationError, FactorizationLimits, FactorizationOutcome,
    factor_univariate_polynomial_with_limits,
};
use crate::ideal::groebner::{GroebnerBasis, GroebnerBasisError, GroebnerLimits};
use crate::rational::univariate::UniPolynomial;
use crate::{Polynomial, RationalFunction, Symbol};

/// Bounds the equation and search degrees, jet precision, and constraint matrix size.
#[derive(Clone, Copy, Debug)]
pub struct RiemannRochLimits {
    max_degree: usize,
    max_jet_order: usize,
    max_matrix_entries: usize,
    closed_point: ClosedPointLimits,
    factorization: FactorizationLimits,
    groebner: GroebnerLimits,
}

impl Default for RiemannRochLimits {
    fn default() -> Self {
        Self {
            max_degree: 4_096,
            max_jet_order: 16_384,
            max_matrix_entries: 4_194_304,
            closed_point: ClosedPointLimits::default(),
            factorization: FactorizationLimits::default(),
            groebner: GroebnerLimits::default(),
        }
    }
}

impl RiemannRochLimits {
    /// Removes work budgets, subject to representation and allocation limits.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_degree: usize::MAX,
            max_jet_order: usize::MAX,
            max_matrix_entries: usize::MAX,
            closed_point: ClosedPointLimits::unbounded(),
            factorization: FactorizationLimits::unbounded(),
            groebner: GroebnerLimits::unbounded(),
        }
    }

    /// Configures the polynomial reductions used for valuations.
    #[must_use]
    pub const fn with_groebner_limits(mut self, limits: GroebnerLimits) -> Self {
        self.groebner = limits;
        self
    }

    /// Configures factorization of fibers and tangent cones.
    #[must_use]
    pub const fn with_factorization_limits(mut self, limits: FactorizationLimits) -> Self {
        self.factorization = limits;
        self
    }

    /// Configures the closed-point search for affine nodes.
    #[must_use]
    pub const fn with_closed_point_limits(mut self, limits: ClosedPointLimits) -> Self {
        self.closed_point = limits;
        self
    }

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
    slope: BigRational,
    y_weight: usize,
    limits: RiemannRochLimits,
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
        symrs_core::check_cancelled()?;
        check_axes(x, y)?;
        let original = Coordinates::from_polynomial(equation, x, y, limits.max_degree)?;
        let leading_monomial = original
            .leading_monomial()
            .filter(|powers| *powers != [0, 0])
            .ok_or(CurveError::InvalidInput(
                "plane equation must have positive degree",
            ))?;
        let degree = leading_monomial.iter().sum::<usize>();
        let nodes = certify_nodes(
            &original,
            x,
            y,
            degree,
            limits.max_matrix_entries,
            limits.closed_point,
        )?;
        let slope = projection_slope(&original, degree, &nodes)?;
        let projected = original.shear(&(-&slope));
        let chart_at_infinity = projected.infinity_chart(degree, 1);
        let infinity = infinity_branches(&chart_at_infinity, y, limits.factorization)?;
        let genus = crate::curves::genus::arithmetic_genus(degree as u32)? - nodes.len();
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
        symrs_core::check_cancelled()?;
        check_axes(x, y)?;
        let degree = f
            .degree()
            .filter(|d| *d > 0)
            .ok_or(CurveError::InvalidInput(
                "hyperelliptic polynomial must have positive degree",
            ))?;
        if degree.max(2) > limits.max_degree || i32::try_from(degree).is_err() {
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
        let infinity = infinity_branches(&chart_at_infinity, y, limits.factorization)?;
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
        symrs_core::check_cancelled()?;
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
                symrs_core::check_cancelled()?;
                let numerator = Coordinates::new(monomials.iter().copied().zip(vector));
                self.ratio(&numerator, &denominator)
            })
            .collect()
    }

    fn monomials(&self, degree: usize) -> Result<Vec<Exponents>, CurveError> {
        let mut monomials = Vec::new();
        let [a, b] = self.leading_monomial;
        for weight in 0..=degree {
            symrs_core::check_cancelled()?;
            for j in 0..=weight / self.y_weight {
                let i = weight - self.y_weight * j;
                if i < a || j < b {
                    let width = monomials.len() + 1;
                    check_shape(width, width, self.limits.max_matrix_entries)?;
                    monomials.push([i, j]);
                }
            }
        }
        Ok(monomials)
    }

    fn finite_branches(&self, value: &BigRational) -> Result<Vec<Branch>, CurveError> {
        let factors = factors(
            &self.projected.restrict(value),
            &self.y,
            self.limits.factorization,
        )?;
        let mut branches = Vec::new();
        for (residue, ramification) in factors {
            symrs_core::check_cancelled()?;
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

    fn node_fibers(&self) -> impl Iterator<Item = BigRational> {
        self.nodes
            .iter()
            .map(|node| node.x() + &self.slope * node.y())
    }

    fn infinity_branches(&self) -> &[Branch] {
        &self.infinity
    }

    fn local_chart<'a>(&'a self, place: &'a Place) -> LocalChart<'a> {
        place.with_chart(
            &self.projected,
            &self.chart_at_infinity,
            |equation, center, residue| {
                LocalChart::new(equation, center, residue, &self.slope, self.y_weight)
            },
        )
    }

    fn ramification_at(&self, place: &Place) -> Result<usize, CurveError> {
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

    fn valuation_inputs(
        &self,
        function: &RationalFunction,
    ) -> Result<Option<[Coordinates; 2]>, CurveError> {
        let (numerator, denominator) = (function.numerator(), function.denominator());
        let cap = self.limits.max_degree;
        let n = Coordinates::from_polynomial(numerator, &self.x, &self.y, cap)?;
        let d = Coordinates::from_polynomial(denominator, &self.x, &self.y, cap)?;
        let equation = self.polynomial(&self.projected.shear(&self.slope));
        let basis = GroebnerBasis::compute_with_limits([equation], self.limits.groebner)
            .map_err(valuation_reduction_error)?;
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

    fn ratio(
        &self,
        numerator: &Coordinates,
        denominator: &Coordinates,
    ) -> Result<RationalFunction, CurveError> {
        RationalFunction::new(self.polynomial(numerator), self.polynomial(denominator)).map_err(
            |error| match error {
                crate::rational::rational_function::RationalFunctionError::Polynomial(
                    crate::polynomial::PolynomialError::Cancelled(e),
                ) => e.into(),
                _ => CurveError::Arithmetic("curve rational function"),
            },
        )
    }

    fn node_tangents(&self, node: &Node) -> Result<Vec<(UniPolynomial, usize)>, CurveError> {
        factors(
            &node.tangents(&self.slope),
            &self.y,
            self.limits.factorization,
        )
    }

    fn polynomial(&self, value: &Coordinates) -> Polynomial {
        value.to_polynomial(&self.x, &self.y)
    }

    /// Computes a deterministic Q-basis of `L(D)` as ambient rational
    /// function representatives modulo the defining equation.
    pub fn riemann_roch(&self, divisor: &Divisor) -> Result<Vec<RationalFunction>, CurveError> {
        symrs_core::check_cancelled()?;
        let fibers = self.complete_support(divisor)?;
        let den_degree: i128 = fibers.iter().map(|fiber| fiber.exponent).sum();
        let q = self
            .infinity_branches()
            .iter()
            .map(|branch| {
                let d = i128::from(divisor.coefficient(&branch.place));
                let e = branch.ramification as i128;
                -(-d).div_euclid(e)
            })
            .max()
            .expect("a projective curve meets the infinity line");
        // Pole clearing gives a regular affine numerator. The infinity bound
        // then places it in H⁰(O(den_degree + q)), or its weighted analogue.
        let degree = den_degree + q;
        if degree < 0 {
            return Ok(Vec::new());
        }
        let cap = self.limits.max_degree as i128;
        if degree.max(den_degree) > cap || i32::try_from(degree.max(den_degree)).is_err() {
            return Err(CurveError::LimitExceeded(
                "Riemann–Roch numerator or denominator degree",
            ));
        }
        let degree = degree as usize;
        let monomials = self.monomials(degree)?;
        let mut rows = Vec::new();
        for fiber in &fibers {
            symrs_core::check_cancelled()?;
            for branch in &fiber.branches {
                let order = fiber.exponent * branch.ramification as i128
                    - i128::from(divisor.coefficient(&branch.place));
                self.constrain(&mut rows, &monomials, degree, &branch.place, order)?;
            }
        }
        for branch in self.infinity_branches() {
            let order =
                q * branch.ramification as i128 - i128::from(divisor.coefficient(&branch.place));
            self.constrain(&mut rows, &monomials, degree, &branch.place, order)?;
        }
        let denominator = common_denominator(&fibers, &self.slope);
        solve(monomials.len(), rows, self.limits.max_matrix_entries)?
            .into_iter()
            .map(|vector| {
                symrs_core::check_cancelled()?;
                let numerator = Coordinates::new(monomials.iter().copied().zip(vector));
                self.ratio(&numerator, &denominator)
            })
            .collect()
    }

    fn complete_support(&self, divisor: &Divisor) -> Result<Vec<Fiber>, CurveError> {
        let mut unknown: BTreeSet<_> = divisor.terms().map(|(place, _)| place).collect();
        let mut exponents = BTreeMap::<_, i128>::new();
        for (place, coefficient) in divisor.terms() {
            if let Some(value) = place.projection_value() {
                let exponent = exponents.entry(value.clone()).or_default();
                *exponent = (*exponent).max(i128::from(coefficient));
            }
        }
        for fiber in self.node_fibers().collect::<BTreeSet<_>>() {
            // One extra zero at each node forces the pole-cleared numerator into
            // the conductor, even when the original function has a nodal pole.
            *exponents.entry(fiber).or_default() += 1;
        }
        let mut fibers = Vec::new();
        for (value, exponent) in exponents {
            symrs_core::check_cancelled()?;
            let branches = self.finite_branches(&value)?;
            for branch in &branches {
                unknown.remove(&branch.place);
            }
            fibers.push(Fiber {
                value,
                exponent,
                branches,
            });
        }
        for branch in self.infinity_branches() {
            unknown.remove(&branch.place);
        }
        if !unknown.is_empty() {
            return Err(CurveError::InvalidInput(
                "divisor contains a place not on this curve model",
            ));
        }
        Ok(fibers)
    }

    fn constrain(
        &self,
        rows: &mut Vec<Vec<BigRational>>,
        monomials: &[Exponents],
        degree: usize,
        place: &Place,
        order: i128,
    ) -> Result<(), CurveError> {
        debug_assert!(order >= 0);
        if order == 0 {
            return Ok(());
        }
        if order > self.limits.max_jet_order as i128 {
            return Err(CurveError::LimitExceeded("Riemann–Roch jet order"));
        }
        let order = order as usize;
        let residue_degree = place.degree();
        let height = order
            .checked_mul(residue_degree)
            .and_then(|extra| rows.len().checked_add(extra))
            .ok_or(CurveError::LimitExceeded("Riemann–Roch matrix entries"))?;
        check_shape(monomials.len(), height, self.limits.max_matrix_entries)?;
        let columns = self.local_chart(place).columns(monomials, degree, order)?;
        for n in 0..order {
            symrs_core::check_cancelled()?;
            for k in 0..residue_degree {
                rows.push(
                    columns
                        .iter()
                        .map(|column| column[n].coefficient(k))
                        .collect(),
                );
            }
        }
        Ok(())
    }

    /// Returns the valuation at a closed place, positive for a zero and
    /// negative for a pole. `None` denotes the identically zero function.
    /// If the first nonzero term is beyond the jet limit, returns `LimitExceeded`.
    pub fn valuation(
        &self,
        function: &RationalFunction,
        place: &Place,
    ) -> Result<Option<i64>, CurveError> {
        symrs_core::check_cancelled()?;
        let ramification = self.ramification_at(place)?;
        let Some([numerator, denominator]) = self.valuation_inputs(function)? else {
            return Ok(None);
        };
        let infinity = place.projection_value().is_none();
        let chart = self.local_chart(place);
        let pole_weight = if infinity { ramification as i128 } else { 0 };
        let n = self.polynomial_order(&chart, &numerator, pole_weight)?;
        let d = self.polynomial_order(&chart, &denominator, pole_weight)?;
        i64::try_from(n - d)
            .map(Some)
            .map_err(|_| CurveError::LimitExceeded("curve valuation"))
    }

    fn polynomial_order(
        &self,
        chart: &LocalChart<'_>,
        polynomial: &Coordinates,
        pole_weight: i128,
    ) -> Result<i128, CurveError> {
        let (exponents, coefficients): (Vec<_>, Vec<_>) = polynomial.terms().unzip();
        let degree = if pole_weight == 0 {
            0
        } else {
            exponents
                .iter()
                .map(|[i, j]| {
                    j.checked_mul(self.y_weight)
                        .and_then(|y| y.checked_add(*i))
                        .ok_or(CurveError::LimitExceeded("weighted valuation degree"))
                })
                .try_fold(0usize, |max_degree, d| {
                    d.map(|degree| degree.max(max_degree))
                })?
        };
        let limit = self.limits.max_jet_order;
        let mut order = limit.min(1);
        while order != 0 {
            symrs_core::check_cancelled()?;
            check_shape(exponents.len(), order, self.limits.max_matrix_entries)?;
            let columns = chart.columns(&exponents, degree, order)?;
            let field = columns[0][0].field();
            let scalars: Vec<_> = coefficients
                .iter()
                .map(|&coefficient| field.from_rational(coefficient.clone()))
                .collect();
            for n in 0..order {
                symrs_core::check_cancelled()?;
                let mut value = field.zero();
                for (column, scalar) in columns.iter().zip(&scalars) {
                    value = column[n]
                        .mul(scalar)
                        .and_then(|term| value.add(&term))
                        .map_err(super::jet::jet_error)?;
                }
                if !value.is_zero() {
                    return Ok(n as i128 - degree as i128 * pole_weight);
                }
            }
            if order == limit {
                break;
            }
            order = order.saturating_mul(2).min(limit);
        }
        Err(CurveError::LimitExceeded("curve valuation jet order"))
    }
}

#[derive(Clone, Debug)]
struct Branch {
    place: Place,
    ramification: usize,
}

fn valuation_reduction_error(error: GroebnerBasisError) -> CurveError {
    match error {
        GroebnerBasisError::Cancelled(e) => e.into(),
        GroebnerBasisError::ResourceLimit { .. } => {
            CurveError::LimitExceeded("curve polynomial reduction")
        }
        _ => CurveError::Arithmetic("curve polynomial reduction"),
    }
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

fn infinity_branches(
    chart: &Coordinates,
    y: &Symbol,
    limits: FactorizationLimits,
) -> Result<Vec<Branch>, CurveError> {
    let zero = BigRational::zero();
    let transverse = chart.derivative(0).restrict(&zero);
    factors(&chart.restrict(&zero), y, limits)?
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

fn factors(
    poly: &UniPolynomial,
    y: &Symbol,
    limits: FactorizationLimits,
) -> Result<Vec<(UniPolynomial, usize)>, CurveError> {
    let outcome = factor_univariate_polynomial_with_limits(&poly.to_polynomial(y), limits)
        .map_err(|error| match error {
            FactorizationError::Cancelled(e) => e.into(),
            _ => CurveError::Arithmetic("curve fiber factorization"),
        })?;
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

#[derive(Debug)]
struct Fiber {
    value: BigRational,
    exponent: i128,
    branches: Vec<Branch>,
}

fn common_denominator(fibers: &[Fiber], slope: &BigRational) -> Coordinates {
    let denominator: UniPolynomial = fibers
        .iter()
        .flat_map(|fiber| {
            let factor = UniPolynomial::from_coefficients([-&fiber.value, BigRational::one()]);
            std::iter::repeat_n(factor, fiber.exponent as usize)
        })
        .product();
    Coordinates::new(
        denominator
            .coefficients()
            .iter()
            .cloned()
            .enumerate()
            .map(|(i, coefficient)| ([i, 0], coefficient)),
    )
    .shear(slope)
}
