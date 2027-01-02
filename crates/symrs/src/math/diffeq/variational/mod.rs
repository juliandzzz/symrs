//! Formal higher-order variational calculus on symmetric jets.

use crate::math::{DifferentiationError, PredicateDecision};
use crate::transform::{TransformCandidate, check_transform_candidate};
use crate::{
    Assumptions, DomainCondition, Expr, Predicate, Symbol, SymbolicExprMatrix, differentiate,
    free_symbols, simplify_full,
};
pub use endpoint::EndpointTerms;
pub(super) use jet::Coordinate;
pub use jet::JetSpace;
use num_traits::Zero;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use thiserror::Error;

mod endpoint;
mod jet;

/// Failure in a formal variational calculation or certificate.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum VariationalError {
    #[error("a jet layout requires at least one independent axis and one field")]
    EmptyJetLayout,
    #[error("duplicate or reserved symbol in the jet layout: {0}")]
    InvalidLayoutSymbol(Symbol),
    #[error("unknown dependent field: {0}")]
    UnknownField(Symbol),
    #[error("not a variable or a declared constant parameter of this jet space: {0}")]
    UnknownVariable(Symbol),
    #[error("{role} has dimension {actual}; expected {expected}")]
    Dimension {
        role: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("jet order exceeds usize")]
    OrderOverflow,
    #[error("jet {symbol} has order {order}; maximum order here is {maximum}")]
    JetOrder {
        symbol: Symbol,
        order: usize,
        maximum: usize,
    },
    #[error("endpoint calculus requires exactly one independent axis")]
    NotTemporal,
    #[error("cannot allocate natural endpoint coefficients for the declared jet order")]
    EndpointCapacity,
    #[error("isoperimetric multiplier must be a distinct, unused, declared parameter: {0}")]
    InvalidMultiplier(Symbol),
    #[error("could not certify the Noether {identity} identity; residual: {residual}")]
    UncertifiedNoether {
        identity: NoetherIdentity,
        residual: Expr,
        source: Box<crate::transform::TransformError>,
    },
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    #[error(transparent)]
    Expression(#[from] crate::ExprError),
    #[error(transparent)]
    Matrix(#[from] crate::math::SymbolicMatrixError),
}

/// A Lagrangian density of declared finite jet order on a validated jet space.
///
/// The declared order may exceed the density's actual order, in which case
/// absent highest derivatives are treated as degenerate, not inferred.
#[derive(Clone, Debug)]
pub struct VariationalProblem<'a> {
    jet: &'a JetSpace,
    density: Expr,
    order: usize,
}

impl<'a> VariationalProblem<'a> {
    /// Declares the density and its highest allowed formal jet order.
    ///
    /// # Errors
    /// Rejects undeclared variables or jets above the declared order.
    pub fn new(jet: &'a JetSpace, order: usize, density: Expr) -> Result<Self, VariationalError> {
        jet.validate(&density, Some(order))?;
        Ok(Self {
            jet,
            density,
            order,
        })
    }

    /// Returns the Lagrangian density.
    pub fn density(&self) -> &Expr {
        &self.density
    }

    /// Returns one residual `E_a(L) = sum_α (-D)^α ∂L/∂q^a_α` per field.
    /// Mixed partials are represented once, without multinomial factors.
    ///
    /// # Errors
    /// Propagates symbolic differentiation errors or an overflowing jet order.
    pub fn euler_lagrange(&self) -> Result<Vec<Expr>, VariationalError> {
        let mut terms = vec![vec![guarded_zero(&self.density)]; self.jet.field_count()];
        for partial in self.partials(&self.density)? {
            let derivative = self
                .jet
                .apply_derivative(&partial.value, &partial.coordinate.orders)?;
            let signed = if partial.coordinate.order % 2 == 0 {
                derivative
            } else {
                neg(derivative)
            };
            terms[partial.coordinate.field].push(signed);
        }
        Ok(terms.into_iter().map(sum).collect())
    }

    /// Adds `Σ λ_i g_i` for fixed integral constraints `∫g_i = c_i`.
    ///
    /// The pairs are `(multiplier, constraint density)`. The targets remain
    /// separate integral equations; `-Σ λ_i c_i` is an action constant, not
    /// a term to insert into the augmented density.
    ///
    /// # Errors
    /// Each constraint must fit this jet order. Multipliers must be distinct
    /// declared parameters absent from the objective and all constraint densities.
    pub fn isoperimetric_augmentation(
        &self,
        constraints: &[(Symbol, Expr)],
    ) -> Result<Self, VariationalError> {
        let mut multipliers = BTreeSet::new();
        let mut used = free_symbols(&self.density);
        for (_, density) in constraints {
            self.jet.validate(density, Some(self.order))?;
            used.extend(free_symbols(density));
        }
        for (multiplier, _) in constraints {
            if !self.jet.is_parameter(multiplier)
                || used.contains(multiplier)
                || !multipliers.insert(multiplier)
            {
                return Err(VariationalError::InvalidMultiplier(multiplier.clone()));
            }
        }
        let terms = constraints.iter().map(|(multiplier, density)| {
            Expr::mul([Expr::symbol(multiplier.name()), density.clone()])
        });
        Ok(Self {
            density: sum(std::iter::once(self.density.clone()).chain(terms)),
            ..*self
        })
    }

    fn validate_components(
        &self,
        components: &[Expr],
        count: usize,
        role: &'static str,
        maximum: Option<usize>,
    ) -> Result<(), VariationalError> {
        check_size(components.len(), count, role)?;
        for component in components {
            self.jet.validate(component, maximum)?;
        }
        Ok(())
    }

    fn prolonged(
        &self,
        partials: &[JetPartial],
        direction: &[Expr],
    ) -> Result<Vec<Expr>, VariationalError> {
        partials
            .iter()
            .map(|partial| {
                let coordinate = &partial.coordinate;
                self.jet
                    .apply_derivative(&direction[coordinate.field], &coordinate.orders)
            })
            .collect()
    }

    fn partials(&self, expression: &Expr) -> Result<Vec<JetPartial>, VariationalError> {
        let mut partials = Vec::new();
        for symbol in free_symbols(expression) {
            if let Some(coordinate) = self.jet.resolve(&symbol)? {
                partials.push(JetPartial {
                    coordinate,
                    value: differentiate(expression, &symbol)?,
                    symbol,
                });
            }
        }
        Ok(partials)
    }

    /// Constructs a current for a candidate divergence symmetry.
    ///
    /// `base` supplies the point infinitesimals `ξ`, and `vertical` supplies
    /// the infinitesimals `η` (which may depend on jets). `boundary` supplies
    /// `B` with `pr v(L) + L Div ξ = Div B`; `None` means `B = 0`.
    /// The returned current has divergence `-Σ Q_a E_a(L)`, and is therefore
    /// conserved on Euler–Lagrange solutions. A particular representative is
    /// chosen by integrating by parts in independent-axis order.
    ///
    /// # Errors
    /// Rejects invalid generator or boundary components. If either identity
    /// is not proved by exact simplification and bounded rational checking,
    /// returns its residual and the checker's typed reason, not a current.
    pub fn noether_current(
        &self,
        base: &[Expr],
        vertical: &[Expr],
        boundary: Option<&[Expr]>,
    ) -> Result<NoetherCurrent, VariationalError> {
        let axes = self.jet.dimension();
        self.validate_components(base, axes, "Noether base generator", Some(0))?;
        self.validate_components(
            vertical,
            self.jet.field_count(),
            "Noether vertical generator",
            None,
        )?;
        if let Some(boundary) = boundary {
            self.validate_components(boundary, axes, "Noether divergence boundary", None)?;
        }

        let characteristic = self.characteristic(base, vertical);
        let translated: Vec<_> = base
            .iter()
            .enumerate()
            .map(|(i, component)| {
                let term = Expr::mul([component.clone(), self.density.clone()]);
                boundary.map_or_else(
                    || term.clone(),
                    |values| sum([term.clone(), neg(values[i].clone())]),
                )
            })
            .collect();
        let partials = self.partials(&self.density)?;
        let prolonged = self.prolonged(&partials, &characteristic)?;
        let variation = partials
            .iter()
            .zip(prolonged)
            .map(|(partial, value)| Expr::mul([partial.value.clone(), value]));
        let perturbations = characteristic
            .iter()
            .flat_map(|q| q.domain_conditions().iter().cloned());
        let translated_divergence = self.divergence(&translated)?.with_conditions(perturbations);
        let infinitesimal = certify_zero(
            sum(std::iter::once(translated_divergence).chain(variation)),
            NoetherIdentity::Infinitesimal,
        )?;

        let components = self.boundary_current(translated, partials, &characteristic)?;
        let euler = self.euler_lagrange()?;
        let interior = characteristic
            .iter()
            .zip(euler)
            .map(|(q, e)| Expr::mul([q.clone(), e]));
        let off_shell = certify_zero(
            sum(std::iter::once(self.divergence(&components)?).chain(interior)),
            NoetherIdentity::OffShell,
        )?;
        let joined = off_shell.with_conditions(infinitesimal.domain_conditions().iter().cloned());
        Ok(NoetherCurrent {
            components,
            characteristic,
            conditions: joined.domain_conditions().to_vec(),
        })
    }

    fn characteristic(&self, base: &[Expr], vertical: &[Expr]) -> Vec<Expr> {
        let mut orders = vec![0; base.len()];
        vertical
            .iter()
            .enumerate()
            .map(|(field, eta)| {
                let translations = base.iter().enumerate().map(|(axis, xi)| {
                    orders[axis] = 1;
                    let coordinate = self.jet.coordinate_at(field, &orders, 1);
                    orders[axis] = 0;
                    neg(Expr::mul([xi.clone(), coordinate]))
                });
                sum(std::iter::once(eta.clone()).chain(translations))
            })
            .collect()
    }

    fn divergence(&self, components: &[Expr]) -> Result<Expr, VariationalError> {
        let terms = components
            .iter()
            .enumerate()
            .map(|(axis, component)| self.jet.total_axis(component, axis))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(sum(terms))
    }

    fn boundary_current(
        &self,
        translated: Vec<Expr>,
        partials: Vec<JetPartial>,
        characteristic: &[Expr],
    ) -> Result<Vec<Expr>, VariationalError> {
        let mut components: Vec<_> = translated.into_iter().map(|value| vec![value]).collect();
        for partial in partials {
            let mut remaining = partial.coordinate.orders;
            let q = &characteristic[partial.coordinate.field];
            let mut coefficient = partial.value;
            for (axis, component) in components.iter_mut().enumerate() {
                for _ in 0..remaining[axis] {
                    remaining[axis] -= 1;
                    component.push(Expr::mul([
                        coefficient.clone(),
                        self.jet.apply_derivative(q, &remaining)?,
                    ]));
                    coefficient = neg(self.jet.total_axis(&coefficient, axis)?);
                }
            }
        }
        Ok(components.into_iter().map(sum).collect())
    }

    /// Returns the bilinear density `δ²L[left, right]` with both directions
    /// held fixed during the variation. Use the same direction twice for
    /// the quadratic second variation (without a factor of `1/2`).
    ///
    /// Components are ordered by field and are prolonged by total derivatives.
    /// Additional formal test fields can be declared in the jet space; use
    /// zero components for fields that are not being perturbed.
    ///
    /// # Errors
    /// Rejects malformed direction vectors and propagates differentiation failures.
    pub fn second_variation(
        &self,
        left: &[Expr],
        right: &[Expr],
    ) -> Result<Expr, VariationalError> {
        self.validate_components(left, self.jet.field_count(), "left variation", None)?;
        self.validate_components(right, self.jet.field_count(), "right variation", None)?;
        let partials = self.partials(&self.density)?;
        let left_jets = self.prolonged(&partials, left)?;
        let right_jets = self.prolonged(&partials, right)?;
        let mut terms = vec![variation_zero(&self.density, left.iter().chain(right))];
        for (outer, left_jet) in partials.iter().zip(left_jets) {
            for (inner, right_jet) in partials.iter().zip(&right_jets) {
                let Some(hessian) = hessian_entry(outer, &inner.symbol)? else {
                    continue;
                };
                terms.push(Expr::mul([hessian, left_jet.clone(), right_jet.clone()]));
            }
        }
        Ok(sum(terms))
    }

    /// Linearizes the Euler–Lagrange residuals in the given direction.
    /// Along a stationary background, setting the returned expressions to
    /// zero gives the Jacobi equations, with the same sign as the residuals.
    ///
    /// # Errors
    /// Rejects malformed directions and propagates symbolic differentiation errors.
    pub fn jacobi(&self, direction: &[Expr]) -> Result<Vec<Expr>, VariationalError> {
        self.validate_components(direction, self.jet.field_count(), "Jacobi variation", None)?;
        self.euler_lagrange()?
            .iter()
            .map(|residual| {
                let partials = self.partials(residual)?;
                let derivatives = self.prolonged(&partials, direction)?;
                let terms = partials
                    .into_iter()
                    .zip(derivatives)
                    .map(|(partial, value)| Expr::mul([partial.value, value]));
                Ok(sum(
                    std::iter::once(variation_zero(residual, direction)).chain(terms)
                ))
            })
            .collect()
    }

    /// Returns the principal Legendre form evaluated on a spatial covector.
    /// Entry `(a,b)` is `Σ_{|α|=|β|=r} L_{qᵃ_α qᵇ_β} ξ^α ξ^β`.
    ///
    /// In one independent dimension pass `[1]` for the ordinary highest-jet
    /// Hessian. In multiple dimensions, positive semidefiniteness for all
    /// real covectors is the pointwise Legendre–Hadamard test; this method
    /// constructs the matrix and does not decide positivity.
    ///
    /// # Errors
    /// Rejects malformed covectors and propagates differentiation, expression,
    /// and symbolic matrix errors.
    pub fn legendre_matrix(
        &self,
        covector: &[Expr],
    ) -> Result<SymbolicExprMatrix, VariationalError> {
        self.validate_components(covector, self.jet.dimension(), "Legendre covector", None)?;
        let mut principal = Vec::new();
        for partial in self.partials(&self.density)? {
            if partial.coordinate.order == self.order {
                let weight = monomial(covector, &partial.coordinate.orders)?;
                principal.push((partial, weight));
            }
        }
        let mut cells = BTreeMap::from([((0, 0), vec![variation_zero(&self.density, covector)])]);
        for (outer, left) in &principal {
            for (inner, right) in &principal {
                let Some(hessian) = hessian_entry(outer, &inner.symbol)? else {
                    continue;
                };
                cells
                    .entry((outer.coordinate.field, inner.coordinate.field))
                    .or_default()
                    .push(Expr::mul([hessian, left.clone(), right.clone()]));
            }
        }
        let entries = cells
            .into_iter()
            .map(|((row, col), terms)| (row, col, sum(terms)));
        let fields = self.jet.field_count();
        Ok(SymbolicExprMatrix::from_triplets(fields, fields, entries)?)
    }

    /// Decides whether the principal form is nonnegative for the supplied
    /// real covector and field polarization, at jets satisfying `assumptions`.
    /// Neither the covector nor the polarization is universally quantified.
    /// If signs or definedness are unresolved, returns [`PredicateDecision::Unknown`].
    ///
    /// # Errors
    /// Rejects malformed components and propagates Legendre matrix construction errors.
    pub fn legendre_nonnegativity(
        &self,
        covector: &[Expr],
        polarization: &[Expr],
        assumptions: &Assumptions,
    ) -> Result<PredicateDecision, VariationalError> {
        self.validate_components(
            polarization,
            self.jet.field_count(),
            "Legendre polarization",
            None,
        )?;
        let matrix = self.legendre_matrix(covector)?;
        let form = sum(matrix.iter_stored().map(|(row, col, entry)| {
            Expr::mul([
                polarization[row].clone(),
                entry.clone(),
                polarization[col].clone(),
            ])
        }))
        .with_conditions(matrix.domain_conditions().iter().cloned())
        .with_conditions(
            polarization
                .iter()
                .flat_map(|value| value.domain_conditions().iter().cloned()),
        );
        Ok(assumptions.decide(&Predicate::nonnegative(form)))
    }
}

struct JetPartial {
    coordinate: Coordinate,
    symbol: Symbol,
    value: Expr,
}

fn check_size(actual: usize, expected: usize, role: &'static str) -> Result<(), VariationalError> {
    if actual != expected {
        return Err(VariationalError::Dimension {
            role,
            expected,
            actual,
        });
    }
    Ok(())
}

fn guarded_zero(expression: &Expr) -> Expr {
    Expr::integer(0).with_conditions(expression.domain_conditions().iter().cloned())
}

fn is_zero(expression: &Expr) -> bool {
    expression.as_rational().is_some_and(Zero::is_zero)
}

fn neg(expression: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), expression])
}

fn sum(terms: impl IntoIterator<Item = Expr>) -> Expr {
    simplify_full(&Expr::add(terms), None)
}

/// The two independent checks required to produce a Noether current.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NoetherIdentity {
    /// The prolonged infinitesimal variation of the density is a divergence.
    Infinitesimal,
    /// The divergence of the constructed current equals `-Σ Q_a E_a(L)`.
    OffShell,
}

impl fmt::Display for NoetherIdentity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Infinitesimal => "infinitesimal",
            Self::OffShell => "off-shell",
        })
    }
}

/// A current certified on unrestricted formal jets, on the indicated domain.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NoetherCurrent {
    components: Vec<Expr>,
    characteristic: Vec<Expr>,
    conditions: Vec<DomainCondition>,
}

impl NoetherCurrent {
    /// Components, in independent-axis order, with `D_i J^i = -Σ Q_a E_a(L)`.
    pub fn components(&self) -> &[Expr] {
        &self.components
    }

    /// Returns `Q_a = η_a - Σ_i ξ^i D_i q_a` in field order.
    pub fn characteristic(&self) -> &[Expr] {
        &self.characteristic
    }

    /// Returns the joint assumptions retained by the two exact checks.
    pub fn domain_conditions(&self) -> &[DomainCondition] {
        &self.conditions
    }
}

fn certify_zero(residual: Expr, identity: NoetherIdentity) -> Result<Expr, VariationalError> {
    if is_zero(&residual) {
        return Ok(residual);
    }
    let conditions = residual.domain_conditions();
    let zero = Expr::integer(0).with_conditions(conditions.iter().cloned());
    let candidate =
        TransformCandidate::new(residual.clone(), zero.clone(), conditions.iter().cloned());
    check_transform_candidate(&candidate).map_err(|source| {
        VariationalError::UncertifiedNoether {
            identity,
            residual,
            source: Box::new(source),
        }
    })?;
    Ok(zero)
}

fn hessian_entry(outer: &JetPartial, inner: &Symbol) -> Result<Option<Expr>, VariationalError> {
    if !outer.value.contains_symbol(inner) {
        return Ok(None);
    }
    Ok(Some(differentiate(&outer.value, inner)?))
}

fn variation_zero<'a>(source: &Expr, direction: impl IntoIterator<Item = &'a Expr>) -> Expr {
    guarded_zero(source).with_conditions(
        direction
            .into_iter()
            .flat_map(|value| value.domain_conditions().iter().cloned()),
    )
}

fn monomial(covector: &[Expr], orders: &[usize]) -> Result<Expr, VariationalError> {
    let factors = covector
        .iter()
        .zip(orders)
        .filter(|(_, exponent)| **exponent != 0)
        .map(|(value, &exponent)| Expr::pow(value.clone(), exponent))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Expr::mul(factors))
}

#[cfg(test)]
mod tests {
    use crate::{DomainCondition, Expr, Symbol, differentiate, sin};

    use super::{JetSpace, NoetherIdentity, VariationalError, VariationalProblem, neg, sum};

    #[test]
    fn temporal_euler_lagrange_couples_fields_through_fourth_jets() {
        let jet = space(&["t"], &["u", "v"], &[]);
        let [u, ut, uttt, utttt] = [0, 1, 3, 4].map(|n| q(&jet, "u", &[n]));
        let [vt, vtt, vtttt] = [1, 2, 4].map(|n| q(&jet, "v", &[n]));
        let density = Expr::add([
            Expr::mul([uttt, vt]),
            half_square(vtt),
            Expr::mul([Expr::symbol("t"), ut]),
            square(u.clone()),
        ]);
        let problem = VariationalProblem::new(&jet, 3, density).unwrap();
        assert_eq!(
            problem.euler_lagrange().unwrap(),
            [
                Expr::add([
                    Expr::mul([Expr::integer(2), u]),
                    Expr::integer(-1),
                    neg(vtttt.clone())
                ]),
                Expr::add([neg(utttt), vtttt]),
            ]
        );
    }

    #[test]
    fn symmetric_spatial_jets_are_counted_once_in_three_dimensions() {
        let jet = space(&["x", "y", "z"], &["u", "v"], &["a"]);
        let uxy = q(&jet, "u", &[1, 1, 0]);
        let vz = q(&jet, "v", &[0, 0, 1]);
        let uxxz = q(&jet, "u", &[2, 0, 1]);
        let density = Expr::add([Expr::mul([uxy, vz]), half_square(uxxz)]);
        let problem = VariationalProblem::new(&jet, 3, density).unwrap();
        assert_eq!(
            problem.euler_lagrange().unwrap(),
            [
                Expr::add([q(&jet, "v", &[1, 1, 1]), neg(q(&jet, "u", &[4, 0, 2]))]),
                neg(q(&jet, "u", &[1, 1, 1])),
            ]
        );
        let uy = q(&jet, "u", &[0, 1, 0]);
        let total = jet.total_derivative(&uy, &[2, 0, 1]).unwrap();
        let z_first = jet.total_derivative(&uy, &[0, 0, 1]).unwrap();
        assert_eq!(total, q(&jet, "u", &[2, 1, 1]));
        assert_eq!(total, jet.total_derivative(&z_first, &[2, 0, 0]).unwrap());
        assert_eq!(
            jet.total_derivative(&Expr::symbol("a"), &[1, 0, 0])
                .unwrap(),
            Expr::integer(0)
        );
        assert!(matches!(
            problem.endpoint_terms(),
            Err(VariationalError::NotTemporal)
        ));
    }

    #[test]
    fn natural_and_moving_endpoint_terms_are_actual_endpoint_covectors() {
        let jet = space(&["t"], &["u", "v"], &[]);
        let [ut, utt] = [1, 2].map(|n| q(&jet, "u", &[n]));
        let [vt, vtt, vttt] = [1, 2, 3].map(|n| q(&jet, "v", &[n]));
        let density = Expr::add([
            Expr::mul([utt.clone(), vt.clone()]),
            half_square(vtt.clone()),
            half_square(ut.clone()),
        ]);
        let problem = VariationalProblem::new(&jet, 2, density.clone()).unwrap();
        let endpoint = problem.endpoint_terms().unwrap();
        let pu = Expr::add([ut.clone(), neg(vtt.clone())]);
        let pv = Expr::add([utt.clone(), neg(vttt)]);
        assert_eq!(
            endpoint.momenta(),
            &[vec![pu.clone(), vt.clone()], vec![pv, vtt.clone()]]
        );
        let fixed_time = endpoint
            .transversality(
                &Expr::integer(0),
                &[
                    vec![Expr::integer(1), Expr::integer(0)],
                    vec![Expr::integer(0), Expr::integer(0)],
                ],
            )
            .unwrap();
        assert_eq!(fixed_time, pu);
        let fixed_jets = endpoint
            .transversality(
                &Expr::integer(1),
                &[vec![Expr::integer(0); 2], vec![Expr::integer(0); 2]],
            )
            .unwrap();
        assert_eq!(&fixed_jets, endpoint.time_coefficient());
        let along_curve = endpoint
            .transversality(&Expr::integer(1), &[vec![ut, utt], vec![vt, vtt]])
            .unwrap();
        assert_eq!(along_curve, density);
    }

    #[test]
    fn zero_order_density_has_no_endpoint_momenta_and_declared_order_controls_legendre() {
        let jet = space(&["t"], &["q"], &[]);
        let field = q(&jet, "q", &[0]);
        let density = half_square(field.clone());
        let problem = VariationalProblem::new(&jet, 0, density.clone()).unwrap();
        assert_eq!(problem.euler_lagrange().unwrap(), [field]);
        let endpoint = problem.endpoint_terms().unwrap();
        assert!(endpoint.momenta()[0].is_empty());
        assert_eq!(endpoint.time_coefficient(), &density);
        assert_eq!(
            problem.legendre_matrix(&[Expr::integer(1)]).unwrap()[(0, 0)],
            Expr::integer(1)
        );
        let degenerate = VariationalProblem::new(&jet, 1, density).unwrap();
        assert_eq!(
            degenerate.legendre_matrix(&[Expr::integer(1)]).unwrap()[(0, 0)],
            Expr::integer(0)
        );
    }

    #[test]
    fn isoperimetric_augmentation_keeps_multipliers_constant() {
        let jet = space(&["t"], &["q"], &["lambda", "mu"]);
        let field = q(&jet, "q", &[0]);
        let problem = VariationalProblem::new(&jet, 1, half_square(q(&jet, "q", &[1]))).unwrap();
        let lambda = Symbol::new("lambda");
        let mu = Symbol::new("mu");
        let augmented = problem
            .isoperimetric_augmentation(&[
                (lambda.clone(), field.clone()),
                (mu, half_square(field.clone())),
            ])
            .unwrap();
        assert_eq!(
            augmented.euler_lagrange().unwrap(),
            [Expr::add([
                neg(q(&jet, "q", &[2])),
                Expr::symbol("lambda"),
                Expr::mul([Expr::symbol("mu"), field.clone()])
            ])]
        );
        assert!(matches!(
            problem.isoperimetric_augmentation(&[
                (lambda.clone(), field.clone()),
                (lambda.clone(), field)
            ]),
            Err(VariationalError::InvalidMultiplier(_))
        ));
        assert!(matches!(
            problem.isoperimetric_augmentation(&[(lambda, Expr::symbol("lambda"))]),
            Err(VariationalError::InvalidMultiplier(_))
        ));
    }

    #[test]
    fn noether_certifies_higher_order_time_translation() {
        let jet = space(&["t"], &["q"], &[]);
        let [q1, q2, q3, q4] = [1, 2, 3, 4].map(|order| q(&jet, "q", &[order]));
        let density = Expr::add([half_square(q2.clone()), half_square(q1.clone())]);
        let problem = VariationalProblem::new(&jet, 2, density).unwrap();
        let current = problem
            .noether_current(&[Expr::integer(1)], &[Expr::integer(0)], None)
            .unwrap();
        assert_eq!(current.characteristic(), &[neg(q1.clone())]);
        assert_eq!(
            current.components(),
            &[Expr::add([
                Expr::mul([q1.clone(), q3]),
                neg(half_square(q1.clone())),
                neg(half_square(q2.clone()))
            ])]
        );
        let derivative = jet
            .total_derivative(&current.components()[0], &[1])
            .unwrap();
        let expected = Expr::add([Expr::mul([q1.clone(), q4]), neg(Expr::mul([q1, q2]))]);
        assert_eq!(crate::transformer::expand(&derivative).unwrap(), expected);
    }

    #[test]
    fn noether_certifies_mixed_jets_off_shell_in_both_axes() {
        let jet = space(&["x", "y"], &["u"], &[]);
        let ux = q(&jet, "u", &[1, 0]);
        let uxy = q(&jet, "u", &[1, 1]);
        let uxxy = q(&jet, "u", &[2, 1]);
        let uxxyy = q(&jet, "u", &[2, 2]);
        let problem = VariationalProblem::new(&jet, 2, half_square(uxy.clone())).unwrap();
        let current = problem
            .noether_current(
                &[Expr::integer(1), Expr::integer(0)],
                &[Expr::integer(0)],
                None,
            )
            .unwrap();
        assert_eq!(
            current.components(),
            &[neg(half_square(uxy)), Expr::mul([ux.clone(), uxxy])]
        );
        assert_eq!(
            sum([
                jet.total_derivative(&current.components()[0], &[1, 0])
                    .unwrap(),
                jet.total_derivative(&current.components()[1], &[0, 1])
                    .unwrap(),
            ]),
            Expr::mul([ux, uxxyy])
        );
    }

    #[test]
    fn noether_requires_the_supplied_divergence_and_preserves_partial_domains() {
        let jet = space(&["t"], &["q"], &["m"]);
        let q0 = q(&jet, "q", &[0]);
        let q1 = q(&jet, "q", &[1]);
        let m = Expr::symbol("m");
        let inverse = Expr::pow(m.clone(), -1).unwrap();
        let density = Expr::mul([half_square(q1.clone()), inverse.clone()]);
        let problem = VariationalProblem::new(&jet, 1, density).unwrap();
        let vertical = [Expr::symbol("t")];
        let base = [Expr::integer(0)];
        assert!(matches!(
            problem.noether_current(&base, &vertical, None),
            Err(VariationalError::UncertifiedNoether {
                identity: NoetherIdentity::Infinitesimal,
                ..
            })
        ));
        let boundary = [Expr::mul([q0.clone(), inverse.clone()])];
        let current = problem
            .noether_current(&base, &vertical, Some(&boundary))
            .unwrap();
        assert!(
            current
                .domain_conditions()
                .contains(&DomainCondition::NonZero(m))
        );
        assert_eq!(
            current.components(),
            &[Expr::add([
                Expr::mul([vertical[0].clone(), q1, inverse]),
                neg(boundary[0].clone())
            ])]
        );
    }

    #[test]
    fn noether_handles_direct_elementary_cancellation() {
        let jet = space(&["t"], &["q"], &[]);
        let density = sin(q(&jet, "q", &[0]));
        let problem = VariationalProblem::new(&jet, 0, density.clone()).unwrap();
        let current = problem
            .noether_current(&[Expr::integer(1)], &[Expr::integer(0)], None)
            .unwrap();
        assert_eq!(current.components(), &[density]);
    }

    #[test]
    fn bilinear_second_variation_and_jacobi_include_variable_coefficients() {
        let jet = space(&["t"], &["u", "v", "eta", "zeta"], &[]);
        let eta = |n| q(&jet, "eta", &[n]);
        let zeta = |n| q(&jet, "zeta", &[n]);
        let zero = Expr::integer(0);
        let t = Expr::symbol("t");
        let density = Expr::add([
            Expr::mul([t.clone(), half_square(q(&jet, "u", &[2]))]),
            Expr::mul([q(&jet, "u", &[1]), q(&jet, "v", &[1])]),
            half_square(q(&jet, "u", &[0])),
        ]);
        let problem = VariationalProblem::new(&jet, 2, density).unwrap();
        let left = [eta(0), zero.clone(), zero.clone(), zero.clone()];
        let right = [zero.clone(), zeta(0), zero.clone(), zero.clone()];
        let cross = Expr::mul([eta(1), zeta(1)]);
        assert_eq!(problem.second_variation(&left, &right).unwrap(), cross);
        assert_eq!(problem.second_variation(&right, &left).unwrap(), cross);
        assert_eq!(
            problem.second_variation(&left, &left).unwrap(),
            Expr::add([square(eta(0)), Expr::mul([t.clone(), square(eta(2))])])
        );
        let both = [eta(0), zeta(0), zero.clone(), zero.clone()];
        assert_eq!(
            problem.jacobi(&both).unwrap(),
            [
                Expr::add([
                    eta(0),
                    neg(zeta(2)),
                    Expr::mul([t, eta(4)]),
                    Expr::mul([Expr::integer(2), eta(3)])
                ]),
                neg(eta(2)),
                zero.clone(),
                zero,
            ]
        );
    }

    #[test]
    fn spatial_legendre_matrix_retains_mixed_field_and_covector_factors() {
        let jet = space(&["x", "y"], &["u", "v"], &["a", "b"]);
        let density = Expr::add([
            Expr::mul([q(&jet, "u", &[1, 1]), q(&jet, "v", &[1, 1])]),
            square(q(&jet, "u", &[2, 0])),
        ]);
        let problem = VariationalProblem::new(&jet, 2, density).unwrap();
        let [a, b] = [Expr::symbol("a"), Expr::symbol("b")];
        let matrix = problem.legendre_matrix(&[a.clone(), b.clone()]).unwrap();
        assert_eq!(matrix.shape(), (2, 2));
        assert_eq!(
            matrix[(0, 0)],
            Expr::mul([Expr::integer(2), Expr::pow(a.clone(), 4).unwrap()])
        );
        assert_eq!(
            crate::Polynomial::from_expr(&matrix[(0, 1)]).unwrap(),
            crate::Polynomial::from_expr(&Expr::mul([square(a), square(b)])).unwrap()
        );
        assert_eq!(matrix[(0, 1)], matrix[(1, 0)]);
        assert_eq!(matrix[(1, 1)], Expr::integer(0));
    }

    #[test]
    fn legendre_nonnegativity_gives_pointwise_three_valued_decisions() {
        use crate::math::PredicateDecision;
        use crate::{Assumptions, Predicate};
        let jet = space(&["t"], &["q"], &["k"]);
        let k = Expr::symbol("k");
        let density = Expr::mul([k.clone(), half_square(q(&jet, "q", &[1]))]);
        let problem = VariationalProblem::new(&jet, 1, density).unwrap();
        let one = [Expr::integer(1)];
        let decide =
            |facts: &Assumptions| problem.legendre_nonnegativity(&one, &one, facts).unwrap();
        let mut positive = Assumptions::new();
        assert_eq!(decide(&positive), PredicateDecision::Unknown);
        positive
            .assume(Predicate::positive(k.clone()), true)
            .unwrap();
        assert_eq!(decide(&positive), PredicateDecision::True);
        let mut negative = Assumptions::new();
        negative.assume(Predicate::negative(k), true).unwrap();
        assert_eq!(decide(&negative), PredicateDecision::False);
    }

    #[test]
    fn public_boundaries_reject_malformed_or_undeclared_coordinates() {
        assert!(matches!(
            JetSpace::new(vec![], vec![Symbol::new("q")], vec![]),
            Err(VariationalError::EmptyJetLayout)
        ));
        assert!(matches!(
            JetSpace::new(vec![Symbol::new("t")], vec![Symbol::new("t")], vec![]),
            Err(VariationalError::InvalidLayoutSymbol(_))
        ));
        assert!(matches!(
            JetSpace::new(
                vec![Symbol::new("t")],
                vec![Symbol::new("u")],
                vec![Symbol::new("u__jet_1")]
            ),
            Err(VariationalError::InvalidLayoutSymbol(_))
        ));
        let jet = space(&["t"], &["q"], &[]);
        assert!(matches!(
            jet.coordinate(&Symbol::new("oops"), &[1]),
            Err(VariationalError::UnknownField(_))
        ));
        assert!(matches!(
            jet.total_derivative(&Expr::symbol("q"), &[1, 1]),
            Err(VariationalError::Dimension { .. })
        ));
        assert!(matches!(
            VariationalProblem::new(&jet, 1, q(&jet, "q", &[2])),
            Err(VariationalError::JetOrder {
                order: 2,
                maximum: 1,
                ..
            })
        ));
        let guarded = Expr::integer(0)
            .with_domain_condition(DomainCondition::NonZero(Expr::symbol("unknown")));
        assert!(matches!(
            VariationalProblem::new(&jet, 0, guarded),
            Err(VariationalError::UnknownVariable(_))
        ));
        assert!(matches!(
            VariationalProblem::new(&jet, 1, Expr::symbol("q__jet_01")),
            Err(VariationalError::UnknownVariable(_))
        ));
        assert!(matches!(
            jet.total_derivative(&q(&jet, "q", &[usize::MAX]), &[1]),
            Err(VariationalError::OrderOverflow)
        ));
        let problem = VariationalProblem::new(&jet, 1, q(&jet, "q", &[0])).unwrap();
        assert!(matches!(
            problem.jacobi(&[]),
            Err(VariationalError::Dimension { .. })
        ));
        assert!(matches!(
            problem.noether_current(&[q(&jet, "q", &[1])], &[Expr::integer(0)], None),
            Err(VariationalError::JetOrder { .. })
        ));
    }

    #[test]
    fn jets_in_domain_only_are_validated_without_spurious_derivatives() {
        let jet = space(&["t"], &["q"], &[]);
        let q0 = q(&jet, "q", &[0]);
        let q1 = q(&jet, "q", &[1]);
        let guard = DomainCondition::NonZero(q1.clone());
        let density = q0.clone().with_domain_condition(guard.clone());
        let problem = VariationalProblem::new(&jet, 1, density.clone()).unwrap();
        assert_eq!(
            jet.total_derivative(&density, &[1]).unwrap(),
            q1.with_domain_condition(guard.clone())
        );
        assert_eq!(
            problem.euler_lagrange().unwrap(),
            [differentiate(&density, q0.as_symbol().unwrap()).unwrap()]
        );
    }

    fn space(axes: &[&str], fields: &[&str], parameters: &[&str]) -> JetSpace {
        let symbols = |names: &[&str]| names.iter().map(|name| Symbol::new(*name)).collect();
        JetSpace::new(symbols(axes), symbols(fields), symbols(parameters)).unwrap()
    }

    fn q(jet: &JetSpace, field: &str, orders: &[usize]) -> Expr {
        jet.coordinate(&Symbol::new(field), orders).unwrap()
    }

    fn square(value: Expr) -> Expr {
        Expr::pow(value, 2).unwrap()
    }

    fn half_square(value: Expr) -> Expr {
        Expr::mul([Expr::rational(1, 2).unwrap(), square(value)])
    }
}
