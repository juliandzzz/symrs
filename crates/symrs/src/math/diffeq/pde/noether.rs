//! Certified Noether currents for finite-order field Lagrangians.

use crate::{DomainCondition, Expr, differentiate};

use super::analysis::{PdeAnalysisError, neg, normal_form, zero};
use super::jet::{JetAxis, JetCoordinate, JetSpace};
use super::lie_symmetry::{JetGenerator, LiePointSymmetry};

use super::super::variational::VariationalProblem;

/// A free-jet certificate with the convention `Div J = Σ Qᵃ Eₐ(L)`.
/// This is the negative of the current in the scalar `(t,x)` shorthand.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FieldCurrent {
    components: Vec<Expr>,
    characteristic: Vec<Expr>,
    euler: Vec<Expr>,
    residual: Expr,
}

impl FieldCurrent {
    pub fn components(&self) -> &[Expr] {
        &self.components
    }
    pub fn characteristic(&self) -> &[Expr] {
        &self.characteristic
    }
    pub fn euler_lagrange(&self) -> &[Expr] {
        &self.euler
    }
    /// Exact off-shell zero, including the joint domain of both identities.
    pub fn residual(&self) -> &Expr {
        &self.residual
    }
}

impl JetGenerator<'_> {
    /// Certify a divergence symmetry of a finite-order Lagrangian.
    /// `boundary` is in axis order and satisfies `pr X(L) + L Div ξ = Div B`.
    /// The chart must contain the Euler expressions and the differentiated current.
    pub fn noether(
        &self,
        lagrangian: &Expr,
        order: usize,
        boundary: Option<&[Expr]>,
    ) -> Result<FieldCurrent, PdeAnalysisError> {
        let jet = self.chart();
        if order > jet.order() {
            return Err(PdeAnalysisError::InvalidJetOrder);
        }
        if let Some(terms) = boundary {
            if terms.len() != jet.axes().len() {
                return Err(PdeAnalysisError::InvalidCoordinates);
            }
            for term in terms {
                jet.layout.validate(term, Some(jet.order()))?;
            }
        }
        symrs_core::check_cancelled()?;
        let problem = VariationalProblem::new(&jet.layout, order, lagrangian.clone())?;
        // Work in evolutionary form even when ξ depends on first jets. Then
        // pr Q(L) = Div(B - ξ L), with no separate contact boundary formula.
        let mut characteristic = self.vertical().to_vec();
        let mut shifted = Vec::new();
        for (axis, xi) in self.base().iter().enumerate() {
            symrs_core::check_cancelled()?;
            for (field, q) in characteristic.iter_mut().enumerate() {
                *q = normal_form(&*q - xi * jet.coordinate(field, &jet.unit(axis))?)?;
            }
            let b = boundary.map_or_else(|| Expr::integer(0), |b| b[axis].clone());
            shifted.push(b - xi * lagrangian);
        }
        let base = vec![Expr::integer(0); jet.axes().len()];
        let current = problem.noether_current(&base, &characteristic, Some(&shifted))?;
        let components: Vec<_> = current.components().iter().cloned().map(neg).collect();
        let euler = problem.euler_lagrange()?;
        for equation in &euler {
            jet.layout.validate(equation, Some(jet.order()))?;
        }
        let pairing = Expr::add(characteristic.iter().zip(&euler).map(|(q, e)| q * e));
        let residual = certify_zero(
            jet.divergence(&components)? - pairing,
            "multi-field Noether identity",
        )?
        .with_conditions(current.domain_conditions().iter().cloned());
        Ok(FieldCurrent {
            components,
            characteristic,
            euler,
            residual,
        })
    }
}

/// A current certified by the off-shell identity `D_t T + D_x X = -Q E(L)`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NoetherCurrent {
    density: Expr,
    flux: Expr,
    characteristic: Expr,
    euler_lagrange: Expr,
    conditions: Vec<DomainCondition>,
}

impl NoetherCurrent {
    /// Returns the time component `T`.
    pub fn density(&self) -> &Expr {
        &self.density
    }

    /// Returns the space component `X`.
    pub fn flux(&self) -> &Expr {
        &self.flux
    }

    /// Returns `Q = eta - tau*u_t - xi*u_x` for `V = xi*d_x + tau*d_t + eta*d_u`.
    pub fn characteristic(&self) -> &Expr {
        &self.characteristic
    }

    /// Returns `E(L) = L_u - D_t(L_{u_t}) - D_x(L_{u_x})`.
    pub fn euler_lagrange(&self) -> &Expr {
        &self.euler_lagrange
    }

    /// Returns the joint domain conditions retained by both exact identity checks.
    pub fn domain_conditions(&self) -> &[DomainCondition] {
        &self.conditions
    }
}

/// Constructs the conserved current for a point divergence symmetry of `L`.
///
/// The first-jet expression `L` represents the density in `(t, x)` coordinates.
/// Pass `Some([B_t, B_x])` to verify
/// `pr^(1) V(L) + L(D_t tau + D_x xi) = D_t B_t + D_x B_x`, or
/// `None` for strict invariance (zero boundary current). Boundary expressions
/// may use up to second jets; other non-coordinate symbols are parameters.
///
/// The result uses `T = tau*L + Q*L_{u_t} - B_t` and
/// `X = xi*L + Q*L_{u_x} - B_x`. With this sign convention, forward
/// time translation gives the negative of the canonical energy density.
/// Both checks use free jets; neither assumes the Euler–Lagrange equation.
/// The certification holds on the joint domain reported by the current.
///
/// # Errors
/// Returns [`PdeAnalysisError::VerificationFailed`] if either identity does
/// not reduce to exact zero. This does not distinguish failure of the identity
/// from failure of the normalizer to prove it. Jet-order, symbolic
/// differentiation, and computation-limit errors propagate.
pub fn noether_conservation_law(
    jet: &JetSpace,
    lagrangian: &Expr,
    generator: &LiePointSymmetry,
    boundary: Option<[&Expr; 2]>,
) -> Result<NoetherCurrent, PdeAnalysisError> {
    let zero_boundary = Expr::integer(0);
    let boundary = boundary.unwrap_or([&zero_boundary, &zero_boundary]);
    let variation_residual = certify_variational_symmetry(jet, lagrangian, generator, boundary)?;

    let [xi, tau, eta] = generator.infinitesimals();
    let characteristic = Expr::add([
        eta.clone(),
        neg(Expr::mul([tau.clone(), jet.coordinate(JetCoordinate::Ut)])),
        neg(Expr::mul([xi.clone(), jet.coordinate(JetCoordinate::Ux)])),
    ]);
    let p_t = differentiate(lagrangian, jet.coordinate_symbol(JetCoordinate::Ut))?;
    let p_x = differentiate(lagrangian, jet.coordinate_symbol(JetCoordinate::Ux))?;
    let euler_lagrange = Expr::add([
        differentiate(lagrangian, jet.coordinate_symbol(JetCoordinate::U))?,
        neg(divergence(jet, [&p_t, &p_x])?),
    ]);

    let [b_t, b_x] = boundary;
    let [density, flux] =
        [(tau, p_t, b_t), (xi, p_x, b_x)].map(|(component, momentum, boundary_term)| {
            Expr::add([
                Expr::mul([component.clone(), lagrangian.clone()]),
                Expr::mul([characteristic.clone(), momentum]),
                neg(boundary_term.clone()),
            ])
        });
    let current_residual = certify_zero(
        Expr::add([
            divergence(jet, [&density, &flux])?,
            Expr::mul([characteristic.clone(), euler_lagrange.clone()]),
        ]),
        "Noether off-shell identity",
    )?;

    Ok(NoetherCurrent {
        density,
        flux,
        characteristic,
        euler_lagrange,
        conditions: current_residual
            .with_conditions(variation_residual.domain_conditions().iter().cloned())
            .domain_conditions()
            .to_vec(),
    })
}

fn certify_variational_symmetry(
    jet: &JetSpace,
    lagrangian: &Expr,
    generator: &LiePointSymmetry,
    boundary: [&Expr; 2],
) -> Result<Expr, PdeAnalysisError> {
    let varied = generator.prolong(jet, 1)?.apply(lagrangian)?;
    let [xi, tau, _] = generator.infinitesimals();
    certify_zero(
        Expr::add([
            varied,
            Expr::mul([lagrangian.clone(), divergence(jet, [tau, xi])?]),
            neg(divergence(jet, boundary)?),
        ]),
        "Noether variational symmetry",
    )
}

fn divergence(jet: &JetSpace, [time, space]: [&Expr; 2]) -> Result<Expr, PdeAnalysisError> {
    Ok(Expr::add([
        jet.total_derivative(time, JetAxis::T)?,
        jet.total_derivative(space, JetAxis::X)?,
    ]))
}

fn certify_zero(expression: Expr, identity: &'static str) -> Result<Expr, PdeAnalysisError> {
    let residual = normal_form(expression)?;
    if !zero(&residual) {
        return Err(PdeAnalysisError::VerificationFailed(identity));
    }
    Ok(residual)
}

#[cfg(test)]
mod tests {
    use crate::math::diffeq::pde::SolvedJetEquation;
    use crate::{Expr, Symbol};

    use super::*;
    use JetCoordinate::{U, Ut, Utt, Ux, Uxt, Uxx};

    #[test]
    fn klein_gordon_time_translation_gives_negative_canonical_energy() {
        let jet = jet();
        let [u, ut, ux] = [U, Ut, Ux].map(|coordinate| jet.coordinate(coordinate));
        let potential = Expr::mul([Expr::symbol("m_sq"), square(u)]);
        let (lagrangian, kg) = klein_gordon(&jet);
        let generator = LiePointSymmetry::new(0.into(), 1.into(), 0.into());

        let current = noether_conservation_law(&jet, &lagrangian, &generator, None).unwrap();

        assert_equivalent(
            current.density(),
            neg(half(Expr::add([
                square(ut.clone()),
                square(ux.clone()),
                potential,
            ]))),
        );
        assert_eq!(current.flux(), &Expr::mul([ut.clone(), ux]));
        assert_eq!(current.characteristic(), &neg(ut.clone()));
        assert_equivalent(current.euler_lagrange(), neg(kg.clone()));
        assert_equivalent(
            &divergence(&jet, [current.density(), current.flux()]).unwrap(),
            neg(Expr::mul([ut, kg])),
        );
    }

    #[test]
    fn klein_gordon_space_translation_gives_momentum_conservation() {
        let jet = jet();
        let [u, ut, ux] = [U, Ut, Ux].map(|coordinate| jet.coordinate(coordinate));
        let mass = Expr::symbol("m_sq");
        let (lagrangian, kg) = klein_gordon(&jet);
        let generator = LiePointSymmetry::new(1.into(), 0.into(), 0.into());

        let current = noether_conservation_law(&jet, &lagrangian, &generator, None).unwrap();

        assert_eq!(current.density(), &neg(Expr::mul([ut.clone(), ux.clone()])));
        assert_equivalent(
            current.flux(),
            half(Expr::add([
                square(ut),
                square(ux.clone()),
                neg(Expr::mul([mass.clone(), square(u.clone())])),
            ])),
        );
        assert_eq!(current.characteristic(), &neg(ux.clone()));
        assert_equivalent(
            &divergence(&jet, [current.density(), current.flux()]).unwrap(),
            neg(Expr::mul([ux, kg])),
        );
        let equation = SolvedJetEquation::new(
            jet.clone(),
            Utt,
            Expr::add([jet.coordinate(Uxx), neg(Expr::mul([mass, u]))]),
        )
        .unwrap();
        assert!(zero(
            &equation
                .conservation_residual(current.density(), current.flux())
                .unwrap()
        ));
    }

    #[test]
    fn dilation_of_wave_lagrangian_checks_volume_and_ordered_boundary_terms() {
        let jet = jet();
        let [u, ut, ux] = [U, Ut, Ux].map(|coordinate| jet.coordinate(coordinate));
        let [x, t] = ["x", "t"].map(Expr::symbol);
        let lagrangian = Expr::add([
            half(Expr::add([square(ut.clone()), neg(square(ux.clone()))])),
            ut.clone(),
            Expr::mul([2.into(), ux.clone()]),
        ]);
        let generator = LiePointSymmetry::new(x.clone(), t.clone(), 0.into());
        let b_x = Expr::mul([2.into(), u.clone()]);

        let current =
            noether_conservation_law(&jet, &lagrangian, &generator, Some([&u, &b_x])).unwrap();

        let q = neg(Expr::add([
            Expr::mul([x.clone(), ux.clone()]),
            Expr::mul([t.clone(), ut.clone()]),
        ]));
        assert_equivalent(current.characteristic(), q.clone());
        assert_equivalent(
            current.density(),
            Expr::add([
                Expr::mul([t, lagrangian.clone()]),
                Expr::mul([q.clone(), Expr::add([ut, 1.into()])]),
                neg(u.clone()),
            ]),
        );
        assert_equivalent(
            current.flux(),
            Expr::add([
                Expr::mul([x, lagrangian.clone()]),
                Expr::mul([q, Expr::add([neg(ux), 2.into()])]),
                neg(b_x.clone()),
            ]),
        );
        let why = Err(PdeAnalysisError::VerificationFailed(
            "Noether variational symmetry",
        ));
        assert_eq!(
            noether_conservation_law(&jet, &lagrangian, &generator, None),
            why
        );
        assert_eq!(
            noether_conservation_law(&jet, &lagrangian, &generator, Some([&b_x, &u])),
            why
        );
    }

    #[test]
    fn second_jet_boundary_improvement_has_zero_divergence() {
        let jet = jet();
        let (lagrangian, _) = klein_gordon(&jet);
        let generator = LiePointSymmetry::new(0.into(), 1.into(), 0.into());
        let b_t = jet.coordinate(Uxt);
        let b_x = neg(jet.coordinate(Utt));
        let strict = noether_conservation_law(&jet, &lagrangian, &generator, None).unwrap();

        let improved =
            noether_conservation_law(&jet, &lagrangian, &generator, Some([&b_t, &b_x])).unwrap();

        assert_equivalent(
            improved.density(),
            Expr::add([strict.density().clone(), neg(b_t)]),
        );
        assert_equivalent(
            improved.flux(),
            Expr::add([strict.flux().clone(), neg(b_x)]),
        );
    }

    #[test]
    fn certification_reports_differentiation_domain_conditions() {
        let jet = jet();
        let ut = jet.coordinate(Ut);
        let lagrangian = Expr::pow_rational(
            ut.clone(),
            num_rational::BigRational::new(1.into(), 2.into()),
        )
        .unwrap();
        let generator = LiePointSymmetry::new(0.into(), 1.into(), 0.into());

        let current = noether_conservation_law(&jet, &lagrangian, &generator, None).unwrap();

        assert!(
            current
                .domain_conditions()
                .contains(&DomainCondition::NonZero(ut))
        );
    }

    #[test]
    fn invalid_jet_orders_are_rejected_at_the_input_boundary() {
        let jet = jet();
        let generator = LiePointSymmetry::new(0.into(), 1.into(), 0.into());
        let first = jet.coordinate(Ut);
        let second = jet.coordinate(Utt);
        let third = jet.coordinate(JetCoordinate::Uttt);
        let nonpoint = LiePointSymmetry::new(0.into(), 0.into(), first.clone());
        let why = Err(PdeAnalysisError::InvalidJetOrder);

        assert_eq!(
            noether_conservation_law(&jet, &second, &generator, None),
            why
        );
        assert_eq!(noether_conservation_law(&jet, &first, &nonpoint, None), why);
        assert_eq!(
            noether_conservation_law(&jet, &first, &generator, Some([&first, &third])),
            why
        );
    }

    fn jet() -> JetSpace {
        let [x, t, u] = ["x", "t", "u"].map(Symbol::new);
        JetSpace::new(x, t, u).unwrap()
    }

    fn klein_gordon(jet: &JetSpace) -> (Expr, Expr) {
        let [u, ut, ux, utt, uxx] =
            [U, Ut, Ux, Utt, Uxx].map(|coordinate| jet.coordinate(coordinate));
        let mass = Expr::symbol("m_sq");
        let lagrangian = half(Expr::add([
            square(ut),
            neg(square(ux)),
            neg(Expr::mul([mass.clone(), square(u.clone())])),
        ]));
        let equation_residual = Expr::add([utt, neg(uxx), Expr::mul([mass, u])]);
        (lagrangian, equation_residual)
    }

    fn half(expression: Expr) -> Expr {
        Expr::mul([Expr::rational(1, 2).unwrap(), expression])
    }

    fn square(expression: Expr) -> Expr {
        Expr::pow(expression, 2).unwrap()
    }

    fn assert_equivalent(actual: &Expr, expected: Expr) {
        let residual = normal_form(Expr::add([actual.clone(), neg(expected)])).unwrap();
        assert!(zero(&residual), "nonzero residual: {residual}");
    }
}
