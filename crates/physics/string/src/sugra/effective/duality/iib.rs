use num_traits::Signed;
use symrs::math::calculus::REAL_POSITIVE_DOMAIN_PREDICATE;
use symrs::math::simplify::ExprFieldBridge;
use symrs_core::{DomainCondition, Expr};

use super::DualityError;
use super::scalar::{negate, square, subtract};

/// The type IIB upper-half-plane scalar τ = C₀ + i e⁻ᶲ, in real coordinates.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct IibAxiodilaton {
    real: Expr,
    imaginary: Expr,
}

/// A constant, real determinant-one matrix acting on the IIB axiodilaton and fluxes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct IibSl2 {
    a: Expr,
    b: Expr,
    c: Expr,
    d: Expr,
}

impl IibAxiodilaton {
    /// Constructs τ from real scalars with Im τ > 0. Symbolic positivity is kept as a guard.
    ///
    /// # Errors
    /// Rejects an imaginary part that normalizes to a nonpositive rational, or an exact
    /// arithmetic failure during the check.
    pub fn new(real: Expr, imaginary: Expr) -> Result<Self, DualityError> {
        let value = ExprFieldBridge::default().intern_expr(&imaginary)?;
        if value.as_rational().is_some_and(|y| !y.is_positive()) {
            return Err(DualityError::NotUpperHalfPlane);
        }
        Ok(Self::from_upper_half_plane(real, imaginary))
    }

    /// Returns Re τ and Im τ, in that order.
    #[must_use]
    pub fn parts(&self) -> (&Expr, &Expr) {
        (&self.real, &self.imaginary)
    }

    /// Polarized scalar kinetic term `(dx₁ dx₂ + dy₁ dy₂)/y²` before the Einstein
    /// metric contraction and overall action prefactor. Tangents are `[dx, dy]`.
    ///
    /// # Errors
    /// Propagates an exact expression error if the inverse cannot be constructed.
    pub fn scalar_kinetic(
        &self,
        left: &[Expr; 2],
        right: &[Expr; 2],
    ) -> Result<Expr, DualityError> {
        Ok(Expr::mul([
            dot(left, right),
            Expr::pow(self.imaginary.clone(), -2)?,
        ]))
    }

    /// Polarized three-form kinetic term `[(F₁ − x H₁)(F₂ − x H₂) + y² H₁ H₂]/y`
    /// before the Einstein metric contraction and overall action prefactor.
    /// Each doublet contains matching components of the unshifted fluxes `[F₃, H₃]`.
    ///
    /// # Errors
    /// Propagates an exact expression error if the inverse cannot be constructed.
    pub fn three_form_kinetic(
        &self,
        left: &[Expr; 2],
        right: &[Expr; 2],
    ) -> Result<Expr, DualityError> {
        let complex_flux = |[f, h]: &[Expr; 2]| {
            [
                subtract(f.clone(), Expr::mul([self.real.clone(), h.clone()])),
                Expr::mul([self.imaginary.clone(), h.clone()]),
            ]
        };
        Ok(Expr::mul([
            dot(&complex_flux(left), &complex_flux(right)),
            Expr::pow(self.imaginary.clone(), -1)?,
        ]))
    }

    fn from_upper_half_plane(real: Expr, imaginary: Expr) -> Self {
        let imaginary = if imaginary.as_rational().is_some() {
            imaginary
        } else {
            imaginary.with_domain_condition(DomainCondition::predicate(
                REAL_POSITIVE_DOMAIN_PREDICATE,
                [imaginary.without_conditions()],
            ))
        };
        Self { real, imaginary }
    }

    fn linear_parts(&self, scale: &Expr, shift: &Expr) -> [Expr; 2] {
        [
            Expr::add([Expr::mul([scale.clone(), self.real.clone()]), shift.clone()]),
            Expr::mul([scale.clone(), self.imaginary.clone()]),
        ]
    }
}

impl IibSl2 {
    /// Verifies `ad − bc = 1` exactly for a constant real matrix `[[a,b],[c,d]]`.
    ///
    /// # Errors
    /// Returns an error if determinant one is not established by exact rational
    /// identities on the supplied expressions, or exact arithmetic fails.
    pub fn new(a: Expr, b: Expr, c: Expr, d: Expr) -> Result<Self, DualityError> {
        let determinant = subtract(
            Expr::mul([a.clone(), d.clone()]),
            Expr::mul([b.clone(), c.clone()]),
        );
        if !ExprFieldBridge::default()
            .intern_expr(&determinant)?
            .is_one()
        {
            return Err(DualityError::NotSpecialLinear);
        }
        Ok(Self { a, b, c, d })
    }

    /// Returns the inverse group element.
    #[must_use]
    pub fn inverse(&self) -> Self {
        Self {
            a: self.d.clone(),
            b: negate(self.b.clone()),
            c: negate(self.c.clone()),
            d: self.a.clone(),
        }
    }

    /// Applies `(aτ+b)/(cτ+d)` in exact real arithmetic. The Einstein metric is unchanged.
    ///
    /// # Errors
    /// Propagates exact arithmetic errors while forming the transformed scalar.
    pub fn transform_axiodilaton(
        &self,
        tau: &IibAxiodilaton,
    ) -> Result<IibAxiodilaton, DualityError> {
        let [u, v] = tau.linear_parts(&self.c, &self.d);
        let norm = Expr::add([square(&u), square(&v)]);
        let inverse_norm = Expr::pow(norm, -1)?.with_conditions(self.conditions());
        let real_numerator = dot(&tau.linear_parts(&self.a, &self.b), &[u, v]);
        // Determinant one and Im τ > 0 imply Im τ′ = Im τ / |cτ+d|² > 0.
        Ok(IibAxiodilaton::from_upper_half_plane(
            Expr::mul([real_numerator, inverse_norm.clone()]),
            Expr::mul([tau.imaginary.clone(), inverse_norm]),
        ))
    }

    /// Pushes forward a tangent `[dx, dy]` by `dτ ↦ dτ/(cτ+d)²`.
    ///
    /// # Errors
    /// Propagates exact expression errors while forming the inverse norm.
    pub fn transform_tangent(
        &self,
        tau: &IibAxiodilaton,
        tangent: &[Expr; 2],
    ) -> Result<[Expr; 2], DualityError> {
        let [u, v] = tau.linear_parts(&self.c, &self.d);
        let (u2, v2) = (square(&u), square(&v));
        let inverse_norm_squared =
            Expr::pow(Expr::add([u2.clone(), v2.clone()]), -2)?.with_conditions(self.conditions());
        let re = subtract(u2, v2);
        let im = Expr::mul([Expr::integer(-2), u, v]);
        let [dx, dy] = tangent;
        Ok([
            Expr::mul([
                inverse_norm_squared.clone(),
                subtract(
                    Expr::mul([re.clone(), dx.clone()]),
                    Expr::mul([im.clone(), dy.clone()]),
                ),
            ]),
            Expr::mul([
                inverse_norm_squared,
                Expr::add([Expr::mul([im, dx.clone()]), Expr::mul([re, dy.clone()])]),
            ]),
        ])
    }

    /// Acts by the same defining representation on the two-form potentials
    /// `[C₂, B₂]` and on their unshifted field strengths `[F₃, H₃]`, componentwise.
    #[must_use]
    pub fn transform_doublet(&self, components: &[Expr; 2]) -> [Expr; 2] {
        [
            dot(&[self.a.clone(), self.b.clone()], components),
            dot(&[self.c.clone(), self.d.clone()], components),
        ]
        .map(|component| component.with_conditions(self.conditions()))
    }

    fn conditions(&self) -> impl Iterator<Item = DomainCondition> + '_ {
        [&self.a, &self.b, &self.c, &self.d]
            .into_iter()
            .flat_map(|entry| entry.domain_conditions().iter().cloned())
    }
}

fn dot([x, y]: &[Expr; 2], [u, v]: &[Expr; 2]) -> Expr {
    Expr::add([
        Expr::mul([x.clone(), u.clone()]),
        Expr::mul([y.clone(), v.clone()]),
    ])
}
