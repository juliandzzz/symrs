//! Certified Noether currents for higher-order, multi-field variational problems.

use std::fmt;

use crate::{DomainCondition, Expr, TransformCandidate, check_transform_candidate};

use super::{JetPartial, VariationalError, VariationalProblem, is_zero, neg, sum};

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

impl VariationalProblem<'_> {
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
