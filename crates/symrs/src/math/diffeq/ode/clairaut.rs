//! Clairaut equations are nonlinear in the slope, unlike `FirstOrderOde`.

use std::collections::HashMap;

use super::{OdeError, affine_coefficients, normal};
use crate::{DomainCondition, Expr, Symbol, differentiate, substitute};

/// The family of lines and, when nondegenerate, their singular envelope.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ClairautSolution {
    general: Expr,
    envelope: Option<(Expr, Expr)>,
}

impl ClairautSolution {
    /// `y = C x + f(C)` with the slope symbol serving as the arbitrary constant `C`.
    pub fn general(&self) -> &Expr {
        &self.general
    }

    /// Parametric `(x(p), y(p))` on regular arcs with `dx/dp != 0`.
    /// An affine `f` yields a pencil of lines meeting at just one point.
    pub fn envelope(&self) -> Option<(&Expr, &Expr)> {
        self.envelope.as_ref().map(|(x, y)| (x, y))
    }
}

/// Solve a residual `equation(x, y, p) = 0` of the form `y = x p + f(p)`, `p = y′`.
/// Checks both pullbacks of the equation and the contact relation `dy = p dx`.
/// A nonzero multiplier is allowed on the local chart. Returns `None` for a
/// different equation, not a proof that no solutions exist.
///
/// # Errors
/// Returns an error for coincident symbols, cancellation, unsupported expression
/// operations, or a failed verification of the constructed envelope.
pub fn solve_clairaut(
    equation: &Expr,
    x: &Symbol,
    y: &Symbol,
    slope: &Symbol,
) -> Result<Option<ClairautSolution>, OdeError> {
    symrs_core::check_cancelled()?;
    if x == y || x == slope || y == slope {
        return Err(OdeError::InvalidSymbols);
    }
    let Some((scale, offset)) = affine_coefficients(&equation.without_conditions(), y)? else {
        return Ok(None);
    };
    let scale = normal(scale)?;
    if scale.is_zero() {
        return Ok(None);
    }
    let general = normal((-offset).div(&scale)?)?;
    let p = Expr::from(slope);
    let contact = normal(differentiate(&general, x)? - &p)?;
    if !contact.is_zero() {
        return Ok(None);
    }
    let lines = HashMap::from([(Expr::from(y), general.clone())]);
    let residual = normal(substitute(equation, &lines)?)?;
    if !residual.is_zero() {
        return Err(OdeError::VerificationFailed);
    }
    let general = general.with_conditions(
        residual
            .domain_conditions()
            .iter()
            .chain(contact.domain_conditions())
            .cloned(),
    );
    let envelope = envelope(equation, &general, x, y, slope)?;
    Ok(Some(ClairautSolution { general, envelope }))
}

fn envelope(
    equation: &Expr,
    general: &Expr,
    x: &Symbol,
    y: &Symbol,
    slope: &Symbol,
) -> Result<Option<(Expr, Expr)>, OdeError> {
    // Strip x-dependent chart guards here; pull them back onto the curve below.
    let intercept = normal(general.without_conditions() - Expr::from(x) * Expr::from(slope))?;
    let abscissa = normal(-differentiate(&intercept, slope)?)?;
    let tangent = normal(differentiate(&abscissa, slope)?)?;
    if tangent.is_zero() {
        return Ok(None);
    }
    let abscissa = abscissa.with_domain_condition(DomainCondition::NonZero(tangent.clone()));
    let mut chart = HashMap::from([(Expr::from(x), abscissa.clone())]);
    let ordinate = normal(substitute(general, &chart)?)?;
    chart.insert(Expr::from(y), ordinate.clone());
    let residual = normal(substitute(equation, &chart)?)?;
    let contact = normal(differentiate(&ordinate, slope)? - Expr::from(slope) * tangent)?;
    if !residual.is_zero() || !contact.is_zero() {
        return Err(OdeError::VerificationFailed);
    }
    let ordinate = ordinate.with_conditions(
        residual
            .domain_conditions()
            .iter()
            .chain(contact.domain_conditions())
            .cloned(),
    );
    Ok(Some((abscissa, ordinate)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse_expr;

    #[test]
    fn clairaut_lines_and_singular_envelope_satisfy_contact_equation() {
        let [x, y, p] = ["x", "y", "p"].map(Symbol::new);
        let e = |text| parse_expr(text).unwrap();
        let solution = solve_clairaut(&e("3*(y-x*p-p^3)"), &x, &y, &p)
            .unwrap()
            .unwrap();
        assert_eq!(solution.general().without_conditions(), e("x*p+p^3"));
        let (xx, yy) = solution.envelope().unwrap();
        assert_eq!(xx.without_conditions(), e("-3*p^2"));
        assert_eq!(yy.without_conditions(), e("-2*p^3"));
        assert!(
            xx.domain_conditions()
                .contains(&DomainCondition::NonZero(e("p")))
        );
        assert!(
            (differentiate(yy, &p).unwrap() - e("p") * differentiate(xx, &p).unwrap()).is_zero()
        );
    }

    #[test]
    fn pencil_is_not_a_regular_envelope_and_wrong_slope_is_rejected() {
        let [x, y, p] = ["x", "y", "p"].map(Symbol::new);
        let solve = |text| solve_clairaut(&parse_expr(text).unwrap(), &x, &y, &p).unwrap();
        assert!(solve("y-x*p+p").unwrap().envelope().is_none());
        assert!(solve("y-x*p^2+p").is_none());
        assert!(solve("x-p").is_none());
    }
}
