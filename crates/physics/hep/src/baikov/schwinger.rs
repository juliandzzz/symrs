//! Shared exact operations on the graph's two Schwinger forms.

use num_rational::BigRational;
use symrs_algebra::{Polynomial, PolynomialError};
use symrs_core::{Expr, Symbol};

use crate::SymanzikPolynomials;

impl SymanzikPolynomials {
    pub(super) fn lee_pomeransky(&self) -> Polynomial {
        self.u().add(self.f())
    }

    pub(super) fn landau_kinematics(&self, parameters: &[&Symbol]) -> Option<(u64, Vec<Symbol>)> {
        let f = self.f();
        if f.is_zero() {
            return None;
        }
        let (u_powers, _) = self.u().terms().next()?;
        let loop_order = u_powers.iter().copied().map(u64::from).sum();
        let kinematics = f
            .variables()
            .iter()
            .filter(|x| !parameters.contains(x))
            .cloned()
            .collect();
        Some((loop_order, kinematics))
    }

    pub(super) fn projective_landau_chart(
        &self,
        anchor: &Symbol,
        inactive: &[&Symbol],
    ) -> Result<Option<(Polynomial, Polynomial)>, PolynomialError> {
        let u = projective_polynomial(self.u(), anchor, inactive)?;
        if u.is_zero() {
            return Ok(None);
        }
        let f = projective_polynomial(self.f(), anchor, inactive)?;
        Ok((!f.is_zero()).then_some((u, f)))
    }
}

fn projective_polynomial(
    polynomial: &Polynomial,
    anchor: &Symbol,
    inactive: &[&Symbol],
) -> Result<Polynomial, PolynomialError> {
    let zero_slots: Vec<_> = polynomial
        .variables()
        .iter()
        .enumerate()
        .filter_map(|(slot, variable)| inactive.contains(&variable).then_some(slot))
        .collect();
    let retained: Vec<_> = polynomial
        .variables()
        .iter()
        .enumerate()
        .filter(|(_, variable)| *variable != anchor)
        .map(|(slot, variable)| (slot, symbol_expr(variable)))
        .collect();
    let terms = polynomial
        .terms()
        .filter(|(powers, _)| zero_slots.iter().all(|&slot| powers[slot] == 0))
        .map(|(powers, coefficient)| {
            monomial(
                coefficient.clone(),
                retained.iter().map(|(slot, x)| (x, powers[*slot])),
            )
        });
    Polynomial::from_expr(&Expr::add(terms))
}

fn monomial<'a>(coefficient: BigRational, factors: impl Iterator<Item = (&'a Expr, u32)>) -> Expr {
    Expr::mul(
        std::iter::once(Expr::from_normalized_rational(coefficient)).chain(factors.filter_map(
            |(x, power)| match power {
                0 => None,
                1 => Some(x.clone()),
                _ => Some(Expr::pow(x.clone(), power).expect("nonnegative polynomial exponent")),
            },
        )),
    )
}

fn symbol_expr(variable: &Symbol) -> Expr {
    Expr::symbol(variable.name())
}
