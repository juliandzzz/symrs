use num_traits::Signed;
use symrs::real_geometry::formula::RealFormula;
use symrs::{Expr, Polynomial, Symbol, differentiate};
use symrs_algebra::polynomial_utilities::{PolynomialUtilityOutcome, coefficient_in_variable};

use crate::CrntError;
use crate::network::ReactionNetwork;

/// An alternating cubic cannot have a nonpositive real root. All sign
/// proofs here hold on the entire positive rate orthant.
pub(super) struct AlternatingCubic {
    coefficients: [Expr; 4],
}

impl AlternatingCubic {
    pub(super) fn from_network(network: &ReactionNetwork) -> Result<Option<Self>, CrntError> {
        let mut species = network.species();
        if species.len() != 1 {
            return Ok(None);
        }
        let x = species.next().expect("one species").symbol();
        let ode = network.mass_action_polynomials()?.remove(0);
        let Ok(index) = ode.variables().binary_search(x) else {
            return Ok(None);
        };
        let mut signs = [None; 4];
        for (powers, coefficient) in ode.terms() {
            let Some(sign) = signs.get_mut(powers[index] as usize) else {
                return Ok(None);
            };
            let positive = coefficient.is_positive();
            if sign
                .replace(positive)
                .is_some_and(|prior| prior != positive)
            {
                return Ok(None);
            }
        }
        if signs != [Some(true), Some(false), Some(true), Some(false)]
            && signs != [Some(false), Some(true), Some(false), Some(true)]
        {
            return Ok(None);
        }
        let expression = ode.to_expr();
        let mut coefficients =
            [0, 1, 2, 3].map(|power| coefficient_in_variable(&expression, x, power));
        let [
            PolynomialUtilityOutcome::Value(d),
            PolynomialUtilityOutcome::Value(c),
            PolynomialUtilityOutcome::Value(b),
            PolynomialUtilityOutcome::Value(a),
        ] = &mut coefficients
        else {
            return Ok(None);
        };
        Ok(Some(Self {
            coefficients: [a.clone(), b.clone(), c.clone(), d.clone()],
        }))
    }

    pub(super) fn multistationarity(&self) -> Result<RealFormula, CrntError> {
        let discriminant = self.discriminant()?;
        let zero = Expr::integer(0);
        Ok(RealFormula::or_all([
            RealFormula::expr_gt(&discriminant, &zero)?,
            RealFormula::and_all([
                RealFormula::expr_eq(&discriminant, &zero)?,
                RealFormula::expr_ne(&self.triple_root_test()?, &zero)?,
            ]),
        ]))
    }

    pub(super) fn fold(&self, rate: &Symbol) -> Result<RealFormula, CrntError> {
        let [a, b, c, d] = &self.coefficients;
        let triple = self.triple_root_test()?;
        // For a double but not triple root, x = (9ad - bc) / (2(b² - 3ac)).
        let numerator = Expr::add([
            term(9, [a.clone(), d.clone()]),
            term(-1, [b.clone(), c.clone()]),
        ]);
        let denominator = term(2, [triple.clone()]);
        let mut at_double_root = Vec::new();
        for (degree, coefficient) in (0u32..=3).rev().zip(&self.coefficients) {
            at_double_root.push(Expr::mul([
                differentiate(coefficient, rate)?,
                polynomial_power(&numerator, degree)?,
                polynomial_power(&denominator, 3 - degree)?,
            ]));
        }
        let zero = Expr::integer(0);
        Ok(RealFormula::and_all([
            RealFormula::expr_eq(&self.discriminant()?, &zero)?,
            RealFormula::expr_ne(&triple, &zero)?,
            RealFormula::expr_ne(&Expr::add(at_double_root), &zero)?,
        ]))
    }

    fn discriminant(&self) -> Result<Expr, CrntError> {
        let [a, b, c, d] = &self.coefficients;
        let pow = |value: &Expr, degree| Expr::pow(value.clone(), degree);
        let expression = Expr::add([
            term(1, [pow(b, 2)?, pow(c, 2)?]),
            term(-4, [a.clone(), pow(c, 3)?]),
            term(-4, [pow(b, 3)?, d.clone()]),
            term(-27, [pow(a, 2)?, pow(d, 2)?]),
            term(18, [a.clone(), b.clone(), c.clone(), d.clone()]),
        ]);
        Ok(Polynomial::from_expr(&expression)?.to_expr())
    }

    fn triple_root_test(&self) -> Result<Expr, CrntError> {
        let [a, b, c, _] = &self.coefficients;
        Ok(Expr::add([
            Expr::pow(b.clone(), 2)?,
            term(-3, [a.clone(), c.clone()]),
        ]))
    }
}

fn polynomial_power(value: &Expr, degree: u32) -> Result<Expr, CrntError> {
    if degree == 0 {
        return Ok(Expr::integer(1));
    }
    Ok(Expr::pow(value.clone(), degree)?)
}

fn term<const N: usize>(factor: i32, factors: [Expr; N]) -> Expr {
    Expr::mul(std::iter::once(Expr::integer(factor)).chain(factors))
}
