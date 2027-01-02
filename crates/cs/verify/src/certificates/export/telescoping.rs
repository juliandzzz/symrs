//! WZ files prove the normalized telescoping and compatibility identities
//! over the reals away from the displayed poles. These identities do not
//! assert summation or integration bounds, convergence, or boundary values.

use std::collections::BTreeSet;

use num_traits::One as _;
use symrs_algebra::{Polynomial, RationalFunction};

use super::script::{Dialect, Rule, Script};
use super::{Environment, ExportError, binary};
use crate::certificates::{
    WzTelescopingCertificate,
    wz::{ReplayFraction, WzReplay},
};

pub(super) fn write(
    script: &mut Script,
    dialect: Dialect,
    proof: &WzTelescopingCertificate,
) -> Result<(), ExportError> {
    let symbols = proof
        .coefficients
        .iter()
        .chain([
            &proof.parameter_ratio,
            &proof.index_ratio,
            &proof.multiplier,
        ])
        .flat_map(|f| [f.numerator(), f.denominator()])
        .flat_map(|p| p.variables().iter())
        .chain([&proof.parameter, &proof.index]);
    let env = Environment::with_symbols(dialect, symbols.cloned());
    let replay = proof.replay()?;
    let mut identity = RationalEquality::new(&env);
    match &replay {
        WzReplay::Discrete {
            parameter_shifts,
            multiplier_index_shifted,
            parameter_ratio_index_shifted,
            index_ratio_parameter_shifted,
        } => {
            let lhs = identity.discrete_sum(proof, parameter_shifts);
            let index_ratio = identity.function(&proof.index_ratio);
            let shifted_multiplier = identity.fraction(
                multiplier_index_shifted.numerator(),
                multiplier_index_shifted.denominator(),
            );
            let multiplier = identity.function(&proof.multiplier);
            let rhs = binary(
                &binary(&index_ratio, "*", &shifted_multiplier),
                "-",
                &multiplier,
            );
            identity.prove(script, "symrs_wz_telescoping", &lhs, &rhs);

            let mut commute = RationalEquality::new(&env);
            let parameter_ratio = commute.function(&proof.parameter_ratio);
            let index_ratio_shift = commute.fraction(
                index_ratio_parameter_shifted.numerator(),
                index_ratio_parameter_shifted.denominator(),
            );
            let index_ratio = commute.function(&proof.index_ratio);
            let parameter_ratio_shift = commute.fraction(
                parameter_ratio_index_shifted.numerator(),
                parameter_ratio_index_shifted.denominator(),
            );
            commute.prove(
                script,
                "symrs_wz_ratios_commute",
                &binary(&parameter_ratio, "*", &index_ratio_shift),
                &binary(&index_ratio, "*", &parameter_ratio_shift),
            );
        }
        WzReplay::Continuous {
            parameter_derivatives,
            multiplier_index_derivative,
            parameter_ratio_index_derivative,
            index_ratio_parameter_derivative,
        } => {
            let lhs: Vec<_> = proof
                .coefficients
                .iter()
                .zip(parameter_derivatives)
                .map(|(c, derivative)| {
                    binary(
                        &identity.function(c),
                        "*",
                        &identity.fraction(derivative.numerator(), derivative.denominator()),
                    )
                })
                .collect();
            let mult_derivative = identity.fraction(
                multiplier_index_derivative.numerator(),
                multiplier_index_derivative.denominator(),
            );
            let index_ratio = identity.function(&proof.index_ratio);
            let multiplier = identity.function(&proof.multiplier);
            identity.prove(
                script,
                "symrs_wz_telescoping",
                &env.sum(&lhs),
                &binary(
                    &mult_derivative,
                    "+",
                    &binary(&index_ratio, "*", &multiplier),
                ),
            );

            let mut commute = RationalEquality::new(&env);
            let lhs = commute.fraction(
                parameter_ratio_index_derivative.numerator(),
                parameter_ratio_index_derivative.denominator(),
            );
            let rhs = commute.fraction(
                index_ratio_parameter_derivative.numerator(),
                index_ratio_parameter_derivative.denominator(),
            );
            commute.prove(script, "symrs_wz_ratios_commute", &lhs, &rhs);
        }
    }
    Ok(())
}

struct RationalEquality<'a> {
    env: &'a Environment,
    denominators: BTreeSet<String>,
}

impl<'a> RationalEquality<'a> {
    fn new(env: &'a Environment) -> Self {
        Self {
            env,
            denominators: BTreeSet::new(),
        }
    }

    fn discrete_sum(
        &mut self,
        proof: &WzTelescopingCertificate,
        shifts: &[ReplayFraction],
    ) -> String {
        let (leading, lower) = proof
            .coefficients
            .split_last()
            .expect("replay validated the leading coefficient");
        let unit_shift = proof.parameter_ratio.is_one();
        let mut lhs = String::new();
        let mut sums = 0;
        // Horner form c₀ + r₀ * (c₁ + r₁ * (...)) writes each shift just once.
        for (coefficient, shift) in lower.iter().zip(shifts) {
            if !coefficient.is_zero() {
                lhs.push('(');
                lhs.push_str(&self.function(coefficient));
                lhs.push_str(" + ");
                sums += 1;
            }
            if !unit_shift {
                lhs.push_str(&self.fraction(shift.numerator(), shift.denominator()));
                lhs.push_str(" * ");
            }
        }
        lhs.push_str(&self.function(leading));
        lhs.extend(std::iter::repeat_n(')', sums));
        lhs
    }

    fn function(&mut self, function: &RationalFunction) -> String {
        self.fraction(function.numerator(), function.denominator())
    }

    fn fraction(&mut self, numerator: &Polynomial, polynomial: &Polynomial) -> String {
        let numerator = self.env.polynomial(numerator);
        let mut terms = polynomial.terms();
        if let Some((powers, coefficient)) = terms.next()
            && terms.len() == 0
        {
            let variables = powers
                .iter()
                .zip(polynomial.variables())
                .filter(|(power, _)| **power != 0)
                .map(|(_, symbol)| self.env.variable_name(symbol).to_owned());
            if coefficient.is_one() && powers.iter().all(|&power| power == 0) {
                return numerator;
            }
            // A monomial is nonzero exactly when all its variable factors are nonzero.
            self.denominators.extend(variables);
        } else {
            self.denominators.insert(self.env.polynomial(polynomial));
        }
        binary(&numerator, "/", &self.env.polynomial(polynomial))
    }

    fn prove(self, script: &mut Script, name: &str, lhs: &str, rhs: &str) {
        let assumptions: Vec<_> = self
            .denominators
            .into_iter()
            .enumerate()
            .map(|(i, d)| (format!("h_den{i}"), self.env.nonzero(&d)))
            .collect();
        let goal = self.env.equal(lhs, rhs);
        let theorem = script.theorem(name, &self.env.variable_names(), &assumptions, &goal);
        if assumptions.is_empty() {
            theorem.conclude(Rule::Ring);
        } else {
            let names: Vec<_> = assumptions.into_iter().map(|(id, _)| id).collect();
            theorem.conclude(Rule::Field(&names));
        }
    }
}
