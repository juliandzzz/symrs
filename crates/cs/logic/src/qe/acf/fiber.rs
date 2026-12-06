//! Exact projection of constructible fibers by guarded univariate GCDs.

use symrs_algebra::polynomial::Polynomial;
use symrs_core::Symbol;

use super::dnf::{self, Literal};
use super::univariate::{Univariate, charge_polynomial};
use super::{AcfFormula, Junction, Reduced, constant_zero};
use crate::{Budget, LogicError};

pub(super) fn project(
    variable: &Symbol,
    matrix: &AcfFormula,
    negate: bool,
    budget: &mut Budget,
) -> Result<Reduced, LogicError> {
    let clauses = dnf::clauses(matrix, negate, budget)?;
    let mut projection = Projection {
        guards: Vec::new(),
        alternatives: Junction::new(true),
        budget,
    };
    for clause in clauses {
        projection.clause(variable, clause)?;
        if projection.alternatives.absorbed {
            break;
        }
    }
    Ok(projection.alternatives.finish())
}

struct Projection<'a> {
    guards: Vec<(Polynomial, bool)>,
    alternatives: Junction,
    budget: &'a mut Budget,
}

impl Projection<'_> {
    fn clause(&mut self, variable: &Symbol, clause: Vec<Literal<'_>>) -> Result<(), LogicError> {
        self.guards.clear();
        let mut equations = Vec::new();
        let mut inequations = Vec::new();
        for Literal {
            polynomial,
            nonzero,
        } in clause
        {
            let univariate = Univariate::split(polynomial, variable, self.budget)?;
            match univariate.degree() {
                None if nonzero => return Ok(()),
                None => {}
                Some(0) => {
                    let constant = univariate.into_coefficients().next().expect("degree zero");
                    if let Some(is_zero) = constant_zero(&constant) {
                        if is_zero == nonzero {
                            return Ok(());
                        }
                    } else {
                        self.guard(constant, nonzero)?;
                    }
                }
                Some(_) if nonzero => inequations.push(univariate),
                Some(_) => equations.push(univariate),
            }
        }
        self.intersect_equations(&Univariate::default(), &equations, &inequations, 1)
    }

    fn intersect_equations(
        &mut self,
        current: &Univariate,
        equations: &[Univariate],
        inequations: &[Univariate],
        depth: usize,
    ) -> Result<(), LogicError> {
        self.budget.depth(depth)?;
        self.budget.tick()?;
        if current.degree() == Some(0) {
            return Ok(());
        }
        let Some((equation, rest)) = equations.split_first() else {
            return self.satisfy_inequations(current, inequations);
        };
        let equation = equation.try_clone(self.budget)?;
        self.degree_cases(equation, |projection, equation| {
            if current.degree().is_none() {
                projection.intersect_equations(equation, rest, inequations, depth + 1)
            } else {
                projection.gcd(current, equation, rest, inequations, depth + 1)
            }
        })
    }

    fn gcd(
        &mut self,
        left: &Univariate,
        right: &Univariate,
        remaining_eqs: &[Univariate],
        inequations: &[Univariate],
        depth: usize,
    ) -> Result<(), LogicError> {
        self.budget.depth(depth)?;
        self.budget.tick()?;
        match right.degree() {
            None => self.intersect_equations(left, remaining_eqs, inequations, depth + 1),
            Some(0) => Ok(()),
            Some(_) => {
                let remainder = left
                    .try_clone(self.budget)?
                    .pseudo_remainder(right, self.budget)?;
                self.degree_cases(remainder, |projection, remainder| {
                    projection.gcd(right, remainder, remaining_eqs, inequations, depth + 1)
                })
            }
        }
    }

    /// Enumerates the possible specialized degrees in descending order.
    /// The callback sees either zero or a polynomial with a certified nonzero LC.
    fn degree_cases(
        &mut self,
        mut polynomial: Univariate,
        mut visit: impl FnMut(&mut Self, &Univariate) -> Result<(), LogicError>,
    ) -> Result<(), LogicError> {
        let checkpoint = self.guards.len();
        while let Some(leading) = polynomial.leading() {
            self.budget.tick()?;
            if constant_zero(leading) == Some(false) {
                break;
            }
            charge_polynomial(leading, self.budget)?;
            self.guard(leading.clone(), true)?;
            visit(self, &polynomial)?;
            self.guards.pop();
            if self.alternatives.absorbed {
                break;
            }
            self.guard(polynomial.pop_leading().expect("nonzero polynomial"), false)?;
        }
        if !self.alternatives.absorbed {
            visit(self, &polynomial)?;
        }
        self.guards.truncate(checkpoint);
        Ok(())
    }

    fn satisfy_inequations(
        &mut self,
        gcd: &Univariate,
        inequations: &[Univariate],
    ) -> Result<(), LogicError> {
        if inequations.is_empty() {
            return self.emit(Reduced::truth(true));
        }
        let test = match gcd.degree() {
            Some(degree) => {
                // The Rabinowitsch lift tH - 1 adjoins the inverse of the
                // inequation product H in K[x]/(G). The localized ring is
                // zero iff H is nilpotent modulo G, equivalently G | H^deg(G).
                // Test that directly instead of constructing the lifted ideal.
                let remainder = gcd.inequation_power_remainder(degree, inequations, self.budget)?;
                self.nonzero_polynomial(remainder.into_coefficients())?
            }
            None => {
                // With no nonzero equation, an infinite field cannot be covered
                // by finitely many zero sets of nonzero univariate polynomials.
                let mut all_nonzero = Junction::new(false);
                for inequation in inequations {
                    let coefficients = inequation.try_clone(self.budget)?.into_coefficients();
                    let test = self.nonzero_polynomial(coefficients)?;
                    all_nonzero.push(test, self.budget)?;
                    if all_nonzero.absorbed {
                        break;
                    }
                }
                all_nonzero.finish()
            }
        };
        self.emit(test)
    }

    fn nonzero_polynomial(
        &mut self,
        coefficients: impl IntoIterator<Item = Polynomial>,
    ) -> Result<Reduced, LogicError> {
        let mut some_nonzero = Junction::new(true);
        for coefficient in coefficients {
            self.budget.tick()?;
            some_nonzero.push(Reduced::atom(coefficient, true), self.budget)?;
            if some_nonzero.absorbed {
                break;
            }
        }
        Ok(some_nonzero.finish())
    }

    fn emit(&mut self, test: Reduced) -> Result<(), LogicError> {
        if matches!(test.formula, AcfFormula::False) {
            return Ok(());
        }
        let mut branch = Junction::new(false);
        for (polynomial, nonzero) in &self.guards {
            charge_polynomial(polynomial, self.budget)?;
            branch.push(Reduced::atom(polynomial.clone(), *nonzero), self.budget)?;
        }
        branch.push(test, self.budget)?;
        self.alternatives.push(branch.finish(), self.budget)
    }

    fn guard(&mut self, polynomial: Polynomial, nonzero: bool) -> Result<(), LogicError> {
        self.budget.nodes(self.guards.len().saturating_add(1))?;
        self.budget.tick()?;
        self.guards.push((polynomial, nonzero));
        Ok(())
    }
}
