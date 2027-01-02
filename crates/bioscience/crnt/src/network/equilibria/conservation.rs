//! Affine charts of stoichiometric compatibility classes.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use num_rational::BigRational;
use num_traits::Zero;
use symrs::math::{RealAlgebraicLimits, SymbolicMatrixLimits};
use symrs::real_geometry::formula::{RealFormula, RelationOp};
use symrs::{Expr, Polynomial, RationalFunction, RealAlgebraic, Symbol};
use symrs_core::{check_cancelled, substitute};

use crate::{CrntError, Result, require_positive};

use super::{SteadyStateSystem, affine, difference};

/// The rank-many independent concentration coordinates, their ODEs, and the
/// unique affine reconstruction of every remaining concentration at fixed totals.
#[derive(Clone, Debug)]
pub struct ConservationChart {
    coordinates: Vec<Symbol>,
    dependent: BTreeMap<Symbol, Polynomial>,
    equations: Vec<Polynomial>,
    rates: BTreeSet<Symbol>,
}

impl SteadyStateSystem {
    /// Restrict the positive equilibrium locus further than the stoichiometric
    /// chart alone. Retain all residual equations and all positivity guards.
    pub(crate) fn equilibrium_chart(
        &self,
        totals: &[Expr],
        parameters: &BTreeMap<Symbol, BigRational>,
        limits: SymbolicMatrixLimits,
    ) -> Result<ConservationChart> {
        let mut equations = self.generators(totals)?;
        if !parameters.is_empty() {
            let values = parameters
                .iter()
                .map(|(x, q)| (Expr::from(x), Expr::from_normalized_rational(q.clone())))
                .collect();
            for equation in &mut equations {
                check_cancelled()?;
                *equation = Polynomial::from_expr(&substitute(&equation.to_expr(), &values)?)?;
            }
        }
        let dependent = affine::reconstruction(&equations, &self.concentrations, limits)?;
        let coordinates = self
            .concentrations
            .iter()
            .filter(|x| !dependent.contains_key(*x))
            .cloned()
            .collect();
        let replacements = dependent
            .iter()
            .map(|(x, p)| (Expr::from(x), p.to_expr()))
            .collect();
        let mut residual = Vec::new();
        for equation in equations {
            check_cancelled()?;
            let reduced = Polynomial::from_expr(&substitute(&equation.to_expr(), &replacements)?)?;
            if !reduced.is_zero() {
                residual.push(affine::primitive(&reduced));
            }
        }
        let rates = self
            .rate_parameters
            .iter()
            .filter(|x| !parameters.contains_key(*x))
            .cloned()
            .collect();
        Ok(ConservationChart {
            coordinates,
            dependent,
            equations: residual,
            rates,
        })
    }

    /// Eliminate the conservation laws exactly, in `conservation_forms` order.
    /// Only rate symbols and concentrations are necessarily positive: a total
    /// may be a signed linear combination of concentrations.
    pub fn eliminate_conservation_laws(&self, totals: &[Expr]) -> Result<ConservationChart> {
        self.validate_totals(totals)?;
        // RREF of Nᵀ gives the identity on the pivot coordinates. Each law
        // has one different nonpivot with weight one and no other nonpivots.
        let nonpivots = self
            .concentrations
            .iter()
            .enumerate()
            .filter(|(index, _)| self.pivots.binary_search(index).is_err());
        let mut dependent = BTreeMap::new();
        let mut replacements = HashMap::new();
        for (((_, symbol), form), total) in nonpivots.zip(self.conservation_forms()).zip(totals) {
            check_cancelled()?;
            let x = Expr::symbol(symbol.name());
            let value =
                Polynomial::from_expr(&Expr::add([x.clone(), difference(total.clone(), form)]))?;
            replacements.insert(x, value.to_expr());
            dependent.insert(symbol.clone(), value);
        }
        let mut coordinates = Vec::with_capacity(self.pivots.len());
        let mut equations = Vec::with_capacity(self.pivots.len());
        for &index in &self.pivots {
            check_cancelled()?;
            coordinates.push(self.concentrations[index].clone());
            let ode = &self.odes[index];
            equations.push(if replacements.is_empty() {
                ode.clone()
            } else {
                Polynomial::from_expr(&substitute(&ode.to_expr(), &replacements)?)?
            });
        }
        Ok(ConservationChart {
            coordinates,
            dependent,
            equations,
            rates: self.rate_parameters.clone(),
        })
    }
}

impl ConservationChart {
    /// Independent species in the same order as the reduced equations.
    pub fn coordinates(&self) -> &[Symbol] {
        &self.coordinates
    }

    /// Each dependent concentration as an affine function of coordinates and totals.
    pub fn reconstruction(&self) -> &BTreeMap<Symbol, Polynomial> {
        &self.dependent
    }

    /// The independent components of the mass-action vector field on this class.
    pub fn equations(&self) -> &[Polynomial] {
        &self.equations
    }

    /// Exactly the positive steady states, including positivity of eliminated species.
    pub fn positive_locus(&self) -> Result<RealFormula> {
        let equations = self.equations.iter().cloned().map(RealFormula::eq_zero);
        let guards = self
            .dependent
            .values()
            .map(|p| RealFormula::atom(affine::primitive(p), RelationOp::Gt));
        require_positive(
            equations.chain(guards).collect(),
            self.coordinates.iter().chain(&self.rates),
        )
    }

    /// Pull back multistationarity to two proposed rational graphs in the
    /// independent coordinates. The result is exact for this pair only: its
    /// projection is a sufficient region, not generally the full region.
    /// All variables in graph values remain free, so auxiliary indices can
    /// be fixed for a witness or existentially eliminated by real QE.
    /// Domains are those of the supplied reduced rational functions.
    pub fn rational_pair_locus(
        &self,
        pair: [&HashMap<Symbol, RationalFunction>; 2],
    ) -> Result<RealFormula> {
        let mut clauses = Vec::new();
        for graph in pair {
            if graph.len() != self.coordinates.len()
                || !self.coordinates.iter().all(|x| graph.contains_key(x))
            {
                return Err(CrntError::InvalidBifurcation {
                    reason: "each graph must assign exactly the independent species",
                });
            }
            // Domain guards on the original coordinates must survive any
            // cancellation during substitution into equations or differences.
            for x in &self.coordinates {
                clauses.push(positive(&graph[x])?);
            }
            let pullback =
                |p: &Polynomial| RationalFunction::from_polynomial(p.clone()).substitute(graph);
            for equation in &self.equations {
                check_cancelled()?;
                clauses.push(RealFormula::eq_zero(
                    pullback(equation)?.numerator().clone(),
                ));
            }
            for form in self.dependent.values() {
                check_cancelled()?;
                clauses.push(positive(&pullback(form)?)?);
            }
        }
        let [first, second] = pair;
        let mut different = Vec::new();
        for x in &self.coordinates {
            check_cancelled()?;
            let difference = first[x].sub(&second[x])?;
            different.push(RealFormula::atom(
                difference.numerator().clone(),
                RelationOp::Ne,
            ));
        }
        clauses.push(RealFormula::or_all(different));
        require_positive(clauses, &self.rates)
    }

    /// Reconstruct the full concentration vector from independent coordinates
    /// and exact symbolic totals. This affine map alone does not check the
    /// equilibrium and positivity conditions in [`Self::positive_locus`].
    pub fn reconstruct(
        &self,
        mut state: BTreeMap<Symbol, RealAlgebraic>,
        parameters: &BTreeMap<Symbol, RealAlgebraic>,
        limits: RealAlgebraicLimits,
    ) -> Result<BTreeMap<Symbol, RealAlgebraic>> {
        if state.keys().ne(self.coordinates.iter()) {
            return Err(CrntError::InvalidBifurcation {
                reason: "expected exactly the independent species",
            });
        }
        for (symbol, form) in &self.dependent {
            check_cancelled()?;
            let mut value = RealAlgebraic::from_rational_with_limits(BigRational::zero(), limits)?;
            for (powers, weight) in form.terms() {
                let term = if let Some(i) = powers.iter().position(|&power| power == 1) {
                    let variable = &form.variables()[i];
                    let coordinate = state
                        .get(variable)
                        .or_else(|| parameters.get(variable))
                        .ok_or_else(|| CrntError::MissingValue(variable.clone()))?;
                    coordinate.scale_rational_with_limits(weight, limits)?
                } else {
                    RealAlgebraic::from_rational_with_limits(weight.clone(), limits)?
                };
                value = value.add_with_limits(&term, limits)?;
            }
            state.insert(symbol.clone(), value);
        }
        Ok(state)
    }
}

fn positive(value: &RationalFunction) -> Result<RealFormula> {
    Ok(RealFormula::atom(
        value.numerator().mul(value.denominator())?,
        RelationOp::Gt,
    ))
}
