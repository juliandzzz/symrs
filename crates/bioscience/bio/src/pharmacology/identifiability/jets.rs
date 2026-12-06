use std::collections::{BTreeSet, HashMap};

use symrs::{Polynomial, RationalFunction, SparseRationalFunctionMatrix, Symbol, diff};

use super::{IdentifiabilityError, IdentifiabilityLimits, RationalOde, Result, check_limit};

/// Generic parameter classification up to a finite ambiguity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LocalIdentifiability {
    LocallyIdentifiable,
    Unidentifiable,
}

/// Exact generic rank for the augmented state and parameter vector.
#[derive(Clone, Debug)]
pub struct LocalAnalysis {
    parameters: Vec<(Symbol, LocalIdentifiability)>,
    pub(super) nullspace: SparseRationalFunctionMatrix,
    jet_order: usize,
}

impl LocalAnalysis {
    /// Rank over the rational function field in states, parameters and known jets.
    pub fn augmented_rank(&self) -> usize {
        self.augmented_dimension() - self.nullspace.columns()
    }

    pub fn augmented_dimension(&self) -> usize {
        self.nullspace.rows()
    }

    /// Highest jet order retained in the rank certificate.
    pub const fn jet_order(&self) -> usize {
        self.jet_order
    }

    /// Classifications in model parameter order, allowing unobserved nuisance states.
    pub fn parameters(&self) -> &[(Symbol, LocalIdentifiability)] {
        &self.parameters
    }
}

impl RationalOde {
    /// Computes generic local identifiability. Full rank alone does not establish
    /// that a parameter is globally unique.
    pub fn analyze_local(&self, limits: IdentifiabilityLimits) -> Result<LocalAnalysis> {
        Ok(self.analyze_jets(&[], Completion::LocalRank, limits)?.local)
    }

    pub(super) fn derivation(&self, limits: IdentifiabilityLimits) -> Derivation<'_> {
        Derivation {
            time: &self.time,
            states: &self.states,
            dynamics: &self.dynamics,
            inputs: &self.inputs,
            ring: &self.ring,
            input_jets: self
                .inputs
                .iter()
                .cloned()
                .enumerate()
                .map(|(i, s)| (s, (i, 0)))
                .collect(),
            work: SymbolicWork::new(limits),
        }
    }

    pub(super) fn analyze_jets(
        &self,
        additional: &[usize],
        completion: Completion,
        limits: IdentifiabilityLimits,
    ) -> Result<JetAnalysis> {
        let variables: Vec<_> = self.augmented_symbols().collect();
        let matrix_limits = limits.matrix;
        check_limit(
            variables.len() > matrix_limits.max_columns,
            "jet matrix columns",
            matrix_limits.max_columns,
        )?;
        let mut current = self.readouts.clone();
        current.extend(
            additional
                .iter()
                .map(|&i| RationalFunction::variable(self.states[i].clone())),
        );
        let mut jets = Vec::new();
        let mut entries = Vec::new();
        let mut last_rank = None;
        let mut derivation = self.derivation(limits);
        for order in 0..=limits.max_jet_order {
            let rows = jets.len().saturating_add(current.len());
            check_limit(
                rows > matrix_limits.max_rows,
                "jet matrix rows",
                matrix_limits.max_rows,
            )?;
            for (row, function) in (jets.len()..rows).zip(&current) {
                let gradient = Gradient::new(function, &mut derivation.work)?;
                for (column, symbol) in variables.iter().enumerate() {
                    let partial = gradient.scaled_partial(symbol, &mut derivation.work)?;
                    if !partial.is_zero() {
                        let limit = matrix_limits
                            .max_input_entries
                            .min(matrix_limits.max_nonzeros);
                        check_limit(entries.len() >= limit, "jet matrix nonzeros", limit)?;
                        entries.push((row, column, RationalFunction::from_polynomial(partial)));
                    }
                }
            }
            let matrix = SparseRationalFunctionMatrix::from_triplets_with_limits(
                rows,
                variables.len(),
                entries.iter().cloned(),
                matrix_limits,
            )?;
            let rank = matrix.rank_with_limits(matrix_limits)?;
            // If consecutive jet fields have equal transcendence degree, the later
            // one is algebraic over the former. Differentiating the separable minimal
            // polynomials of its new generators shows it is closed under D.
            if last_rank == Some(rank)
                || (completion == Completion::LocalRank && rank == variables.len())
            {
                let nullspace = matrix.nullspace_basis_with_limits(matrix_limits)?;
                let prefix_len = jets.len();
                jets.extend(current);
                let mut parameters: Vec<_> = self
                    .parameters
                    .iter()
                    .cloned()
                    .map(|symbol| (symbol, LocalIdentifiability::LocallyIdentifiable))
                    .collect();
                for (coordinate, _, _) in nullspace.iter_nonzero() {
                    if coordinate >= self.states.len() {
                        parameters[coordinate - self.states.len()].1 =
                            LocalIdentifiability::Unidentifiable;
                    }
                }
                return Ok(JetAnalysis {
                    local: LocalAnalysis {
                        parameters,
                        nullspace,
                        jet_order: order,
                    },
                    jets,
                    prefix_len,
                });
            }
            if order == limits.max_jet_order {
                break;
            }
            last_rank = Some(rank);
            let next = current
                .iter()
                .map(|function| derivation.derive(function))
                .collect::<Result<_>>()?;
            jets.extend(current);
            current = next;
        }
        Err(IdentifiabilityError::ResourceLimit {
            resource: "jet order",
            limit: limits.max_jet_order,
        })
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum Completion {
    LocalRank,
    DifferentialField,
}

pub(super) struct JetAnalysis {
    pub(super) local: LocalAnalysis,
    pub(super) jets: Vec<RationalFunction>,
    pub(super) prefix_len: usize,
}

pub(super) struct Derivation<'a> {
    time: &'a Symbol,
    states: &'a [Symbol],
    dynamics: &'a [RationalFunction],
    inputs: &'a [Symbol],
    ring: &'a symrs::math::diffeq::diff_algebra::DifferentialRing,
    input_jets: HashMap<Symbol, (usize, usize)>,
    pub(super) work: SymbolicWork,
}

impl Derivation<'_> {
    pub(super) fn derive(&mut self, value: &RationalFunction) -> Result<RationalFunction> {
        let gradient = Gradient::new(value, &mut self.work)?;
        let mut derivative = RationalFunction::zero();
        for symbol in variables(value) {
            let Some(direction) = self.direction(symbol)? else {
                continue;
            };
            let partial = gradient.scaled_partial(symbol, &mut self.work)?;
            let product = self.work.product(&partial, direction.numerator())?;
            let term = RationalFunction::new(product, direction.denominator().clone())?;
            derivative = self.work.add(&derivative, &term)?;
        }
        if derivative.is_zero() {
            return Ok(derivative);
        }
        let denominator = self
            .work
            .product(value.denominator(), value.denominator())?;
        let denominator = self.work.product(derivative.denominator(), &denominator)?;
        Ok(RationalFunction::new(
            derivative.numerator().clone(),
            denominator,
        )?)
    }

    pub(super) fn input_jet(&mut self, index: usize, order: usize) -> Result<RationalFunction> {
        let coordinate = self.ring.coordinate(&self.inputs[index], &[order])?;
        let symbol = coordinate
            .as_symbol()
            .expect("jet coordinates are symbols")
            .clone();
        self.input_jets.insert(symbol.clone(), (index, order));
        Ok(RationalFunction::variable(symbol))
    }

    fn direction(&mut self, symbol: &Symbol) -> Result<Option<RationalFunction>> {
        if symbol == self.time {
            return Ok(Some(RationalFunction::one()));
        }
        if let Some((index, order)) = self.input_jets.get(symbol).copied() {
            return self.input_jet(index, order + 1).map(Some);
        }
        Ok(self
            .states
            .iter()
            .position(|state| state == symbol)
            .map(|index| self.dynamics[index].clone()))
    }
}

pub(super) struct Gradient<'a> {
    value: &'a RationalFunction,
    numerator: symrs::Expr,
    denominator: symrs::Expr,
}

impl<'a> Gradient<'a> {
    pub(super) fn new(value: &'a RationalFunction, work: &mut SymbolicWork) -> Result<Self> {
        work.polynomial(value.numerator())?;
        work.polynomial(value.denominator())?;
        Ok(Self {
            value,
            numerator: value.numerator().to_expr(),
            denominator: value.denominator().to_expr(),
        })
    }

    /// Numerator of the quotient rule, scaled by the same denominator squared
    /// for each component. This preserves rank and nullspace over the field.
    pub(super) fn scaled_partial(
        &self,
        symbol: &Symbol,
        work: &mut SymbolicWork,
    ) -> Result<Polynomial> {
        let numerator = self.value.numerator();
        let denominator = self.value.denominator();
        let partial = |source: &Polynomial, expression: &symrs::Expr, work: &mut SymbolicWork| {
            if source.variables().binary_search(symbol).is_err() {
                return Ok(Polynomial::zero());
            }
            work.charge(source.term_count())?;
            Ok::<_, IdentifiabilityError>(Polynomial::from_expr(&diff(expression, symbol)?)?)
        };
        let dn = partial(numerator, &self.numerator, work)?;
        let dd = partial(denominator, &self.denominator, work)?;
        let left = work.product(&dn, denominator)?;
        let right = work.product(numerator, &dd)?;
        let result = left - right;
        work.polynomial(&result)?;
        Ok(result)
    }
}

pub(super) struct SymbolicWork {
    limits: IdentifiabilityLimits,
    used: usize,
}

impl SymbolicWork {
    pub(super) const fn new(limits: IdentifiabilityLimits) -> Self {
        Self { limits, used: 0 }
    }

    pub(super) fn polynomial(&self, value: &Polynomial) -> Result<()> {
        let limit = self.limits.max_polynomial_terms;
        check_limit(value.term_count() > limit, "polynomial terms", limit)
    }

    pub(super) fn charge(&mut self, cost: usize) -> Result<()> {
        let limit = self.limits.max_symbolic_work;
        check_limit(cost > limit - self.used, "symbolic work", limit)?;
        self.used += cost;
        Ok(())
    }

    pub(super) fn product(&mut self, a: &Polynomial, b: &Polynomial) -> Result<Polynomial> {
        self.polynomial(a)?;
        self.polynomial(b)?;
        self.charge(a.term_count().saturating_mul(b.term_count()))?;
        let result = a.mul(b)?;
        self.polynomial(&result)?;
        Ok(result)
    }

    pub(super) fn add(
        &mut self,
        a: &RationalFunction,
        b: &RationalFunction,
    ) -> Result<RationalFunction> {
        let product_cost = |left: &Polynomial, right: &Polynomial| {
            left.term_count().saturating_mul(right.term_count())
        };
        self.charge(product_cost(a.numerator(), b.denominator()))?;
        self.charge(product_cost(a.denominator(), b.numerator()))?;
        self.charge(product_cost(a.denominator(), b.denominator()))?;
        let result = a.add(b)?;
        self.polynomial(result.numerator())?;
        self.polynomial(result.denominator())?;
        Ok(result)
    }
}

pub(super) fn variables(value: &RationalFunction) -> BTreeSet<&Symbol> {
    value
        .numerator()
        .variables()
        .iter()
        .chain(value.denominator().variables())
        .collect()
}
