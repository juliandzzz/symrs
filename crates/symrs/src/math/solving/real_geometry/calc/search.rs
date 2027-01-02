//! A proof at a point consists of a local label and polynomials whose
//! valuation-invariant cell transports that label to neighboring fibers.

use super::super::algebraic::sign_at;
use super::super::formula::{Matrix, describe_stack};
use super::super::lifting::{sector_sample, stack_roots};
use super::super::limits::{GeometryError, Work};
use super::super::polynomials::{degree, dense, from_terms};
use super::super::projection::{ProjectionLevel, project_level};
use super::super::sturm_habicht::{coefficients_vary, positive_root_count};
use super::cover::{Cell, Cover};
use super::plan::{Partial, Plan, choose};
use crate::math::solving::real_algebraic::RealAlgebraic;
use crate::{Polynomial, Symbol};
use num_integer::Integer;
use num_traits::Zero;
use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Scope {
    Model,
    Parameter,
    Quantified { exists: bool },
}

impl Scope {
    fn decisive(self, label: &Matrix) -> bool {
        match self {
            Self::Model => *label == Matrix::Constant(true),
            Self::Parameter => false,
            Self::Quantified { exists } => *label == Matrix::Constant(exists),
        }
    }
}

struct Proof {
    label: Matrix,
    support: Vec<Polynomial>,
}

pub(super) struct Search<'a> {
    work: &'a mut Work,
    point: Vec<(Symbol, RealAlgebraic)>,
    model: Vec<(Symbol, RealAlgebraic)>,
}

impl<'a> Search<'a> {
    pub(super) fn new(work: &'a mut Work) -> Self {
        Self {
            work,
            point: vec![],
            model: vec![],
        }
    }

    pub(super) fn run(
        &mut self,
        plan: &Plan,
        scope: Scope,
        variables: &[Symbol],
    ) -> Result<Matrix, GeometryError> {
        Ok(self.search(plan, scope, variables)?.label)
    }

    pub(super) fn complete_model(
        self,
        variables: &[Symbol],
    ) -> Result<Vec<(Symbol, RealAlgebraic)>, GeometryError> {
        let mut assigned: HashMap<_, _> = self.model.into_iter().collect();
        variables
            .iter()
            .map(|v| {
                let value = match assigned.remove(v) {
                    Some(value) => value,
                    None => RealAlgebraic::from_rational_with_limits(
                        Zero::zero(),
                        self.work.algebraic(),
                    )?,
                };
                Ok((v.clone(), value))
            })
            .collect()
    }

    fn search(
        &mut self,
        plan: &Plan,
        scope: Scope,
        variables: &[Symbol],
    ) -> Result<Proof, GeometryError> {
        self.work.step(1)?;
        match plan.inspect(&self.point, self.work)? {
            Partial::Known(value, reason) => {
                if value && scope == Scope::Model {
                    self.model.clone_from(&self.point);
                }
                Ok(Proof {
                    label: Matrix::Constant(value),
                    support: reason.into_iter().cloned().collect(),
                })
            }
            Partial::Open(active) => match choose(&active, variables, &self.point, self.work)? {
                Some(variable) => self.fiber(plan, scope, variables, &variable),
                None => self.resolve(plan),
            },
        }
    }

    // All relevant variables of the enclosing block have been assigned.
    // A decisive Boolean child suffices; otherwise intersect the local cells.
    fn resolve(&mut self, plan: &Plan) -> Result<Proof, GeometryError> {
        match plan {
            Plan::Block {
                exists,
                variables,
                body,
            } => self.search(body, Scope::Quantified { exists: *exists }, variables),
            Plan::Junction { any, terms } => {
                let mut support = Vec::new();
                for term in terms {
                    let result = self.search(term, Scope::Parameter, &[])?;
                    if result.label == Matrix::Constant(*any) {
                        return Ok(result);
                    }
                    support.extend(result.support);
                }
                Ok(Proof {
                    label: Matrix::Constant(!any),
                    support,
                })
            }
            _ => Err(GeometryError::Invariant("unassigned covering atom")),
        }
    }

    fn fiber(
        &mut self,
        plan: &Plan,
        scope: Scope,
        variables: &[Symbol],
        variable: &Symbol,
    ) -> Result<Proof, GeometryError> {
        let mut cover = Cover::new();
        let mut roots = HashMap::new();
        while let Some(value) = cover.sample(self.work.algebraic())? {
            self.work.add_cells(1)?;
            self.point.push((variable.clone(), value));
            let result = self.search(plan, scope, variables)?;
            let (_, value) = self.point.pop().expect("fiber has a coordinate");
            if scope.decisive(&result.label) {
                if scope == Scope::Model {
                    return Ok(result);
                }
                return self.generalize(variable, result);
            }
            let active: Vec<_> = result
                .support
                .iter()
                .filter(|p| degree(p, variable) > 0)
                .collect();
            if active.is_empty() {
                return Ok(result);
            }
            for &p in &active {
                if !roots.contains_key(p) {
                    let cuts = if root_free_power(p, self.work)? {
                        Vec::new()
                    } else {
                        stack_roots(std::slice::from_ref(p), variable, &self.point, self.work)?
                            .roots
                    };
                    roots.insert(p.clone(), cuts);
                }
            }
            let cell = Cell::around(
                &value,
                active.into_iter().map(|p| roots[p].as_slice()),
                self.work.algebraic(),
            )?;
            cover.ban(cell.clone(), (cell, result), self.work.algebraic())?;
        }
        let mut support = Vec::new();
        let mut labels = Vec::new();
        for (cell, proof) in cover.into_minimal_cover()? {
            self.work.step(1)?;
            support.extend(proof.support);
            labels.push((cell, proof.label));
        }
        if labels.windows(2).all(|pair| pair[0].1 == pair[1].1) {
            let (_, label) = labels.pop().expect("a cover is nonempty");
            return self.generalize(variable, Proof { label, support });
        }
        // Refine only this mixed parameter stack for a Thom encoding. The
        // original labels already decide the entire fiber; no recursive call
        // is needed for additional roots of derivatives.
        let (level, support) = self.project(variable, support, true)?;
        let label = self.describe(variable, &level, &labels)?;
        Ok(Proof { label, support })
    }

    fn generalize(&mut self, variable: &Symbol, mut proof: Proof) -> Result<Proof, GeometryError> {
        if self.point.is_empty() {
            proof.support.clear();
        } else if proof
            .support
            .iter()
            .any(|p| p.variables().len() > 1 && degree(p, variable) > 0)
        {
            proof.support = self.project(variable, proof.support, false)?.1;
        } else {
            // A purely univariate stack has the same sections over every base point.
            proof.support.retain(|p| degree(p, variable) == 0);
        }
        Ok(proof)
    }

    fn project(
        &mut self,
        variable: &Symbol,
        mut support: Vec<Polynomial>,
        describe: bool,
    ) -> Result<(ProjectionLevel, Vec<Polynomial>), GeometryError> {
        let mut seen = HashSet::new();
        support.retain(|p| seen.insert(p.clone()));
        let order: Vec<_> = self
            .point
            .iter()
            .map(|(x, _)| x.clone())
            .chain([variable.clone()])
            .collect();
        project_level(support, &order, describe, self.work)
    }

    fn describe(
        &mut self,
        variable: &Symbol,
        level: &ProjectionLevel,
        labels: &[(Cell, Matrix)],
    ) -> Result<Matrix, GeometryError> {
        let stack = stack_roots(level.basis(), variable, &self.point, self.work)?;
        let width = stack.roots.len().saturating_mul(2).saturating_add(1);
        self.work.add_cells(width)?;
        let mut signatures = Vec::with_capacity(width);
        let mut descriptions = Vec::with_capacity(width);
        for position in 0..width {
            let i = position / 2;
            let value = if position.is_multiple_of(2) {
                let left = i.checked_sub(1).map(|j| &stack.roots[j]);
                sector_sample(left, stack.roots.get(i), self.work)?
            } else {
                stack.roots[i].clone()
            };
            let mut matching = None;
            for (cell, label) in labels {
                self.work.step(1)?;
                if cell.contains(&value, self.work.algebraic())? {
                    matching = Some(label.clone());
                    break;
                }
            }
            descriptions
                .push(matching.ok_or(GeometryError::Invariant("gap in parameter covering"))?);
            self.point.push((variable.clone(), value));
            let mut signature = Vec::new();
            for p in level.signature() {
                signature.push((p, sign_at(p, &self.point, self.work)?));
            }
            signatures.push(signature);
            self.point.pop();
        }
        describe_stack(&signatures, &descriptions, self.work)
    }
}

// For p(x)=q(x^k), k even, the whole line maps onto [0,+∞). A
// coefficient-sign certificate or one positive-root count in the compressed
// degree can therefore discharge a conflict without isolating any roots.
fn root_free_power(p: &Polynomial, work: &mut Work) -> Result<bool, GeometryError> {
    let [variable] = p.variables() else {
        return Ok(false);
    };
    let mut stride = 0u32;
    let mut constant = false;
    for (powers, _) in p.terms() {
        if !powers[0].is_multiple_of(2) {
            return Ok(false);
        }
        constant |= powers[0] == 0;
        stride = stride.gcd(&powers[0]);
    }
    if !constant || stride == 0 {
        return Ok(false);
    }
    work.step(p.term_count())?;
    if !coefficients_vary(p.terms().map(|(_, c)| c)) {
        return Ok(true);
    }
    let compressed = from_terms(
        [variable.clone()],
        p.terms()
            .map(|(powers, c)| ([powers[0] / stride], c.clone())),
    );
    Ok(positive_root_count(&dense(&compressed, variable, work)?, work)? == 0)
}
