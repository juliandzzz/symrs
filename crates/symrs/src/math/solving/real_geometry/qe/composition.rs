//! Decide independent parts of a closed sentence before constructing their Cartesian CAD.

use std::collections::{HashMap, HashSet};

use num_rational::BigRational;
use num_traits::Zero;

use super::{
    GeometryError, Matrix, Quantifier, RealAlgebraic, RealDecision, Symbol, Work, decide_component,
};

pub(super) fn decide_prenex(
    prefix: Vec<Quantifier>,
    matrix: Matrix,
    work: &mut Work,
) -> Result<RealDecision, GeometryError> {
    let _span = tracing::debug_span!(target: "symrs::real_geometry", "decide_prenex", quantifiers = prefix.len()).entered();
    work.validate_variables(prefix.len())?;
    let mut decision = Composition {
        positions: prefix
            .iter()
            .enumerate()
            .map(|(i, q)| (q.variable(), i))
            .collect(),
        prefix: &prefix,
        sample: HashMap::new(),
    };
    let reduced = decision.reduce(matrix, &HashSet::new(), work)?;
    let truth = decision.solve(reduced, work)?;
    let evidence = if decision.evidence_for() == Some(truth) {
        Some(decision.path(work)?)
    } else {
        None
    };
    tracing::debug!(target: "symrs::real_geometry", quantifiers = prefix.len(), truth, "decision complete");
    Ok(RealDecision { truth, evidence })
}

struct Composition<'a> {
    prefix: &'a [Quantifier],
    positions: HashMap<&'a Symbol, usize>,
    sample: HashMap<Symbol, RealAlgebraic>,
}

impl Composition<'_> {
    // The matrix is in negation normal form. In any monotone context, a block
    // whose variables occur nowhere else can be replaced by its quantified truth.
    // Its binders retain their relative order even across alternating blocks.
    fn reduce(
        &mut self,
        matrix: Matrix,
        outside: &HashSet<Symbol>,
        work: &mut Work,
    ) -> Result<Matrix, GeometryError> {
        let disjunction = matches!(matrix, Matrix::Or(_));
        let (Matrix::And(terms) | Matrix::Or(terms)) = matrix else {
            return Ok(matrix);
        };
        let (groups, shared) = partition(terms, outside, work)?;
        let mut residual = Vec::new();
        for group in groups {
            let mut reduced = Vec::new();
            for term in group.terms {
                let term = self.reduce(term, &shared, work)?;
                if term == Matrix::Constant(disjunction) {
                    return Ok(term);
                }
                reduced.push(term);
            }
            if group.open {
                residual.extend(reduced);
            } else if self.solve(Matrix::junction(reduced, disjunction), work)? == disjunction {
                return Ok(Matrix::Constant(disjunction));
            }
        }
        Ok(Matrix::junction(residual, disjunction))
    }

    fn solve(&mut self, matrix: Matrix, work: &mut Work) -> Result<bool, GeometryError> {
        if let Matrix::Constant(value) = matrix {
            return Ok(value);
        }
        let mut positions: Vec<_> = matrix
            .free_variables()
            .iter()
            .map(|v| self.positions[v])
            .collect();
        positions.sort_unstable();
        let prefix = positions
            .into_iter()
            .map(|i| self.prefix[i].clone())
            .collect();
        let decision = decide_component(prefix, &matrix, self.evidence_for(), work)?;
        if let Some(sample) = decision.evidence {
            self.sample.extend(sample);
        }
        Ok(decision.truth)
    }

    fn evidence_for(&self) -> Option<bool> {
        self.prefix
            .first()
            .map(|q| matches!(q, Quantifier::Exists(_)))
    }

    // Skipped or vacuous binders cannot affect a decisive path. Any real value
    // also works for a uniformly universal true or existential false component.
    fn path(mut self, work: &Work) -> Result<Vec<(Symbol, RealAlgebraic)>, GeometryError> {
        self.prefix
            .iter()
            .map(|q| {
                crate::check_cancelled()?;
                let variable = q.variable();
                let value = match self.sample.remove(variable) {
                    Some(value) => value,
                    None => RealAlgebraic::from_rational_with_limits(
                        BigRational::zero(),
                        work.algebraic(),
                    )?,
                };
                Ok((variable.clone(), value))
            })
            .collect()
    }
}

#[derive(Default)]
struct Group {
    terms: Vec<Matrix>,
    open: bool,
}

// Group siblings by transitive variable overlap, preserving first-occurrence
// order for short-circuiting. A variable shared with a sibling is outside that
// child, but not necessarily outside the group.
fn partition(
    terms: Vec<Matrix>,
    outside: &HashSet<Symbol>,
    work: &mut Work,
) -> Result<(Vec<Group>, HashSet<Symbol>), GeometryError> {
    let mut shared = HashSet::new();
    let mut previous = HashMap::new();
    let mut edges = vec![Vec::new(); terms.len()];
    let mut open = vec![false; terms.len()];
    for (i, term) in terms.iter().enumerate() {
        work.step(1)?;
        for variable in term.free_variables() {
            let external = outside.contains(&variable);
            open[i] |= external;
            if let Some(j) = previous.insert(variable.clone(), i) {
                edges[i].push(j);
                edges[j].push(i);
                shared.insert(variable);
            } else if external {
                shared.insert(variable);
            }
        }
    }
    let mut groups = Vec::new();
    let mut labels = vec![None; terms.len()];
    for (i, term) in terms.into_iter().enumerate() {
        let label = labels[i].unwrap_or_else(|| {
            let label = groups.len();
            groups.push(Group::default());
            let mut pending = vec![i];
            while let Some(node) = pending.pop() {
                if labels[node].replace(label).is_none() {
                    pending.extend(&edges[node]);
                }
            }
            label
        });
        groups[label].open |= open[i];
        groups[label].terms.push(term);
    }
    Ok((groups, shared))
}
