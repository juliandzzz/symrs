//! Exact first-order quantifier elimination by virtual substitution and CAD.

use std::collections::HashMap;

use num_rational::BigRational;
use num_traits::One;
use num_traits::Zero;

use crate::math::solving::rational_inequalities::{
    RationalInequalitySolution, RationalSolutionInterval,
};
use crate::math::solving::real_algebraic::RealAlgebraic;
use crate::{Polynomial, Symbol};

use super::algebraic::sign_at;
use super::cad::{CadCell, CadCellKind, CadTree, decompose};
use super::formula::{Matrix, Quantifier, RealFormula, RelationOp};
use super::limits::{CadLimits, GeometryError, Work};
use super::polynomials::{coefficients, constant_value, degree, support};

pub mod affine;
mod composition;
mod ordering;
pub mod virtual_sub;

use composition::decide_prenex;
pub use ordering::choose_variable_order;
use ordering::order_quantifier_blocks;

/// The exact truth of a sentence and, when available, a decisive sample path.
#[derive(Debug)]
pub struct RealDecision {
    truth: bool,
    evidence: Option<Vec<(Symbol, RealAlgebraic)>>,
}

impl RealDecision {
    /// The truth of the closed formula in the ordered real field.
    pub fn is_true(&self) -> bool {
        self.truth
    }

    /// Whether the closed formula is false in the ordered real field.
    pub fn is_false(&self) -> bool {
        !self.truth
    }

    /// A witness of a true outer existential or counterexample of a false
    /// outer universal. In an alternating prefix the rest of the path is
    /// representative, not a strategy for all the inner quantifiers.
    /// Coordinates follow the formula’s prenex prefix order. Failure to construct a
    /// required sample is a decision error, not a successful decision without evidence.
    pub fn evidence(&self) -> Option<&[(Symbol, RealAlgebraic)]> {
        self.evidence.as_deref()
    }
}

impl RealFormula {
    /// Decides a closed first-order real sentence using default CAD limits.
    ///
    /// # Errors
    ///
    /// Returns an error for an open formula or if exact decision fails.
    pub fn decide(&self) -> Result<RealDecision, GeometryError> {
        self.decide_with_limits(CadLimits::default())
    }

    /// Decides a closed first-order real sentence within the specified limits.
    ///
    /// # Errors
    ///
    /// Returns an error for an open formula, exact-algebra failure, or exhausted limits.
    pub fn decide_with_limits(&self, limits: CadLimits) -> Result<RealDecision, GeometryError> {
        let mut work = Work::new(limits);
        self.validate(&mut work, 0)?;
        if !self.free_variables().is_empty() {
            return Err(GeometryError::OpenFormula);
        }
        let (prefix, matrix) = self.prenex()?;
        decide_prenex(prefix, matrix, &mut work)
    }

    /// Eliminates quantifiers over the reals using default CAD limits.
    ///
    /// # Errors
    ///
    /// Returns an error if exact quantifier elimination fails.
    pub fn eliminate_quantifiers(&self) -> Result<Self, GeometryError> {
        self.eliminate_quantifiers_with_limits(CadLimits::default())
    }

    /// Eliminates quantifiers over the reals within the specified limits.
    ///
    /// # Errors
    ///
    /// Returns an error on exact-algebra failure or exhausted limits.
    pub fn eliminate_quantifiers_with_limits(
        &self,
        limits: CadLimits,
    ) -> Result<Self, GeometryError> {
        let mut work = Work::new(limits);
        self.validate(&mut work, 0)?;
        let (prefix, matrix) = self.prenex()?;
        work.validate_variables(self.free_variables().len().saturating_add(prefix.len()))?;
        eliminate_prenex(prefix, matrix, &mut work).map(Self::from_matrix)
    }

    /// Projects the truth set onto its one free real coordinate.
    ///
    /// The exact result consists of accepted open sectors and section points.
    /// Any free coordinate other than `variable` is an error.
    pub fn solve_real_set(
        &self,
        variable: &Symbol,
        limits: CadLimits,
    ) -> Result<RationalInequalitySolution, GeometryError> {
        let mut work = Work::new(limits);
        self.validate(&mut work, 0)?;
        let free = self.free_variables();
        if let Some(other) = free.iter().find(|it| *it != variable) {
            return Err(GeometryError::MissingVariable(other.clone()));
        }
        let (mut prefix, mut matrix) = self.prenex()?;
        if free.is_empty() {
            let mut solution = RationalInequalitySolution::default();
            if decide_prenex(prefix, matrix, &mut work)?.is_true() {
                solution.intervals.push(RationalSolutionInterval {
                    lower: None,
                    upper: None,
                });
            }
            return Ok(solution);
        }
        work.validate_variables(prefix.len().saturating_add(1))?;
        while let Some(reduced) = eliminate_block_step(&mut prefix, &matrix, &mut work)? {
            matrix = reduced;
        }
        let atoms = Atoms::new(&matrix);
        let tree = atoms.build_tree(vec![variable.clone()], &mut prefix, 0, &mut work)?;
        let cells = tree.root().children();
        let coordinate = |cell: &CadCell| cell.sample()[0].1.clone();
        let mut solution = RationalInequalitySolution::default();
        for (i, cell) in cells.iter().enumerate() {
            if !decide_cell(cell, &prefix, &matrix, &atoms, &mut work)?.0 {
                continue;
            }
            match cell.kind() {
                CadCellKind::Section => solution.points.push(coordinate(cell)),
                CadCellKind::Sector => solution.intervals.push(RationalSolutionInterval {
                    lower: i.checked_sub(1).map(|j| coordinate(&cells[j])),
                    upper: cells.get(i + 1).map(coordinate),
                }),
                CadCellKind::Root => unreachable!("a CAD stack contains only sections and sectors"),
            }
        }
        Ok(solution)
    }
}

/// Decides a closed first-order real sentence using an exact CAD.
pub fn decide_real_sentence(
    formula: &RealFormula,
    limits: CadLimits,
) -> Result<RealDecision, GeometryError> {
    formula.decide_with_limits(limits)
}

/// Returns a quantifier-free formula equivalent over the reals. The CAD path
/// describes the accepted free-coordinate cells by rational polynomial signs.
pub fn eliminate_quantifiers(
    formula: &RealFormula,
    limits: CadLimits,
) -> Result<RealFormula, GeometryError> {
    formula.eliminate_quantifiers_with_limits(limits)
}

/// Apply virtual substitution to linear and quadratic coordinates in the
/// innermost block, then project the nonlinear remainder by local coverings.
/// Both phases share one work budget; a limit is never a reason to retry.
pub fn eliminate_quantifiers_hybrid(
    formula: &RealFormula,
    limits: super::calc::CalcLimits,
) -> Result<RealFormula, GeometryError> {
    let mut work = limits.work();
    let (mut prefix, mut matrix) = super::calc::prepare(formula, &mut work)?;
    while let Some(last) = prefix.last() {
        let mut candidate = None;
        for (i, q) in prefix
            .iter()
            .enumerate()
            .rev()
            .take_while(|(_, q)| std::mem::discriminant(*q) == std::mem::discriminant(last))
        {
            work.step(1)?;
            let mut max_degree = 0;
            matrix
                .atomic_polynomials(&mut |p| max_degree = max_degree.max(degree(p, q.variable())));
            if max_degree <= 2 && candidate.is_none_or(|(best, _)| max_degree < best) {
                candidate = Some((max_degree, i));
            }
        }
        let Some((degree, index)) = candidate else {
            break;
        };
        let q = prefix.remove(index);
        if degree != 0 {
            matrix = virtual_sub::eliminate_low_degree(&q, &matrix, &mut work)?;
            matrix.validate(&mut work, 0)?;
        }
    }
    super::calc::eliminate(prefix, matrix, &mut work).map(RealFormula::from_matrix)
}

fn decide_component(
    prefix: Vec<Quantifier>,
    matrix: &Matrix,
    evidence_for: Option<bool>,
    work: &mut Work,
) -> Result<RealDecision, GeometryError> {
    let _span = tracing::debug_span!(target: "symrs::real_geometry", "decide_component", quantifiers = prefix.len()).entered();
    let mut reduced_prefix = prefix.clone();
    let mut reduced_matrix = matrix.clone();
    while let Some(next) = eliminate_block_step(&mut reduced_prefix, &reduced_matrix, work)? {
        reduced_matrix = next;
    }
    if reduced_prefix.len() == prefix.len() {
        return decide_via_cad(prefix, matrix, evidence_for, work);
    }
    let truth = match reduced_matrix {
        Matrix::Constant(value) => value,
        _ => decide_via_cad(reduced_prefix, &reduced_matrix, None, work)?.truth,
    };
    if evidence_for != Some(truth) || !prefix.iter().any(|q| needs_evidence(q, truth)) {
        return Ok(RealDecision {
            truth,
            evidence: None,
        });
    }

    // A single exact sample can certify a whole block, never an alternating prefix.
    // In particular, monomial nonvanishing needs no sign-invariant decomposition.
    if prefix.iter().all(|q| needs_evidence(q, truth)) {
        let pinned = pinned_rational_values(matrix, truth);
        for default_value in [BigRational::zero(), BigRational::one()] {
            let fallback =
                RealAlgebraic::from_rational_with_limits(default_value, work.algebraic())?;
            let sample: Vec<_> = prefix
                .iter()
                .map(|q| {
                    let coord = match pinned.get(q.variable()) {
                        Some(value) => RealAlgebraic::from_rational_with_limits(
                            value.clone(),
                            work.algebraic(),
                        )?,
                        None => fallback.clone(),
                    };
                    Ok((q.variable().clone(), coord))
                })
                .collect::<Result<_, GeometryError>>()?;
            if matrix.evaluate_atoms(&mut |p| sign_at(p, &sample, work))? == truth {
                return Ok(RealDecision {
                    truth,
                    evidence: Some(sample),
                });
            }
        }
    }
    decide_via_cad(prefix, matrix, evidence_for, work)
}

fn needs_evidence(quantifier: &Quantifier, truth: bool) -> bool {
    matches!(quantifier, Quantifier::Exists(_)) == truth
}

fn pinned_rational_values(matrix: &Matrix, truth: bool) -> HashMap<Symbol, BigRational> {
    let mut pinned = HashMap::new();
    collect_pinned_values(matrix, truth, &mut pinned);
    pinned
}

fn collect_pinned_values(matrix: &Matrix, truth: bool, out: &mut HashMap<Symbol, BigRational>) {
    match (truth, matrix) {
        (true, Matrix::And(terms)) | (false, Matrix::Or(terms)) => {
            for term in terms {
                collect_pinned_values(term, truth, out);
            }
        }
        (_, Matrix::Atom(atom)) => {
            let expected = if truth {
                RelationOp::Eq
            } else {
                RelationOp::Ne
            };
            if atom.relation() != expected {
                return;
            }
            let vars = support(atom.polynomial());
            if vars.len() != 1 {
                return;
            }
            let var = vars.into_iter().next().expect("single variable");
            if degree(atom.polynomial(), &var) != 1 {
                return;
            }
            let coeffs = coefficients(atom.polynomial(), &var);
            let Some(slope) = coeffs.get(&1).and_then(constant_value) else {
                return;
            };
            if slope.is_zero() {
                return;
            }
            let intercept = coeffs
                .get(&0)
                .and_then(constant_value)
                .unwrap_or_else(BigRational::zero);
            out.entry(var).or_insert(-intercept / slope);
        }
        _ => {}
    }
}

fn decide_via_cad(
    mut prefix: Vec<Quantifier>,
    matrix: &Matrix,
    evidence_for: Option<bool>,
    work: &mut Work,
) -> Result<RealDecision, GeometryError> {
    let _span = tracing::debug_span!(target: "symrs::real_geometry", "decide_via_cad", quantifiers = prefix.len()).entered();
    let atoms = Atoms::new(matrix);
    let tree = atoms.build_tree(Vec::new(), &mut prefix, 0, work)?;
    let (truth, path) = decide_cell(tree.root(), &prefix, matrix, &atoms, work)?;
    Ok(RealDecision {
        truth,
        evidence: (evidence_for == Some(truth)).then(|| path.sample().to_vec()),
    })
}

fn eliminate_block_step(
    prefix: &mut Vec<Quantifier>,
    matrix: &Matrix,
    work: &mut Work,
) -> Result<Option<Matrix>, GeometryError> {
    crate::check_cancelled()?;
    let Some(last) = prefix.last() else {
        return Ok(None);
    };
    let last_disc = std::mem::discriminant(last);
    let block_start = prefix
        .iter()
        .rposition(|q| std::mem::discriminant(q) != last_disc)
        .map_or(0, |index| index + 1);
    let free = matrix.free_variables();
    for index in (block_start..prefix.len()).rev() {
        if !free.contains(prefix[index].variable()) {
            prefix.remove(index);
            return Ok(Some(matrix.clone()));
        }
    }
    for index in (block_start..prefix.len()).rev() {
        crate::check_cancelled()?;
        if let Some(reduced) = virtual_sub::eliminate(&prefix[index], matrix, work)? {
            reduced.validate(work, 0)?;
            prefix.remove(index);
            return Ok(Some(reduced));
        }
    }
    Ok(None)
}

pub(super) fn eliminate_prenex(
    mut prefix: Vec<Quantifier>,
    mut matrix: Matrix,
    work: &mut Work,
) -> Result<Matrix, GeometryError> {
    while let Some(reduced) = eliminate_block_step(&mut prefix, &matrix, work)? {
        matrix = reduced;
    }
    if prefix.is_empty() {
        return Ok(matrix);
    }
    let mut free = matrix.free_variables();
    prefix.retain(|q| free.remove(q.variable()));
    if prefix.is_empty() {
        return Ok(matrix);
    }
    let free_count = free.len();
    let atoms = Atoms::new(&matrix);
    let tree = atoms.build_tree(free.into_iter().collect(), &mut prefix, free_count, work)?;
    Description {
        tree: &tree,
        prefix: &prefix,
        matrix: &matrix,
        atoms: &atoms,
    }
    .describe(tree.root(), free_count, work)
}

struct Atoms {
    polynomials: Vec<Polynomial>,
    indices: HashMap<Polynomial, usize>,
}

impl Atoms {
    fn new(matrix: &Matrix) -> Self {
        let mut polynomials = Vec::new();
        let mut indices = HashMap::new();
        matrix.atomic_polynomials(&mut |polynomial| {
            indices.entry(polynomial.clone()).or_insert_with(|| {
                polynomials.push(polynomial.clone());
                polynomials.len() - 1
            });
        });
        Self {
            polynomials,
            indices,
        }
    }

    fn build_tree(
        &self,
        mut order: Vec<Symbol>,
        prefix: &mut [Quantifier],
        describing_depth: usize,
        work: &mut Work,
    ) -> Result<CadTree, GeometryError> {
        work.validate_variables(order.len().saturating_add(prefix.len()))?;
        order_quantifier_blocks(&self.polynomials, prefix);
        order.extend(prefix.iter().map(|q| q.variable().clone()));
        decompose(&self.polynomials, &order, describing_depth, work)
    }

    fn evaluate(&self, matrix: &Matrix, cell: &CadCell) -> Result<bool, GeometryError> {
        matrix.evaluate_atoms(&mut |polynomial| {
            Ok(cell.sign_table()[self.indices[polynomial]]
                .expect("full sample has every input sign"))
        })
    }
}

fn decide_cell<'a>(
    cell: &'a CadCell,
    prefix: &[Quantifier],
    matrix: &Matrix,
    atoms: &Atoms,
    work: &mut Work,
) -> Result<(bool, &'a CadCell), GeometryError> {
    let mut path = cell;
    let mut levels = Vec::new();
    loop {
        work.step(1)?;
        if let Some(quantifier) = prefix.get(levels.len()) {
            let want = matches!(quantifier, Quantifier::Exists(_));
            let mut children = path.children().iter();
            path = children
                .next()
                .ok_or(GeometryError::Invariant("empty quantified stack"))?;
            levels.push((want, children));
            continue;
        }
        // A decisive child short-circuits its quantifier. Otherwise, try the next
        // sibling, keeping the final leaf as evidence if the stack is exhausted.
        let truth = atoms.evaluate(matrix, path)?;
        loop {
            let Some((want, children)) = levels.last_mut() else {
                return Ok((truth, path));
            };
            if truth != *want
                && let Some(next) = children.next()
            {
                path = next;
                break;
            }
            levels.pop();
        }
    }
}

struct Description<'a> {
    tree: &'a CadTree,
    prefix: &'a [Quantifier],
    matrix: &'a Matrix,
    atoms: &'a Atoms,
}

impl Description<'_> {
    fn describe(
        &self,
        cell: &CadCell,
        free: usize,
        work: &mut Work,
    ) -> Result<Matrix, GeometryError> {
        let mut pending = vec![(cell, free, false)];
        let mut results = Vec::new();
        while let Some((cell, remaining, visited)) = pending.pop() {
            if visited {
                let children = results.split_off(results.len() - cell.children().len());
                results.push(self.combine(cell, children, work)?);
                continue;
            }
            work.step(1)?;
            if remaining == 0 {
                let (truth, _) = decide_cell(cell, self.prefix, self.matrix, self.atoms, work)?;
                results.push(Matrix::Constant(truth));
            } else {
                pending.push((cell, remaining, true));
                pending.extend(
                    cell.children()
                        .iter()
                        .rev()
                        .map(|child| (child, remaining - 1, false)),
                );
            }
        }
        Ok(results.pop().expect("root has a description"))
    }

    fn combine(
        &self,
        cell: &CadCell,
        descriptions: Vec<Matrix>,
        work: &mut Work,
    ) -> Result<Matrix, GeometryError> {
        if descriptions.windows(2).all(|pair| pair[0] == pair[1]) {
            return Ok(descriptions.into_iter().next().expect("nonempty CAD stack"));
        }
        let signatures: Vec<Vec<_>> = cell
            .children()
            .iter()
            .map(|child| self.tree.signature(child).collect())
            .collect();
        super::formula::describe_stack(&signatures, &descriptions, work)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cmp::Ordering;

    #[test]
    fn decision_evidence_keeps_the_original_prefix_order() {
        use crate::Expr;

        let [x, y] = ["x", "y"].map(Symbol::new);
        let equation = Polynomial::from_expr(&Expr::add([
            Expr::symbol(x.name()),
            Expr::pow(Expr::symbol(y.name()), 2).unwrap(),
        ]))
        .unwrap();
        let formula = RealFormula::Exists(
            x.clone(),
            Box::new(RealFormula::Exists(
                y.clone(),
                Box::new(RealFormula::atom(equation, RelationOp::Eq)),
            )),
        );
        let decision = decide_real_sentence(&formula, CadLimits::default()).unwrap();
        assert!(decision.is_true());
        assert_eq!(
            decision
                .evidence()
                .unwrap()
                .iter()
                .map(|(v, _)| v)
                .collect::<Vec<_>>(),
            [&x, &y]
        );
    }
    use crate::Expr;
    use num_rational::BigRational;

    #[test]
    fn qe_keeps_free_coordinates_outside_the_reordered_block() {
        let [a, y, z] = ["a", "y", "z"].map(Expr::symbol);
        let region = Polynomial::from_expr(&Expr::add([
            Expr::pow(y, 4).unwrap(),
            Expr::pow(z.clone(), 4).unwrap(),
            Expr::mul([Expr::integer(-1), a]),
        ]))
        .unwrap();
        let matrix = RealFormula::And(vec![
            RealFormula::atom(region, RelationOp::Eq),
            RealFormula::atom(Polynomial::from_expr(&z).unwrap(), RelationOp::Gt),
        ]);
        let sentence = RealFormula::Exists(
            Symbol::new("y"),
            Box::new(RealFormula::Exists(Symbol::new("z"), Box::new(matrix))),
        );
        let limits = CadLimits::default();
        let result = eliminate_quantifiers(&sentence, limits).unwrap();
        for (value, expected) in [(-1, false), (0, false), (1, true)] {
            let exact =
                RealAlgebraic::from_rational(BigRational::from_integer(value.into())).unwrap();
            assert_eq!(
                result
                    .evaluate(&[(Symbol::new("a"), exact)], limits)
                    .unwrap(),
                expected
            );
        }
    }

    #[test]
    fn qe_rejects_conflicting_descriptions_with_identical_full_signatures() {
        let polynomial = Polynomial::one();
        let signatures = [
            vec![(&polynomial, Ordering::Greater)],
            vec![(&polynomial, Ordering::Greater)],
        ];
        let descriptions = [Matrix::Constant(true), Matrix::Constant(false)];
        let mut work = Work::new(CadLimits::default());
        assert!(matches!(
            super::super::formula::describe_stack(&signatures, &descriptions, &mut work),
            Err(GeometryError::Invariant(_))
        ));
    }

    #[test]
    fn decides_three_var_radical_squared_universal_inequality_via_virtual_substitution() {
        let w = Expr::symbol("w");
        let t = Expr::symbol("t");
        let q = Expr::symbol("q");
        let w2 = Expr::pow(w.clone(), 2).unwrap();
        let t2 = Expr::pow(t.clone(), 2).unwrap();
        let q2 = Expr::pow(q.clone(), 2).unwrap();
        let one = Expr::integer(1);
        let w2_m_1 = Expr::add([w2.clone(), Expr::integer(-1)]);
        let one_m_t2 = Expr::add([one.clone(), Expr::mul([Expr::integer(-1), t2])]);
        let one_m_t = Expr::add([one.clone(), Expr::mul([Expr::integer(-1), t.clone()])]);
        let rhs_eq = Expr::add([one.clone(), Expr::mul([one_m_t2, w2_m_1.clone()])]);
        let lhs_ineq = Expr::mul([
            Expr::integer(2),
            Expr::add([
                w2.clone(),
                Expr::mul([Expr::integer(-1), t.clone(), w2_m_1.clone()]),
                Expr::mul([Expr::integer(-1), w.clone(), q.clone()]),
            ]),
        ]);
        let rhs_ineq = Expr::mul([w2.clone(), w2_m_1, Expr::pow(one_m_t, 2).unwrap()]);
        let premise = RealFormula::And(vec![
            RealFormula::expr_ge(&w, &one).unwrap(),
            RealFormula::expr_ge(&t, &Expr::integer(0)).unwrap(),
            RealFormula::expr_le(&t, &one).unwrap(),
            RealFormula::expr_ge(&q, &Expr::integer(0)).unwrap(),
            RealFormula::expr_eq(&Expr::mul([w2, q2]), &rhs_eq).unwrap(),
        ]);
        let body = RealFormula::Or(vec![
            !premise,
            RealFormula::expr_le(&lhs_ineq, &rhs_ineq).unwrap(),
        ]);
        let sentence = RealFormula::ForAll(
            Symbol::new("w"),
            Box::new(RealFormula::ForAll(
                Symbol::new("t"),
                Box::new(RealFormula::ForAll(Symbol::new("q"), Box::new(body))),
            )),
        );
        let decision = sentence
            .decide()
            .expect("3-var radical inequality should decide cleanly");
        assert!(decision.is_true());
    }

    #[test]
    fn solve_real_set_projects_quantified_fibers_and_handles_closed_formulas() {
        use crate::Expr;

        let [x, t] = ["x", "t"].map(Symbol::new);
        let coordinate = Expr::symbol("x");
        let witness = Expr::symbol("t");
        let atom =
            |expr, relation| RealFormula::atom(Polynomial::from_expr(&expr).unwrap(), relation);
        let witness_domain = RealFormula::and_all([
            atom(witness.clone(), RelationOp::Ge),
            atom(witness.clone() - Expr::integer(1), RelationOp::Le),
        ]);
        let equality = atom(Expr::pow(witness, 5).unwrap() - coordinate, RelationOp::Eq);
        let formula = RealFormula::exists(t.clone(), witness_domain & equality);
        let limits = CadLimits::default();
        let result = formula.solve_real_set(&x, limits).unwrap();
        assert_eq!(result.intervals.len(), 1);
        assert_eq!(result.points.len(), 2);
        for (root, endpoint) in result.points.iter().zip([0, 1]) {
            assert!(
                root.equals(
                    &RealAlgebraic::from_rational(num_rational::BigRational::from_integer(
                        endpoint.into()
                    ))
                    .unwrap()
                )
                .unwrap()
            );
        }
        assert!(matches!(
            formula.solve_real_set(&t, limits),
            Err(GeometryError::MissingVariable(variable)) if variable == x
        ));

        let closed = RealFormula::exists(x.clone(), atom(Expr::symbol("x"), RelationOp::Eq));
        let result = closed.solve_real_set(&x, limits).unwrap();
        assert!(result.points.is_empty());
        let [whole_line] = result.intervals.as_slice() else {
            panic!("a true closed formula denotes the whole line");
        };
        assert!(whole_line.lower.is_none() && whole_line.upper.is_none());
    }
}
