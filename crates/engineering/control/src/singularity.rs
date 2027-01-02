//! Exact Jacobian rank loss on real configurations and its workspace projection.
//!
//! A rectangular Jacobian loses full rank when **all** its maximal minors
//! vanish. Each nonzero minor contributes a union of factor hypersurfaces.
//! The locus is relative to the original domain, not its algebraic closure.

use std::cmp::Ordering;
use std::collections::{BTreeSet, HashMap};

use symrs::math::multivariate_factorization::{
    MultivariateFactorizationLimits, MultivariateFactorizationOutcome,
    MultivariatePolynomialFactorization, factor_multivariate_polynomial_with_limits,
};
use symrs::math::{TrigIdentityGoal, trig_identity};
use symrs::real_geometry::{
    CadLimits, GeometryError,
    cad::{CadCell, CadTree, cylindrical_algebraic_decomposition},
    formula::{PolyConstraint, RealFormula, RelationOp},
    qe::eliminate_quantifiers,
};
use symrs::{
    Expr, ExprView, GroebnerBasis, Polynomial, RationalFunction, Symbol, SymbolicExprMatrix,
    check_cancelled, cos, sin, substitute,
};
use symrs_sparse_ad::ad::sparse_jacobian;
use symrs_verify::smt::{SmtFormula, SmtLimits, SmtResult, SmtUnknown};

use crate::exact::{domain_constraints, matrix_symbols, matrix_with_domain};
use crate::{ControlError, Result};

/// One periodic joint lifted onto the entire unit circle, including the folded pose.
/// Sine and cosine symbols must be fresh. Angles are interpreted modulo 2π.
#[derive(Clone, Debug)]
pub struct RevoluteJoint {
    /// Original angle in the map or Jacobian.
    pub angle: Symbol,
    /// Coordinate replacing sin(angle).
    pub sine: Symbol,
    /// Coordinate replacing cos(angle).
    pub cosine: Symbol,
}

/// An oriented maximal minor on the admissible configuration space.
#[derive(Clone, Debug)]
pub struct MaximalMinor {
    /// Zero-based row indices in increasing order.
    pub rows: Vec<usize>,
    /// Zero-based column indices in increasing order.
    pub columns: Vec<usize>,
    /// Signed determinant, reducing its numerator modulo the joint circles.
    pub determinant: Expr,
    /// Exact rational unit and monic factors with multiplicities; `None` for zero.
    pub numerator: Option<MultivariatePolynomialFactorization>,
}

/// Determinantal variety and the constraints under which the model is defined.
#[derive(Clone, Debug)]
pub struct JacobianDiscriminant {
    domain: Vec<PolyConstraint>,
    minors: Vec<MaximalMinor>,
}

/// Classification of *all* admissible configurations above a workspace cell.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WorkspaceClass {
    /// No configuration satisfies the constraints.
    Unreachable,
    /// Every configuration is regular, and at least one exists.
    Nonsingular,
    /// Every configuration is singular, and at least one exists.
    Singular,
    /// Both regular and singular configurations exist.
    Mixed,
}

/// A sign-invariant CAD with workspace coordinates preceding hidden coordinates.
#[derive(Debug)]
pub struct WorkspacePartition {
    tree: CadTree,
    depth: usize,
    classes: Vec<WorkspaceClass>,
}

impl JacobianDiscriminant {
    /// Differentiate the outputs with respect to the ordered coordinates before
    /// lifting revolute joints. Use `&[]` for purely rational models.
    ///
    /// # Errors
    /// Rejects empty axes, repeated variables, failed sparse derivatives, and
    /// Jacobians outside the fragment of [`Self::from_jacobian`].
    pub fn from_map(
        outputs: &[Expr],
        coordinates: &[Symbol],
        joints: &[RevoluteJoint],
    ) -> Result<Self> {
        if outputs.is_empty() || coordinates.is_empty() {
            return Err(ControlError::Shape("Jacobian"));
        }
        check_cancelled()?;
        let lift = JointLift::new(joints, || {
            coordinates
                .iter()
                .chain(outputs.iter().flat_map(Expr::free_symbols_iter))
                .cloned()
                .collect()
        })?;
        let jacobian = sparse_jacobian(outputs, coordinates)?;
        let pattern = jacobian.pattern();
        let entries = pattern
            .row_offsets()
            .windows(2)
            .enumerate()
            .flat_map(|(row, bounds)| {
                let values = jacobian.values();
                (bounds[0]..bounds[1])
                    .map(move |i| (row, pattern.column_indices()[i], values[i].clone()))
            });
        // Structurally zero derivative rows still restrict the original domain.
        let matrix = matrix_with_domain(
            pattern.rows(),
            pattern.cols(),
            entries,
            outputs
                .iter()
                .flat_map(|output| output.domain_conditions().iter().cloned()),
        )?;
        Self::analyze(&matrix, lift)
    }

    /// Analyze an explicit geometric, constraint or nonlinear Jacobian. Entries
    /// must be rational over real symbols after expanding sums of joint angles
    /// and replacing their sines and cosines. The rank target is min(rows, cols).
    ///
    /// # Errors
    /// Rejects empty matrices, aliased chart symbols, unsupported scalars or guards,
    /// and propagates exact arithmetic, factorization and cancellation errors.
    pub fn from_jacobian(matrix: &SymbolicExprMatrix, joints: &[RevoluteJoint]) -> Result<Self> {
        check_cancelled()?;
        if matrix.rows().min(matrix.columns()) == 0 {
            return Err(ControlError::Shape("Jacobian"));
        }
        let lift = JointLift::new(joints, || matrix_symbols(matrix))?;
        Self::analyze(matrix, lift)
    }

    /// All maximal minors in lexicographic index order; one determinant if square.
    pub fn maximal_minors(&self) -> &[MaximalMinor] {
        &self.minors
    }

    /// The exact real rank-loss locus, including the original domain restrictions.
    pub fn singular_locus(&self) -> RealFormula {
        constraints(&self.domain) & self.rank_loss()
    }

    /// The exact full-rank locus. Poles do not belong to either locus.
    pub fn nonsingular_locus(&self) -> RealFormula {
        constraints(&self.domain) & !self.rank_loss()
    }

    /// Search for a singular configuration in a quantifier-free region with SMT-NRA.
    ///
    /// # Errors
    /// A quantified region or an inconclusive theory search is not an UNSAT proof.
    pub fn find_singularity(
        &self,
        region: &RealFormula,
        limits: SmtLimits,
    ) -> std::result::Result<SmtResult, SmtUnknown> {
        let query = self.singular_locus() & region.clone();
        SmtFormula::from_real_formula(&query)?.solve_with_limits(limits)
    }

    /// Eliminate hidden configuration coordinates from the constrained singular
    /// locus. Supply forward-kinematics equations in `relations` to obtain critical
    /// values in task space, including values with regular preimages as well.
    ///
    /// # Errors
    /// Propagates exact quantifier-elimination failures and caller budgets.
    pub fn project_singular_locus(
        &self,
        relations: &[PolyConstraint],
        hidden: &[Symbol],
        limits: CadLimits,
    ) -> Result<RealFormula> {
        let mut formula = self.singular_locus() & constraints(relations);
        for variable in hidden.iter().rev() {
            check_cancelled()?;
            formula = RealFormula::exists(variable.clone(), formula);
        }
        Ok(eliminate_quantifiers(&formula, limits)?)
    }

    /// Partition the workspace by projecting complete sign-invariant stacks.
    /// `relations` is a conjunction of loop-closure equations, joint limits or
    /// other polynomial constraints. Use an empty hidden order for configuration
    /// space. Cells include lower-dimensional strata; they are not merged into
    /// maximal connected components.
    ///
    /// # Errors
    /// Returns an error for duplicate or missing variables, failed exact lifting,
    /// exceeded caller budgets or cancellation. No partial partition is returned.
    pub fn partition_workspace(
        &self,
        workspace: &[Symbol],
        hidden: &[Symbol],
        relations: &[PolyConstraint],
        limits: CadLimits,
    ) -> Result<WorkspacePartition> {
        let guards: Vec<_> = self.domain.iter().chain(relations).collect();
        let mut inputs: Vec<_> = guards
            .iter()
            .map(|guard| guard.polynomial().clone())
            .collect();
        // Shared factors should occupy one sign-table slot, not one per minor.
        let mut positions = HashMap::new();
        let mut groups = Vec::new();
        for numerator in self.rank_equations() {
            check_cancelled()?;
            let mut group = Vec::new();
            for factor in numerator.factors() {
                let polynomial = factor.polynomial();
                let index = positions.entry(polynomial).or_insert_with(|| {
                    inputs.push(polynomial.clone());
                    inputs.len() - 1
                });
                group.push(*index);
            }
            groups.push(group);
        }
        let order = [workspace, hidden].concat();
        let tree = cylindrical_algebraic_decomposition(&inputs, &order, limits)?;
        let depth = workspace.len();
        let classes = tree
            .cells_at(depth)
            .map(|base| classify(base, &guards, &groups))
            .collect::<Result<_>>()?;
        Ok(WorkspacePartition {
            tree,
            depth,
            classes,
        })
    }

    fn analyze(matrix: &SymbolicExprMatrix, mut lift: JointLift) -> Result<Self> {
        let matrix = lift.matrix(matrix)?;
        let mut domain = domain_constraints(matrix.domain_conditions())?;
        let basis = lift.constrain(&mut domain)?;
        let minors = maximal_minors(&matrix, basis.as_ref())?;
        Ok(Self { domain, minors })
    }

    fn rank_loss(&self) -> RealFormula {
        RealFormula::and_all(self.rank_equations().map(|numerator| {
            RealFormula::or_all(
                numerator
                    .factors()
                    .iter()
                    .map(|factor| RealFormula::atom(factor.polynomial().clone(), RelationOp::Eq)),
            )
        }))
    }

    fn rank_equations(&self) -> impl Iterator<Item = &MultivariatePolynomialFactorization> {
        // A nonzero constant numerator certifies full rank on the whole domain.
        // In that case the other minors must not introduce spurious CAD cuts.
        let unit = self.minors.iter().find(|minor| {
            minor
                .numerator
                .as_ref()
                .is_some_and(|p| p.factors().is_empty())
        });
        let relevant = unit.map_or(self.minors.as_slice(), std::slice::from_ref);
        relevant.iter().filter_map(|minor| minor.numerator.as_ref())
    }
}

impl WorkspacePartition {
    /// Workspace cells in stack order, paired with the classification of their fibers.
    pub fn cells(&self) -> impl Iterator<Item = (&CadCell, WorkspaceClass)> {
        self.tree
            .cells_at(self.depth)
            .zip(self.classes.iter().copied())
    }

    /// Reachable cells disjoint from all critical values, with exact sample points.
    pub fn nonsingular_cells(&self) -> impl Iterator<Item = &CadCell> {
        self.cells()
            .filter_map(|(cell, class)| (class == WorkspaceClass::Nonsingular).then_some(cell))
    }

    /// The full tree, including configuration stacks above the workspace.
    pub fn decomposition(&self) -> &CadTree {
        &self.tree
    }
}

fn classify(
    base: &CadCell,
    guards: &[&PolyConstraint],
    groups: &[Vec<usize>],
) -> Result<WorkspaceClass> {
    let mut pending = vec![base];
    let mut singular = false;
    let mut regular = false;
    while let Some(cell) = pending.pop() {
        check_cancelled()?;
        if !cell.children().is_empty() {
            pending.extend(cell.children());
            continue;
        }
        let signs = cell.sign_table();
        if signs.contains(&None) {
            return Err(GeometryError::Invariant("incomplete CAD leaf sign table").into());
        }
        if !guards
            .iter()
            .zip(signs)
            .all(|(guard, sign)| guard.holds(sign.expect("complete leaf")))
        {
            continue;
        }
        if groups
            .iter()
            .all(|group| group.iter().any(|&i| signs[i] == Some(Ordering::Equal)))
        {
            singular = true;
        } else {
            regular = true;
        }
        if singular && regular {
            return Ok(WorkspaceClass::Mixed);
        }
    }
    Ok(if singular {
        WorkspaceClass::Singular
    } else if regular {
        WorkspaceClass::Nonsingular
    } else {
        WorkspaceClass::Unreachable
    })
}

fn constraints(guards: &[PolyConstraint]) -> RealFormula {
    RealFormula::and_all(guards.iter().cloned().map(RealFormula::Atom))
}

fn maximal_minors(
    matrix: &SymbolicExprMatrix,
    basis: Option<&GroebnerBasis>,
) -> Result<Vec<MaximalMinor>> {
    let (m, n) = matrix.shape();
    let mut rows: Vec<_> = (0..m.min(n)).collect();
    let mut columns = rows.clone();
    let mut minors = Vec::new();
    loop {
        check_cancelled()?;
        let signed = if m == n {
            matrix.determinant()?
        } else {
            subdeterminant(matrix, &rows, &columns)?
        };
        let mut value = RationalFunction::from_expr_algebraic(&signed)?;
        if let Some(basis) = basis {
            let remainder = basis.normal_form(value.numerator())?;
            value = RationalFunction::new(remainder, value.denominator().clone())?;
        }
        let numerator = match factor_multivariate_polynomial_with_limits(
            value.numerator(),
            MultivariateFactorizationLimits::unbounded(),
        )? {
            MultivariateFactorizationOutcome::Zero => None,
            MultivariateFactorizationOutcome::Complete(factors) => Some(factors),
            MultivariateFactorizationOutcome::ResourceExhausted(limit) => {
                return Err(ControlError::MinorFactorizationLimit(limit));
            }
        };
        minors.push(MaximalMinor {
            rows: rows.clone(),
            columns: columns.clone(),
            determinant: value
                .to_expr()?
                .with_conditions(signed.domain_conditions().iter().cloned()),
            numerator,
        });
        let selection = if m > n { &mut rows } else { &mut columns };
        if !advance_selection(selection, m.max(n)) {
            return Ok(minors);
        }
    }
}

fn subdeterminant(matrix: &SymbolicExprMatrix, rows: &[usize], columns: &[usize]) -> Result<Expr> {
    let entries = rows.iter().enumerate().flat_map(|(i, &row)| {
        columns.iter().enumerate().filter_map(move |(j, &column)| {
            matrix.get(row, column).map(|value| (i, j, value.clone()))
        })
    });
    let minor = matrix_with_domain(
        rows.len(),
        columns.len(),
        entries,
        matrix.domain_conditions().iter().cloned(),
    )?;
    Ok(minor.determinant()?)
}

fn advance_selection(indices: &mut [usize], size: usize) -> bool {
    let slack = size - indices.len();
    let Some(i) = (0..indices.len()).rfind(|&i| indices[i] < slack + i) else {
        return false;
    };
    let start = indices[i] + 1;
    for (offset, index) in indices[i..].iter_mut().enumerate() {
        *index = start + offset;
    }
    true
}

#[derive(Default)]
struct JointLift {
    angles: BTreeSet<Symbol>,
    replacements: HashMap<Expr, Expr>,
    circles: Vec<Polynomial>,
}

impl JointLift {
    fn new(joints: &[RevoluteJoint], occupied: impl FnOnce() -> BTreeSet<Symbol>) -> Result<Self> {
        let mut lift = Self::default();
        if joints.is_empty() {
            return Ok(lift);
        }
        let mut occupied = occupied();
        occupied.extend(joints.iter().map(|joint| joint.angle.clone()));
        for joint in joints {
            check_cancelled()?;
            if !lift.angles.insert(joint.angle.clone()) {
                return Err(ControlError::JointSymbolConflict(joint.angle.clone()));
            }
            for symbol in [&joint.sine, &joint.cosine] {
                if !occupied.insert(symbol.clone()) {
                    return Err(ControlError::JointSymbolConflict(symbol.clone()));
                }
            }
            let angle = Expr::from(&joint.angle);
            let s = Expr::from(&joint.sine);
            let c = Expr::from(&joint.cosine);
            lift.replacements.insert(sin(&angle), s.clone());
            lift.replacements.insert(cos(&angle), c.clone());
            let circle = Expr::add([Expr::pow(s, 2)?, Expr::pow(c, 2)?, Expr::integer(-1)]);
            lift.circles.push(Polynomial::from_expr(&circle)?);
        }
        Ok(lift)
    }

    fn constrain(self, domain: &mut Vec<PolyConstraint>) -> Result<Option<GroebnerBasis>> {
        if self.circles.is_empty() {
            return Ok(None);
        }
        domain.extend(
            self.circles
                .iter()
                .cloned()
                .map(|p| PolyConstraint::new(p, RelationOp::Eq)),
        );
        Ok(Some(GroebnerBasis::compute(self.circles)?))
    }

    fn matrix(&mut self, matrix: &SymbolicExprMatrix) -> Result<SymbolicExprMatrix> {
        let mut entries = Vec::with_capacity(matrix.stored_entries());
        for (row, column, value) in matrix.iter_stored() {
            check_cancelled()?;
            let value = self.apply(value)?;
            entries.push((
                row,
                column,
                RationalFunction::simplify_expr_preserving_domain(&value)?,
            ));
        }
        let guard = Expr::integer(0).with_conditions(matrix.domain_conditions().iter().cloned());
        let guard = self.apply(&guard)?;
        matrix_with_domain(
            matrix.rows(),
            matrix.columns(),
            entries,
            guard.domain_conditions().iter().cloned(),
        )
    }

    fn apply(&mut self, value: &Expr) -> Result<Expr> {
        if self.angles.is_empty() {
            return Ok(value.clone());
        }
        // The trig pass rewrites values only. Substitute whole atoms on the original
        // DAG so a reciprocal of sin(a+b) also lifts its nonzero guard.
        for node in value.subexprs() {
            check_cancelled()?;
            let ExprView::Function { function, .. } = node.view() else {
                continue;
            };
            if !matches!(function.name(), "sin" | "cos") {
                continue;
            }
            let atom = node.without_conditions();
            if self.replacements.contains_key(&atom) {
                continue;
            }
            let expanded = trig_identity(&atom, TrigIdentityGoal::AdditionExpansion)?;
            if expanded.rewrites > 0 {
                let replacement = substitute(&expanded.expression, &self.replacements)?;
                self.replacements.insert(atom, replacement);
            }
        }
        let lifted = substitute(value, &self.replacements)?;
        if lifted
            .free_symbols_iter()
            .any(|name| self.angles.contains(name))
        {
            return Err(ControlError::UnsupportedScalar);
        }
        Ok(lifted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_rational::BigRational;
    use symrs::{CancellationToken, DomainCondition, RealAlgebraic, with_cancellation};

    #[test]
    fn planar_2r_factors_both_lengths_and_the_elbow_without_a_chart_hole() {
        let joints = [joint(1), joint(2)];
        let [q1, q2, l1, l2] = ["q1", "q2", "l1", "l2"].map(Expr::symbol);
        let tip = &q1 + &q2;
        let outputs = [
            &l1 * cos(&q1) + &l2 * cos(&tip),
            &l1 * sin(&q1) + &l2 * sin(&tip),
        ];
        let result = JacobianDiscriminant::from_map(
            &outputs,
            &joints.each_ref().map(|j| j.angle.clone()),
            &joints,
        )
        .unwrap();
        let minor = &result.maximal_minors()[0];
        assert_eq!(minor.determinant, l1 * l2 * Expr::symbol("s2"));
        assert_eq!(minor.numerator.as_ref().unwrap().factors().len(), 3);
        for (c2, s2, singular, regular) in [
            (1, 0, true, false),
            (-1, 0, true, false),
            (0, 1, false, true),
            (0, 0, false, false),
        ] {
            let point = [
                ("l1", 2),
                ("l2", 1),
                ("s1", 0),
                ("c1", 1),
                ("s2", s2),
                ("c2", c2),
            ];
            assert_eq!(holds(&result.singular_locus(), &point), singular);
            assert_eq!(holds(&result.nonsingular_locus(), &point), regular);
        }
    }

    #[test]
    fn planar_3r_needs_all_three_minors_for_position_but_one_for_pose() {
        let joints = [joint(1), joint(2), joint(3)];
        let q = joints.each_ref().map(|j| j.angle.clone());
        let [a, b, c] = q.each_ref().map(Expr::from);
        let ab = &a + b;
        let abc = &ab + c;
        let x = cos(&a) + cos(&ab) + cos(&abc);
        let y = sin(&a) + sin(&ab) + sin(&abc);
        let position =
            JacobianDiscriminant::from_map(&[x.clone(), y.clone()], &q, &joints).unwrap();
        let minors = position.maximal_minors();
        assert_eq!(
            minors
                .iter()
                .map(|m| m.columns.as_slice())
                .collect::<Vec<_>>(),
            [&[0, 1], &[0, 2], &[1, 2]]
        );
        assert_eq!(minors[2].determinant, Expr::symbol("s3"));
        let bent = [
            ("s1", 0),
            ("c1", 1),
            ("s2", 1),
            ("c2", 0),
            ("s3", 0),
            ("c3", 1),
        ];
        assert!(holds(&position.nonsingular_locus(), &bent));
        let folded = [
            ("s1", 0),
            ("c1", 1),
            ("s2", 0),
            ("c2", -1),
            ("s3", 0),
            ("c3", 1),
        ];
        assert!(holds(&position.singular_locus(), &folded));
        let pose = JacobianDiscriminant::from_map(&[x, y, abc], &q, &joints).unwrap();
        assert_eq!(pose.maximal_minors()[0].determinant, Expr::symbol("s2"));
    }

    #[test]
    fn six_dof_cylindrical_arm_with_zyz_wrist_has_two_singular_surfaces() {
        let [theta, r, a, b] = ["q1", "r", "q4", "q5"].map(Expr::symbol);
        let a = &theta + a;
        // Translational velocity of the wrist center, then its three angular axes.
        let jacobian = SymbolicExprMatrix::from_triplets(
            6,
            6,
            [
                (0, 0, -&r * sin(&theta)),
                (1, 0, &r * cos(&theta)),
                (0, 1, cos(&theta)),
                (1, 1, sin(&theta)),
                (2, 2, Expr::integer(1)),
                (5, 0, Expr::integer(1)),
                (5, 3, Expr::integer(1)),
                (3, 4, -sin(&a)),
                (4, 4, cos(&a)),
                (3, 5, cos(&a) * sin(&b)),
                (4, 5, sin(&a) * sin(&b)),
                (5, 5, cos(&b)),
            ],
        )
        .unwrap();
        let result =
            JacobianDiscriminant::from_jacobian(&jacobian, &[joint(1), joint(4), joint(5)])
                .unwrap();
        let minor = &result.maximal_minors()[0];
        assert_eq!(minor.determinant, r * Expr::symbol("s5"));
        assert_eq!(minor.numerator.as_ref().unwrap().factors().len(), 2);
    }

    #[test]
    fn stewart_platform_fixed_attitude_singularity_has_multiplicity_three() {
        // Each row is [leg, platform anchor × leg] for half a squared leg length.
        let [x, y, z] = ["x", "y", "z"].map(Expr::symbol);
        let anchors = [
            (0, 0, 0, 0),
            (1, 0, 0, 0),
            (0, 1, 0, 0),
            (0, 0, 1, 0),
            (0, 0, 0, 1),
            (1, 0, 0, 1),
        ];
        let rows = anchors
            .into_iter()
            .map(|(a, b, u, v): (i64, i64, i64, i64)| {
                let dx = &x + u;
                let dy = &y + v;
                let yaw = a * &dy - b * &dx;
                vec![dx, dy, z.clone(), b * &z, -a * &z, yaw]
            })
            .collect();
        let jacobian = SymbolicExprMatrix::from_rows(rows).unwrap();
        let result = JacobianDiscriminant::from_jacobian(&jacobian, &[]).unwrap();
        let minor = &result.maximal_minors()[0];
        assert_eq!(minor.determinant, z.pow_i64(3).unwrap());
        let factors = minor.numerator.as_ref().unwrap().factors();
        assert_eq!(factors.len(), 1);
        assert_eq!(factors[0].multiplicity(), 3);
        let axes = ["x", "y", "z"].map(Symbol::new);
        let above = PolyConstraint::between_expr(&z, &Expr::integer(0), RelationOp::Gt).unwrap();
        let workspace = result
            .partition_workspace(&axes, &[], &[above], CadLimits::unbounded())
            .unwrap();
        assert_eq!(workspace.nonsingular_cells().count(), 1);
        assert_eq!(workspace.nonsingular_cells().next().unwrap().dimension(), 3);
    }

    #[test]
    fn parallel_two_leg_alignment_is_the_only_singular_line() {
        let [x, y] = ["x", "y"].map(Expr::symbol);
        let lengths_squared = [&x * &x + &y * &y, (&x - 2) * (&x - 2) + &y * &y];
        let axes = ["x", "y"].map(Symbol::new);
        let result = JacobianDiscriminant::from_map(&lengths_squared, &axes, &[]).unwrap();
        assert_eq!(result.maximal_minors()[0].determinant, 8 * &y);
        let partition = result
            .partition_workspace(&axes, &[], &[], CadLimits::unbounded())
            .unwrap();
        assert_eq!(partition.nonsingular_cells().count(), 2);
        assert!(
            partition
                .nonsingular_cells()
                .all(|cell| cell.dimension() == 2)
        );
        let singular: Vec<_> = partition
            .cells()
            .filter(|(_, class)| *class == WorkspaceClass::Singular)
            .collect();
        assert_eq!(singular.len(), 1);
        assert_eq!(singular[0].0.dimension(), 1);
        let above = RealFormula::expr_gt(&y, &Expr::integer(0)).unwrap();
        assert!(
            result
                .find_singularity(&above, SmtLimits::unbounded())
                .unwrap()
                .is_unsat()
        );
        let on_line = result
            .find_singularity(&RealFormula::True, SmtLimits::unbounded())
            .unwrap();
        assert_eq!(
            on_line
                .model()
                .unwrap()
                .real(&axes[1])
                .unwrap()
                .exact_rational(),
            Some(rational(0))
        );
    }

    #[test]
    fn planar_2r_radial_workspace_separates_annulus_boundaries_and_empty_fibers() {
        // In the shoulder frame the squared radius of links of length 2 and 1 is 5+4 cos(q2).
        let q = Expr::symbol("q2");
        let j = SymbolicExprMatrix::from_rows(vec![
            vec![-sin(&q), -sin(&q)],
            vec![2 + cos(&q), cos(&q)],
        ])
        .unwrap();
        let result = JacobianDiscriminant::from_jacobian(&j, &[joint(2)]).unwrap();
        let r2 = Expr::symbol("r2");
        let relation =
            PolyConstraint::between_expr(&r2, &(5 + 4 * Expr::symbol("c2")), RelationOp::Eq)
                .unwrap();
        let hidden = ["c2", "s2"].map(Symbol::new);
        let space = [Symbol::new("r2")];
        let limits = CadLimits::unbounded();
        let partition = result
            .partition_workspace(&space, &hidden, std::slice::from_ref(&relation), limits)
            .unwrap();
        let projected = result
            .project_singular_locus(&[relation], &hidden, limits)
            .unwrap();
        assert_eq!(projected.free_variables(), BTreeSet::from(space));
        assert_eq!(partition.decomposition().variable_order().len(), 3);
        let mut boundaries = Vec::new();
        for (cell, class) in partition.cells() {
            let radius = cell.sample()[0].1.exact_rational().unwrap();
            let expected = if radius == rational(1) || radius == rational(9) {
                boundaries.push(radius);
                WorkspaceClass::Singular
            } else if radius < rational(1) || radius > rational(9) {
                WorkspaceClass::Unreachable
            } else {
                WorkspaceClass::Nonsingular
            };
            assert_eq!(class, expected);
            assert_eq!(
                projected.evaluate(cell.sample(), limits).unwrap(),
                class == WorkspaceClass::Singular
            );
        }
        assert_eq!(boundaries, [rational(1), rational(9)]);
        assert!(
            partition
                .nonsingular_cells()
                .any(|cell| cell.dimension() == 1)
        );
    }

    #[test]
    fn cubic_fold_excludes_mixed_fibers_from_the_nonsingular_workspace() {
        let q = Expr::symbol("q");
        let map = q.pow_i64(3).unwrap() - 3 * &q;
        let hidden = [Symbol::new("q")];
        let result =
            JacobianDiscriminant::from_map(std::slice::from_ref(&map), &hidden, &[]).unwrap();
        let relation =
            PolyConstraint::between_expr(&Expr::symbol("x"), &map, RelationOp::Eq).unwrap();
        let workspace = result
            .partition_workspace(
                &[Symbol::new("x")],
                &hidden,
                &[relation],
                CadLimits::unbounded(),
            )
            .unwrap();
        let critical: Vec<_> = workspace
            .cells()
            .filter(|(_, class)| *class == WorkspaceClass::Mixed)
            .map(|(cell, _)| cell.sample()[0].1.exact_rational().unwrap())
            .collect();
        assert_eq!(critical, [rational(-2), rational(2)]);
        assert_eq!(
            workspace.nonsingular_cells().count() + 2,
            workspace.cells().count()
        );
    }

    #[test]
    fn tall_map_retains_structurally_zero_row_holes_and_denominator_guards() {
        let x = Expr::symbol("x");
        let hole = Expr::integer(1).with_domain_condition(DomainCondition::NonZero(&x - 2));
        let outputs = [hole, x.pow_i64(-1).unwrap()];
        let result = JacobianDiscriminant::from_map(&outputs, &[Symbol::new("x")], &[]).unwrap();
        assert_eq!(result.maximal_minors().len(), 2);
        assert_eq!(result.maximal_minors()[1].rows, [1]);
        assert!(result.maximal_minors()[0].numerator.is_none());
        for n in [0, 1, 2] {
            assert_eq!(holds(&result.nonsingular_locus(), &[("x", n)]), n == 1);
            assert!(!holds(&result.singular_locus(), &[("x", n)]));
        }
        let partition = result
            .partition_workspace(&[Symbol::new("x")], &[], &[], CadLimits::unbounded())
            .unwrap();
        assert_eq!(
            partition
                .cells()
                .filter(|(_, class)| *class == WorkspaceClass::Unreachable)
                .count(),
            2
        );
    }

    #[test]
    fn zero_and_constant_minors_are_not_conflated_in_zero_dimensional_space() {
        for (matrix, class) in [
            (
                SymbolicExprMatrix::zeros(2, 3).unwrap(),
                WorkspaceClass::Singular,
            ),
            (
                SymbolicExprMatrix::identity(3).unwrap(),
                WorkspaceClass::Nonsingular,
            ),
        ] {
            let result = JacobianDiscriminant::from_jacobian(&matrix, &[]).unwrap();
            let partition = result
                .partition_workspace(&[], &[], &[], CadLimits::unbounded())
                .unwrap();
            assert_eq!(
                partition
                    .cells()
                    .map(|(_, class)| class)
                    .collect::<Vec<_>>(),
                [class]
            );
            assert_eq!(
                holds(&result.singular_locus(), &[]),
                class == WorkspaceClass::Singular
            );
        }
    }

    #[test]
    fn redundant_actuators_include_every_column_basis_and_its_orientation() {
        for (columns, count) in [(7, 7), (8, 28), (10, 210)] {
            let jacobian = SymbolicExprMatrix::from_triplets(
                6,
                columns,
                (0..columns).map(|i| (i % 6, i, Expr::integer(1))),
            )
            .unwrap();
            let result = JacobianDiscriminant::from_jacobian(&jacobian, &[]).unwrap();
            let minors = result.maximal_minors();
            assert_eq!(minors.len(), count);
            assert_eq!(
                minors.iter().filter(|m| m.numerator.is_some()).count(),
                1usize << (columns - 6)
            );
            assert!(
                minors
                    .windows(2)
                    .all(|pair| pair[0].columns < pair[1].columns)
            );
            let rotated = minors
                .iter()
                .find(|m| m.columns == [1, 2, 3, 4, 5, 6])
                .unwrap();
            assert_eq!(rotated.determinant, Expr::integer(-1));
            assert_eq!(result.singular_locus(), RealFormula::False);
        }
    }

    #[test]
    fn repeated_factors_stay_square_free_for_cad_at_increasing_orders() {
        for order in [6, 16, 32] {
            let z = Expr::symbol("z");
            let jacobian = SymbolicExprMatrix::from_triplets(
                order,
                order,
                (0..order).map(|i| (i, i, z.clone())),
            )
            .unwrap();
            let result = JacobianDiscriminant::from_jacobian(&jacobian, &[]).unwrap();
            let factors = result.maximal_minors()[0]
                .numerator
                .as_ref()
                .unwrap()
                .factors();
            assert_eq!(factors.len(), 1);
            assert_eq!(usize::try_from(factors[0].multiplicity()).unwrap(), order);
            let partition = result
                .partition_workspace(&[Symbol::new("z")], &[], &[], CadLimits::unbounded())
                .unwrap();
            assert_eq!(partition.nonsingular_cells().count(), 2);
        }
    }

    #[test]
    fn rejects_chart_aliasing_residual_angles_incomplete_orders_and_cancelled_work() {
        let q = Expr::symbol("q1");
        let aliased =
            SymbolicExprMatrix::from_rows(vec![vec![sin(&q) + Expr::symbol("s1")]]).unwrap();
        assert!(matches!(
            JacobianDiscriminant::from_jacobian(&aliased, &[joint(1)]),
            Err(ControlError::JointSymbolConflict(_))
        ));
        let matrix = SymbolicExprMatrix::from_rows(vec![vec![q]]).unwrap();
        assert!(matches!(
            JacobianDiscriminant::from_jacobian(&matrix, &[joint(1)]),
            Err(ControlError::UnsupportedScalar)
        ));
        let result = JacobianDiscriminant::from_jacobian(&matrix, &[]).unwrap();
        assert!(matches!(
            result.partition_workspace(&[], &[], &[], CadLimits::unbounded()),
            Err(ControlError::Geometry(GeometryError::MissingVariable(_)))
        ));
        assert!(matches!(
            result.partition_workspace(
                &[Symbol::new("q1")],
                &[],
                &[],
                CadLimits::unbounded().with_max_cells(1)
            ),
            Err(ControlError::Geometry(GeometryError::ResourceLimit { .. }))
        ));
        let token = CancellationToken::new();
        token.cancel();
        let stopped =
            with_cancellation(&token, || JacobianDiscriminant::from_jacobian(&matrix, &[]));
        assert!(matches!(stopped, Err(ControlError::Cancelled(_))));
    }

    #[test]
    fn an_angle_sum_pole_is_excluded_even_when_the_entry_cancels() {
        let tip = sin(Expr::symbol("q1") + Expr::symbol("q2"));
        let matrix = SymbolicExprMatrix::from_rows(vec![vec![tip.div(&tip).unwrap()]]).unwrap();
        let result = JacobianDiscriminant::from_jacobian(&matrix, &[joint(1), joint(2)]).unwrap();
        for (c2, s2, regular) in [(1, 0, false), (0, 1, true)] {
            let values = [("c1", 1), ("s1", 0), ("c2", c2), ("s2", s2)];
            assert_eq!(holds(&result.nonsingular_locus(), &values), regular);
            assert!(!holds(&result.singular_locus(), &values));
        }
        let alias = sin(Expr::symbol("q1")) + Expr::symbol("s1");
        assert!(matches!(
            JacobianDiscriminant::from_map(&[alias], &[Symbol::new("q1")], &[joint(1)]),
            Err(ControlError::JointSymbolConflict(_))
        ));
    }

    #[test]
    fn a_unit_minor_prevents_spurious_workspace_cuts() {
        let x = Expr::symbol("x");
        let matrix = SymbolicExprMatrix::from_rows(vec![vec![x, Expr::integer(1)]]).unwrap();
        let result = JacobianDiscriminant::from_jacobian(&matrix, &[]).unwrap();
        let partition = result
            .partition_workspace(&[Symbol::new("x")], &[], &[], CadLimits::unbounded())
            .unwrap();
        assert_eq!(partition.nonsingular_cells().count(), 1);
        assert_eq!(partition.cells().count(), 1);
    }

    fn joint(index: usize) -> RevoluteJoint {
        RevoluteJoint {
            angle: Symbol::new(format!("q{index}")),
            sine: Symbol::new(format!("s{index}")),
            cosine: Symbol::new(format!("c{index}")),
        }
    }

    fn rational(n: i64) -> BigRational {
        BigRational::from_integer(n.into())
    }

    fn holds(formula: &RealFormula, values: &[(&str, i64)]) -> bool {
        let sample: Vec<_> = values
            .iter()
            .map(|&(name, n)| {
                (
                    Symbol::new(name),
                    RealAlgebraic::from_rational(rational(n)).unwrap(),
                )
            })
            .collect();
        formula.evaluate(&sample, CadLimits::unbounded()).unwrap()
    }
}
