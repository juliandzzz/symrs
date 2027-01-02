//! Lifting a nonsingular minor and replaying witnesses against all original rows.

use std::borrow::Cow;

use crate::SparseRationalFunctionMatrix;
use crate::math::{RationalFunctionMatrix, SparseMatrixLimits};

use super::{
    F, ParametricBasisCertificate, ParametricLp, ParametricLpError, ParametricLpLimits,
    ParametricLpOutcome, RealFormula, RelationOp, Result,
};

#[cfg(test)]
thread_local! {
    pub(super) static FACTORIZATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static EXCHANGES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static ROW_ADDITIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The same inverse acts on the primal RHS, dual covectors and recession columns.
pub(super) struct Minor {
    rows: Vec<usize>,
    columns: Vec<usize>,
    inverse: SparseRationalFunctionMatrix,
    determinant: F,
}

impl Minor {
    pub fn new(
        problem: &ParametricLp,
        rows: Vec<usize>,
        columns: Vec<usize>,
        limits: ParametricLpLimits,
    ) -> Result<Self> {
        crate::check_cancelled()?;
        let mut entries = Vec::new();
        let count = rows
            .len()
            .checked_mul(columns.len())
            .ok_or(ParametricLpError::Limit("basis storage"))?;
        entries
            .try_reserve_exact(count)
            .map_err(|_| ParametricLpError::Limit("basis storage"))?;
        for &i in &rows {
            crate::check_cancelled()?;
            entries.extend(columns.iter().map(|&j| problem.matrix[i][j].clone()));
        }
        #[cfg(test)]
        FACTORIZATIONS.set(FACTORIZATIONS.get() + 1);
        let matrix = RationalFunctionMatrix::new(rows.len(), columns.len(), entries)?;
        let determinant = matrix.determinant()?;
        limits.check_function(&determinant)?;
        if determinant.is_zero() {
            return Err(ParametricLpError::Invalid("identically singular basis"));
        }
        let dense = matrix.inverse()?;
        let entries = dense.iter_rows().enumerate().flat_map(|(i, row)| {
            row.iter()
                .enumerate()
                .filter(|(_, f)| !f.is_zero())
                .map(move |(j, f)| (i, j, f.clone()))
        });
        let inverse = SparseRationalFunctionMatrix::from_triplets_with_limits(
            rows.len(),
            columns.len(),
            entries,
            SparseMatrixLimits::unbounded(),
        )?;
        check_inverse(&inverse, limits)?;
        Ok(Self {
            rows,
            columns,
            inverse,
            determinant,
        })
    }

    /// The signed unit basis is its own inverse.
    pub fn artificial(
        auxiliary: &ParametricLp,
        n: usize,
        limits: ParametricLpLimits,
    ) -> Result<Self> {
        let m = auxiliary.rhs.len();
        let mut determinant = F::one();
        let columns: Vec<_> = (n..auxiliary.objective.len()).collect();
        let mut inverse =
            SparseRationalFunctionMatrix::identity_with_limits(m, SparseMatrixLimits::unbounded())?;
        for (i, &j) in columns.iter().enumerate() {
            let sign = &auxiliary.matrix[i][j];
            if !sign.is_one() {
                determinant = determinant.neg();
                inverse.scale_row_with_limits(i, sign, SparseMatrixLimits::unbounded())?;
            }
        }
        limits.check_function(&determinant)?;
        Ok(Self {
            rows: (0..m).collect(),
            columns,
            inverse,
            determinant,
        })
    }

    pub fn first_artificial(&self, n: usize) -> Option<usize> {
        self.columns.iter().position(|&j| j >= n)
    }

    pub fn nonbasic(&self, n: usize) -> impl Iterator<Item = usize> + '_ {
        (0..n).filter(|j| !self.columns.contains(j))
    }

    /// For d = B⁻¹a, the new basis is B(I + (d − eₖ)eₖᵀ). Apply the
    /// inverse of that elementary factor directly to the rows of B⁻¹.
    pub fn exchange(
        mut self,
        k: usize,
        j: usize,
        direction: &[F],
        limits: ParametricLpLimits,
    ) -> Result<Self> {
        crate::check_cancelled()?;
        let pivot = &direction[k];
        if pivot.is_zero() {
            return Err(ParametricLpError::Invalid("identically singular basis"));
        }
        let sparse = SparseMatrixLimits::unbounded();
        if !pivot.is_one() {
            self.determinant = self.determinant.mul(pivot)?;
            limits.check_function(&self.determinant)?;
            self.inverse
                .scale_row_with_limits(k, &F::one().div(pivot)?, sparse)?;
        }
        for (i, d) in direction.iter().enumerate() {
            crate::check_cancelled()?;
            if i != k && !d.is_zero() {
                self.inverse
                    .add_scaled_row_with_limits(i, k, &d.neg(), sparse)?;
                #[cfg(test)]
                ROW_ADDITIONS.set(ROW_ADDITIONS.get() + 1);
            }
        }
        check_inverse(&self.inverse, limits)?;
        #[cfg(test)]
        EXCHANGES.set(EXCHANGES.get() + 1);
        self.columns[k] = j;
        Ok(self)
    }

    pub fn drop_artificial(mut self, k: usize, n: usize) -> Result<Self> {
        // The signed unit column k has its sole entry at row r. Expansion
        // there deletes row k and column r of the inverse, even after swaps.
        let omitted = self.columns.remove(k) - n;
        let r = self
            .rows
            .iter()
            .position(|&i| i == omitted)
            .ok_or(ParametricLpError::Invariant("missing artificial row"))?;
        self.rows.remove(r);
        let sign = self
            .inverse
            .get(k, r)
            .ok_or(ParametricLpError::Invariant("missing artificial unit"))?;
        let odd_cofactor = k % 2 != r % 2;
        let negative_unit = !sign.is_one();
        if odd_cofactor != negative_unit {
            self.determinant = self.determinant.neg();
        }
        let entries = self
            .inverse
            .iter_nonzero()
            .filter(|&(i, j, _)| i != k && j != r)
            .map(|(i, j, f)| (i - usize::from(i > k), j - usize::from(j > r), f.clone()));
        self.inverse = SparseRationalFunctionMatrix::from_triplets_with_limits(
            self.rows.len(),
            self.columns.len(),
            entries,
            SparseMatrixLimits::unbounded(),
        )?;
        Ok(self)
    }

    pub fn basic_values(
        &self,
        problem: &ParametricLp,
    ) -> Result<impl Iterator<Item = (usize, F)> + '_> {
        let values = self.apply_inverse(|i| &problem.rhs[i])?;
        Ok(self.columns.iter().copied().zip(values))
    }

    pub fn continue_farkas(&self, problem: &ParametricLp, lift: &mut [F]) -> Result<()> {
        for &i in &self.rows {
            lift[i] = F::zero();
        }
        let mut rhs = vec![F::zero(); problem.objective.len()];
        for &j in &self.columns {
            rhs[j] = column_dot(problem, j, lift)?.neg();
        }
        let solved = self.dual(&rhs, problem.rhs.len())?;
        for &i in &self.rows {
            lift[i] = solved[i].clone();
        }
        Ok(())
    }

    pub fn certificate(
        self,
        problem: &ParametricLp,
        limits: ParametricLpLimits,
    ) -> Result<ParametricBasisCertificate> {
        let primal = self.primal(problem)?;
        let dual = self.dual(&problem.objective, problem.rhs.len())?;
        let reduced_costs = (0..problem.objective.len())
            .map(|j| {
                crate::check_cancelled()?;
                problem.objective[j]
                    .sub(&column_dot(problem, j, &dual)?)
                    .map_err(Into::into)
            })
            .collect::<Result<Vec<_>>>()?;
        let objective = dot(&primal, &problem.objective)?;
        let mut conditions = problem
            .guards()
            .map(|g| (F::from_polynomial(g.clone()), RelationOp::Ne))
            .collect::<Vec<_>>();
        conditions.push((self.determinant.clone(), RelationOp::Ne));
        self.rank_conditions(problem, &mut conditions)?;
        check_primal(problem, &primal, Some(&problem.rhs), &mut conditions)?;
        for r in &reduced_costs {
            if !r.is_zero() {
                conditions.push((r.clone(), RelationOp::Le));
            }
        }
        if !objective.sub(&dot(&dual, &problem.rhs)?)?.is_zero() {
            return Err(ParametricLpError::Invariant("symbolic strong duality"));
        }
        for f in dual
            .iter()
            .chain([&objective])
            .chain(conditions.iter().map(|(f, _)| f))
        {
            limits.check_function(f)?;
        }
        Ok(ParametricBasisCertificate {
            basis: self.columns,
            rows: self.rows,
            determinant: self.determinant,
            primal,
            dual,
            reduced_costs,
            objective,
            conditions,
            certified: None,
        })
    }

    /// A valid witness need not be a basis: e.g. t*x=0, max -x at t=0.
    /// If rows were dropped, prove they stay redundant by testing every
    /// nonbasic column against its coordinates in the selected minor.
    fn rank_conditions(
        &self,
        problem: &ParametricLp,
        tests: &mut Vec<(F, RelationOp)>,
    ) -> Result<()> {
        if self.rows.len() == problem.matrix.len() {
            return Ok(());
        }
        let omitted: Vec<_> = (0..problem.rhs.len())
            .filter(|i| !self.rows.contains(i))
            .collect();
        for j in self.nonbasic(problem.objective.len()) {
            crate::check_cancelled()?;
            let coordinates = self.direction(problem, j)?;
            for &i in &omitted {
                let row = &problem.matrix[i];
                let value = products(self.columns.iter().map(|&k| &row[k]).zip(&coordinates))?;
                let residual = row[j].sub(&value)?;
                if !residual.is_zero() {
                    tests.push((residual, RelationOp::Eq));
                }
            }
        }
        Ok(())
    }

    fn primal(&self, problem: &ParametricLp) -> Result<Vec<F>> {
        let mut x = vec![F::zero(); problem.objective.len()];
        for (j, value) in self.basic_values(problem)? {
            x[j] = value;
        }
        Ok(x)
    }

    pub fn dual(&self, costs: &[F], m: usize) -> Result<Vec<F>> {
        let mut y = vec![F::zero(); m];
        for (i, j, entry) in self.inverse.iter_nonzero() {
            accumulate(&mut y[self.rows[j]], entry, &costs[self.columns[i]])?;
        }
        Ok(y)
    }

    /// Coordinate vector of the entering column in this minor.
    pub fn direction(&self, problem: &ParametricLp, entering: usize) -> Result<Vec<F>> {
        self.apply_inverse(|i| &problem.matrix[i][entering])
    }

    fn apply_inverse<'a>(&self, rhs: impl Fn(usize) -> &'a F) -> Result<Vec<F>> {
        let mut values = vec![F::zero(); self.columns.len()];
        for (i, j, entry) in self.inverse.iter_nonzero() {
            accumulate(&mut values[i], entry, rhs(self.rows[j]))?;
        }
        Ok(values)
    }

    pub fn unbounded(
        &self,
        problem: &ParametricLp,
        entering: usize,
    ) -> Result<ParametricLpOutcome> {
        let mut improving_ray = vec![F::zero(); problem.objective.len()];
        improving_ray[entering] = F::one();
        for (&j, value) in self.columns.iter().zip(self.direction(problem, entering)?) {
            improving_ray[j] = value.neg();
        }
        Ok(ParametricLpOutcome::Unbounded {
            feasible_point: self.primal(problem)?,
            improving_ray,
        })
    }
}

fn check_inverse(inverse: &SparseRationalFunctionMatrix, limits: ParametricLpLimits) -> Result<()> {
    if limits.max_polynomial_degree != usize::MAX || limits.max_coefficient_bits != u64::MAX {
        for (_, _, entry) in inverse.iter_nonzero() {
            limits.check_function(entry)?;
        }
    }
    Ok(())
}

/// The rational-function sign tests are also a complete independent replay of
/// feasibility/Farkas/recession, including cancellations in the multipliers.
pub(super) fn conditions<'a>(
    problem: &ParametricLp,
    outcome: &'a ParametricLpOutcome,
    limits: ParametricLpLimits,
) -> Result<Cow<'a, [(F, RelationOp)]>> {
    let mut tests = Vec::new();
    match outcome {
        ParametricLpOutcome::Optimal(certificate) => {
            return Ok(Cow::Borrowed(&certificate.conditions));
        }
        ParametricLpOutcome::Infeasible { multipliers } => {
            for y in multipliers {
                limits.check_function(y)?;
                if !y.denominator().variables().is_empty() {
                    tests.push((F::from_polynomial(y.denominator().clone()), RelationOp::Ne));
                }
            }
            for j in 0..problem.objective.len() {
                let value = column_dot(problem, j, multipliers)?;
                if !value.is_zero() {
                    tests.push((value, RelationOp::Ge));
                }
            }
            tests.push((dot(multipliers, &problem.rhs)?, RelationOp::Lt));
        }
        ParametricLpOutcome::Unbounded {
            feasible_point,
            improving_ray,
        } => {
            check_primal(problem, feasible_point, Some(&problem.rhs), &mut tests)?;
            check_primal(problem, improving_ray, None, &mut tests)?;
            tests.push((dot(improving_ray, &problem.objective)?, RelationOp::Gt));
        }
    }
    for (f, _) in &tests {
        limits.check_function(f)?;
    }
    Ok(Cow::Owned(tests))
}

/// Sweep signs directly in one dimension. Higher-dimensional QE clears each
/// denominator by its square, retaining its nonzero guard.
pub(super) fn decide(
    tests: &[(F, RelationOp)],
    domain: &RealFormula,
    limits: ParametricLpLimits,
) -> Result<bool> {
    if let Some(result) =
        super::super::real_geometry::sign_sweep::implies(domain, tests, limits.cad())?
    {
        return Ok(result);
    }
    decide_by_qe(tests, domain, limits)
}

pub(super) fn decide_by_qe(
    tests: &[(F, RelationOp)],
    domain: &RealFormula,
    limits: ParametricLpLimits,
) -> Result<bool> {
    let mut atoms = Vec::new();
    for (value, relation) in tests {
        crate::check_cancelled()?;
        let den = value.denominator();
        if !den.variables().is_empty() {
            atoms.push(RealFormula::atom(den.clone(), RelationOp::Ne));
        }
        let polynomial =
            if matches!(relation, RelationOp::Ne | RelationOp::Eq) || den.variables().is_empty() {
                value.numerator().clone()
            } else {
                value
                    .numerator()
                    .mul(den)
                    .map_err(crate::math::RationalFunctionError::from)?
            };
        atoms.push(RealFormula::atom(polynomial, *relation));
    }
    let mut claim = RealFormula::Implies(
        Box::new(domain.clone()),
        Box::new(RealFormula::and_all(atoms)),
    );
    for variable in claim.free_variables() {
        claim = RealFormula::forall(variable, claim);
    }
    Ok(claim.decide_with_limits(limits.cad())?.is_true())
}

fn check_primal(
    problem: &ParametricLp,
    x: &[F],
    rhs: Option<&[F]>,
    tests: &mut Vec<(F, RelationOp)>,
) -> Result<()> {
    for entry in x {
        if !entry.is_zero() {
            tests.push((entry.clone(), RelationOp::Ge));
        }
    }
    for (i, row) in problem.matrix.iter().enumerate() {
        crate::check_cancelled()?;
        let mut residual = dot(row, x)?;
        if let Some(b) = rhs {
            residual = residual.sub(&b[i])?;
        }
        // A dropped row may hold only on an isolated rank-changing fiber.
        if !residual.is_zero() {
            tests.push((residual, RelationOp::Eq));
        }
    }
    Ok(())
}

pub(super) fn column_dot(problem: &ParametricLp, j: usize, y: &[F]) -> Result<F> {
    products(problem.matrix.iter().map(|row| &row[j]).zip(y))
}

pub(super) fn dot(a: &[F], b: &[F]) -> Result<F> {
    products(a.iter().zip(b))
}

fn products<'a>(pairs: impl Iterator<Item = (&'a F, &'a F)>) -> Result<F> {
    let mut total = F::zero();
    for (a, b) in pairs {
        accumulate(&mut total, a, b)?;
    }
    Ok(total)
}

fn accumulate(total: &mut F, a: &F, b: &F) -> Result<()> {
    crate::check_cancelled()?;
    if !a.is_zero() && !b.is_zero() {
        *total = total.add(&a.mul(b)?)?;
    }
    Ok(())
}
