use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use symrs_algebra::linear::online_basis::{OnlineBasis, PivotDirection};
use symrs_algebra::linear::{DenseMatrix, FieldError, WorkMeter, dense_modular};
use symrs_algebra::{AlgebraicLift, polynomial::ExprLowerer, series::pow_by};

use super::{
    SymbolicExprMatrix, SymbolicMatrixError, SymbolicMatrixLimits, SymbolicMatrixResource,
    check_expression, resource_limit,
};
use crate::math::RationalFunctionError;
use crate::{DomainCondition, Expr, ExprView, Polynomial, RationalFunction};

pub(super) type RationalEntry<'a> = (usize, usize, &'a BigRational);
pub(super) type FieldRow = BTreeMap<usize, RationalFunction>;

impl SymbolicExprMatrix {
    pub(super) fn field_work(
        &self,
        rhs: Option<&Self>,
        variable: Option<&crate::Symbol>,
        limits: SymbolicMatrixLimits,
    ) -> Result<FieldWork, SymbolicMatrixError> {
        let reserved = variable.map(Expr::from);
        let entries = self
            .iter_stored()
            .chain(rhs.into_iter().flat_map(Self::iter_stored))
            .map(|(_, _, entry)| entry)
            .chain(reserved.iter());
        FieldWork::from_exprs(entries, limits)
    }

    pub(super) fn rational_entries(
        &self,
    ) -> Result<Option<Vec<RationalEntry<'_>>>, SymbolicMatrixError> {
        let mut entries = Vec::new();
        for (row, column, entry) in self.iter_stored() {
            crate::check_cancelled()?;
            let Some(value) = entry.as_rational() else {
                return Ok(None);
            };
            entries.push((row, column, value));
        }
        Ok(Some(entries))
    }

    pub(super) fn dense_rref(
        &self,
        rhs: Option<&Self>,
        limits: SymbolicMatrixLimits,
    ) -> Result<Option<dense_modular::IntegerRref>, SymbolicMatrixError> {
        self.ensure_limits(limits)?;
        if let Some(rhs) = rhs {
            rhs.ensure_limits(limits)?;
        }
        let Some(input) = self.dense_input(&mut FieldWork::new(limits), rhs, limits)? else {
            return Ok(None);
        };
        Ok(dense_modular::rref_rational(&input)?)
    }

    pub(super) fn dense_input(
        &self,
        work: &mut FieldWork,
        rhs: Option<&Self>,
        limits: SymbolicMatrixLimits,
    ) -> Result<Option<DenseMatrix<BigRational>>, SymbolicMatrixError> {
        if self.rows.min(self.columns) < 4
            || self.stored_entries < self.rows.saturating_mul(self.columns).div_ceil(8)
        {
            return Ok(None);
        }
        let Some(matrix) = self.rational_matrix(rhs, limits)? else {
            return Ok(None);
        };
        work.charge_rational_rows(&matrix)?;
        Ok(Some(matrix))
    }

    pub(super) fn dense_reduction_input(
        &self,
        outputs: usize,
        limits: SymbolicMatrixLimits,
    ) -> Result<Option<DenseMatrix<BigRational>>, SymbolicMatrixError> {
        let mut work = FieldWork::new(limits);
        // Reserve the same residual-check budget as a modular sparse solve.
        let cost = self
            .stored_entries
            .saturating_mul(outputs)
            .saturating_mul(7)
            .saturating_add(self.rows);
        if cost > work.remaining()
            || outputs == 0
            || super::storage_cells::<BigRational>(self.columns, outputs)
                .is_none_or(|cells| cells > limits.max_nonzero_entries)
        {
            return Ok(None);
        }
        self.ensure_limits(limits)?;
        self.dense_input(&mut work, None, limits)
    }

    pub(super) fn rational_matrix(
        &self,
        rhs: Option<&Self>,
        limits: SymbolicMatrixLimits,
    ) -> Result<Option<DenseMatrix<BigRational>>, SymbolicMatrixError> {
        let Some(columns) = self.columns.checked_add(rhs.map_or(0, Self::columns)) else {
            return Ok(None);
        };
        let Some(cells) = super::storage_cells::<BigRational>(self.rows, columns) else {
            return Ok(None);
        };
        if cells > limits.max_nonzero_entries {
            return Ok(None);
        }
        let Some(mut entries) = self.rational_entries()? else {
            return Ok(None);
        };
        if let Some(rhs) = rhs {
            let Some(right) = rhs.rational_entries()? else {
                return Ok(None);
            };
            entries.extend(right.into_iter().map(|(i, j, x)| (i, self.columns + j, x)));
        }
        let mut values = vec![BigRational::zero(); cells];
        for (r, c, value) in entries {
            crate::check_cancelled()?;
            values[r * columns + c] = value.clone();
        }
        Ok(Some(DenseMatrix::new(self.rows, columns, values).expect(
            "checked shape matches the allocated row-major entries",
        )))
    }

    pub(super) fn from_rationals(
        rows: usize,
        columns: usize,
        entries: impl IntoIterator<Item = (usize, usize, BigRational)>,
        conditions: Box<[DomainCondition]>,
        limits: SymbolicMatrixLimits,
    ) -> Result<Self, SymbolicMatrixError> {
        let mut matrix = Self::zeros_with_limits(rows, columns, limits)?;
        matrix.domain_conditions = conditions;
        for (row, column, value) in entries {
            crate::check_cancelled()?;
            if !value.is_zero() {
                matrix.set_entry(row, column, Expr::from_normalized_rational(value), limits)?;
            }
        }
        Ok(matrix)
    }

    pub(super) fn from_dense_solution(
        solution: &DenseMatrix<BigRational>,
        conditions: Box<[DomainCondition]>,
        limits: SymbolicMatrixLimits,
    ) -> Result<Self, SymbolicMatrixError> {
        let columns = solution.cols();
        let entries = solution
            .as_slice()
            .iter()
            .enumerate()
            .map(|(i, value)| (i / columns, i % columns, value.clone()));
        Self::from_rationals(solution.rows(), columns, entries, conditions, limits)
    }
}

pub(super) struct FieldWork {
    limits: SymbolicMatrixLimits,
    operations: usize,
    lift: Option<Arc<AlgebraicLift>>,
    shared: HashMap<Expr, RationalFunction>,
}

impl FieldWork {
    pub(super) fn new(limits: SymbolicMatrixLimits) -> Self {
        Self {
            limits,
            operations: 0,
            lift: None,
            shared: HashMap::new(),
        }
    }

    pub(super) fn from_exprs<'a>(
        entries: impl IntoIterator<Item = &'a Expr>,
        limits: SymbolicMatrixLimits,
    ) -> Result<Self, SymbolicMatrixError> {
        let lift = AlgebraicLift::from_exprs_default(entries)?.map(Arc::new);
        Ok(Self {
            lift,
            ..Self::new(limits)
        })
    }

    pub(super) fn expressions(&self) -> FieldExprs<'_> {
        FieldExprs {
            lift: self.lift.as_deref(),
            reciprocal: None,
        }
    }

    pub(super) fn has_extension(&self) -> bool {
        self.lift.is_some()
    }

    pub(super) fn algebraic_polynomial(
        &self,
        polynomial: &Polynomial,
        variable: &crate::Symbol,
    ) -> Result<Option<symrs_algebra::extension::ExtPoly>, SymbolicMatrixError> {
        // Keep rational factors on the indexed-root path.
        if let Some(lift) = &self.lift
            && polynomial.variables().iter().any(|v| v != variable)
        {
            return Ok(lift.univariate_in(polynomial, variable)?);
        }
        Ok(None)
    }

    pub(super) fn is_constant(&self, value: &RationalFunction) -> bool {
        self.is_scalar(value.numerator()) && self.is_scalar(value.denominator())
    }

    fn is_scalar(&self, polynomial: &Polynomial) -> bool {
        match &self.lift {
            Some(lift) => !lift.contains_parameters(polynomial),
            None => is_constant(polynomial),
        }
    }

    pub(super) fn nonzero_condition(
        &self,
        polynomial: &Polynomial,
    ) -> Result<Option<DomainCondition>, SymbolicMatrixError> {
        if self.is_scalar(polynomial) {
            return Ok(None);
        }
        let guard = self.expressions().polynomial(polynomial)?;
        check_expression(&guard, self.limits)?;
        Ok(Some(DomainCondition::NonZero(guard)))
    }

    pub(super) fn fork(&self) -> Self {
        Self {
            lift: self.lift.clone(),
            ..Self::new(self.limits)
        }
    }

    // Charge for row denominator clearing performed inside dense_modular.
    fn charge_rational_rows(
        &mut self,
        matrix: &DenseMatrix<BigRational>,
    ) -> Result<(), SymbolicMatrixError> {
        self.check_terms(&RationalFunction::one())?;
        for row in matrix.as_slice().chunks_exact(matrix.cols()) {
            let fractions = row.iter().filter(|x| !x.is_integer()).count();
            let stored = row.iter().filter(|x| !x.is_zero()).count();
            self.charge(stored + fractions + if fractions == 0 { 0 } else { 2 * stored })?;
        }
        Ok(())
    }

    pub(super) fn operations(&self) -> usize {
        self.operations
    }

    pub(super) fn remaining(&self) -> usize {
        self.limits
            .max_scalar_operations
            .min(self.limits.max_polynomial_operations)
            - self.operations
    }

    pub(super) fn charge(&mut self, count: usize) -> Result<(), SymbolicMatrixError> {
        crate::check_cancelled()?;
        for (resource, limit) in [
            (
                SymbolicMatrixResource::ScalarOperations,
                self.limits.max_scalar_operations,
            ),
            (
                SymbolicMatrixResource::PolynomialOperations,
                self.limits.max_polynomial_operations,
            ),
        ] {
            if count > limit - self.operations {
                return Err(resource_limit(resource, limit));
            }
        }
        self.operations += count;
        Ok(())
    }

    pub(super) fn parse(&mut self, expr: &Expr) -> Result<RationalFunction, SymbolicMatrixError> {
        if let Some(lift) = &self.lift {
            let lifted = lift.lift_expr(expr)?;
            return self.lower(&lifted);
        }
        self.lower(expr)
    }

    pub(super) fn metered<T, E>(
        &mut self,
        operation: impl FnOnce(&mut FieldMeter<'_>) -> Result<T, FieldError<E>>,
        arithmetic: impl FnOnce(E) -> SymbolicMatrixError,
    ) -> Result<T, SymbolicMatrixError> {
        let mut meter = FieldMeter {
            work: self,
            failure: None,
        };
        operation(&mut meter).map_err(|error| match error {
            FieldError::Cancelled(reason) => meter.failure.unwrap_or_else(|| reason.into()),
            FieldError::Arithmetic(error) => arithmetic(error),
            FieldError::NonUnit => symrs_algebra::extension::ExtensionError::DivisionByZero.into(),
            FieldError::Shape(_) => unreachable!("sparse kernels require no dense shape"),
        })
    }

    pub(super) fn add(
        &mut self,
        left: &RationalFunction,
        right: &RationalFunction,
    ) -> Result<RationalFunction, SymbolicMatrixError> {
        self.charge(1)?;
        symrs_algebra::linear::RingContext::add(self, left, right)
    }

    pub(super) fn mul(
        &mut self,
        left: &RationalFunction,
        right: &RationalFunction,
    ) -> Result<RationalFunction, SymbolicMatrixError> {
        self.charge(1)?;
        symrs_algebra::linear::RingContext::mul(self, left, right)
    }

    pub(super) fn finish(
        &self,
        result: RationalFunction,
    ) -> Result<RationalFunction, SymbolicMatrixError> {
        let result = if let Some(lift) = &self.lift {
            lift.reduce_preserving_poles(&result)?
        } else {
            result
        };
        self.check_terms(&result)?;
        Ok(result)
    }

    pub(super) fn polynomial_add(
        &mut self,
        left: &Polynomial,
        right: &Polynomial,
    ) -> Result<Polynomial, SymbolicMatrixError> {
        self.charge(1)?;
        self.finish_polynomial(left + right)
    }

    fn finish_polynomial(&self, value: Polynomial) -> Result<Polynomial, SymbolicMatrixError> {
        let value = match &self.lift {
            Some(lift) => lift.reduce_polynomial(&value)?,
            None => value,
        };
        self.check_term_bound(value.term_count())?;
        Ok(value)
    }

    pub(super) fn polynomial_mul(
        &mut self,
        left: &Polynomial,
        right: &Polynomial,
    ) -> Result<Polynomial, SymbolicMatrixError> {
        if polynomial_is_one(left) {
            return Ok(right.clone());
        }
        if polynomial_is_one(right) {
            return Ok(left.clone());
        }
        self.charge(1)?;
        self.check_term_product(left.term_count(), right.term_count())?;
        self.finish_polynomial(left.mul(right)?)
    }

    pub(super) fn polynomial_lcm(
        &mut self,
        left: Polynomial,
        right: &Polynomial,
    ) -> Result<Polynomial, SymbolicMatrixError> {
        if is_constant(right) {
            return Ok(left);
        }
        if is_constant(&left) {
            return Ok(right.clone());
        }
        // Work in the free polynomial ring until every entry divides its
        // scale. Reducing the lift first could destroy exact divisibility.
        self.charge(2)?;
        let ratio = RationalFunction::new(left, right.clone())?;
        let cofactor = ratio.numerator();
        self.check_term_product(cofactor.term_count(), right.term_count())?;
        Ok(right.mul(cofactor)?)
    }

    pub(super) fn quotient(
        &mut self,
        numerator: Polynomial,
        denominator: Polynomial,
    ) -> Result<RationalFunction, SymbolicMatrixError> {
        self.charge(1)?;
        let ratio = if polynomial_is_one(&denominator) {
            RationalFunction::from_polynomial(numerator)
        } else {
            RationalFunction::new(numerator, denominator)?
        };
        self.finish(ratio)
    }

    pub(super) fn check_terms(&self, value: &RationalFunction) -> Result<(), SymbolicMatrixError> {
        self.check_term_bound(value.numerator().term_count())?;
        if !is_constant(value.denominator()) {
            self.check_term_bound(value.denominator().term_count())?;
        }
        Ok(())
    }

    fn check_term_product(&self, left: usize, right: usize) -> Result<(), SymbolicMatrixError> {
        let count = left.checked_mul(right).ok_or_else(|| {
            resource_limit(
                SymbolicMatrixResource::PolynomialTerms,
                self.limits.max_polynomial_terms,
            )
        })?;
        self.check_term_bound(count)
    }

    pub(super) fn check_term_bound(&self, count: usize) -> Result<(), SymbolicMatrixError> {
        if count > self.limits.max_polynomial_terms {
            Err(resource_limit(
                SymbolicMatrixResource::PolynomialTerms,
                self.limits.max_polynomial_terms,
            ))
        } else {
            Ok(())
        }
    }

    // Track structural fill identically in a change of basis and a pivot step.
    pub(super) fn accumulate(
        &mut self,
        row: &mut FieldRow,
        column: usize,
        product: RationalFunction,
        stored: &mut usize,
    ) -> Result<(), SymbolicMatrixError> {
        use std::collections::btree_map::Entry;

        match row.entry(column) {
            Entry::Occupied(mut entry) => {
                let value = self.add(entry.get(), &product)?;
                if value.is_zero() {
                    entry.remove();
                    *stored -= 1;
                } else {
                    entry.insert(value);
                }
            }
            Entry::Vacant(entry) => {
                if *stored == self.limits.max_nonzero_entries {
                    return Err(resource_limit(
                        SymbolicMatrixResource::MatrixEntries,
                        *stored,
                    ));
                }
                entry.insert(product);
                *stored += 1;
            }
        }
        Ok(())
    }

    pub(super) fn read_row(
        &mut self,
        entries: &BTreeMap<usize, Expr>,
        offset: usize,
    ) -> Result<FieldRow, SymbolicMatrixError> {
        let mut row = BTreeMap::new();
        crate::check_cancelled()?;
        for (&column, expression) in entries {
            let value = self.parse(expression)?;
            if !value.is_zero() {
                row.insert(offset + column, value);
            }
        }
        Ok(row)
    }
}

// In a polynomial matrix, each monomial in a row gives a rational vector
// across the columns. Dependencies between the stacked columns give unit
// shears that cancel those terms before any polynomial products are formed.
#[derive(Default)]
pub(super) struct PolynomialShears {
    columns: Vec<Shear>,
    rows: Vec<Shear>,
}

struct Shear {
    target: usize,
    source: usize,
    factor: RationalFunction,
}

impl PolynomialShears {
    pub(super) fn plan(
        rows: &[FieldRow],
        work: &mut FieldWork,
    ) -> Result<Self, SymbolicMatrixError> {
        let mut entries = rows.iter().flat_map(FieldRow::values);
        if !entries.clone().any(|v| v.numerator().term_count() > 1)
            || entries.any(|v| !is_constant(v.denominator()))
        {
            return Ok(Self::default());
        }
        let columns = Self::dependencies(rows, true, work)?;
        let rows = Self::dependencies(rows, false, work)?;
        Ok(Self { columns, rows })
    }

    pub(super) fn is_empty(&self) -> bool {
        self.columns.is_empty() && self.rows.is_empty()
    }

    pub(super) fn apply(
        &self,
        rows: &mut [FieldRow],
        stored: &mut usize,
        work: &mut FieldWork,
    ) -> Result<(), SymbolicMatrixError> {
        for shear in &self.columns {
            shear.add_column(rows, &shear.factor.neg(), stored, work)?;
        }
        for shear in &self.rows {
            let [source, target] = rows
                .get_disjoint_mut([shear.source, shear.target])
                .expect("distinct row indices");
            let factor = shear.factor.neg();
            for (&j, value) in source {
                let product = work.mul(value, &factor)?;
                work.accumulate(target, j, product, stored)?;
            }
        }
        Ok(())
    }

    // Sources are independent lines and targets are dependent ones. No
    // source was modified, so reversing the sign undoes the entire basis change.
    pub(super) fn restore_columns(
        &self,
        rows: &mut [FieldRow],
        stored: &mut usize,
        work: &mut FieldWork,
    ) -> Result<bool, SymbolicMatrixError> {
        for shear in &self.columns {
            shear.add_column(rows, &shear.factor, stored, work)?;
        }
        Ok(!self.columns.is_empty())
    }

    fn dependencies(
        rows: &[FieldRow],
        columns: bool,
        work: &mut FieldWork,
    ) -> Result<Vec<Shear>, SymbolicMatrixError> {
        let mut terms = BTreeMap::new();
        let mut private = BTreeMap::new();
        for (i, row) in rows.iter().enumerate() {
            for (&j, value) in row {
                crate::check_cancelled()?;
                let (line, index) = if columns { (j, i) } else { (i, j) };
                let p = value.numerator();
                for (powers, coefficient) in p.terms() {
                    crate::check_cancelled()?;
                    let monomial: Vec<_> = p
                        .variables()
                        .iter()
                        .zip(powers.iter().copied())
                        .filter(|&(_, e)| e != 0)
                        .collect();
                    if monomial.is_empty() {
                        *private.entry(line).or_insert(0usize) += 1;
                    } else {
                        terms
                            .entry((index, monomial))
                            .or_insert_with(Vec::new)
                            .push((line, coefficient));
                    }
                }
            }
        }
        // Private terms (including the spectral variable on the diagonal)
        // cannot cancel. Exclude them from the projection and price their fill.
        let mut vectors = BTreeMap::new();
        for (key, terms) in terms.into_values().enumerate() {
            crate::check_cancelled()?;
            if let [(line, _)] = terms.as_slice() {
                *private.entry(*line).or_default() += 1;
                continue;
            }
            for (line, coefficient) in terms {
                vectors
                    .entry(line)
                    .or_insert_with(BTreeMap::new)
                    .insert(key, coefficient.clone());
            }
        }
        let mut basis = OnlineBasis::new(BigRational::zero(), PivotDirection::Ascending);
        let mut pivots = Vec::new();
        let mut shears = Vec::new();
        // Leave the independent, more expensive columns for the last pivots.
        for (target, vector) in vectors.into_iter().rev() {
            let saved = vector.len();
            let coordinates = work.metered(
                |meter| basis.insert_with_coordinates_metered(vector, meter),
                |never| match never {},
            )?;
            let Some(coordinates) = coordinates else {
                pivots.push(target);
                continue;
            };
            let fill = coordinates
                .keys()
                .map(|&i| private.get(&pivots[i]).copied().unwrap_or_default())
                .sum::<usize>();
            if saved > fill {
                shears.extend(coordinates.into_iter().map(|(i, weight)| Shear {
                    target,
                    source: pivots[i],
                    factor: RationalFunction::from_rational(weight),
                }));
            }
        }
        Ok(shears)
    }
}

impl Shear {
    fn add_column(
        &self,
        rows: &mut [FieldRow],
        factor: &RationalFunction,
        stored: &mut usize,
        work: &mut FieldWork,
    ) -> Result<(), SymbolicMatrixError> {
        for row in rows {
            crate::check_cancelled()?;
            if let Some(value) = row.get(&self.source) {
                let product = work.mul(value, factor)?;
                work.accumulate(row, self.target, product, stored)?;
            }
        }
        Ok(())
    }
}

// WorkMeter stops kernels with Cancelled. Keep the original error so a caller
// can distinguish an exhausted symbolic budget from an ambient interruption.
pub(super) struct FieldMeter<'a> {
    work: &'a mut FieldWork,
    failure: Option<SymbolicMatrixError>,
}

impl WorkMeter for FieldMeter<'_> {
    fn charge(&mut self, count: usize) -> Result<(), crate::Cancelled> {
        self.work.charge(count).map_err(|error| {
            self.failure = Some(error);
            crate::Cancelled::requested()
        })
    }
}

// Kernel checkpoints account for work. Ring operations still enforce term
// bounds and reduce every intermediate modulo the minimal polynomial.
impl symrs_algebra::linear::RingContext<RationalFunction> for FieldWork {
    type Error = SymbolicMatrixError;

    fn zero(&self) -> RationalFunction {
        RationalFunction::zero()
    }
    fn one(&self) -> RationalFunction {
        RationalFunction::one()
    }
    fn try_is_zero(&self, x: &RationalFunction) -> Result<bool, Self::Error> {
        Ok(x.is_zero())
    }

    fn add(
        &self,
        left: &RationalFunction,
        right: &RationalFunction,
    ) -> Result<RationalFunction, SymbolicMatrixError> {
        let (ln, ld) = term_counts(left);
        let (rn, rd) = term_counts(right);
        self.check_term_product(ln, rd)?;
        self.check_term_product(rn, ld)?;
        self.check_term_product(ld, rd)?;
        self.finish(left.add(right)?)
    }

    fn sub(
        &self,
        x: &RationalFunction,
        y: &RationalFunction,
    ) -> Result<RationalFunction, Self::Error> {
        self.add(x, &y.neg())
    }

    fn mul(
        &self,
        left: &RationalFunction,
        right: &RationalFunction,
    ) -> Result<RationalFunction, SymbolicMatrixError> {
        let (ln, ld) = term_counts(left);
        let (rn, rd) = term_counts(right);
        self.check_term_product(ln, rn)?;
        self.check_term_product(ld, rd)?;
        self.finish(left.mul(right)?)
    }
}

// Shifted coefficient matrices reuse entire polynomial subexpressions across
// separate entries, often with a different scale in each column.
fn shared_arithmetic(expr: &Expr) -> bool {
    expr.shared_node_id().is_some()
        && matches!(
            expr.view(),
            ExprView::Add(_) | ExprView::Mul(_) | ExprView::Pow { .. }
        )
}

impl ExprLowerer for FieldWork {
    type Value = RationalFunction;
    type Error = SymbolicMatrixError;
    type Power = u32;
    const SIGNED_POWERS: bool = true;

    fn atom(&mut self, expr: &Expr) -> Result<Option<Self::Value>, Self::Error> {
        if shared_arithmetic(expr)
            && let Some(value) = self.shared.get(expr)
        {
            return Ok(Some(value.clone()));
        }
        let value = match expr.view() {
            ExprView::Rational(rational) => RationalFunction::from_rational(rational.clone()),
            ExprView::Symbol(symbol) => RationalFunction::variable(symbol.clone()),
            ExprView::Add(terms)
                if expr.is_unguarded_polynomial() && terms.iter().all(is_monomial) =>
            {
                // Lower all coefficients at once. No products of sums can
                // expand here; the input length bounds the monomial count.
                self.check_term_bound(terms.len())?;
                self.charge(terms.len() - 1)?;
                self.finish(RationalFunction::from_polynomial(Polynomial::from_expr(
                    expr,
                )?))?
            }
            _ => return Ok(None),
        };
        Ok(Some(value))
    }

    fn unsupported(&self, node: &Expr) -> Self::Error {
        RationalFunctionError::UnsupportedExpression(node.to_string()).into()
    }

    fn overflow(&self, _: &Expr) -> Self::Error {
        RationalFunctionError::ExponentOverflow.into()
    }

    fn sum(&mut self, terms: Vec<Self::Value>) -> Result<Self::Value, Self::Error> {
        let mut terms = terms.into_iter();
        let first = terms.next().expect("Expr sums have operands");
        terms.try_fold(first, |sum, term| self.add(&sum, &term))
    }

    fn product(&mut self, factors: Vec<Self::Value>) -> Result<Self::Value, Self::Error> {
        let mut factors = factors.into_iter();
        let first = factors.next().expect("Expr products have operands");
        factors.try_fold(first, |product, factor| self.mul(&product, &factor))
    }

    fn power(
        &mut self,
        base: Self::Value,
        power: u32,
        inverse: bool,
    ) -> Result<Self::Value, Self::Error> {
        let base = if inverse { base.reciprocal()? } else { base };
        pow_by(RationalFunction::one(), base, power as usize, |a, b| {
            self.mul(a, b)
        })
    }

    fn finish_node(&mut self, expr: &Expr, value: Self::Value) -> Result<Self::Value, Self::Error> {
        self.check_terms(&value)?;
        if shared_arithmetic(expr) {
            self.shared.insert(expr.clone(), value.clone());
        }
        Ok(value)
    }
}

#[derive(Default)]
pub(super) struct FieldExprs<'a> {
    lift: Option<&'a AlgebraicLift>,
    reciprocal: Option<(Polynomial, Expr)>,
}

impl FieldExprs<'_> {
    fn polynomial(&self, p: &Polynomial) -> Result<Expr, SymbolicMatrixError> {
        self.lower(p.to_expr())
    }

    pub(super) fn lower(&self, expr: Expr) -> Result<Expr, SymbolicMatrixError> {
        match self.lift {
            Some(lift) => Ok(lift.lower_expr(&expr)?),
            None => Ok(expr),
        }
    }

    pub(super) fn element(&self, element: &symrs_algebra::extension::AlgExtElem) -> Expr {
        match self.lift {
            Some(lift) => lift.lower_element(element),
            None => element.to_expr(),
        }
    }

    pub(super) fn convert(
        &mut self,
        value: &RationalFunction,
    ) -> Result<Expr, SymbolicMatrixError> {
        let numerator = self.polynomial(value.numerator())?;
        let denominator = value.denominator();
        if denominator.variables().is_empty() {
            return Ok(numerator);
        }
        // Adjacent entries often share the canonical denominator.
        let inverse = match &self.reciprocal {
            Some((previous, inverse)) if previous == denominator => inverse.clone(),
            _ => {
                let inverse = Expr::pow(self.polynomial(denominator)?, -1)
                    .map_err(RationalFunctionError::from)?;
                self.reciprocal = Some((denominator.clone(), inverse.clone()));
                inverse
            }
        };
        Ok(Expr::mul([numerator, inverse]))
    }
}

fn is_monomial(term: &Expr) -> bool {
    let factors = match term.view() {
        ExprView::Mul(factors) => factors,
        _ => std::slice::from_ref(term),
    };
    factors.iter().all(|factor| match factor.view() {
        ExprView::Rational(_) | ExprView::Symbol(_) => true,
        ExprView::Pow { base, exponent } => {
            base.as_symbol().is_some() && exponent.to_u32().is_some()
        }
        _ => false,
    })
}

fn term_counts(value: &RationalFunction) -> (usize, usize) {
    (
        value.numerator().term_count(),
        value.denominator().term_count(),
    )
}

pub(super) fn is_constant(polynomial: &Polynomial) -> bool {
    polynomial
        .terms()
        .all(|(exponents, _)| exponents.iter().all(|&exponent| exponent == 0))
}

fn polynomial_is_one(polynomial: &Polynomial) -> bool {
    polynomial.term_count() == 1
        && polynomial.terms().any(|(exponents, coefficient)| {
            coefficient.is_one() && exponents.iter().all(|&exponent| exponent == 0)
        })
}
