//! Reusable sparse callbacks for external nonlinear optimizers.

use std::collections::{BTreeMap, BTreeSet};

use symrs_core::{BudgetExceeded, Expr, Symbol};

use crate::ad::{
    SparseAdError, SparseMatrix, SparsityPattern, bounded_free_symbols, sparse_gradient,
    sparse_hessian, sparse_jacobian,
};
use crate::coloring::JacobianColoring;
use crate::kkt::NlpProblem;

use super::NlpError;
use super::expression::{Program, fresh_auxiliary_symbols, validate_parameters};

/// Numeric CSR data: `(data, column_indices, row_offsets, (rows, cols))`.
pub type CsrMatrix = (Vec<f64>, Vec<usize>, Vec<usize>, (usize, usize));

/// Numeric COO data: `(values, row_indices, column_indices, (rows, cols))`.
pub type CooMatrix = (Vec<f64>, Vec<usize>, Vec<usize>, (usize, usize));

/// Binary64 sparse matrix values compiled once in fixed CSR order.
pub struct SparseMatrixEvaluator {
    pattern: SparsityPattern,
    program: Program,
    input_len: usize,
}

/// Compiled callbacks with fixed derivative structures for one nonlinear program.
/// Decision values follow declaration order; constraints and multipliers follow
/// equality-then-inequality order with the original residual signs.
pub struct NlpEvaluator {
    objective: Program,
    gradient: Program,
    constraints: Program,
    jacobian: SparseMatrixEvaluator,
    hessian: SparseMatrixEvaluator,
}

impl NlpProblem {
    /// Compiles objective, constraints, and sparse derivatives for repeated evaluation.
    ///
    /// # Errors
    /// Returns an error for invalid parameters, failed symbolic differentiation, or
    /// expressions outside the supported binary64 evaluation language.
    pub fn compile_numeric(
        &self,
        parameters: &BTreeMap<Symbol, f64>,
    ) -> Result<NlpEvaluator, NlpError> {
        let variables = self.variables();
        let constraints: Vec<_> = self
            .equalities()
            .iter()
            .chain(self.inequalities())
            .cloned()
            .collect();
        let sources: Vec<_> = std::iter::once(self.objective().clone())
            .chain(constraints.iter().cloned())
            .collect();
        let symbols = bounded_free_symbols(&sources)?;
        validate_parameters(variables, &symbols, parameters)?;

        let objective = Program::compile([self.objective()], variables, parameters)?;
        let gradient = Program::compile(
            &sparse_gradient(self.objective(), variables)?,
            variables,
            parameters,
        )?;
        let constraints_values = Program::compile(&constraints, variables, parameters)?;
        let jacobian = sparse_jacobian(&constraints, variables)?;
        let jacobian = SparseMatrixEvaluator::compile(
            jacobian.pattern().clone(),
            jacobian.values(),
            variables,
            parameters,
        )?;
        let hessian = compile_lagrangian_hessian(&sources, variables, symbols, parameters)?;
        Ok(NlpEvaluator {
            objective,
            gradient,
            constraints: constraints_values,
            jacobian,
            hessian,
        })
    }
}

impl SparseMatrix {
    /// Compiles structural entries for evaluation against the given ordered variables.
    /// Other symbols must be bound in `parameters`.
    ///
    /// # Errors
    /// Returns an error for duplicate variables, invalid parameters, or unsupported expressions.
    pub fn compile_numeric(
        &self,
        variables: &[Symbol],
        parameters: &BTreeMap<Symbol, f64>,
    ) -> Result<SparseMatrixEvaluator, NlpError> {
        let mut unique = BTreeSet::new();
        for symbol in variables {
            if !unique.insert(symbol) {
                return Err(SparseAdError::DuplicateVariable(symbol.clone()).into());
            }
        }
        let symbols = bounded_free_symbols(self.values())?;
        validate_parameters(variables, &symbols, parameters)?;
        SparseMatrixEvaluator::compile(self.pattern().clone(), self.values(), variables, parameters)
    }
}

impl NlpEvaluator {
    /// Shape of the constraint Jacobian, `(constraint_count, variable_count)`.
    pub fn shape(&self) -> (usize, usize) {
        self.jacobian.shape()
    }

    /// Evaluates the objective; errors on invalid input or a nonfinite result.
    pub fn objective(&self, x: &[f64]) -> Result<f64, NlpError> {
        self.evaluate_primal(x, &self.objective, "objective")
            .map(|values| values[0])
    }

    /// Evaluates the dense objective gradient in variable order.
    pub fn gradient(&self, x: &[f64]) -> Result<Vec<f64>, NlpError> {
        self.evaluate_primal(x, &self.gradient, "objective gradient")
    }

    /// Evaluates the original constraint residuals, equalities then inequalities.
    pub fn constraints(&self, x: &[f64]) -> Result<Vec<f64>, NlpError> {
        self.evaluate_primal(x, &self.constraints, "constraints")
    }

    /// Constraint Jacobian entries in fixed, row-major order.
    pub fn jacobian_values(&self, x: &[f64]) -> Result<Vec<f64>, NlpError> {
        validate_input("decision point", x, self.shape().1)?;
        self.jacobian.evaluate_with(|i| x[i], "constraint Jacobian")
    }

    /// Direct recovery plan for the fixed constraint Jacobian, in the same
    /// CSR order as [`Self::jacobian_values`].
    pub fn jacobian_coloring(&self) -> Result<JacobianColoring, BudgetExceeded> {
        self.jacobian.color_jacobian()
    }

    /// Row and column indices matching `jacobian_values`.
    pub fn jacobian_structure(&self) -> (Vec<usize>, Vec<usize>) {
        self.jacobian.structure()
    }

    /// Constraint Jacobian in numeric COO format.
    pub fn jacobian_coo(&self, x: &[f64]) -> Result<CooMatrix, NlpError> {
        self.jacobian_values(x)
            .map(|values| self.jacobian.coo(values))
    }

    /// Constraint Jacobian in numeric CSR format.
    pub fn jacobian_csr(&self, x: &[f64]) -> Result<CsrMatrix, NlpError> {
        self.jacobian_values(x)
            .map(|values| self.jacobian.csr(values))
    }

    /// Lower-triangular entries of `∇²ₓ(obj_factor * f + lagrangeᵀ * c)`.
    pub fn hessian_values(
        &self,
        x: &[f64],
        lagrange: &[f64],
        obj_factor: f64,
    ) -> Result<Vec<f64>, NlpError> {
        let (constraints, variables) = self.shape();
        validate_input("decision point", x, variables)?;
        validate_input("constraint multipliers", lagrange, constraints)?;
        validate_input("objective factor", &[obj_factor], 1)?;
        self.hessian.evaluate_with(
            |i| match i.cmp(&variables) {
                std::cmp::Ordering::Less => x[i],
                std::cmp::Ordering::Equal => obj_factor,
                std::cmp::Ordering::Greater => lagrange[i - variables - 1],
            },
            "Lagrangian Hessian",
        )
    }

    /// Lower-triangular row and column indices matching `hessian_values`.
    pub fn hessian_structure(&self) -> (Vec<usize>, Vec<usize>) {
        self.hessian.structure()
    }

    /// Lower triangle (including diagonal) of the Lagrangian Hessian in COO format.
    pub fn hessian_coo(
        &self,
        x: &[f64],
        lagrange: &[f64],
        obj_factor: f64,
    ) -> Result<CooMatrix, NlpError> {
        self.hessian_values(x, lagrange, obj_factor)
            .map(|values| self.hessian.coo(values))
    }

    fn evaluate_primal(
        &self,
        x: &[f64],
        program: &Program,
        output: &'static str,
    ) -> Result<Vec<f64>, NlpError> {
        validate_input("decision point", x, self.shape().1)?;
        evaluate(program, x, output)
    }
}

impl SparseMatrixEvaluator {
    /// Selects compressed Jacobian seeds for this fixed sparse structure.
    pub fn color_jacobian(&self) -> Result<JacobianColoring, BudgetExceeded> {
        self.pattern.color_jacobian()
    }

    /// Evaluates structural entries in CSR order, retaining explicit zeros.
    pub fn values(&self, x: &[f64]) -> Result<Vec<f64>, NlpError> {
        validate_input("matrix input", x, self.input_len)?;
        evaluate(&self.program, x, "sparse matrix")
    }

    /// Evaluates the matrix in COO format.
    pub fn evaluate_coo(&self, x: &[f64]) -> Result<CooMatrix, NlpError> {
        self.values(x).map(|values| self.coo(values))
    }

    /// Evaluates the matrix in CSR format.
    pub fn evaluate_csr(&self, x: &[f64]) -> Result<CsrMatrix, NlpError> {
        self.values(x).map(|values| self.csr(values))
    }

    fn evaluate_with(
        &self,
        input: impl Fn(usize) -> f64,
        output: &'static str,
    ) -> Result<Vec<f64>, NlpError> {
        self.program
            .evaluate_with(input)
            .ok_or(NlpError::EvaluationDomain(output))
    }

    fn compile<'a>(
        pattern: SparsityPattern,
        expressions: impl IntoIterator<Item = &'a Expr>,
        variables: &[Symbol],
        parameters: &BTreeMap<Symbol, f64>,
    ) -> Result<Self, NlpError> {
        let program = Program::compile(expressions, variables, parameters)?;
        Ok(Self {
            pattern,
            program,
            input_len: variables.len(),
        })
    }

    fn shape(&self) -> (usize, usize) {
        (self.pattern.rows(), self.pattern.cols())
    }

    fn structure(&self) -> (Vec<usize>, Vec<usize>) {
        let rows = self
            .pattern
            .row_offsets()
            .windows(2)
            .enumerate()
            .flat_map(|(row, bounds)| std::iter::repeat_n(row, bounds[1] - bounds[0]))
            .collect();
        (rows, self.pattern.column_indices().to_vec())
    }

    fn coo(&self, values: Vec<f64>) -> CooMatrix {
        let (rows, columns) = self.structure();
        (values, rows, columns, self.shape())
    }

    fn csr(&self, values: Vec<f64>) -> CsrMatrix {
        (
            values,
            self.pattern.column_indices().to_vec(),
            self.pattern.row_offsets().to_vec(),
            self.shape(),
        )
    }
}

fn compile_lagrangian_hessian(
    sources: &[Expr],
    variables: &[Symbol],
    symbols: BTreeSet<Symbol>,
    parameters: &BTreeMap<Symbol, f64>,
) -> Result<SparseMatrixEvaluator, NlpError> {
    let weights = fresh_auxiliary_symbols(symbols, variables, sources.len());
    let lagrangian = Expr::add(
        sources
            .iter()
            .zip(&weights)
            .map(|(expr, weight)| Expr::mul([Expr::symbol(weight.name()), expr.clone()])),
    );
    let hessian = sparse_hessian(&lagrangian, variables)?;
    let full = hessian.pattern();
    let lower = |row| full.row(row).partition_point(|&column| column <= row);
    let pattern = SparsityPattern::from_sorted_rows(
        full.cols(),
        (0..full.rows()).map(|r| full.row(r)[..lower(r)].iter().copied()),
    );
    let expressions = (0..full.rows()).flat_map(|row| {
        let start = full.row_offsets()[row];
        &hessian.values()[start..start + lower(row)]
    });
    let inputs: Vec<_> = variables.iter().cloned().chain(weights).collect();
    SparseMatrixEvaluator::compile(pattern, expressions, &inputs, parameters)
}

fn validate_input(input: &'static str, values: &[f64], expected: usize) -> Result<(), NlpError> {
    if values.len() != expected {
        return Err(NlpError::EvaluationShape {
            input,
            expected,
            actual: values.len(),
        });
    }
    if let Some(index) = values.iter().position(|v| !v.is_finite()) {
        return Err(NlpError::NonfiniteInput { input, index });
    }
    Ok(())
}

fn evaluate(program: &Program, x: &[f64], output: &'static str) -> Result<Vec<f64>, NlpError> {
    program
        .evaluate(x)
        .ok_or(NlpError::EvaluationDomain(output))
}
