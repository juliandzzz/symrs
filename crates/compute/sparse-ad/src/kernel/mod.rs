//! Standalone binary64 sparse matrix kernels with symbol-major batch inputs.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use num_traits::{Signed, ToPrimitive, Zero};
use symrs::math::{
    CodegenError, OptimizationError, emit_optimized_c, emit_optimized_rust, generate_c_source,
    generate_rust_source, optimize_for_evaluation,
};
use symrs_core::{
    AlgebraicRewrite, BudgetExceeded, DomainCondition, Expr, ExprView, Symbol, WorkGuard,
};
use thiserror::Error;

use super::ad::{SparseAdError, SparseMatrix, bounded_free_symbols};

mod emit;
use emit::Emitter;

/// Independent resource bounds for sparse kernel generation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KernelLimits {
    pub max_inputs: usize,
    pub max_entries: usize,
    pub max_source_bytes: usize,
    pub max_entry_edges: usize,
}

impl Default for KernelLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl KernelLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_inputs: usize::MAX,
            max_entries: usize::MAX,
            max_source_bytes: usize::MAX,
            max_entry_edges: usize::MAX,
        }
    }

    #[must_use]
    pub const fn with_max_inputs(mut self, value: usize) -> Self {
        self.max_inputs = value;
        self
    }

    #[must_use]
    pub const fn with_max_entries(mut self, value: usize) -> Self {
        self.max_entries = value;
        self
    }

    #[must_use]
    pub const fn with_max_source_bytes(mut self, value: usize) -> Self {
        self.max_source_bytes = value;
        self
    }

    #[must_use]
    pub const fn with_max_entry_edges(mut self, value: usize) -> Self {
        self.max_entry_edges = value;
        self
    }
}

/// Target source language.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KernelLanguage {
    C99,
    Rust,
}

/// Coordinate metadata emitted alongside the values. Both formats keep CSR order.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SparseStorage {
    Csr,
    Coo,
}

/// Failure before emitting a source artifact.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum KernelError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("sparse kernel entry work: {0}")]
    Budget(#[from] BudgetExceeded),
    #[error(
        "invalid sparse kernel identifier {0:?}; use 1–48 lowercase ASCII letters, digits or underscores, starting with a letter"
    )]
    InvalidName(String),
    #[error("duplicate kernel input {0:?}")]
    DuplicateInput(Symbol),
    #[error("value {entry} refers to undeclared kernel input {symbol:?}")]
    UndeclaredInput { entry: usize, symbol: Symbol },
    #[error("{resource} exceeds limit {limit}")]
    ResourceLimit {
        resource: &'static str,
        limit: usize,
    },
    #[error("cannot inspect sparse value {entry}: {source}")]
    Expression { entry: usize, source: SparseAdError },
    #[error("cannot generate sparse value {entry}: {source}")]
    Codegen { entry: usize, source: CodegenError },
    #[error("cannot optimize sparse value {entry}: {source}")]
    Optimization {
        entry: usize,
        source: OptimizationError,
    },
}

/// A self-contained source artifact with static coordinates and value evaluators.
#[derive(Clone, Debug)]
pub struct SparseKernel {
    namespace: String,
    source: String,
}

impl SparseKernel {
    /// Returns the Rust module name or the C99 exported-symbol prefix.
    pub fn namespace(&self) -> &str {
        &self.namespace
    }

    /// Returns the complete standalone source.
    pub fn source(&self) -> &str {
        &self.source
    }
}

impl SparseMatrix {
    /// Emits fixed coordinates and scalar and batch value kernels for a sparse matrix.
    ///
    /// `variables` defines the positional input order, including parameters used in
    /// stored expressions. `name` becomes part of the namespace `symrs_sparse_{name}`.
    ///
    /// Rust emits a module with `values(input, output)` and
    /// `batch(input, points, output)` taking binary64 slices and returning
    /// `Result<(), KernelRuntimeError>`. C99 emits `<namespace>_values(input,
    /// input_len, output, output_len)` and `<namespace>_batch(input, input_len,
    /// points, output, output_len)`; buffers must be valid and non-overlapping
    /// (`NULL` is allowed for length zero). C99 returns 0 on success, 1 for a domain
    /// violation, 2 for nonfinite input, 3 for a nonfinite intermediate or final
    /// result, or 4 for bad shape.
    ///
    /// Batch input and output are contiguous by variable and stored entry,
    /// respectively: `input[variable*points + point]`,
    /// `output[entry*points + point]`. Both buffers must match these exact sizes.
    /// On failure output may be partially written. Each target exposes metadata
    /// `ROWS`, `COLS`, `NNZ`, `INPUTS`, `COLUMN_INDICES` and either `ROW_OFFSETS`
    /// (CSR) or `ROW_INDICES` (COO); C99 prefixes their lowercase equivalents with
    /// its namespace and stores an unused zero sentinel for empty arrays.
    ///
    /// Nonzero guards on direct denominator inputs are enforced by the retained
    /// negative power operation. Compound or unmatched guards remain unsupported.
    ///
    /// # Errors
    /// Returns an error for bad names, duplicate or omitted inputs, resource
    /// limits, or expressions that cannot be lowered by the corresponding numeric
    /// emitter. Explicit symbolic guards are not discarded if unsupported.
    pub fn emit_kernel(
        &self,
        variables: &[Symbol],
        name: &str,
        language: KernelLanguage,
        storage: SparseStorage,
    ) -> Result<SparseKernel, KernelError> {
        self.emit_kernel_with_limits(variables, name, language, storage, KernelLimits::default())
    }

    /// Like [`Self::emit_kernel`], with explicit generation limits.
    pub fn emit_kernel_with_limits(
        &self,
        variables: &[Symbol],
        name: &str,
        language: KernelLanguage,
        storage: SparseStorage,
        limits: KernelLimits,
    ) -> Result<SparseKernel, KernelError> {
        let bytes = name.as_bytes();
        if bytes.len() > 48
            || !bytes.first().is_some_and(u8::is_ascii_lowercase)
            || !bytes
                .iter()
                .all(|&b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
        {
            return Err(KernelError::InvalidName(name.to_owned()));
        }
        let pattern = self.pattern();
        bound("kernel inputs", variables.len(), limits.max_inputs)?;
        bound("kernel entries", self.values().len(), limits.max_entries)?;
        let mut inputs = BTreeMap::new();
        for (index, variable) in variables.iter().enumerate() {
            if inputs.insert(variable, index).is_some() {
                return Err(KernelError::DuplicateInput(variable.clone()));
            }
        }
        let namespace = format!("symrs_sparse_{name}");
        let mut emitter = Emitter::new(
            language,
            &namespace,
            variables.len(),
            self.values().len(),
            limits.max_source_bytes,
        );
        emitter.metadata(pattern, storage);
        for (index, value) in self.values().iter().enumerate() {
            symrs_core::check_cancelled()?;
            emitter.entry(lower_entry(
                index,
                value,
                &inputs,
                language,
                limits.max_entry_edges,
            )?)?;
        }
        let source = emitter.finish()?;
        Ok(SparseKernel { namespace, source })
    }
}

/// Emits a sparse matrix kernel. See [`SparseMatrix::emit_kernel`] for the generated interface.
pub fn generate_sparse_kernel(
    matrix: &SparseMatrix,
    variables: &[Symbol],
    name: &str,
    language: KernelLanguage,
    storage: SparseStorage,
) -> Result<SparseKernel, KernelError> {
    matrix.emit_kernel(variables, name, language, storage)
}

/// Like [`generate_sparse_kernel`], with explicit generation limits.
pub fn generate_sparse_kernel_with_limits(
    matrix: &SparseMatrix,
    variables: &[Symbol],
    name: &str,
    language: KernelLanguage,
    storage: SparseStorage,
    limits: KernelLimits,
) -> Result<SparseKernel, KernelError> {
    matrix.emit_kernel_with_limits(variables, name, language, storage, limits)
}

struct Entry {
    index: usize,
    inputs: Vec<usize>,
    source: String,
    optimized: bool,
}

fn lower_entry(
    index: usize,
    value: &Expr,
    inputs: &BTreeMap<&Symbol, usize>,
    language: KernelLanguage,
    max_entry_edges: usize,
) -> Result<Entry, KernelError> {
    let symbols = |expr: &Expr| {
        bounded_free_symbols(std::slice::from_ref(expr)).map_err(|source| KernelError::Expression {
            entry: index,
            source,
        })
    };
    let used = symbols(value)?;
    let positional = used
        .iter()
        .map(|symbol| {
            inputs
                .get(symbol)
                .copied()
                .ok_or_else(|| KernelError::UndeclaredInput {
                    entry: index,
                    symbol: symbol.clone(),
                })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let codegen = |source| KernelError::Codegen {
        entry: index,
        source,
    };
    let optimized = polynomial_entry(value, index, max_entry_edges)?;
    let value = scalar_value(value, index, max_entry_edges)?;
    let positional = if matches!(value, Cow::Owned(_)) {
        // Exact normalization of the value-only expression may erase inputs.
        symbols(&value)?
            .iter()
            .map(|symbol| inputs[symbol])
            .collect()
    } else {
        positional
    };
    let source = if optimized {
        let program =
            optimize_for_evaluation(&value).map_err(|source| KernelError::Optimization {
                entry: index,
                source,
            })?;
        let name = format!("value_{index}");
        match language {
            KernelLanguage::C99 => emit_optimized_c(&program, &name),
            KernelLanguage::Rust => emit_optimized_rust(&program, &name),
        }
    } else {
        match language {
            KernelLanguage::C99 => generate_c_source(&value),
            KernelLanguage::Rust => generate_rust_source(&value),
        }
    }
    .map_err(codegen)?;
    Ok(Entry {
        index,
        inputs: positional,
        source,
        optimized,
    })
}

fn scalar_value(
    value: &Expr,
    entry: usize,
    max_entry_edges: usize,
) -> Result<Cow<'_, Expr>, KernelError> {
    if value.domain_conditions().is_empty() {
        return Ok(Cow::Borrowed(value));
    }
    let unsupported = || KernelError::Codegen {
        entry,
        source: CodegenError::UnsupportedExpression,
    };
    let mut guards = BTreeSet::new();
    for condition in value.domain_conditions() {
        let DomainCondition::NonZero(base) = condition else {
            return Err(unsupported());
        };
        guards.insert(base.as_symbol().ok_or_else(unsupported)?.clone());
    }

    // The algebraic projection can visit shared subtrees repeatedly.
    let mut pending = vec![value];
    let mut work = WorkGuard::with_limit(Some(max_entry_edges));
    while let Some(node) = pending.pop() {
        work.charge(1 + node.children().len())?;
        pending.extend(node.children());
    }
    let projected = AlgebraicRewrite
        .simplify(value, &[], 0)
        .expect("algebraic projection with no rewrites cannot fail")
        .expression;

    // Prove the projected scalar checks every removed guard. The direct
    // emitter checks negative powers of a symbol with an exact binary64
    // comparison to zero; only the projected DAG establishes that check.
    projected.visit_unique(|node| {
        if let ExprView::Pow { base, exponent } = node.view()
            && exponent.is_negative()
            && let Some(symbol) = base.as_symbol()
        {
            guards.remove(symbol);
        }
    });
    if !guards.is_empty() {
        return Err(unsupported());
    }
    Ok(Cow::Owned(projected))
}

fn polynomial_entry(
    value: &Expr,
    entry: usize,
    max_entry_edges: usize,
) -> Result<bool, KernelError> {
    if !value.domain_conditions().is_empty() {
        return Ok(false);
    }
    let mut polynomial = true;
    let mut work = WorkGuard::with_limit(Some(max_entry_edges));
    let mut invalid_literal = None;
    for node in value.subexprs() {
        work.charge(1 + node.children().len())?;
        match node.view() {
            ExprView::Rational(r)
                if !r.is_zero() && !r.to_f64().is_some_and(|x| x.is_finite() && x != 0.0) =>
            {
                invalid_literal.get_or_insert_with(|| CodegenError::UnrepresentableRational {
                    numerator: r.numer().to_string(),
                    denominator: r.denom().to_string(),
                });
            }
            ExprView::Pow { exponent, .. } if exponent.is_negative() => polynomial = false,
            ExprView::Function { .. } | ExprView::RationalPow { .. } => polynomial = false,
            _ => {}
        }
    }
    if let Some(source) = invalid_literal {
        return Err(KernelError::Codegen { entry, source });
    }
    Ok(polynomial)
}

fn bound(resource: &'static str, actual: usize, limit: usize) -> Result<(), KernelError> {
    if actual > limit {
        return Err(KernelError::ResourceLimit { resource, limit });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fmt::Write as _;
    use std::path::PathBuf;
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};

    use symrs_core::{BudgetExceeded, DomainCondition, Expr, Symbol};

    use super::super::ad::{SparseMatrix, sparse_jacobian};
    use super::super::kkt::{MultipleShooting, NlpProblem, ShootingStage};
    use super::{
        KernelError, KernelLanguage, KernelLimits, SparseStorage, generate_sparse_kernel,
        generate_sparse_kernel_with_limits,
    };

    #[test]
    fn wide_optimized_and_checked_entries_use_indexed_batch_inputs() {
        let inputs: Vec<_> = (0..160).map(|i| Symbol::new(format!("p{i}"))).collect();
        let sum = Expr::add(
            inputs
                .iter()
                .enumerate()
                .map(|(i, s)| scale(i64::try_from(i + 1).unwrap(), Expr::symbol(s.name()))),
        );
        let matrix = |value| {
            sparse_jacobian(&[Expr::mul([Expr::symbol("x"), value])], &symbols(["x"])).unwrap()
        };
        let optimized = matrix(sum.clone());
        let checked = matrix(Expr::apply("sin", [sum]));
        let mut batch = vec![0.0; inputs.len() * 2];
        batch[2 * 159 + 1] = 1.0;
        check_native(
            &optimized,
            &checked,
            &inputs,
            &batch,
            &[0.0, 160.0],
            &[0.0, 160.0_f64.sin()],
        );
    }

    #[test]
    fn large_kernel_obeys_explicit_entry_and_source_limits() {
        let variables = symbols(["x"]);
        let size = 16_385;
        let matrix = sparse_jacobian(&vec![Expr::symbol("x"); size], &variables).unwrap();
        let generate = |limits| {
            generate_sparse_kernel_with_limits(
                &matrix,
                &[],
                "large",
                KernelLanguage::Rust,
                SparseStorage::Csr,
                limits,
            )
        };
        let limits = KernelLimits::default();
        assert!(matches!(
            generate(limits.with_max_entry_edges(0)),
            Err(KernelError::Budget(BudgetExceeded::Exhausted { limit: 0 }))
        ));
        assert!(matches!(
            generate(limits.with_max_entries(size - 1)),
            Err(KernelError::ResourceLimit {
                resource: "kernel entries",
                ..
            })
        ));
        assert!(matches!(
            generate(limits.with_max_source_bytes(4096)),
            Err(KernelError::ResourceLimit {
                resource: "generated source bytes",
                ..
            })
        ));
        let kernel = matrix
            .emit_kernel(&[], "large", KernelLanguage::Rust, SparseStorage::Csr)
            .unwrap();
        assert!(kernel.source().contains("pub const NNZ: usize = 16385;"));
        assert!(
            kernel
                .source()
                .contains("output[16384 * points + point] = value_16384()")
        );
    }

    #[test]
    fn generated_c99_and_rust_run_constrained_quadratic_kkt_and_hessian() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let objective = Expr::add([square(&x), scale(3, square(&y))]);
        let h = Expr::add([x.clone(), y.clone(), Expr::integer(-3)]);
        let g = Expr::add([square(&x), scale(-1, y)]);
        let problem = NlpProblem::new(symbols(["x", "y"]), objective, vec![h], vec![g]).unwrap();
        let kkt = problem.kkt(&symbols(["lambda"]), &symbols(["mu"])).unwrap();
        let jacobian = kkt.jacobian().unwrap();
        let hessian = kkt.lagrangian_hessian().unwrap();
        let input = [4.0, 0.0, 3.0, 8.0, 2.0, -1.0, 0.0, 7.0];
        let variables = symbols(["mu", "y", "x", "lambda"]);
        check_native(
            &jacobian,
            &hessian,
            &variables,
            &input,
            &[
                10., 2., 1., 1., 4., -2., 6., 6., 1., 1., -1., -1., 1., 1., 1., 1., 16., 0., -4.,
                0., 1., -7.,
            ],
            &[10., 2., 6., 6.],
        );
    }

    #[test]
    fn generated_c99_and_rust_run_nonlinear_shooting_kkt_and_hessian() {
        let [x0, u0, x1, u1, x2] = ["x0", "u0", "x1", "u1", "x2"].map(Expr::symbol);
        let mut shooting =
            MultipleShooting::new(symbols(["x0"]), vec![Expr::symbol("p")], symbols(["p"]))
                .unwrap();
        let transition0 = Expr::add([x0, square(&u0)]);
        let transition1 = Expr::add([x1, u1.clone()]);
        shooting
            .push_stage(ShootingStage::new(
                symbols(["u0"]),
                symbols(["x1"]),
                vec![transition0],
                square(&u0),
            ))
            .unwrap();
        shooting
            .push_stage(ShootingStage::new(
                symbols(["u1"]),
                symbols(["x2"]),
                vec![transition1],
                scale(2, square(&u1)),
            ))
            .unwrap();
        let problem = shooting.build(scale(3, square(&x2))).unwrap();
        let kkt = problem.kkt(&symbols(["l0", "l1", "l2"]), &[]).unwrap();
        let jacobian = kkt.jacobian().unwrap();
        let hessian = kkt.lagrangian_hessian().unwrap();
        assert_eq!(
            jacobian.pattern().row_offsets(),
            &[0, 2, 4, 6, 8, 10, 11, 14, 17]
        );
        assert_eq!(
            jacobian.pattern().column_indices(),
            &[5, 6, 1, 6, 6, 7, 3, 7, 4, 7, 0, 0, 1, 2, 2, 3, 4]
        );
        assert_eq!(hessian.pattern().row_offsets(), &[0, 0, 1, 1, 2, 3]);
        assert_eq!(hessian.pattern().column_indices(), &[1, 3, 4]);
        check_native(
            &jacobian,
            &hessian,
            kkt.variables(),
            &[
                0., 0., 3., -1., 1., 1., 2., 2., 3., 3., 1., 1., 4., 0., 0., 0.,
            ],
            &[
                1., 1., -1., -1., -6., 2., -6., 2., 1., 1., -1., -1., 4., 4., -1., -1., 6., 6., 1.,
                1., 1., 1., -1., -1., -6., 2., 1., 1., -1., -1., -1., -1., 1., 1.,
            ],
            &[-6., 2., 4., 4., 6., 6.],
        );
    }

    #[test]
    fn generation_rejects_bad_names_missing_inputs_and_unhandled_guards() {
        let x = Expr::symbol("x");
        let variables = symbols(["x"]);
        let matrix = sparse_jacobian(&[square(&x)], &variables).unwrap();
        let generate = |matrix: &SparseMatrix, variables: &[Symbol], name: &str| {
            generate_sparse_kernel(
                matrix,
                variables,
                name,
                KernelLanguage::Rust,
                SparseStorage::Coo,
            )
        };
        assert!(matches!(
            generate(&matrix, &variables, "foo;bar"),
            Err(KernelError::InvalidName(_))
        ));
        assert!(matches!(
            generate(&matrix, &[], "foo"),
            Err(KernelError::UndeclaredInput { entry: 0, .. })
        ));
        assert!(matches!(
            generate(&matrix, &symbols(["x", "x"]), "foo"),
            Err(KernelError::DuplicateInput(_))
        ));
        let guarded = square(&x).with_domain_condition(DomainCondition::NonZero(x));
        let matrix = sparse_jacobian(&[guarded], &variables).unwrap();
        assert!(matches!(
            generate(&matrix, &variables, "foo"),
            Err(KernelError::Codegen { entry: 0, .. })
        ));
    }

    #[test]
    fn compound_and_cancelled_denominator_guards_are_not_discarded() {
        let [a, b, x] = ["a", "b", "x"].map(Expr::symbol);
        let sum = Expr::add([a.clone(), b]);
        let compound = Expr::mul([x.clone(), Expr::pow(sum, -1).unwrap()]);
        let cancelled = Expr::mul([x, a.clone(), Expr::pow(a, -1).unwrap()]);
        let differentiated_by = symbols(["x"]);
        let inputs = symbols(["a", "b"]);
        for equation in [compound, cancelled] {
            let matrix = sparse_jacobian(&[equation], &differentiated_by).unwrap();
            assert_eq!(matrix.values()[0].domain_conditions().len(), 1);
            for language in [KernelLanguage::C99, KernelLanguage::Rust] {
                assert!(matches!(
                    generate_sparse_kernel(&matrix, &inputs, "guard", language, SparseStorage::Csr),
                    Err(KernelError::Codegen { entry: 0, .. })
                ));
            }
        }
    }

    #[test]
    fn native_kernels_reject_overflow_before_a_finite_exponential() {
        let [s, x, y] = ["s", "x", "y"].map(Expr::symbol);
        let exponent = Expr::mul([Expr::integer(-1), s, square(&x)]);
        let equation = Expr::mul([y, Expr::apply("exp", [exponent])]);
        let matrix = sparse_jacobian(&[equation], &symbols(["y"])).unwrap();
        // With s = 2^-1022 the derivative is exp(-1) or exp(-4), but
        // the second x^2 overflows before it can be scaled.
        for language in [KernelLanguage::C99, KernelLanguage::Rust] {
            let kernel = matrix
                .emit_kernel(&symbols(["s", "x"]), "decay", language, SparseStorage::Csr)
                .unwrap();
            let scalar = match language {
                KernelLanguage::C99 => super::generate_c_source(&matrix.values()[0]),
                KernelLanguage::Rust => super::generate_rust_source(&matrix.values()[0]),
            }
            .unwrap();
            let (_, body) = scalar.split_once("symrs_codegen_evaluate(").unwrap();
            assert!(kernel.source().contains(body));
            let mut source = kernel.source().to_owned();
            source.push_str(match language {
                KernelLanguage::C99 => concat!(
                    "#include <assert.h>\nint main(void) {\n",
                    "    double out[2], s = 0x1p-1022, x = 0x1p511;\n",
                    "    double input[] = {s, x}, batch[] = {s, s, x, 2*x};\n",
                    "    assert(symrs_sparse_decay_values(input, 2, out, 1) == 0);\n",
                    "    assert(fabs(out[0] - exp(-1.0)) < 1e-14);\n",
                    "    input[1] = 2*x;\n",
                    "    assert(symrs_sparse_decay_values(input, 2, out, 1) == 3);\n",
                    "    assert(symrs_sparse_decay_batch(batch, 4, 2, out, 2) == 3);\n",
                    "    return 0;\n}\n",
                ),
                KernelLanguage::Rust => concat!(
                    "fn main() {\n    use symrs_sparse_decay::*;\n",
                    "    let (s, x) = (f64::MIN_POSITIVE, 2.0_f64.powi(511));\n",
                    "    let mut out = [0.0];\n",
                    "    values(&[s, x], &mut out).unwrap();\n",
                    "    assert!((out[0] - (-1.0_f64).exp()).abs() < 1e-14);\n",
                    "    let error = Err(KernelRuntimeError::NonFiniteResult);\n",
                    "    assert_eq!(values(&[s, 2.0*x], &mut out), error);\n",
                    "    assert_eq!(batch(&[s, s, x, 2.0*x], 2, &mut [0.0; 2]), error);\n}\n",
                ),
            });
            compile_and_run(language, &source);
        }
    }

    #[test]
    fn native_constant_functions_and_empty_patterns_have_valid_abis() {
        let x = Expr::symbol("x");
        let cosine = Expr::apply("cos", [Expr::integer(1)]);
        let variables = symbols(["x"]);
        let matrix = sparse_jacobian(&[Expr::mul([x, cosine])], &variables).unwrap();
        let empty = sparse_jacobian(&[Expr::integer(2)], &variables).unwrap();
        for language in [KernelLanguage::C99, KernelLanguage::Rust] {
            let artifact =
                generate_sparse_kernel(&matrix, &[], "constant", language, SparseStorage::Coo)
                    .unwrap();
            let empty =
                generate_sparse_kernel(&empty, &[], "empty", language, SparseStorage::Csr).unwrap();
            let mut source = [artifact.source(), empty.source()].concat();
            source.push_str(match language {
                KernelLanguage::C99 => concat!(
                    "#include <assert.h>\nint main(void) {\n",
                    "    double output[2];\n",
                    "    assert(symrs_sparse_constant_batch(NULL, 0, 2, output, 2) == 0);\n",
                    "    assert(fabs(output[0] - cos(1.0)) < 1e-12 && output[0] == output[1]);\n",
                    "    assert(symrs_sparse_empty_batch(NULL, 0, 2, NULL, 0) == 0);\n",
                    "    assert(symrs_sparse_empty_row_offsets[1] == 0);\n    return 0;\n}\n",
                ),
                KernelLanguage::Rust => concat!(
                    "fn main() {\n    let mut output = [0.0; 2];\n",
                    "    symrs_sparse_constant::batch(&[], 2, &mut output).unwrap();\n",
                    "    assert!((output[0] - 1.0_f64.cos()).abs() < 1e-12 && output[0] == output[1]);\n",
                    "    symrs_sparse_empty::batch(&[], 2, &mut []).unwrap();\n",
                    "    assert_eq!(symrs_sparse_empty::ROW_OFFSETS, [0, 0]);\n}\n",
                ),
            });
            compile_and_run(language, &source);
        }
    }

    fn check_native(
        jacobian: &SparseMatrix,
        hessian: &SparseMatrix,
        variables: &[Symbol],
        input: &[f64],
        expected_jacobian: &[f64],
        expected_hessian: &[f64],
    ) {
        for language in [KernelLanguage::C99, KernelLanguage::Rust] {
            let mut source = String::new();
            let mut checks = String::new();
            for (matrix, storage, name, expected) in [
                (jacobian, SparseStorage::Csr, "jac", expected_jacobian),
                (hessian, SparseStorage::Coo, "hess", expected_hessian),
            ] {
                assert_eq!(expected.len(), matrix.values().len() * 2);
                let artifact = matrix
                    .emit_kernel(variables, name, language, storage)
                    .unwrap();
                source.push_str(artifact.source());
                checks.push_str(&native_checks(
                    matrix,
                    storage,
                    artifact.namespace(),
                    language,
                    input,
                    expected,
                ));
            }
            match language {
                KernelLanguage::C99 => write!(
                    source,
                    "\n#include <assert.h>\nint main(void) {{\n{checks}\nreturn 0;\n}}\n"
                )
                .unwrap(),
                KernelLanguage::Rust => write!(source, "\nfn main() {{\n{checks}\n}}\n").unwrap(),
            }
            compile_and_run(language, &source);
        }
    }

    fn native_checks(
        matrix: &SparseMatrix,
        storage: SparseStorage,
        name: &str,
        language: KernelLanguage,
        input: &[f64],
        expected: &[f64],
    ) -> String {
        let pattern = matrix.pattern();
        let cols = pattern.column_indices();
        let (row_key, rows) = match storage {
            SparseStorage::Csr => ("row_offsets", pattern.row_offsets().to_vec()),
            SparseStorage::Coo => (
                "row_indices",
                pattern
                    .row_offsets()
                    .windows(2)
                    .enumerate()
                    .flat_map(|(row, pair)| std::iter::repeat_n(row, pair[1] - pair[0]))
                    .collect(),
            ),
        };
        let n = input.len();
        let nnz = expected.len() / 2;
        let out = expected.len();
        let scalar_in = input
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| p[0])
            .collect::<Vec<_>>();
        let scalar_out = expected
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| p[0])
            .collect::<Vec<_>>();
        match language {
            KernelLanguage::C99 => format!(
                concat!(
                    "{{ const double input[] = {{{input}}}; double output[{out}];\n",
                    "const double expected[] = {{{expected}}};\n",
                    "assert({name}_batch(input, {n}, 2, output, {out}) == 0);\n",
                    "for (size_t i = 0; i < {out}; ++i) assert(fabs(output[i] - expected[i]) < 1e-12);\n",
                    "const double single[] = {{{scalar_in}}}; const double single_expected[] = {{{scalar_out}}};\n",
                    "assert({name}_values(single, {half}, output, {nnz}) == 0);\n",
                    "for (size_t i = 0; i < {nnz}; ++i) assert(fabs(output[i] - single_expected[i]) < 1e-12);\n",
                    "assert({name}_values(single, {half}, NULL, {nnz}) == 4);\n",
                    "assert({name}_batch(NULL, 0, SIZE_MAX, NULL, 0) == 4);\n",
                    "assert({name}_batch(NULL, 0, 0, NULL, 0) == 0);\n",
                    "const size_t row[] = {{{rows}}}; const size_t col[] = {{{cols}}};\n",
                    "for (size_t i = 0; i < {rl}; ++i) assert({name}_{row_key}[i] == row[i]);\n",
                    "for (size_t i = 0; i < {nnz}; ++i) assert({name}_column_indices[i] == col[i]); }}\n"
                ),
                name = name,
                input = elements(input),
                expected = elements(expected),
                n = n,
                out = out,
                nnz = nnz,
                half = n / 2,
                rows = elements(&rows),
                rl = rows.len(),
                cols = elements(cols),
                row_key = row_key,
                scalar_in = elements(&scalar_in),
                scalar_out = elements(&scalar_out)
            ),
            KernelLanguage::Rust => format!(
                concat!(
                    "{{ use {name} as kernel; let mut output = [0.0; {out}];\n",
                    "kernel::batch(&{input:?}, 2, &mut output).unwrap();\n",
                    "for (actual, expected) in output.into_iter().zip({expected:?}) {{ assert!((actual - expected).abs() < 1e-12); }}\n",
                    "let mut scalar = [0.0; {nnz}]; kernel::values(&{scalar_in:?}, &mut scalar).unwrap();\n",
                    "assert_eq!(scalar, {scalar_out:?});\n",
                    "assert_eq!(kernel::values(&{scalar_in:?}, &mut []), Err(kernel::KernelRuntimeError::BadShape));\n",
                    "assert_eq!(kernel::batch(&[], usize::MAX, &mut []), Err(kernel::KernelRuntimeError::BadShape));\n",
                    "kernel::batch(&[], 0, &mut []).unwrap();\n",
                    "assert_eq!(kernel::{row_key}, {rows:?}); assert_eq!(kernel::COLUMN_INDICES, {cols:?}); }}\n"
                ),
                name = name,
                out = out,
                input = input,
                expected = expected,
                nnz = nnz,
                scalar_in = scalar_in,
                scalar_out = scalar_out,
                row_key = row_key.to_ascii_uppercase(),
                rows = rows,
                cols = cols
            ),
        }
    }

    fn elements<T: std::fmt::Debug>(values: &[T]) -> String {
        format!("{values:?}").trim_matches(['[', ']']).to_owned()
    }

    fn compile_and_run(language: KernelLanguage, source: &str) {
        static NEXT_DIR: AtomicU64 = AtomicU64::new(0);
        let path = PathBuf::from(format!(
            "/var/tmp/symrs-sparse-native-{}-{}",
            std::process::id(),
            NEXT_DIR.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&path).unwrap();
        let temp = NativeTemp(path);
        let executable = temp.0.join("kernel");
        let mut compiler = match language {
            KernelLanguage::C99 => {
                let input = temp.0.join("kernel.c");
                std::fs::write(&input, source).unwrap();
                let mut cc = Command::new("cc");
                cc.args([
                    "-std=c99",
                    "-pedantic-errors",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-O2",
                ])
                .arg(input)
                .arg("-lm");
                cc
            }
            KernelLanguage::Rust => {
                let input = temp.0.join("kernel.rs");
                std::fs::write(&input, source).unwrap();
                let mut rustc = Command::new("rustc");
                rustc
                    .args(["--edition=2024", "-D", "warnings", "-O"])
                    .arg(input);
                rustc
            }
        };
        let compile = compiler.arg("-o").arg(&executable).output().unwrap();
        assert!(
            compile.status.success(),
            "{language:?} compilation failed: {}",
            String::from_utf8_lossy(&compile.stderr)
        );
        let run = Command::new(executable)
            .current_dir(&temp.0)
            .output()
            .unwrap();
        assert!(
            run.status.success(),
            "{language:?} execution failed: {}",
            String::from_utf8_lossy(&run.stderr)
        );
    }

    struct NativeTemp(PathBuf);

    impl Drop for NativeTemp {
        fn drop(&mut self) {
            std::fs::remove_dir_all(&self.0).expect("remove native kernel fixture directory");
        }
    }

    fn symbols<const N: usize>(names: [&str; N]) -> Vec<Symbol> {
        names.into_iter().map(Symbol::new).collect()
    }

    fn square(value: &Expr) -> Expr {
        Expr::pow(value.clone(), 2).unwrap()
    }

    fn scale(coefficient: i64, value: Expr) -> Expr {
        Expr::mul([Expr::integer(coefficient), value])
    }
}
