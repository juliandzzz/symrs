//! Standalone binary64 sparse matrix kernels with symbol-major batch inputs.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use num_traits::{Signed, ToPrimitive, Zero};
use symrs::math::{
    CodegenError, OptimizationError, emit_optimized_c, emit_optimized_rust, generate_c_source,
    generate_rust_source, optimize_for_evaluation,
};
use symrs_core::{AlgebraicRewrite, DomainCondition, Expr, ExprView, Symbol};
use thiserror::Error;

use super::ad::{SparseAdError, SparseMatrix, bounded_free_symbols};

mod emit;
use emit::Emitter;

const MAX_KERNEL_INPUTS: usize = 4_096;
const MAX_KERNEL_ENTRIES: usize = 16_384;
const MAX_SOURCE_BYTES: usize = 16 * 1024 * 1024;
const MAX_ENTRY_INPUTS: usize = 126;
const MAX_ENTRY_EDGES: usize = 16_384;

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
    /// violation, 2 for nonfinite input, 3 for a nonfinite result, or 4 for bad shape.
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
        bound("kernel inputs", variables.len(), MAX_KERNEL_INPUTS)?;
        bound("kernel entries", self.values().len(), MAX_KERNEL_ENTRIES)?;
        let mut inputs = BTreeMap::new();
        for (index, variable) in variables.iter().enumerate() {
            if inputs.insert(variable, index).is_some() {
                return Err(KernelError::DuplicateInput(variable.clone()));
            }
        }
        let namespace = format!("symrs_sparse_{name}");
        let mut emitter = Emitter::new(language, &namespace, variables.len(), self.values().len());
        emitter.metadata(pattern, storage);
        for (index, value) in self.values().iter().enumerate() {
            emitter.entry(lower_entry(index, value, &inputs, language)?)?;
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
) -> Result<Entry, KernelError> {
    let symbols = |expr: &Expr| {
        bounded_free_symbols(std::slice::from_ref(expr)).map_err(|source| KernelError::Expression {
            entry: index,
            source,
        })
    };
    let used = symbols(value)?;
    bound("inputs per sparse value", used.len(), MAX_ENTRY_INPUTS)?;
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
    let optimized = polynomial_entry(value, index)?;
    let value = scalar_value(value, index)?;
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

fn scalar_value(value: &Expr, entry: usize) -> Result<Cow<'_, Expr>, KernelError> {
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
    let mut work = 0;
    while let Some(node) = pending.pop() {
        work += 1 + node.children().len();
        bound(
            "expanded arithmetic nodes and edges per guarded value",
            work,
            MAX_ENTRY_EDGES,
        )?;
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

fn polynomial_entry(value: &Expr, entry: usize) -> Result<bool, KernelError> {
    if !value.domain_conditions().is_empty() {
        return Ok(false);
    }
    let mut polynomial = true;
    let mut work = 0usize;
    let mut invalid_literal = None;
    value.visit_unique(|node| {
        work += 1 + node.children().len();
        if work > MAX_ENTRY_EDGES {
            return;
        }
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
    });
    bound(
        "arithmetic nodes and edges per sparse value",
        work,
        MAX_ENTRY_EDGES,
    )?;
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
mod tests;
