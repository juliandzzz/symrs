//! Binary64 Cartesian loop emission over generated scalar arithmetic kernels.

use std::fmt::Write as _;

use num_rational::BigRational;
use num_traits::ToPrimitive;

use super::super::super::codegen::{emit_optimized_c, emit_optimized_rust};
use super::super::super::eval_optimize::optimize_for_evaluation_with_variables;
use super::{GridStencil, MAX_DIMENSION, StencilError};
use crate::{Expr, Symbol};

// Keep comfortably below C99’s 127-parameter translation limit.
const TAPS_PER_KERNEL: usize = 32;

/// Source target for a standalone `symrs_apply_stencil` function.
///
/// Both interfaces use flat arrays with x varying fastest and take grid extents
/// in axis order. The buffers must contain exactly the full grid volume. Only
/// sites with all stencil taps inside the grid are written. No boundary
/// condition is applied; an empty interior is a successful no-op.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LoopTarget {
    /// `int symrs_apply_stencil(const double *input, double *output, const size_t shape[static D], size_t len)`
    /// with disjoint `len`-element buffers and a `D`-element shape array.
    /// Returns 1 on success and 0 for an invalid shape/length.
    C99,
    /// `pub fn symrs_apply_stencil(input: &[f64], output: &mut [f64], shape: [usize; D]) -> bool`.
    /// Returns false for an invalid shape or slice length.
    Rust,
}

impl GridStencil {
    /// Emits a binary64 loop over the grid interior. See [`LoopTarget`] for the ABI.
    ///
    /// # Errors
    /// Returns an error if rounding a nonzero coefficient to binary64 overflows
    /// or produces zero, or if numeric code generation fails.
    pub fn emit_loop(&self, target: LoopTarget) -> Result<String, StencilError> {
        let mut source = String::new();
        let taps = self.terms().collect::<Vec<_>>();
        let mut calls = Vec::new();
        for (index, chunk) in taps.chunks(TAPS_PER_KERNEL).enumerate() {
            let name = format!("symrs_stencil_kernel_{index}");
            source.push_str(&emit_arithmetic(chunk, &name, target)?);
            let args = chunk
                .iter()
                .map(|(offset, _)| format!("input[{}]", grid_index(offset)))
                .collect::<Vec<_>>()
                .join(", ");
            calls.push(format!("{name}({args})"));
        }
        emit_loop_header(&mut source, self.dimension(), target);
        emit_interior(&mut source, &taps, self.dimension(), target, &calls);
        Ok(source)
    }
}

fn emit_arithmetic(
    taps: &[(&[i32], &BigRational)],
    name: &str,
    target: LoopTarget,
) -> Result<String, StencilError> {
    let variables = (0..taps.len())
        .map(|i| Symbol::new(format!("sample_{i}")))
        .collect::<Vec<_>>();
    let terms = taps
        .iter()
        .zip(&variables)
        .map(|(&(_, weight), symbol)| {
            if !weight
                .to_f64()
                .is_some_and(|number| number.is_finite() && number != 0.0)
            {
                return Err(StencilError::UnrepresentableWeight {
                    weight: weight.to_string(),
                });
            }
            Ok(Expr::mul([
                Expr::from_normalized_rational(weight.clone()),
                Expr::symbol(symbol.name()),
            ]))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let program = optimize_for_evaluation_with_variables(&Expr::add(terms), &variables)?;
    let source = match target {
        LoopTarget::C99 => emit_optimized_c(&program, name)?,
        LoopTarget::Rust => emit_optimized_rust(&program, name)?,
    };
    Ok(source)
}

fn emit_loop_header(source: &mut String, dimension: usize, target: LoopTarget) {
    match target {
        LoopTarget::C99 => {
            writeln!(source, "
#include <stddef.h>
#include <stdint.h>

int symrs_apply_stencil(const double *restrict input, double *restrict output, const size_t shape[static {dimension}], size_t len) {{").expect("writing to String cannot fail");
            writeln!(
                source,
                "    for (size_t axis = 0; axis < {dimension}; ++axis) {{
        if (shape[axis] == 0) return len == 0;
    }}
    size_t volume = 1;
    for (size_t axis = 0; axis < {dimension}; ++axis) {{
        if (volume > SIZE_MAX / shape[axis]) return 0;
        volume *= shape[axis];
    }}
    if (volume != len) return 0;"
            )
            .expect("writing to String cannot fail");
            // The input buffer is unused for the exactly zero operator.
            source.push_str(
                "    (void)input;
",
            );
        }
        LoopTarget::Rust => {
            writeln!(source, "
pub fn symrs_apply_stencil(input: &[f64], output: &mut [f64], shape: [usize; {dimension}]) -> bool {{").expect("writing to String cannot fail");
            source.push_str("    if shape.contains(&0) { return input.is_empty() && output.is_empty(); }
    let Some(volume) = shape.iter().copied().try_fold(1usize, usize::checked_mul) else { return false; };
    if input.len() != volume || output.len() != volume { return false; }
");
        }
    }
}

fn emit_interior(
    source: &mut String,
    taps: &[(&[i32], &BigRational)],
    dimension: usize,
    target: LoopTarget,
    calls: &[String],
) {
    let (lower, upper) = halo(taps);
    for axis in 0..dimension {
        let margin = lower[axis] + upper[axis];
        match target {
            LoopTarget::C99 => writeln!(
                source,
                "    const size_t n{axis} = shape[{axis}];
    if (n{axis} <= {margin}) return 1;"
            ),
            LoopTarget::Rust => writeln!(
                source,
                "    let n{axis} = shape[{axis}];
    if n{axis} <= {margin} {{ return true; }}"
            ),
        }
        .expect("writing to String cannot fail");
    }
    for (depth, axis) in (0..dimension).rev().enumerate() {
        let indent = "    ".repeat(depth + 1);
        let lo = lower[axis];
        let end = if upper[axis] == 0 {
            format!("n{axis}")
        } else {
            format!("n{axis} - {}", upper[axis])
        };
        match target {
            LoopTarget::C99 => writeln!(
                source,
                "{indent}for (size_t i{axis} = {lo}; i{axis} < {end}; ++i{axis}) {{"
            ),
            LoopTarget::Rust => writeln!(source, "{indent}for i{axis} in {lo}..{end} {{"),
        }
        .expect("writing to String cannot fail");
    }
    let index = grid_index(&[0; MAX_DIMENSION][..dimension]);
    let indent = "    ".repeat(dimension + 1);
    if calls.is_empty() {
        writeln!(source, "{indent}output[{index}] = 0.0;").expect("writing to String cannot fail");
    } else {
        let continuation = format!("{indent}    ");
        let value = calls.join(&format!(
            "
{continuation}+ "
        ));
        writeln!(
            source,
            "{indent}output[{index}] =
{continuation}{value};"
        )
        .expect("writing to String cannot fail");
    }
    for depth in (1..=dimension).rev() {
        writeln!(source, "{}}}", "    ".repeat(depth)).expect("writing to String cannot fail");
    }
    source.push_str(match target {
        LoopTarget::C99 => {
            "    return 1;
}
"
        }
        LoopTarget::Rust => {
            "    true
}
"
        }
    });
}

fn halo(taps: &[(&[i32], &BigRational)]) -> ([u32; MAX_DIMENSION], [u32; MAX_DIMENSION]) {
    let mut lower = [0; MAX_DIMENSION];
    let mut upper = [0; MAX_DIMENSION];
    for (offset, _) in taps {
        for (axis, &step) in offset.iter().enumerate() {
            if step < 0 {
                lower[axis] = lower[axis].max(step.unsigned_abs());
            } else {
                upper[axis] = upper[axis].max(step.unsigned_abs());
            }
        }
    }
    (lower, upper)
}

fn grid_index(offset: &[i32]) -> String {
    let mut coordinates = offset.iter().enumerate().rev().map(|(axis, &step)| {
        let coordinate = match step.cmp(&0) {
            std::cmp::Ordering::Less => format!("i{axis} - {}", step.unsigned_abs()),
            std::cmp::Ordering::Equal => format!("i{axis}"),
            std::cmp::Ordering::Greater => format!("i{axis} + {step}"),
        };
        (axis, coordinate)
    });
    let (_, mut index) = coordinates.next().expect("grids have at least one axis");
    for (axis, coordinate) in coordinates {
        index = format!("{coordinate} + n{axis} * ({index})");
    }
    index
}
