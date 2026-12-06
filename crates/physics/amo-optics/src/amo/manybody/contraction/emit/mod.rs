use num_bigint::BigUint;

use super::super::{Orbital, TensorEquation, TensorFactor};
use super::plan::{ContractionPlan, ContractionTree, plan_validated};
use super::schema::{self, Layout, Term};
use super::{ContractionError, ContractionLimits};

mod source;
use source::{Source, Target, dimension, shape_name};

/// Generate a C99 `bool symrs_<name>` kernel using `double` and `size_t`.
///
/// The first arguments are occupied and virtual dimensions. The remaining arguments
/// are pointer/element-count pairs: the used inputs (in `TensorInput` variant
/// order, excluding inline Kronecker), output, then caller-owned scratch. Excess
/// capacity is allowed and only the required prefixes are accessed. A false result
/// signals overflow, insufficient length or a null pointer for a nonempty prefix.
/// All checks precede any writes. C cannot verify live allocations or aliasing:
/// the caller must provide valid, aligned pointers, truthful lengths, and keep the
/// written output and scratch disjoint from one another and from all input reads.
///
/// Global Fock and interaction axes have pitch `n_occupied + n_virtual`, occupied
/// first, with interaction slots `p,q,r,s` in physicist order. Singles are `[a,i]`;
/// doubles and inverse gaps are `[a,b,i,j]`. All buffers are row-major. A scalar
/// output has length one; terms broadcast over output axes they do not reference.
/// Zero orbital dimensions are allowed. The generated kernel does not allocate.
///
/// The selected tree is [`ContractionPlan::select_balanced`] for each term. The
/// scratch requirement is the maximum of those plans' [`ContractionPlan::scratch_at`]
/// values. Each rational coefficient is generated as the division of two exact
/// binary64 integers; floating-point division and later operations may round or overflow.
///
/// # Errors
/// Rejects invalid metadata, names, exact-search bounds, and coefficients with an
/// absolute numerator or denominator above `2^53`.
pub fn generate_c99_kernel(
    equation: &TensorEquation,
    name: &str,
    limits: ContractionLimits,
) -> Result<String, ContractionError> {
    generate(equation, name, limits, Target::C99)
}

/// Generate a safe Rust `pub fn symrs_<name>` kernel using `f64` and `usize`.
///
/// Uses the layouts, argument order, cost selection, and coefficient model of
/// [`generate_c99_kernel`], with slices in place of pointer/length pairs. Returns
/// `None` for shape overflow or insufficient slice lengths and `Some(())` on
/// completion. No allocation, unsafe code, or partial writes on error.
///
/// # Errors
/// Rejects invalid metadata, names, exact-search bounds, and coefficients with an
/// absolute numerator or denominator above `2^53`.
pub fn generate_rust_kernel(
    equation: &TensorEquation,
    name: &str,
    limits: ContractionLimits,
) -> Result<String, ContractionError> {
    generate(equation, name, limits, Target::Rust)
}

fn generate(
    equation: &TensorEquation,
    name: &str,
    limits: ContractionLimits,
    target: Target,
) -> Result<String, ContractionError> {
    if !valid_identifier(name) {
        return Err(ContractionError::KernelName);
    }
    let terms = schema::validate(equation, limits)?;
    let bound = BigUint::from(1u64 << 53);
    let coefficients = terms
        .iter()
        .enumerate()
        .map(|(index, term)| {
            let coefficient = &term.tensor_term().coefficient;
            let (numerator, denominator) = (coefficient.numer(), coefficient.denom());
            if numerator.magnitude() > &bound || denominator.magnitude() > &bound {
                return Err(ContractionError::CoefficientRange { term: index });
            }
            Ok(match target {
                Target::C99 => format!("(double) ({numerator}LL) / (double) ({denominator}LL)"),
                Target::Rust => format!("({numerator}.0_f64) / ({denominator}.0_f64)"),
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let frontiers = plan_validated(&terms, limits)?;
    let plans = frontiers
        .iter()
        .map(|frontier| {
            ContractionPlan::select_balanced(frontier)
                .expect("a successful term search has a nonempty frontier")
        })
        .collect::<Vec<_>>();
    let mut source = Source::kernel(target, name, equation, &plans);
    for ((term, plan), coefficient) in terms.iter().zip(&plans).zip(&coefficients) {
        lower_term(&mut source, term, plan, coefficient);
    }
    Ok(source.finish())
}

fn valid_identifier(name: &str) -> bool {
    let mut chars = name.bytes();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == b'_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == b'_')
}

fn lower_term(source: &mut Source, term: &Term<'_>, plan: &ContractionPlan, coefficient: &str) {
    source.open("");
    source.coefficient(coefficient);
    let value = lower_tree(source, term, plan.tree(), None);
    let output_axes = (0..term.equation_output().len()).collect::<Vec<_>>();
    with_loops(source, term, &output_axes, |source| {
        let output_coordinates = local_coordinates(term, &output_axes);
        let output_idx = row_major(&output_coordinates);
        source.line(format_args!(
            "output[{output_idx}] += COEFFICIENT * {};",
            value.expression(term)
        ));
    });
    source.close();
}

fn lower_tree<'tree>(
    source: &mut Source,
    term: &Term<'_>,
    tree: &'tree ContractionTree,
    base: Option<&str>,
) -> Value<'tree> {
    match tree {
        ContractionTree::Unit => Value::Inline("1.0".into()),
        ContractionTree::Factor {
            factor,
            kept,
            reduced,
        } => {
            let expression = factor_expression(source, term, &term.tensor_term().factors[*factor]);
            if reduced.is_empty() {
                return Value::Inline(expression);
            }
            let result = Temporary::at(term, kept, base);
            materialize(source, term, &result, reduced, &expression);
            Value::Temporary(result)
        }
        ContractionTree::Contract {
            left,
            right,
            kept,
            reduced,
        } => {
            let left = lower_tree(source, term, left, base);
            let right_start = bump(base, left.size());
            let right = lower_tree(source, term, right, right_start.as_deref());
            let result_start = bump(right_start.as_deref(), right.size());
            let result = Temporary::at(term, kept, result_start.as_deref());
            let expression = format!("{} * {}", left.expression(term), right.expression(term));
            materialize(source, term, &result, reduced, &expression);
            if result_start.as_deref() != base {
                source.relocate(
                    base.unwrap_or("0"),
                    result.offset.as_deref().unwrap_or("0"),
                    &result.size,
                );
            }
            Value::Temporary(Temporary {
                offset: base.map(str::to_owned),
                ..result
            })
        }
    }
}

fn materialize(
    source: &mut Source,
    term: &Term<'_>,
    dst: &Temporary<'_>,
    reduced: &[usize],
    value: &str,
) {
    source.open("");
    with_loops(source, term, dst.axes, |source| {
        if reduced.is_empty() {
            source.line(format_args!("{} = {value};", dst.expression(term)));
        } else {
            source.init_sum();
            with_loops(source, term, reduced, |source| {
                source.line(format_args!("sum += {value};"))
            });
            source.line(format_args!("{} = sum;", dst.expression(term)));
        }
    });
    source.close();
}

fn with_loops(
    source: &mut Source,
    term: &Term<'_>,
    axes: &[usize],
    body: impl FnOnce(&mut Source),
) {
    let [o, v] = term.powers(axes);
    let guard = o != 0 && v != 0;
    if guard {
        source.open_if("n_o != 0 && n_v != 0");
    }
    for &axis in axes {
        source.open_loop(&coordinate(axis), dimension(term.orbital(axis)));
    }
    body(source);
    for _ in axes {
        source.close();
    }
    if guard {
        source.close();
    }
}

fn factor_expression(source: &Source, term: &Term<'_>, factor: &TensorFactor) -> String {
    let coordinates = match Layout::of(factor.tensor) {
        Layout::Delta => {
            let [left, right] = factor.axes[..] else {
                unreachable!("validated delta rank")
            };
            return match (left == right, term.orbital(left) == term.orbital(right)) {
                (true, _) => "1.0".into(),
                (_, false) => "0.0".into(),
                _ => source.delta(&coordinate(left), &coordinate(right)),
            };
        }
        Layout::Global(_) => factor
            .axes
            .iter()
            .map(|&axis| {
                let id = coordinate(axis);
                let id = if term.orbital(axis) == Orbital::Virtual {
                    format!("(n_o + {id})")
                } else {
                    id
                };
                (id, "n_orb")
            })
            .collect(),
        Layout::Local(_) => local_coordinates(term, &factor.axes),
    };
    let index = row_major(&coordinates);
    format!("{}[{index}]", Layout::input_name(factor.tensor))
}

fn local_coordinates(term: &Term<'_>, axes: &[usize]) -> Vec<(String, &'static str)> {
    axes.iter()
        .map(|&axis| (coordinate(axis), dimension(term.orbital(axis))))
        .collect()
}

fn coordinate(axis: usize) -> String {
    format!("_i{axis}")
}

fn row_major(axes: &[(String, &str)]) -> String {
    let Some(((first, _), rest)) = axes.split_first() else {
        return "0".into();
    };
    rest.iter()
        .enumerate()
        .fold(first.clone(), |prefix, (slot, (index, dim))| {
            if slot == 0 {
                format!("{prefix} * {dim} + {index}")
            } else {
                format!("({prefix}) * {dim} + {index}")
            }
        })
}

fn bump(offset: Option<&str>, size: Option<&str>) -> Option<String> {
    match (offset, size) {
        (Some(a), Some(b)) => Some(format!("{a} + {b}")),
        (one, other) => one.or(other).map(str::to_owned),
    }
}

enum Value<'a> {
    Inline(String),
    Temporary(Temporary<'a>),
}

impl Value<'_> {
    fn expression(&self, term: &Term<'_>) -> String {
        match self {
            Self::Inline(expression) => expression.clone(),
            Self::Temporary(temp) => temp.expression(term),
        }
    }

    fn size(&self) -> Option<&str> {
        match self {
            Self::Inline(_) => None,
            Self::Temporary(temp) => Some(&temp.size),
        }
    }
}

struct Temporary<'a> {
    axes: &'a [usize],
    offset: Option<String>,
    size: String,
}

impl<'a> Temporary<'a> {
    fn at(term: &Term<'_>, axes: &'a [usize], base: Option<&str>) -> Self {
        Self {
            axes,
            offset: base.map(str::to_owned),
            size: shape_name(term.powers(axes)),
        }
    }

    fn expression(&self, term: &Term<'_>) -> String {
        let linear = row_major(&local_coordinates(term, self.axes));
        match self.offset.as_deref() {
            None => format!("work[{linear}]"),
            Some(offset) => format!("work[{offset} + {linear}]"),
        }
    }
}
