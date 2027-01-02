//! Process-wide notebook limits. Explicit conversions do not use this budget.

use std::collections::HashSet;
use std::sync::RwLock;

use num_rational::BigRational;
use pyo3::prelude::*;
use symrs::math::simplify::polynomial::ScaledPolynomial;
use symrs::{DomainCondition, Expr, ExprView, Polynomial, RationalFunction, SymbolicExprMatrix};

#[derive(Clone, Copy)]
struct Limits {
    chars: Option<usize>,
    dimension: Option<usize>,
}

static LIMITS: RwLock<Limits> = RwLock::new(Limits {
    chars: Some(4096),
    dimension: Some(16),
});

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(_set_display_limits, module)?)?;
    module.add_function(wrap_pyfunction!(_display_limit, module)?)
}

#[pyfunction]
#[pyo3(signature = (chars, dimension))]
fn _set_display_limits(chars: Option<usize>, dimension: Option<usize>) {
    *LIMITS.write().unwrap() = Limits { chars, dimension };
}

#[pyfunction]
fn _display_limit() -> Option<usize> {
    LIMITS.read().unwrap().chars
}

pub(crate) enum Value<'a> {
    Expression(&'a Expr),
    Matrix(&'a SymbolicExprMatrix),
    Polynomial(&'a ScaledPolynomial),
    Rational(&'a RationalFunction),
}

impl Value<'_> {
    pub(crate) fn repr(&self, render: impl FnOnce() -> PyResult<String>) -> PyResult<String> {
        self.render(false, render)
    }

    pub(crate) fn latex(&self, render: impl FnOnce() -> PyResult<String>) -> PyResult<String> {
        self.render(true, render)
    }

    /// Leave small values to the standard LaTeX MIME renderer.
    pub(crate) fn html(&self) -> Option<String> {
        let limits = *LIMITS.read().unwrap();
        self.measure(limits).is_none().then(|| {
            let summary = self.summary(limits);
            let text = super::html::escape(&summary);
            bounded(
                limits.chars,
                [
                    format!("<code>... ({text}; call .latex() for full output)</code>"),
                    format!("... ({text})"),
                ],
            )
        })
    }

    pub(crate) fn size(&self) -> Option<usize> {
        self.measure(*LIMITS.read().unwrap())
    }

    fn render(&self, math: bool, render: impl FnOnce() -> PyResult<String>) -> PyResult<String> {
        let limits = *LIMITS.read().unwrap();
        if self.measure(limits).is_some() {
            let output = render()?;
            let overhead = if math { 2 } else { 0 };
            if limits
                .chars
                .is_none_or(|max| output.chars().count() + overhead <= max)
            {
                return Ok(if math { format!("${output}$") } else { output });
            }
        }
        let summary = self.summary(limits);
        let full = format!("{summary}; call .latex() for full output");
        Ok(if math {
            bounded(
                limits.chars,
                [
                    format!(r"$\ldots\;\text{{({full})}}$"),
                    format!(r"$\ldots\;\text{{({summary})}}$"),
                    r"$\ldots$".into(),
                    "$…$".into(),
                ],
            )
        } else {
            bounded(
                limits.chars,
                [format!("... ({full})"), format!("... ({summary})")],
            )
        })
    }

    // Count expanded occurrences, not just distinct nodes: one shared child can
    // appear exponentially many times. Stop before converting numbers or copying names.
    fn measure(&self, limits: Limits) -> Option<usize> {
        if let Self::Matrix(matrix) = self
            && limits
                .dimension
                .is_some_and(|max| matrix.rows().max(matrix.columns()) > max)
        {
            return None;
        }
        let Some(max) = limits.chars else {
            return Some(0);
        };
        let mut budget = Remaining(max);
        match self {
            Self::Expression(expr) => budget.expression(expr)?,
            Self::Matrix(matrix) => budget.matrix(matrix)?,
            Self::Polynomial(poly) => {
                // Check the compact representation before building the sparse view.
                budget.check_terms(poly.term_count(), poly.variables().len())?;
                budget.polynomial(poly.as_polynomial())?;
            }
            Self::Rational(ratio) => {
                budget.polynomial(ratio.numerator())?;
                budget.polynomial(ratio.denominator())?;
            }
        }
        Some(max - budget.0)
    }

    fn summary(&self, limits: Limits) -> String {
        match self {
            Self::Expression(expr) => expression_summary(expr, limits.chars.unwrap_or_default()),
            Self::Matrix(matrix) => format!("{} × {} matrix", matrix.rows(), matrix.columns()),
            Self::Polynomial(poly) => format!("{} terms", poly.term_count()),
            Self::Rational(ratio) => format!(
                "{} numerator terms, {} denominator terms",
                ratio.numerator().term_count(),
                ratio.denominator().term_count()
            ),
        }
    }
}

fn bounded<const N: usize>(limit: Option<usize>, choices: [String; N]) -> String {
    choices
        .into_iter()
        .find(|text| limit.is_none_or(|max| text.chars().count() <= max))
        .unwrap_or_else(|| {
            if limit == Some(0) {
                String::new()
            } else {
                "…".into()
            }
        })
}

struct Remaining(usize);

impl Remaining {
    fn spend(&mut self, n: usize) -> Option<()> {
        self.0 = self.0.checked_sub(n)?;
        Some(())
    }

    fn name(&mut self, name: &str) -> Option<()> {
        if name.len() > self.0.saturating_mul(4) {
            return None;
        }
        self.spend(name.chars().count().max(1))
    }

    fn rational(&mut self, value: &BigRational) -> Option<()> {
        self.spend(digits(value.numer().bits()))?;
        if value.denom().bits() > 1 {
            self.spend(digits(value.denom().bits()))?;
        }
        Some(())
    }

    fn expression(&mut self, expr: &Expr) -> Option<()> {
        self.value(expr)?;
        for guard in expr.domain_conditions() {
            match guard {
                DomainCondition::NonZero(arg) => self.value(arg)?,
                DomainCondition::Predicate { name, args } => {
                    self.name(name)?;
                    for arg in args {
                        self.value(arg)?;
                    }
                }
            }
        }
        Some(())
    }

    fn value(&mut self, expr: &Expr) -> Option<()> {
        let mut pending = vec![expr];
        while let Some(node) = pending.pop() {
            match node.view() {
                ExprView::Rational(value) => self.rational(value)?,
                ExprView::Symbol(symbol) => self.name(symbol.name())?,
                ExprView::Pow { exponent, .. } => self.spend(1 + digits(exponent.bits()))?,
                ExprView::RationalPow { exponent, .. } => self.rational(exponent)?,
                ExprView::Function { function, .. } => self.name(function.name())?,
                ExprView::Add(args) | ExprView::Mul(args) => {
                    self.spend(args.len().saturating_sub(1))?
                }
            }
            if node.children().len() > self.0.saturating_sub(pending.len()) {
                return None;
            }
            pending.extend(node.children());
        }
        Some(())
    }

    fn matrix(&mut self, matrix: &SymbolicExprMatrix) -> Option<()> {
        let (rows, cols) = matrix.shape();
        if rows.max(cols) > self.0 || rows.checked_mul(cols)? > self.0 {
            return None;
        }
        for row in 0..rows {
            for col in 0..cols {
                match matrix.get(row, col) {
                    Some(expr) => self.expression(expr)?,
                    None => self.spend(1)?,
                }
            }
        }
        Some(())
    }

    fn check_terms(&self, count: usize, variables: usize) -> Option<()> {
        (count <= self.0.div_ceil(2) && variables <= self.0).then_some(())
    }

    fn polynomial(&mut self, poly: &Polynomial) -> Option<()> {
        self.check_terms(poly.term_count(), poly.variables().len())?;
        for (powers, coefficient) in poly.terms() {
            self.rational(coefficient)?;
            for (var, &power) in poly.variables().iter().zip(powers) {
                if power > 0 {
                    self.name(var.name())?;
                }
            }
        }
        Some(())
    }
}

// At most four bits per decimal digit; never format a giant integer just to measure it.
fn digits(bits: u64) -> usize {
    usize::try_from(bits.div_ceil(4))
        .unwrap_or(usize::MAX)
        .max(1)
}

fn expression_summary(expr: &Expr, max: usize) -> String {
    if let ExprView::Add(terms) = expr.view()
        && terms.len() > max.div_ceil(2)
    {
        return format!("{} terms", terms.len());
    }
    let mut pending = vec![expr];
    let mut seen = HashSet::new();
    while let Some(node) = pending.pop() {
        if !seen.insert(node.value_node_id()) {
            continue;
        }
        if seen.len() > max || node.children().len() > max.saturating_sub(pending.len()) {
            return format!("at least {} DAG nodes", seen.len());
        }
        pending.extend(node.children());
    }
    format!("{} DAG nodes", seen.len())
}
