//! Expression output modes, display options, and symbol print hooks.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use symrs::{Expr, FormatOptions, format_expr, substitute};

use super::PyExpr;
use super::latex;
use super::programming::{placeholder_prefix, value_frontier};
use super::symbols::Hook;
use crate::display::budget::Value;
use crate::support::symrs_error;

/// Selects expression syntax and the mode seen by display hooks.
#[pyclass(eq, eq_int, frozen, module = "symrs")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum PrintMode {
    Symrs,
    Latex,
    Mathematica,
    MathML,
}

/// Options for plain SymRS display. Explicit display options omit domain conditions.
#[pyclass(frozen, get_all, name = "FormatOptions", module = "symrs")]
#[derive(Clone)]
struct PyFormatOptions {
    show_namespaces: bool,
    multiplication_operator: String,
    num_exp_as_superscript: bool,
    number_thousands_separator: Option<char>,
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PrintMode>()?;
    module.add_class::<PyFormatOptions>()?;
    module.add_function(wrap_pyfunction!(to_mathematica, module)?)?;
    module.add_function(wrap_pyfunction!(to_mathml, module)?)
}

/// Exports an expression in canonical Mathematica syntax.
#[pyfunction]
fn to_mathematica(expr: &PyExpr) -> String {
    expr.to_mathematica()
}

/// Exports the expression value as standalone Presentation MathML.
#[pyfunction]
fn to_mathml(expr: &PyExpr) -> String {
    expr.to_mathml()
}

#[pymethods]
impl PyExpr {
    /// Formats an expression. Non-None display keywords override `format_options`.
    /// Symrs and Latex honor display hooks; Mathematica and MathML are structural exports.
    #[pyo3(signature = (mode=None, *, format_options=None, show_namespaces=None,
        multiplication_operator=None, num_exp_as_superscript=None,
        number_thousands_separator=None))]
    fn format(
        slf: PyRef<'_, Self>,
        mode: Option<&Bound<'_, PyAny>>,
        format_options: Option<&PyFormatOptions>,
        show_namespaces: Option<bool>,
        multiplication_operator: Option<&str>,
        num_exp_as_superscript: Option<bool>,
        number_thousands_separator: Option<char>,
    ) -> PyResult<String> {
        let mode = PrintMode::extract(mode)?;
        let options = PyFormatOptions::for_rendering(
            format_options,
            show_namespaces,
            multiplication_operator,
            num_exp_as_superscript,
            number_thousands_separator,
        );
        if mode != PrintMode::Symrs && options.is_some() {
            return Err(PyValueError::new_err(
                "display options require Symrs print mode",
            ));
        }
        slf.render_with_hooks(slf.py(), mode, options.as_ref())
    }

    fn __format__(&self, py: Python<'_>, spec: &str) -> PyResult<String> {
        self.render_with_hooks(py, PrintMode::from_spec(spec)?, None)
    }

    /// LaTeX source without surrounding math delimiters.
    fn to_latex(&self, py: Python<'_>) -> PyResult<String> {
        self.render_with_hooks(py, PrintMode::Latex, None)
    }

    /// Canonical Mathematica syntax, including contexts and CAS-specific guards.
    fn to_mathematica(&self) -> String {
        symrs::to_mathematica(&self.inner)
    }

    /// Standalone Presentation MathML for the expression value.
    fn to_mathml(&self) -> String {
        symrs::to_mathml(&self.inner)
    }

    /// Complete LaTeX source, independent of the notebook display budget.
    fn latex(&self, py: Python<'_>) -> PyResult<String> {
        self.to_latex(py)
    }

    fn _repr_latex_(&self, py: Python<'_>) -> PyResult<String> {
        Value::Expression(&self.inner).latex(|| self.to_latex(py))
    }

    fn _repr_html_(&self) -> Option<String> {
        Value::Expression(&self.inner).html()
    }

    fn _display_size(&self) -> Option<usize> {
        Value::Expression(&self.inner).size()
    }
}

#[pymethods]
impl PyFormatOptions {
    #[new]
    #[pyo3(signature = (show_namespaces=true, multiplication_operator="*",
        num_exp_as_superscript=false, number_thousands_separator=None))]
    fn new(
        show_namespaces: bool,
        multiplication_operator: &str,
        num_exp_as_superscript: bool,
        number_thousands_separator: Option<char>,
    ) -> Self {
        Self {
            show_namespaces,
            multiplication_operator: multiplication_operator.to_owned(),
            num_exp_as_superscript,
            number_thousands_separator,
        }
    }
}

impl PyExpr {
    fn render_with_hooks(
        &self,
        py: Python<'_>,
        mode: PrintMode,
        options: Option<&PyFormatOptions>,
    ) -> PyResult<String> {
        mode.render(&self.inner, options, |node| {
            let Some(callback) = Hook::Print.get(node) else {
                return Ok(None);
            };
            let kwargs = PyDict::new(py);
            kwargs.set_item("mode", mode)?;
            callback
                .bind(py)
                .call((Self::from_expr(node.clone()),), Some(&kwargs))?
                .extract()
        })
    }
}

impl PrintMode {
    fn extract(mode: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        match mode {
            None => Ok(Self::Symrs),
            Some(mode) => match mode.extract::<PyRef<'_, Self>>() {
                Ok(mode) => Ok(*mode),
                Err(_) => Self::from_spec(&mode.extract::<String>()?),
            },
        }
    }

    fn from_spec(spec: &str) -> PyResult<Self> {
        match spec.to_ascii_lowercase().as_str() {
            "" | "symrs" => Ok(Self::Symrs),
            "latex" => Ok(Self::Latex),
            "mathematica" => Ok(Self::Mathematica),
            "mathml" => Ok(Self::MathML),
            _ => Err(PyValueError::new_err(
                "print mode must be Symrs, Latex, Mathematica or MathML",
            )),
        }
    }

    fn render(
        self,
        expression: &Expr,
        options: Option<&PyFormatOptions>,
        render_symbol: impl FnMut(&Expr) -> PyResult<Option<String>>,
    ) -> PyResult<String> {
        let format = match (self, options) {
            (Self::Mathematica, _) => return Ok(symrs::to_mathematica(expression)),
            (Self::MathML, _) => return Ok(symrs::to_mathml(expression)),
            (Self::Latex, _) => Display::Latex,
            (Self::Symrs, Some(options)) => Display::Configured(options),
            (Self::Symrs, None) => Display::Symrs,
        };
        let overrides = value_frontier(expression, render_symbol)?;
        match overrides.as_slice() {
            [] => Ok(format.render(expression)),
            [(node, output)] if node == expression => Ok(output.clone()),
            _ => format.render_with_overrides(expression, &overrides),
        }
    }
}

impl PyFormatOptions {
    fn for_rendering(
        base: Option<&Self>,
        show_namespaces: Option<bool>,
        multiplication_operator: Option<&str>,
        num_exp_as_superscript: Option<bool>,
        number_thousands_separator: Option<char>,
    ) -> Option<Self> {
        if base.is_none()
            && show_namespaces.is_none()
            && multiplication_operator.is_none()
            && num_exp_as_superscript.is_none()
            && number_thousands_separator.is_none()
        {
            return None;
        }
        let base = base
            .cloned()
            .unwrap_or_else(|| Self::new(true, "*", false, None));
        Some(Self {
            show_namespaces: show_namespaces.unwrap_or(base.show_namespaces),
            multiplication_operator: multiplication_operator
                .map(str::to_owned)
                .unwrap_or(base.multiplication_operator),
            num_exp_as_superscript: num_exp_as_superscript.unwrap_or(base.num_exp_as_superscript),
            number_thousands_separator: number_thousands_separator
                .or(base.number_thousands_separator),
        })
    }

    fn native(&self) -> FormatOptions {
        FormatOptions::new()
            .show_namespaces(self.show_namespaces)
            .multiplication_operator(&self.multiplication_operator)
            .num_exp_as_superscript(self.num_exp_as_superscript)
            .number_thousands_separator(self.number_thousands_separator)
    }
}

enum Display<'a> {
    Symrs,
    Latex,
    Configured(&'a PyFormatOptions),
}

impl Display<'_> {
    fn render(&self, expression: &Expr) -> String {
        match self {
            Self::Symrs => expression.to_string(),
            Self::Latex => latex::latex(expression),
            Self::Configured(options) => format_expr(expression, &options.native()),
        }
    }

    fn render_with_overrides(
        &self,
        expression: &Expr,
        overrides: &[(Expr, String)],
    ) -> PyResult<String> {
        // Mask overridden subtrees so the renderer still controls surrounding precedence.
        let operator = match self {
            Self::Configured(options) => options.multiplication_operator.as_str(),
            _ => "",
        };
        let prefix =
            placeholder_prefix(&[&expression.to_string(), &self.render(expression), operator]);
        let replacements = overrides
            .iter()
            .enumerate()
            .map(|(index, (node, _))| (node.clone(), Expr::symbol(format!("{prefix}{index}Z"))))
            .collect();
        let masked = substitute(expression, &replacements).map_err(symrs_error)?;
        let template = self.render(&masked);
        let mut sections = template.split(&prefix);
        let mut rendered = sections.next().unwrap_or_default().to_owned();
        for section in sections {
            let replacement = section.split_once('Z').and_then(|(index, tail)| {
                Some((overrides.get(index.parse::<usize>().ok()?)?, tail))
            });
            if let Some(((_, output), tail)) = replacement {
                if matches!(self, Self::Latex) && (tail.starts_with('^') || tail.starts_with('_')) {
                    rendered.push('{');
                    rendered.push_str(output);
                    rendered.push('}');
                } else {
                    rendered.push_str(output);
                }
                rendered.push_str(tail);
            } else {
                rendered.push_str(&prefix);
                rendered.push_str(section);
            }
        }
        Ok(rendered)
    }
}
