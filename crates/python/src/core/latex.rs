//! LaTeX rendering for Jupyter/IPython rich display.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed};
use symrs::{Expr, ExprView};

/// Renders an expression as LaTeX source without surrounding math delimiters.
pub(crate) fn latex(expression: &Expr) -> String {
    match expression.view() {
        ExprView::Rational(value) => rational_latex(value),
        ExprView::Symbol(symbol) => symbol_latex(symbol.name()),
        ExprView::Add(terms) => sum_latex(terms),
        ExprView::Mul(factors) => product_latex(factors),
        ExprView::Pow { base, exponent } if exponent.is_negative() => {
            format!("\\frac{{1}}{{{}}}", power_latex(base, &-exponent.clone()))
        }
        ExprView::Pow { base, exponent } => {
            format!("{}^{{{exponent}}}", grouped(base, GroupKind::PowerBase))
        }
        ExprView::RationalPow { base, exponent } => rational_power_latex(base, exponent),
        ExprView::Function { function, args } => function_latex(function.name(), args),
    }
}

/// Wraps a rendered body in inline math delimiters.
pub(crate) fn inline_math(body: &str) -> String {
    format!("${body}$")
}

/// Formats rows of rendered math cells (without inline delimiters).
pub(crate) fn bmatrix(rows: impl IntoIterator<Item = impl IntoIterator<Item = String>>) -> String {
    let body = rows
        .into_iter()
        .map(|row| row.into_iter().collect::<Vec<_>>().join(" & "))
        .collect::<Vec<_>>()
        .join(r" \\ ");
    format!(r"\begin{{bmatrix}} {body} \end{{bmatrix}}")
}

pub(crate) fn matrix_latex(matrix: &symrs::SymbolicExprMatrix) -> String {
    bmatrix((0..matrix.rows()).map(|r| {
        (0..matrix.columns()).map(move |c| matrix.get(r, c).map_or_else(|| "0".to_owned(), latex))
    }))
}

pub(crate) fn rational_latex(value: &BigRational) -> String {
    if value.denom().is_one() {
        return value.numer().to_string();
    }
    let sign = if value.is_negative() { "-" } else { "" };
    format!(
        "{sign}\\frac{{{}}}{{{}}}",
        value.numer().abs(),
        value.denom()
    )
}

fn rational_power_latex(base: &Expr, exponent: &BigRational) -> String {
    let two = BigInt::from(2);
    if exponent.denom() == &two {
        if exponent.numer().is_one() {
            return format!("\\sqrt{{{}}}", latex(base));
        }
        if *exponent.numer() == BigInt::from(-1) {
            return format!("\\frac{{1}}{{\\sqrt{{{}}}}}", latex(base));
        }
    }
    format!(
        "{}^{{{}}}",
        grouped(base, GroupKind::PowerBase),
        rational_latex(exponent)
    )
}

pub(crate) fn symbol_latex(name: &str) -> String {
    if let Some(greek) = greek_latex(name) {
        return greek.to_owned();
    }
    escape_latex_text(name)
}

fn greek_latex(name: &str) -> Option<&'static str> {
    Some(match name {
        "alpha" => "\\alpha",
        "beta" => "\\beta",
        "gamma" => "\\gamma",
        "delta" => "\\delta",
        "epsilon" => "\\epsilon",
        "zeta" => "\\zeta",
        "eta" => "\\eta",
        "theta" => "\\theta",
        "iota" => "\\iota",
        "kappa" => "\\kappa",
        "lambda" | "lamda" => "\\lambda",
        "mu" => "\\mu",
        "nu" => "\\nu",
        "xi" => "\\xi",
        "pi" => "\\pi",
        "rho" => "\\rho",
        "sigma" => "\\sigma",
        "tau" => "\\tau",
        "upsilon" => "\\upsilon",
        "phi" => "\\phi",
        "chi" => "\\chi",
        "psi" => "\\psi",
        "omega" => "\\omega",
        "Gamma" => "\\Gamma",
        "Delta" => "\\Delta",
        "Theta" => "\\Theta",
        "Lambda" => "\\Lambda",
        "Xi" => "\\Xi",
        "Pi" => "\\Pi",
        "Sigma" => "\\Sigma",
        "Upsilon" => "\\Upsilon",
        "Phi" => "\\Phi",
        "Psi" => "\\Psi",
        "Omega" => "\\Omega",
        _ => return None,
    })
}

pub(crate) fn escape_latex_text(name: &str) -> String {
    let mut rendered = String::with_capacity(name.len());
    for character in name.chars() {
        match character {
            '_' | '#' | '$' | '%' | '&' | '{' | '}' => {
                rendered.push('\\');
                rendered.push(character);
            }
            '\\' => rendered.push_str("\\text{\\textbackslash}"),
            '^' => rendered.push_str("\\text{\\textasciicircum}"),
            '~' => rendered.push_str("\\text{\\textasciitilde}"),
            _ => rendered.push(character),
        }
    }
    rendered
}

fn sum_latex(terms: &[Expr]) -> String {
    let mut rendered = String::new();
    for (index, term) in terms.iter().enumerate() {
        let (negative, magnitude) = split_sign(term);
        if index == 0 {
            if negative {
                rendered.push('-');
            }
        } else if negative {
            rendered.push_str(" - ");
        } else {
            rendered.push_str(" + ");
        }
        rendered.push_str(&latex(&magnitude));
    }
    rendered
}

pub(crate) fn split_sign(expression: &Expr) -> (bool, Expr) {
    match expression.view() {
        ExprView::Rational(value) if value.is_negative() => {
            (true, Expr::from_normalized_rational(-value))
        }
        ExprView::Mul(factors) => match factors.first().map(Expr::view) {
            Some(ExprView::Rational(value)) if value.is_negative() => {
                let mut positive = factors.to_vec();
                positive[0] = Expr::from_normalized_rational(-value);
                (true, Expr::mul(positive))
            }
            _ => (false, expression.clone()),
        },
        _ => (false, expression.clone()),
    }
}

fn product_latex(factors: &[Expr]) -> String {
    let mut numerator = Vec::new();
    let mut denominator = Vec::new();
    for factor in factors {
        match negative_power(factor) {
            Some((base, magnitude)) => denominator.push(power_latex(&base, &magnitude)),
            None => numerator.push(grouped(factor, GroupKind::Factor)),
        }
    }
    if denominator.is_empty() {
        return numerator.join(" ");
    }
    let top = if numerator.is_empty() {
        "1".to_owned()
    } else {
        numerator.join(" ")
    };
    format!("\\frac{{{top}}}{{{}}}", denominator.join(" "))
}

fn negative_power(expression: &Expr) -> Option<(Expr, BigInt)> {
    match expression.view() {
        ExprView::Pow { base, exponent } if exponent.is_negative() => {
            Some(((*base).clone(), -exponent.clone()))
        }
        _ => None,
    }
}

#[derive(Clone, Copy)]
enum GroupKind {
    AddOnly,
    Factor,
    PowerBase,
}

fn needs_parens(expression: &Expr, kind: GroupKind) -> bool {
    match (kind, expression.view()) {
        (_, ExprView::Add(_)) => true,
        (GroupKind::Factor, ExprView::Rational(value)) => !value.denom().is_one(),
        (
            GroupKind::PowerBase,
            ExprView::Mul(_) | ExprView::Pow { .. } | ExprView::RationalPow { .. },
        ) => true,
        (GroupKind::PowerBase, ExprView::Rational(value)) => {
            value.is_negative() || !value.denom().is_one()
        }
        _ => false,
    }
}

fn grouped(expression: &Expr, kind: GroupKind) -> String {
    let body = latex(expression);
    if needs_parens(expression, kind) {
        format!("\\left({body}\\right)")
    } else {
        body
    }
}

fn power_latex(base: &Expr, magnitude: &BigInt) -> String {
    if magnitude.is_one() {
        return grouped(base, GroupKind::AddOnly);
    }
    format!("{}^{{{magnitude}}}", grouped(base, GroupKind::PowerBase))
}

fn function_latex(name: &str, args: &[Expr]) -> String {
    if args.is_empty() {
        match name {
            "Pi" => return "\\pi".to_owned(),
            "I" => return "i".to_owned(),
            "E" => return "e".to_owned(),
            "Infinity" | "oo" => return "\\infty".to_owned(),
            _ => {}
        }
    }
    if let [argument] = args {
        match name {
            "sqrt" => return format!("\\sqrt{{{}}}", latex(argument)),
            "Abs" | "abs" => return format!("\\left|{}\\right|", latex(argument)),
            "log_abs" => return format!("\\log\\left|{}\\right|", latex(argument)),
            "Gamma" => return format!("\\Gamma\\left({}\\right)", latex(argument)),
            _ => {}
        }
    }
    let head = match name {
        "sin" => Some("\\sin"),
        "cos" => Some("\\cos"),
        "tan" => Some("\\tan"),
        "cot" => Some("\\cot"),
        "sec" => Some("\\sec"),
        "csc" => Some("\\csc"),
        "exp" => Some("\\exp"),
        "log" => Some("\\log"),
        "sinh" => Some("\\sinh"),
        "cosh" => Some("\\cosh"),
        "tanh" => Some("\\tanh"),
        "ArcTan" => Some("\\arctan"),
        "ArcSin" => Some("\\arcsin"),
        "ArcCos" => Some("\\arccos"),
        "ArcSinh" => Some("\\operatorname{arsinh}"),
        "ArcCosh" => Some("\\operatorname{arcosh}"),
        "ArcTanh" => Some("\\operatorname{artanh}"),
        _ => None,
    };
    if let Some(head) = head {
        let argument = args.first().map(latex).unwrap_or_default();
        return format!("{head}\\left({argument}\\right)");
    }
    let arguments = args.iter().map(latex).collect::<Vec<_>>().join(", ");
    format!(
        "\\operatorname{{{}}}\\left({arguments}\\right)",
        escape_latex_text(name)
    )
}

/// Renders a titled, ordered derivation for display in a notebook.
pub(crate) fn latex_steps(title: &str, steps: &[String]) -> String {
    let mut body = String::new();
    body.push_str(&format!("\\text{{{}}}\\\\", escape_latex_text(title)));
    for (index, step) in steps.iter().enumerate() {
        body.push_str(&format!(
            "\\text{{{}. {}}}\\\\",
            index + 1,
            escape_latex_text(step)
        ));
    }
    format!("$\\begin{{aligned}}{body}\\end{{aligned}}$")
}
