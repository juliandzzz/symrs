//! Exact expression fragments for FORM, without executing FORM or inferring declarations.

use std::borrow::Cow;

use num_bigint::BigInt;
use num_traits::{Signed, ToPrimitive};
use symrs_core::{ExactConstant, Expr, ExprError, ExprView};
use thiserror::Error;

use super::{
    index::{Index, IndexSpace},
    kinematics::{Momentum, dot},
    tensor::{TensorExpr, TensorFactor},
};

const ORDERED_PRODUCT: &str = "symrs::hep::form::ordered_product";
const CONSTANTS: [(&str, ExactConstant); 3] = [
    ("i_", ExactConstant::ImaginaryUnit),
    ("pi_", ExactConstant::Pi),
    ("ee_", ExactConstant::EulerNumber),
];

/// An expression could not be represented or read in the supported FORM dialect.
#[derive(Debug, Error)]
pub enum FormIoError {
    /// The input is not a single valid expression fragment.
    #[error("invalid FORM expression at byte {offset}: {message}")]
    Syntax {
        offset: usize,
        message: &'static str,
    },
    /// A valid SymRS expression or index is outside the supported FORM dialect.
    #[error("cannot represent in FORM: {0}")]
    Unsupported(&'static str),
    /// Arithmetic in input produced an undefined exact expression.
    #[error("undefined arithmetic in FORM expression: {0}")]
    Arithmetic(#[from] ExprError),
}

/// Formats an exact scalar expression as a FORM right-hand side, without a semicolon.
/// User-defined symbols, vectors, indices and functions must be declared in FORM.
/// Domain conditions not implied by the emitted syntax cannot be exported.
pub fn to_form_expr(expression: &Expr) -> Result<String, FormIoError> {
    let text = render(expression, Precedence::Sum)?;
    if !expression.domain_conditions().is_empty()
        && from_form_expr(&text)?.domain_conditions() != expression.domain_conditions()
    {
        return Err(FormIoError::Unsupported(
            "domain conditions absent from the expression syntax",
        ));
    }
    Ok(text)
}

/// Reads a FORM right-hand side, optionally ending in one semicolon, a `Local`
/// definition, or a printed `Name = expression;` assignment.
/// Returns symbolic applications with the original built-in heads (`d_`, `e_`, `g_`, etc.);
/// dot products and named exact constants use SymRS representations. Multiplication involving
/// multiple Dirac factors preserves their order in an opaque expression node. Other named functions
/// are treated as commuting. Other FORM statements and full programs are not supported.
pub fn from_form_expr(text: &str) -> Result<Expr, FormIoError> {
    let mut parser = Parser {
        input: text,
        rest: text,
    };
    let definition = parser.take_definition_prefix();
    let result = parser.sum(0)?;
    if !parser.take(";") && definition {
        return Err(parser.error("a definition must end with a semicolon"));
    }
    if !parser.rest.trim_start().is_empty() {
        return Err(parser.error("unexpected text after expression"));
    }
    Ok(result)
}

/// Emits a FORM `Local TensorExpr = ...;` definition.
/// FORM uses a single index label for either variance. Projectors onto separate
/// physical/evanescent subspaces cannot be represented by this syntax.
pub fn tensor_to_form(tensor: &TensorExpr) -> Result<String, FormIoError> {
    if tensor.is_zero() {
        return Ok("Local TensorExpr = 0;".into());
    }
    let mut terms = Vec::new();
    for term in tensor.terms() {
        let factors = term
            .factors()
            .iter()
            .map(tensor_factor)
            .collect::<Result<Vec<_>, _>>()?;
        terms.push(scaled_term(term.coefficient(), &factors.join("*"))?);
    }
    Ok(format!("Local TensorExpr = {};", format_sum(terms)))
}

#[derive(Clone, Copy, PartialEq, PartialOrd)]
enum Precedence {
    Sum,
    Product,
    Atom,
}

fn render(expression: &Expr, enclosing: Precedence) -> Result<String, FormIoError> {
    use Precedence::{Atom, Product, Sum};
    let (text, precedence) = match expression.view() {
        ExprView::Rational(r) if !r.is_integer() || r.is_negative() => (r.to_string(), Product),
        ExprView::Rational(r) => (r.to_string(), Atom),
        ExprView::Symbol(s) => (form_name(s.name())?.into_owned(), Atom),
        ExprView::Add(terms) => {
            let terms = terms
                .iter()
                .map(|term| render(term, Sum))
                .collect::<Result<Vec<_>, _>>()?;
            (format_sum(terms), Sum)
        }
        ExprView::Mul(factors) => {
            if factors
                .iter()
                .filter(|factor| contains_gamma(factor))
                .nth(1)
                .is_some()
            {
                return Err(FormIoError::Unsupported(
                    "a commutative product loses Dirac matrix order",
                ));
            }
            (render_join(factors, Product, "*")?, Product)
        }
        ExprView::Pow { base, exponent } => {
            if contains_gamma(base) {
                return Err(FormIoError::Unsupported(
                    "an integer power of a Dirac expression",
                ));
            }
            (format!("{}^{exponent}", render(base, Atom)?), Product)
        }
        ExprView::RationalPow { .. } => {
            return Err(FormIoError::Unsupported("a noninteger exponent"));
        }
        ExprView::Function { function, args } => render_call(function.name(), args)?,
    };
    Ok(if precedence < enclosing {
        format!("({text})")
    } else {
        text
    })
}

fn render_call(name: &str, args: &[Expr]) -> Result<(String, Precedence), FormIoError> {
    use Precedence::{Atom, Product, Sum};
    match name {
        "dot" => {
            let [left, right] = args else {
                return Err(FormIoError::Unsupported("dot product arity"));
            };
            if let (ExprView::Symbol(left), ExprView::Symbol(right)) = (left.view(), right.view()) {
                return Ok((
                    format!("{}.{}", form_name(left.name())?, form_name(right.name())?),
                    Atom,
                ));
            }
            Err(FormIoError::Unsupported(
                "dot products need two named vectors",
            ))
        }
        ORDERED_PRODUCT if args.len() >= 2 && args.iter().all(contains_gamma) => {
            Ok((render_join(args, Atom, "*")?, Product))
        }
        _ => {
            if args.is_empty()
                && let Some((form, _)) = CONSTANTS
                    .iter()
                    .find(|(_, constant)| constant.name() == name)
            {
                return Ok(((*form).into(), Atom));
            }
            if let Some(builtin) = builtin_function(name) {
                validate_builtin(builtin, args).map_err(FormIoError::Unsupported)?;
                let slots = args
                    .iter()
                    .map(|arg| {
                        if let Some(marker) = gamma_marker(arg) {
                            Ok(marker.into())
                        } else {
                            render(arg, Sum)
                        }
                    })
                    .collect::<Result<Vec<String>, _>>()?;
                return Ok((format!("{builtin}({})", slots.join(",")), Atom));
            }
            Ok((
                format!("{}({})", form_name(name)?, render_join(args, Sum, ",")?),
                Atom,
            ))
        }
    }
}

fn format_sum(terms: Vec<String>) -> String {
    let mut terms = terms.into_iter();
    let mut output = terms.next().unwrap_or_else(|| "0".into());
    for term in terms {
        if let Some(magnitude) = term.strip_prefix('-') {
            output.push_str(" - ");
            output.push_str(magnitude);
        } else {
            output.push_str(" + ");
            output.push_str(&term);
        }
    }
    output
}

fn render_join(
    expressions: &[Expr],
    context: Precedence,
    separator: &str,
) -> Result<String, FormIoError> {
    let rendered = expressions
        .iter()
        .map(|expr| render(expr, context))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rendered.join(separator))
}

pub(crate) fn form_name(name: &str) -> Result<Cow<'_, str>, FormIoError> {
    if name.starts_with(|c: char| c.is_ascii_alphabetic())
        && name.bytes().all(|b| b.is_ascii_alphanumeric())
    {
        Ok(Cow::Borrowed(name))
    } else if formal_name_body(name) {
        Ok(Cow::Owned(format!("[{name}]")))
    } else {
        Err(FormIoError::Unsupported(
            "identifier outside the regular or supported bracketed name syntax",
        ))
    }
}

fn formal_name_body(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b':'))
}

fn tensor_factor(factor: &TensorFactor) -> Result<String, FormIoError> {
    let indices = |head: &str, slots: &[&Index]| -> Result<String, FormIoError> {
        let names = slots
            .iter()
            .map(|idx| form_name(idx.label().name()))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(format!("{head}({})", names.join(",")))
    };
    match factor {
        TensorFactor::Metric { left, right } => indices("d_", &[left, right]),
        TensorFactor::Delta { upper, lower } => indices("d_", &[upper, lower]),
        TensorFactor::LeviCivita(slots) => indices("e_", &slots.each_ref()),
        TensorFactor::Momentum { momentum, index }
            if matches!(index.space(), IndexSpace::Lorentz | IndexSpace::Lorentz4) =>
        {
            indices(&form_name(momentum.name())?, &[index])
        }
        TensorFactor::Tensor {
            name,
            indices: slots,
        } => indices(&form_name(name.name())?, &slots.iter().collect::<Vec<_>>()),
        _ => Err(FormIoError::Unsupported(
            "momentum or metric projected onto a restricted index space",
        )),
    }
}

pub(crate) fn scaled_term(coefficient: &Expr, body: &str) -> Result<String, FormIoError> {
    let text = to_form_expr(coefficient)?;
    Ok(match (text.as_str(), body) {
        (_, "") => text,
        ("0", _) => text,
        ("1", _) => body.into(),
        ("-1", _) => format!("-{body}"),
        (_, _) if matches!(coefficient.view(), ExprView::Add(_)) => format!("({text})*{body}"),
        _ => format!("{text}*{body}"),
    })
}

fn builtin_function(name: &str) -> Option<&'static str> {
    ["d_", "e_", "g_", "gi_", "g5_", "g6_", "g7_"]
        .into_iter()
        .find(|builtin| name.eq_ignore_ascii_case(builtin))
}

fn gamma_marker(expr: &Expr) -> Option<&'static str> {
    if let ExprView::Function { function, args: [] } = expr.view() {
        ["5_", "6_", "7_"]
            .into_iter()
            .find(|marker| function.name() == *marker)
    } else {
        None
    }
}

fn validate_builtin(name: &str, args: &[Expr]) -> Result<(), &'static str> {
    let index = |arg: &Expr| match arg.view() {
        ExprView::Symbol(_) => true,
        ExprView::Rational(n) => n.is_integer() && !n.is_negative(),
        _ => false,
    };
    let valid = match (name, args) {
        ("d_", [a, b]) => index(a) && index(b),
        ("e_", [a, b, c, d]) => [a, b, c, d].into_iter().all(index),
        ("g_", [spin, slots @ ..]) => {
            index(spin)
                && slots
                    .iter()
                    .all(|arg| index(arg) || gamma_marker(arg).is_some())
        }
        ("g5_" | "g6_" | "g7_" | "gi_", [spin]) => index(spin),
        _ => false,
    };
    if valid {
        Ok(())
    } else {
        Err("invalid indices or arity for FORM built-in tensor")
    }
}

fn contains_gamma(expression: &Expr) -> bool {
    matches!(expression.view(), ExprView::Function { function, .. }
        if matches!(builtin_function(function.name()), Some("g_" | "gi_" | "g5_" | "g6_" | "g7_"))
            || function.name() == ORDERED_PRODUCT)
        || expression.children().iter().any(contains_gamma)
}

#[derive(Clone, Copy)]
struct Parser<'a> {
    input: &'a str,
    rest: &'a str,
}

impl<'a> Parser<'a> {
    fn take_definition_prefix(&mut self) -> bool {
        let mut probe = *self;
        let Ok((head, formal)) = probe.name() else {
            return false;
        };
        let found = probe.take("=")
            || (!formal
                && head.eq_ignore_ascii_case("Local")
                && probe.name().is_ok()
                && probe.take("="));
        if found {
            *self = probe;
        }
        found
    }

    fn sum(&mut self, depth: usize) -> Result<Expr, FormIoError> {
        if depth >= 128 {
            return Err(self.error("expression nesting exceeds 128 levels"));
        }
        let mut terms = vec![self.product(depth)?];
        loop {
            if self.take("+") {
                terms.push(self.product(depth)?);
            } else if self.take("-") {
                terms.push(-self.product(depth)?);
            } else {
                return Ok(Expr::add(terms));
            }
        }
    }

    fn product(&mut self, depth: usize) -> Result<Expr, FormIoError> {
        let mut commutative = Vec::new();
        let mut matrices = Vec::new();
        let mut divide = false;
        loop {
            let factor = self.signed_power(depth)?;
            match (divide, contains_gamma(&factor)) {
                (true, true) => return Err(self.error("cannot divide by a Dirac expression")),
                (true, false) => commutative.push(factor.pow_i64(-1)?),
                (false, true) => matrices.push(factor),
                (false, false) => commutative.push(factor),
            }
            divide = self.take("/");
            if !divide && !self.take("*") {
                break;
            }
        }
        if matrices.len() >= 2 {
            commutative.push(Expr::apply(ORDERED_PRODUCT, matrices));
        } else {
            commutative.extend(matrices);
        }
        Ok(Expr::mul(commutative))
    }

    fn signed_power(&mut self, depth: usize) -> Result<Expr, FormIoError> {
        let negative = self.take("-");
        if !negative {
            self.take("+");
        }
        let base = self.atom(depth)?;
        let expr = if self.take("^") {
            let paren = self.take("(");
            let negative = self.take("-");
            if !negative {
                self.take("+");
            }
            let power = self.integer()?;
            if paren {
                self.expect(")")?;
            }
            if contains_gamma(&base) {
                return Err(self.error("cannot raise a Dirac expression to a power"));
            }
            if let ExprView::Rational(value) = base.view()
                && power.to_u32().is_some_and(|n| {
                    value
                        .numer()
                        .bits()
                        .max(value.denom().bits())
                        .saturating_mul(u64::from(n))
                        > (1 << 20)
                })
            {
                return Err(self.error("expanded exact power exceeds the size limit"));
            }
            Expr::pow(base, if negative { -power } else { power })?
        } else {
            base
        };
        Ok(if negative { -expr } else { expr })
    }

    fn atom(&mut self, depth: usize) -> Result<Expr, FormIoError> {
        if self.take("(") {
            let expr = self.sum(depth + 1)?;
            self.expect(")")?;
            return Ok(expr);
        }
        if self.rest.starts_with(|c: char| c.is_ascii_digit()) {
            return Ok(Expr::integer(self.integer()?));
        }
        let (name, formal) = self.name()?;
        if self.take(".") {
            if !formal && name.ends_with('_') {
                return Err(self.error("dot product requires named vectors"));
            }
            let (right, right_formal) = self.name()?;
            if !right_formal && right.ends_with('_') {
                return Err(self.error("dot product requires named vectors"));
            }
            return Ok(dot(&Momentum::new(name), &Momentum::new(right)));
        }
        if self.take("(") {
            return self.call(name, formal, depth + 1);
        }
        if !formal && name.ends_with('_') {
            return CONSTANTS
                .iter()
                .find(|(form, _)| name.eq_ignore_ascii_case(form))
                .map(|&(_, constant)| Expr::exact_constant(constant))
                .ok_or_else(|| self.error("unknown FORM built-in symbol"));
        }
        Ok(Expr::symbol(name))
    }

    fn call(&mut self, name: &str, formal: bool, depth: usize) -> Result<Expr, FormIoError> {
        let builtin = builtin_function(name);
        if (formal && builtin.is_some()) || name == "dot" || name == ORDERED_PRODUCT {
            return Err(self.error("reserved interoperability function name"));
        }
        if builtin.is_none() && !formal && name.ends_with('_') {
            return Err(self.error("unknown FORM built-in function"));
        }
        let mut args = Vec::new();
        if !self.take(")") {
            loop {
                let marker = if builtin == Some("g_") && !args.is_empty() {
                    ["5_", "6_", "7_"]
                        .into_iter()
                        .find(|marker| self.take(marker))
                } else {
                    None
                };
                args.push(match marker {
                    Some(marker) => Expr::apply(marker, []),
                    None => self.sum(depth)?,
                });
                if self.take(")") {
                    break;
                }
                self.expect(",")?;
            }
        }
        if let Some(builtin) = builtin {
            validate_builtin(builtin, &args).map_err(|message| self.error(message))?;
            Ok(Expr::apply(builtin, args))
        } else {
            Ok(Expr::apply(name, args))
        }
    }

    fn name(&mut self) -> Result<(&'a str, bool), FormIoError> {
        if self.take("[") {
            let (name, rest) = self
                .rest
                .split_once(']')
                .ok_or_else(|| self.error("unclosed bracketed name"))?;
            if !formal_name_body(name) {
                return Err(self.error("unsupported bracketed name characters"));
            }
            self.rest = rest;
            return Ok((name, true));
        }
        if !self.rest.starts_with(|c: char| c.is_ascii_alphabetic()) {
            return Err(self.error("expected a number, parenthesis, or name"));
        }
        let name = self.prefix(|b| b.is_ascii_alphanumeric());
        if let Some(rest) = self.rest.strip_prefix('_') {
            let with_underscore = &self.input[self.offset() - name.len()..=self.offset()];
            self.rest = rest;
            Ok((with_underscore, false))
        } else {
            Ok((name, false))
        }
    }

    fn integer(&mut self) -> Result<BigInt, FormIoError> {
        self.rest = self.rest.trim_start();
        self.prefix(|b| b.is_ascii_digit())
            .parse()
            .map_err(|_| self.error("expected an integer"))
    }

    fn prefix(&mut self, predicate: impl Fn(u8) -> bool) -> &'a str {
        let size = self.rest.bytes().take_while(|&b| predicate(b)).count();
        let (prefix, rest) = self.rest.split_at(size);
        self.rest = rest;
        prefix
    }

    fn take(&mut self, token: &str) -> bool {
        self.rest = self.rest.trim_start();
        if let Some(rest) = self.rest.strip_prefix(token) {
            self.rest = rest;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, token: &str) -> Result<(), FormIoError> {
        if self.take(token) {
            Ok(())
        } else {
            Err(self.error("expected a closing delimiter or comma"))
        }
    }

    fn offset(&self) -> usize {
        self.input.len() - self.rest.len()
    }

    fn error(&self, message: &'static str) -> FormIoError {
        FormIoError::Syntax {
            offset: self.offset(),
            message,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn form_roundtrips_exact_arithmetic_and_builtin_tensors() {
        let input = "(2/3)*p2.p1 + i_*g_(1,mu,p1,5_) + D_(mu,nu) + e_(mu,nu,rho,sig) - x^(-2);";
        let expression = from_form_expr(input).unwrap();
        let output = to_form_expr(&expression).unwrap();
        assert_eq!(from_form_expr(&output).unwrap(), expression);
        for expected in [
            "2/3",
            "p1.p2",
            "g_(1,mu,p1,5_)",
            "d_(mu,nu)",
            "e_(mu,nu,rho,sig)",
            "x^-2",
            "i_",
        ] {
            assert!(output.contains(expected), "{output}");
        }
        assert_eq!(
            from_form_expr("i_").unwrap(),
            Expr::exact_constant(ExactConstant::ImaginaryUnit)
        );
        assert_eq!(from_form_expr("-2^2 + 6/3*2").unwrap(), Expr::integer(0));
        assert_eq!(
            from_form_expr("3/(2*5)").unwrap(),
            Expr::rational(3, 10).unwrap()
        );
        assert_eq!(from_form_expr("[mu_1]").unwrap(), Expr::symbol("mu_1"));
        assert_eq!(
            from_form_expr("Printed = p2.p1;").unwrap(),
            dot(&Momentum::new("p1"), &Momentum::new("p2"))
        );
    }

    #[test]
    fn form_roundtrips_ordered_gamma_products() {
        let input = "4*(g_(1,zeta)*g_(1,alpha)+g_(1,nu))*g_(1,mu)";
        let expression = from_form_expr(input).unwrap();
        assert_ne!(
            from_form_expr("g_(1,zeta)*g_(1,alpha)").unwrap(),
            from_form_expr("g_(1,alpha)*g_(1,zeta)").unwrap()
        );
        let output = to_form_expr(&expression).unwrap();
        assert!(output.contains("g_(1,zeta)*g_(1,alpha)"), "{output}");
        assert_eq!(from_form_expr(&output).unwrap(), expression);
        let reordered = Expr::mul([
            Expr::apply("g_", [Expr::integer(1), Expr::symbol("nu")]),
            Expr::apply("g_", [Expr::integer(1), Expr::symbol("mu")]),
        ]);
        assert!(matches!(
            to_form_expr(&reordered),
            Err(FormIoError::Unsupported(_))
        ));
    }

    #[test]
    fn emits_typed_lorentz_tensor() {
        let mu = Index::lorentz("mu");
        let nu = Index::lorentz("nu");
        let p = Momentum::new("p1");
        let metric = TensorExpr::metric(mu.clone(), nu.clone()).unwrap();
        let momentum = TensorExpr::momentum(p.clone(), nu.clone());
        let tensor = metric.mul(&momentum);
        let text = tensor_to_form(&tensor).unwrap();
        assert_eq!(text, "Local TensorExpr = d_(mu,nu)*p1(nu);");
        assert_eq!(
            to_form_expr(&from_form_expr(&text).unwrap()).unwrap(),
            "d_(mu,nu)*p1(nu)"
        );
        let epsilon = TensorExpr::levi_civita_momenta([
            p.clone(),
            Momentum::new("p2"),
            Momentum::new("p3"),
            Momentum::new("p4"),
        ]);
        assert!(from_form_expr(&tensor_to_form(&epsilon).unwrap()).is_ok());
        let projected = TensorExpr::projected_metric(IndexSpace::LorentzEps, mu, nu).unwrap();
        assert!(matches!(
            tensor_to_form(&projected),
            Err(FormIoError::Unsupported(_))
        ));
    }

    #[test]
    fn rejects_nonexpressions_and_information_loss() {
        for input in [
            "Symbols x;",
            "Local F = x",
            "x; y;",
            "d_(mu)",
            "e_(mu,nu,rho)",
            "g_()",
            "g_(5_,mu)",
            "g_(1,mu)^2",
            "1/g_(1,mu)",
            "x^(1/2)",
            "x+",
            "1/0",
        ] {
            assert!(from_form_expr(input).is_err(), "accepted {input}");
        }
        assert!(to_form_expr(&from_form_expr("x/x").unwrap()).is_err());
        let text = format!("{}x{}", "(".repeat(130), ")".repeat(130));
        assert!(matches!(
            from_form_expr(&text),
            Err(FormIoError::Syntax { .. })
        ));
    }
}
