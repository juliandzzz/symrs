//! Presentation MathML output.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive};

use crate::{Expr, ExprView};

/// Emits a standalone Presentation MathML document for the expression value.
/// Domain conditions are not shown.
#[must_use]
pub fn to_mathml(expression: &Expr) -> String {
    let mut writer = MathMl {
        output: String::from("<math xmlns=\"http://www.w3.org/1998/Math/MathML\">"),
    };
    writer.write_expr(expression);
    writer.output.push_str("</math>");
    writer.output
}

struct MathMl {
    output: String,
}

impl MathMl {
    fn write_expr(&mut self, expr: &Expr) {
        if negative_term(expr) {
            self.element("mrow", |xml| {
                xml.token("mo", "−");
                xml.write_magnitude(expr);
            });
        } else {
            self.write_magnitude(expr);
        }
    }

    fn write_magnitude(&mut self, expr: &Expr) {
        match expr.view() {
            ExprView::Rational(rational) => self.write_rational(&rational.abs()),
            ExprView::Symbol(symbol) => self.token("mi", symbol.name()),
            ExprView::Add(terms) => self.write_sum(terms),
            ExprView::Mul(factors) => self.write_product(factors),
            ExprView::Pow { base, exponent } => {
                if exponent == &BigInt::from(-1) {
                    self.element("mfrac", |xml| {
                        xml.token("mn", "1");
                        xml.write_expr(base);
                    });
                } else {
                    self.write_power(base, |xml| xml.write_integer(exponent));
                }
            }
            ExprView::RationalPow { base, exponent } => {
                if exponent.numer().is_one() && exponent.denom().to_u8() == Some(2) {
                    self.element("msqrt", |xml| xml.write_expr(base));
                } else {
                    self.write_power(base, |xml| xml.write_rational(exponent));
                }
            }
            ExprView::Function { function, args } => self.write_call(function.name(), args),
        }
    }

    fn write_sum(&mut self, terms: &[Expr]) {
        self.element("mrow", |xml| {
            for (i, term) in terms.iter().enumerate() {
                if negative_term(term) {
                    xml.token("mo", "−");
                } else if i > 0 {
                    xml.token("mo", "+");
                }
                xml.write_magnitude(term);
            }
        });
    }

    fn write_product(&mut self, factors: &[Expr]) {
        let coefficient = factors.first().and_then(Expr::as_rational).map(Signed::abs);
        let factors = &factors[usize::from(coefficient.is_some())..];
        if coefficient
            .as_ref()
            .is_some_and(|value| !value.is_integer())
            || factors.iter().any(|expr| denominator(expr).is_some())
        {
            self.element("mfrac", |xml| {
                xml.write_factors(coefficient.as_ref().map(BigRational::numer), factors, false);
                xml.write_factors(coefficient.as_ref().map(BigRational::denom), factors, true);
            });
        } else {
            self.write_factors(coefficient.as_ref().map(BigRational::numer), factors, false);
        }
    }

    fn write_factors(&mut self, coefficient: Option<&BigInt>, factors: &[Expr], reciprocal: bool) {
        self.element("mrow", |xml| {
            let mut wrote_factor = false;
            if let Some(coefficient) = coefficient.filter(|n| !n.is_one()) {
                xml.write_integer(coefficient);
                wrote_factor = true;
            }
            for factor in factors {
                let inverse = denominator(factor);
                if inverse.is_some() != reciprocal {
                    continue;
                }
                if wrote_factor {
                    xml.token("mo", "×");
                }
                if let Some((base, magnitude)) = inverse {
                    if magnitude.is_one() {
                        xml.write_grouped(base, matches!(base.view(), ExprView::Add(_)));
                    } else {
                        xml.write_power(base, |xml| xml.write_integer(&magnitude));
                    }
                } else {
                    xml.write_grouped(factor, matches!(factor.view(), ExprView::Add(_)));
                }
                wrote_factor = true;
            }
            if !wrote_factor {
                xml.token("mn", "1");
            }
        });
    }

    fn write_power(&mut self, base: &Expr, exponent: impl FnOnce(&mut Self)) {
        self.element("msup", |xml| {
            let parens = matches!(
                base.view(),
                ExprView::Add(_)
                    | ExprView::Mul(_)
                    | ExprView::Pow { .. }
                    | ExprView::RationalPow { .. }
            ) || negative_term(base);
            xml.write_grouped(base, parens);
            exponent(xml);
        });
    }

    fn write_grouped(&mut self, expr: &Expr, group: bool) {
        if group {
            self.element("mrow", |xml| {
                xml.token("mo", "(");
                xml.write_expr(expr);
                xml.token("mo", ")");
            });
        } else {
            self.write_expr(expr);
        }
    }

    fn write_call(&mut self, name: &str, args: &[Expr]) {
        match (name, args) {
            ("Pi", []) => self.token("mi", "π"),
            ("E", []) => self.token("mi", "e"),
            ("I", []) => self.token("mi", "i"),
            ("sqrt" | "Sqrt", [arg]) => self.element("msqrt", |xml| xml.write_expr(arg)),
            ("Power" | "real_power", [base, exponent]) => {
                if exponent
                    .as_rational()
                    .is_some_and(|r| r.numer().is_one() && r.denom().to_u8() == Some(2))
                {
                    self.element("msqrt", |xml| xml.write_expr(base));
                } else {
                    self.write_power(base, |xml| xml.write_expr(exponent));
                }
            }
            _ => self.element("mrow", |xml| {
                xml.token("mi", name);
                xml.token("mo", "⁡");
                xml.token("mo", "(");
                for (i, arg) in args.iter().enumerate() {
                    if i > 0 {
                        xml.token("mo", ",");
                    }
                    xml.write_expr(arg);
                }
                xml.token("mo", ")");
            }),
        }
    }

    fn write_rational(&mut self, value: &BigRational) {
        if value.is_integer() {
            self.write_integer(value.numer());
        } else {
            self.element("mfrac", |xml| {
                xml.write_integer(value.numer());
                xml.write_integer(value.denom());
            });
        }
    }

    fn write_integer(&mut self, value: &BigInt) {
        self.token("mn", &value.to_string());
    }

    fn token(&mut self, tag: &str, text: &str) {
        self.element(tag, |xml| {
            for ch in text.chars() {
                match ch {
                    '&' => xml.output.push_str("&amp;"),
                    '<' => xml.output.push_str("&lt;"),
                    '>' => xml.output.push_str("&gt;"),
                    '"' => xml.output.push_str("&quot;"),
                    '\'' => xml.output.push_str("&apos;"),
                    ch if is_xml_character(ch) => xml.output.push(ch),
                    _ => xml.output.push('�'),
                }
            }
        });
    }

    fn element(&mut self, tag: &str, contents: impl FnOnce(&mut Self)) {
        self.output.push('<');
        self.output.push_str(tag);
        self.output.push('>');
        contents(self);
        self.output.push_str("</");
        self.output.push_str(tag);
        self.output.push('>');
    }
}

fn negative_term(expr: &Expr) -> bool {
    match expr.view() {
        ExprView::Rational(value) => value.is_negative(),
        ExprView::Mul(factors) => factors
            .first()
            .and_then(Expr::as_rational)
            .is_some_and(Signed::is_negative),
        _ => false,
    }
}

fn denominator(expr: &Expr) -> Option<(&Expr, BigInt)> {
    match expr.view() {
        ExprView::Pow { base, exponent } if exponent.is_negative() => Some((base, -exponent)),
        _ => None,
    }
}

fn is_xml_character(ch: char) -> bool {
    matches!(ch as u32, 0x9 | 0xA | 0xD | 0x20..=0xD7FF | 0xE000..=0xFFFD | 0x10000..=0x10FFFF)
}
