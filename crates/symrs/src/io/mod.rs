//! Deterministic parsing, pretty-printing, and versioned serialization for Expr.
//!
//! The standard grammar uses exact integer/rational literals and explicit
//! multiplication. The Mathematica mode adds bracketed applications, contexts,
//! implicit products, exact decimal literals, and general power syntax.

use thiserror::Error;

use crate::ExprError;

pub mod binary;
pub mod interop;
pub mod json;
mod mathematica;
pub(crate) use mathematica::EllipticParameterHead;
mod mathml;
mod parser;
mod printer;
mod text;

pub use mathml::to_mathml;

pub use parser::{
    ParseMode, ParseOptions, deserialize_expr, deserialize_expr_with_limits, parse_expr,
    parse_expr_with, try_parse_polynomial_sum,
};
pub use printer::{
    pretty_expr, pretty_expr_with_limits, serialize_expr, serialize_expr_with_limits,
};
pub use text::{FormatOptions, format_expr, to_mathematica};

/// The maximum numeric-base exponent accepted by default when parsing powers.
pub const DEFAULT_EXPR_IO_MAX_NUMERIC_POWER_EXPONENT: u32 = 64;

/// Optional limits for parsing, formatting, and serialization at data boundaries.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExprIoLimits {
    /// Maximum UTF-8 input or output size.
    pub max_bytes: usize,
    /// Maximum expression and guard nodes processed.
    pub max_nodes: usize,
    /// Maximum recursive expression nesting.
    pub max_depth: usize,
    /// Maximum UTF-8 bytes in a symbol, function, or predicate name.
    pub max_string_bytes: usize,
    /// Maximum decimal digits in an integer literal.
    pub max_integer_digits: usize,
    /// Maximum u32 exponent evaluated for a nontrivial exact rational base.
    pub max_numeric_power_exponent: u32,
}

impl ExprIoLimits {
    /// Conservative input policy for parsing untrusted text and wire data.
    #[must_use]
    pub const fn untrusted() -> Self {
        Self {
            max_bytes: 1_048_576,
            max_nodes: 100_000,
            max_depth: 256,
            max_string_bytes: 65_536,
            max_integer_digits: 4096,
            max_numeric_power_exponent: DEFAULT_EXPR_IO_MAX_NUMERIC_POWER_EXPONENT,
        }
    }

    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_bytes: usize::MAX,
            max_nodes: usize::MAX,
            max_depth: usize::MAX,
            max_string_bytes: usize::MAX,
            max_integer_digits: usize::MAX,
            max_numeric_power_exponent: u32::MAX,
        }
    }

    #[must_use]
    pub const fn with_max_bytes(mut self, value: usize) -> Self {
        self.max_bytes = value;
        self
    }

    #[must_use]
    pub const fn with_max_nodes(mut self, value: usize) -> Self {
        self.max_nodes = value;
        self
    }

    #[must_use]
    pub const fn with_max_depth(mut self, value: usize) -> Self {
        self.max_depth = value;
        self
    }

    #[must_use]
    pub const fn with_max_string_bytes(mut self, value: usize) -> Self {
        self.max_string_bytes = value;
        self
    }

    #[must_use]
    pub const fn with_max_integer_digits(mut self, value: usize) -> Self {
        self.max_integer_digits = value;
        self
    }

    #[must_use]
    pub const fn with_max_numeric_power_exponent(mut self, value: u32) -> Self {
        self.max_numeric_power_exponent = value;
        self
    }
}

impl Default for ExprIoLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

/// A resource bound exceeded by expression input or output.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ExprIoResource {
    /// Input text exceeded its byte limit.
    InputBytes,
    /// Printed or serialized output exceeded its byte limit.
    OutputBytes,
    /// Too many expressions or guards were processed.
    Nodes,
    /// Expression nesting exceeded its limit.
    Depth,
    /// A name exceeded its UTF-8 byte limit.
    StringBytes,
    /// An integer literal exceeded its decimal digit limit.
    IntegerDigits,
    /// A numeric-base power exceeded its configured exponent limit.
    NumericPowerExponent,
}

/// An error while parsing, printing, or serializing an expression.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum ExprIoError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    /// The input is malformed at the reported UTF-8 byte offset.
    #[error("invalid expression syntax at byte {offset}")]
    InvalidSyntax { offset: usize },
    /// A serialized expression uses an unsupported version.
    #[error("unsupported expression serialization version")]
    UnsupportedVersion,
    /// The serialized input describes a non-canonical or lossy expression tree.
    #[error("serialized expression is not canonical")]
    NonCanonicalSerialization,
    /// A resource limit was exceeded.
    #[error("expression I/O resource limit exceeded: {resource:?} (limit {limit})")]
    ResourceLimit {
        /// The bound that was reached.
        resource: ExprIoResource,
        /// The configured maximum.
        limit: usize,
    },
    /// A parsed exact expression violates a constructor invariant.
    #[error(transparent)]
    Expression(#[from] ExprError),
}

fn check_input_size(input: &str, limits: ExprIoLimits) -> Result<(), ExprIoError> {
    if input.len() > limits.max_bytes {
        return Err(ExprIoError::ResourceLimit {
            resource: ExprIoResource::InputBytes,
            limit: limits.max_bytes,
        });
    }
    Ok(())
}

#[derive(Clone)]
struct Budget {
    limits: ExprIoLimits,
    nodes: symrs_core::WorkGuard,
    depth: usize,
}

impl Budget {
    fn new(limits: ExprIoLimits) -> Self {
        Self {
            limits,
            nodes: symrs_core::WorkGuard::with_limit(Some(limits.max_nodes)),
            depth: 0,
        }
    }

    fn bump_node(&mut self) -> Result<(), ExprIoError> {
        self.nodes.tick().map_err(|error| {
            error.into_error(|limit| ExprIoError::ResourceLimit {
                resource: ExprIoResource::Nodes,
                limit,
            })
        })
    }

    fn enter(&mut self) -> Result<(), ExprIoError> {
        if self.depth >= self.limits.max_depth {
            return Err(ExprIoError::ResourceLimit {
                resource: ExprIoResource::Depth,
                limit: self.limits.max_depth,
            });
        }
        self.depth += 1;
        Ok(())
    }

    fn leave(&mut self) {
        self.depth -= 1;
    }

    fn check_string(&self, value: &str) -> Result<(), ExprIoError> {
        if value.len() > self.limits.max_string_bytes {
            return Err(ExprIoError::ResourceLimit {
                resource: ExprIoResource::StringBytes,
                limit: self.limits.max_string_bytes,
            });
        }
        Ok(())
    }

    fn check_integer_digits(&self, digits: usize) -> Result<(), ExprIoError> {
        if digits > self.limits.max_integer_digits {
            return Err(ExprIoError::ResourceLimit {
                resource: ExprIoResource::IntegerDigits,
                limit: self.limits.max_integer_digits,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::{DomainCondition, Expr, ExprError};
    use num_rational::BigRational;

    use super::*;

    #[test]
    fn pretty_parse_roundtrip_preserves_nested_values_and_guards() {
        let theta = Expr::symbol("θ");
        let inner = Expr::pow(theta.clone(), -2).expect("nonzero symbolic power");
        let nested = Expr::apply(
            "odd function",
            [
                Expr::add([Expr::rational(7, 9).expect("rational"), inner]),
                Expr::arctanh(Expr::symbol("δ")),
            ],
        )
        .with_domain_condition(DomainCondition::predicate(
            "client::admissible",
            [theta.clone()],
        ));
        let text = pretty_expr(&nested).expect("within default limits");
        let parsed = parse_expr(&text).expect("valid pretty syntax");
        assert_eq!(serialize_expr(&parsed), serialize_expr(&nested), "{text}");
        assert_eq!(parsed, nested);
        assert_eq!(
            deserialize_expr(&serialize_expr(&nested).unwrap()),
            Ok(nested)
        );
        assert!(text.contains("θ"));
        assert!(text.contains("pred(\"client::admissible\""));
    }

    #[test]
    fn stable_versioned_fixture_preserves_power_guard_and_unicode() {
        let expression = Expr::pow(Expr::symbol("θ"), -2).expect("symbolic inverse square");
        let serialized = serialize_expr(&expression).expect("within default limits");
        assert_eq!(serialized, "symrs-expr-v1:P(S(\"θ\"){},-2){NZ(S(\"θ\"){})}");
        assert_eq!(deserialize_expr(&serialized), Ok(expression));
        assert_eq!(
            serialize_expr(&deserialize_expr(&serialized).unwrap()),
            Ok(serialized)
        );
        assert_eq!(
            serialize_expr(&Expr::apply("f", [Expr::symbol("x")])),
            Ok("symrs-expr-v1:F(\"f\",[S(\"x\"){}]){}".to_owned())
        );
    }

    #[test]
    fn pretty_arithmetic_notation_is_deterministic_and_exact() {
        let x = Expr::symbol("x");
        let expression = Expr::add([
            Expr::rational(2, 3).expect("rational"),
            Expr::pow(x.clone(), 2).expect("positive power"),
        ]);
        let notation = pretty_expr(&expression).expect("within default limits");
        assert_eq!(notation, "2/3+x^2");
        assert_eq!(parse_expr(&notation), Ok(expression));
    }

    #[test]
    fn rational_power_notation_and_serialization_round_trip_exactly() {
        let x = Expr::symbol("x");
        let power = Expr::pow_rational(x.clone(), BigRational::new(1.into(), 2.into()))
            .expect("symbolic real square root");
        let notation = pretty_expr(&power).expect("within default limits");
        assert!(notation.contains("rational_power(x,1/2)"));
        assert_eq!(parse_expr(&notation), Ok(power.clone()));

        let serialized = serialize_expr(&power).expect("within default limits");
        assert!(serialized.contains("RP("));
        assert_eq!(deserialize_expr(&serialized), Ok(power));

        let general_real_power = Expr::apply("real_power", [x.clone(), Expr::symbol("y")]);
        let general_notation = pretty_expr(&general_real_power).expect("within default limits");
        assert_eq!(general_notation, "real_power(x,y)");
        assert_eq!(parse_expr(&general_notation), Ok(general_real_power));

        let reserved_function = Expr::apply("rational_power", [x, Expr::symbol("y")]);
        let reserved_notation = pretty_expr(&reserved_function).expect("within default limits");
        assert_eq!(reserved_notation, "\"rational_power\"(x,y)");
        assert_eq!(parse_expr(&reserved_notation), Ok(reserved_function));
    }

    #[test]
    fn lowercase_inverse_names_parse_as_active_principal_real_branches() {
        let x = Expr::symbol("x");
        let aliases = [
            ("arcsin", "ArcSin"),
            ("arccos", "ArcCos"),
            ("arctan", "ArcTan"),
            ("arccot", "ArcCot"),
            ("arcsec", "ArcSec"),
            ("arccsc", "ArcCsc"),
            ("arcsinh", "ArcSinh"),
            ("arccosh", "ArcCosh"),
            ("arctanh", "ArcTanh"),
            ("arccoth", "ArcCoth"),
            ("arcsech", "ArcSech"),
            ("arccsch", "ArcCsch"),
        ];

        for (alias, active_head) in aliases {
            let parsed = parse_expr(&format!("{alias}(x)"))
                .unwrap_or_else(|error| panic!("parse {alias}(x): {error}"));
            let expected = crate::math::rubi_function(active_head, vec![x.clone()])
                .unwrap_or_else(|error| panic!("construct {active_head}: {error}"));
            assert_eq!(parsed, expected, "{alias}");
            assert_eq!(
                parse_expr(&pretty_expr(&parsed).expect("print inverse alias")),
                Ok(parsed),
                "{alias} pretty roundtrip"
            );
        }

        assert_eq!(
            parse_expr("\"arctan\"(x)"),
            Ok(Expr::apply("arctan", [x.clone()])),
            "quoted lowercase function names stay symbolic"
        );
        assert_eq!(
            parse_expr("ArcSin(x)"),
            Ok(Expr::apply("ArcSin", [x.clone()])),
            "case-sensitive Rubi heads stay symbolic in surface syntax"
        );
        assert_eq!(
            parse_expr("arcsin(x,y)"),
            Ok(Expr::apply("arcsin", [x, Expr::symbol("y")])),
            "wrong inverse arity remains a symbolic function"
        );
    }

    #[test]
    fn serialized_rational_power_rejects_zero_denominator() {
        assert_eq!(
            deserialize_expr("symrs-expr-v1:RP(S(\"x\"){},1,0){}"),
            Err(ExprIoError::Expression(ExprError::ZeroDenominator))
        );
    }

    #[test]
    fn serialization_preserves_structural_distinctions() {
        let symbol = Expr::symbol("f");
        let nullary_function = Expr::apply("f", []);
        let guarded = symbol.with_domain_condition(DomainCondition::NonZero(Expr::symbol("x")));
        assert_ne!(symbol, nullary_function);
        assert_ne!(symbol, guarded);
        for expression in [symbol, nullary_function, guarded] {
            let roundtrip = deserialize_expr(&serialize_expr(&expression).unwrap()).unwrap();
            assert_eq!(roundtrip, expression);
        }
    }

    #[test]
    fn arbitrary_names_are_escaped_and_parseable() {
        let expression = Expr::apply("guard", [Expr::symbol("a\nβ")]);
        let text = pretty_expr(&expression).unwrap();
        assert_eq!(text, "\"guard\"(\"a\\nβ\")");
        assert_eq!(parse_expr(&text).unwrap(), expression);
        let serialized = serialize_expr(&expression).unwrap();
        assert_eq!(deserialize_expr(&serialized).unwrap(), expression);
    }

    #[test]
    fn malformed_unknown_and_noncanonical_inputs_are_rejected() {
        assert!(matches!(
            parse_expr("f("),
            Err(ExprIoError::InvalidSyntax { .. })
        ));
        assert!(matches!(
            parse_expr("1/0"),
            Err(ExprIoError::Expression(ExprError::ZeroDenominator))
        ));
        assert_eq!(
            deserialize_expr("symrs-expr-v2:S(\"x\"){}"),
            Err(ExprIoError::UnsupportedVersion)
        );
        assert_eq!(
            deserialize_expr("symrs-expr-v1: S(\"x\"){}"),
            Err(ExprIoError::NonCanonicalSerialization)
        );
        assert_eq!(
            deserialize_expr("symrs-expr-v1:A[S(\"x\"){},S(\"x\"){}]{}"),
            Err(ExprIoError::NonCanonicalSerialization)
        );
    }

    #[test]
    fn untrusted_input_limits_cover_bytes_depth_nodes_strings_and_integers() {
        let defaults = ExprIoLimits::default();
        let serialized = serialize_expr(&Expr::apply("f", [Expr::symbol("x")])).unwrap();
        let limits = ExprIoLimits {
            max_bytes: 3,
            ..defaults
        };
        assert_eq!(
            parse_expr_with("long", ParseOptions::new().with_limits(limits)),
            Err(ExprIoError::ResourceLimit {
                resource: ExprIoResource::InputBytes,
                limit: 3
            })
        );
        assert!(matches!(
            deserialize_expr_with_limits(&serialized, limits),
            Err(ExprIoError::ResourceLimit {
                resource: ExprIoResource::InputBytes,
                ..
            })
        ));
        let limits = ExprIoLimits {
            max_depth: 2,
            ..defaults
        };
        assert!(matches!(
            parse_expr_with("(((x)))", ParseOptions::new().with_limits(limits)),
            Err(ExprIoError::ResourceLimit {
                resource: ExprIoResource::Depth,
                ..
            })
        ));
        let limits = ExprIoLimits {
            max_depth: 1,
            ..defaults
        };
        assert!(matches!(
            deserialize_expr_with_limits(&serialized, limits),
            Err(ExprIoError::ResourceLimit {
                resource: ExprIoResource::Depth,
                ..
            })
        ));
        let limits = ExprIoLimits {
            max_nodes: 1,
            ..defaults
        };
        assert!(matches!(
            parse_expr_with("f(x)", ParseOptions::new().with_limits(limits)),
            Err(ExprIoError::ResourceLimit {
                resource: ExprIoResource::Nodes,
                ..
            })
        ));
        assert!(matches!(
            deserialize_expr_with_limits(&serialized, limits),
            Err(ExprIoError::ResourceLimit {
                resource: ExprIoResource::Nodes,
                ..
            })
        ));
        let limits = ExprIoLimits {
            max_string_bytes: 2,
            ..defaults
        };
        assert!(matches!(
            parse_expr_with("\"long name\"", ParseOptions::new().with_limits(limits)),
            Err(ExprIoError::ResourceLimit {
                resource: ExprIoResource::StringBytes,
                ..
            })
        ));
        let limits = ExprIoLimits {
            max_integer_digits: 2,
            ..defaults
        };
        assert!(matches!(
            parse_expr_with("123", ParseOptions::new().with_limits(limits)),
            Err(ExprIoError::ResourceLimit {
                resource: ExprIoResource::IntegerDigits,
                ..
            })
        ));
    }

    #[test]
    fn numeric_power_and_printed_output_limits_are_checked() {
        assert!(matches!(
            parse_expr_with(
                "2^65",
                ParseOptions::new()
                    .with_limits(ExprIoLimits::default().with_max_numeric_power_exponent(64))
            ),
            Err(ExprIoError::ResourceLimit {
                resource: ExprIoResource::NumericPowerExponent,
                ..
            })
        ));
        let expression = Expr::apply("function_with_a_long_name", [Expr::symbol("x")]);
        let limits = ExprIoLimits {
            max_bytes: 5,
            ..ExprIoLimits::default()
        };
        assert!(matches!(
            pretty_expr_with_limits(&expression, limits),
            Err(ExprIoError::ResourceLimit {
                resource: ExprIoResource::OutputBytes,
                ..
            })
        ));
    }

    #[test]
    fn mathematica_principal_power_is_distinct_from_real_rational_power() {
        let x = Expr::symbol("x");
        let third = BigRational::new(1.into(), 3.into());
        for base in [x, Expr::integer(-2), Expr::integer(2)] {
            let real = Expr::pow_rational(base, third.clone()).unwrap();
            assert_eq!(
                parse_expr_with(&to_mathematica(&real), ParseOptions::mathematica()),
                Ok(real)
            );
        }

        assert_eq!(
            Expr::pow_rational(Expr::integer(-8), third).unwrap(),
            Expr::integer(-2)
        );
        let principal = parse_expr_with("(-8)^(1/3)", ParseOptions::mathematica()).unwrap();
        let i = Expr::exact_constant(crate::ExactConstant::ImaginaryUnit);
        let sqrt_three =
            Expr::pow_rational(Expr::integer(3), BigRational::new(1.into(), 2.into())).unwrap();
        assert_eq!(
            principal,
            Expr::add([Expr::integer(1), Expr::mul([i, sqrt_three])])
        );
        assert_eq!(
            parse_expr_with("Power[-8,1/3]", ParseOptions::mathematica()),
            Ok(principal)
        );
        assert_eq!(
            parse_expr_with("x^(1/3)", ParseOptions::mathematica()),
            Ok(Expr::apply(
                "Power",
                [Expr::symbol("x"), Expr::rational(1, 3).unwrap()]
            ))
        );
        let symbolic = parse_expr_with("x^(1/3)", ParseOptions::mathematica()).unwrap();
        assert_eq!(to_mathematica(&symbolic), "Power[x, 1/3]");
        assert_eq!(
            parse_expr_with(&to_mathematica(&symbolic), ParseOptions::mathematica()),
            Ok(symbolic)
        );
    }

    #[test]
    fn mathematica_real_rational_power_mode_is_explicit() {
        let parse_real = |input| {
            parse_expr_with(
                input,
                ParseOptions::new().with_mode(ParseMode::MathematicaRealRationalPowers),
            )
        };
        assert_eq!(parse_real("(-8)^(1/3)"), Ok(Expr::integer(-2)));
        assert_eq!(parse_real("Power[-8,1/3]"), Ok(Expr::integer(-2)));
        assert_ne!(
            parse_expr_with("Power[-8,1/3]", ParseOptions::mathematica()),
            Ok(Expr::integer(-2))
        );

        let x = Expr::symbol("x");
        let half = BigRational::new(1.into(), 2.into());
        assert_eq!(
            parse_real("2 x^(1/2)"),
            Ok(Expr::mul([
                Expr::integer(2),
                Expr::pow_rational(x, half).unwrap()
            ]))
        );
    }

    #[test]
    fn mathematica_rubi_special_heads_round_trip_without_evaluation() {
        let symbols = ["a", "b", "c", "d", "e", "f"];
        for (head, arity) in [
            ("ProductLog", 1),
            ("ProductLog", 2),
            ("AppellF1", 6),
            ("ExpIntegralE", 2),
            ("Hypergeometric2F1", 4),
            ("EllipticF", 2),
            ("EllipticE", 1),
            ("EllipticE", 2),
            ("EllipticPi", 2),
            ("EllipticPi", 3),
            ("PolyLog", 2),
            ("SinIntegral", 1),
            ("CosIntegral", 1),
            ("SinhIntegral", 1),
            ("CoshIntegral", 1),
            ("ExpIntegralEi", 1),
            ("LogIntegral", 1),
            ("FresnelS", 1),
            ("FresnelC", 1),
            ("Erf", 1),
            ("Erf", 2),
            ("Erfi", 1),
            ("Gamma", 1),
            ("Gamma", 2),
            ("Gamma", 3),
            ("LogGamma", 1),
            ("PolyGamma", 1),
            ("PolyGamma", 2),
            ("Zeta", 1),
            ("Zeta", 2),
        ] {
            let names = &symbols[..arity];
            let internal = match (head, arity) {
                ("EllipticF", 2) => "symrs::math::EllipticFParameter",
                ("EllipticE", 2) => "symrs::math::EllipticEParameter",
                ("EllipticPi", 3) => "symrs::math::EllipticPiParameter",
                _ => head,
            };
            let expression = Expr::apply(internal, names.iter().copied().map(Expr::symbol));
            let input = format!("{head}[{}]", names.join(", "));

            assert_eq!(
                parse_expr_with(&input, ParseOptions::mathematica()),
                Ok(expression.clone()),
                "{input}"
            );
            assert_eq!(to_mathematica(&expression), input);
        }
    }

    #[test]
    fn mathematica_inverse_aliases_normalize_only_application_heads_at_known_arities() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        for (alias, head) in [
            ("arccot", "ArcCot"),
            ("arcsec", "ArcSec"),
            ("arccsc", "ArcCsc"),
            ("arccoth", "ArcCoth"),
            ("arcsech", "ArcSech"),
            ("arccsch", "ArcCsch"),
        ] {
            let canonical = Expr::apply(head, [x.clone()]);
            let opaque = Expr::apply(alias, [x.clone()]);
            let unknown_arity = Expr::apply(alias, [x.clone(), y.clone()]);
            let alias_text = format!("{alias}[x]");
            let canonical_text = format!("{head}[x]");
            let opaque_text = format!(r#"CAS`Apply["{alias}", x]"#);
            let unknown_arity_text = format!("{alias}[x, y]");

            assert_eq!(
                parse_expr_with(&alias_text, ParseOptions::mathematica()),
                Ok(canonical.clone())
            );
            assert_eq!(to_mathematica(&canonical), canonical_text);
            assert_eq!(
                parse_expr_with(&opaque_text, ParseOptions::mathematica()),
                Ok(opaque.clone())
            );
            assert_eq!(to_mathematica(&opaque), opaque_text);
            assert_eq!(
                parse_expr_with(&unknown_arity_text, ParseOptions::mathematica()),
                Ok(unknown_arity.clone())
            );
            assert_eq!(to_mathematica(&unknown_arity), unknown_arity_text);
            assert_eq!(
                parse_expr_with(alias, ParseOptions::mathematica()),
                Ok(Expr::symbol(alias))
            );
        }
    }

    #[test]
    fn serialization_roundtrips_condition_stripped_and_partial_guard_expressions() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let inv_x = Expr::pow(x.clone(), -1).unwrap();
        let inv_x_stripped = inv_x.without_conditions();
        assert!(inv_x_stripped.domain_conditions().is_empty());
        let payload = serialize_expr(&inv_x_stripped).unwrap();
        let restored = deserialize_expr(&payload).unwrap();
        assert_eq!(restored, inv_x_stripped);
        assert!(restored.domain_conditions().is_empty());

        // Present conditions remain present.
        let guarded_payload = serialize_expr(&inv_x).unwrap();
        let guarded_restored = deserialize_expr(&guarded_payload).unwrap();
        assert_eq!(guarded_restored, inv_x);
        assert_eq!(
            guarded_restored.domain_conditions(),
            inv_x.domain_conditions()
        );

        // Nested negative powers, rational powers, log/sqrt, and partial outer-only guards.
        let nested_inv = Expr::pow(
            Expr::add([inv_x.clone(), Expr::pow(y.clone(), -2).unwrap()]),
            -1,
        )
        .unwrap();
        let sqrt_x = Expr::pow_rational(x.clone(), BigRational::new(1.into(), 2.into())).unwrap();
        let inv_sqrt_x =
            Expr::pow_rational(x.clone(), BigRational::new((-1).into(), 2.into())).unwrap();
        let log_x = Expr::apply("log", [x.clone()])
            .with_domain_condition(DomainCondition::predicate("real_positive", [x.clone()]));
        let outer_only_guard = nested_inv
            .without_conditions()
            .with_domain_condition(DomainCondition::NonZero(x.clone()));
        for expression in [
            nested_inv.clone(),
            nested_inv.without_conditions(),
            sqrt_x.clone(),
            sqrt_x.without_conditions(),
            inv_sqrt_x.clone(),
            inv_sqrt_x.without_conditions(),
            log_x.clone(),
            log_x.without_conditions(),
            outer_only_guard,
        ] {
            let serialized = serialize_expr(&expression).unwrap();
            let roundtrip = deserialize_expr(&serialized)
                .unwrap_or_else(|err| panic!("failed {err:?} for {serialized}"));
            assert_eq!(roundtrip, expression);
            assert_eq!(
                roundtrip.domain_conditions(),
                expression.domain_conditions()
            );
        }

        // Unsorted and duplicate serialized guard lists remain rejected as non-canonical.
        assert_eq!(
            deserialize_expr("symrs-expr-v1:P(S(\"x\"){},-1){NZ(S(\"y\"){}),NZ(S(\"x\"){})}"),
            Err(ExprIoError::NonCanonicalSerialization)
        );
        assert_eq!(
            deserialize_expr("symrs-expr-v1:P(S(\"x\"){},-1){NZ(S(\"x\"){}),NZ(S(\"x\"){})}"),
            Err(ExprIoError::NonCanonicalSerialization)
        );
    }
}
