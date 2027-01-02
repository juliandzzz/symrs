//! Shared elementary contract of the formal and Liouvillian entry points.

use super::super::{RischOutcome, integrate_liouvillian};
use crate::math::cert::{FormalPrimitive, integrate_formal};
use crate::math::{SymbolAssumptionKind, declarations::declared_symbol};
use crate::{Expr, parse_expr};

fn check_primitives(x: &Expr, inputs: &[&str]) {
    let variable = x.as_symbol().unwrap();
    for input in inputs {
        let source = parse_expr(input)
            .unwrap_or_else(|error| panic!("{input}: {error}"))
            .with_conditions(x.domain_conditions().iter().cloned());
        let formal =
            integrate_formal(&source, variable).unwrap_or_else(|error| panic!("{input}: {error}"));
        assert!(
            formal
                .certificate()
                .verify_for(&source, variable, formal.expression()),
            "{input}"
        );

        let outcome = integrate_liouvillian(&source, variable)
            .unwrap_or_else(|error| panic!("{input}: {error}"));
        let RischOutcome::Elementary(value) = outcome else {
            panic!("expected elementary primitive for {input}, got {outcome:?}");
        };
        assert!(
            source
                .domain_conditions()
                .iter()
                .all(|guard| value.domain_conditions().contains(guard)),
            "lost guards for {input}"
        );
        // The tower can render an equivalent formula different from the formal chart.
        if &value != formal.expression() {
            let proof = FormalPrimitive::certify(&source, variable, value)
                .unwrap_or_else(|error| panic!("{input}: {error}"));
            assert!(proof.verify(), "{input}");
        }
    }
}

#[test]
fn python_integration_cases() {
    check_primitives(
        &Expr::symbol("x"),
        &[
            "(5-2*x)^-1",
            "(5-2*x)^-3",
            "x^3*(5-2*x)^2",
            "(x^3-x)^-1",
            "(x^4+5*x^2+4)^-1",
            "exp(x)",
            "x^4*exp(2*x-1)",
            "exp(2*x-1)*sin(3-x)",
            "log(x)",
            "x^2*log(x)",
            "log(5+x)",
            "sin(2*x+1)",
            "sin(2*x+1)^5",
            "sec(2*x+1)^2",
            "sinh(x)",
            "cosh(-2*x+1)",
            "tanh(-2*x+1)",
            "ArcTan(x)",
            "ArcSinh(x)",
            "ArcSin(1/4 + 1/8*x)",
        ],
    );
}

#[test]
fn elementary_benchmark_integrands() {
    // The SymPy bridge lowers odd-denominator powers to real powers on x > 0.
    let x = declared_symbol("x", [(SymbolAssumptionKind::Positive, true)]).unwrap();
    check_primitives(
        &x,
        &[
            "7/3",
            "x",
            "x^2",
            "x^7",
            "x^-1",
            "x^-3",
            "rational_power(x,1/2)",
            "rational_power(x,1/3)",
            "rational_power(x,-5/2)",
            "rational_power(x,2/5) + rational_power(x,-1/2)",
            "(5*x-2)^-1",
            "(5*x-2)^5",
            "(5*x-2)^-3",
            "rational_power(5*x-2,3/2)",
            "rational_power(5*x-2,-1/2)",
            "x^3*(5*x-2)^2",
            "(5*x-2)^3*x^-1",
            "(2*x^2+2*x+3)^-1",
            "(x^2-3*x+2)^-1",
            "(4*x^2-4*x+1)^-1",
            "(2*x^2+2*x+3)^-2",
            "(4*x^2-4*x+1)^-3",
            "rational_power(2*x^2+2*x+3,-1/2)",
            "rational_power(3*x^2+2*x+2,-1/2)",
            "rational_power(4-x^2,-1/2)",
            "rational_power(2*x^2+2*x+3,1/2)",
            "(-x+4)*(2*x^2+2*x+3)^-1",
            "(-2*x^2+3*x+4)*(2*x^2+2*x+3)^-2",
            "x^2*(x^3+4)^-1",
            "x^3*rational_power(x^4+1,-1/2)",
            "exp(x)",
            "exp(3*x-1)",
            "x*exp(x)",
            "x^4*exp(-x+2)",
            "exp(-x+2)*sin(3*x-1)",
            "exp(-x+2)*cos(3*x-1)",
            "log(x)",
            "log(5*x+1)",
            "x^2*log(x)",
            "log(5*x+1)^2",
            "log(x)*x^-1",
            "x^-1*log(x)^-1",
            "sin(x+2)",
            "cos(x+2)",
            "tan(x+2)",
            "cot(x+2)",
            "tan(x+2)*sec(x+2)",
            "sin(x+2)^5",
            "cos(x+2)^6",
            "tan(x+2)^5",
            "cot(x+2)^3",
            "sin(x+2)^-2",
            "cos(x+2)^-2",
            "sin(x+2)^3*cos(x+2)^2",
            "tan(x+2)^2*sec(x+2)^2",
            "cot(x+2)*csc(x+2)",
            "sinh(x)",
            "cosh(3*x-1)",
            "tanh(x)",
            "cosh(x)^-2",
            "cosh(3*x-1)^-2",
            "ArcSinh(x)",
            "ArcTan(2*x+1)",
            "ArcSin(1/2*x)",
        ],
    );
}
