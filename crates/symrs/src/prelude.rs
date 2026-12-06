//! Common imports for exact symbolic algebra and calculus.
//!
//! ```
//! use symrs::prelude::*;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let x = sym("x");
//! let f = x.pow_i64(2)? + 3 * &x;
//! assert_eq!(f.diff("x")?, 2 * &x + 3);
//! assert_eq!(f.subs([(&x, 2)])?, int(10));
//! assert_eq!(sin(&x).diff("x")?, cos(&x));
//! let program = f.compile(["x"])?;
//! assert_eq!(program.eval_point_f64(&[2.0])?, 10.0);
//!
//! // The value is zero, but it retains the restriction x ≠ 0.
//! let guarded_zero = x.div(&x)? - 1;
//! assert!(guarded_zero.is_zero());
//! assert!(!guarded_zero.domain_conditions().is_empty());
//! assert_eq!(guarded_zero.without_conditions(), int(0));
//! # Ok(())
//! # }
//! ```

pub use crate::simplify_elementary as simplify;
pub use crate::{
    CoefficientDomain, Expr, ExprExt, FactorExprError, GeneralLimitOutcome, GroebnerBasis,
    IntoSymbol, LimitDirection, LimitError, LimitTarget, LimitValue, MonomialOrder,
    NativeIntegrationFailure, Polynomial, PolynomialIdeal, RewriteRule, SeriesAtPointError, Symbol,
    SymbolicExprMatrix, TaylorSeries, abs, compile, cos, diff, exp, expand, int, ln, pi, rat,
    simplify_full, sin, sqrt, substitute, sym, tan,
};

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[test]
    fn fluent_verbs_share_the_free_function_contracts() -> Result<(), Box<dyn std::error::Error>> {
        let [x, y] = [sym("x"), sym("y")];
        let x_symbol = Symbol::new("x");
        let f = (&x + 1) * (&x - 1);
        let expanded = f.expand()?;
        assert_eq!(expanded, expand(&f)?);
        assert_eq!(expanded, x.pow_i64(2)? - 1);
        assert_eq!(expanded.diff(&x_symbol)?, diff(&expanded, &x_symbol)?);
        assert_eq!(f.simplify()?, simplify(&f)?);
        assert_eq!(f.simplify_full(), simplify_full(&f, None));

        let guarded = x.div(&x)?;
        let replacements = HashMap::from([(x.clone(), y.clone())]);
        assert_eq!(guarded.substitute(&replacements)?, y.div(&y)?);
        assert!(guarded.compile(std::slice::from_ref(&x_symbol)).is_err());

        let positional = &x + 2 * &y;
        let variables = [Symbol::new("y"), x_symbol];
        let program = positional.compile(variables.as_slice())?;
        assert_eq!(program.variables(), &variables);
        assert_eq!(
            program.eval_point_f64(&[5.0, 3.0])?.to_bits(),
            13.0_f64.to_bits()
        );
        Ok(())
    }
}
