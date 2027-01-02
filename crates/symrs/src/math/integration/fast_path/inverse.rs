//! Integration by parts in the inner coordinate; `chain` proves the Jacobian.

use num_rational::BigRational;

use crate::math::{REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE, real_arcsinh};
use crate::{DomainCondition, Expr, ln};

pub(super) fn primitive(name: &str, u: Expr) -> Option<Expr> {
    let square = || u.pow_i64(2).ok();
    let root = |base| Expr::pow_rational(base, BigRational::new(1.into(), 2.into())).ok();
    Some(match name {
        "ArcSin" | "ArcCos" => {
            let complement = root(1 - square()?)?;
            let angle = Expr::apply(name, [u.clone()]).with_domain_condition(
                DomainCondition::predicate(REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE, [u.clone()]),
            );
            u * angle
                + if name == "ArcSin" {
                    complement
                } else {
                    -complement
                }
        }
        "ArcSinh" => {
            let radius = root(1 + square()?)?;
            real_arcsinh(u.clone()) * u - radius
        }
        "ArcTan" => {
            let correction = Expr::rational(1, 2).ok()? * ln(1 + square()?);
            Expr::arctan(u.clone()) * u - correction
        }
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Symbol;
    use crate::math::cert::{FormalPrimitive, integrate_fast};

    #[test]
    fn inverse_pullbacks_differentiate_on_the_open_chart() {
        let variable = Symbol::new("x");
        let x = Expr::from(&variable);
        let u = x.pow_i64(2).unwrap() + 1;
        let u = u * Expr::rational(1, 3).unwrap();
        for name in ["ArcSin", "ArcCos", "ArcSinh", "ArcTan"] {
            let source = &x * Expr::apply(name, [u.clone()]);
            let result = integrate_fast(&source, &variable).unwrap();
            if matches!(name, "ArcSin" | "ArcCos") {
                assert!(
                    result
                        .validity_conditions()
                        .contains(&DomainCondition::predicate(
                            REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE,
                            [u.clone()],
                        ))
                );
            }
            let proof = FormalPrimitive::certify(&source, &variable, result.into_expression())
                .unwrap_or_else(|error| panic!("{source}: {error}"));
            assert!(proof.verify(), "{source}");
        }
    }
}
