//! Parse solver candidates with the same S-expression and exact arithmetic grammar as queries.

use std::collections::{BTreeMap, HashSet};

use symrs::Symbol;
use symrs::math::{RealAlgebraic, RealAlgebraicLimits, real_roots_with_limits};

use crate::polynomial::constant_value;
use crate::smt::Model;

use super::syntax::{Form, Reader};
use super::terms::Lowerer;
use super::{SmtLib2Error, SmtLib2Sort};

pub(crate) fn parse_model(
    input: &str,
    integers: bool,
    limits: RealAlgebraicLimits,
) -> Result<Model, SmtLib2Error> {
    let mut reader = Reader::model(input);
    let form = reader
        .next()?
        .ok_or_else(|| SmtLib2Error::input(0, "missing model"))?;
    if let Some(extra) = reader.next()? {
        return Err(extra.error("unexpected output after model"));
    }
    let mut entries = form.list()?;
    if entries.first().and_then(Form::simple) == Some("model") {
        entries = &entries[1..];
    }
    let mut lowerer = Lowerer::default();
    let mut seen = HashSet::new();
    let mut reals = Vec::new();
    let mut props = BTreeMap::new();
    for entry in entries {
        symrs_core::check_cancelled()?;
        let [head, id, args, sort, value] = entry.list()? else {
            return Err(entry.error("expected a constant definition"));
        };
        if head.simple() != Some("define-fun") || !args.list()?.is_empty() {
            return Err(entry.error("only zero-argument define-fun is supported"));
        }
        let name = id.symbol()?;
        if !seen.insert(name) {
            return Err(id.error(format!("duplicate assignment for {name:?}")));
        }
        match (sort.simple(), integers) {
            (Some("Bool"), _) => {
                let boolean = match value.simple() {
                    Some("true") => true,
                    Some("false") => false,
                    _ => return Err(value.error("expected a Boolean value")),
                };
                props.insert(name.to_owned(), boolean);
            }
            (Some("Real"), false) | (Some("Int"), true) => {
                let number = coordinate(&mut lowerer, value, integers, limits)?;
                reals.push((Symbol::new(name), number));
            }
            _ => return Err(sort.error("unexpected model sort for this logic")),
        }
    }
    Ok(Model::from_assignments(reals, props))
}

fn coordinate(
    lowerer: &mut Lowerer,
    value: &Form<'_>,
    integers: bool,
    limits: RealAlgebraicLimits,
) -> Result<RealAlgebraic, SmtLib2Error> {
    if !integers && let Some(parts) = value.as_list() {
        match parts {
            [head, polynomial, index] if head.simple() == Some("root-obj") => {
                // Z3 numbers distinct real roots from one in increasing order.
                let offset = index
                    .number()
                    .and_then(|n| n.parse::<usize>().ok())
                    .and_then(|n| n.checked_sub(1))
                    .ok_or_else(|| index.error("invalid root index"))?;
                let x = BTreeMap::from([("x".to_owned(), SmtLib2Sort::Real)]);
                let p = lowerer.model_polynomial(polynomial, &x)?;
                let roots = real_roots_with_limits(&p, limits)
                    .map_err(|e| polynomial.error(e.to_string()))?;
                return roots
                    .into_iter()
                    .nth(offset)
                    .ok_or_else(|| index.error("root index out of range"));
            }
            [head, arg] if head.simple() == Some("-") => {
                return coordinate(lowerer, arg, false, limits)?
                    .negate_with_limits(limits)
                    .map_err(|e| value.error(e.to_string()));
            }
            _ => {}
        }
    }
    let p = lowerer.model_polynomial(value, &BTreeMap::new())?;
    let q = constant_value(&p).ok_or_else(|| value.error("expected a constant"))?;
    if integers && !q.is_integer() {
        return Err(value.error("nonintegral Int assignment"));
    }
    RealAlgebraic::from_rational_with_limits(q.into_owned(), limits)
        .map_err(|e| value.error(e.to_string()))
}
