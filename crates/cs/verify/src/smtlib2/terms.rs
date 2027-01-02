use std::collections::{BTreeMap, btree_map::Entry};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use symrs::{Polynomial, Symbol};

use crate::polynomial::{ExpansionError, PolynomialLimits, Work, constant_value};
use crate::smt::{Formula, RelationOp};

use super::syntax::Form;
use super::{Logic, SmtLib2Error, SmtLib2Sort};

pub(super) struct Lowerer(Work);

impl Default for Lowerer {
    fn default() -> Self {
        Self(Work::new(
            PolynomialLimits::default().with_max_degree(u64::MAX),
        ))
    }
}

impl Lowerer {
    pub(super) fn model_polynomial(
        &mut self,
        term: &Form<'_>,
        declarations: &BTreeMap<String, SmtLib2Sort>,
    ) -> Result<Polynomial, SmtLib2Error> {
        Terms {
            work: &mut self.0,
            logic: Logic::Nra,
            declarations,
            scopes: Vec::new(),
        }
        .lower(term)?
        .real(term)
    }

    pub(super) fn assertion(
        &mut self,
        term: &Form<'_>,
        logic: Logic,
        declarations: &BTreeMap<String, SmtLib2Sort>,
    ) -> Result<Formula, SmtLib2Error> {
        let mut terms = Terms {
            work: &mut self.0,
            logic,
            declarations,
            scopes: Vec::new(),
        };
        Ok(terms.lower(term)?.boolean(term)?.formula)
    }
}

struct Terms<'a, 's> {
    work: &'a mut Work,
    logic: Logic,
    declarations: &'a BTreeMap<String, SmtLib2Sort>,
    scopes: Vec<BTreeMap<&'s str, Value>>,
}

impl<'s> Terms<'_, 's> {
    fn lower(&mut self, form: &Form<'s>) -> Result<Value, SmtLib2Error> {
        symrs_core::check_cancelled()?;
        if form.as_list().is_none() {
            return self.atom(form);
        }
        let (head, args) = form.call()?;
        if head.simple() == Some("let") {
            return self.let_expression(form, args);
        }
        let op = head.symbol()?;
        let terms = args
            .iter()
            .map(|arg| self.lower(arg))
            .collect::<Result<Vec<_>, _>>()?;
        match op {
            "and" | "or" | "not" | "=>" | "xor" => {
                self.boolean_op(form, op, terms).map(Value::Bool)
            }
            "=" | "distinct" | "<" | "<=" | ">" | ">=" => {
                self.relation(form, op, terms).map(Value::Bool)
            }
            "+" | "-" | "*" | "/" | "^" => self.arithmetic(form, op, terms).map(Value::Real),
            _ => Err(head.error(format!("unsupported operator {op:?}"))),
        }
    }

    fn atom(&mut self, form: &Form<'s>) -> Result<Value, SmtLib2Error> {
        if let Some(number) = form.number() {
            self.work.charge(number.len()).at(form)?;
            if number.len() > u32::MAX as usize {
                return Err(form.error("numeric literal exceeds representable decimal precision"));
            }
            return self
                .work
                .constant(rational(number))
                .map(Value::Real)
                .at(form);
        }
        let name = form.symbol()?;
        for scope in self.scopes.iter().rev() {
            if let Some(value) = scope.get(name) {
                match value {
                    Value::Bool(boolean) => self.work.charge(boolean.cost),
                    Value::Real(polynomial) => self.work.charge(polynomial.estimated_size_bytes()),
                }
                .at(form)?;
                return Ok(value.clone());
            }
        }
        match (self.declarations.get(name), name) {
            (Some(SmtLib2Sort::Bool), _) => Ok(Value::Bool(BoolTerm::leaf(
                Formula::Prop(name.to_owned()),
                1,
            ))),
            (Some(SmtLib2Sort::Real), _) => self
                .work
                .monomial(&[Symbol::new(name)], &[1])
                .map(Value::Real)
                .at(form),
            (None, "true") => Ok(Value::Bool(BoolTerm::leaf(Formula::True, 1))),
            (None, "false") => Ok(Value::Bool(BoolTerm::leaf(Formula::False, 1))),
            (None, _) => Err(form.error(format!("undeclared symbol {name:?}"))),
        }
    }

    fn let_expression(
        &mut self,
        form: &Form<'s>,
        args: &[Form<'s>],
    ) -> Result<Value, SmtLib2Error> {
        let [bindings, body] = args else {
            return Err(form.error("let requires bindings and a body"));
        };
        let mut scope = BTreeMap::new();
        for binding in bindings.list()? {
            symrs_core::check_cancelled()?;
            let [symbol, rhs] = binding.list()? else {
                return Err(binding.error("expected a binding (name term)"));
            };
            let name = symbol.symbol()?;
            match scope.entry(name) {
                Entry::Vacant(entry) => {
                    entry.insert(self.lower(rhs)?);
                }
                Entry::Occupied(_) => {
                    return Err(symbol.error(format!("duplicate let binding {name:?}")));
                }
            }
        }
        if scope.is_empty() {
            return Err(bindings.error("let requires at least one binding"));
        }
        // Only the body sees the new names; all binding RHS terms used the outer scope.
        self.scopes.push(scope);
        let result = self.lower(body);
        self.scopes.pop();
        result
    }

    fn boolean_op(
        &mut self,
        form: &Form<'_>,
        op: &str,
        values: Vec<Value>,
    ) -> Result<BoolTerm, SmtLib2Error> {
        let mut values = values
            .into_iter()
            .map(|term| term.boolean(form))
            .collect::<Result<Vec<_>, _>>()?;
        if op == "not" {
            require_arity(form, op, values.len(), 1, Some(1))?;
            return values.pop().expect("one operand").negated(form);
        }
        require_arity(form, op, values.len(), 2, None)?;
        match op {
            "and" | "or" => BoolTerm::junction(form, values, op == "or"),
            "=>" => {
                // Right association: a => (b => c) is (not a) or (not b) or c.
                let last = values.pop().expect("at least two operands");
                let mut disjuncts = values
                    .into_iter()
                    .map(|term| term.negated(form))
                    .collect::<Result<Vec<_>, _>>()?;
                disjuncts.push(last);
                BoolTerm::junction(form, disjuncts, true)
            }
            "xor" => {
                // Parity is associative; balance the resulting formula for long argument lists.
                while values.len() > 1 {
                    let mut next = Vec::with_capacity(values.len().div_ceil(2));
                    let mut pairs = values.into_iter();
                    while let Some(left) = pairs.next() {
                        symrs_core::check_cancelled()?;
                        next.push(match pairs.next() {
                            Some(right) => left.equivalent(form, right)?.negated(form)?,
                            None => left,
                        });
                    }
                    values = next;
                }
                Ok(values.pop().expect("nonempty parity"))
            }
            _ => unreachable!("dispatched Boolean operator"),
        }
    }

    fn relation(
        &mut self,
        form: &Form<'_>,
        op: &str,
        values: Vec<Value>,
    ) -> Result<BoolTerm, SmtLib2Error> {
        require_arity(form, op, values.len(), 2, None)?;
        let distinct = op == "distinct";
        let mut constraints = Vec::new();
        if matches!(op, "=" | "distinct") && matches!(values[0], Value::Bool(_)) {
            let values = values
                .into_iter()
                .map(|term| term.boolean(form))
                .collect::<Result<Vec<_>, _>>()?;
            if distinct && values.len() > 2 {
                return Ok(BoolTerm::leaf(Formula::False, 1));
            }
            for pair in values.windows(2) {
                self.work
                    .charge(pair[0].cost.saturating_add(pair[1].cost))
                    .at(form)?;
                let pair = pair[0].clone().equivalent(form, pair[1].clone())?;
                constraints.push(if distinct { pair.negated(form)? } else { pair });
            }
        } else {
            let relation = match op {
                "=" => RelationOp::Eq,
                "distinct" => RelationOp::Ne,
                "<" => RelationOp::Lt,
                "<=" => RelationOp::Le,
                ">" => RelationOp::Gt,
                ">=" => RelationOp::Ge,
                _ => unreachable!("dispatched relation"),
            };
            let values = values
                .into_iter()
                .map(|term| term.real(form))
                .collect::<Result<Vec<_>, _>>()?;
            for (i, left) in values.iter().enumerate().take(values.len() - 1) {
                let end = if distinct { values.len() } else { i + 2 };
                for right in &values[i + 1..end] {
                    let difference = self.work.sub(left, right).at(form)?;
                    let cost = difference.estimated_size_bytes().max(1);
                    self.work.charge(cost).at(form)?;
                    constraints.push(BoolTerm::leaf(Formula::atom(difference, relation), cost));
                }
            }
        }
        BoolTerm::junction(form, constraints, false)
    }

    fn arithmetic(
        &mut self,
        form: &Form<'_>,
        op: &str,
        values: Vec<Value>,
    ) -> Result<Polynomial, SmtLib2Error> {
        let values = values
            .into_iter()
            .map(|term| term.real(form))
            .collect::<Result<Vec<_>, _>>()?;
        require_arity(
            form,
            op,
            values.len(),
            if op == "-" { 1 } else { 2 },
            (op == "^").then_some(2),
        )?;
        let mut values = values.into_iter();
        let mut acc = values.next().expect("nonempty arithmetic");
        if op == "-" && values.len() == 0 {
            return self.work.scale(&acc, -BigRational::one()).at(form);
        }
        for right in values {
            acc = match op {
                "+" => self.work.add(&acc, &right).at(form)?,
                "-" => self.work.sub(&acc, &right).at(form)?,
                "*" => {
                    self.require_linear(form, is_constant(&acc) || is_constant(&right))?;
                    self.work.mul(&acc, &right).at(form)?
                }
                "/" => {
                    let divisor = constant_value(&right)
                        .filter(|v| !v.is_zero())
                        .ok_or_else(|| form.error("division requires nonzero constant divisors"))?;
                    self.work.scale(&acc, divisor.recip()).at(form)?
                }
                "^" => {
                    let exponent = constant_value(&right)
                        .filter(|value| value.is_integer())
                        .and_then(|value| value.to_integer().to_u32())
                        .ok_or_else(|| {
                            form.error("exponent must be a nonnegative integer in range")
                        })?;
                    self.require_linear(form, exponent < 2 || is_constant(&acc))?;
                    self.work.pow(&acc, exponent).at(form)?
                }
                _ => unreachable!("dispatched arithmetic operator"),
            };
        }
        Ok(acc)
    }

    fn require_linear(&self, form: &Form<'_>, is_linear: bool) -> Result<(), SmtLib2Error> {
        if self.logic == Logic::Lra && !is_linear {
            return Err(form.error("nonlinear arithmetic is not allowed in QF_LRA"));
        }
        Ok(())
    }
}

#[derive(Clone)]
enum Value {
    Bool(BoolTerm),
    Real(Polynomial),
}

impl Value {
    fn boolean(self, form: &Form<'_>) -> Result<BoolTerm, SmtLib2Error> {
        match self {
            Self::Bool(value) => Ok(value),
            Self::Real(_) => Err(form.error("expected a Bool term, found Real")),
        }
    }

    fn real(self, form: &Form<'_>) -> Result<Polynomial, SmtLib2Error> {
        match self {
            Self::Real(value) => Ok(value),
            Self::Bool(_) => Err(form.error("expected a Real term, found Bool")),
        }
    }
}

#[derive(Clone)]
struct BoolTerm {
    formula: Formula,
    // The owning Formula tree is expanded at each let use; bound clone cost and depth.
    cost: usize,
    depth: usize,
}

impl BoolTerm {
    fn leaf(formula: Formula, cost: usize) -> Self {
        Self {
            formula,
            cost,
            depth: 0,
        }
    }

    fn negated(self, form: &Form<'_>) -> Result<Self, SmtLib2Error> {
        Self::compound(form, [self], |[value]| Formula::Not(Box::new(value)))
    }

    fn equivalent(self, form: &Form<'_>, rhs: Self) -> Result<Self, SmtLib2Error> {
        Self::compound(form, [self, rhs], |[left, right]| {
            Formula::Iff(Box::new(left), Box::new(right))
        })
    }

    fn compound<const N: usize>(
        form: &Form<'_>,
        children: [Self; N],
        build: impl FnOnce([Formula; N]) -> Formula,
    ) -> Result<Self, SmtLib2Error> {
        let (cost, depth) = Self::shape(form, &children)?;
        Ok(Self {
            formula: build(children.map(|child| child.formula)),
            cost,
            depth,
        })
    }

    fn junction(
        form: &Form<'_>,
        mut operands: Vec<Self>,
        disjunction: bool,
    ) -> Result<Self, SmtLib2Error> {
        if operands.len() == 1 {
            return Ok(operands.pop().expect("one operand"));
        }
        let (cost, depth) = Self::shape(form, &operands)?;
        let operands = operands.into_iter().map(|child| child.formula).collect();
        let formula = if disjunction {
            Formula::Or(operands)
        } else {
            Formula::And(operands)
        };
        Ok(Self {
            formula,
            cost,
            depth,
        })
    }

    fn shape(form: &Form<'_>, children: &[Self]) -> Result<(usize, usize), SmtLib2Error> {
        let depth = 1 + children.iter().map(|c| c.depth).max().unwrap_or(0);
        if depth > super::syntax::MAX_NESTING {
            return Err(form.error("expanded formula exceeds nesting limit"));
        }
        let cost = children
            .iter()
            .try_fold(1usize, |cost, child| cost.checked_add(child.cost))
            .ok_or_else(|| form.error("expanded formula size overflow"))?;
        Ok((cost, depth))
    }
}

fn require_arity(
    form: &Form<'_>,
    op: &str,
    actual: usize,
    min: usize,
    max: Option<usize>,
) -> Result<(), SmtLib2Error> {
    if actual < min || max.is_some_and(|max| actual > max) {
        let expected = if max == Some(min) {
            format!("exactly {min}")
        } else {
            format!("at least {min}")
        };
        return Err(form.error(format!("{op} requires {expected} operands, found {actual}")));
    }
    Ok(())
}

fn rational(number: &str) -> BigRational {
    fn integer(digits: &str) -> BigInt {
        BigInt::parse_bytes(digits.as_bytes(), 10).expect("lexed decimal digits")
    }
    match number.split_once('.') {
        Some((whole, fraction)) => {
            let denominator = BigInt::from(10)
                .pow(u32::try_from(fraction.len()).expect("bounded literal length"));
            BigRational::new(
                integer(whole) * &denominator + integer(fraction),
                denominator,
            )
        }
        None => BigRational::from_integer(integer(number)),
    }
}

fn is_constant(polynomial: &Polynomial) -> bool {
    constant_value(polynomial).is_some()
}

// Attach an SMT-LIB source location to bounded exact-arithmetic errors.
trait AtForm<T> {
    fn at(self, form: &Form<'_>) -> Result<T, SmtLib2Error>;
}

impl<T> AtForm<T> for Result<T, ExpansionError> {
    fn at(self, form: &Form<'_>) -> Result<T, SmtLib2Error> {
        self.map_err(|error| match error {
            ExpansionError::Cancelled(reason) => SmtLib2Error::Cancelled(reason),
            error => form.error(error.to_string()),
        })
    }
}
