//! Symbolic record grammar. Value operands precede guards; function and predicate
//! names precede their operands. Polynomial variables precede sparse terms.

use num_bigint::{BigInt, Sign};
use num_rational::BigRational;
use num_traits::{One, Zero};
use std::collections::{BTreeMap, HashMap};
use symrs_algebra::{Polynomial, polynomial::Monomial};
use symrs_core::{
    DomainCondition, Expr, ExprStructure, ExprView, FunctionSymbol, Symbol, check_cancelled,
};

use super::frame::{blob, get, put, put_blob};
use super::graph::{
    ADD, Dictionary, FUNCTION, MUL, NONZERO, Node, POLYNOMIAL, POW, PREDICATE, RATIONAL,
    RATIONAL_POW, SYMBOL, TERM, Value,
};
use super::{
    Result,
    StreamError::{Capacity, Invalid},
};

impl Dictionary {
    pub fn expression(&mut self, root: &Expr) -> Result<usize> {
        enum Visit<'a> {
            Expr(&'a Expr),
            Guard(&'a DomainCondition),
            Finish {
                tag: u8,
                start: usize,
                data: Vec<u8>,
                identity: Option<usize>,
            },
        }

        let mut ids = HashMap::new();
        let mut outputs = Vec::new();
        let mut pending = vec![Visit::Expr(root)];
        while let Some(task) = pending.pop() {
            check_cancelled()?;
            match task {
                Visit::Expr(expr) => {
                    let identity = expr.value_node_id();
                    if let Some(&known) = ids.get(&identity) {
                        outputs.push(known);
                        continue;
                    }
                    let start = outputs.len();
                    let mut data = Vec::new();
                    let tag = match expr.view() {
                        ExprView::Rational(r) => {
                            write_ratio(&mut data, r)?;
                            RATIONAL
                        }
                        ExprView::Symbol(s) => {
                            outputs.push(self.name(s.name())?);
                            SYMBOL
                        }
                        ExprView::Add(_) => ADD,
                        ExprView::Mul(_) => MUL,
                        ExprView::Pow { exponent, .. } => {
                            data = exponent.to_signed_bytes_le();
                            POW
                        }
                        ExprView::RationalPow { exponent, .. } => {
                            write_ratio(&mut data, exponent)?;
                            RATIONAL_POW
                        }
                        ExprView::Function { function, .. } => {
                            outputs.push(self.name(function.name())?);
                            FUNCTION
                        }
                    };
                    pending.push(Visit::Finish {
                        tag,
                        start,
                        data,
                        identity: Some(identity),
                    });
                    pending.extend(expr.domain_conditions().iter().rev().map(Visit::Guard));
                    pending.extend(expr.children().iter().rev().map(Visit::Expr));
                }
                Visit::Guard(guard) => {
                    let start = outputs.len();
                    let (tag, args) = match guard {
                        DomainCondition::NonZero(x) => (NONZERO, std::slice::from_ref(x)),
                        DomainCondition::Predicate { name, args } => {
                            outputs.push(self.name(name)?);
                            (PREDICATE, args.as_ref())
                        }
                    };
                    pending.push(Visit::Finish {
                        tag,
                        start,
                        data: Vec::new(),
                        identity: None,
                    });
                    pending.extend(args.iter().rev().map(Visit::Expr));
                }
                Visit::Finish {
                    tag,
                    start,
                    data,
                    identity,
                } => {
                    let children = outputs.split_off(start);
                    let id = self.intern(Node {
                        tag,
                        children,
                        data,
                    })?;
                    if let Some(key) = identity {
                        ids.insert(key, id);
                    }
                    outputs.push(id);
                }
            }
        }
        Ok(outputs[0])
    }

    pub fn polynomial(&mut self, value: &Polynomial) -> Result<usize> {
        let vars = value.variables();
        check_variables(vars)?;
        let mut children = Vec::new();
        for var in vars {
            children.push(self.name(var.name())?);
        }
        for (powers, coefficient) in value.terms() {
            if powers.len() != vars.len() || coefficient.is_zero() {
                return Err(Invalid("invalid polynomial term"));
            }
            let mut data = Vec::new();
            write_ratio(&mut data, coefficient)?;
            for &power in powers {
                check_cancelled()?;
                put(&mut data, power as usize);
            }
            children.push(self.intern(Node {
                tag: TERM,
                children: Vec::new(),
                data,
            })?);
        }
        self.intern(Node {
            tag: POLYNOMIAL,
            children,
            data: Vec::new(),
        })
    }
}

impl Value {
    pub fn polynomial(&self) -> Result<Polynomial> {
        match self {
            Self::Polynomial(poly) => Ok(poly.clone()),
            _ => Err(Invalid("expected polynomial")),
        }
    }

    pub fn read_expression(node: &Node, values: &[Self]) -> Result<Self> {
        let split = node
            .children
            .iter()
            .position(|&id| matches!(values[id], Self::Guard(_)))
            .unwrap_or(node.children.len());
        let (args, guards) = node.children.split_at(split);
        let structure = match (node.tag, args) {
            (RATIONAL, []) => ExprStructure::Rational(ratio(&node.data)?),
            (SYMBOL, [id]) => ExprStructure::Symbol(values[*id].name()?.clone()),
            (ADD, ids) => ExprStructure::Add(Self::expressions(ids, values)?),
            (MUL, ids) => ExprStructure::Mul(Self::expressions(ids, values)?),
            (POW, [id]) => ExprStructure::Pow {
                base: values[*id].expr()?,
                exponent: integer(&node.data)?,
            },
            (RATIONAL_POW, [id]) => ExprStructure::RationalPow {
                base: values[*id].expr()?,
                exponent: ratio(&node.data)?,
            },
            (FUNCTION, [head, ids @ ..]) => ExprStructure::Function {
                function: FunctionSymbol::new(values[*head].name()?.name()),
                args: Self::expressions(ids, values)?,
            },
            _ => return Err(Invalid("invalid expression operands")),
        };
        let mut conditions = Vec::new();
        for &id in guards {
            let Self::Guard(g) = &values[id] else {
                return Err(Invalid("expected guard"));
            };
            conditions.push(g.clone());
        }
        let expr = Expr::from_structure(structure, conditions)
            .map_err(|_| Invalid("noncanonical expression"))?;
        let actual = expr.domain_conditions();
        if guards.len() != actual.len()
            || guards
                .iter()
                .zip(actual)
                .any(|(&id, condition)| !matches!(&values[id], Self::Guard(g) if g == condition))
        {
            return Err(Invalid("noncanonical domain conditions"));
        }
        Ok(Self::Expr(expr))
    }

    pub fn read_guard(node: &Node, values: &[Self]) -> Result<Self> {
        let guard = match (node.tag, node.children.as_slice()) {
            (NONZERO, [id]) => DomainCondition::NonZero(values[*id].expr()?),
            (PREDICATE, [head, ids @ ..]) => DomainCondition::predicate(
                values[*head].name()?.name(),
                Self::expressions(ids, values)?,
            ),
            _ => return Err(Invalid("invalid domain condition")),
        };
        Ok(Self::Guard(guard))
    }

    pub fn read_term(mut bytes: &[u8]) -> Result<Self> {
        let coefficient = read_ratio(&mut bytes)?;
        if coefficient.is_zero() {
            return Err(Invalid("zero polynomial coefficient"));
        }
        let mut powers = Vec::new();
        while !bytes.is_empty() {
            check_cancelled()?;
            powers.push(u32::try_from(get(&mut bytes)?).map_err(|_| Capacity)?);
        }
        Ok(Self::Term(Monomial(powers.into_boxed_slice()), coefficient))
    }

    pub fn read_polynomial(node: &Node, values: &[Self]) -> Result<Self> {
        let mut variables = Vec::new();
        let mut terms = BTreeMap::new();
        for &id in &node.children {
            check_cancelled()?;
            match &values[id] {
                Self::Name(s) if terms.is_empty() => variables.push(s.clone()),
                Self::Term(m, c) if m.0.len() == variables.len() => {
                    if terms.last_key_value().is_some_and(|(prev, _)| prev >= m) {
                        return Err(Invalid("unordered polynomial terms"));
                    }
                    terms.insert(m.clone(), c.clone());
                }
                _ => return Err(Invalid("invalid polynomial child")),
            }
        }
        check_variables(&variables)?;
        Ok(Self::Polynomial(Polynomial { variables, terms }))
    }

    fn expressions(ids: &[usize], values: &[Self]) -> Result<Vec<Expr>> {
        u32::try_from(ids.len()).map_err(|_| Capacity)?;
        ids.iter()
            .map(|&id| {
                check_cancelled()?;
                values[id].expr()
            })
            .collect()
    }
}

fn check_variables(vars: &[Symbol]) -> Result<()> {
    if vars.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(Invalid("unordered polynomial variables"));
    }
    Ok(())
}

fn write_ratio(out: &mut Vec<u8>, r: &BigRational) -> Result<()> {
    check_ratio(r)?;
    put_blob(out, &r.numer().to_signed_bytes_le())?;
    put_blob(out, &r.denom().to_signed_bytes_le())
}

fn ratio(mut bytes: &[u8]) -> Result<BigRational> {
    let value = read_ratio(&mut bytes)?;
    if !bytes.is_empty() {
        return Err(Invalid("trailing rational data"));
    }
    Ok(value)
}

fn read_ratio(bytes: &mut &[u8]) -> Result<BigRational> {
    let value = BigRational::new_raw(integer(blob(bytes)?)?, integer(blob(bytes)?)?);
    check_ratio(&value)?;
    Ok(value)
}

fn check_ratio(r: &BigRational) -> Result<()> {
    let d = r.denom();
    if d.sign() != Sign::Plus || (!d.is_one() && r.reduced().denom() != d) {
        return Err(Invalid("noncanonical rational"));
    }
    Ok(())
}

fn integer(bytes: &[u8]) -> Result<BigInt> {
    let value = BigInt::from_signed_bytes_le(bytes);
    if value.to_signed_bytes_le() != bytes {
        return Err(Invalid("noncanonical integer"));
    }
    Ok(value)
}
