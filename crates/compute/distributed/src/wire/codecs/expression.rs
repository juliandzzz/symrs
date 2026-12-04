use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_core::{DomainCondition, Expr, ExprStructure, ExprView, FunctionSymbol, Symbol};

use super::scalar::read_text;
use super::value::{Decoder, Depth, Encoder, Kind, ValueResult, WireCodec};
use crate::wire::WireError;

impl super::value::Sealed for Expr {}

impl WireCodec for Expr {
    const KIND: Kind = Kind::Expr;
    const MIN_BYTES: usize = 1 + Symbol::MIN_BYTES + 4;

    fn write(&self, out: &mut Encoder, depth: Depth) -> ValueResult<()> {
        out.expression_node()?;
        write_structure(self.view(), out, depth)?;
        out.list(self.domain_conditions(), |out, condition| {
            write_condition(condition, out, depth)
        })
    }

    fn read(input: &mut Decoder<'_>, depth: Depth) -> ValueResult<Self> {
        input.expression_node()?;
        let structure = read_structure(input, depth)?;
        let conditions = input.list(1 + 4 + 4, |input| read_condition(input, depth))?;
        if conditions.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(WireError::InvalidValue(
                "expression conditions are not strictly ordered",
            ));
        }
        let count = conditions.len();
        let value = Self::from_structure(structure, conditions)
            .map_err(|_| WireError::InvalidValue("noncanonical expression node"))?;
        if value.domain_conditions().len() != count {
            return Err(WireError::InvalidValue(
                "expression conditions omit a dependency",
            ));
        }
        Ok(value)
    }
}

#[repr(u8)]
enum ExprTag {
    Rational = 0,
    Symbol = 1,
    Add = 2,
    Mul = 3,
    Pow = 4,
    RationalPow = 5,
    Function = 6,
}

fn write_structure(view: ExprView<'_>, out: &mut Encoder, depth: Depth) -> ValueResult<()> {
    match view {
        ExprView::Rational(rational) => {
            out.wire.put_u8(ExprTag::Rational as u8)?;
            rational.write(out, depth)
        }
        ExprView::Symbol(symbol) => {
            out.wire.put_u8(ExprTag::Symbol as u8)?;
            symbol.write(out, depth)
        }
        ExprView::Add(terms) => {
            out.wire.put_u8(ExprTag::Add as u8)?;
            write_expressions(terms, out, depth)
        }
        ExprView::Mul(factors) => {
            out.wire.put_u8(ExprTag::Mul as u8)?;
            write_expressions(factors, out, depth)
        }
        ExprView::Pow { base, exponent } => {
            out.wire.put_u8(ExprTag::Pow as u8)?;
            base.write(out, depth.child()?)?;
            exponent.write(out, depth)
        }
        ExprView::RationalPow { base, exponent } => {
            out.wire.put_u8(ExprTag::RationalPow as u8)?;
            base.write(out, depth.child()?)?;
            exponent.write(out, depth)
        }
        ExprView::Function { function, args } => {
            out.wire.put_u8(ExprTag::Function as u8)?;
            out.wire.put_bytes(function.name().as_bytes())?;
            write_expressions(args, out, depth)
        }
    }
}

fn read_structure(input: &mut Decoder<'_>, depth: Depth) -> ValueResult<ExprStructure> {
    let structure = match input.wire.get_u8()? {
        n if n == ExprTag::Rational as u8 => {
            ExprStructure::Rational(BigRational::read(input, depth)?)
        }
        n if n == ExprTag::Symbol as u8 => ExprStructure::Symbol(Symbol::read(input, depth)?),
        n if n == ExprTag::Add as u8 => ExprStructure::Add(read_expressions(input, depth)?),
        n if n == ExprTag::Mul as u8 => ExprStructure::Mul(read_expressions(input, depth)?),
        n if n == ExprTag::Pow as u8 => ExprStructure::Pow {
            base: Expr::read(input, depth.child()?)?,
            exponent: BigInt::read(input, depth)?,
        },
        n if n == ExprTag::RationalPow as u8 => ExprStructure::RationalPow {
            base: Expr::read(input, depth.child()?)?,
            exponent: BigRational::read(input, depth)?,
        },
        n if n == ExprTag::Function as u8 => ExprStructure::Function {
            function: FunctionSymbol::new(read_text(input)?),
            args: read_expressions(input, depth)?,
        },
        _ => return Err(WireError::InvalidValue("unknown expression node tag")),
    };
    Ok(structure)
}

fn write_condition(
    condition: &DomainCondition,
    out: &mut Encoder,
    depth: Depth,
) -> ValueResult<()> {
    match condition {
        DomainCondition::NonZero(expr) => {
            out.wire.put_u8(0)?;
            expr.write(out, depth.child()?)
        }
        DomainCondition::Predicate { name, args } => {
            out.wire.put_u8(1)?;
            out.wire.put_bytes(name.as_bytes())?;
            write_expressions(args, out, depth)
        }
    }
}

fn read_condition(input: &mut Decoder<'_>, depth: Depth) -> ValueResult<DomainCondition> {
    match input.wire.get_u8()? {
        0 => Ok(DomainCondition::NonZero(Expr::read(input, depth.child()?)?)),
        1 => {
            let name = read_text(input)?;
            let args = read_expressions(input, depth)?;
            Ok(DomainCondition::predicate(name, args))
        }
        _ => Err(WireError::InvalidValue("unknown domain-condition tag")),
    }
}

fn write_expressions(values: &[Expr], out: &mut Encoder, depth: Depth) -> ValueResult<()> {
    out.list(values, |out, value| value.write(out, depth.child()?))
}

fn read_expressions(input: &mut Decoder<'_>, depth: Depth) -> ValueResult<Vec<Expr>> {
    input.list(Expr::MIN_BYTES, |input| Expr::read(input, depth.child()?))
}
