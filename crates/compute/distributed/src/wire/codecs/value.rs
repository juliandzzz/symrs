use super::{MAX_VALUE_DEPTH, MAX_VALUE_ITEMS};
use crate::wire::{Codec, WireError, WireReader, WireWriter};

mod sealed {
    pub trait Sealed {}
}

pub(super) use sealed::Sealed;

/// A built-in scalar or recursively composed value with a canonical `SYMR` frame.
///
/// This trait is sealed; custom formats can instead supply a [`Codec::new`].
pub trait WireCodec: sealed::Sealed + Sized {
    /// Codec for this type, including its complete nested schema.
    const CODEC: Codec<Self> = Codec::new(encode::<Self>, decode::<Self>);

    #[doc(hidden)]
    const KIND: Kind;
    #[doc(hidden)]
    const MIN_BYTES: usize;

    #[doc(hidden)]
    fn schema_children(_visit: &mut SchemaVisitor<'_>, _depth: Depth) -> ValueResult<()> {
        Ok(())
    }

    #[doc(hidden)]
    fn write(&self, out: &mut Encoder, depth: Depth) -> ValueResult<()>;
    #[doc(hidden)]
    fn read(input: &mut Decoder<'_>, depth: Depth) -> ValueResult<Self>;
}

#[derive(Clone, Copy)]
pub enum Kind {
    BigInt = 0,
    Rational = 1,
    Symbol = 2,
    Expr = 3,
    Polynomial = 4,
    UniPolynomial = 5,
    Vec = 6,
    Option = 7,
    Pair = 8,
    Result = 9,
    Float = 10,
    String = 11,
    Unsigned64 = 12,
    Map = 13,
}

pub type ValueResult<T> = Result<T, WireError>;
pub type SchemaVisitor<'a> = dyn FnMut(u8) -> ValueResult<()> + 'a;

pub fn visit_schema<T: WireCodec>(visit: &mut SchemaVisitor<'_>, depth: Depth) -> ValueResult<()> {
    visit(T::KIND as u8)?;
    T::schema_children(visit, depth)
}

#[derive(Clone, Copy)]
pub struct Depth(usize);

impl Depth {
    const ROOT: Self = Self(0);

    pub fn child(self) -> ValueResult<Self> {
        if self.0 == MAX_VALUE_DEPTH {
            Err(WireError::ValueDepth)
        } else {
            Ok(Self(self.0 + 1))
        }
    }
}

pub struct Encoder {
    pub(super) wire: WireWriter,
    items: ItemBudget,
}

impl Encoder {
    pub fn count(&mut self, len: usize) -> ValueResult<()> {
        self.items.consume(len)?;
        self.wire
            .put_u32(u32::try_from(len).map_err(|_| WireError::ValueItems)?)
    }

    pub fn list<T>(
        &mut self,
        values: &[T],
        mut write: impl FnMut(&mut Self, &T) -> ValueResult<()>,
    ) -> ValueResult<()> {
        self.count(values.len())?;
        for value in values {
            write(self, value)?;
        }
        Ok(())
    }

    pub fn expression_node(&mut self) -> ValueResult<()> {
        self.items.consume(1)
    }
}

pub struct Decoder<'a> {
    pub(super) wire: WireReader<'a>,
    items: ItemBudget,
}

impl Decoder<'_> {
    pub fn count(&mut self, min_bytes: usize) -> ValueResult<usize> {
        let len = self.wire.get_u32()? as usize;
        self.items.consume(len)?;
        if len.saturating_mul(min_bytes) > self.wire.remaining.len() {
            return Err(WireError::Truncated);
        }
        Ok(len)
    }

    pub fn list<T>(
        &mut self,
        min_bytes: usize,
        mut read: impl FnMut(&mut Self) -> ValueResult<T>,
    ) -> ValueResult<Vec<T>> {
        let len = self.count(min_bytes)?;
        let mut values = Vec::new();
        for _ in 0..len {
            values.push(read(self)?);
        }
        Ok(values)
    }

    pub fn expression_node(&mut self) -> ValueResult<()> {
        self.items.consume(1)
    }
}

fn encode<T: WireCodec>(value: &T) -> crate::Result<Vec<u8>> {
    let mut out = Encoder {
        wire: WireWriter::new(frame_kind::<T>()),
        items: ItemBudget::new(),
    };
    T::schema_children(&mut |kind| out.wire.put_u8(kind), Depth::ROOT)?;
    value.write(&mut out, Depth::ROOT)?;
    Ok(out.wire.finish())
}

fn decode<T: WireCodec>(data: &[u8]) -> crate::Result<T> {
    let mut input = Decoder {
        wire: WireReader::new(frame_kind::<T>(), data)?,
        items: ItemBudget::new(),
    };
    T::schema_children(
        &mut |expected| {
            let actual = input.wire.get_u8()?;
            if actual != expected {
                return Err(WireError::ValueType { expected, actual });
            }
            Ok(())
        },
        Depth::ROOT,
    )?;
    let value = T::read(&mut input, Depth::ROOT)?;
    input.wire.finish()?;
    Ok(value)
}

fn frame_kind<T: WireCodec>() -> u16 {
    0x600 + T::KIND as u16
}

struct ItemBudget(usize);

impl ItemBudget {
    fn new() -> Self {
        Self(MAX_VALUE_ITEMS)
    }

    fn consume(&mut self, len: usize) -> ValueResult<()> {
        self.0 = self.0.checked_sub(len).ok_or(WireError::ValueItems)?;
        Ok(())
    }
}
