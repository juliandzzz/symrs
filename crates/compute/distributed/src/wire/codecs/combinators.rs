use std::collections::BTreeMap;

use super::value::{
    Decoder, Depth, Encoder, Kind, SchemaVisitor, ValueResult, WireCodec, visit_schema,
};
use crate::wire::WireError;

impl<T: WireCodec> super::value::Sealed for Vec<T> {}

impl<T: WireCodec> WireCodec for Vec<T> {
    const KIND: Kind = Kind::Vec;
    const MIN_BYTES: usize = 4;

    fn schema_children(visit: &mut SchemaVisitor<'_>, depth: Depth) -> ValueResult<()> {
        visit_schema::<T>(visit, depth.child()?)
    }

    fn write(&self, out: &mut Encoder, depth: Depth) -> ValueResult<()> {
        out.list(self, |out, value| value.write(out, depth.child()?))
    }

    fn read(input: &mut Decoder<'_>, depth: Depth) -> ValueResult<Self> {
        input.list(T::MIN_BYTES, |input| T::read(input, depth.child()?))
    }
}

impl<T: WireCodec> super::value::Sealed for Option<T> {}

impl<T: WireCodec> WireCodec for Option<T> {
    const KIND: Kind = Kind::Option;
    const MIN_BYTES: usize = 1;

    fn schema_children(visit: &mut SchemaVisitor<'_>, depth: Depth) -> ValueResult<()> {
        visit_schema::<T>(visit, depth.child()?)
    }

    fn write(&self, out: &mut Encoder, depth: Depth) -> ValueResult<()> {
        out.wire.put_u8(u8::from(self.is_some()))?;
        if let Some(value) = self {
            value.write(out, depth.child()?)?;
        }
        Ok(())
    }

    fn read(input: &mut Decoder<'_>, depth: Depth) -> ValueResult<Self> {
        match input.wire.get_u8()? {
            0 => Ok(None),
            1 => Ok(Some(T::read(input, depth.child()?)?)),
            _ => Err(WireError::InvalidValue("unknown option tag")),
        }
    }
}

impl<A: WireCodec, B: WireCodec> super::value::Sealed for (A, B) {}

impl<A: WireCodec, B: WireCodec> WireCodec for (A, B) {
    const KIND: Kind = Kind::Pair;
    const MIN_BYTES: usize = A::MIN_BYTES.saturating_add(B::MIN_BYTES);

    fn schema_children(visit: &mut SchemaVisitor<'_>, depth: Depth) -> ValueResult<()> {
        let child = depth.child()?;
        visit_schema::<A>(visit, child)?;
        visit_schema::<B>(visit, child)
    }

    fn write(&self, out: &mut Encoder, depth: Depth) -> ValueResult<()> {
        let child = depth.child()?;
        self.0.write(out, child)?;
        self.1.write(out, child)
    }

    fn read(input: &mut Decoder<'_>, depth: Depth) -> ValueResult<Self> {
        let child = depth.child()?;
        Ok((A::read(input, child)?, B::read(input, child)?))
    }
}

impl<T: WireCodec, E: WireCodec> super::value::Sealed for Result<T, E> {}

impl<T: WireCodec, E: WireCodec> WireCodec for Result<T, E> {
    const KIND: Kind = Kind::Result;
    const MIN_BYTES: usize = 1;

    fn schema_children(visit: &mut SchemaVisitor<'_>, depth: Depth) -> ValueResult<()> {
        let child = depth.child()?;
        visit_schema::<T>(visit, child)?;
        visit_schema::<E>(visit, child)
    }

    fn write(&self, out: &mut Encoder, depth: Depth) -> ValueResult<()> {
        let child = depth.child()?;
        match self {
            Ok(value) => {
                out.wire.put_u8(0)?;
                value.write(out, child)
            }
            Err(error) => {
                out.wire.put_u8(1)?;
                error.write(out, child)
            }
        }
    }

    fn read(input: &mut Decoder<'_>, depth: Depth) -> ValueResult<Self> {
        let child = depth.child()?;
        match input.wire.get_u8()? {
            0 => Ok(Ok(T::read(input, child)?)),
            1 => Ok(Err(E::read(input, child)?)),
            _ => Err(WireError::InvalidValue("unknown result tag")),
        }
    }
}

impl<K: Ord + WireCodec, V: WireCodec> super::value::Sealed for BTreeMap<K, V> {}

impl<K: Ord + WireCodec, V: WireCodec> WireCodec for BTreeMap<K, V> {
    const KIND: Kind = Kind::Map;
    const MIN_BYTES: usize = 4;

    fn schema_children(visit: &mut SchemaVisitor<'_>, depth: Depth) -> ValueResult<()> {
        let child = depth.child()?;
        visit_schema::<K>(visit, child)?;
        visit_schema::<V>(visit, child)
    }

    fn write(&self, out: &mut Encoder, depth: Depth) -> ValueResult<()> {
        out.count(self.len())?;
        let child = depth.child()?;
        for (key, value) in self {
            key.write(out, child)?;
            value.write(out, child)?;
        }
        Ok(())
    }

    fn read(input: &mut Decoder<'_>, depth: Depth) -> ValueResult<Self> {
        let count = input.count(K::MIN_BYTES.saturating_add(V::MIN_BYTES))?;
        let mut map = BTreeMap::new();
        let child = depth.child()?;
        for _ in 0..count {
            let key = K::read(input, child)?;
            if map
                .last_key_value()
                .is_some_and(|(previous, _)| previous >= &key)
            {
                return Err(WireError::InvalidValue("map keys are not strictly ordered"));
            }
            map.insert(key, V::read(input, child)?);
        }
        Ok(map)
    }
}
