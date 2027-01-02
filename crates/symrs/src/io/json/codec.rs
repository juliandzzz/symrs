//! Typed wire values for exact and numerical exchange formats.

use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, Signed};
use symrs_core::check_cancelled;

use super::{Json, JsonError, JsonError::Invalid, validate_number};

/// Convert between a Rust type and its JSON schema. Numbers are never quoted.
/// `None` maps to `null`; use an explicit tag if the inner type also admits `null`.
/// Non-finite floats produce invalid number tokens rejected by [`Json::stringify`].
pub trait JsonCodec: Sized {
    fn to_json_value(&self) -> Json;
    fn from_json_value(value: &Json) -> Result<Self, JsonError>;
}

impl JsonCodec for String {
    fn to_json_value(&self) -> Json {
        Json::String(self.clone())
    }

    fn from_json_value(value: &Json) -> Result<Self, JsonError> {
        value.as_str().map(str::to_owned)
    }
}

impl JsonCodec for bool {
    fn to_json_value(&self) -> Json {
        Json::Bool(*self)
    }

    fn from_json_value(value: &Json) -> Result<Self, JsonError> {
        match value {
            Json::Bool(b) => Ok(*b),
            _ => Err(Invalid("expected boolean")),
        }
    }
}

impl JsonCodec for f64 {
    fn to_json_value(&self) -> Json {
        Json::Number(self.to_string())
    }

    fn from_json_value(value: &Json) -> Result<Self, JsonError> {
        let Json::Number(text) = value else {
            return Err(Invalid("expected number"));
        };
        validate_number(text)?;
        text.parse()
            .ok()
            .filter(|x: &Self| x.is_finite())
            .ok_or(Invalid("expected finite float"))
    }
}

macro_rules! integers {
    ($($ty:ty),+) => {$(
        impl JsonCodec for $ty {
            fn to_json_value(&self) -> Json {
                Json::Number(self.to_string())
            }

            fn from_json_value(value: &Json) -> Result<Self, JsonError> {
                integer_text(value)?.parse().map_err(|_| Invalid("integer out of range"))
            }
        }
    )+};
}

integers!(i32, i64, u32, u64, usize, BigInt);

fn integer_text(value: &Json) -> Result<&str, JsonError> {
    let Json::Number(text) = value else {
        return Err(Invalid("expected integer"));
    };
    validate_number(text)?;
    if text == "-0" || text.contains(['.', 'e', 'E']) {
        return Err(Invalid("expected canonical integer"));
    }
    Ok(text)
}

impl JsonCodec for BigRational {
    fn to_json_value(&self) -> Json {
        Json::Array(vec![
            self.numer().to_json_value(),
            self.denom().to_json_value(),
        ])
    }

    fn from_json_value(value: &Json) -> Result<Self, JsonError> {
        let (num, den) = <(BigInt, BigInt)>::from_json_value(value)?;
        check_cancelled()?;
        if !den.is_positive() || !num.gcd(&den).is_one() {
            return Err(Invalid(
                "expected reduced rational with positive denominator",
            ));
        }
        Ok(Self::new_raw(num, den))
    }
}

impl<T: JsonCodec> JsonCodec for Vec<T> {
    fn to_json_value(&self) -> Json {
        Json::Array(self.iter().map(JsonCodec::to_json_value).collect())
    }

    fn from_json_value(value: &Json) -> Result<Self, JsonError> {
        value
            .as_array()?
            .iter()
            .map(|item| {
                check_cancelled()?;
                T::from_json_value(item)
            })
            .collect()
    }
}

impl<T: JsonCodec> JsonCodec for Option<T> {
    fn to_json_value(&self) -> Json {
        self.as_ref().map_or(Json::Null, JsonCodec::to_json_value)
    }

    fn from_json_value(value: &Json) -> Result<Self, JsonError> {
        match value {
            Json::Null => Ok(None),
            _ => T::from_json_value(value).map(Some),
        }
    }
}

impl<A: JsonCodec, B: JsonCodec> JsonCodec for (A, B) {
    fn to_json_value(&self) -> Json {
        Json::Array(vec![self.0.to_json_value(), self.1.to_json_value()])
    }

    fn from_json_value(value: &Json) -> Result<Self, JsonError> {
        let [a, b] = value.as_array()? else {
            return Err(Invalid("expected pair"));
        };
        Ok((A::from_json_value(a)?, B::from_json_value(b)?))
    }
}

impl<A: JsonCodec, B: JsonCodec, C: JsonCodec> JsonCodec for (A, B, C) {
    fn to_json_value(&self) -> Json {
        Json::Array(vec![
            self.0.to_json_value(),
            self.1.to_json_value(),
            self.2.to_json_value(),
        ])
    }

    fn from_json_value(value: &Json) -> Result<Self, JsonError> {
        let [a, b, c] = value.as_array()? else {
            return Err(Invalid("expected triple"));
        };
        Ok((
            A::from_json_value(a)?,
            B::from_json_value(b)?,
            C::from_json_value(c)?,
        ))
    }
}
