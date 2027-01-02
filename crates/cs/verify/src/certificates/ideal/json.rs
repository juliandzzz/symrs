//! Closed JSON schemas for the five cofactor obligations.

use symrs::io::json::{Json, JsonCodec, JsonError, JsonError::Invalid};

use super::{IdealWitness, Order, SparsePolynomial};

impl Order {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Lex => "lex",
            Self::Grevlex => "grevlex",
        }
    }
}

impl JsonCodec for IdealWitness {
    fn to_json_value(&self) -> Json {
        match self {
            Self::Membership {
                generators,
                target,
                cofactors,
                row,
            } => Json::object([
                ("kind", Json::String("membership".into())),
                ("generators", generators.to_json_value()),
                ("target", target.to_json_value()),
                ("cofactors", cofactors.to_json_value()),
                ("row", row.to_json_value()),
            ]),
            Self::Radical {
                generators,
                target,
                power,
                cofactors,
                row,
            } => Json::object([
                ("kind", Json::String("radical".into())),
                ("generators", generators.to_json_value()),
                ("target", target.to_json_value()),
                ("power", power.to_json_value()),
                ("cofactors", cofactors.to_json_value()),
                ("row", row.to_json_value()),
            ]),
            Self::Nullstellensatz {
                generators,
                cofactors,
                row,
            } => Json::object([
                ("kind", Json::String("nullstellensatz".into())),
                ("generators", generators.to_json_value()),
                ("cofactors", cofactors.to_json_value()),
                ("row", row.to_json_value()),
            ]),
            Self::Equality {
                left,
                right,
                cofactors,
                left_in_right,
                right_in_left,
            } => Json::object([
                ("kind", Json::String("equality".into())),
                ("left", left.to_json_value()),
                ("right", right.to_json_value()),
                ("cofactors", cofactors.to_json_value()),
                ("left_in_right", left_in_right.to_json_value()),
                ("right_in_left", right_in_left.to_json_value()),
            ]),
            Self::Groebner {
                basis,
                order,
                cofactors,
                pairs,
            } => Json::object([
                ("kind", Json::String("groebner".into())),
                ("basis", basis.to_json_value()),
                ("order", Json::String(order.name().into())),
                ("cofactors", cofactors.to_json_value()),
                ("pairs", pairs.to_json_value()),
            ]),
        }
    }

    fn from_json_value(value: &Json) -> Result<Self, JsonError> {
        let Json::Object(fields) = value else {
            return Err(Invalid("expected ideal witness object"));
        };
        let kind = fields
            .get("kind")
            .ok_or(Invalid("missing ideal witness kind"))?;
        match kind.as_str()? {
            "membership" => {
                let [_, gs, target, cs, row] =
                    value.fields(["kind", "generators", "target", "cofactors", "row"])?;
                Ok(Self::Membership {
                    generators: Vec::from_json_value(gs)?,
                    target: SparsePolynomial::from_json_value(target)?,
                    cofactors: Vec::from_json_value(cs)?,
                    row: Vec::from_json_value(row)?,
                })
            }
            "radical" => {
                let [_, gs, target, power, cs, row] =
                    value.fields(["kind", "generators", "target", "power", "cofactors", "row"])?;
                Ok(Self::Radical {
                    generators: Vec::from_json_value(gs)?,
                    target: SparsePolynomial::from_json_value(target)?,
                    power: u32::from_json_value(power)?,
                    cofactors: Vec::from_json_value(cs)?,
                    row: Vec::from_json_value(row)?,
                })
            }
            "nullstellensatz" => {
                let [_, gs, cs, row] = value.fields(["kind", "generators", "cofactors", "row"])?;
                Ok(Self::Nullstellensatz {
                    generators: Vec::from_json_value(gs)?,
                    cofactors: Vec::from_json_value(cs)?,
                    row: Vec::from_json_value(row)?,
                })
            }
            "equality" => {
                let [_, left, right, cs, lr, rl] = value.fields([
                    "kind",
                    "left",
                    "right",
                    "cofactors",
                    "left_in_right",
                    "right_in_left",
                ])?;
                Ok(Self::Equality {
                    left: Vec::from_json_value(left)?,
                    right: Vec::from_json_value(right)?,
                    cofactors: Vec::from_json_value(cs)?,
                    left_in_right: Vec::from_json_value(lr)?,
                    right_in_left: Vec::from_json_value(rl)?,
                })
            }
            "groebner" => {
                let [_, basis, order, cs, pairs] =
                    value.fields(["kind", "basis", "order", "cofactors", "pairs"])?;
                Ok(Self::Groebner {
                    basis: Vec::from_json_value(basis)?,
                    order: match order.as_str()? {
                        "lex" => Order::Lex,
                        "grevlex" => Order::Grevlex,
                        _ => return Err(Invalid("unknown monomial order")),
                    },
                    cofactors: Vec::from_json_value(cs)?,
                    pairs: Vec::from_json_value(pairs)?,
                })
            }
            _ => Err(Invalid("unknown ideal witness kind")),
        }
    }
}
