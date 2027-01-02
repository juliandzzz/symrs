use symrs::io::json::{Json, JsonCodec, JsonError, JsonError::Invalid};
use symrs::math::real_geometry::formula::RelationOp;

use super::{Atom, Branch, CellCover, Rational, Sample, SparsePolynomial, Step};

impl JsonCodec for CellCover {
    fn to_json_value(&self) -> Json {
        Json::object([
            ("constraints", self.constraints.to_json_value()),
            ("steps", self.steps.to_json_value()),
        ])
    }

    fn from_json_value(value: &Json) -> Result<Self, JsonError> {
        let [constraints, steps] = value.fields(["constraints", "steps"])?;
        Ok(Self {
            constraints: Vec::from_json_value(constraints)?,
            steps: Vec::from_json_value(steps)?,
        })
    }
}

impl JsonCodec for Atom {
    fn to_json_value(&self) -> Json {
        let relation = match self.1 {
            RelationOp::Eq => "eq",
            RelationOp::Ne => "ne",
            RelationOp::Lt => "lt",
            RelationOp::Le => "le",
            RelationOp::Gt => "gt",
            RelationOp::Ge => "ge",
        };
        Json::Array(vec![self.0.to_json_value(), Json::String(relation.into())])
    }

    fn from_json_value(value: &Json) -> Result<Self, JsonError> {
        let (p, relation) = <(SparsePolynomial, String)>::from_json_value(value)?;
        let op = match relation.as_str() {
            "eq" => RelationOp::Eq,
            "ne" => RelationOp::Ne,
            "lt" => RelationOp::Lt,
            "le" => RelationOp::Le,
            "gt" => RelationOp::Gt,
            "ge" => RelationOp::Ge,
            _ => return Err(Invalid("unknown covering relation")),
        };
        Ok(Self(p, op))
    }
}

impl JsonCodec for Step {
    fn to_json_value(&self) -> Json {
        match self {
            Self::Conflict { atom } => Json::object([
                ("rule", Json::String("conflict".into())),
                ("atom", atom.to_json_value()),
            ]),
            Self::Cover { projection, cells } => Json::object([
                ("rule", Json::String("cover".into())),
                ("projection", projection.to_json_value()),
                ("cells", cells.to_json_value()),
            ]),
        }
    }

    fn from_json_value(value: &Json) -> Result<Self, JsonError> {
        if let Ok([rule, atom]) = value.fields(["rule", "atom"])
            && rule.as_str()? == "conflict"
        {
            return Ok(Self::Conflict {
                atom: usize::from_json_value(atom)?,
            });
        }
        let [rule, projection, cells] = value.fields(["rule", "projection", "cells"])?;
        if rule.as_str()? != "cover" {
            return Err(Invalid("unknown covering inference"));
        }
        Ok(Self::Cover {
            projection: Vec::from_json_value(projection)?,
            cells: Vec::from_json_value(cells)?,
        })
    }
}

impl JsonCodec for Branch {
    fn to_json_value(&self) -> Json {
        Json::object([
            ("premise", self.premise.to_json_value()),
            ("sample", self.sample.to_json_value()),
            ("signs", self.signs.to_json_value()),
        ])
    }

    fn from_json_value(value: &Json) -> Result<Self, JsonError> {
        let [premise, sample, signs] = value.fields(["premise", "sample", "signs"])?;
        Ok(Self {
            premise: usize::from_json_value(premise)?,
            sample: Sample::from_json_value(sample)?,
            signs: Vec::from_json_value(signs)?,
        })
    }
}

impl JsonCodec for Sample {
    fn to_json_value(&self) -> Json {
        match self {
            Self::Rational(q) => Json::object([("rational", q.to_json_value())]),
            Self::Root { polynomial, root } => Json::object([
                ("polynomial", polynomial.to_json_value()),
                ("root", root.to_json_value()),
            ]),
        }
    }

    fn from_json_value(value: &Json) -> Result<Self, JsonError> {
        if let Ok([q]) = value.fields(["rational"]) {
            return Rational::from_json_value(q).map(Self::Rational);
        }
        let [polynomial, root] = value.fields(["polynomial", "root"])?;
        Ok(Self::Root {
            polynomial: SparsePolynomial::from_json_value(polynomial)?,
            root: usize::from_json_value(root)?,
        })
    }
}
