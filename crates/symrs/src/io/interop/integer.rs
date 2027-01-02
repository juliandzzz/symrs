//! Dense integer exchange. Homogeneous coordinates are first in the public API.

use std::fmt::Write;

use num_bigint::{BigInt, Sign};
use symrs_core::check_cancelled;

use crate::io::json::{Json, JsonCodec, JsonError, JsonError::Invalid};

type Matrix = Vec<Vec<BigInt>>;
type Result<T> = std::result::Result<T, JsonError>;

/// Write a nonempty rectangular matrix in fplll bracket notation.
pub fn export_fplll(rows: &[Vec<BigInt>]) -> Result<String> {
    width(rows)?;
    let mut output = String::from("[");
    for row in rows {
        output.push('[');
        write_row(&mut output, row.iter())?;
        output.push_str("]\n");
    }
    output.push_str("]\n");
    Ok(output)
}

/// Read bracketed rows of whitespace-separated signed decimal integers.
pub fn parse_fplll(text: &str) -> Result<Matrix> {
    let mut rest = text
        .trim()
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .ok_or(Invalid("expected a bracketed fplll matrix"))?
        .trim();
    let mut rows = Vec::new();
    while !rest.is_empty() {
        let (row, tail) = rest
            .strip_prefix('[')
            .and_then(|s| s.split_once(']'))
            .ok_or(Invalid("expected a bracketed fplll row"))?;
        rows.push(row.split_whitespace().map(integer).collect::<Result<_>>()?);
        rest = tail.trim_start();
    }
    width(&rows)?;
    Ok(rows)
}

/// Export one Normaliz `.in` block. `vertices` and `inhom_inequalities`
/// put the positive denominator or constant first in memory and last on disk.
/// `cone` and `inequalities` use ordinary coordinates in both representations.
pub fn export_normaliz(kind: &str, rows: &[Vec<BigInt>]) -> Result<String> {
    let block = Block::named(kind)?;
    let dim = block.dimension(rows)?;
    let mut output = format!("amb_space {dim}\n{kind} {}\n", rows.len());
    for row in rows {
        let (prefix, tail) = row.split_at(usize::from(block.polytope));
        write_row(&mut output, tail.iter().chain(prefix))?;
        output.push('\n');
    }
    Ok(output)
}

/// Read a dense, count-prefixed Normaliz block, without directives or comments.
pub fn parse_normaliz(text: &str) -> Result<(String, Matrix)> {
    let mut tokens = text.split_whitespace();
    if tokens.next() != Some("amb_space") {
        return Err(Invalid("missing Normaliz amb_space"));
    }
    let dim = count(tokens.next())?;
    let kind = tokens
        .next()
        .ok_or(Invalid("missing Normaliz block name"))?;
    let block = Block::named(kind)?;
    let nrows = count(tokens.next())?;
    let ncols = dim
        .checked_add(usize::from(block.polytope))
        .ok_or(Invalid("Normaliz dimension overflow"))?;
    let mut rows = Vec::new();
    // Never allocate from untrusted header counts.
    for _ in 0..nrows {
        let mut row = Vec::new();
        for _ in 0..ncols {
            row.push(integer(
                tokens.next().ok_or(Invalid("short Normaliz matrix"))?,
            )?);
        }
        if block.polytope {
            row.rotate_right(1);
        }
        rows.push(row);
    }
    if tokens.next().is_some() {
        return Err(Invalid("unexpected data after Normaliz matrix"));
    }
    block.dimension(&rows)?;
    Ok((kind.to_owned(), rows))
}

/// Write a Polymake rational polytope or cone with one dense input property.
/// Coordinates use the same order and kinds as [`export_normaliz`].
pub fn export_polymake(kind: &str, rows: &[Vec<BigInt>]) -> Result<String> {
    let block = Block::named(kind)?;
    block.dimension(rows)?;
    let mut data = Vec::with_capacity(rows.len());
    for row in rows {
        let mut entries = Vec::with_capacity(row.len());
        for entry in row {
            check_cancelled()?;
            entries.push(entry.to_json_value());
        }
        data.push(Json::Array(entries));
    }
    Json::object([
        (
            "_ns",
            Json::object([(
                "polymake",
                Json::Array(vec![
                    Json::String("https://polymake.org".into()),
                    Json::String("4.0".into()),
                ]),
            )]),
        ),
        ("_type", Json::String(block.object_type().into())),
        (block.property, Json::Array(data)),
    ])
    .stringify()
}

/// Read the integer homogeneous subset of Polymake JSON, accepting decimal
/// strings as well as JSON integers. Reject other properties rather than dropping them.
pub fn parse_polymake(text: &str) -> Result<(String, Matrix)> {
    let value = Json::parse(text)?;
    let Json::Object(fields) = &value else {
        return Err(Invalid("expected a Polymake object"));
    };
    if let Some(namespace) = fields.get("_ns") {
        let [polymake] = namespace.fields(["polymake"])?;
        if !matches!(polymake.as_array()?, [Json::String(url), Json::String(version)] if url == "https://polymake.org" && !version.is_empty())
        {
            return Err(Invalid("invalid Polymake namespace"));
        }
    }
    let object_type = fields
        .get("_type")
        .ok_or(Invalid("missing Polymake type"))?
        .as_str()?;
    let block = BLOCKS
        .iter()
        .find(|block| block.object_type() == object_type && fields.contains_key(block.property))
        .ok_or(Invalid("unsupported Polymake type or matrix"))?;
    if fields
        .keys()
        .any(|key| !matches!(key.as_str(), "_ns" | "_type") && key != block.property)
    {
        return Err(Invalid("unexpected Polymake property"));
    }
    let rows = fields[block.property]
        .as_array()?
        .iter()
        .map(polymake_row)
        .collect::<Result<Matrix>>()?;
    block.dimension(&rows)?;
    Ok((block.name.to_owned(), rows))
}

struct Block {
    name: &'static str,
    property: &'static str,
    polytope: bool,
}

const BLOCKS: &[Block] = &[
    Block {
        name: "vertices",
        property: "POINTS",
        polytope: true,
    },
    Block {
        name: "cone",
        property: "INPUT_RAYS",
        polytope: false,
    },
    Block {
        name: "inhom_inequalities",
        property: "INEQUALITIES",
        polytope: true,
    },
    Block {
        name: "inequalities",
        property: "INEQUALITIES",
        polytope: false,
    },
];

impl Block {
    fn named(kind: &str) -> Result<&'static Self> {
        BLOCKS
            .iter()
            .find(|block| block.name == kind)
            .ok_or(Invalid("unsupported polyhedral matrix kind"))
    }

    fn object_type(&self) -> &'static str {
        if self.polytope {
            "polytope::Polytope<Rational>"
        } else {
            "polytope::Cone<Rational>"
        }
    }

    fn dimension(&self, rows: &[Vec<BigInt>]) -> Result<usize> {
        let dim = width(rows)?
            .checked_sub(usize::from(self.polytope))
            .filter(|&dim| dim > 0)
            .ok_or(Invalid("missing affine coordinates"))?;
        if self.name == "vertices" && rows.iter().any(|row| row[0].sign() != Sign::Plus) {
            return Err(Invalid("vertex denominator must be positive"));
        }
        Ok(dim)
    }
}

fn width(rows: &[Vec<BigInt>]) -> Result<usize> {
    let first = rows.first().ok_or(Invalid("empty matrix"))?;
    for row in rows {
        check_cancelled()?;
        if row.is_empty() || row.len() != first.len() {
            return Err(Invalid("empty or ragged matrix row"));
        }
    }
    Ok(first.len())
}

fn polymake_row(value: &Json) -> Result<Vec<BigInt>> {
    value
        .as_array()?
        .iter()
        .map(|entry| match entry {
            Json::String(text) | Json::Number(text) => integer(text),
            _ => Err(Invalid("expected a Polymake integer")),
        })
        .collect()
}

fn integer(token: &str) -> Result<BigInt> {
    check_cancelled()?;
    let digits = token.strip_prefix(['+', '-']).unwrap_or(token);
    if !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(Invalid("expected a decimal integer"));
    }
    token.parse().map_err(|_| Invalid("invalid integer"))
}

fn count(token: Option<&str>) -> Result<usize> {
    token
        .and_then(|s| s.parse().ok())
        .filter(|&n| n > 0)
        .ok_or(Invalid(
            "expected a positive Normaliz dimension or row count",
        ))
}

fn write_row<'a>(output: &mut String, row: impl Iterator<Item = &'a BigInt>) -> Result<()> {
    for (column, entry) in row.enumerate() {
        check_cancelled()?;
        if column != 0 {
            output.push(' ');
        }
        write!(output, "{entry}").expect("writing to a String is infallible");
    }
    Ok(())
}
