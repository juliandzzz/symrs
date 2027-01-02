//! Interchange for sparse continuous linear programs in classic MPS.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

use thiserror::Error;

/// A named, continuous minimization problem with one affine objective.
#[derive(Clone, Debug, PartialEq)]
pub struct MpsLinearProgram {
    name: String,
    variables: Vec<MpsVariable>,
    constraints: Vec<MpsConstraint>,
    objective_name: String,
    objective_offset: f64,
}

/// An input column. `None` denotes an unbounded endpoint.
#[derive(Clone, Debug, PartialEq)]
pub struct MpsVariable {
    pub name: String,
    pub objective: f64,
    pub lower: Option<f64>,
    pub upper: Option<f64>,
}

/// An input constraint row. Coefficient indices are zero-based variable indices.
#[derive(Clone, Debug, PartialEq)]
pub struct MpsConstraint {
    pub name: String,
    pub sense: MpsRowSense,
    pub rhs: f64,
    pub coefficients: Vec<(usize, f64)>,
}

/// The relation between a row’s linear left-hand side and its right-hand side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MpsRowSense {
    LessEqual,
    Equal,
    GreaterEqual,
}

/// Invalid model data, malformed MPS, or MPS outside the continuous LP subset.
#[derive(Debug, Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum MpsError {
    #[error("invalid LP: {reason}")]
    InvalidModel { reason: String },
    #[error("MPS line {line}: {reason}")]
    Syntax { line: usize, reason: String },
    #[error("MPS line {line}: unsupported {feature}")]
    Unsupported { line: usize, feature: String },
}

impl MpsLinearProgram {
    /// Constructs a validated LP; row and variable order are preserved.
    /// Sparse entries are sorted by column index and explicit zeros are omitted.
    /// Model names may be empty; all other names must be nonempty ASCII tokens.
    ///
    /// # Errors
    /// Rejects names not representable in free MPS, duplicate names or entries,
    /// unknown variable indices, nonfinite numbers, and reversed variable bounds.
    pub fn new(
        name: String,
        variables: Vec<MpsVariable>,
        mut constraints: Vec<MpsConstraint>,
        objective_name: String,
        objective_offset: f64,
    ) -> Result<Self, MpsError> {
        validate_model(
            &name,
            &variables,
            &mut constraints,
            &objective_name,
            objective_offset,
        )?;
        Ok(Self {
            name,
            variables,
            constraints,
            objective_name,
            objective_offset,
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn variables(&self) -> &[MpsVariable] {
        &self.variables
    }

    pub fn constraints(&self) -> &[MpsConstraint] {
        &self.constraints
    }

    pub fn objective_name(&self) -> &str {
        &self.objective_name
    }

    /// The constant added to the linear objective, not the signed MPS RHS entry.
    pub fn objective_offset(&self) -> f64 {
        self.objective_offset
    }
}

/// Writes deterministic free MPS with round-trippable `f64` coefficients.
///
/// The constant in the objective is encoded as its negation in the RHS vector
/// on the objective row. Missing constraint RHS entries mean zero; missing bounds
/// mean a lower bound of zero and no upper bound.
#[must_use]
pub fn export_mps(problem: &MpsLinearProgram) -> String {
    let mut out = if problem.name.is_empty() {
        String::from("NAME\n")
    } else {
        format!("NAME          {}\n", problem.name)
    };
    emit(
        &mut out,
        format_args!("ROWS\n N  {}", problem.objective_name),
    );
    for row in &problem.constraints {
        let sense = match row.sense {
            MpsRowSense::LessEqual => 'L',
            MpsRowSense::Equal => 'E',
            MpsRowSense::GreaterEqual => 'G',
        };
        emit(&mut out, format_args!(" {sense}  {}", row.name));
    }
    write_columns(&mut out, problem);
    write_rhs(&mut out, problem);
    write_bounds(&mut out, problem);
    out.push_str("ENDATA\n");
    out
}

/// Reads fixed or free classic MPS as a continuous minimization problem.
///
/// `NAME`, `ROWS`, `COLUMNS`, and `ENDATA` are required; `RHS` and `BOUNDS`
/// are optional, in that order. The first and only `N` row is the objective.
/// The RHS entry of that row is the negative of the objective constant.
/// Supports one RHS vector and one bounds vector, with vector names optional;
/// continuous bounds use `LO`, `UP`, `FX`, `FR`, `MI`, or `PL`.
/// Column records can provide one or two pairs and may omit a repeated column name.
///
/// # Errors
/// Reports malformed records with one-based line numbers. Rejects extensions
/// including `OBJSENSE`, `RANGES`, integer markers and bounds, quadratic data,
/// and multiple objectives/vectors, rather than silently changing the LP.
/// Fixed-field names containing embedded whitespace cannot be exported as free MPS
/// and are rejected.
pub fn parse_mps(text: &str) -> Result<MpsLinearProgram, MpsError> {
    let mut lines = text
        .lines()
        .enumerate()
        .filter_map(|(i, text)| Line::new(i + 1, text));
    let mut last = lines.next().ok_or_else(|| MpsError::Syntax {
        line: 1,
        reason: "expected NAME header".into(),
    })?;
    let name = match last.words().as_slice() {
        ["NAME"] => "",
        ["NAME", name] => last.name(name)?,
        _ => return Err(last.syntax("expected NAME followed by an optional model name")),
    };
    let mut section = Section::Name;
    let mut model = Reader::default();
    for line in lines {
        if section == Section::End {
            return Err(line.syntax("unexpected content after ENDATA"));
        }
        if line.text.starts_with([' ', '\t']) {
            model.record(section, line)?;
        } else {
            section = section.advance(line)?;
            if section == Section::Columns && model.objective_name.is_none() {
                return Err(line.syntax("ROWS is missing the N objective row"));
            }
        }
        last = line;
    }
    if section != Section::End {
        return Err(last.syntax("unexpected end of input before ENDATA"));
    }
    model.finish(name, last)
}

fn validate_model(
    name: &str,
    variables: &[MpsVariable],
    constraints: &mut [MpsConstraint],
    objective_name: &str,
    objective_offset: f64,
) -> Result<(), MpsError> {
    fn invalid(reason: impl Into<String>) -> MpsError {
        MpsError::InvalidModel {
            reason: reason.into(),
        }
    }
    fn name_ok(name: &str) -> Result<(), MpsError> {
        validate_name(name).map_err(invalid)
    }
    if !name.is_empty() {
        name_ok(name)?;
    }
    name_ok(objective_name)?;
    if !objective_offset.is_finite() {
        return Err(invalid("objective offset must be finite"));
    }
    let mut columns = HashSet::new();
    for var in variables {
        name_ok(&var.name)?;
        if !columns.insert(var.name.as_str()) {
            return Err(invalid(format!("duplicate variable {:?}", var.name)));
        }
        validate_variable(var).map_err(invalid)?;
    }
    let mut rows = HashSet::from([objective_name]);
    for row in constraints {
        name_ok(&row.name)?;
        if !rows.insert(row.name.as_str()) {
            return Err(invalid(format!("duplicate row {:?}", row.name)));
        }
        if !row.rhs.is_finite() {
            return Err(invalid(format!("nonfinite RHS for row {:?}", row.name)));
        }
        row.coefficients.sort_unstable_by_key(|&(index, _)| index);
        let mut previous = None;
        for &(index, value) in &row.coefficients {
            if index >= variables.len() || !value.is_finite() || previous == Some(index) {
                return Err(invalid(format!(
                    "invalid or duplicate coefficient at variable index {index} in row {:?}",
                    row.name
                )));
            }
            previous = Some(index);
        }
        row.coefficients.retain(|&(_, value)| value != 0.0);
    }
    Ok(())
}

fn validate_variable(var: &MpsVariable) -> Result<(), String> {
    if !var.objective.is_finite()
        || var.lower.is_some_and(|x| !x.is_finite())
        || var.upper.is_some_and(|x| !x.is_finite())
    {
        return Err(format!(
            "nonfinite objective coefficient or bound for variable {:?}",
            var.name
        ));
    }
    if let (Some(lower), Some(upper)) = (var.lower, var.upper)
        && lower > upper
    {
        return Err(format!(
            "lower bound exceeds upper bound for variable {:?}",
            var.name
        ));
    }
    Ok(())
}

fn validate_name(name: &str) -> Result<(), String> {
    if name.is_empty()
        || name.starts_with(['*', '$'])
        || name.eq_ignore_ascii_case("'MARKER'")
        || !name.bytes().all(|b| b.is_ascii_graphic())
    {
        return Err(format!("name {name:?} is not a portable MPS token"));
    }
    Ok(())
}

fn emit(out: &mut String, args: std::fmt::Arguments<'_>) {
    writeln!(out, "{args}").expect("writing to String is infallible");
}

fn write_columns(out: &mut String, problem: &MpsLinearProgram) {
    let mut columns = vec![Vec::new(); problem.variables.len()];
    for row in &problem.constraints {
        for &(column, value) in &row.coefficients {
            columns[column].push((row.name.as_str(), value));
        }
    }
    out.push_str("COLUMNS\n");
    for (var, entries) in problem.variables.iter().zip(columns) {
        if var.objective != 0.0 || entries.is_empty() {
            emit(
                out,
                format_args!(
                    "    {}  {}  {:e}",
                    var.name, problem.objective_name, var.objective
                ),
            );
        }
        for (row, value) in entries {
            emit(out, format_args!("    {}  {row}  {value:e}", var.name));
        }
    }
}

fn write_rhs(out: &mut String, problem: &MpsLinearProgram) {
    out.push_str("RHS\n");
    if problem.objective_offset != 0.0 {
        emit(
            out,
            format_args!(
                "    RHS1  {}  {:e}",
                problem.objective_name, -problem.objective_offset
            ),
        );
    }
    for row in &problem.constraints {
        if row.rhs != 0.0 {
            emit(out, format_args!("    RHS1  {}  {:e}", row.name, row.rhs));
        }
    }
}

fn write_bounds(out: &mut String, problem: &MpsLinearProgram) {
    out.push_str("BOUNDS\n");
    for var in &problem.variables {
        let name = &var.name;
        match (var.lower, var.upper) {
            (Some(lower), Some(upper)) if lower == upper => {
                emit(out, format_args!(" FX BND1  {name}  {lower:e}"));
            }
            (None, None) => emit(out, format_args!(" FR BND1  {name}")),
            (lower, upper) => {
                match lower {
                    None => emit(out, format_args!(" MI BND1  {name}")),
                    Some(lower) if lower != 0.0 => {
                        emit(out, format_args!(" LO BND1  {name}  {lower:e}"));
                    }
                    Some(_) => {}
                }
                if let Some(upper) = upper {
                    emit(out, format_args!(" UP BND1  {name}  {upper:e}"));
                }
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Section {
    Name,
    Rows,
    Columns,
    Rhs,
    Bounds,
    End,
}

impl Section {
    fn advance(self, line: Line<'_>) -> Result<Self, MpsError> {
        let words = line.words();
        let [header, rest @ ..] = words.as_slice() else {
            unreachable!("blank lines were filtered out");
        };
        let next = match *header {
            "NAME" => Self::Name,
            "ROWS" => Self::Rows,
            "COLUMNS" => Self::Columns,
            "RHS" => Self::Rhs,
            "BOUNDS" => Self::Bounds,
            "ENDATA" => Self::End,
            _ => return Err(line.unsupported(format!("section {header}"))),
        };
        if !rest.is_empty() {
            return Err(line.syntax(format!("unexpected fields after {header} header")));
        }
        match (self, next) {
            (Self::Name, Self::Rows)
            | (Self::Rows, Self::Columns)
            | (Self::Columns, Self::Rhs | Self::Bounds | Self::End)
            | (Self::Rhs, Self::Bounds | Self::End)
            | (Self::Bounds, Self::End) => Ok(next),
            _ => Err(line.syntax(format!("section {header} is duplicated or out of order"))),
        }
    }
}

#[derive(Default)]
struct Reader<'a> {
    row_index: HashMap<&'a str, Row>,
    objective_name: Option<&'a str>,
    objective_offset: f64,
    rows: Vec<MpsConstraint>,
    column_index: HashMap<&'a str, usize>,
    columns: Vec<Column>,
    rhs_name: Option<&'a str>,
    rhs_seen: HashSet<Row>,
    bounds_name: Option<&'a str>,
}

#[derive(Clone, Copy, Eq, Hash, PartialEq)]
enum Row {
    Objective,
    Constraint(usize),
}

struct Column {
    variable: MpsVariable,
    objective_seen: bool,
    bounds: Bounds,
}

#[derive(Default)]
struct Bounds {
    lower: Option<(Option<f64>, usize)>,
    upper: Option<(Option<f64>, usize)>,
}

impl<'a> Reader<'a> {
    fn record(&mut self, section: Section, line: Line<'a>) -> Result<(), MpsError> {
        let fields = line.fields(section);
        match section {
            Section::Rows => self.row(line, &fields),
            Section::Columns => self.column(line, &fields),
            Section::Rhs => self.rhs(line, &fields),
            Section::Bounds => self.bounds(line, &fields),
            Section::Name => Err(line.syntax("expected ROWS header")),
            Section::End => unreachable!("records after ENDATA were rejected"),
        }
    }

    fn row(&mut self, line: Line<'a>, fields: &[&'a str]) -> Result<(), MpsError> {
        let [kind, name] = fields else {
            if matches!(fields, ["N" | "n", _, _, ..]) {
                return Err(line.unsupported("objective row attributes"));
            }
            return Err(line.syntax("expected a row type and row name"));
        };
        let name = line.name(name)?;
        if self.row_index.contains_key(name) {
            return Err(line.syntax(format!("duplicate row {name:?}")));
        }
        let row = if kind.eq_ignore_ascii_case("N") {
            if self.objective_name.is_some() {
                return Err(line.unsupported("additional N/free rows"));
            }
            self.objective_name = Some(name);
            Row::Objective
        } else {
            let sense = match *kind {
                "L" | "l" => MpsRowSense::LessEqual,
                "E" | "e" => MpsRowSense::Equal,
                "G" | "g" => MpsRowSense::GreaterEqual,
                _ => return Err(line.unsupported(format!("row type {kind:?}"))),
            };
            let index = self.rows.len();
            self.rows.push(MpsConstraint {
                name: name.into(),
                sense,
                rhs: 0.0,
                coefficients: Vec::new(),
            });
            Row::Constraint(index)
        };
        self.row_index.insert(name, row);
        Ok(())
    }

    fn column(&mut self, line: Line<'a>, fields: &[&'a str]) -> Result<(), MpsError> {
        if fields
            .get(1)
            .is_some_and(|s| s.eq_ignore_ascii_case("'MARKER'"))
        {
            return Err(line.unsupported("integer MARKER records"));
        }
        let [first, remaining @ ..] = fields else {
            return Err(line.syntax("expected a column name"));
        };
        let (index, terms) = if remaining.len().is_multiple_of(2) {
            let name = line.name(first)?;
            (self.named_column(line, name)?, remaining)
        } else {
            let index =
                self.columns.len().checked_sub(1).ok_or_else(|| {
                    line.syntax("a column continuation must follow a named column")
                })?;
            (index, fields)
        };
        if !terms.is_empty() {
            for (row_name, value) in line.pairs(terms)? {
                let row = self.find_row(line, row_name)?;
                let value = line.number(value)?;
                let duplicate = match row {
                    Row::Objective => {
                        let col = &mut self.columns[index];
                        col.variable.objective = value;
                        std::mem::replace(&mut col.objective_seen, true)
                    }
                    Row::Constraint(row) => {
                        let entries = &mut self.rows[row].coefficients;
                        let duplicate = entries.last().is_some_and(|&(col, _)| col == index);
                        entries.push((index, value));
                        duplicate
                    }
                };
                if duplicate {
                    let name = &self.columns[index].variable.name;
                    return Err(line.syntax(format!(
                        "duplicate coefficient for {row_name:?} in column {name:?}"
                    )));
                }
            }
        }
        Ok(())
    }

    fn named_column(&mut self, line: Line<'a>, name: &'a str) -> Result<usize, MpsError> {
        let index = self.columns.len();
        if let Some(&previous) = self.column_index.get(name) {
            if previous + 1 == index {
                return Ok(previous);
            }
            return Err(line.syntax(format!("noncontiguous records for column {name:?}")));
        }
        self.column_index.insert(name, index);
        self.columns.push(Column {
            variable: MpsVariable {
                name: name.into(),
                objective: 0.0,
                lower: None,
                upper: None,
            },
            objective_seen: false,
            bounds: Bounds::default(),
        });
        Ok(index)
    }

    fn rhs(&mut self, line: Line<'a>, fields: &[&'a str]) -> Result<(), MpsError> {
        let (name, terms) = if fields.len().is_multiple_of(2) {
            ("", fields)
        } else {
            let (name, terms) = fields.split_first().expect("odd field count is nonzero");
            (line.name(name)?, terms)
        };
        line.vector(&mut self.rhs_name, name, "RHS")?;
        for (row_name, value) in line.pairs(terms)? {
            let row = self.find_row(line, row_name)?;
            if !self.rhs_seen.insert(row) {
                return Err(line.syntax(format!("duplicate RHS value for row {row_name:?}")));
            }
            let value = line.number(value)?;
            match row {
                Row::Objective => self.objective_offset = -value,
                Row::Constraint(index) => self.rows[index].rhs = value,
            }
        }
        Ok(())
    }

    fn bounds(&mut self, line: Line<'a>, fields: &[&'a str]) -> Result<(), MpsError> {
        let [kind, fields @ ..] = fields else {
            return Err(line.syntax("expected a bound type"));
        };
        let (lower, upper, numeric) = match kind.as_bytes() {
            [b'L' | b'l', b'O' | b'o'] => (true, false, true),
            [b'U' | b'u', b'P' | b'p'] => (false, true, true),
            [b'F' | b'f', b'X' | b'x'] => (true, true, true),
            [b'M' | b'm', b'I' | b'i'] => (true, false, false),
            [b'P' | b'p', b'L' | b'l'] => (false, true, false),
            [b'F' | b'f', b'R' | b'r'] => (true, true, false),
            _ => return Err(line.unsupported(format!("bound type {kind:?}"))),
        };
        let (name, column, value) = match (numeric, fields) {
            (true, [name, column, value]) => (line.name(name)?, *column, Some(line.number(value)?)),
            (true, [column, value]) => ("", *column, Some(line.number(value)?)),
            (false, [name, column]) => (line.name(name)?, *column, None),
            (false, [column]) => ("", *column, None),
            _ => return Err(line.syntax(format!("wrong number of fields for {kind} bound"))),
        };
        line.vector(&mut self.bounds_name, name, "BOUNDS")?;
        let column = line.name(column)?;
        let &index = self
            .column_index
            .get(column)
            .ok_or_else(|| line.syntax(format!("unknown column {column:?} in BOUNDS")))?;
        let bounds = &mut self.columns[index].bounds;
        for (applies, side, slot) in [
            (lower, "lower", &mut bounds.lower),
            (upper, "upper", &mut bounds.upper),
        ] {
            if applies {
                if slot.is_some() {
                    return Err(
                        line.syntax(format!("duplicate {side} bound for column {column:?}"))
                    );
                }
                *slot = Some((value, line.number));
            }
        }
        Ok(())
    }

    fn find_row(&self, line: Line<'a>, name: &'a str) -> Result<Row, MpsError> {
        let name = line.name(name)?;
        self.row_index
            .get(name)
            .copied()
            .ok_or_else(|| line.syntax(format!("unknown row {name:?}")))
    }

    fn finish(mut self, name: &str, line: Line<'_>) -> Result<MpsLinearProgram, MpsError> {
        let mut variables = Vec::with_capacity(self.columns.len());
        for Column {
            mut variable,
            bounds,
            ..
        } in self.columns
        {
            variable.lower = bounds.lower.map_or(Some(0.0), |(value, _)| value);
            variable.upper = bounds.upper.and_then(|(value, _)| value);
            validate_variable(&variable).map_err(|reason| MpsError::Syntax {
                line: bounds
                    .lower
                    .map_or(0, |(_, n)| n)
                    .max(bounds.upper.map_or(0, |(_, n)| n)),
                reason,
            })?;
            variables.push(variable);
        }
        for row in &mut self.rows {
            row.coefficients.retain(|&(_, value)| value != 0.0);
        }
        Ok(MpsLinearProgram {
            name: name.into(),
            variables,
            constraints: self.rows,
            objective_name: self
                .objective_name
                .ok_or_else(|| line.syntax("expected an N objective row"))?
                .into(),
            objective_offset: self.objective_offset,
        })
    }
}

#[derive(Clone, Copy)]
struct Line<'a> {
    number: usize,
    text: &'a str,
}

impl<'a> Line<'a> {
    fn new(number: usize, text: &'a str) -> Option<Self> {
        let comment = text
            .match_indices('$')
            .find(|&(i, _)| i == 0 || text.as_bytes()[i - 1].is_ascii_whitespace());
        let text = comment.map_or(text, |(i, _)| &text[..i]).trim_ascii_end();
        (!text.is_empty() && !text.trim_ascii_start().starts_with('*'))
            .then_some(Self { number, text })
    }

    fn words(self) -> Vec<&'a str> {
        self.text.split_ascii_whitespace().collect()
    }

    fn fields(self, section: Section) -> Vec<&'a str> {
        if let Some(fixed) = self.fixed_fields() {
            let [kind, name, row, value, row2, value2] = fixed;
            let valid_layout = match section {
                Section::Rows => {
                    !kind.is_empty()
                        && !name.is_empty()
                        && row.is_empty()
                        && value.is_empty()
                        && row2.is_empty()
                        && value2.is_empty()
                }
                Section::Columns | Section::Rhs => {
                    kind.is_empty()
                        && !row.is_empty()
                        && !value.is_empty()
                        && (row2.is_empty() == value2.is_empty())
                }
                Section::Bounds => {
                    !kind.is_empty() && !row.is_empty() && row2.is_empty() && value2.is_empty()
                }
                _ => false,
            };
            if valid_layout {
                return fixed.into_iter().filter(|s| !s.is_empty()).collect();
            }
        }
        self.words()
    }

    fn fixed_fields(self) -> Option<[&'a str; 6]> {
        if !self.text.is_ascii() || self.text.contains('\t') {
            return None;
        }
        let field = |start, stop: usize| {
            self.text
                .get(start..stop.min(self.text.len()))
                .unwrap_or("")
                .trim_ascii()
        };
        // Zero-based slices of the six fixed fields. Their intervening columns are blank.
        if [
            (0, 1),
            (3, 4),
            (12, 14),
            (22, 24),
            (36, 39),
            (47, 49),
            (61, usize::MAX),
        ]
        .into_iter()
        .any(|(start, stop)| !field(start, stop).is_empty())
        {
            return None;
        }
        Some(
            [(1, 3), (4, 12), (14, 22), (24, 36), (39, 47), (49, 61)]
                .map(|(start, stop)| field(start, stop)),
        )
    }

    fn pairs<'b>(
        self,
        terms: &'b [&'a str],
    ) -> Result<impl Iterator<Item = (&'a str, &'a str)> + use<'a, 'b>, MpsError> {
        if !matches!(terms.len(), 2 | 4) {
            return Err(self.syntax("expected one or two row/value pairs"));
        }
        Ok(terms
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[row, value]| (row, value)))
    }

    fn name(self, name: &'a str) -> Result<&'a str, MpsError> {
        validate_name(name).map_err(|reason| self.syntax(reason))?;
        Ok(name)
    }

    fn number(self, token: &str) -> Result<f64, MpsError> {
        let number = if token.contains(['D', 'd']) {
            token.replace(['D', 'd'], "e").parse::<f64>()
        } else {
            token.parse::<f64>()
        };
        let value = number.map_err(|_| self.syntax(format!("invalid number {token:?}")))?;
        let significand = token
            .split(['e', 'E', 'd', 'D'])
            .next()
            .expect("split yields at least one field");
        if !value.is_finite()
            || (value == 0.0 && significand.bytes().any(|b| matches!(b, b'1'..=b'9')))
        {
            return Err(self.syntax(format!("number {token:?} is outside finite f64 range")));
        }
        Ok(value)
    }

    fn vector(
        self,
        current: &mut Option<&'a str>,
        name: &'a str,
        section: &str,
    ) -> Result<(), MpsError> {
        // An omitted label continues the active vector.
        if !name.is_empty() && *current.get_or_insert(name) != name {
            return Err(self.unsupported(format!("multiple {section} vectors")));
        }
        Ok(())
    }

    fn syntax(self, reason: impl Into<String>) -> MpsError {
        MpsError::Syntax {
            line: self.number,
            reason: reason.into(),
        }
    }

    fn unsupported(self, feature: impl Into<String>) -> MpsError {
        MpsError::Unsupported {
            line: self.number,
            feature: feature.into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_fixed_pairs_bounds_and_signed_objective_offset() {
        let text = concat!(
            "* classic fixed fields\nNAME          EXAMPLE\nROWS\n L  LE\n N  COST\n E  EQ\n G  GE\nCOLUMNS\n",
            "    X         COST      1.25D+1        LE        3.0\n",
            "              EQ        -2.0\n    Y         LE        1.0\n    Z         COST      0\nRHS\n",
            "    RHS1      COST      -4.5           EQ        -7\n              LE        6\nBOUNDS\n",
            " MI BND1      X\n UP           X         -1\n FX           Y         2\n PL           Z\nENDATA\n",
        );
        let lp = parse_mps(&text.replace('\n', "\r\n")).unwrap();
        assert_eq!(
            (lp.name(), lp.objective_name(), lp.objective_offset()),
            ("EXAMPLE", "COST", 4.5)
        );
        let (x, y, z) = (&lp.variables()[0], &lp.variables()[1], &lp.variables()[2]);
        assert_eq!(
            (x.name.as_str(), x.objective, x.lower, x.upper),
            ("X", 12.5, None, Some(-1.0))
        );
        assert_eq!(
            (y.lower, y.upper, z.lower, z.upper),
            (Some(2.0), Some(2.0), Some(0.0), None)
        );
        let (le, eq, ge) = (
            &lp.constraints()[0],
            &lp.constraints()[1],
            &lp.constraints()[2],
        );
        assert_eq!((le.sense, le.rhs), (MpsRowSense::LessEqual, 6.0));
        assert_eq!(le.coefficients, [(0, 3.0), (1, 1.0)]);
        assert_eq!(
            (eq.sense, eq.rhs, &eq.coefficients[..]),
            (MpsRowSense::Equal, -7.0, &[(0, -2.0)][..])
        );
        assert_eq!(
            (ge.sense, ge.rhs, ge.coefficients.is_empty()),
            (MpsRowSense::GreaterEqual, 0.0, true)
        );
        let exported = export_mps(&lp);
        assert!(exported.contains("    RHS1  COST  -4.5e0\n"));
        assert_eq!(parse_mps(&exported).unwrap(), lp);
    }

    #[test]
    fn free_round_trip_preserves_long_names_and_empty_columns() {
        let text = concat!(
            "NAME\nROWS\n n  objective_long_name\n g  constraint_long_name\nCOLUMNS\n",
            "  variable_long_name objective_long_name 1.2345678901234567\n",
            "  constraint_long_name 5e-324 $ comment\n  isolated_variable\nBOUNDS\n",
            " fr bnd variable_long_name\n LO bnd isolated_variable -1.5\nENDATA\n",
        );
        let problem = parse_mps(text).unwrap();
        assert_eq!(problem.variables().len(), 2);
        assert_eq!(
            problem.constraints()[0].coefficients,
            [(0, f64::from_bits(1))]
        );
        assert_eq!(parse_mps(&export_mps(&problem)).unwrap(), problem);
    }

    #[test]
    fn rejects_unsupported_features_at_their_line() {
        let cases = [
            ("NAME T\nOBJSENSE MAX\n", 2, "OBJSENSE"),
            ("NAME T\nROWS\n N OBJ\n N OTHER\n", 4, "N/free"),
            (
                "NAME T\nROWS\n N OBJ\nCOLUMNS\n M0 'MARKER' 'INTORG'\n",
                5,
                "MARKER",
            ),
            ("NAME T\nROWS\n N OBJ\nCOLUMNS\nRANGES\n", 5, "RANGES"),
            ("NAME T\nROWS\n N OBJ\nCOLUMNS\nQUADOBJ\n", 5, "QUADOBJ"),
            ("NAME T\nROWS\n N OBJ\nCOLUMNS\nBOUNDS\n BV B X\n", 6, "BV"),
            (
                "NAME T\nROWS\n N OBJ\nCOLUMNS\nRHS\n A OBJ 1\n B OBJ 2\n",
                7,
                "RHS vectors",
            ),
        ];
        for (text, line, expected) in cases {
            assert!(
                matches!(parse_mps(text), Err(MpsError::Unsupported { line: found, feature })
                if found == line && feature.contains(expected)),
                "{text}"
            );
        }
    }

    #[test]
    fn rejects_malformed_records_without_silent_loss() {
        for (tail, expected) in [
            (" X MISS 1\nENDATA", "unknown row"),
            (" X OBJ 1\n X OBJ 2\nENDATA", "duplicate coefficient"),
            (" X OBJ 1\n Y OBJ 2\n X OBJ 3\nENDATA", "noncontiguous"),
            (" X OBJ NaN\nENDATA", "finite f64"),
            (" X OBJ 1e-500\nENDATA", "finite f64"),
            (
                " X OBJ 0\nBOUNDS\n LO B X 3\n UP B X 2\nENDATA",
                "lower bound exceeds",
            ),
            (
                " X OBJ 0\nBOUNDS\n LO B X 2\n LO B X 3\nENDATA",
                "duplicate lower bound",
            ),
            (" X OBJ 1\n", "before ENDATA"),
            ("ENDATA\nRHS", "after ENDATA"),
        ] {
            let input = format!("NAME TEST\nROWS\n N OBJ\nCOLUMNS\n{tail}");
            assert!(
                matches!(parse_mps(&input), Err(MpsError::Syntax { reason, .. })
                if reason.contains(expected)),
                "{input}"
            );
        }
    }
}
