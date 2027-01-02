//! Interchange with the SDPA sparse problem format and the SDPA CLI output.

use std::collections::{BTreeMap, btree_map::Entry};
use std::fmt::Write as _;
use std::str::FromStr;

use thiserror::Error;

use super::super::npa::{NpaMatrix, NpaWord};
use super::npa_model::build_npa_problem;
use super::{
    Coefficients, MAX_DIMENSION, MAX_EQUALITIES, NpaConstraint, SdpBlock, SdpError, SdpProblem,
    check_size, scaled_identity,
};

/// An invalid SDPA problem or unusable SDPA solver report.
#[derive(Clone, Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum SdpaError {
    #[error("invalid SDPA sparse data on line {line}: expected {expected}")]
    Sparse { line: usize, expected: &'static str },
    #[error("duplicate SDPA sparse matrix coordinate on line {line}")]
    DuplicateEntry { line: usize },
    #[error(transparent)]
    Problem(#[from] SdpError),
    #[error("missing, malformed, or repeated SDPA solution field: {0}")]
    SolutionField(&'static str),
    #[error("SDPA did not report primal-dual optimality: {0}")]
    SolverPhase(String),
}

/// The witness reported by SDPA, expressed in the SymRS minimization convention.
/// The printed witness may be rounded even when high-precision objectives are reported.
#[derive(Clone, Debug, PartialEq)]
pub struct SdpaSolution {
    pub dimension: usize,
    /// Row-major primal matrix (SDPA `yMat`).
    pub primal: Vec<f64>,
    /// Equality multipliers in input order (SDPA `xVec`).
    pub dual: Vec<f64>,
    /// Row-major dual slack matrix (SDPA `xMat`).
    pub slack: Vec<f64>,
    pub primal_objective: f64,
    pub dual_objective: f64,
    pub duality_gap: f64,
    /// SDPA’s reported dual feasibility error, not a recalculated SymRS residual norm.
    pub primal_feasibility_error: f64,
    /// SDPA’s reported primal feasibility error, not a recalculated SymRS residual norm.
    pub dual_feasibility_error: f64,
    pub iterations: usize,
}

impl SdpProblem {
    /// Serialize in SDPA sparse (`.dat-s`) format, with one-based block and entry indices.
    ///
    /// SDPA minimizes `cᵀx` with slack `Σ Fᵢxᵢ − F₀`; SymRS uses `C − Σ Aᵢyᵢ`
    /// and maximizes `bᵀy` in the dual. Thus `F₀ = −C`, `Fᵢ = −Aᵢ`, and `c = −b`.
    /// Imported block layouts are preserved; native problems use one dense block.
    /// SDPA’s executable requires at least one equality, although zero-equality
    /// SymRS problems can still be serialized and read back.
    pub fn to_sdpa_sparse(&self) -> String {
        let mut output = format!("{}\n{}\n", self.rhs.len(), self.blocks.len());
        let mut ends = Vec::with_capacity(self.blocks.len());
        let mut end = 0;
        for block in &self.blocks {
            if end != 0 {
                output.push(' ');
            }
            if matches!(block, SdpBlock::Diagonal(_)) {
                output.push('-');
            }
            write!(output, "{}", block.size()).expect("writing to String cannot fail");
            end += block.size();
            ends.push(end);
        }
        output.push('\n');
        for (i, &value) in self.rhs.iter().enumerate() {
            if i != 0 {
                output.push(' ');
            }
            write!(output, "{:e}", -value).expect("writing to String cannot fail");
        }
        output.push('\n');

        let entries = (0..end).flat_map(|row| {
            (row..end).filter_map(move |col| {
                let value = self.objective[(row, col)];
                (value != 0.0).then_some((row, col, value))
            })
        });
        write_sparse_matrix(&mut output, 0, &ends, entries);
        for (i, coefficients) in self.equalities.iter().enumerate() {
            write_sparse_matrix(&mut output, i + 1, &ends, coefficients.0.iter().copied());
        }
        output
    }

    /// Read SDPA sparse data as a SymRS minimization problem.
    /// Positive block sizes denote dense symmetric PSD blocks, and negative sizes
    /// denote diagonal blocks. Both triangles are accepted, but only one record may
    /// specify a given symmetric coordinate, even if the other record is zero.
    /// The dense solver embeds the blocks in a single PSD matrix; zeroing entries
    /// outside the blocks preserves feasible objective values.
    ///
    /// # Errors
    /// Returns an error for malformed data, duplicate coordinates, nonfinite
    /// numbers, or sizes exceeding the dense solver limits.
    pub fn from_sdpa_sparse(text: &str) -> Result<Self, SdpaError> {
        let mut input = SparseReader {
            tokens: sparse_tokens(text),
            line: 1,
        };
        let equalities = input.number("the number of equalities")?;
        let block_count = input.number("the number of blocks")?;
        // Each block has dimension at least one, so this also bounds the header allocation.
        check_size(block_count, equalities)?;
        let blocks = (0..block_count)
            .map(|_| input.block())
            .collect::<Result<Vec<_>, _>>()?;
        let dimension = blocks.iter().map(|block| block.size()).sum();
        check_size(dimension, equalities)?;
        let rhs = (0..equalities)
            .map(|_| input.finite_number("a finite right-hand side").map(|v| -v))
            .collect::<Result<Vec<_>, _>>()?;
        let entries = input.entries(equalities, &blocks)?;

        let mut objective = scaled_identity(dimension, 0.);
        let mut constraints = (0..equalities)
            .map(|_| Coefficients(Vec::new()))
            .collect::<Vec<_>>();
        for ((matrix, row, col), value) in entries {
            if matrix == 0 {
                objective[(row, col)] = value;
                objective[(col, row)] = value;
            } else if value != 0.0 {
                constraints[matrix - 1].0.push((row, col, value));
            }
        }
        Ok(Self {
            objective,
            equalities: constraints,
            rhs,
            blocks,
        })
    }
}

/// Write the same NPA relaxation used by the built-in solver, without solving it.
/// The exported SymRS primal objective is the negative of the Bell functional.
///
/// # Errors
/// Returns an error for invalid coefficients or observations, missing moments,
/// or a relaxation exceeding the dense solver limits.
pub fn npa_to_sdpa_sparse(
    moments: &NpaMatrix,
    terms: &[(NpaWord, f64)],
    constraints: &[NpaConstraint],
) -> Result<String, SdpError> {
    Ok(build_npa_problem(moments, terms, constraints)?.to_sdpa_sparse())
}

/// Parse an SDPA CLI output file reporting `pdOPT` and convert it to SymRS conventions.
///
/// SDPA’s primal and dual problems are the negated SymRS dual and primal,
/// respectively. The parser swaps the objective and error fields and negates
/// both objectives. It expands each packed matrix into a row-major block-diagonal
/// matrix. It does not check the numerical accuracy of the solver’s witnesses.
///
/// # Errors
/// Rejects other solver phases, missing or malformed fields, incompatible block
/// layouts between the two matrices, and sizes exceeding the dense solver limits.
pub fn parse_sdpa_solution(text: &str) -> Result<SdpaSolution, SdpaError> {
    let report = SolutionReport::parse(text)?;
    let phase = report.scalar("phase.value")?;
    if phase != "pdOPT" {
        return Err(SdpaError::SolverPhase(phase.to_owned()));
    }
    let dual = report.braced("xVec")?.values(MAX_EQUALITIES)?;
    let (slack_layout, slack) = report.braced("xMat")?.matrix()?;
    let (primal_layout, primal) = report.braced("yMat")?.matrix()?;
    if primal_layout != slack_layout {
        return Err(SdpaError::SolutionField("yMat"));
    }
    let dimension = primal_layout.iter().map(|block| block.size()).sum();
    check_size(dimension, dual.len())?;
    Ok(SdpaSolution {
        dimension,
        primal,
        dual,
        slack,
        primal_objective: -report.number("objValDual")?,
        dual_objective: -report.number("objValPrimal")?,
        duality_gap: report.nonnegative("gap")?,
        primal_feasibility_error: report.nonnegative("d.feas.error")?,
        dual_feasibility_error: report.nonnegative("p.feas.error")?,
        iterations: report
            .scalar("Iteration")?
            .parse()
            .map_err(|_| SdpaError::SolutionField("Iteration"))?,
    })
}

fn write_sparse_matrix(
    output: &mut String,
    matrix: usize,
    ends: &[usize],
    entries: impl Iterator<Item = (usize, usize, f64)>,
) {
    for (row, col, value) in entries {
        let block = ends.partition_point(|&end| end <= row);
        let offset = if block == 0 { 0 } else { ends[block - 1] };
        writeln!(
            output,
            "{matrix} {} {} {} {:e}",
            block + 1,
            row - offset + 1,
            col - offset + 1,
            -value
        )
        .expect("writing to String cannot fail");
    }
}

fn sparse_tokens(text: &str) -> impl Iterator<Item = (usize, &str)> {
    text.lines()
        .enumerate()
        .filter_map(|(i, line)| {
            let line = line.trim_start();
            if line.starts_with(['"', '*']) {
                return None;
            }
            let line = match line.split_once('=') {
                Some((values, label))
                    if ["mdim", "nblock", "blockstruct"]
                        .iter()
                        .any(|name| label.trim().eq_ignore_ascii_case(name)) =>
                {
                    values
                }
                _ => line,
            };
            Some((i + 1, line))
        })
        .flat_map(|(line_number, line)| {
            line.split(|c: char| c.is_whitespace() || matches!(c, ',' | '{' | '}' | '(' | ')'))
                .filter(|s| !s.is_empty())
                .map(move |token| (line_number, token))
        })
}

struct SparseReader<I> {
    tokens: I,
    line: usize,
}

impl<'a, I: Iterator<Item = (usize, &'a str)>> SparseReader<I> {
    fn entries(
        &mut self,
        equalities: usize,
        blocks: &[SdpBlock],
    ) -> Result<BTreeMap<(usize, usize, usize), f64>, SdpaError> {
        let offsets = blocks
            .iter()
            .scan(0, |offset, block| {
                let start = *offset;
                *offset += block.size();
                Some(start)
            })
            .collect::<Vec<_>>();
        let mut entries = BTreeMap::new();
        while let Some(token) = self.next() {
            let line = self.line;
            let matrix = token
                .parse::<usize>()
                .ok()
                .filter(|&i| i <= equalities)
                .ok_or_else(|| self.error("an in-range matrix index"))?;
            let block = self.index(blocks.len(), "an in-range block index")?;
            let size = blocks[block].size();
            let row = self.index(size, "an in-range row index")?;
            let col = self.index(size, "an in-range column index")?;
            if matches!(blocks[block], SdpBlock::Diagonal(_)) && row != col {
                return Err(self.error("a diagonal coordinate in a diagonal block"));
            }
            let offset = offsets[block];
            let key = (matrix, offset + row.min(col), offset + row.max(col));
            let Entry::Vacant(slot) = entries.entry(key) else {
                return Err(SdpaError::DuplicateEntry { line });
            };
            slot.insert(-self.finite_number("a finite matrix coefficient")?);
        }
        Ok(entries)
    }

    fn block(&mut self) -> Result<SdpBlock, SdpaError> {
        let expected = "a nonzero signed block size within the dense limit";
        let size: isize = self.number(expected)?;
        match size.unsigned_abs() {
            0 => Err(self.error(expected)),
            n if n > MAX_DIMENSION => Err(self.error(expected)),
            n if size < 0 => Ok(SdpBlock::Diagonal(n)),
            n => Ok(SdpBlock::Dense(n)),
        }
    }

    fn index(&mut self, limit: usize, expected: &'static str) -> Result<usize, SdpaError> {
        let i: usize = self.number(expected)?;
        i.checked_sub(1)
            .filter(|&i| i < limit)
            .ok_or_else(|| self.error(expected))
    }

    fn finite_number(&mut self, expected: &'static str) -> Result<f64, SdpaError> {
        self.next()
            .and_then(finite_number)
            .ok_or_else(|| self.error(expected))
    }

    fn number<T: FromStr>(&mut self, expected: &'static str) -> Result<T, SdpaError> {
        self.next()
            .and_then(|token| token.parse().ok())
            .ok_or_else(|| self.error(expected))
    }

    fn next(&mut self) -> Option<&'a str> {
        let (line, token) = self.tokens.next()?;
        self.line = line;
        Some(token)
    }

    fn error(&self, expected: &'static str) -> SdpaError {
        SdpaError::Sparse {
            line: self.line,
            expected,
        }
    }
}

struct SolutionReport<'a>(BTreeMap<&'static str, &'a str>);

impl<'a> SolutionReport<'a> {
    fn parse(text: &'a str) -> Result<Self, SdpaError> {
        let mut fields = BTreeMap::new();
        let mut tail = text;
        for line in text.split_inclusive('\n') {
            let rest = tail;
            tail = &tail[line.len()..];
            let Some((name, _)) = line.split_once('=') else {
                continue;
            };
            let field = match name.trim() {
                "phase.value" => "phase.value",
                "Iteration" => "Iteration",
                "objValPrimal" => "objValPrimal",
                "objValDual" => "objValDual",
                "gap" => "gap",
                "p.feas.error" => "p.feas.error",
                "d.feas.error" => "d.feas.error",
                "xVec" => "xVec",
                "xMat" => "xMat",
                "yMat" => "yMat",
                _ => continue,
            };
            if fields.insert(field, &rest[name.len() + 1..]).is_some() {
                return Err(SdpaError::SolutionField(field));
            }
        }
        Ok(Self(fields))
    }

    fn braced(&self, field: &'static str) -> Result<Braced<'a>, SdpaError> {
        Ok(Braced {
            field,
            rest: self.tail(field)?,
        })
    }

    fn nonnegative(&self, field: &'static str) -> Result<f64, SdpaError> {
        let value = self.number(field)?;
        if value < 0.0 {
            return Err(SdpaError::SolutionField(field));
        }
        Ok(value)
    }

    fn number(&self, field: &'static str) -> Result<f64, SdpaError> {
        finite_number(self.scalar(field)?).ok_or(SdpaError::SolutionField(field))
    }

    fn scalar(&self, field: &'static str) -> Result<&'a str, SdpaError> {
        self.tail(field)?
            .lines()
            .next()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or(SdpaError::SolutionField(field))
    }

    fn tail(&self, field: &'static str) -> Result<&'a str, SdpaError> {
        self.0
            .get(field)
            .copied()
            .ok_or(SdpaError::SolutionField(field))
    }
}

struct Braced<'a> {
    field: &'static str,
    rest: &'a str,
}

impl Braced<'_> {
    fn matrix(mut self) -> Result<(Vec<SdpBlock>, Vec<f64>), SdpaError> {
        let mut dimension = 0;
        let blocks = self.list(MAX_DIMENSION, |reader| {
            let block = reader.matrix_block(MAX_DIMENSION - dimension)?;
            dimension += block.layout().size();
            Ok(block)
        })?;
        self.finish()?;
        if dimension == 0 {
            return Err(self.error());
        }
        let mut matrix = scaled_identity(dimension, 0.);
        let mut layout = Vec::with_capacity(blocks.len());
        let mut offset = 0;
        for block in blocks {
            let shape = block.layout();
            layout.push(shape);
            match block {
                ReportedBlock::Dense(rows) => {
                    for (i, row) in rows.into_iter().enumerate() {
                        for (j, value) in row.into_iter().enumerate() {
                            matrix[(offset + i, offset + j)] = value;
                        }
                    }
                }
                ReportedBlock::Diagonal(values) => {
                    for (i, value) in values.into_iter().enumerate() {
                        matrix[(offset + i, offset + i)] = value;
                    }
                }
            }
            offset += shape.size();
        }
        Ok((layout, matrix.into_entries()))
    }

    fn matrix_block(&mut self, limit: usize) -> Result<ReportedBlock, SdpaError> {
        if !self.rest.trim_start().starts_with('{') {
            return Err(self.error());
        }
        let inside = &self.rest.trim_start()[1..];
        if inside.trim_start().starts_with('{') {
            let rows = self.list(limit, |reader| reader.vector(limit))?;
            if rows.iter().any(|row| row.len() != rows.len()) {
                return Err(self.error());
            }
            Ok(ReportedBlock::Dense(rows))
        } else {
            let values = self.vector(limit)?;
            if values.is_empty() {
                return Err(self.error());
            }
            Ok(ReportedBlock::Diagonal(values))
        }
    }

    fn values(mut self, limit: usize) -> Result<Vec<f64>, SdpaError> {
        let values = self.vector(limit)?;
        self.finish()?;
        Ok(values)
    }

    fn vector(&mut self, limit: usize) -> Result<Vec<f64>, SdpaError> {
        self.list(limit, |reader| {
            let rest = reader.rest.trim_start();
            let end = rest
                .find(|c: char| c.is_whitespace() || matches!(c, ',' | '}'))
                .unwrap_or(rest.len());
            let (token, tail) = rest.split_at(end);
            reader.rest = tail;
            finite_number(token).ok_or_else(|| reader.error())
        })
    }

    fn list<T>(
        &mut self,
        limit: usize,
        mut item: impl FnMut(&mut Self) -> Result<T, SdpaError>,
    ) -> Result<Vec<T>, SdpaError> {
        if !self.consume('{') {
            return Err(self.error());
        }
        let mut values = Vec::new();
        while !self.consume('}') {
            if values.len() == limit {
                return Err(self.error());
            }
            values.push(item(self)?);
            self.consume(',');
        }
        Ok(values)
    }

    fn consume(&mut self, symbol: char) -> bool {
        self.rest = self.rest.trim_start();
        if let Some(rest) = self.rest.strip_prefix(symbol) {
            self.rest = rest;
            true
        } else {
            false
        }
    }

    fn finish(&self) -> Result<(), SdpaError> {
        if self
            .rest
            .lines()
            .next()
            .is_some_and(|line| !line.trim().is_empty())
        {
            return Err(self.error());
        }
        Ok(())
    }

    fn error(&self) -> SdpaError {
        SdpaError::SolutionField(self.field)
    }
}

enum ReportedBlock {
    Dense(Vec<Vec<f64>>),
    Diagonal(Vec<f64>),
}

impl ReportedBlock {
    fn layout(&self) -> SdpBlock {
        match self {
            Self::Dense(rows) => SdpBlock::Dense(rows.len()),
            Self::Diagonal(values) => SdpBlock::Diagonal(values.len()),
        }
    }
}

fn finite_number(text: &str) -> Option<f64> {
    text.parse::<f64>().ok().filter(|value| value.is_finite())
}
