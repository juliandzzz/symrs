//! Untrusted numerical LP hints. Exact simplex reconstructs both sides of the
//! certificate from the original rational data; no reported objective or status
//! participates in an exact decision.

use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::PathBuf;
use std::process::Command;
use std::time::Duration;

use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};
use thiserror::Error;

use super::solver_process::{self, ProcessError, Workspace};
use super::{
    LinearProgramError, LinearProgramLimits, LinearProgramOutcome, StandardFormLinearProgram,
    simplex,
};

/// A numerical proposal for `max cᵀx, Ax = b, x >= 0`. Empty vectors are absent.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LpHint {
    /// Zero-based decision columns, not row slacks or artificial columns.
    pub basis: Vec<usize>,
    /// Approximate nonnegative column values, in original order.
    pub primal: Vec<f64>,
    /// Approximate equality multipliers in the convention `Aᵀy >= c`.
    pub dual: Vec<f64>,
}

/// Numerical backend errors are advisory except for caller cancellation.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum OracleError {
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    #[error(transparent)]
    Process(#[from] ProcessError),
    #[error("solver file I/O: {0}")]
    Io(#[from] io::Error),
    #[error("invalid numerical solver data: {0}")]
    InvalidData(&'static str),
    #[error("numerical solver provided no usable solution")]
    NoSolution,
    #[error("numerical representation exceeds addressable storage")]
    Capacity(#[from] std::collections::TryReserveError),
    #[error("cannot allocate numerical model JSON")]
    Encoding(#[from] std::fmt::Error),
}

/// Supplies a starting point, never a proof. Call directly for backend diagnostics.
pub trait ExternalLpOracle {
    /// # Errors
    /// Returns a transport, cancellation, or numerical error instead of a hint.
    fn suggest(&self, problem: &StandardFormLinearProgram) -> Result<LpHint, OracleError>;
}

impl StandardFormLinearProgram {
    /// Equality rows in original column order.
    #[must_use]
    pub fn matrix(&self) -> &[Vec<BigRational>] {
        &self.matrix
    }

    /// Equality right-hand sides, including their original signs.
    #[must_use]
    pub fn rhs(&self) -> &[BigRational] {
        &self.rhs
    }

    /// Maximization costs.
    #[must_use]
    pub fn objective(&self) -> &[BigRational] {
        &self.objective
    }
}

/// Reconstructs `B⁻¹b` and `B⁻ᵀc_B` with the fraction-free warm start. A
/// feasible, dual-feasible basis needs zero search pivots; otherwise exact
/// simplex continues from that same factorization. The ordinary verifier
/// checks primal feasibility, dual feasibility and equality of objectives.
/// Missing or malformed proposals fall back to the exact solver.
///
/// # Errors
/// Returns cancellation or a failure of the exact solver, including caller limits.
pub fn solve_with_oracle(
    problem: &StandardFormLinearProgram,
    oracle: &dyn ExternalLpOracle,
    limits: LinearProgramLimits,
) -> Result<LinearProgramOutcome, LinearProgramError> {
    problem.check_limits(limits)?;
    LpHint::or_cold(oracle.suggest(problem))?.solve(problem, limits)
}

impl LpHint {
    pub(in crate::math::solving) fn solve(
        self,
        problem: &StandardFormLinearProgram,
        limits: LinearProgramLimits,
    ) -> Result<LinearProgramOutcome, LinearProgramError> {
        crate::check_cancelled()?;
        let order = self.column_order(problem)?;
        let start = (!order.is_empty()).then_some(order.as_slice());
        Ok(problem.solve_ordered(start, limits)?.0)
    }

    pub(in crate::math::solving) fn or_cold(
        result: Result<Self, OracleError>,
    ) -> Result<Self, crate::Cancelled> {
        match result {
            Ok(hint) => Ok(hint),
            Err(OracleError::Cancelled(e) | OracleError::Process(ProcessError::Cancelled(e))) => {
                Err(e)
            }
            Err(error) => {
                tracing::debug!(%error, "external hint unavailable; using exact solver");
                Ok(Self::default())
            }
        }
    }

    fn column_order(self, lp: &StandardFormLinearProgram) -> Result<Vec<usize>, crate::Cancelled> {
        let n = lp.variable_count();
        let m = lp.constraint_count();
        if !self.basis.is_empty() && simplex::validate_initial_basis(&self.basis, n, m).is_ok() {
            return Ok(self.basis);
        }
        let primal = self.primal.len() == n && self.primal.iter().all(|v| v.is_finite());
        let dual = self.dual.len() == m && self.dual.iter().all(|v| v.is_finite());
        if m == 0 || !(primal || dual) {
            return Ok(Vec::new());
        }

        // Positive primal support comes first. At a degenerate vertex also
        // prefer columns tight in the dual; dependence is decided exactly by
        // the installer, not by a floating rank test or an epsilon cutoff.
        let mut scores = Vec::with_capacity(n);
        for j in 0..n {
            crate::check_cancelled()?;
            let value = if primal { self.primal[j].max(0.0) } else { 0.0 };
            let slack = if dual {
                let mut residual = -lp.objective[j].to_f64().unwrap_or(f64::NAN);
                for (row, y) in lp.matrix.iter().zip(&self.dual) {
                    crate::check_cancelled()?;
                    if !row[j].is_zero() {
                        residual += row[j].to_f64().unwrap_or(f64::NAN) * y;
                    }
                }
                if residual.is_finite() {
                    residual.abs()
                } else {
                    f64::INFINITY
                }
            } else {
                0.0
            };
            scores.push((value - slack, j));
        }
        scores.sort_unstable_by(|(a, i), (b, j)| b.total_cmp(a).then(i.cmp(j)));
        Ok(scores.into_iter().map(|(_, j)| j).collect())
    }
}

/// Command-line HiGHS backend for LPs and MILPs. The timeout covers the child
/// process, not the subsequent exact certification.
#[derive(Clone, Debug)]
pub struct HighsBackend {
    executable: PathBuf,
    timeout: Duration,
}

impl ExternalLpOracle for HighsBackend {
    fn suggest(&self, problem: &StandardFormLinearProgram) -> Result<LpHint, OracleError> {
        self.run(problem, None)
    }
}

impl HighsBackend {
    #[must_use]
    pub fn new(executable: impl Into<PathBuf>, timeout: Duration) -> Self {
        Self {
            executable: executable.into(),
            timeout,
        }
    }

    pub(in crate::math::solving) fn run(
        &self,
        problem: &StandardFormLinearProgram,
        integer: Option<&[bool]>,
    ) -> Result<LpHint, OracleError> {
        crate::check_cancelled()?;
        let workspace = Workspace::new()?;
        let input = workspace.path().join("model.mps");
        let output = workspace.path().join("result.sol");
        let mut file = BufWriter::new(File::create_new(&input)?);
        Self::write_mps(problem, integer, &mut file)?;
        file.flush()?;
        drop(file);
        let mut command = Command::new(&self.executable);
        command
            .arg("--model_file")
            .arg(input)
            .arg("--solution_file")
            .arg(&output);
        if !solver_process::run(&mut command, &[], self.timeout)?
            .status
            .success()
        {
            return Err(OracleError::NoSolution);
        }
        Self::parse_solution(problem, &fs::read_to_string(output)?)
    }

    /// Writes free MPS for HiGHS. Minimize `-cᵀx` with equality rows, default
    /// nonnegative bounds and general (not binary) integer columns marked `LI`.
    ///
    /// # Errors
    /// Returns I/O, cancellation, dimension or numerical conversion errors.
    pub fn write_mps(
        problem: &StandardFormLinearProgram,
        integer: Option<&[bool]>,
        out: &mut impl Write,
    ) -> Result<(), OracleError> {
        crate::check_cancelled()?;
        if integer.is_some_and(|mask| mask.len() != problem.variable_count()) {
            return Err(OracleError::InvalidData("integrality mask length"));
        }
        writeln!(out, "NAME SYMRS\nOBJSENSE\n MIN\nROWS\n N OBJ")?;
        for i in 0..problem.constraint_count() {
            crate::check_cancelled()?;
            writeln!(out, " E R{i}")?;
        }
        writeln!(out, "COLUMNS")?;
        for (j, cost) in problem.objective.iter().enumerate() {
            crate::check_cancelled()?;
            // Even a zero column must keep its name and position.
            writeln!(out, " X{j} OBJ {:e}", -numeric(cost)?)?;
            for (i, row) in problem.matrix.iter().enumerate() {
                crate::check_cancelled()?;
                if !row[j].is_zero() {
                    writeln!(out, " X{j} R{i} {:e}", numeric(&row[j])?)?;
                }
            }
        }
        writeln!(out, "RHS")?;
        for (i, b) in problem.rhs.iter().enumerate() {
            crate::check_cancelled()?;
            writeln!(out, " RHS1 R{i} {:e}", numeric(b)?)?;
        }
        if let Some(mask) = integer {
            writeln!(out, "BOUNDS")?;
            for (j, &is_integer) in mask.iter().enumerate() {
                crate::check_cancelled()?;
                if is_integer {
                    writeln!(out, " LI BND X{j} 0")?;
                }
            }
        }
        writeln!(out, "ENDATA")?;
        Ok(())
    }

    /// Reads the raw `.sol` sections, keyed by the exported names. HiGHS row
    /// prices for minimization have the opposite sign from our upper bounds.
    ///
    /// # Errors
    /// Rejects missing primal data, incomplete vectors, repeated or unknown
    /// names, mismatched sizes and nonfinite numbers.
    pub fn parse_solution(
        problem: &StandardFormLinearProgram,
        report: &str,
    ) -> Result<LpHint, OracleError> {
        crate::check_cancelled()?;
        let mut lines = report
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .skip_while(|line| *line != "# Primal solution values")
            .peekable();
        let primal = highs_section(&mut lines, "# Primal solution values", problem)?
            .columns
            .ok_or(OracleError::NoSolution)?;
        let mut dual = highs_section(&mut lines, "# Dual solution values", problem)?.rows;
        let basis = highs_section(&mut lines, "# Basis", problem)?;
        if lines.next().is_some() {
            return Err(OracleError::InvalidData(
                "unexpected record after HiGHS vector",
            ));
        }
        for y in &mut dual {
            *y = -*y;
        }
        let mut columns = Vec::new();
        if basis.valid {
            let statuses = basis.columns.ok_or(OracleError::NoSolution)?;
            columns.try_reserve_exact(problem.constraint_count().min(statuses.len()))?;
            for (j, status) in statuses.into_iter().enumerate() {
                if status == 1.0 {
                    if columns.len() == problem.constraint_count() {
                        return Err(OracleError::InvalidData("too many basic columns"));
                    }
                    columns.push(j);
                }
            }
        }
        Ok(LpHint {
            basis: columns,
            primal,
            dual,
        })
    }
}

#[derive(Default)]
struct HighsSection {
    columns: Option<Vec<f64>>,
    rows: Vec<f64>,
    valid: bool,
}

// Consume only the next section, never scan past extra records in a vector.
// Even unused rows and reduced costs must respect their declared sizes.
fn highs_section<'a>(
    lines: &mut std::iter::Peekable<impl Iterator<Item = &'a str>>,
    header: &str,
    problem: &StandardFormLinearProgram,
) -> Result<HighsSection, OracleError> {
    if lines.next_if_eq(&header).is_none() {
        return Ok(HighsSection::default());
    }
    let mut valid = false;
    while let Some(line) = lines.next_if(|line| !line.starts_with('#')) {
        crate::check_cancelled()?;
        valid |= line == "Valid";
    }
    let columns = highs_values(lines, "# Columns ", 'X', problem.variable_count())?;
    let rows = highs_values(lines, "# Rows ", 'R', problem.constraint_count())?.unwrap_or_default();
    Ok(HighsSection {
        columns,
        rows,
        valid,
    })
}

fn highs_values<'a>(
    lines: &mut std::iter::Peekable<impl Iterator<Item = &'a str>>,
    header: &str,
    prefix: char,
    count: usize,
) -> Result<Option<Vec<f64>>, OracleError> {
    let Some(size) = lines.peek().and_then(|line| line.strip_prefix(header)) else {
        return Ok(None);
    };
    if size.trim().parse::<usize>() != Ok(count) {
        return Err(OracleError::InvalidData("vector length"));
    }
    lines.next();
    let mut values = Vec::new();
    values.try_reserve_exact(count)?;
    values.resize(count, f64::NAN);
    for _ in 0..count {
        crate::check_cancelled()?;
        let mut fields = lines
            .next()
            .ok_or(OracleError::InvalidData("short vector"))?
            .split_whitespace();
        let slot = fields
            .next()
            .and_then(|s| s.strip_prefix(prefix))
            .and_then(|s| s.parse::<usize>().ok())
            .and_then(|i| values.get_mut(i))
            .ok_or(OracleError::InvalidData("unknown name"))?;
        let value = fields
            .next()
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .ok_or(OracleError::InvalidData("invalid value"))?;
        if fields.next().is_some() || !slot.is_nan() {
            return Err(OracleError::InvalidData("duplicate or malformed entry"));
        }
        *slot = value;
    }
    Ok(Some(values))
}

fn numeric(value: &BigRational) -> Result<f64, OracleError> {
    value
        .to_f64()
        .filter(|v| v.is_finite() && (*v != 0.0 || value.is_zero()))
        .ok_or(OracleError::InvalidData(
            "coefficient outside floating range",
        ))
}

/// Passes Clarabel problem JSON to a callback returning an untrusted hint.
/// The model has `P = 0`, `q = -c`, CSC constraints `[A; -I]`, right-hand side
/// `[b; 0]`, and a zero cone followed by a nonnegative cone. Return `x` and
/// either the equality multipliers or the full Clarabel `z` in [`LpHint`].
#[derive(Clone, Debug)]
pub struct ClarabelJsonBackend<F>(pub F);

impl<F> ExternalLpOracle for ClarabelJsonBackend<F>
where
    F: Fn(&str) -> Result<LpHint, OracleError>,
{
    fn suggest(&self, problem: &StandardFormLinearProgram) -> Result<LpHint, OracleError> {
        let json = clarabel_json(problem)?;
        let mut hint = (self.0)(&json.0)?;
        if hint.dual.len().checked_sub(problem.variable_count()) == Some(problem.constraint_count())
        {
            hint.dual.truncate(problem.constraint_count());
        }
        Ok(hint)
    }
}

fn clarabel_json(lp: &StandardFormLinearProgram) -> Result<Json, OracleError> {
    use std::fmt::Write;
    crate::check_cancelled()?;
    let n = lp.variable_count();
    let m = lp.constraint_count();
    let rows = m
        .checked_add(n)
        .ok_or(OracleError::InvalidData("cone dimension"))?;
    let mut pointers = Vec::new();
    pointers.try_reserve_exact(
        n.checked_add(1)
            .ok_or(OracleError::InvalidData("column count"))?,
    )?;
    pointers.push(0);
    let mut entries = Vec::new();
    for j in 0..n {
        crate::check_cancelled()?;
        for (i, row) in lp.matrix.iter().enumerate() {
            crate::check_cancelled()?;
            if !row[j].is_zero() {
                entries.try_reserve(1)?;
                entries.push((i, numeric(&row[j])?));
            }
        }
        entries.try_reserve(1)?;
        entries.push((m + j, -1.0));
        pointers.push(entries.len());
    }
    let mut json = Json(String::new());
    write!(json, r#"{{"P":{{"m":{n},"n":{n},"colptr":"#)?;
    json.array(pointers.iter().map(|_| Ok(0)))?;
    json.write_str(r#","rowval":[],"nzval":[]},"q":"#)?;
    json.array(lp.objective.iter().map(|v| numeric(v).map(|c| -c)))?;
    write!(json, r#","A":{{"m":{rows},"n":{n},"colptr":"#)?;
    json.array(pointers.into_iter().map(Ok))?;
    json.write_str(r#","rowval":"#)?;
    json.array(entries.iter().map(|&(i, _)| Ok(i)))?;
    json.write_str(r#","nzval":"#)?;
    json.array(entries.into_iter().map(|(_, v)| Ok(v)))?;
    json.write_str(r#"},"b":"#)?;
    json.array(lp.rhs.iter().map(numeric).chain((0..n).map(|_| Ok(0.0))))?;
    write!(
        json,
        r#","cones":[{{"ZeroConeT":{m}}},{{"NonnegativeConeT":{n}}}]}}"#
    )?;
    Ok(json)
}

struct Json(String);

impl std::fmt::Write for Json {
    fn write_str(&mut self, text: &str) -> std::fmt::Result {
        self.0
            .try_reserve(text.len())
            .map_err(|_| std::fmt::Error)?;
        self.0.push_str(text);
        Ok(())
    }
}

impl Json {
    fn array<T: std::fmt::Display>(
        &mut self,
        values: impl Iterator<Item = Result<T, OracleError>>,
    ) -> Result<(), OracleError> {
        use std::fmt::Write;
        self.write_char('[')?;
        for (i, value) in values.enumerate() {
            crate::check_cancelled()?;
            if i != 0 {
                self.write_char(',')?;
            }
            write!(self, "{}", value?)?;
        }
        self.write_char(']')?;
        Ok(())
    }
}
