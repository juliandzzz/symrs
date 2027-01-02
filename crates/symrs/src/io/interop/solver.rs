//! Strict, in-memory JSON descriptors. Solver names and field sets identify the
//! wire format; no optimizer library, executable or expression evaluator is used.

use std::collections::BTreeSet;

use symrs_core::check_cancelled;

use crate::io::json::{Json, JsonCodec, JsonError, JsonError::Invalid};

type Result<T> = std::result::Result<T, JsonError>;

/// A checked HiGHS LP/QP, Clarabel conic QP or IPOPT NLP descriptor.
/// Sparse matrices use zero-based CSC (`m,n,colptr,rowval,nzval`); missing
/// lower/upper endpoints are null. Validation covers structure, not convexity,
/// derivative completeness or the semantics of opaque expression strings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SolverProblem {
    data: Json,
    solver: Solver,
    variables: usize,
    constraints: usize,
}

/// Finite, dimension-checked numerical report, **not** a certificate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SolverSolution(Json);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Solver {
    Highs,
    Clarabel,
    Ipopt,
}

impl SolverProblem {
    /// Parse and validate a problem. Unknown fields and duplicate indices fail closed.
    pub fn from_json(text: &str) -> Result<Self> {
        Self::new(Json::parse(text)?)
    }

    /// Check a constructed JSON descriptor without re-encoding it.
    pub fn new(data: Json) -> Result<Self> {
        let solver = Solver::read(&data)?;
        let (variables, constraints) = match solver {
            Solver::Highs => highs(&data)?,
            Solver::Clarabel => clarabel(&data)?,
            Solver::Ipopt => ipopt(&data)?,
        };
        if variables == 0 {
            return Err(Invalid("expected at least one decision variable"));
        }
        Ok(Self {
            data,
            solver,
            variables,
            constraints,
        })
    }

    /// Return the original checked descriptor without losing numeric tokens.
    pub fn descriptor(&self) -> &Json {
        &self.data
    }

    /// Write deterministic JSON in sorted key order.
    pub fn to_json(&self) -> Result<String> {
        self.data.stringify()
    }

    /// Read a finite candidate for this solver and shape. A matching shape does
    /// not establish model identity, feasibility, optimality or solver success.
    pub fn parse_solution(&self, text: &str) -> Result<SolverSolution> {
        let report = Json::parse(text)?;
        if Solver::read(&report)? != self.solver {
            return Err(Invalid("solution solver does not match the problem"));
        }
        let n = self.variables;
        let m = self.constraints;
        match self.solver {
            Solver::Highs => {
                let [_, status, x, g, z, y, obj] = report.fields([
                    "solver",
                    "status",
                    "col_value",
                    "row_value",
                    "col_dual",
                    "row_dual",
                    "objective_function_value",
                ])?;
                nonempty(status)?;
                candidate(x, y, obj, n, m)?;
                vector(g, m)?;
                vector(z, n)?;
            }
            Solver::Clarabel => {
                let [_, status, x, z, s, obj] =
                    report.fields(["solver", "status", "x", "z", "s", "obj_val"])?;
                nonempty(status)?;
                candidate(x, z, obj, n, m)?;
                vector(s, m)?;
            }
            Solver::Ipopt => {
                let [_, status, x, g, y, lo, hi, obj] = report.fields([
                    "solver", "status", "x", "g", "mult_g", "mult_x_L", "mult_x_U", "obj_val",
                ])?;
                i32::from_json_value(status)?;
                candidate(x, y, obj, n, m)?;
                vector(g, m)?;
                vector(lo, n)?;
                vector(hi, n)?;
            }
        }
        Ok(SolverSolution(report))
    }
}

impl SolverSolution {
    /// Access all checked fields, including the solver-specific status and duals.
    pub fn report(&self) -> &Json {
        &self.0
    }

    /// Write the report in deterministic key order.
    pub fn to_json(&self) -> Result<String> {
        self.0.stringify()
    }
}

impl Solver {
    fn read(value: &Json) -> Result<Self> {
        let Json::Object(fields) = value else {
            return Err(Invalid("expected a solver descriptor"));
        };
        match fields
            .get("solver")
            .ok_or(Invalid("missing solver name"))?
            .as_str()?
        {
            "highs" => Ok(Self::Highs),
            "clarabel" => Ok(Self::Clarabel),
            "ipopt" => Ok(Self::Ipopt),
            _ => Err(Invalid("unsupported solver")),
        }
    }
}

fn highs(data: &Json) -> Result<(usize, usize)> {
    let [_, cost, cols, rows, a, q] =
        data.fields(["solver", "col_cost", "col_bounds", "row_bounds", "A", "Q"])?;
    let n = bounds(cols)?;
    let m = bounds(rows)?;
    vector(cost, n)?;
    csc(a, m, n, Triangle::Full)?;
    if !matches!(q, Json::Null) {
        csc(q, n, n, Triangle::Lower)?;
    }
    Ok((n, m))
}

fn clarabel(data: &Json) -> Result<(usize, usize)> {
    let [_, p, q, a, b, cones] = data.fields(["solver", "P", "q", "A", "b", "cones"])?;
    let n = numbers(q)?;
    let m = numbers(b)?;
    csc(p, n, n, Triangle::Upper)?;
    csc(a, m, n, Triangle::Full)?;
    let mut remaining = m;
    for cone in cones.as_array()? {
        check_cancelled()?;
        remaining = remaining
            .checked_sub(cone_size(cone)?)
            .ok_or(Invalid("cone dimensions exceed row count"))?;
    }
    if remaining != 0 {
        return Err(Invalid("cones do not cover all constraint rows"));
    }
    Ok((n, m))
}

fn cone_size(cone: &Json) -> Result<usize> {
    if matches!(cone, Json::String(kind) if kind == "ExponentialConeT") {
        return Ok(3);
    }
    let Json::Object(fields) = cone else {
        return Err(Invalid("invalid Clarabel cone"));
    };
    let Some((kind, value)) = fields.first_key_value().filter(|_| fields.len() == 1) else {
        return Err(Invalid("expected a single cone tag"));
    };
    if kind == "PowerConeT" {
        let alpha = f64::from_json_value(value)?;
        return if alpha > 0.0 && alpha < 1.0 {
            Ok(3)
        } else {
            Err(Invalid("power cone exponent must be in (0,1)"))
        };
    }
    let size = usize::from_json_value(value)?;
    match kind.as_str() {
        "ZeroConeT" | "NonnegativeConeT" | "SecondOrderConeT" if size > 0 => Ok(size),
        "PSDTriangleConeT" if size > 0 => {
            let next = size
                .checked_add(1)
                .ok_or(Invalid("PSD dimension overflow"))?;
            let (left, right) = if size.is_multiple_of(2) {
                (size / 2, next)
            } else {
                (size, next / 2)
            };
            left.checked_mul(right)
                .ok_or(Invalid("PSD dimension overflow"))
        }
        _ => Err(Invalid("unsupported cone or invalid cone dimension")),
    }
}

fn ipopt(data: &Json) -> Result<(usize, usize)> {
    let [
        _,
        variables,
        objective,
        constraints,
        x_bounds,
        g_bounds,
        jac,
        hess,
        x0,
    ] = data.fields([
        "solver",
        "variables",
        "objective",
        "constraints",
        "x_bounds",
        "g_bounds",
        "jacobian",
        "hessian",
        "x0",
    ])?;
    let n = bounds(x_bounds)?;
    let m = bounds(g_bounds)?;
    let variables = variables.as_array()?;
    let constraints = constraints.as_array()?;
    if variables.len() != n || constraints.len() != m {
        return Err(Invalid("NLP bounds do not match model dimensions"));
    }
    let mut names = BTreeSet::new();
    for name in variables {
        check_cancelled()?;
        if !names.insert(nonempty(name)?) {
            return Err(Invalid("duplicate decision variable"));
        }
    }
    nonempty(objective)?;
    for expr in constraints {
        check_cancelled()?;
        nonempty(expr)?;
    }
    vector(x0, n)?;
    pattern(jac, m, n, Triangle::Full)?;
    pattern(hess, n, n, Triangle::Lower)?;
    Ok((n, m))
}

fn bounds(value: &Json) -> Result<usize> {
    let rows = value.as_array()?;
    for pair in rows {
        check_cancelled()?;
        let (lo, hi) = <(Option<f64>, Option<f64>)>::from_json_value(pair)?;
        if matches!((lo, hi), (Some(l), Some(h)) if l > h) {
            return Err(Invalid("lower bound exceeds upper bound"));
        }
    }
    Ok(rows.len())
}

#[derive(Clone, Copy)]
enum Triangle {
    Full,
    Lower,
    Upper,
}

impl Triangle {
    fn contains(self, row: usize, column: usize) -> bool {
        match self {
            Self::Full => true,
            Self::Lower => row >= column,
            Self::Upper => row <= column,
        }
    }
}

fn csc(value: &Json, rows: usize, cols: usize, triangle: Triangle) -> Result<()> {
    let [m, n, pointers, indices, values] =
        value.fields(["m", "n", "colptr", "rowval", "nzval"])?;
    let pointers = pointers.as_array()?;
    let indices = indices.as_array()?;
    if usize::from_json_value(m)? != rows
        || usize::from_json_value(n)? != cols
        || pointers.len().checked_sub(1) != Some(cols)
        || indices.len() != numbers(values)?
    {
        return Err(Invalid("CSC dimensions or storage lengths disagree"));
    }
    if usize::from_json_value(&pointers[0])? != 0 {
        return Err(Invalid("CSC column pointers must start at zero"));
    }
    let mut start = 0;
    for (col, pointer) in pointers[1..].iter().enumerate() {
        check_cancelled()?;
        let end = usize::from_json_value(pointer)?;
        let column = indices
            .get(start..end)
            .ok_or(Invalid("invalid CSC column pointer"))?;
        let mut previous = None;
        for index in column {
            check_cancelled()?;
            let row = usize::from_json_value(index)?;
            if row >= rows || !triangle.contains(row, col) || previous >= Some(row) {
                return Err(Invalid("unsorted, duplicate, or out-of-domain CSC row"));
            }
            previous = Some(row);
        }
        start = end;
    }
    if start != indices.len() {
        return Err(Invalid("unreferenced CSC entries"));
    }
    Ok(())
}

fn pattern(value: &Json, rows: usize, cols: usize, triangle: Triangle) -> Result<()> {
    let mut previous = None;
    for index in value.as_array()? {
        check_cancelled()?;
        let (i, j) = <(usize, usize)>::from_json_value(index)?;
        if i >= rows || j >= cols || !triangle.contains(i, j) || previous >= Some((i, j)) {
            return Err(Invalid("invalid or unordered derivative coordinate"));
        }
        previous = Some((i, j));
    }
    Ok(())
}

fn candidate(x: &Json, y: &Json, obj: &Json, n: usize, m: usize) -> Result<()> {
    vector(x, n)?;
    vector(y, m)?;
    f64::from_json_value(obj)?;
    Ok(())
}

fn vector(value: &Json, size: usize) -> Result<()> {
    if numbers(value)? != size {
        return Err(Invalid("wrong vector length"));
    }
    Ok(())
}

fn numbers(value: &Json) -> Result<usize> {
    let entries = value.as_array()?;
    for entry in entries {
        check_cancelled()?;
        f64::from_json_value(entry)?;
    }
    Ok(entries.len())
}

fn nonempty(value: &Json) -> Result<&str> {
    let text = value.as_str()?;
    if text.trim().is_empty() {
        return Err(Invalid("expected a nonempty string"));
    }
    Ok(text)
}
