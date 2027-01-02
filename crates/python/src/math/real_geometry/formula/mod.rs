//! Exact first-order formula construction and native CAD entry points.

use std::borrow::Cow;
use std::collections::BTreeMap;

use num_rational::BigRational;
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::{PyDict, PyTuple},
};
use symrs::{
    Expr, Polynomial, RealAlgebraic, Symbol,
    real_geometry::{
        CadLimits, GeometryError,
        formula::{RealFormula, RelationOp},
    },
};
use symrs_verify::smt::SmtFormula;

use super::{
    RealGeometryLimits, build_cad_limits,
    sample::{PyRealAlgebraic, PyRealDecision},
};
use crate::{
    coerce as exact,
    core::{
        PyExpr,
        assumptions::symbol_declarations,
        latex::{inline_math, latex, symbol_latex},
    },
    support::symrs_error,
};

use symrs::math::solving::equations::semialgebraic::{self, MAX_CONSTRUCTION_DEPTH};

/// An immutable first-order formula over rational polynomials and real variables.
#[pyclass(frozen, name = "RealFormula", module = "symrs.real_geometry")]
pub(crate) struct PyRealFormula {
    formula: RealFormula,
    size: FormulaSize,
    domains: Domains,
}

#[pymethods]
impl PyRealFormula {
    fn _repr_latex_(&self) -> String {
        let body = if self.size.nodes > 512 {
            format!(r"\text{{Real formula ({} nodes)}}", self.size.nodes)
        } else {
            real_formula_latex(&self.scoped())
        };
        inline_math(&body)
    }

    fn __str__(&self) -> String {
        if self.size.nodes > 512 {
            format!("RealFormula({} nodes)", self.size.nodes)
        } else {
            self.scoped().to_string()
        }
    }

    fn __repr__(&self) -> String {
        format!("RealFormula({})", self.__str__())
    }

    /// Return the LaTeX representation of this real formula.
    fn to_latex(&self) -> String {
        real_formula_latex(&self.scoped())
    }

    /// Compare an exact semialgebraic expression to zero.
    #[staticmethod]
    fn atom(polynomial: &Bound<'_, PyAny>, relation: &str) -> PyResult<Self> {
        let relation = match relation {
            "==" => RelationOp::Eq,
            "!=" => RelationOp::Ne,
            "<" => RelationOp::Lt,
            "<=" => RelationOp::Le,
            ">" => RelationOp::Gt,
            ">=" => RelationOp::Ge,
            _ => {
                return Err(PyValueError::new_err(
                    "relation must be ==, !=, <, <=, >, or >=",
                ));
            }
        };
        Self::compare(
            polynomial.py(),
            exact::expr(polynomial)?,
            Expr::integer(0),
            relation,
        )
    }

    /// Construct the exact semialgebraic comparison `lhs == rhs`.
    #[staticmethod]
    #[pyo3(signature = (lhs, rhs=Expr::integer(0)), text_signature = "(lhs, rhs=0)")]
    fn eq(
        py: Python<'_>,
        #[pyo3(from_py_with = exact::expr)] lhs: Expr,
        #[pyo3(from_py_with = exact::expr)] rhs: Expr,
    ) -> PyResult<Self> {
        Self::compare(py, lhs, rhs, RelationOp::Eq)
    }

    /// Construct the exact polynomial comparison `lhs != rhs`.
    #[staticmethod]
    #[pyo3(signature = (lhs, rhs=Expr::integer(0)), text_signature = "(lhs, rhs=0)")]
    fn ne(
        py: Python<'_>,
        #[pyo3(from_py_with = exact::expr)] lhs: Expr,
        #[pyo3(from_py_with = exact::expr)] rhs: Expr,
    ) -> PyResult<Self> {
        Self::compare(py, lhs, rhs, RelationOp::Ne)
    }

    /// Construct the exact polynomial comparison `lhs < rhs`.
    #[staticmethod]
    #[pyo3(signature = (lhs, rhs=Expr::integer(0)), text_signature = "(lhs, rhs=0)")]
    fn lt(
        py: Python<'_>,
        #[pyo3(from_py_with = exact::expr)] lhs: Expr,
        #[pyo3(from_py_with = exact::expr)] rhs: Expr,
    ) -> PyResult<Self> {
        Self::compare(py, lhs, rhs, RelationOp::Lt)
    }

    /// Construct the exact polynomial comparison `lhs <= rhs`.
    #[staticmethod]
    #[pyo3(signature = (lhs, rhs=Expr::integer(0)), text_signature = "(lhs, rhs=0)")]
    fn le(
        py: Python<'_>,
        #[pyo3(from_py_with = exact::expr)] lhs: Expr,
        #[pyo3(from_py_with = exact::expr)] rhs: Expr,
    ) -> PyResult<Self> {
        Self::compare(py, lhs, rhs, RelationOp::Le)
    }

    /// Construct the exact polynomial comparison `lhs > rhs`.
    #[staticmethod]
    #[pyo3(signature = (lhs, rhs=Expr::integer(0)), text_signature = "(lhs, rhs=0)")]
    fn gt(
        py: Python<'_>,
        #[pyo3(from_py_with = exact::expr)] lhs: Expr,
        #[pyo3(from_py_with = exact::expr)] rhs: Expr,
    ) -> PyResult<Self> {
        Self::compare(py, lhs, rhs, RelationOp::Gt)
    }

    /// Construct the exact polynomial comparison `lhs >= rhs`.
    #[staticmethod]
    #[pyo3(signature = (lhs, rhs=Expr::integer(0)), text_signature = "(lhs, rhs=0)")]
    fn ge(
        py: Python<'_>,
        #[pyo3(from_py_with = exact::expr)] lhs: Expr,
        #[pyo3(from_py_with = exact::expr)] rhs: Expr,
    ) -> PyResult<Self> {
        Self::compare(py, lhs, rhs, RelationOp::Ge)
    }

    /// Construct a conjunction of zero or more formulas.
    #[staticmethod]
    #[pyo3(signature = (*formulas))]
    fn and_(formulas: &Bound<'_, PyTuple>) -> PyResult<Self> {
        Self::combine(formulas, RealFormula::And)
    }

    /// Construct a disjunction of zero or more formulas.
    #[staticmethod]
    #[pyo3(signature = (*formulas))]
    fn or_(formulas: &Bound<'_, PyTuple>) -> PyResult<Self> {
        Self::combine(formulas, RealFormula::Or)
    }

    /// Negate this formula.
    fn not_(&self) -> PyResult<Self> {
        self.enclose(RealFormula::Not)
    }

    fn __and__(&self, other: &Self) -> PyResult<Self> {
        Self::combine_formulas([self, other].into_iter(), RealFormula::And)
    }

    fn __or__(&self, other: &Self) -> PyResult<Self> {
        Self::combine_formulas([self, other].into_iter(), RealFormula::Or)
    }

    fn __invert__(&self) -> PyResult<Self> {
        self.not_()
    }

    /// Construct the implication `self => other`.
    fn implies(&self, other: &Self) -> PyResult<Self> {
        let size = FormulaSize::branch([self.size, other.size]);
        self.connect(other, size, || self.implication(other))
    }

    /// Construct a formula true exactly when both operands agree.
    fn iff(&self, other: &Self) -> PyResult<Self> {
        let implication = FormulaSize::branch([self.size, other.size]);
        let size = FormulaSize::branch([implication; 2]);
        self.connect(other, size, || {
            RealFormula::And(vec![self.implication(other), other.implication(self)])
        })
    }

    /// Bind one variable by an existential real quantifier.
    #[staticmethod]
    fn exists(variable: &Bound<'_, PyAny>, formula: &Self) -> PyResult<Self> {
        formula.quantify(variable, false)
    }

    /// Bind one variable by a universal real quantifier.
    #[staticmethod]
    fn forall(variable: &Bound<'_, PyAny>, formula: &Self) -> PyResult<Self> {
        formula.quantify(variable, true)
    }

    /// Decide a closed real formula, optionally returning a decisive sample path.
    #[pyo3(signature = (*, max_cells=None, max_steps=None, max_sylvester_dimension=None, limits=None))]
    pub(super) fn decide(
        &self,
        py: Python<'_>,
        max_cells: Option<usize>,
        max_steps: Option<usize>,
        max_sylvester_dimension: Option<usize>,
        limits: Option<&RealGeometryLimits>,
    ) -> PyResult<PyRealDecision> {
        let limits = build_cad_limits(max_cells, max_steps, max_sylvester_dimension, limits);
        py.detach(|| self.scoped().decide_with_limits(limits))
            .map(PyRealDecision::from)
            .map_err(symrs_error)
    }

    /// Return an equivalent quantifier-free formula over the real numbers.
    #[pyo3(signature = (*, max_cells=None, max_steps=None, max_sylvester_dimension=None, limits=None))]
    pub(super) fn eliminate_quantifiers(
        &self,
        py: Python<'_>,
        max_cells: Option<usize>,
        max_steps: Option<usize>,
        max_sylvester_dimension: Option<usize>,
        limits: Option<&RealGeometryLimits>,
    ) -> PyResult<Self> {
        let limits = build_cad_limits(max_cells, max_steps, max_sylvester_dimension, limits);
        py.detach(|| {
            self.scoped()
                .eliminate_quantifiers_with_limits(limits)
                .map(Self::from)
        })
        .map_err(symrs_error)
    }

    /// Names occurring outside a binding scope, in canonical order.
    #[getter]
    fn free_variables(&self, py: Python<'_>) -> Vec<String> {
        py.detach(|| {
            self.scoped()
                .free_variables()
                .iter()
                .map(|symbol| symbol.name().to_owned())
                .collect()
        })
    }

    /// Evaluate a quantifier-free formula at exact rational or algebraic coordinates.
    fn evaluate(&self, py: Python<'_>, sample: &Bound<'_, PyDict>) -> PyResult<bool> {
        let sample = sample
            .iter()
            .map(|(name, value)| {
                symrs::check_cancelled().map_err(symrs_error)?;
                let name = PyExpr::coerce_symbol(&name)?;
                let coordinate = match value.cast::<PyRealAlgebraic>() {
                    Ok(value) => Coordinate::Algebraic(value.get().0.clone()),
                    Err(_) => Coordinate::Rational(exact::rational(&value)?),
                };
                Ok((name, coordinate))
            })
            .collect::<PyResult<Vec<_>>>()?;
        py.detach(move || {
            let sample = sample
                .into_iter()
                .map(|(name, coordinate)| {
                    let value = match coordinate {
                        Coordinate::Algebraic(value) => value,
                        Coordinate::Rational(value) => RealAlgebraic::from_rational(value)?,
                    };
                    Ok((name, value))
                })
                .collect::<Result<Vec<_>, symrs::math::RealAlgebraicError>>()?;
            self.scoped().evaluate(&sample, CadLimits::default())
        })
        .map_err(symrs_error)
    }

    fn __bool__(&self) -> PyResult<bool> {
        match self.scoped().as_ref() {
            RealFormula::True => Ok(true),
            RealFormula::False => Ok(false),
            _ => Err(PyTypeError::new_err(
                "a symbolic RealFormula has no implicit truth value; evaluate it or decide a closed sentence",
            )),
        }
    }
}

impl From<RealFormula> for PyRealFormula {
    fn from(formula: RealFormula) -> Self {
        let size = FormulaSize::of(&formula);
        Self {
            formula,
            size,
            domains: Domains::default(),
        }
    }
}

impl PyRealFormula {
    pub(crate) fn to_smt_formula(&self) -> Result<SmtFormula, GeometryError> {
        SmtFormula::from_real_formula(&self.scoped())
    }

    fn compare(py: Python<'_>, lhs: Expr, rhs: Expr, relation: RelationOp) -> PyResult<Self> {
        py.detach(|| {
            let domains = Domains::read([&lhs, &rhs])?;
            let formula = semialgebraic::compare(&lhs, &rhs, relation).map_err(symrs_error)?;
            let size = FormulaSize::of(&formula);
            size.check_with_domains(domains.len())?;
            Ok(Self {
                formula,
                size,
                domains,
            })
        })
    }

    pub(crate) fn scoped(&self) -> Cow<'_, RealFormula> {
        if self.domains.len() == 0 {
            Cow::Borrowed(&self.formula)
        } else {
            Cow::Owned(RealFormula::And(
                self.domains
                    .guards()
                    .chain([self.formula.clone()])
                    .collect(),
            ))
        }
    }

    fn quantify(&self, variable: &Bound<'_, PyAny>, universal: bool) -> PyResult<Self> {
        let name = PyExpr::coerce_symbol(variable)?;
        let mut domains = self.domains.clone();
        if let Ok(expression) = variable.cast::<PyExpr>() {
            domains.merge(&Domains::read([&expression.get().inner])?);
        }
        let guard = domains.take_guard(&name);
        let body_size = if guard.is_some() {
            FormulaSize::branch([FormulaSize::LEAF, self.size])
        } else {
            self.size
        };
        let size = FormulaSize::branch([body_size]);
        size.check_with_domains(domains.len())?;
        let body = self.formula.clone();
        let formula = match (universal, guard) {
            (true, Some(guard)) => {
                RealFormula::forall(name, RealFormula::Implies(Box::new(guard), Box::new(body)))
            }
            (true, None) => RealFormula::forall(name, body),
            (false, Some(guard)) => RealFormula::exists(name, RealFormula::And(vec![guard, body])),
            (false, None) => RealFormula::exists(name, body),
        };
        Ok(Self {
            formula,
            size,
            domains,
        })
    }

    fn combine(
        formulas: &Bound<'_, PyTuple>,
        combine: impl FnOnce(Vec<RealFormula>) -> RealFormula,
    ) -> PyResult<Self> {
        let formulas = formulas
            .iter()
            .map(|formula| Ok(formula.cast_into::<Self>()?))
            .collect::<PyResult<Vec<_>>>()?;
        Self::combine_formulas(formulas.iter().map(Bound::get), combine)
    }

    fn combine_formulas<'a>(
        formulas: impl Iterator<Item = &'a Self> + Clone,
        combine: impl FnOnce(Vec<RealFormula>) -> RealFormula,
    ) -> PyResult<Self> {
        let mut domains = Domains::default();
        let size = FormulaSize::branch(formulas.clone().map(|operand| {
            domains.merge(&operand.domains);
            operand.size
        }));
        size.check_with_domains(domains.len())?;
        let formula = combine(formulas.map(|formula| formula.formula.clone()).collect());
        Ok(Self {
            formula,
            size,
            domains,
        })
    }

    fn enclose(&self, enclose: impl FnOnce(Box<RealFormula>) -> RealFormula) -> PyResult<Self> {
        let size = FormulaSize::branch([self.size]);
        size.check_with_domains(self.domains.len())?;
        Ok(Self {
            formula: enclose(Box::new(self.formula.clone())),
            size,
            domains: self.domains.clone(),
        })
    }

    fn connect(
        &self,
        other: &Self,
        size: FormulaSize,
        build: impl FnOnce() -> RealFormula,
    ) -> PyResult<Self> {
        let mut domains = self.domains.clone();
        domains.merge(&other.domains);
        size.check_with_domains(domains.len())?;
        Ok(Self {
            formula: build(),
            size,
            domains,
        })
    }

    fn implication(&self, other: &Self) -> RealFormula {
        RealFormula::Implies(
            Box::new(self.formula.clone()),
            Box::new(other.formula.clone()),
        )
    }
}

enum Coordinate {
    Algebraic(RealAlgebraic),
    Rational(BigRational),
}

#[derive(Clone, Default)]
struct Domains(BTreeMap<Symbol, Signs>);

impl Domains {
    fn read<'a>(expressions: impl IntoIterator<Item = &'a Expr>) -> PyResult<Self> {
        let declarations =
            symbol_declarations(expressions.into_iter().map(Expr::domain_conditions))?;
        let mut domains = Self::default();
        for (name, flags) in declarations {
            symrs::check_cancelled().map_err(symrs_error)?;
            let mut signs = Signs::ALL;
            for (flag, truth) in flags {
                let allowed = Signs::from_flag(&flag).ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "CAD does not support the symbol assumption {flag:?}"
                    ))
                })?;
                signs &= if truth { allowed } else { Signs::ALL ^ allowed };
            }
            if signs != Signs::ALL {
                domains.0.insert(Symbol::new(name), Signs(signs));
            }
        }
        Ok(domains)
    }

    fn merge(&mut self, other: &Self) {
        for (variable, &signs) in &other.0 {
            self.0
                .entry(variable.clone())
                .and_modify(|current| current.0 &= signs.0)
                .or_insert(signs);
        }
    }

    fn take_guard(&mut self, variable: &Symbol) -> Option<RealFormula> {
        self.0.remove(variable).map(|signs| signs.guard(variable))
    }

    fn guards(&self) -> impl Iterator<Item = RealFormula> + '_ {
        self.0.iter().map(|(variable, signs)| signs.guard(variable))
    }

    fn len(&self) -> usize {
        self.0.len()
    }
}

#[derive(Clone, Copy)]
struct Signs(u8);

impl Signs {
    const NEGATIVE: u8 = 0b001;
    const ZERO: u8 = 0b010;
    const POSITIVE: u8 = 0b100;
    const NONPOSITIVE: u8 = Self::NEGATIVE | Self::ZERO;
    const NONNEGATIVE: u8 = Self::POSITIVE | Self::ZERO;
    const NONZERO: u8 = Self::NEGATIVE | Self::POSITIVE;
    const ALL: u8 = Self::NONZERO | Self::ZERO;

    fn from_flag(flag: &str) -> Option<u8> {
        Some(match flag {
            "positive" => Self::POSITIVE,
            "negative" => Self::NEGATIVE,
            "nonnegative" => Self::NONNEGATIVE,
            "nonpositive" => Self::NONPOSITIVE,
            "nonzero" => Self::NONZERO,
            "real" => Self::ALL,
            _ => return None,
        })
    }

    fn guard(self, variable: &Symbol) -> RealFormula {
        let relation = match self.0 {
            Self::NEGATIVE => RelationOp::Lt,
            Self::ZERO => RelationOp::Eq,
            Self::POSITIVE => RelationOp::Gt,
            Self::NONPOSITIVE => RelationOp::Le,
            Self::NONNEGATIVE => RelationOp::Ge,
            Self::NONZERO => RelationOp::Ne,
            Self::ALL => return RealFormula::True,
            0 => return RealFormula::False,
            _ => unreachable!("sign mask has only three bits"),
        };
        let polynomial = Polynomial::from_expr(&Expr::symbol(variable.name()))
            .expect("a bare symbol is a polynomial");
        RealFormula::atom(polynomial, relation)
    }
}

const MAX_CONSTRUCTION_NODES: usize = 1_000_000;

#[derive(Clone, Copy)]
struct FormulaSize {
    depth: usize,
    nodes: usize,
}

impl FormulaSize {
    const LEAF: Self = Self { depth: 0, nodes: 1 };

    fn branch(children: impl IntoIterator<Item = Self>) -> Self {
        children.into_iter().fold(Self::LEAF, |size, child| Self {
            depth: size.depth.max(child.depth.saturating_add(1)),
            nodes: size.nodes.saturating_add(child.nodes),
        })
    }

    fn check_with_domains(self, conditions: usize) -> PyResult<()> {
        if conditions == 0 {
            self.check()
        } else {
            Self::branch([
                Self {
                    depth: 0,
                    nodes: conditions,
                },
                self,
            ])
            .check()
        }
    }

    fn check(self) -> PyResult<()> {
        symrs::check_cancelled().map_err(symrs_error)?;
        if self.depth > MAX_CONSTRUCTION_DEPTH {
            return Err(PyValueError::new_err(format!(
                "formula depth exceeds {MAX_CONSTRUCTION_DEPTH}"
            )));
        }
        if self.nodes > MAX_CONSTRUCTION_NODES {
            return Err(PyValueError::new_err(format!(
                "formula size exceeds {MAX_CONSTRUCTION_NODES} nodes"
            )));
        }
        Ok(())
    }

    fn of(formula: &RealFormula) -> Self {
        match formula {
            RealFormula::True | RealFormula::False | RealFormula::Atom(_) => Self::LEAF,
            RealFormula::Not(body)
            | RealFormula::Exists(_, body)
            | RealFormula::ForAll(_, body) => Self::branch([Self::of(body)]),
            RealFormula::And(children) | RealFormula::Or(children) => {
                Self::branch(children.iter().map(Self::of))
            }
            RealFormula::Implies(left, right) => Self::branch([Self::of(left), Self::of(right)]),
        }
    }
}

fn real_formula_latex(formula: &RealFormula) -> String {
    match formula {
        RealFormula::True => r"\top".to_owned(),
        RealFormula::False => r"\bot".to_owned(),
        RealFormula::Atom(constraint) => {
            let (polynomial, relation) = constraint.clone().into_parts();
            let relation = match relation {
                RelationOp::Eq => "=",
                RelationOp::Ne => r"\ne",
                RelationOp::Lt => "<",
                RelationOp::Le => r"\le",
                RelationOp::Gt => ">",
                RelationOp::Ge => r"\ge",
            };
            format!("{} {relation} 0", latex(&polynomial.to_expr()))
        }
        RealFormula::Not(inner) => format!(r"\neg\left({}\right)", real_formula_latex(inner)),
        RealFormula::And(parts) => connective_latex(parts, r" \land "),
        RealFormula::Or(parts) => connective_latex(parts, r" \lor "),
        RealFormula::Implies(left, right) => format!(
            r"\left({}\right) \Rightarrow \left({}\right)",
            real_formula_latex(left),
            real_formula_latex(right)
        ),
        RealFormula::Exists(symbol, inner) => format!(
            r"\exists {}\colon \left({}\right)",
            symbol_latex(symbol.name()),
            real_formula_latex(inner)
        ),
        RealFormula::ForAll(symbol, inner) => format!(
            r"\forall {}\colon \left({}\right)",
            symbol_latex(symbol.name()),
            real_formula_latex(inner)
        ),
    }
}

fn connective_latex(parts: &[RealFormula], operator: &str) -> String {
    parts
        .iter()
        .map(|part| format!(r"\left({}\right)", real_formula_latex(part)))
        .collect::<Vec<_>>()
        .join(operator)
}
