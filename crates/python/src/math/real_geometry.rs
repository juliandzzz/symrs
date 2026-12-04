//! Exact ordered-real formulas, cylindrical decomposition, SOS, and Wu proofs.

use std::{cmp::Ordering, sync::Arc};

use num_rational::BigRational;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use symrs::real_geometry::{
    CadLimits, GeometryError,
    cad::{self, CadCell, CadCellKind, CadTree},
    formula::{RealFormula, RelationOp},
    qe::RealDecision,
    sos::{self, SosCertificate, SosDecomposition},
    sturm_habicht,
    wu::{self, CharacteristicSet, WuProofResult},
};
use symrs::{Expr, Polynomial, RealAlgebraic, Symbol};
use symrs_verify::smt::SmtFormula;

use crate::coerce as exact;
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex, rational_latex, symbol_latex};
use crate::display::{html, svg};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyRealFormula>()?;
    module.add_class::<PyRealAlgebraic>()?;
    module.add_class::<PyCadTree>()?;
    module.add_class::<PyCadCell>()?;
    module.add_class::<PyRealDecision>()?;
    module.add_class::<PySosCertificate>()?;
    module.add_class::<PySosDecomposition>()?;
    module.add_class::<PyCharacteristicSet>()?;
    module.add_class::<PyWuProofResult>()?;
    module.add_function(wrap_pyfunction!(sturm_habicht_count, module)?)?;
    module.add_function(wrap_pyfunction!(tarski_query, module)?)?;
    module.add_function(wrap_pyfunction!(
        cylindrical_algebraic_decomposition,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(decide_real_sentence, module)?)?;
    module.add_function(wrap_pyfunction!(eliminate_quantifiers, module)?)?;
    module.add_function(wrap_pyfunction!(verify_sos_certificate, module)?)?;
    module.add_function(wrap_pyfunction!(try_decompose_sos, module)?)?;
    module.add_function(wrap_pyfunction!(characteristic_set, module)?)?;
    module.add_function(wrap_pyfunction!(wu_prove_theorem, module)?)
}

// Match the native depth limit and minimum per-node work before cloning Python trees.
const MAX_CONSTRUCTION_DEPTH: usize = 256;
const MAX_CONSTRUCTION_NODES: usize = 1_000_000;

/// An immutable first-order formula over rational polynomials and real variables.
#[pyclass(frozen, name = "RealFormula", module = "symrs.real_geometry")]
pub(crate) struct PyRealFormula {
    formula: RealFormula,
    size: FormulaSize,
}

#[pymethods]
impl PyRealFormula {
    fn _repr_latex_(&self) -> String {
        let body = if self.size.nodes > 512 {
            format!(r"\text{{Real formula ({} nodes)}}", self.size.nodes)
        } else {
            real_formula_latex(&self.formula)
        };
        inline_math(&body)
    }

    fn __str__(&self) -> String {
        if self.size.nodes > 512 {
            format!("RealFormula({} nodes)", self.size.nodes)
        } else {
            self.formula.to_string()
        }
    }

    fn __repr__(&self) -> String {
        format!("RealFormula({})", self.__str__())
    }

    /// Return the LaTeX representation of this real formula.
    fn to_latex(&self) -> String {
        real_formula_latex(&self.formula)
    }

    /// Compare a rational polynomial to zero using ==, !=, <, <=, >, or >=.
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
        let formula = RealFormula::atom(exact::polynomial(polynomial)?, relation);
        Ok(Self::from(formula))
    }

    /// Construct the exact polynomial comparison `lhs == rhs`.
    #[staticmethod]
    #[pyo3(signature = (lhs, rhs=Expr::integer(0)), text_signature = "(lhs, rhs=0)")]
    fn eq(
        py: Python<'_>,
        #[pyo3(from_py_with = exact::expr)] lhs: Expr,
        #[pyo3(from_py_with = exact::expr)] rhs: Expr,
    ) -> PyResult<Self> {
        py.detach(|| RealFormula::expr_eq(&lhs, &rhs))
            .map(Self::from)
            .map_err(symrs_error)
    }

    /// Construct the exact polynomial comparison `lhs != rhs`.
    #[staticmethod]
    #[pyo3(signature = (lhs, rhs=Expr::integer(0)), text_signature = "(lhs, rhs=0)")]
    fn ne(
        py: Python<'_>,
        #[pyo3(from_py_with = exact::expr)] lhs: Expr,
        #[pyo3(from_py_with = exact::expr)] rhs: Expr,
    ) -> PyResult<Self> {
        py.detach(|| RealFormula::expr_ne(&lhs, &rhs))
            .map(Self::from)
            .map_err(symrs_error)
    }

    /// Construct the exact polynomial comparison `lhs < rhs`.
    #[staticmethod]
    #[pyo3(signature = (lhs, rhs=Expr::integer(0)), text_signature = "(lhs, rhs=0)")]
    fn lt(
        py: Python<'_>,
        #[pyo3(from_py_with = exact::expr)] lhs: Expr,
        #[pyo3(from_py_with = exact::expr)] rhs: Expr,
    ) -> PyResult<Self> {
        py.detach(|| RealFormula::expr_lt(&lhs, &rhs))
            .map(Self::from)
            .map_err(symrs_error)
    }

    /// Construct the exact polynomial comparison `lhs <= rhs`.
    #[staticmethod]
    #[pyo3(signature = (lhs, rhs=Expr::integer(0)), text_signature = "(lhs, rhs=0)")]
    fn le(
        py: Python<'_>,
        #[pyo3(from_py_with = exact::expr)] lhs: Expr,
        #[pyo3(from_py_with = exact::expr)] rhs: Expr,
    ) -> PyResult<Self> {
        py.detach(|| RealFormula::expr_le(&lhs, &rhs))
            .map(Self::from)
            .map_err(symrs_error)
    }

    /// Construct the exact polynomial comparison `lhs > rhs`.
    #[staticmethod]
    #[pyo3(signature = (lhs, rhs=Expr::integer(0)), text_signature = "(lhs, rhs=0)")]
    fn gt(
        py: Python<'_>,
        #[pyo3(from_py_with = exact::expr)] lhs: Expr,
        #[pyo3(from_py_with = exact::expr)] rhs: Expr,
    ) -> PyResult<Self> {
        py.detach(|| RealFormula::expr_gt(&lhs, &rhs))
            .map(Self::from)
            .map_err(symrs_error)
    }

    /// Construct the exact polynomial comparison `lhs >= rhs`.
    #[staticmethod]
    #[pyo3(signature = (lhs, rhs=Expr::integer(0)), text_signature = "(lhs, rhs=0)")]
    fn ge(
        py: Python<'_>,
        #[pyo3(from_py_with = exact::expr)] lhs: Expr,
        #[pyo3(from_py_with = exact::expr)] rhs: Expr,
    ) -> PyResult<Self> {
        py.detach(|| RealFormula::expr_ge(&lhs, &rhs))
            .map(Self::from)
            .map_err(symrs_error)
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
        let size = FormulaSize::branch([self.size, other.size]).check()?;
        Ok(Self {
            formula: self.implication(other),
            size,
        })
    }

    /// Construct a formula true exactly when both operands agree.
    fn iff(&self, other: &Self) -> PyResult<Self> {
        let implication = FormulaSize::branch([self.size, other.size]);
        let size = FormulaSize::branch([implication; 2]).check()?;
        Ok(Self {
            formula: RealFormula::And(vec![self.implication(other), other.implication(self)]),
            size,
        })
    }

    /// Bind one variable by an existential real quantifier.
    #[staticmethod]
    fn exists(variable: &Bound<'_, PyAny>, formula: &Self) -> PyResult<Self> {
        let variable = PyExpr::coerce_symbol(variable)?;
        formula.enclose(|body| RealFormula::Exists(variable, body))
    }

    /// Bind one variable by a universal real quantifier.
    #[staticmethod]
    fn forall(variable: &Bound<'_, PyAny>, formula: &Self) -> PyResult<Self> {
        let variable = PyExpr::coerce_symbol(variable)?;
        formula.enclose(|body| RealFormula::ForAll(variable, body))
    }

    /// Decide a closed real formula, optionally returning a decisive sample path.
    #[pyo3(signature = (*, max_cells=None, max_steps=None, max_sylvester_dimension=None))]
    fn decide(
        &self,
        py: Python<'_>,
        max_cells: Option<usize>,
        max_steps: Option<usize>,
        max_sylvester_dimension: Option<usize>,
    ) -> PyResult<PyRealDecision> {
        let limits = build_cad_limits(max_cells, max_steps, max_sylvester_dimension);
        py.detach(|| self.formula.decide_with_limits(limits))
            .map(PyRealDecision::from)
            .map_err(symrs_error)
    }

    /// Return an equivalent quantifier-free formula over the real numbers.
    #[pyo3(signature = (*, max_cells=None, max_steps=None, max_sylvester_dimension=None))]
    fn eliminate_quantifiers(
        &self,
        py: Python<'_>,
        max_cells: Option<usize>,
        max_steps: Option<usize>,
        max_sylvester_dimension: Option<usize>,
    ) -> PyResult<Self> {
        let limits = build_cad_limits(max_cells, max_steps, max_sylvester_dimension);
        py.detach(|| {
            self.formula
                .eliminate_quantifiers_with_limits(limits)
                .map(Self::from)
        })
        .map_err(symrs_error)
    }

    /// Names occurring outside a binding scope, in canonical order.
    #[getter]
    fn free_variables(&self, py: Python<'_>) -> Vec<String> {
        py.detach(|| {
            self.formula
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
                .collect::<Result<Vec<_>, symrs::RealAlgebraicError>>()?;
            self.formula.evaluate(&sample, CadLimits::default())
        })
        .map_err(symrs_error)
    }

    fn __bool__(&self) -> PyResult<bool> {
        match self.formula {
            RealFormula::True => Ok(true),
            RealFormula::False => Ok(false),
            _ => Err(PyTypeError::new_err(
                "a symbolic RealFormula has no implicit truth value; evaluate it or decide a closed sentence",
            )),
        }
    }
}

/// An exact real root with its defining polynomial and rational isolating interval.
#[pyclass(frozen, name = "RealAlgebraic", module = "symrs.real_geometry")]
pub(crate) struct PyRealAlgebraic(RealAlgebraic);

impl From<RealAlgebraic> for PyRealAlgebraic {
    fn from(value: RealAlgebraic) -> Self {
        Self(value)
    }
}

#[pymethods]
impl PyRealAlgebraic {
    fn _repr_latex_(&self) -> String {
        let polynomial = latex(&self.0.defining_polynomial().to_expr());
        let interval = self.0.isolating_interval();
        let lower = rational_latex(interval.lower());
        let upper = rational_latex(interval.upper());
        inline_math(&format!(
            r"\operatorname{{Root}}\left({polynomial},\, ({lower}, {upper})\right)"
        ))
    }

    /// Square-free univariate defining polynomial.
    #[getter]
    fn defining_polynomial(&self) -> PyExpr {
        PyExpr::from_expr(self.0.defining_polynomial().to_expr())
    }

    /// The two rational endpoints of an open interval isolating this root.
    #[getter]
    fn isolating_interval(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let interval = self.0.isolating_interval();
        Ok((
            exact::fraction(py, interval.lower())?,
            exact::fraction(py, interval.upper())?,
        ))
    }
}

/// A sign-invariant cylindrical tree with exact real algebraic sample points.
#[pyclass(frozen, name = "CadTree", module = "symrs.real_geometry")]
struct PyCadTree(Arc<CadTree>);

#[pymethods]
impl PyCadTree {
    fn _repr_html_(&self) -> String {
        let mut counts = vec![0usize; self.0.variable_order().len() + 1];
        let mut stack = vec![(self.0.root(), 0)];
        while let Some((cell, depth)) = stack.pop() {
            counts[depth] += 1;
            stack.extend(cell.children().iter().map(|child| (child, depth + 1)));
        }
        let rows = self
            .0
            .variable_order()
            .iter()
            .zip(&counts[1..])
            .enumerate()
            .map(|(i, (variable, count))| {
                vec![
                    (i + 1).to_string(),
                    variable.name().to_owned(),
                    count.to_string(),
                ]
            })
            .collect::<Vec<_>>();
        let summary = html::card(
            "Cylindrical algebraic decomposition",
            "Sign-invariant CAD tree",
            &[
                ("Coordinate levels", rows.len().to_string()),
                (
                    "Cells including root",
                    counts.iter().sum::<usize>().to_string(),
                ),
            ],
        );
        format!(
            "{summary}{}",
            html::table(&["Depth", "Variable", "Cells"], &rows)
        )
    }

    fn _repr_svg_(&self) -> Option<String> {
        let mut nodes = Vec::new();
        let mut work = vec![(self.0.root(), None)];
        while let Some((cell, parent)) = work.pop() {
            if nodes.len() + work.len() + cell.children().len() >= 64 {
                return None;
            }
            let index = nodes.len();
            nodes.push((
                format!("{} (dim {})", cad_kind(cell.kind()), cell.dimension()),
                parent,
            ));
            work.extend(
                cell.children()
                    .iter()
                    .rev()
                    .map(|child| (child, Some(index))),
            );
        }
        Some(svg::tree_svg("CAD tree", &nodes))
    }

    /// Variables in the given base-to-fiber order.
    #[getter]
    fn variable_order(&self) -> Vec<String> {
        self.0
            .variable_order()
            .iter()
            .map(|symbol| symbol.name().to_owned())
            .collect()
    }

    /// The root over zero coordinates.
    #[getter]
    fn root(&self) -> PyCadCell {
        PyCadCell {
            tree: Arc::clone(&self.0),
            path: Vec::new(),
        }
    }

    /// Enumerate cells at a coordinate depth in left-to-right stack order.
    fn cells_at(&self, py: Python<'_>, depth: usize) -> Vec<PyCadCell> {
        if depth > self.0.variable_order().len() {
            return Vec::new();
        }
        py.detach(|| {
            let mut cells = vec![self.root()];
            for _ in 0..depth {
                cells = cells.iter().flat_map(PyCadCell::children).collect();
            }
            cells
        })
    }
}

type Sample = Vec<(String, PyRealAlgebraic)>;

/// One connected cell of a cylindrical decomposition.
#[pyclass(frozen, name = "CadCell", module = "symrs.real_geometry")]
struct PyCadCell {
    tree: Arc<CadTree>,
    path: Vec<usize>,
}

#[pymethods]
impl PyCadCell {
    fn _repr_html_(&self) -> String {
        let cell = self.cell();
        let signs = cell
            .sign_table()
            .iter()
            .map(|sign| match sign {
                Some(Ordering::Less) => "−",
                Some(Ordering::Equal) => "0",
                Some(Ordering::Greater) => "+",
                None => "unknown",
            })
            .collect::<Vec<_>>()
            .join(", ");
        let card = html::card(
            "CAD cell",
            cad_kind(cell.kind()),
            &[
                ("Dimension", cell.dimension().to_string()),
                ("Children", cell.children().len().to_string()),
                ("Signs in input order", signs),
            ],
        );
        if cell.sample().is_empty() {
            card
        } else {
            format!("{card}{}", sample_table(cell.sample()))
        }
    }

    /// Whether this cell is a root, section, or sector.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.cell().kind() {
            CadCellKind::Root => "root",
            CadCellKind::Section => "section",
            CadCellKind::Sector => "sector",
        }
    }

    /// Geometric dimension, the number of sectors on the path from the root.
    #[getter]
    fn dimension(&self) -> usize {
        self.cell().dimension()
    }

    /// Certified sample coordinates in cylindrical order.
    #[getter]
    fn sample(&self) -> Sample {
        wrap_sample(self.cell().sample())
    }

    /// Signs (-1, 0, +1) of input polynomials, with None for unavailable signs.
    #[getter]
    fn signs(&self) -> Vec<Option<i8>> {
        self.cell()
            .sign_table()
            .iter()
            .map(|sign| {
                sign.map(|sign| match sign {
                    Ordering::Less => -1,
                    Ordering::Equal => 0,
                    Ordering::Greater => 1,
                })
            })
            .collect()
    }

    /// The cells of the next stack, from left to right.
    #[getter]
    fn children(&self) -> Vec<Self> {
        (0..self.cell().children().len())
            .map(|index| {
                let mut path = self.path.clone();
                path.push(index);
                Self {
                    tree: Arc::clone(&self.tree),
                    path,
                }
            })
            .collect()
    }
}

/// The exact truth of a real sentence and any decisive sample path.
#[pyclass(frozen, name = "RealDecision", module = "symrs.real_geometry")]
pub(crate) struct PyRealDecision(RealDecision);

impl From<RealDecision> for PyRealDecision {
    fn from(decision: RealDecision) -> Self {
        Self(decision)
    }
}

#[pymethods]
impl PyRealDecision {
    fn _repr_html_(&self) -> String {
        let (truth, tone, evidence_label) = if self.0.is_true() {
            ("True", html::Tone::Success, "Witness")
        } else {
            ("False", html::Tone::Caution, "Counterexample")
        };
        let card = html::card("Exact real decision", "Ordered real field", &[]);
        let badge = html::badge(truth, tone);
        if let Some(sample) = self.0.evidence() {
            format!(
                "{card}{badge}{}",
                html::details(evidence_label, &sample_table(sample))
            )
        } else {
            format!("{card}{badge}")
        }
    }

    /// Whether the sentence holds in the ordered real field.
    #[getter]
    fn is_true(&self) -> bool {
        self.0.is_true()
    }

    /// Whether the sentence is false in the ordered real field.
    #[getter]
    fn is_false(&self) -> bool {
        self.0.is_false()
    }

    /// Witness or counterexample path, if the outermost quantifier admits one.
    #[getter]
    fn evidence(&self) -> Option<Sample> {
        self.0.evidence().map(wrap_sample)
    }

    fn __bool__(&self) -> bool {
        self.is_true()
    }
}

type WeightedSquare = (Py<PyAny>, PyExpr);

/// A candidate rational Gram certificate on an explicitly ordered monomial basis.
#[pyclass(frozen, name = "SosCertificate", module = "symrs.real_geometry")]
struct PySosCertificate(SosCertificate);

#[pymethods]
impl PySosCertificate {
    fn _repr_html_(&self) -> String {
        html::card(
            "SOS certificate",
            "Candidate rational Gram form; verification is separate",
            &[("Basis size", self.0.basis_size().to_string())],
        )
    }

    /// Monomials are exponent vectors in variables order; gram is a square rational matrix.
    #[new]
    fn new(
        py: Python<'_>,
        variables: &Bound<'_, PyAny>,
        monomials: Vec<Vec<u32>>,
        gram: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let variables = exact::symbols(variables)?;
        let gram = gram
            .try_iter()?
            .map(|row| {
                row?.try_iter()?
                    .map(|value| exact::rational(&value?))
                    .collect::<PyResult<Vec<_>>>()
            })
            .collect::<PyResult<Vec<_>>>()?;
        py.detach(move || {
            SosCertificate::from_gram(variables, monomials, gram, CadLimits::default())
        })
        .map(Self)
        .map_err(symrs_error)
    }

    /// Number of monomials in the certificate basis.
    #[getter]
    fn basis_size(&self) -> usize {
        self.0.basis_size()
    }

    /// Verify exact polynomial reconstruction and positive semidefiniteness of the Gram form.
    fn verify(&self, py: Python<'_>, polynomial: &Bound<'_, PyAny>) -> PyResult<bool> {
        let polynomial = exact::polynomial(polynomial)?;
        py.detach(|| sos::verify_sos_certificate(&polynomial, &self.0, CadLimits::default()))
            .map_err(symrs_error)
    }

    /// Positive-weight squares as (Fraction, Expr) pairs, or None for a non-PSD Gram matrix.
    fn weighted_squares(&self, py: Python<'_>) -> PyResult<Option<Vec<WeightedSquare>>> {
        let squares = py
            .detach(|| self.0.weighted_squares(CadLimits::default()))
            .map_err(symrs_error)?;
        squares
            .map(|squares| {
                squares
                    .into_iter()
                    .map(|(weight, polynomial)| {
                        Ok((
                            exact::fraction(py, &weight)?,
                            PyExpr::from_expr(polynomial.to_expr()),
                        ))
                    })
                    .collect()
            })
            .transpose()
    }
}

/// The result of a bounded exact rational SOS search.
#[pyclass(frozen, name = "SosDecomposition", module = "symrs.real_geometry")]
struct PySosDecomposition(SosDecomposition);

#[pymethods]
impl PySosDecomposition {
    fn _repr_html_(&self) -> String {
        html::card(
            "SOS search",
            "Exact rational search",
            &[("Status", self.status().to_owned())],
        )
    }

    /// One of certified, not_sos, or undetermined.
    #[getter]
    fn status(&self) -> &'static str {
        match self.0 {
            SosDecomposition::Certified(_) => "certified",
            SosDecomposition::NotSos => "not_sos",
            SosDecomposition::Undetermined => "undetermined",
        }
    }

    /// The verified rational certificate, if found.
    #[getter]
    fn certificate(&self) -> Option<PySosCertificate> {
        match &self.0 {
            SosDecomposition::Certified(certificate) => Some(PySosCertificate(certificate.clone())),
            _ => None,
        }
    }
}

/// An ascending Ritt-Wu characteristic set with explicit non-degeneracy conditions.
#[pyclass(frozen, name = "CharacteristicSet", module = "symrs.real_geometry")]
struct PyCharacteristicSet(CharacteristicSet);

#[pymethods]
impl PyCharacteristicSet {
    fn _repr_latex_(&self) -> String {
        let equations = self
            .0
            .equations()
            .map(|polynomial| format!("{} = 0", latex(&polynomial.to_expr())));
        let premises = self
            .0
            .non_degeneracy_conditions()
            .map(|polynomial| format!(r"{} \ne 0", latex(&polynomial.to_expr())));
        let body = equations
            .chain(premises)
            .collect::<Vec<_>>()
            .join(r",\quad ");
        inline_math(&format!(r"\left\{{{body}\right\}}"))
    }

    /// Equations (equal to zero), in increasing leader rank.
    #[getter]
    fn equations(&self) -> Vec<PyExpr> {
        exact::wrap_exprs(self.0.equations().map(Polynomial::to_expr))
    }

    /// Initials that must be nonzero for the pseudo-reduction implication.
    #[getter]
    fn non_degeneracy_conditions(&self) -> Vec<PyExpr> {
        exact::wrap_exprs(self.0.non_degeneracy_conditions().map(Polynomial::to_expr))
    }
}

/// The result of a bounded Wu proof on the nondegenerate hypothesis locus.
#[pyclass(frozen, name = "WuProofResult", module = "symrs.real_geometry")]
struct PyWuProofResult(WuProofResult);

#[pymethods]
impl PyWuProofResult {
    fn _repr_html_(&self) -> String {
        let card = html::card(
            "Wu proof",
            "Bounded proof on the nondegenerate locus",
            &[("Status", self.status().to_owned())],
        );
        if let WuProofResult::Disproved { counterexample } = &self.0 {
            format!(
                "{card}{}",
                html::details("Counterexample", &sample_table(counterexample))
            )
        } else {
            card
        }
    }

    /// One of proved, disproved, or undetermined.
    #[getter]
    fn status(&self) -> &'static str {
        match self.0 {
            WuProofResult::Proved { .. } => "proved",
            WuProofResult::Disproved { .. } => "disproved",
            WuProofResult::Undetermined => "undetermined",
        }
    }

    /// The characteristic set of a successful proof.
    #[getter]
    fn characteristic_set(&self) -> Option<PyCharacteristicSet> {
        match &self.0 {
            WuProofResult::Proved {
                characteristic_set, ..
            } => Some(PyCharacteristicSet(characteristic_set.clone())),
            _ => None,
        }
    }

    /// Initials that must be nonzero in the proved implication.
    #[getter]
    fn non_degeneracy_conditions(&self) -> Option<Vec<PyExpr>> {
        match &self.0 {
            WuProofResult::Proved {
                non_degeneracy_conditions,
                ..
            } => Some(exact::wrap_exprs(
                non_degeneracy_conditions.iter().map(Polynomial::to_expr),
            )),
            _ => None,
        }
    }

    /// A certified real counterexample, if disproved.
    #[getter]
    fn counterexample(&self) -> Option<Sample> {
        match &self.0 {
            WuProofResult::Disproved { counterexample } => Some(wrap_sample(counterexample)),
            _ => None,
        }
    }
}

/// Count distinct real roots of a nonzero univariate polynomial.
#[pyfunction]
fn sturm_habicht_count(
    py: Python<'_>,
    polynomial: &Bound<'_, PyAny>,
    variable: &Bound<'_, PyAny>,
) -> PyResult<usize> {
    let polynomial = exact::polynomial(polynomial)?;
    let variable = PyExpr::coerce_symbol(variable)?;
    py.detach(|| sturm_habicht::count_real_roots(&polynomial, &variable, CadLimits::default()))
        .map_err(symrs_error)
}

/// Count positive query signs minus negative signs at distinct real roots of polynomial.
#[pyfunction]
fn tarski_query(
    py: Python<'_>,
    polynomial: &Bound<'_, PyAny>,
    query: &Bound<'_, PyAny>,
    variable: &Bound<'_, PyAny>,
) -> PyResult<i64> {
    let polynomial = exact::polynomial(polynomial)?;
    let query = exact::polynomial(query)?;
    let variable = PyExpr::coerce_symbol(variable)?;
    py.detach(|| sturm_habicht::tarski_query(&polynomial, &query, &variable, CadLimits::default()))
        .map_err(symrs_error)
}

/// Compute a sign-invariant cylindrical decomposition in the given base-to-fiber order.
#[pyfunction]
#[pyo3(signature = (polynomials, variable_order, *, max_cells=None, max_steps=None, max_sylvester_dimension=None))]
fn cylindrical_algebraic_decomposition(
    py: Python<'_>,
    polynomials: &Bound<'_, PyAny>,
    variable_order: &Bound<'_, PyAny>,
    max_cells: Option<usize>,
    max_steps: Option<usize>,
    max_sylvester_dimension: Option<usize>,
) -> PyResult<PyCadTree> {
    let polynomials = exact::polynomials(polynomials)?;
    let variable_order = exact::symbols(variable_order)?;
    let limits = build_cad_limits(max_cells, max_steps, max_sylvester_dimension);
    py.detach(|| cad::cylindrical_algebraic_decomposition(&polynomials, &variable_order, limits))
        .map(|tree| PyCadTree(Arc::new(tree)))
        .map_err(symrs_error)
}

/// Decide a closed real formula, optionally returning a witness or counterexample path.
#[pyfunction]
#[pyo3(signature = (formula, *, max_cells=None, max_steps=None, max_sylvester_dimension=None))]
fn decide_real_sentence(
    py: Python<'_>,
    formula: &PyRealFormula,
    max_cells: Option<usize>,
    max_steps: Option<usize>,
    max_sylvester_dimension: Option<usize>,
) -> PyResult<PyRealDecision> {
    formula.decide(py, max_cells, max_steps, max_sylvester_dimension)
}

/// Return an equivalent quantifier-free formula over the real numbers.
#[pyfunction]
#[pyo3(signature = (formula, *, max_cells=None, max_steps=None, max_sylvester_dimension=None))]
fn eliminate_quantifiers(
    py: Python<'_>,
    formula: &PyRealFormula,
    max_cells: Option<usize>,
    max_steps: Option<usize>,
    max_sylvester_dimension: Option<usize>,
) -> PyResult<PyRealFormula> {
    formula.eliminate_quantifiers(py, max_cells, max_steps, max_sylvester_dimension)
}

fn build_cad_limits(
    max_cells: Option<usize>,
    max_steps: Option<usize>,
    max_sylvester_dimension: Option<usize>,
) -> CadLimits {
    let mut limits = CadLimits::default();
    if let Some(max_cells) = max_cells {
        limits = limits.with_max_cells(max_cells);
    }
    if let Some(max_steps) = max_steps {
        limits = limits.with_max_steps(max_steps);
    }
    if let Some(max_sylvester_dimension) = max_sylvester_dimension {
        limits = limits.with_max_sylvester_dimension(max_sylvester_dimension);
    }
    limits
}

/// Verify exact polynomial reconstruction and positive semidefiniteness of a rational Gram form.
#[pyfunction]
fn verify_sos_certificate(
    py: Python<'_>,
    polynomial: &Bound<'_, PyAny>,
    certificate: &PySosCertificate,
) -> PyResult<bool> {
    certificate.verify(py, polynomial)
}

/// Search for a verified rational SOS certificate with finite default limits.
#[pyfunction]
fn try_decompose_sos(
    py: Python<'_>,
    polynomial: &Bound<'_, PyAny>,
) -> PyResult<PySosDecomposition> {
    let polynomial = exact::polynomial(polynomial)?;
    py.detach(|| sos::try_decompose_sos(&polynomial, CadLimits::default()))
        .map(PySosDecomposition)
        .map_err(symrs_error)
}

/// Build an ascending characteristic set, with the last variable ranking highest.
#[pyfunction]
fn characteristic_set(
    py: Python<'_>,
    hypotheses: &Bound<'_, PyAny>,
    variable_order: &Bound<'_, PyAny>,
) -> PyResult<PyCharacteristicSet> {
    let hypotheses = exact::polynomials(hypotheses)?;
    let variable_order = exact::symbols(variable_order)?;
    py.detach(|| wu::characteristic_set(&hypotheses, &variable_order, CadLimits::default()))
        .map(PyCharacteristicSet)
        .map_err(symrs_error)
}

/// Prove a polynomial equality on the nondegenerate real hypothesis locus.
#[pyfunction]
fn wu_prove_theorem(
    py: Python<'_>,
    hypotheses: &Bound<'_, PyAny>,
    conclusion: &Bound<'_, PyAny>,
    variable_order: &Bound<'_, PyAny>,
) -> PyResult<PyWuProofResult> {
    let hypotheses = exact::polynomials(hypotheses)?;
    let conclusion = exact::polynomial(conclusion)?;
    let variable_order = exact::symbols(variable_order)?;
    py.detach(|| wu::wu_prove_theorem(&hypotheses, &conclusion, &variable_order))
        .map(PyWuProofResult)
        .map_err(symrs_error)
}

impl From<RealFormula> for PyRealFormula {
    fn from(formula: RealFormula) -> Self {
        let size = FormulaSize::of(&formula);
        Self { formula, size }
    }
}

impl PyRealFormula {
    pub(crate) fn to_smt_formula(&self) -> Result<SmtFormula, GeometryError> {
        SmtFormula::from_real_formula(&self.formula)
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
        let size = FormulaSize::branch(formulas.clone().map(|formula| formula.size)).check()?;
        let formula = combine(formulas.map(|formula| formula.formula.clone()).collect());
        Ok(Self { formula, size })
    }

    fn enclose(&self, enclose: impl FnOnce(Box<RealFormula>) -> RealFormula) -> PyResult<Self> {
        let size = FormulaSize::branch([self.size]).check()?;
        Ok(Self {
            formula: enclose(Box::new(self.formula.clone())),
            size,
        })
    }

    fn implication(&self, other: &Self) -> RealFormula {
        RealFormula::Implies(
            Box::new(self.formula.clone()),
            Box::new(other.formula.clone()),
        )
    }
}

#[derive(Clone, Copy)]
struct FormulaSize {
    depth: usize,
    nodes: usize,
}

impl FormulaSize {
    const LEAF: Self = Self { depth: 0, nodes: 1 };

    fn branch(children: impl IntoIterator<Item = Self>) -> Self {
        children.into_iter().fold(Self::LEAF, |size, child| Self {
            depth: size.depth.max(child.depth + 1),
            nodes: size.nodes.saturating_add(child.nodes),
        })
    }

    fn check(self) -> PyResult<Self> {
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
        Ok(self)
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

enum Coordinate {
    Algebraic(RealAlgebraic),
    Rational(BigRational),
}

impl PyCadCell {
    fn cell(&self) -> &CadCell {
        self.path
            .iter()
            .fold(self.tree.root(), |cell, &index| &cell.children()[index])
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

fn cad_kind(kind: CadCellKind) -> &'static str {
    match kind {
        CadCellKind::Root => "Root",
        CadCellKind::Section => "Section",
        CadCellKind::Sector => "Sector",
    }
}

fn sample_table(sample: &[(Symbol, RealAlgebraic)]) -> String {
    let rows = sample
        .iter()
        .map(|(variable, root)| {
            let interval = root.isolating_interval();
            vec![
                variable.name().to_owned(),
                root.defining_polynomial().to_expr().to_string(),
                format!("({}, {})", interval.lower(), interval.upper()),
            ]
        })
        .collect::<Vec<_>>();
    html::table(
        &["Coordinate", "Defining polynomial", "Isolating interval"],
        &rows,
    )
}

fn wrap_sample(sample: &[(Symbol, RealAlgebraic)]) -> Sample {
    sample
        .iter()
        .map(|(name, value)| (name.name().to_owned(), PyRealAlgebraic(value.clone())))
        .collect()
}
