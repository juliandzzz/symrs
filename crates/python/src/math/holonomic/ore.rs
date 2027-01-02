//! Exact multivariate Ore operators, localized left ideals, and telescoping identities.

use std::fmt::Write;
use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs::math::multivariate_ore::{
    self, Elimination, LeftGroebnerBasis, OreAction, OreAlgebra, OreLimits, OrePolynomial,
    Telescoper, TelescopingLimits, TermOrder,
};
use symrs::{Expr, Polynomial, Symbol};

use super::rational_function;
use crate::coerce as exact;
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex, symbol_latex};
use crate::display::html;
use crate::support::{PyErrorMapping, symrs_error};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyOreAlgebra>()?;
    module.add_class::<PyOrePolynomial>()?;
    module.add_class::<PyOreGroebnerBasis>()?;
    module.add_class::<PyOreTelescoper>()
}

/// A function field over algebraic constants with commuting differential, shift, Euler, or q-shift operators.
///
/// Action tuples are `(kind, variable)` for `differential`, `shift`, and `euler`,
/// or `("q_shift", variable, ratio)` for multiplicative shifts. `order` is
/// `"top"` (total degree), `"pot"` (position), or an ordered list of indices
/// to eliminate.
#[pyclass(frozen, name = "OreAlgebra", module = "symrs.holonomic")]
struct PyOreAlgebra(Arc<OreAlgebra>);

#[pymethods]
impl PyOreAlgebra {
    #[new]
    #[pyo3(
        signature = (variables, actions, *, order = OrderInput::Named("top".to_owned())),
        text_signature = "(variables, actions, *, order='top')"
    )]
    fn new(
        py: Python<'_>,
        variables: Vec<Bound<'_, PyAny>>,
        actions: Vec<ActionInput<'_>>,
        order: OrderInput,
    ) -> PyResult<Self> {
        let variables = variables
            .iter()
            .map(PyExpr::coerce_symbol)
            .collect::<PyResult<_>>()?;
        let actions = actions
            .into_iter()
            .map(ActionInput::coerce)
            .collect::<PyResult<Vec<_>>>()?;
        let order = order.into_native()?;
        py.detach(|| {
            let actions = actions
                .into_iter()
                .map(make_action)
                .collect::<PyResult<_>>()?;
            OreAlgebra::new(variables, actions, order)
                .map(|algebra| Self(Arc::new(algebra)))
                .map_err(PyErrorMapping::into_py_err)
        })
    }

    /// Return the operator at the given zero-based action index.
    fn generator(&self, index: usize) -> PyResult<PyOrePolynomial> {
        self.0
            .generator(index)
            .map(|p| PyOrePolynomial::new(&self.0, p))
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Embed a rational function with exact algebraic constants as a scalar operator.
    fn scalar(&self, py: Python<'_>, coefficient: &Bound<'_, PyAny>) -> PyResult<PyOrePolynomial> {
        let coefficient = exact::expr(coefficient)?;
        py.detach(|| {
            self.0
                .scalar(coefficient)
                .map(|p| PyOrePolynomial::new(&self.0, p))
                .map_err(PyErrorMapping::into_py_err)
        })
    }

    /// Construct a sparse operator from (exponents, coefficient) pairs, with coefficients on the left.
    fn polynomial(
        &self,
        py: Python<'_>,
        terms: Vec<(Vec<u32>, Bound<'_, PyAny>)>,
    ) -> PyResult<PyOrePolynomial> {
        let terms = terms
            .into_iter()
            .map(|(powers, coefficient)| Ok((powers, exact::expr(&coefficient)?)))
            .collect::<PyResult<Vec<_>>>()?;
        py.detach(|| {
            self.0
                .polynomial(terms)
                .map(|p| PyOrePolynomial::new(&self.0, p))
                .map_err(PyErrorMapping::into_py_err)
        })
    }

    /// Compute the left Gröbner basis of the supplied generators.
    fn groebner_basis(
        &self,
        py: Python<'_>,
        generators: Vec<Py<PyOrePolynomial>>,
    ) -> PyResult<PyOreGroebnerBasis> {
        py.detach(|| {
            let generators = generators
                .iter()
                .map(|p| {
                    let p = p.get();
                    require_same_algebra(&self.0, &p.algebra)?;
                    Ok(p.polynomial.clone())
                })
                .collect::<PyResult<Vec<_>>>()?;
            let basis = LeftGroebnerBasis::compute(&self.0, &generators, OreLimits::default())
                .map_err(PyErrorMapping::into_py_err)?;
            Ok(PyOreGroebnerBasis {
                algebra: Arc::clone(&self.0),
                basis,
            })
        })
    }

    fn _repr_latex_(&self) -> String {
        let variables = self
            .0
            .variables()
            .iter()
            .map(|v| symbol_latex(v.name()))
            .collect::<Vec<_>>()
            .join(", ");
        let operators = (0..self.0.operator_count())
            .map(|i| format!("T_{{{i}}}"))
            .collect::<Vec<_>>()
            .join(", ");
        let field = if variables.is_empty() {
            r"\overline{\mathbb{Q}}".to_owned()
        } else {
            format!(r"\overline{{\mathbb{{Q}}}}({variables})")
        };
        inline_math(&format!(r"{field}\langle {operators}\rangle"))
    }
}

/// A sparse exact operator in a specified Ore algebra.
#[pyclass(frozen, name = "OrePolynomial", module = "symrs.holonomic")]
struct PyOrePolynomial {
    algebra: Arc<OreAlgebra>,
    polynomial: OrePolynomial,
}

#[pymethods]
impl PyOrePolynomial {
    /// Exponent vectors and exact left coefficients in sparse storage order.
    #[getter]
    fn terms(&self, py: Python<'_>) -> PyResult<Vec<(Vec<u32>, PyExpr)>> {
        py.detach(|| {
            self.polynomial
                .terms()
                .map(|(powers, coefficient)| {
                    Ok((
                        powers.to_vec(),
                        PyExpr::from_expr(
                            coefficient
                                .to_expr()
                                .map_err(multivariate_ore::Error::from)
                                .map_err(PyErrorMapping::into_py_err)?,
                        ),
                    ))
                })
                .collect()
        })
    }

    #[getter]
    fn is_zero(&self) -> bool {
        self.polynomial.is_zero()
    }

    /// Apply to a rational function in the declared variables over exact algebraic constants.
    fn apply(&self, py: Python<'_>, expression: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        let expression = exact::expr(expression)?;
        py.detach(|| {
            self.algebra
                .apply(&self.polynomial, &expression, OreLimits::default())
        })
        .map(PyExpr::from_expr)
        .map_err(PyErrorMapping::into_py_err)
    }

    fn __add__(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| {
            require_same_algebra(&self.algebra, &other.algebra)?;
            self.polynomial
                .add(&other.polynomial)
                .map(|p| Self::new(&self.algebra, p))
                .map_err(PyErrorMapping::into_py_err)
        })
    }

    fn __sub__(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| {
            require_same_algebra(&self.algebra, &other.algebra)?;
            self.polynomial
                .sub(&other.polynomial)
                .map(|p| Self::new(&self.algebra, p))
                .map_err(PyErrorMapping::into_py_err)
        })
    }

    fn __mul__(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| {
            require_same_algebra(&self.algebra, &other.algebra)?;
            self.algebra
                .multiply(&self.polynomial, &other.polynomial, OreLimits::default())
                .map(|p| Self::new(&self.algebra, p))
                .map_err(PyErrorMapping::into_py_err)
        })
    }

    fn _repr_latex_(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| Ok(inline_math(&operator_latex(&self.polynomial)?)))
    }
}

impl PyOrePolynomial {
    fn new(algebra: &Arc<OreAlgebra>, polynomial: OrePolynomial) -> Self {
        Self {
            algebra: Arc::clone(algebra),
            polynomial,
        }
    }
}

/// A left Gröbner basis over the localized rational-function coefficient field.
#[pyclass(frozen, name = "OreGroebnerBasis", module = "symrs.holonomic")]
struct PyOreGroebnerBasis {
    algebra: Arc<OreAlgebra>,
    basis: LeftGroebnerBasis,
}

#[pymethods]
impl PyOreGroebnerBasis {
    /// The computed basis operators, in reduction order.
    #[getter]
    fn polynomials(&self, py: Python<'_>) -> Vec<PyOrePolynomial> {
        py.detach(|| {
            self.basis
                .polynomials()
                .iter()
                .cloned()
                .map(|p| PyOrePolynomial::new(&self.algebra, p))
                .collect()
        })
    }

    /// Reduce an operator modulo the left ideal.
    fn normal_form(&self, py: Python<'_>, operator: &PyOrePolynomial) -> PyResult<PyOrePolynomial> {
        py.detach(|| {
            require_same_algebra(&self.algebra, &operator.algebra)?;
            self.basis
                .normal_form(&operator.polynomial, OreLimits::default())
                .map(|p| PyOrePolynomial::new(&self.algebra, p))
                .map_err(PyErrorMapping::into_py_err)
        })
    }

    /// Dimension of the localized leading-monomial quotient; None for the zero module.
    fn dimension(&self, py: Python<'_>) -> PyResult<Option<usize>> {
        py.detach(|| self.basis.dimension(OreLimits::default()))
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Dimension over the coefficient field; None for infinite rank.
    fn rank(&self, py: Python<'_>) -> PyResult<Option<usize>> {
        py.detach(|| self.basis.rank(OreLimits::default()))
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Exponents of a finite standard-monomial basis; None for infinite rank.
    fn standard_monomials(&self, py: Python<'_>) -> PyResult<Option<Vec<Vec<u32>>>> {
        py.detach(|| self.basis.standard_monomials(OreLimits::default()))
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Search for a formal telescoping identity, without deciding definite integration or sum boundaries.
    ///
    /// Each elimination entry is an index, or an (index, polynomial denominator) pair.
    /// None means no certificate in the bounded search space.
    #[pyo3(signature = (eliminate, *, max_order=None, max_numerator_degree=None))]
    fn creative_telescoping(
        &self,
        py: Python<'_>,
        eliminate: Vec<EliminationInput<'_>>,
        max_order: Option<u32>,
        max_numerator_degree: Option<u32>,
    ) -> PyResult<Option<PyOreTelescoper>> {
        let eliminate = eliminate
            .into_iter()
            .map(EliminationInput::coerce)
            .collect::<PyResult<Vec<_>>>()?;
        py.detach(|| {
            let eliminate = eliminate
                .into_iter()
                .map(|(index, denominator)| {
                    let part = Elimination::new(index);
                    match denominator {
                        None => Ok(part),
                        Some(denominator) => Polynomial::from_expr(&denominator)
                            .map(|d| part.with_denominator(d))
                            .map_err(symrs_error),
                    }
                })
                .collect::<PyResult<Vec<_>>>()?;
            let mut limits = TelescopingLimits::default();
            if let Some(order) = max_order {
                limits = limits.with_order(order);
            }
            if let Some(degree) = max_numerator_degree {
                limits = limits.with_numerator_degree(degree);
            }
            multivariate_ore::creative_telescoping(&self.basis, &eliminate, limits)
                .map(|cert| {
                    cert.map(|certificate| PyOreTelescoper {
                        algebra: Arc::clone(&self.algebra),
                        certificate,
                    })
                })
                .map_err(PyErrorMapping::into_py_err)
        })
    }

    fn _repr_latex_(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| {
            let operators = self
                .basis
                .polynomials()
                .iter()
                .map(operator_latex)
                .collect::<PyResult<Vec<_>>>()?;
            let generators = if operators.is_empty() {
                "0".to_owned()
            } else {
                operators.join(", ")
            };
            Ok(inline_math(&format!(
                r"\left\langle {generators}\right\rangle_{{\mathrm{{left}}}}"
            )))
        })
    }
}

/// A certified identity P − sum Delta_j Q_j in a localized Ore left ideal.
#[pyclass(frozen, name = "OreTelescoper", module = "symrs.holonomic")]
struct PyOreTelescoper {
    algebra: Arc<OreAlgebra>,
    certificate: Telescoper,
}

#[pymethods]
impl PyOreTelescoper {
    /// The telescoping operator P, independent of the eliminated variables and operators.
    #[getter]
    fn operator(&self, py: Python<'_>) -> PyOrePolynomial {
        py.detach(|| PyOrePolynomial::new(&self.algebra, self.certificate.operator().clone()))
    }

    /// Pairs of the eliminated operator index j and its flux operator Q_j.
    #[getter]
    fn delta_parts(&self, py: Python<'_>) -> Vec<(usize, PyOrePolynomial)> {
        py.detach(|| {
            self.certificate
                .delta_parts()
                .iter()
                .map(|(i, part)| (*i, PyOrePolynomial::new(&self.algebra, part.clone())))
                .collect()
        })
    }

    /// Rebuild and reduce the exact operator identity against the supplied basis.
    fn verify(&self, py: Python<'_>, basis: &PyOreGroebnerBasis) -> PyResult<bool> {
        py.detach(|| {
            require_same_algebra(&self.algebra, &basis.algebra)?;
            self.certificate
                .verify(&basis.basis, OreLimits::default())
                .map_err(PyErrorMapping::into_py_err)
        })
    }

    fn _repr_html_(&self) -> String {
        let indices = self
            .certificate
            .delta_parts()
            .iter()
            .map(|(i, _)| i.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        html::card(
            "Ore telescoping certificate",
            "Formal left-ideal identity",
            &[
                (
                    "Telescoper terms",
                    self.certificate.operator().terms().len().to_string(),
                ),
                ("Eliminated operator indices", indices),
            ],
        )
    }
}

#[derive(FromPyObject)]
enum OrderInput {
    Named(String),
    Elimination(Vec<usize>),
}

impl OrderInput {
    fn into_native(self) -> PyResult<TermOrder> {
        match self {
            Self::Named(order) if order == "top" => Ok(TermOrder::Top),
            Self::Named(order) if order == "pot" => Ok(TermOrder::Pot),
            Self::Elimination(indices) => Ok(TermOrder::Elimination(indices)),
            Self::Named(_) => Err(PyValueError::new_err(
                "order must be 'top', 'pot', or a sequence of elimination indices",
            )),
        }
    }
}

#[derive(FromPyObject)]
enum ActionInput<'py> {
    Ordinary((String, Bound<'py, PyAny>)),
    WithRatio((String, Bound<'py, PyAny>, Bound<'py, PyAny>)),
}

impl ActionInput<'_> {
    fn coerce(self) -> PyResult<(String, Symbol, Option<Expr>)> {
        match self {
            Self::Ordinary((kind, variable)) => Ok((kind, PyExpr::coerce_symbol(&variable)?, None)),
            Self::WithRatio((kind, variable, ratio)) => Ok((
                kind,
                PyExpr::coerce_symbol(&variable)?,
                Some(exact::expr(&ratio)?),
            )),
        }
    }
}

fn make_action((kind, variable, ratio): (String, Symbol, Option<Expr>)) -> PyResult<OreAction> {
    match (kind.as_str(), ratio) {
        ("differential", None) => Ok(OreAction::Differential(variable)),
        ("shift", None) => Ok(OreAction::Shift(variable)),
        ("euler", None) => Ok(OreAction::Euler(variable)),
        ("q_shift", Some(ratio)) => Ok(OreAction::QShift {
            variable,
            ratio: rational_function(&ratio)?,
        }),
        _ => Err(PyValueError::new_err(
            "expected ('differential' | 'shift' | 'euler', variable) or ('q_shift', variable, ratio)",
        )),
    }
}

#[derive(FromPyObject)]
enum EliminationInput<'py> {
    Index(usize),
    WithDenominator((usize, Bound<'py, PyAny>)),
}

impl EliminationInput<'_> {
    fn coerce(self) -> PyResult<(usize, Option<Expr>)> {
        match self {
            Self::Index(index) => Ok((index, None)),
            Self::WithDenominator((index, denominator)) => {
                Ok((index, Some(exact::expr(&denominator)?)))
            }
        }
    }
}

fn require_same_algebra(left: &Arc<OreAlgebra>, right: &Arc<OreAlgebra>) -> PyResult<()> {
    if Arc::ptr_eq(left, right) || left == right {
        Ok(())
    } else {
        Err(PyValueError::new_err(
            "operands belong to different Ore algebras",
        ))
    }
}

fn operator_latex(polynomial: &OrePolynomial) -> PyResult<String> {
    if polynomial.is_zero() {
        return Ok("0".to_owned());
    }
    let terms = polynomial
        .terms()
        .map(|(powers, coefficient)| {
            let mut monomial = String::new();
            for (i, &power) in powers.iter().enumerate() {
                if power > 0 {
                    let _ = write!(monomial, "T_{{{i}}}");
                    if power > 1 {
                        let _ = write!(monomial, "^{{{power}}}");
                    }
                }
            }
            if !monomial.is_empty() && coefficient.is_one() {
                return Ok(monomial);
            }
            let coefficient = latex(
                &coefficient
                    .to_expr()
                    .map_err(multivariate_ore::Error::from)
                    .map_err(PyErrorMapping::into_py_err)?,
            );
            Ok(format!(r"\left({coefficient}\right){monomial}"))
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok(terms.join(" + "))
}
