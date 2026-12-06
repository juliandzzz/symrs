//! Certified characteristic, separable, and solved-jet PDE analysis.

use num_rational::BigRational;
use num_traits::Zero;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs::math::pde::{
    ExponentialTerm, JetAxis, NoetherCurrent, SecondOrderPdeType, SolitonEquation,
    hirota_d as hirota_derivative, noether_conservation_law as noether_current,
};
use symrs::math::{
    CharacteristicSolution, CharacteristicSystem, JetCoordinate, JetSpace, LiePointSymmetry,
    SeparablePde, SeparatedEquation, SimilarityAnsatz, SimilarityReduction, SolvedJetEquation,
    polynomial_point_symmetries as find_point_symmetries,
};
use symrs::{DomainCondition, Expr, Symbol};

use super::array;
use crate::coerce as exact;
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex, symbol_latex};
use crate::display::html;
use crate::support::symrs_error;

const COORDINATES: [&str; 3] = ["x", "t", "u"];
const PROFILE_SYMBOLS: [&str; 4] = ["z", "F", "Fp", "Fpp"];

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyCharacteristicSolution>()?;
    module.add_class::<PySeparatedEquation>()?;
    module.add_class::<PySolvedJetEquation>()?;
    module.add_class::<PyLiePointSymmetry>()?;
    module.add_class::<PySimilarityAnsatz>()?;
    module.add_class::<PySimilarityReduction>()?;
    module.add_class::<PyJetSpace>()?;
    module.add_class::<PyNoetherCurrent>()?;
    module.add_class::<PyExponentialTerm>()?;
    module.add_function(wrap_pyfunction!(solve_characteristics, module)?)?;
    module.add_function(wrap_pyfunction!(separate_pde, module)?)?;
    module.add_function(wrap_pyfunction!(classify_pde, module)?)?;
    module.add_function(wrap_pyfunction!(polynomial_point_symmetries, module)?)?;
    module.add_function(wrap_pyfunction!(verify_conservation_law, module)?)?;
    module.add_function(wrap_pyfunction!(similarity_reduction, module)?)?;
    module.add_function(wrap_pyfunction!(noether_conservation_law, module)?)?;
    module.add_function(wrap_pyfunction!(hirota_d, module)?)?;
    module.add_function(wrap_pyfunction!(soliton_one, module)?)?;
    module.add_function(wrap_pyfunction!(soliton_two, module)?)?;
    module.add_function(wrap_pyfunction!(soliton_bilinear_residual, module)?)
}

#[pyfunction]
#[pyo3(signature = (equation, *, at = None))]
fn classify_pde(
    py: Python<'_>,
    equation: &PySolvedJetEquation,
    at: Option<&Bound<'_, PyAny>>,
) -> PyResult<(&'static str, PyExpr)> {
    let at = at.map(expression_pair).transpose()?;
    let (kind, discriminant) = py
        .detach(|| {
            equation
                .0
                .classify_second_order(at.as_ref().map(|point| point.each_ref()))
        })
        .map_err(symrs_error)?;
    let kind = match kind {
        SecondOrderPdeType::Elliptic => "elliptic",
        SecondOrderPdeType::Parabolic => "parabolic",
        SecondOrderPdeType::Hyperbolic => "hyperbolic",
        SecondOrderPdeType::Degenerate => "degenerate",
        SecondOrderPdeType::Undetermined => "undetermined",
    };
    Ok((kind, PyExpr::from_expr(discriminant)))
}

/// A verified characteristic graph, explicit or local implicit.
#[pyclass(
    frozen,
    name = "CharacteristicSolution",
    module = "symrs.pde_discretize"
)]
struct PyCharacteristicSolution(CharacteristicSolution);

#[pymethods]
impl PyCharacteristicSolution {
    fn _repr_latex_(&self) -> String {
        let expression = latex(self.solution_expr());
        let body = if self.is_implicit() {
            format!(r"\text{{Implicit relation}}\colon\quad {expression} = 0")
        } else {
            format!(r"\text{{Explicit solution}}\colon\quad {expression}")
        };
        inline_math(&body)
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Characteristic solution",
            if self.is_implicit() {
                "Implicit relation"
            } else {
                "Explicit graph"
            },
            &[
                ("Expression", self.solution_expr().to_string()),
                (
                    "Domain conditions",
                    self.solution_expr().domain_conditions().len().to_string(),
                ),
            ],
        )
    }

    /// The graph value, or a relation set equal to zero when `is_implicit`.
    #[getter]
    fn expression(&self) -> PyExpr {
        PyExpr::from_expr(self.solution_expr().clone())
    }

    #[getter]
    fn is_implicit(&self) -> bool {
        matches!(self.0, CharacteristicSolution::Implicit(_))
    }

    /// Exact `(predicate_name, arguments)` pairs. `None` names a nonzero test.
    #[getter]
    fn domain_conditions(&self) -> Vec<PyDomainCondition> {
        self.solution_expr()
            .domain_conditions()
            .iter()
            .map(domain_condition)
            .collect()
    }
}

impl PyCharacteristicSolution {
    fn solution_expr(&self) -> &Expr {
        match &self.0 {
            CharacteristicSolution::Explicit(expression)
            | CharacteristicSolution::Implicit(expression) => expression,
        }
    }
}

/// Two exact factor ODEs from separating a linear PDE.
#[pyclass(frozen, name = "SeparatedEquation", module = "symrs.pde_discretize")]
struct PySeparatedEquation(SeparatedEquation);

#[pymethods]
impl PySeparatedEquation {
    fn _repr_latex_(&self) -> String {
        let (order, coefficient) = self.0.second_factor_operator();
        inline_math(&format!(
            r"\lambda = {}\qquad Y^{{({order})}} + \left({}\right)Y = 0",
            latex(self.0.eigenvalue()),
            latex(coefficient)
        ))
    }

    /// The coefficient in `X'' + eigenvalue * X = 0`.
    #[getter]
    fn eigenvalue(&self) -> PyExpr {
        PyExpr::from_expr(self.0.eigenvalue().clone())
    }

    /// An `(order, coefficient)` pair for `Y^(order) + coefficient * Y = 0`.
    #[getter]
    fn second_factor_operator(&self) -> (u8, PyExpr) {
        let (order, coefficient) = self.0.second_factor_operator();
        (order, PyExpr::from_expr(coefficient.clone()))
    }

    /// Substitute candidate factors and return the two exact ODE residuals.
    fn factor_residuals(
        &self,
        py: Python<'_>,
        first: &Bound<'_, PyAny>,
        second: &Bound<'_, PyAny>,
    ) -> PyResult<(PyExpr, PyExpr)> {
        let first = exact::expr(first)?;
        let second = exact::expr(second)?;
        let [first, second] = py
            .detach(|| self.0.factor_residuals([&first, &second]))
            .map_err(symrs_error)?;
        Ok((PyExpr::from_expr(first), PyExpr::from_expr(second)))
    }
}

/// An equation expressed as `principal derivative = rhs` in two independent variables.
///
/// In `coordinates=(x, t, u)`, `u` names the unknown. Derivative symbols append
/// `_x`, `_t`, `_xx`, `_xt`, or `_tt` to its name, regardless of the names of
/// the independent variables. `principal` selects one of these suffixes without
/// the underscore, and defaults to `"t"`.
#[pyclass(frozen, name = "SolvedJetEquation", module = "symrs.pde_discretize")]
struct PySolvedJetEquation(SolvedJetEquation);

#[pymethods]
impl PySolvedJetEquation {
    fn _repr_latex_(&self) -> String {
        inline_math(&format!("{} = 0", latex(&self.0.residual())))
    }

    #[new]
    #[pyo3(signature = (rhs, *, principal="t", coordinates=None))]
    fn new(
        py: Python<'_>,
        rhs: &Bound<'_, PyAny>,
        principal: &str,
        coordinates: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let principal = jet_coordinate(principal)
            .filter(|coordinate| (1..=2).contains(&coordinate.order()))
            .ok_or_else(|| PyValueError::new_err("principal must be x, t, xx, xt, or tt"))?;
        let [x, t, u] = symbols(coordinates, COORDINATES)?;
        let rhs = exact::expr(rhs)?;
        py.detach(|| SolvedJetEquation::new(JetSpace::new(x, t, u)?, principal, rhs))
            .map(Self)
            .map_err(symrs_error)
    }

    /// The highest derivative order in either side of the PDE.
    #[getter]
    fn order(&self) -> u8 {
        self.0.order()
    }

    /// The free-jet expression `principal derivative - rhs`.
    #[getter]
    fn residual(&self) -> PyExpr {
        PyExpr::from_expr(self.0.residual())
    }

    /// Reduce `D_t density + D_x flux` by the PDE and its differential consequences.
    fn conservation_residual(
        &self,
        py: Python<'_>,
        density: &Bound<'_, PyAny>,
        flux: &Bound<'_, PyAny>,
    ) -> PyResult<PyExpr> {
        conservation_residual(py, &self.0, density, flux).map(PyExpr::from_expr)
    }

    /// Find a certified basis of Lie point generators of total degree at most `degree`.
    #[pyo3(signature = (degree=2))]
    fn point_symmetries(&self, py: Python<'_>, degree: u8) -> PyResult<Vec<PyLiePointSymmetry>> {
        let basis = py
            .detach(|| find_point_symmetries(&self.0, degree))
            .map_err(symrs_error)?;
        Ok(basis.into_iter().map(PyLiePointSymmetry).collect())
    }

    /// Test whether `D_t density + D_x flux` reduces to exact zero on the PDE.
    fn verify_conservation_law(
        &self,
        py: Python<'_>,
        density: &Bound<'_, PyAny>,
        flux: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        let residual = conservation_residual(py, &self.0, density, flux)?;
        Ok(residual.as_rational().is_some_and(Zero::is_zero))
    }

    /// Certify an invariant profile and its reduced ODE.
    #[pyo3(
        signature = (symmetry, ansatz, *, section, factor=Expr::integer(1)),
        text_signature = "($self, symmetry, ansatz, *, section, factor=1)"
    )]
    fn similarity_reduction(
        &self,
        py: Python<'_>,
        symmetry: &PyLiePointSymmetry,
        ansatz: &PySimilarityAnsatz,
        #[pyo3(from_py_with = expression_pair)] section: [Expr; 2],
        #[pyo3(from_py_with = exact::expr)] factor: Expr,
    ) -> PyResult<PySimilarityReduction> {
        py.detach(|| {
            symmetry
                .0
                .reduce_invariant_profile(&self.0, &ansatz.0, section, factor)
        })
        .map(PySimilarityReduction)
        .map_err(symrs_error)
    }
}

/// A Lie point generator with infinitesimals `(xi, tau, eta)` along `(x, t, u)`.
#[pyclass(frozen, name = "LiePointSymmetry", module = "symrs.pde_discretize")]
struct PyLiePointSymmetry(LiePointSymmetry);

#[pymethods]
impl PyLiePointSymmetry {
    fn _repr_latex_(&self) -> String {
        let [xi, tau, eta] = self.0.infinitesimals().map(latex);
        inline_math(&format!(
            r"(\xi,\tau,\eta) = \left({xi}, {tau}, {eta}\right)"
        ))
    }

    #[new]
    fn new(
        xi: &Bound<'_, PyAny>,
        tau: &Bound<'_, PyAny>,
        eta: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        Ok(Self(LiePointSymmetry::new(
            exact::expr(xi)?,
            exact::expr(tau)?,
            exact::expr(eta)?,
        )))
    }

    #[getter]
    fn infinitesimals(&self) -> (PyExpr, PyExpr, PyExpr) {
        let [xi, tau, eta] = self
            .0
            .infinitesimals()
            .map(|expr| PyExpr::from_expr(expr.clone()));
        (xi, tau, eta)
    }

    /// Return the prolonged invariance residual restricted to the PDE.
    fn invariance_residual(
        &self,
        py: Python<'_>,
        equation: &PySolvedJetEquation,
    ) -> PyResult<PyExpr> {
        let equation = &equation.0;
        py.detach(|| self.0.invariance_residual(equation))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }
}

/// The invariant profile `u = offset + amplitude * F(variable)`.
///
/// Defaults to unit amplitude and zero offset. Profile symbols represent
/// `(z, F, F', F'')` and default to `("z", "F", "Fp", "Fpp")`.
#[pyclass(frozen, name = "SimilarityAnsatz", module = "symrs.pde_discretize")]
struct PySimilarityAnsatz(SimilarityAnsatz);

#[pymethods]
impl PySimilarityAnsatz {
    fn _repr_latex_(&self) -> String {
        let coordinate = symbol_latex(self.0.profile_symbols()[0].name());
        inline_math(&format!(
            r"{coordinate} = {} \qquad \text{{Profile graph}}\colon\quad {}",
            latex(self.0.variable()),
            latex(&self.0.graph())
        ))
    }

    #[new]
    #[pyo3(signature = (variable, *, amplitude=None, offset=None, profile_symbols=None))]
    fn new(
        py: Python<'_>,
        variable: &Bound<'_, PyAny>,
        amplitude: Option<&Bound<'_, PyAny>>,
        offset: Option<&Bound<'_, PyAny>>,
        profile_symbols: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let variable = exact::expr(variable)?;
        let amplitude = expression_or_integer(amplitude, 1)?;
        let offset = expression_or_integer(offset, 0)?;
        let profile_symbols = symbols(profile_symbols, PROFILE_SYMBOLS)?;
        py.detach(|| SimilarityAnsatz::new(profile_symbols, variable, amplitude, offset))
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn variable(&self) -> PyExpr {
        PyExpr::from_expr(self.0.variable().clone())
    }

    /// The graph using the formal symbol for `F`.
    #[getter]
    fn graph(&self) -> PyExpr {
        PyExpr::from_expr(self.0.graph())
    }
}

/// A certified ODE residual and the domain on which it reduces the PDE.
#[pyclass(frozen, name = "SimilarityReduction", module = "symrs.pde_discretize")]
struct PySimilarityReduction(SimilarityReduction);

#[pymethods]
impl PySimilarityReduction {
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\text{{Reduced ODE}}\colon\quad {} = 0",
            latex(self.0.ode_residual())
        ))
    }

    #[getter]
    fn ansatz(&self) -> PySimilarityAnsatz {
        PySimilarityAnsatz(self.0.ansatz().clone())
    }

    #[getter]
    fn ode_residual(&self) -> PyExpr {
        PyExpr::from_expr(self.0.ode_residual().clone())
    }

    /// Exact `(predicate_name, arguments)` pairs. `None` names a nonzero test.
    #[getter]
    fn domain_conditions(&self) -> Vec<PyDomainCondition> {
        self.0.domain_conditions().map(domain_condition).collect()
    }
}

/// Formal jet coordinates through order three for one dependent variable u(x,t).
#[pyclass(frozen, name = "JetSpace", module = "symrs.pde")]
struct PyJetSpace(JetSpace);

#[pymethods]
impl PyJetSpace {
    fn _repr_latex_(&self) -> String {
        let x = symbol_latex(self.0.independent(JetAxis::X).name());
        let t = symbol_latex(self.0.independent(JetAxis::T).name());
        let u = symbol_latex(self.0.coordinate_symbol(JetCoordinate::U).name());
        inline_math(&format!(r"\text{{Jet space of }} {u}\left({x}, {t}\right)"))
    }

    #[new]
    fn new(x: exact::Variable, t: exact::Variable, u: exact::Variable) -> PyResult<Self> {
        JetSpace::new(x.0, t.0, u.0).map(Self).map_err(symrs_error)
    }

    /// Get u itself ("u") or a formal derivative by suffix, such as "xt".
    fn coordinate(&self, name: &str) -> PyResult<PyExpr> {
        let coordinate = jet_coordinate(name).ok_or_else(|| {
            PyValueError::new_err("name must be u, x, t, xx, xt, tt, xxx, xxt, xtt, or ttt")
        })?;
        Ok(PyExpr::from_expr(self.0.coordinate(coordinate)))
    }

    /// Apply D_x or D_t to an expression containing jets through order two.
    fn total_derivative(
        &self,
        py: Python<'_>,
        expression: exact::Scalar,
        axis: &str,
    ) -> PyResult<PyExpr> {
        let axis = match axis {
            "x" => JetAxis::X,
            "t" => JetAxis::T,
            _ => return Err(PyValueError::new_err("axis must be 'x' or 't'")),
        };
        py.detach(|| self.0.total_derivative(&expression.0, axis))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }
}

/// The current with off-shell identity D_t density + D_x flux = -Q E(L).
#[pyclass(frozen, name = "NoetherCurrent", module = "symrs.pde")]
struct PyNoetherCurrent(NoetherCurrent);

#[pymethods]
impl PyNoetherCurrent {
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\left(\text{{density}},\,\text{{flux}}\right)=\left({}, {}\right)",
            latex(self.0.density()),
            latex(self.0.flux())
        ))
    }

    #[getter]
    fn density(&self) -> PyExpr {
        PyExpr::from_expr(self.0.density().clone())
    }

    #[getter]
    fn flux(&self) -> PyExpr {
        PyExpr::from_expr(self.0.flux().clone())
    }

    /// The evolutionary characteristic Q = eta - tau*u_t - xi*u_x.
    #[getter]
    fn characteristic(&self) -> PyExpr {
        PyExpr::from_expr(self.0.characteristic().clone())
    }

    /// The Euler-Lagrange expression E(L) = L_u - D_t(L_{u_t}) - D_x(L_{u_x}).
    #[getter]
    fn euler_lagrange(&self) -> PyExpr {
        PyExpr::from_expr(self.0.euler_lagrange().clone())
    }

    /// Exact (predicate_name, arguments) pairs. None names a nonzero test.
    #[getter]
    fn domain_conditions(&self) -> Vec<PyDomainCondition> {
        self.0
            .domain_conditions()
            .iter()
            .map(domain_condition)
            .collect()
    }
}

/// An exact exponential term amplitude * exp(k*x + omega*t).
#[pyclass(frozen, name = "ExponentialTerm", module = "symrs.pde")]
struct PyExponentialTerm(ExponentialTerm);

#[pymethods]
impl PyExponentialTerm {
    fn _repr_latex_(&self) -> String {
        inline_math(&latex(
            &self.0.to_expr(&Symbol::new("x"), &Symbol::new("t")),
        ))
    }

    #[new]
    fn new(
        #[pyo3(from_py_with = exact::rational)] amplitude: BigRational,
        #[pyo3(from_py_with = exact::rational)] k: BigRational,
        #[pyo3(from_py_with = exact::rational)] omega: BigRational,
    ) -> PyResult<Self> {
        ExponentialTerm::new(amplitude, k, omega)
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn amplitude(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        exact::fraction(py, self.0.amplitude())
    }

    /// The exact phase slopes (k, omega) in space and time, respectively.
    #[getter]
    fn phase(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let [k, omega] = self.0.phase();
        Ok((exact::fraction(py, k)?, exact::fraction(py, omega)?))
    }

    fn to_expr(&self, x: exact::Variable, t: exact::Variable) -> PyExpr {
        PyExpr::from_expr(self.0.to_expr(&x.0, &t.0))
    }
}

#[pyfunction]
fn solve_characteristics(
    py: Python<'_>,
    velocity: &Bound<'_, PyAny>,
    profile: &Bound<'_, PyAny>,
    coordinates: &Bound<'_, PyAny>,
) -> PyResult<PyCharacteristicSolution> {
    let coordinates = symbols(Some(coordinates), COORDINATES)?;
    let [x, t, u] = array::<3>(velocity)?.map(|value| exact::expr(&value));
    let velocity = [x?, t?, u?];
    let profile = exact::expr(profile)?;
    py.detach(|| CharacteristicSystem::new(coordinates, velocity)?.solve(&profile))
        .map(PyCharacteristicSolution)
        .map_err(symrs_error)
}

#[pyfunction]
#[pyo3(signature = (kind, eigenvalue, coordinates, coefficient))]
fn separate_pde(
    py: Python<'_>,
    kind: &str,
    eigenvalue: &Bound<'_, PyAny>,
    coordinates: &Bound<'_, PyAny>,
    coefficient: Option<&Bound<'_, PyAny>>,
) -> PyResult<PySeparatedEquation> {
    let equation = match kind {
        "heat" => SeparablePde::Heat {
            diffusivity: expression_or_integer(coefficient, 1)?,
        },
        "wave" => SeparablePde::Wave {
            speed: expression_or_integer(coefficient, 1)?,
        },
        "laplace" if coefficient.is_none() => SeparablePde::Laplace,
        "laplace" => {
            return Err(PyValueError::new_err(
                "Laplace separation takes no coefficient",
            ));
        }
        _ => return Err(PyValueError::new_err("kind must be heat, wave, or laplace")),
    };
    let coordinates = symbols(Some(coordinates), ["x", "t"])?;
    let eigenvalue = exact::expr(eigenvalue)?;
    py.detach(|| equation.separate(coordinates, eigenvalue))
        .map(PySeparatedEquation)
        .map_err(symrs_error)
}

#[pyfunction]
fn polynomial_point_symmetries(
    py: Python<'_>,
    equation: &PySolvedJetEquation,
    degree: u8,
) -> PyResult<Vec<PyLiePointSymmetry>> {
    equation.point_symmetries(py, degree)
}

#[pyfunction]
fn verify_conservation_law(
    py: Python<'_>,
    equation: &PySolvedJetEquation,
    density: &Bound<'_, PyAny>,
    flux: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    equation.verify_conservation_law(py, density, flux)
}

#[pyfunction]
fn similarity_reduction(
    py: Python<'_>,
    equation: &PySolvedJetEquation,
    symmetry: &PyLiePointSymmetry,
    ansatz: &PySimilarityAnsatz,
    #[pyo3(from_py_with = expression_pair)] section: [Expr; 2],
    #[pyo3(from_py_with = exact::expr)] factor: Expr,
) -> PyResult<PySimilarityReduction> {
    equation.similarity_reduction(py, symmetry, ansatz, section, factor)
}

/// Certify a Noether current for a point divergence symmetry of a first-jet Lagrangian.
#[pyfunction(signature = (jet_space, lagrangian, symmetry, boundary_flux=None))]
fn noether_conservation_law(
    py: Python<'_>,
    jet_space: &PyJetSpace,
    lagrangian: exact::Scalar,
    symmetry: &PyLiePointSymmetry,
    boundary_flux: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyNoetherCurrent> {
    let boundary_flux = boundary_flux.map(expression_pair).transpose()?;
    let boundary_flux = boundary_flux.as_ref().map(<[Expr; 2]>::each_ref);
    py.detach(|| noether_current(&jet_space.0, &lagrangian.0, &symmetry.0, boundary_flux))
        .map(PyNoetherCurrent)
        .map_err(symrs_error)
}

/// Apply the exact Hirota derivative D_t^m D_x^n(f · g).
#[pyfunction]
fn hirota_d(
    py: Python<'_>,
    f: exact::Scalar,
    g: exact::Scalar,
    t: exact::Variable,
    x: exact::Variable,
    m: usize,
    n: usize,
) -> PyResult<PyExpr> {
    py.detach(|| hirota_derivative(&f.0, &g.0, &t.0, &x.0, m, n))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Construct the terms (unit, wave) of a regular one-soliton tau function.
#[pyfunction]
fn soliton_one(
    py: Python<'_>,
    equation: &str,
    term: &PyExponentialTerm,
) -> PyResult<Vec<PyExponentialTerm>> {
    let equation = soliton_equation(equation)?;
    py.detach(|| equation.one_soliton(&term.0))
        .map(|tau| tau.into_iter().map(PyExponentialTerm).collect())
        .map_err(symrs_error)
}

/// Construct the terms (unit, first wave, second wave, interaction) of a regular two-soliton tau.
#[pyfunction]
fn soliton_two(
    py: Python<'_>,
    equation: &str,
    term1: &PyExponentialTerm,
    term2: &PyExponentialTerm,
) -> PyResult<Vec<PyExponentialTerm>> {
    let equation = soliton_equation(equation)?;
    py.detach(|| equation.two_soliton(&term1.0, &term2.0))
        .map(|tau| tau.into_iter().map(PyExponentialTerm).collect())
        .map_err(symrs_error)
}

/// Collect the nonzero exponential terms in the exact bilinear residual.
#[pyfunction]
fn soliton_bilinear_residual(
    py: Python<'_>,
    equation: &str,
    terms: Vec<PyRef<'_, PyExponentialTerm>>,
) -> PyResult<Vec<PyExponentialTerm>> {
    let equation = soliton_equation(equation)?;
    let tau: Vec<_> = terms.into_iter().map(|term| term.0.clone()).collect();
    let residual = py.detach(|| equation.bilinear_residual(&tau));
    Ok(residual.into_iter().map(PyExponentialTerm).collect())
}

fn jet_coordinate(name: &str) -> Option<JetCoordinate> {
    Some(match name {
        "u" => JetCoordinate::U,
        "x" => JetCoordinate::Ux,
        "t" => JetCoordinate::Ut,
        "xx" => JetCoordinate::Uxx,
        "xt" => JetCoordinate::Uxt,
        "tt" => JetCoordinate::Utt,
        "xxx" => JetCoordinate::Uxxx,
        "xxt" => JetCoordinate::Uxxt,
        "xtt" => JetCoordinate::Uxtt,
        "ttt" => JetCoordinate::Uttt,
        _ => return None,
    })
}

fn soliton_equation(equation: &str) -> PyResult<SolitonEquation> {
    match equation {
        "kdv" => Ok(SolitonEquation::Kdv),
        "boussinesq" => Ok(SolitonEquation::Boussinesq),
        _ => Err(PyValueError::new_err(
            "equation must be 'kdv' or 'boussinesq'",
        )),
    }
}

fn expression_pair(values: &Bound<'_, PyAny>) -> PyResult<[Expr; 2]> {
    let [first, second] = array::<2>(values)?.map(|value| exact::expr(&value));
    Ok([first?, second?])
}

fn symbols<const N: usize>(
    values: Option<&Bound<'_, PyAny>>,
    defaults: [&str; N],
) -> PyResult<[Symbol; N]> {
    match values {
        Some(values) => {
            let values = array::<N>(values)?
                .iter()
                .map(PyExpr::coerce_symbol)
                .collect::<PyResult<Vec<_>>>()?;
            Ok(values.try_into().expect("one symbol per sequence entry"))
        }
        None => Ok(defaults.map(Symbol::new)),
    }
}

fn expression_or_integer(value: Option<&Bound<'_, PyAny>>, default: i32) -> PyResult<Expr> {
    value.map_or_else(|| Ok(Expr::integer(default)), exact::expr)
}

fn conservation_residual(
    py: Python<'_>,
    equation: &SolvedJetEquation,
    density: &Bound<'_, PyAny>,
    flux: &Bound<'_, PyAny>,
) -> PyResult<Expr> {
    let density = exact::expr(density)?;
    let flux = exact::expr(flux)?;
    py.detach(|| equation.conservation_residual(&density, &flux))
        .map_err(symrs_error)
}

type PyDomainCondition = (Option<String>, Vec<PyExpr>);

fn domain_condition(condition: &DomainCondition) -> PyDomainCondition {
    match condition {
        DomainCondition::NonZero(expression) => (None, vec![PyExpr::from_expr(expression.clone())]),
        DomainCondition::Predicate { name, args } => (
            Some(name.to_string()),
            exact::wrap_exprs(args.iter().cloned()),
        ),
    }
}
