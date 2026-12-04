//! Worldsheet CFT/VOA normal-ordered products, composite OPEs, and BRST nilpotency.

use num_rational::BigRational;
use num_traits::One;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use symrs::Expr;
use symrs_string::cft::affine::AffineAlgebra;
use symrs_string::cft::algebras::{
    install_bc as rust_install_bc, install_beta_gamma as rust_install_beta_gamma,
    install_free_boson as rust_install_free_boson,
    install_free_fermion as rust_install_free_fermion,
    install_super_virasoro as rust_install_super_virasoro,
    install_virasoro as rust_install_virasoro, install_w3 as rust_install_w3,
};
use symrs_string::cft::brst::{BosonicBrst, RnsBrst};
use symrs_string::cft::contour::{
    ContourCharge, is_total_derivative as rust_is_total_derivative,
    mod_total_derivative as rust_mod_total_derivative,
};
use symrs_string::cft::{Field, Generator, Jet, OpeAlgebra, Parity};

use crate::coerce::{expr, fraction, items};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex, rational_latex, symbol_latex};
use crate::display::html::{card, details, table};
use crate::support::symrs_error;

/// Registers the CFT operators on the string submodule.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyParity>()?;
    module.add_class::<PyGenerator>()?;
    module.add_class::<PyField>()?;
    module.add_class::<PyOpeAlgebra>()?;
    module.add_class::<PyAffineAlgebra>()?;
    module.add_class::<PyContourCharge>()?;
    module.add_class::<PyBosonicBrst>()?;
    module.add_class::<PyRnsBrst>()?;
    module.add_function(wrap_pyfunction!(install_free_boson, module)?)?;
    module.add_function(wrap_pyfunction!(install_free_fermion, module)?)?;
    module.add_function(wrap_pyfunction!(install_bc, module)?)?;
    module.add_function(wrap_pyfunction!(install_beta_gamma, module)?)?;
    module.add_function(wrap_pyfunction!(install_virasoro, module)?)?;
    module.add_function(wrap_pyfunction!(install_super_virasoro, module)?)?;
    module.add_function(wrap_pyfunction!(install_w3, module)?)?;
    module.add_function(wrap_pyfunction!(su2_affine, module)?)?;
    module.add_function(wrap_pyfunction!(bosonic_brst, module)?)?;
    module.add_function(wrap_pyfunction!(rns_brst, module)?)?;
    module.add_function(wrap_pyfunction!(is_total_derivative, module)?)?;
    module.add_function(wrap_pyfunction!(mod_total_derivative, module)?)?;
    module.add_function(wrap_pyfunction!(brst_nilpotency_residual, module)?)?;
    module.add(
        "__doc__",
        "Worldsheet CFT/VOA local fields, normal-ordered products, composite OPEs, Jacobi checks, and BRST nilpotency.",
    )?;
    Ok(())
}

/// The parity of a generator and all of its derivatives.
#[pyclass(
    eq,
    eq_int,
    from_py_object,
    frozen,
    name = "Parity",
    module = "symrs.string.cft"
)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PyParity {
    Bosonic,
    Fermionic,
}

impl From<PyParity> for Parity {
    fn from(value: PyParity) -> Self {
        match value {
            PyParity::Bosonic => Self::Bosonic,
            PyParity::Fermionic => Self::Fermionic,
        }
    }
}

impl From<Parity> for PyParity {
    fn from(value: Parity) -> Self {
        match value {
            Parity::Bosonic => Self::Bosonic,
            Parity::Fermionic => Self::Fermionic,
        }
    }
}

/// A generating field, ordered by name, parity, then conformal weight.
#[pyclass(frozen, eq, hash, name = "Generator", module = "symrs.string.cft")]
#[derive(Eq, Hash, PartialEq)]
pub struct PyGenerator(Generator);

#[pymethods]
impl PyGenerator {
    /// Constructs a generator from an exact rational conformal weight.
    #[new]
    fn new(name: String, parity: PyParity, weight: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(Generator::new(
            name,
            parity.into(),
            PyExpr::coerce_rational(weight)?,
        )))
    }

    #[getter]
    fn name(&self) -> String {
        self.0.name().to_owned()
    }

    #[getter]
    fn parity(&self) -> PyParity {
        self.0.parity().into()
    }

    #[getter]
    fn weight(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.weight())
    }

    /// The generator as a one-word field.
    fn field(&self) -> PyField {
        PyField(self.0.field())
    }

    fn __repr__(&self) -> String {
        format!(
            "Generator({:?}, {:?}, {})",
            self.0.name(),
            self.0.parity(),
            self.0.weight()
        )
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r#"{}\qquad h={}"#,
            symbol_latex(self.0.name()),
            rational_latex(self.0.weight())
        ))
    }
}

/// A finite linear combination of normal-ordered words in generator jets.
#[pyclass(frozen, eq, name = "Field", module = "symrs.string.cft")]
#[derive(Eq, PartialEq)]
pub struct PyField(Field);

#[pymethods]
impl PyField {
    #[staticmethod]
    fn zero() -> Self {
        Self(Field::zero())
    }

    #[staticmethod]
    fn one() -> Self {
        Self(Field::one())
    }

    /// Multiplies the vacuum by an exact formal scalar.
    #[staticmethod]
    fn scalar(py: Python<'_>, coefficient: &Bound<'_, PyAny>) -> PyResult<Self> {
        let coefficient = expr(coefficient)?;
        py.detach(|| Field::try_scalar(coefficient))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Builds a unit-coefficient word from `(generator, derivative_order)` jets.
    #[staticmethod]
    fn word(jets: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mut entries = Vec::new();
        for jet in items(jets)? {
            let jet = jet?;
            let generator = jet.get_item(0)?.extract::<PyRef<'_, PyGenerator>>()?;
            entries.push(Jet {
                generator: generator.0.clone(),
                order: jet.get_item(1)?.extract()?,
            });
        }
        Ok(Self(Field::word(entries)))
    }

    /// The `(coefficient, [(generator, derivative_order), ...])` terms in canonical order.
    fn terms(&self) -> Vec<(PyExpr, Vec<(PyGenerator, usize)>)> {
        self.0
            .terms()
            .map(|(jets, coefficient)| {
                (
                    PyExpr::from_expr(coefficient.clone()),
                    jets.iter()
                        .map(|jet| (PyGenerator(jet.generator.clone()), jet.order))
                        .collect(),
                )
            })
            .collect()
    }

    fn is_zero(&self) -> bool {
        self.0.is_zero()
    }

    fn scale(&self, py: Python<'_>, factor: &Bound<'_, PyAny>) -> PyResult<Self> {
        let factor = expr(factor)?;
        py.detach(|| self.0.try_scale(factor))
            .map(Self)
            .map_err(symrs_error)
    }

    fn __add__(&self, py: Python<'_>, other: &PyField) -> PyResult<Self> {
        py.detach(|| self.0.try_plus(&other.0))
            .map(Self)
            .map_err(symrs_error)
    }

    fn __sub__(&self, py: Python<'_>, other: &PyField) -> PyResult<Self> {
        py.detach(|| self.0.try_minus(&other.0))
            .map(Self)
            .map_err(symrs_error)
    }

    fn __neg__(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.try_scale(Expr::integer(-1)))
            .map(Self)
            .map_err(symrs_error)
    }

    fn __mul__(&self, py: Python<'_>, factor: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.scale(py, factor)
    }

    fn __rmul__(&self, py: Python<'_>, factor: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.scale(py, factor)
    }

    fn __repr__(&self) -> String {
        format!("Field({} terms)", self.0.terms().count())
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&field_latex(&self.0))
    }
}

/// Generator data of a filtered, freely generated vertex superalgebra.
#[pyclass(name = "OpeAlgebra", module = "symrs.string.cft")]
pub struct PyOpeAlgebra(OpeAlgebra);

#[pymethods]
impl PyOpeAlgebra {
    #[new]
    fn new() -> Self {
        Self(OpeAlgebra::default())
    }

    /// Installs a homogeneous OPE from one-based pole orders to fields.
    fn register(
        &mut self,
        py: Python<'_>,
        a: &PyGenerator,
        b: &PyGenerator,
        poles: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let entries = field_entries(poles)?;
        py.detach(|| self.0.register(&a.0, &b.0, entries))
            .map_err(symrs_error)
    }

    /// The singular coefficients in the OPE of two fields, keyed by pole order.
    fn ope(&self, py: Python<'_>, a: &PyField, b: &PyField) -> PyResult<Py<PyDict>> {
        let poles = py.detach(|| self.0.ope(&a.0, &b.0));
        let dict = PyDict::new(py);
        for (order, field) in poles {
            dict.set_item(order, PyField(field))?;
        }
        Ok(dict.unbind())
    }

    /// The (-1)-product, linear in each argument and generally nonassociative.
    fn normal(&self, py: Python<'_>, a: &PyField, b: &PyField) -> PyField {
        PyField(py.detach(|| self.0.normal(&a.0, &b.0)))
    }

    /// Translation acting by Leibniz on a word before PBW straightening.
    #[pyo3(signature = (field, order = 1))]
    fn derivative(&self, py: Python<'_>, field: &PyField, order: usize) -> PyField {
        PyField(py.detach(|| self.0.derivative(&field.0, order)))
    }

    /// The graded mode-commutator residual at every positive pole pair.
    fn jacobi(
        &self,
        py: Python<'_>,
        a: &PyField,
        b: &PyField,
        c: &PyField,
    ) -> PyResult<Py<PyDict>> {
        let residual = py.detach(|| self.0.jacobi(&a.0, &b.0, &c.0));
        let dict = PyDict::new(py);
        for ((left, right), field) in residual {
            dict.set_item((left, right), PyField(field))?;
        }
        Ok(dict.unbind())
    }

    fn __repr__(&self) -> String {
        "OpeAlgebra()".to_owned()
    }

    fn _repr_html_(&self) -> String {
        let generators = self.0.generators();
        let count = generators.len();
        let rows: Vec<_> = generators
            .take(12)
            .map(|g| {
                let parity = match g.parity() {
                    Parity::Bosonic => "Bosonic",
                    Parity::Fermionic => "Fermionic",
                };
                vec![
                    g.name().to_owned(),
                    parity.to_owned(),
                    inline_math(&rational_latex(g.weight())),
                ]
            })
            .collect();
        let summary = card(
            "OPE algebra",
            "Generating fields of the vertex superalgebra",
            &[("Generators", count.to_string())],
        );
        summary
            + &details(
                &format!("Generator rows ({} of {count})", rows.len()),
                &table(&["Generator", "Parity", "Weight"], &rows),
            )
    }
}

/// An affine current algebra with a scalar-shift Sugawara stress tensor.
#[pyclass(frozen, name = "AffineAlgebra", module = "symrs.string.cft")]
pub struct PyAffineAlgebra(AffineAlgebra);

#[pymethods]
impl PyAffineAlgebra {
    /// The ordered current basis.
    #[getter]
    fn currents(&self) -> Vec<PyGenerator> {
        self.0.currents().iter().cloned().map(PyGenerator).collect()
    }

    /// A snapshot of the OPE algebra containing the current generators.
    #[getter]
    fn algebra(&self) -> PyOpeAlgebra {
        PyOpeAlgebra(self.0.algebra().clone())
    }

    /// The Sugawara stress tensor, or ValueError at the critical level.
    fn sugawara(&self, py: Python<'_>) -> PyResult<PyField> {
        py.detach(|| self.0.sugawara())
            .map(PyField)
            .map_err(symrs_error)
    }

    /// The Sugawara central charge, or ValueError at the critical level.
    fn central_charge(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| self.0.central_charge())
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn __repr__(&self) -> String {
        "AffineAlgebra()".to_owned()
    }

    fn _repr_html_(&self) -> String {
        card(
            "Affine current algebra",
            "Current basis in the Sugawara construction",
            &[
                ("Currents", self.0.currents().len().to_string()),
                (
                    "Basis preview",
                    self.0
                        .currents()
                        .iter()
                        .take(12)
                        .map(|g| g.name())
                        .collect::<Vec<_>>()
                        .join(", "),
                ),
            ],
        )
    }
}

/// An integrated local current represented by a field before taking the quotient.
#[pyclass(frozen, name = "ContourCharge", module = "symrs.string.cft")]
#[derive(Clone)]
pub struct PyContourCharge(ContourCharge);

#[pymethods]
impl PyContourCharge {
    #[new]
    fn new(current: &PyField) -> Self {
        Self(ContourCharge::new(current.0.clone()))
    }

    #[getter]
    fn current(&self) -> PyField {
        PyField(self.0.current().clone())
    }

    /// Acts on a field by the coefficient of the simple pole.
    fn act(&self, py: Python<'_>, algebra: &PyOpeAlgebra, field: &PyField) -> PyField {
        PyField(py.detach(|| self.0.act(&algebra.0, &field.0)))
    }

    /// The graded contour commutator as a representative reduced modulo derivatives.
    fn bracket(&self, py: Python<'_>, algebra: &PyOpeAlgebra, other: &PyContourCharge) -> PyField {
        PyField(py.detach(|| self.0.bracket(&algebra.0, &other.0)))
    }

    fn __repr__(&self) -> String {
        "ContourCharge(<field>)".to_owned()
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&charge_latex(&self.0))
    }
}

/// A Virasoro matter sector with the fermionic reparametrization ghosts.
#[pyclass(frozen, name = "BosonicBrst", module = "symrs.string.cft")]
pub struct PyBosonicBrst(BosonicBrst);

#[pymethods]
impl PyBosonicBrst {
    #[getter]
    fn matter_stress(&self) -> PyGenerator {
        PyGenerator(self.0.matter_stress.clone())
    }

    #[getter]
    fn b(&self) -> PyGenerator {
        PyGenerator(self.0.b.clone())
    }

    #[getter]
    fn c(&self) -> PyGenerator {
        PyGenerator(self.0.c.clone())
    }

    #[getter]
    fn charge(&self) -> PyContourCharge {
        PyContourCharge(self.0.charge.clone())
    }

    /// The contour anticommutator modulo total derivatives.
    fn nilpotency_residual(&self, py: Python<'_>, algebra: &PyOpeAlgebra) -> PyField {
        PyField(py.detach(|| self.0.charge.bracket(&algebra.0, &self.0.charge)))
    }

    fn __repr__(&self) -> String {
        "BosonicBrst()".to_owned()
    }

    fn _repr_html_(&self) -> String {
        card(
            "Bosonic BRST charge",
            "Virasoro matter and reparametrization ghosts",
            &[
                (
                    "Matter stress tensor",
                    self.0.matter_stress.name().to_owned(),
                ),
                ("Charge", inline_math(&charge_latex(&self.0.charge))),
            ],
        )
    }
}

/// An N=1 super-Virasoro sector with reparametrization ghosts and superghosts.
#[pyclass(frozen, name = "RnsBrst", module = "symrs.string.cft")]
pub struct PyRnsBrst(RnsBrst);

#[pymethods]
impl PyRnsBrst {
    #[getter]
    fn matter_stress(&self) -> PyGenerator {
        PyGenerator(self.0.matter_stress.clone())
    }

    #[getter]
    fn matter_supercurrent(&self) -> PyGenerator {
        PyGenerator(self.0.matter_supercurrent.clone())
    }

    #[getter]
    fn b(&self) -> PyGenerator {
        PyGenerator(self.0.b.clone())
    }

    #[getter]
    fn c(&self) -> PyGenerator {
        PyGenerator(self.0.c.clone())
    }

    #[getter]
    fn beta(&self) -> PyGenerator {
        PyGenerator(self.0.beta.clone())
    }

    #[getter]
    fn gamma(&self) -> PyGenerator {
        PyGenerator(self.0.gamma.clone())
    }

    #[getter]
    fn charge(&self) -> PyContourCharge {
        PyContourCharge(self.0.charge.clone())
    }

    /// The contour anticommutator modulo total derivatives.
    fn nilpotency_residual(&self, py: Python<'_>, algebra: &PyOpeAlgebra) -> PyField {
        PyField(py.detach(|| self.0.charge.bracket(&algebra.0, &self.0.charge)))
    }

    fn __repr__(&self) -> String {
        "RnsBrst()".to_owned()
    }

    fn _repr_html_(&self) -> String {
        card(
            "RNS BRST charge",
            "Super-Virasoro matter, ghosts and superghosts",
            &[
                (
                    "Matter stress tensor",
                    self.0.matter_stress.name().to_owned(),
                ),
                (
                    "Matter supercurrent",
                    self.0.matter_supercurrent.name().to_owned(),
                ),
                ("Charge", inline_math(&charge_latex(&self.0.charge))),
            ],
        )
    }
}

/// Installs a weight-one Heisenberg current with `J(z)J(w) ~ (z-w)^-2`.
#[pyfunction]
#[pyo3(signature = (algebra, name = "J"))]
fn install_free_boson(
    py: Python<'_>,
    mut algebra: PyRefMut<'_, PyOpeAlgebra>,
    name: &str,
) -> PyResult<PyGenerator> {
    let inner: &mut OpeAlgebra = &mut algebra.0;
    py.detach(|| rust_install_free_boson(inner, name))
        .map(PyGenerator)
        .map_err(symrs_error)
}

/// Installs a weight-1/2 Majorana fermion with `psi(z)psi(w) ~ (z-w)^-1`.
#[pyfunction]
#[pyo3(signature = (algebra, name = "psi"))]
fn install_free_fermion(
    py: Python<'_>,
    mut algebra: PyRefMut<'_, PyOpeAlgebra>,
    name: &str,
) -> PyResult<PyGenerator> {
    let inner: &mut OpeAlgebra = &mut algebra.0;
    py.detach(|| rust_install_free_fermion(inner, name))
        .map(PyGenerator)
        .map_err(symrs_error)
}

/// Installs a fermionic `(b, c)` pair of weights `(b_weight, 1 - b_weight)`.
#[pyfunction]
#[pyo3(signature = (algebra, b_name = "b", c_name = "c", b_weight = None))]
fn install_bc(
    py: Python<'_>,
    mut algebra: PyRefMut<'_, PyOpeAlgebra>,
    b_name: &str,
    c_name: &str,
    b_weight: Option<&Bound<'_, PyAny>>,
) -> PyResult<(PyGenerator, PyGenerator)> {
    let b_weight = match b_weight {
        Some(value) => PyExpr::coerce_rational(value)?,
        None => BigRational::from_integer(2.into()),
    };
    let inner: &mut OpeAlgebra = &mut algebra.0;
    py.detach(|| rust_install_bc(inner, b_name, c_name, b_weight))
        .map(|(b, c)| (PyGenerator(b), PyGenerator(c)))
        .map_err(symrs_error)
}

/// Installs a bosonic `(beta, gamma)` pair of weights `(beta_weight, 1 - beta_weight)`.
#[pyfunction]
#[pyo3(signature = (algebra, beta_name = "beta", gamma_name = "gamma", beta_weight = None))]
fn install_beta_gamma(
    py: Python<'_>,
    mut algebra: PyRefMut<'_, PyOpeAlgebra>,
    beta_name: &str,
    gamma_name: &str,
    beta_weight: Option<&Bound<'_, PyAny>>,
) -> PyResult<(PyGenerator, PyGenerator)> {
    let beta_weight = match beta_weight {
        Some(value) => PyExpr::coerce_rational(value)?,
        None => BigRational::new(3.into(), 2.into()),
    };
    let inner: &mut OpeAlgebra = &mut algebra.0;
    py.detach(|| rust_install_beta_gamma(inner, beta_name, gamma_name, beta_weight))
        .map(|(beta, gamma)| (PyGenerator(beta), PyGenerator(gamma)))
        .map_err(symrs_error)
}

/// Installs a Virasoro generator of an exact formal central charge.
#[pyfunction]
#[pyo3(signature = (algebra, name, central_charge))]
fn install_virasoro(
    py: Python<'_>,
    mut algebra: PyRefMut<'_, PyOpeAlgebra>,
    name: &str,
    central_charge: &Bound<'_, PyAny>,
) -> PyResult<PyGenerator> {
    let central_charge = checked_coefficient(py, central_charge, "central charge")?;
    let inner: &mut OpeAlgebra = &mut algebra.0;
    py.detach(|| rust_install_virasoro(inner, name, central_charge))
        .map(PyGenerator)
        .map_err(symrs_error)
}

/// Installs the N=1 super-Virasoro pair `(T, G)` of a formal central charge.
#[pyfunction]
#[pyo3(signature = (algebra, t_name, g_name, central_charge))]
fn install_super_virasoro(
    py: Python<'_>,
    mut algebra: PyRefMut<'_, PyOpeAlgebra>,
    t_name: &str,
    g_name: &str,
    central_charge: &Bound<'_, PyAny>,
) -> PyResult<(PyGenerator, PyGenerator)> {
    let central_charge = checked_coefficient(py, central_charge, "central charge")?;
    let inner: &mut OpeAlgebra = &mut algebra.0;
    py.detach(|| rust_install_super_virasoro(inner, t_name, g_name, central_charge))
        .map(|(t, g)| (PyGenerator(t), PyGenerator(g)))
        .map_err(symrs_error)
}

/// Installs the Zamolodchikov W3 generators `(T, W)` of a formal central charge.
#[pyfunction]
#[pyo3(signature = (algebra, t_name, w_name, central_charge))]
fn install_w3(
    py: Python<'_>,
    mut algebra: PyRefMut<'_, PyOpeAlgebra>,
    t_name: &str,
    w_name: &str,
    central_charge: &Bound<'_, PyAny>,
) -> PyResult<(PyGenerator, PyGenerator)> {
    let central_charge = checked_coefficient(py, central_charge, "central charge")?;
    let inner: &mut OpeAlgebra = &mut algebra.0;
    py.detach(|| rust_install_w3(inner, t_name, w_name, central_charge))
        .map(|(t, w)| (PyGenerator(t), PyGenerator(w)))
        .map_err(symrs_error)
}

/// Constructs the complexified su(2) current algebra at an exact level.
#[pyfunction]
fn su2_affine(py: Python<'_>, level: &Bound<'_, PyAny>) -> PyResult<PyAffineAlgebra> {
    let level = checked_coefficient(py, level, "level")?;
    py.detach(|| AffineAlgebra::su2(level))
        .map(PyAffineAlgebra)
        .map_err(symrs_error)
}

/// Installs a Virasoro matter sector and the reparametrization ghosts under `T_m`, `b`, `c`.
#[pyfunction]
fn bosonic_brst(
    py: Python<'_>,
    mut algebra: PyRefMut<'_, PyOpeAlgebra>,
    matter_c: &Bound<'_, PyAny>,
) -> PyResult<PyBosonicBrst> {
    let matter_c = checked_coefficient(py, matter_c, "matter central charge")?;
    let inner: &mut OpeAlgebra = &mut algebra.0;
    py.detach(|| BosonicBrst::install(inner, matter_c))
        .map(PyBosonicBrst)
        .map_err(symrs_error)
}

/// Installs a super-Virasoro matter sector with ghosts and superghosts.
#[pyfunction]
fn rns_brst(
    py: Python<'_>,
    mut algebra: PyRefMut<'_, PyOpeAlgebra>,
    matter_c: &Bound<'_, PyAny>,
) -> PyResult<PyRnsBrst> {
    let matter_c = checked_coefficient(py, matter_c, "matter central charge")?;
    let inner: &mut OpeAlgebra = &mut algebra.0;
    py.detach(|| RnsBrst::install(inner, matter_c))
        .map(PyRnsBrst)
        .map_err(symrs_error)
}

/// Whether a local field is a total derivative.
#[pyfunction]
fn is_total_derivative(py: Python<'_>, algebra: &PyOpeAlgebra, field: &PyField) -> bool {
    py.detach(|| rust_is_total_derivative(&algebra.0, &field.0))
}

/// A canonical representative in the quotient by total derivatives.
#[pyfunction]
fn mod_total_derivative(py: Python<'_>, algebra: &PyOpeAlgebra, field: &PyField) -> PyField {
    PyField(py.detach(|| rust_mod_total_derivative(&algebra.0, &field.0)))
}

/// The contour anticommutator of a BRST charge with itself modulo total derivatives.
#[pyfunction]
fn brst_nilpotency_residual(
    py: Python<'_>,
    algebra: &PyOpeAlgebra,
    charge: &PyContourCharge,
) -> PyField {
    let current = &charge.0;
    PyField(py.detach(|| current.bracket(&algebra.0, current)))
}

fn checked_coefficient(py: Python<'_>, value: &Bound<'_, PyAny>, role: &str) -> PyResult<Expr> {
    let coefficient = expr(value)?;
    py.detach(|| Field::try_scalar(coefficient.clone()))
        .map(|_| ())
        .map_err(|error| {
            PyValueError::new_err(format!(
                "{role} must be representable as a formal rational function: {error}"
            ))
        })?;
    Ok(coefficient)
}

fn field_entries(poles: &Bound<'_, PyAny>) -> PyResult<Vec<(usize, Field)>> {
    let iterable = if poles.hasattr("items")? {
        poles.call_method0("items")?
    } else {
        poles.clone()
    };
    items(&iterable)?
        .map(|item| {
            let item = item?;
            let order: usize = item.get_item(0)?.extract()?;
            let field = item.get_item(1)?.extract::<PyRef<'_, PyField>>()?;
            Ok((order, field.0.clone()))
        })
        .collect()
}

fn charge_latex(charge: &ContourCharge) -> String {
    format!(
        r"\operatorname{{Res}}_z\!\left[{}\right]",
        field_latex(charge.current())
    )
}

fn field_latex(field: &Field) -> String {
    let mut terms = Vec::new();
    for (i, (jets, coefficient)) in field.terms().enumerate() {
        if i == 12 {
            terms.push(r"\cdots".to_owned());
            break;
        }
        let is_unit = coefficient.as_rational().is_some_and(One::is_one);
        let coefficient = latex(coefficient);
        if jets.is_empty() {
            terms.push(format!(r"\left({coefficient}\right)"));
            continue;
        }
        let word = jets.iter().map(jet_latex).collect::<Vec<_>>().join(r"\,");
        let word = format!(r"\mathopen{{:}}{word}\mathclose{{:}}");
        if is_unit {
            terms.push(word);
        } else {
            terms.push(format!(r"\left({coefficient}\right){word}"));
        }
    }
    if terms.is_empty() {
        "0".to_owned()
    } else {
        terms.join("+")
    }
}

fn jet_latex(jet: &Jet) -> String {
    let name = symbol_latex(jet.generator.name());
    match jet.order {
        0 => name,
        1 => format!(r"\partial {name}"),
        order => format!(r"\partial^{{{order}}} {name}"),
    }
}
