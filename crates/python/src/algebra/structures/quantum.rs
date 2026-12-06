//! Exact finite Hopf and quantum sl(2) calculations.
use crate::coerce::{Rows, Scalar, guarded_matrix_rows};
use crate::core::{PyExpr, latex::inline_math};
use crate::display::html;
use crate::support::symrs_error;
use pyo3::{exceptions::PyValueError, prelude::*};
use std::collections::BTreeMap;
use symrs::math::{
    lie::SimpleLieType,
    quantum_group::{
        self as qg, ClebschGordan, HighestWeightModule, HopfAlgebra, PbwMonomial, QuantumSl2,
    },
};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyHopfAlgebra>()?;
    module.add_class::<PyUqSl2>()?;
    module.add_function(wrap_pyfunction!(q_serre_relations, module)?)?;
    module.add_function(wrap_pyfunction!(q_number, module)?)?;
    module.add_function(wrap_pyfunction!(quantum_r_matrix, module)?)?;
    module.add_function(wrap_pyfunction!(verify_quantum_yang_baxter, module)?)?;
    module.add_function(wrap_pyfunction!(q_clebsch_gordan, module)?)?;
    Ok(())
}

#[pyclass(frozen, name = "HopfAlgebra", module = "symrs.algebra")]
struct PyHopfAlgebra(HopfAlgebra);

#[pymethods]
impl PyHopfAlgebra {
    #[staticmethod]
    fn sweedler(py: Python<'_>) -> PyResult<Self> {
        py.detach(HopfAlgebra::sweedler)
            .map(Self)
            .map_err(symrs_error)
    }
    #[staticmethod]
    fn group_algebra(py: Python<'_>, product: Vec<Vec<usize>>) -> PyResult<Self> {
        py.detach(|| HopfAlgebra::group_algebra(&product))
            .map(Self)
            .map_err(symrs_error)
    }
    #[getter]
    fn dimension(&self) -> usize {
        self.0.dimension()
    }
    fn verify_axioms(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| self.0.verify_axioms()).map_err(symrs_error)
    }
    fn unit(&self) -> BTreeMap<usize, PyExpr> {
        self.0
            .unit()
            .into_iter()
            .map(|(i, v)| (i, PyExpr::from_expr(v.to_expr())))
            .collect()
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Hopf algebra",
            "Exact finite-dimensional algebra",
            &[("Dimension", self.0.dimension().to_string())],
        )
    }
}

#[pyclass(frozen, name = "UqSl2", module = "symrs.algebra")]
struct PyUqSl2(QuantumSl2);

#[pymethods]
impl PyUqSl2 {
    #[new]
    fn new(q: Scalar) -> PyResult<Self> {
        QuantumSl2::new(&q.0).map(Self).map_err(symrs_error)
    }
    fn pbw_multiply(
        &self,
        py: Python<'_>,
        left: PbwPowers,
        right: PbwPowers,
    ) -> PyResult<BTreeMap<PbwPowers, PyExpr>> {
        py.detach(|| {
            let product = self
                .0
                .pbw_multiply(
                    &self.0.basis(monomial(left)),
                    &self.0.basis(monomial(right)),
                )
                .map_err(symrs_error)?;
            product
                .into_iter()
                .map(|(m, c)| {
                    Ok((
                        (m.f_power(), m.k_power(), m.e_power()),
                        PyExpr::from_expr(c.to_expr().map_err(symrs_error)?),
                    ))
                })
                .collect()
        })
    }
    fn verify_hopf_axioms_on(&self, py: Python<'_>, monomials: Vec<PbwPowers>) -> PyResult<bool> {
        py.detach(|| {
            self.0
                .verify_hopf_axioms_on(&monomials.into_iter().map(monomial).collect::<Vec<_>>())
        })
        .map_err(symrs_error)
    }
    fn _repr_latex_(&self) -> String {
        inline_math(r"U_q(\mathfrak{sl}_2)")
    }
}

#[pyfunction]
fn q_number(py: Python<'_>, n: i64, q: Scalar) -> PyResult<PyExpr> {
    py.detach(|| qg::q_number(n, &q.0))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}
#[pyfunction]
fn q_serre_relations(
    py: Python<'_>,
    family: &str,
    rank: usize,
    q: Scalar,
) -> PyResult<Vec<SerreRow>> {
    let kind = match (family, rank) {
        ("A", r) => SimpleLieType::A(r),
        ("B", r) => SimpleLieType::B(r),
        ("C", r) => SimpleLieType::C(r),
        ("D", r) => SimpleLieType::D(r),
        ("G", 2) => SimpleLieType::G2,
        ("F", 4) => SimpleLieType::F4,
        ("E", 6) => SimpleLieType::E6,
        ("E", 7) => SimpleLieType::E7,
        ("E", 8) => SimpleLieType::E8,
        _ => return Err(PyValueError::new_err("unknown simple Lie family and rank")),
    };
    py.detach(|| qg::q_serre_relations(kind, &q.0))
        .map(|relations| {
            relations
                .into_iter()
                .map(|r| {
                    (
                        r.repeated_generator,
                        r.middle_generator,
                        r.terms
                            .into_iter()
                            .map(|t| {
                                (
                                    t.left_power,
                                    t.right_power,
                                    PyExpr::from_expr(t.coefficient),
                                )
                            })
                            .collect(),
                    )
                })
                .collect()
        })
        .map_err(symrs_error)
}
#[pyfunction]
fn quantum_r_matrix(py: Python<'_>, q_half: Scalar, left: u32, right: u32) -> PyResult<Rows> {
    let value = py
        .detach(|| {
            qg::universal_r(
                &HighestWeightModule::new(left, &q_half.0)?,
                &HighestWeightModule::new(right, &q_half.0)?,
            )
        })
        .map_err(symrs_error)?;
    guarded_matrix_rows(&value)
}
#[pyfunction]
fn verify_quantum_yang_baxter(
    py: Python<'_>,
    q_half: Scalar,
    left: u32,
    middle: u32,
    right: u32,
) -> PyResult<bool> {
    py.detach(|| {
        qg::verify_yang_baxter(
            &HighestWeightModule::new(left, &q_half.0)?,
            &HighestWeightModule::new(middle, &q_half.0)?,
            &HighestWeightModule::new(right, &q_half.0)?,
        )
    })
    .map_err(symrs_error)
}
#[pyfunction]
fn q_clebsch_gordan(
    py: Python<'_>,
    q_half: Scalar,
    left: u32,
    right: u32,
    channel: usize,
    column: usize,
) -> PyResult<Option<BTreeMap<(usize, usize), PyExpr>>> {
    py.detach(|| {
        let table = HighestWeightModule::new(left, &q_half.0)
            .and_then(|left| ClebschGordan::new(left, HighestWeightModule::new(right, &q_half.0)?))
            .map_err(symrs_error)?;
        table
            .coefficients(channel, column)
            .map(|row| {
                row.iter()
                    .map(|(&ij, c)| Ok((ij, PyExpr::from_expr(c.to_expr().map_err(symrs_error)?))))
                    .collect()
            })
            .transpose()
    })
}

type PbwPowers = (u32, i64, u32);
type SerreRow = (usize, usize, Vec<(u32, u32, PyExpr)>);
fn monomial((f, k, e): PbwPowers) -> PbwMonomial {
    PbwMonomial::new(f, k, e)
}
