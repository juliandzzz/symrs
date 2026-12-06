//! Exact affine finite-element mass, stiffness, and load assembly.

use std::borrow::Cow;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PySequenceMethods;
use symrs::discretize::fem::{
    AffineMap, FemCodegenTarget, FemForm, LocalAssembly, ReferenceElement,
};
use symrs::{Expr, Polynomial, Symbol};

use super::{KernelTarget, array, sequence};
use crate::algebra::PyPolynomial;
use crate::coerce as exact;
use crate::core::PyExpr;
use crate::core::latex::{bmatrix, inline_math, latex};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyFemAffineMap>()?;
    module.add_class::<PyFemElement>()?;
    module.add_function(wrap_pyfunction!(fem_element, module)?)
}

/// An exact affine map from reference to physical coordinates.
#[pyclass(frozen, name = "FemAffineMap", module = "symrs.pde_discretize")]
struct PyFemAffineMap(AffineMap);

#[pymethods]
impl PyFemAffineMap {
    /// Map the reference endpoints `(-1, 1)` to `(first, second)` in that order.
    #[staticmethod]
    fn interval(first: &Bound<'_, PyAny>, second: &Bound<'_, PyAny>) -> PyResult<Self> {
        AffineMap::interval(exact::rational(first)?, exact::rational(second)?)
            .map(Self)
            .map_err(symrs_error)
    }

    /// Map a planar cell by `physical = origin + jacobian * reference`.
    #[staticmethod]
    fn plane(origin: &Bound<'_, PyAny>, jacobian: &Bound<'_, PyAny>) -> PyResult<Self> {
        let origin = rational_pair(origin)?;
        let [first, second] = array::<2>(jacobian)?;
        let jacobian = [rational_pair(&first)?, rational_pair(&second)?];
        AffineMap::plane(origin, jacobian)
            .map(Self)
            .map_err(symrs_error)
    }
}

/// Exact local element matrices and their optional binary64 code generation.
#[pyclass(frozen, name = "FemElement", module = "symrs.pde_discretize")]
struct PyFemElement {
    element: ReferenceElement,
    map: AffineMap,
    coordinates: Vec<Symbol>,
    mass: LocalAssembly,
    stiffness: LocalAssembly,
}

#[pymethods]
impl PyFemElement {
    fn _repr_latex_(&self) -> String {
        let render = |assembly: &LocalAssembly| {
            bmatrix(
                assembly
                    .entries()
                    .chunks_exact(assembly.shape().1)
                    .map(|row| row.iter().map(latex)),
            )
        };
        inline_math(&format!(
            r"M = {} \qquad K = {}",
            render(&self.mass),
            render(&self.stiffness)
        ))
    }

    /// Reference coordinates of each row/column's degree of freedom.
    #[getter]
    fn nodes(&self, py: Python<'_>) -> PyResult<Vec<Vec<Py<PyAny>>>> {
        self.element
            .nodes()
            .iter()
            .map(|node| {
                node.iter()
                    .map(|coordinate| exact::fraction(py, coordinate))
                    .collect()
            })
            .collect()
    }

    #[getter]
    fn mass(&self) -> Vec<Vec<PyExpr>> {
        matrix(&self.mass)
    }

    #[getter]
    fn stiffness(&self) -> Vec<Vec<PyExpr>> {
        matrix(&self.stiffness)
    }

    /// Assemble the exact local load vector in node order for a physical source.
    /// Use a Polynomial in the physical coordinates or an exact rational constant.
    fn load(&self, py: Python<'_>, source: &Bound<'_, PyAny>) -> PyResult<Vec<PyExpr>> {
        let source = coefficient(Some(source))?;
        let load = py
            .detach(|| {
                self.element
                    .assemble(&self.map, &self.coordinates, FemForm::Load(&source))
            })
            .map_err(symrs_error)?;
        Ok(exact::wrap_exprs(load.entries().iter().cloned()))
    }

    /// Runtime scalar parameter names in the order used by the generated kernel.
    #[pyo3(signature = (form="mass"))]
    fn parameters(&self, form: &str) -> PyResult<Vec<String>> {
        let assembly = self.assembly(form)?;
        Ok(assembly
            .parameters()
            .into_iter()
            .map(|symbol| symbol.name().to_owned())
            .collect())
    }

    /// Emit `symrs_fem_<name>` in C99 or Rust, defaulting `name` to `form`.
    /// The kernel writes (C99) or returns (Rust) entries in row-major order.
    #[pyo3(signature = (target, *, form="mass", name=None))]
    fn emit_kernel(
        &self,
        py: Python<'_>,
        target: &str,
        form: &str,
        name: Option<&str>,
    ) -> PyResult<String> {
        let target = match KernelTarget::parse(target)? {
            KernelTarget::C99 => FemCodegenTarget::C99,
            KernelTarget::Rust => FemCodegenTarget::Rust,
        };
        let assembly = self.assembly(form)?;
        let name = name.unwrap_or(form);
        py.detach(|| assembly.generate_source(target, name))
            .map_err(symrs_error)
    }
}

impl PyFemElement {
    fn assembly(&self, form: &str) -> PyResult<&LocalAssembly> {
        match form {
            "mass" => Ok(&self.mass),
            "stiffness" => Ok(&self.stiffness),
            _ => Err(PyValueError::new_err("form must be 'mass' or 'stiffness'")),
        }
    }
}

#[pyfunction]
#[pyo3(signature = (element, coordinates, affine, density, conductivity))]
fn fem_element(
    py: Python<'_>,
    element: &str,
    coordinates: Option<&Bound<'_, PyAny>>,
    affine: Option<&PyFemAffineMap>,
    density: Option<&Bound<'_, PyAny>>,
    conductivity: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyFemElement> {
    use ReferenceElement::{IntervalP1, IntervalP2, QuadrilateralQ1, TriangleP1, TriangleP2};
    let element = match element {
        "interval_p1" => IntervalP1,
        "interval_p2" => IntervalP2,
        "triangle_p1" => TriangleP1,
        "triangle_p2" => TriangleP2,
        "quadrilateral_q1" => QuadrilateralQ1,
        _ => {
            return Err(PyValueError::new_err(
                "element must be interval_p1, interval_p2, triangle_p1, triangle_p2, or quadrilateral_q1",
            ));
        }
    };
    let axis_names: &[_] = match element {
        IntervalP1 | IntervalP2 => &["x"],
        TriangleP1 | TriangleP2 | QuadrilateralQ1 => &["x", "y"],
    };
    let coordinates = coordinate_symbols(coordinates, axis_names)?;
    let map = affine.map_or_else(|| element.identity_map(), |map| map.0.clone());
    let density = coefficient(density)?;
    let conductivity = coefficient(conductivity)?;
    py.detach(|| {
        let mass = element.assemble(&map, &coordinates, FemForm::Mass(&density))?;
        let stiffness = element.assemble(&map, &coordinates, FemForm::Stiffness(&conductivity))?;
        Ok::<_, symrs::discretize::fem::FemError>(PyFemElement {
            element,
            map,
            coordinates,
            mass,
            stiffness,
        })
    })
    .map_err(symrs_error)
}

fn coordinate_symbols(
    value: Option<&Bound<'_, PyAny>>,
    defaults: &[&str],
) -> PyResult<Vec<Symbol>> {
    let Some(value) = value else {
        return Ok(defaults.iter().map(|&name| Symbol::new(name)).collect());
    };
    let coordinates = sequence(value)?;
    let count = coordinates.len()?;
    if count != defaults.len() {
        return Err(PyValueError::new_err(format!(
            "expected {} coordinates, got {count}",
            defaults.len()
        )));
    }
    (0..count)
        .map(|index| PyExpr::coerce_symbol(&coordinates.get_item(index)?))
        .collect()
}

fn coefficient<'a>(value: Option<&'a Bound<'_, PyAny>>) -> PyResult<Cow<'a, Polynomial>> {
    let Some(value) = value else {
        return Ok(Cow::Owned(Polynomial::one()));
    };
    if let Ok(polynomial) = value.cast::<PyPolynomial>() {
        return Ok(Cow::Borrowed(&polynomial.get().inner));
    }
    let rational = exact::rational(value)?;
    let constant = Polynomial::from_expr(&Expr::from_normalized_rational(rational))
        .expect("an unconditional rational is a constant polynomial");
    Ok(Cow::Owned(constant))
}

fn rational_pair(value: &Bound<'_, PyAny>) -> PyResult<[num_rational::BigRational; 2]> {
    let [first, second] = array::<2>(value)?;
    Ok([exact::rational(&first)?, exact::rational(&second)?])
}

fn matrix(assembly: &LocalAssembly) -> Vec<Vec<PyExpr>> {
    let (_, columns) = assembly.shape();
    assembly
        .entries()
        .chunks_exact(columns)
        .map(|row| exact::wrap_exprs(row.iter().cloned()))
        .collect()
}

#[cfg(all(test, not(feature = "extension-module")))]
mod tests {
    use super::*;
    use num_rational::BigRational;

    #[test]
    fn load_assembles_physical_source_on_unit_interval_in_node_order() {
        Python::initialize();
        Python::attach(|py| {
            let element = unit_interval(py);
            let x = Symbol::new("x");
            let polynomial = Polynomial::from_expr(&Expr::symbol("x")).unwrap();
            let source = Py::new(
                py,
                PyPolynomial::from_polynomial(polynomial, vec![x]).unwrap(),
            )
            .unwrap();
            let load = element.call_method1("load", (source,)).unwrap();
            let vector: Vec<PyRef<'_, PyExpr>> = load.extract().unwrap();
            let coefficients: Vec<_> = vector
                .iter()
                .map(|entry| entry.inner.as_rational().unwrap().clone())
                .collect();
            assert_eq!(
                coefficients,
                [
                    BigRational::new(1.into(), 6.into()),
                    BigRational::new(1.into(), 3.into())
                ]
            );
        });
    }

    #[test]
    fn load_rejects_a_source_with_domain_conditions() {
        Python::initialize();
        Python::attach(|py| {
            let error = unit_interval(py)
                .call_method1("load", ("x/x",))
                .unwrap_err();
            assert!(error.is_instance_of::<pyo3::exceptions::PyTypeError>(py));
            assert!(error.to_string().contains("unconditional exact rational"));
        });
    }

    fn unit_interval(py: Python<'_>) -> Bound<'_, PyFemElement> {
        let map = PyFemAffineMap(
            AffineMap::interval(
                BigRational::from_integer(0.into()),
                BigRational::from_integer(1.into()),
            )
            .unwrap(),
        );
        let element = fem_element(py, "interval_p1", None, Some(&map), None, None).unwrap();
        Bound::new(py, element).unwrap()
    }
}
