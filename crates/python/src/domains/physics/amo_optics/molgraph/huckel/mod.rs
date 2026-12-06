//! Exact Hückel eigenspaces and owned snapshots of requested spectral sums.

use std::collections::{BTreeMap, BTreeSet};

use num_rational::BigRational;
use pyo3::prelude::*;
use symrs_algebra::{BinaryPrecision, UniPolynomial, ball::RealBall};

use super::{MolecularGraph, native, polynomial_expr};
use crate::coerce::{Rows, Scalar, fraction, guarded_matrix_rows, rational};
use crate::core::{
    PyExpr,
    latex::{inline_math, latex, rational_latex},
};
use crate::display::html;
use crate::numerics::PyRealBall;
use crate::solvers::roots::{RealRoot, real_algebraic_latex};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<HuckelSpectrum>()?;
    module.add_class::<HuckelLevel>()?;
    module.add_class::<SpectralSum>()?;
    module.add_function(wrap_pyfunction!(huckel_hamiltonian, module)?)?;
    module.add_function(wrap_pyfunction!(characteristic_polynomial, module)?)?;
    module.add_function(wrap_pyfunction!(huckel_spectrum, module)?)
}

/// Eigenspaces in order of increasing orbital energy for strictly negative β.
#[pyclass(frozen, module = "symrs.amo_optics.molgraph")]
struct HuckelSpectrum {
    electrons: usize,
    levels: Vec<HuckelLevel>,
    pi_energy_beta_coefficient: SpectralSum,
    delocalization_beta_coefficient: Option<SpectralSum>,
    coulson_bond_orders: BTreeMap<(usize, usize), SpectralSum>,
}

#[pymethods]
impl HuckelSpectrum {
    #[getter]
    fn electrons(&self) -> usize {
        self.electrons
    }

    #[getter]
    fn levels(&self, py: Python<'_>) -> Vec<HuckelLevel> {
        py.detach(|| self.levels.clone())
    }

    #[getter]
    fn pi_energy_beta_coefficient(&self) -> SpectralSum {
        self.pi_energy_beta_coefficient.clone()
    }

    #[getter]
    fn delocalization_beta_coefficient(&self) -> Option<SpectralSum> {
        self.delocalization_beta_coefficient.clone()
    }

    #[getter]
    fn coulson_bond_orders(&self, py: Python<'_>) -> BTreeMap<(usize, usize), SpectralSum> {
        py.detach(|| self.coulson_bond_orders.clone())
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let rows = self.levels.iter().map(HuckelLevel::row).collect::<Vec<_>>();
            html::card(
                "Hückel spectrum",
                "Symmetric filling of exact eigenspaces (β < 0)",
                &[("π electrons", self.electrons.to_string())],
            ) + &html::table(
                &[
                    "Adjacency eigenvalue",
                    "Multiplicity",
                    "Occupation per orbital",
                ],
                &rows,
            )
        })
    }
}

/// A dimensionless adjacency eigenvalue λ with energy α + βλ.
#[pyclass(frozen, module = "symrs.amo_optics.molgraph")]
#[derive(Clone)]
struct HuckelLevel(native::HuckelLevel);

#[pymethods]
impl HuckelLevel {
    #[getter]
    fn eigenvalue(&self) -> RealRoot {
        RealRoot {
            value: self.0.eigenvalue().clone(),
            multiplicity: Some(self.0.multiplicity() as u32),
        }
    }

    #[getter]
    fn multiplicity(&self) -> usize {
        self.0.multiplicity()
    }

    #[getter]
    fn occupation(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.occupation())
    }

    fn _repr_html_(&self) -> String {
        html::table(
            &[
                "Adjacency eigenvalue",
                "Multiplicity",
                "Occupation per orbital",
            ],
            &[self.row()],
        )
    }
}

impl HuckelLevel {
    fn row(&self) -> Vec<String> {
        vec![
            self.0.eigenvalue().to_string(),
            self.0.multiplicity().to_string(),
            self.0.occupation().to_string(),
        ]
    }
}

/// Exact weighted evaluations of a rational function at isolated real roots.
#[pyclass(frozen, module = "symrs.amo_optics.molgraph")]
#[derive(Clone)]
struct SpectralSum {
    constant: BigRational,
    terms: Vec<(symrs::RealAlgebraic, BigRational)>,
    numerator: UniPolynomial,
    denominator: UniPolynomial,
    enclosure: Option<RealBall>,
}

#[pymethods]
impl SpectralSum {
    #[getter]
    fn constant(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.constant)
    }

    #[getter]
    fn terms(&self, py: Python<'_>) -> PyResult<Vec<(RealRoot, Py<PyAny>)>> {
        self.terms
            .iter()
            .map(|(root, weight)| {
                Ok((
                    RealRoot {
                        value: root.clone(),
                        multiplicity: None,
                    },
                    fraction(py, weight)?,
                ))
            })
            .collect()
    }

    #[getter]
    fn numerator(&self, py: Python<'_>) -> PyExpr {
        py.detach(|| polynomial_expr(&self.numerator))
    }

    #[getter]
    fn denominator(&self, py: Python<'_>) -> PyExpr {
        py.detach(|| polynomial_expr(&self.denominator))
    }

    #[getter]
    fn enclosure(&self) -> Option<PyRealBall> {
        self.enclosure.clone().map(Into::into)
    }

    fn _repr_latex_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let numerator = latex(&polynomial_expr(&self.numerator).inner);
            let denominator = latex(&polynomial_expr(&self.denominator).inner);
            let mut terms = vec![rational_latex(&self.constant)];
            terms.extend(self.terms.iter().map(|(root, weight)| {
                format!(
                    r"{}\left.\frac{{{numerator}}}{{{denominator}}}\right|_{{x={}}}",
                    rational_latex(weight),
                    real_algebraic_latex(root),
                )
            }));
            inline_math(&terms.join(" + "))
        })
    }
}

/// Form H = αI + βA for an unweighted π skeleton.
#[pyfunction]
#[pyo3(signature = (graph, alpha, beta, *, max_sites=None))]
fn huckel_hamiltonian(
    py: Python<'_>,
    graph: &MolecularGraph,
    alpha: Scalar,
    beta: Scalar,
    max_sites: Option<usize>,
) -> PyResult<Rows> {
    let matrix = py
        .detach(|| native::huckel_hamiltonian(&graph.0, &alpha.0, &beta.0, limits(max_sites)))
        .map_err(symrs_error)?;
    guarded_matrix_rows(&matrix)
}

/// Compute det(xI - A) of the unweighted adjacency matrix.
#[pyfunction]
#[pyo3(signature = (graph, *, max_sites=None))]
fn characteristic_polynomial(
    py: Python<'_>,
    graph: &MolecularGraph,
    max_sites: Option<usize>,
) -> PyResult<PyExpr> {
    py.detach(|| {
        native::characteristic_polynomial(&graph.0, limits(max_sites)).map(|p| polynomial_expr(&p))
    })
    .map_err(symrs_error)
}

/// Fill exact Hückel levels, evaluating requested observables in the same spectrum.
#[pyfunction]
#[pyo3(signature = (graph, electrons, *, bond_orders=None, enclosure_width=None, precision=128, max_sites=None))]
fn huckel_spectrum(
    py: Python<'_>,
    graph: &MolecularGraph,
    electrons: usize,
    bond_orders: Option<Vec<(usize, usize)>>,
    enclosure_width: Option<&Bound<'_, PyAny>>,
    precision: u32,
    max_sites: Option<usize>,
) -> PyResult<HuckelSpectrum> {
    let width = enclosure_width.map(rational).transpose()?;
    let precision = BinaryPrecision::new(precision).map_err(symrs_error)?;
    let limits = limits(max_sites);
    py.detach(|| -> Result<_, native::MolGraphError> {
        let spectrum = native::huckel_spectrum(&graph.0, electrons, limits)?;
        let snapshot = |sum: native::SpectralSum<'_>| {
            let enclosure = width
                .as_ref()
                .map(|width| sum.enclosure(width, precision, limits))
                .transpose()?;
            Ok::<_, native::MolGraphError>(SpectralSum {
                constant: sum.constant().clone(),
                terms: sum
                    .terms()
                    .iter()
                    .map(|(root, weight)| ((*root).clone(), weight.clone()))
                    .collect(),
                numerator: sum.numerator().clone(),
                denominator: sum.denominator().clone(),
                enclosure,
            })
        };
        let pi_energy_beta_coefficient = snapshot(spectrum.pi_energy_beta_coefficient())?;
        let delocalization_beta_coefficient = electrons
            .is_multiple_of(2)
            .then(|| {
                spectrum
                    .delocalization_beta_coefficient()
                    .and_then(snapshot)
            })
            .transpose()?;
        let mut coulson_bond_orders = BTreeMap::new();
        for pair in bond_orders.into_iter().flatten().collect::<BTreeSet<_>>() {
            coulson_bond_orders.insert(
                pair,
                snapshot(spectrum.coulson_bond_order(pair.0, pair.1)?)?,
            );
        }
        Ok(HuckelSpectrum {
            electrons: spectrum.electrons(),
            levels: spectrum.levels().iter().cloned().map(HuckelLevel).collect(),
            pi_energy_beta_coefficient,
            delocalization_beta_coefficient,
            coulson_bond_orders,
        })
    })
    .map_err(symrs_error)
}

fn limits(max_sites: Option<usize>) -> native::HuckelLimits {
    let limits = native::HuckelLimits::default();
    max_sites.map_or(limits, |max_sites| limits.with_max_sites(max_sites))
}
