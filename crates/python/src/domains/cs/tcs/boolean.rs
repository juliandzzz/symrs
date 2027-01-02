//! Exact cube tables, Walsh analysis, query measures, and approximation witnesses.

use num_rational::BigRational;
use num_traits::Zero;
use pyo3::prelude::*;
use symrs_tcs::boolean as native;

use crate::algebra::poly::PyPolynomial;
use crate::coerce::{Variable, fraction, fractions, rational, rationals};
use crate::core::PyExpr;
use crate::display::html;
use crate::support::symrs_error;

use super::PyTcsLimits;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<BooleanFunction>()?;
    module.add_class::<RationalCubeFunction>()?;
    module.add_class::<WalshSpectrum>()?;
    module.add_class::<Sensitivity>()?;
    module.add_class::<Certificate>()?;
    module.add_class::<SymmetricFunction>()?;
    module.add_class::<WeightPolynomial>()?;
    module.add_class::<SymmetricApproximation>()?;
    module.add_class::<WalshApproximation>()?;
    module.add_function(wrap_pyfunction!(symmetrize, module)?)?;
    module.add_function(wrap_pyfunction!(symmetrize_polynomial, module)?)?;
    module.add_function(wrap_pyfunction!(minimax_walsh_approximation, module)?)
}

/// A Boolean truth table in increasing point-mask order.
///
/// Coordinate zero is the least significant bit. The table length must be a positive
/// power of two; a single value describes a zero-variable function.
#[pyclass(frozen, module = "symrs.tcs.boolean")]
struct BooleanFunction(native::BooleanFunction);

#[pymethods]
impl BooleanFunction {
    /// Construct a Boolean truth table.
    #[new]
    #[pyo3(signature = (values, *, limits=None))]
    fn new(values: Vec<bool>, limits: Option<&PyTcsLimits>) -> PyResult<Self> {
        native::BooleanFunction::from_values(values, &PyTcsLimits::native(limits))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Construct the conjunction of all coordinates.
    #[staticmethod]
    #[pyo3(signature = (variables, *, limits=None))]
    fn conjunction(
        py: Python<'_>,
        variables: usize,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<Self> {
        py.detach(|| native::BooleanFunction::and(variables, &PyTcsLimits::native(limits)))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Construct the disjunction of all coordinates.
    #[staticmethod]
    #[pyo3(signature = (variables, *, limits=None))]
    fn disjunction(
        py: Python<'_>,
        variables: usize,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<Self> {
        py.detach(|| native::BooleanFunction::or(variables, &PyTcsLimits::native(limits)))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Construct odd parity.
    #[staticmethod]
    #[pyo3(signature = (variables, *, limits=None))]
    fn parity(py: Python<'_>, variables: usize, limits: Option<&PyTcsLimits>) -> PyResult<Self> {
        py.detach(|| native::BooleanFunction::parity(variables, &PyTcsLimits::native(limits)))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Construct strict majority (ties are false).
    #[staticmethod]
    #[pyo3(signature = (variables, *, limits=None))]
    fn majority(py: Python<'_>, variables: usize, limits: Option<&PyTcsLimits>) -> PyResult<Self> {
        py.detach(|| native::BooleanFunction::majority(variables, &PyTcsLimits::native(limits)))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Construct a function true at the given Hamming weight or higher.
    #[staticmethod]
    #[pyo3(signature = (variables, minimum_ones, *, limits=None))]
    fn threshold(
        py: Python<'_>,
        variables: usize,
        minimum_ones: usize,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<Self> {
        py.detach(|| {
            native::BooleanFunction::threshold(
                variables,
                minimum_ones,
                &PyTcsLimits::native(limits),
            )
        })
        .map(Self)
        .map_err(symrs_error)
    }

    /// Construct an OR of conjunctions on consecutive disjoint blocks.
    #[staticmethod]
    #[pyo3(signature = (tribes, width, *, limits=None))]
    fn tribes(
        py: Python<'_>,
        tribes: usize,
        width: usize,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<Self> {
        py.detach(|| native::BooleanFunction::tribes(tribes, width, &PyTcsLimits::native(limits)))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Use the low address bits to select one of the following data bits.
    #[staticmethod]
    #[pyo3(signature = (address_bits, *, limits=None))]
    fn address(
        py: Python<'_>,
        address_bits: usize,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<Self> {
        py.detach(|| native::BooleanFunction::address(address_bits, &PyTcsLimits::native(limits)))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Number of cube coordinates.
    #[getter]
    fn variables(&self) -> usize {
        self.0.variables()
    }

    /// Truth values in numeric point-mask order.
    #[getter]
    fn values(&self) -> Vec<bool> {
        self.0.values().to_vec()
    }

    /// Return the exact sign table, with false mapped to +1 and true to -1.
    #[pyo3(signature = (*, limits=None))]
    fn sign_values(
        &self,
        py: Python<'_>,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<RationalCubeFunction> {
        py.detach(|| self.0.sign_values(&PyTcsLimits::native(limits)))
            .map(RationalCubeFunction)
            .map_err(symrs_error)
    }

    /// Compute the normalized Walsh transform of the sign table.
    #[pyo3(signature = (*, limits=None))]
    fn fourier(&self, py: Python<'_>, limits: Option<&PyTcsLimits>) -> PyResult<WalshSpectrum> {
        py.detach(|| self.0.fourier(&PyTcsLimits::native(limits)))
            .map(WalshSpectrum)
            .map_err(symrs_error)
    }

    /// Compute the maximum number of sensitive coordinates, overall and by output.
    #[pyo3(signature = (*, limits=None))]
    fn sensitivity(&self, py: Python<'_>, limits: Option<&PyTcsLimits>) -> PyResult<Sensitivity> {
        py.detach(|| self.0.sensitivity(&PyTcsLimits::native(limits)))
            .map(Sensitivity)
            .map_err(symrs_error)
    }

    /// Compute the maximum number of disjoint sensitive blocks at a point.
    #[pyo3(signature = (input, *, limits=None))]
    fn block_sensitivity_at(
        &self,
        py: Python<'_>,
        input: usize,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<usize> {
        py.detach(|| {
            self.0
                .block_sensitivity_at(input, &PyTcsLimits::native(limits))
        })
        .map_err(symrs_error)
    }

    /// Maximize block sensitivity over the cube.
    #[pyo3(signature = (*, limits=None))]
    fn block_sensitivity(&self, py: Python<'_>, limits: Option<&PyTcsLimits>) -> PyResult<usize> {
        py.detach(|| self.0.block_sensitivity(&PyTcsLimits::native(limits)))
            .map_err(symrs_error)
    }

    /// Find a smallest certificate fixing the value at the given point.
    #[pyo3(signature = (input, *, limits=None))]
    fn certificate_at(
        &self,
        py: Python<'_>,
        input: usize,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<Certificate> {
        py.detach(|| self.0.certificate_at(input, &PyTcsLimits::native(limits)))
            .map(Certificate)
            .map_err(symrs_error)
    }

    /// Find a minimum certificate at a point of maximum certificate complexity.
    #[pyo3(signature = (*, limits=None))]
    fn certificate_complexity(
        &self,
        py: Python<'_>,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<Certificate> {
        py.detach(|| self.0.certificate_complexity(&PyTcsLimits::native(limits)))
            .map(Certificate)
            .map_err(symrs_error)
    }

    /// Check that fixing these coordinates determines the output.
    #[pyo3(signature = (input, fixed_mask, *, limits=None))]
    fn verify_certificate(
        &self,
        py: Python<'_>,
        input: usize,
        fixed_mask: usize,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<bool> {
        py.detach(|| {
            self.0
                .verify_certificate(input, fixed_mask, &PyTcsLimits::native(limits))
        })
        .map_err(symrs_error)
    }

    /// Check a dual degree lower bound for the sign encoding, not the 0/1 encoding.
    #[pyo3(signature = (degree, epsilon, witness, *, limits=None))]
    fn verify_dual_polynomial(
        &self,
        py: Python<'_>,
        degree: usize,
        epsilon: &Bound<'_, PyAny>,
        witness: &Bound<'_, PyAny>,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<bool> {
        let epsilon = rational(epsilon)?;
        let witness = rationals(witness)?;
        py.detach(|| {
            self.0
                .verify_dual_polynomial(degree, &epsilon, &witness, &PyTcsLimits::native(limits))
        })
        .map_err(symrs_error)
    }
    /// Render a bounded truth-table preview and, for small cubes, the exact Walsh spectrum.
    fn _repr_html_(&self) -> String {
        let variables = self.0.variables();
        let values = self.0.values();
        let mut rows = vec![
            ("Variables", variables.to_string()),
            ("Truth values", values.len().to_string()),
            (
                "Point order",
                "coordinate 0 is the least significant bit".to_owned(),
            ),
        ];
        if values.len() <= AGGREGATE_PREVIEW_POINTS {
            let true_count = values.iter().filter(|value| **value).count();
            rows.push((
                "True / false",
                format!("{true_count} / {}", values.len() - true_count),
            ));
        } else {
            rows.push((
                "True / false",
                format!("omitted above {AGGREGATE_PREVIEW_POINTS} truth values"),
            ));
        }
        let mut spectrum = None;
        if variables <= WALSH_PREVIEW_VARIABLES {
            match self.0.fourier(&PyTcsLimits::native(None)) {
                Ok(preview) => spectrum = Some(preview),
                Err(error) => rows.push(("Walsh preview", format!("unavailable: {error}"))),
            }
        } else {
            rows.push((
                "Walsh preview",
                format!("omitted above {WALSH_PREVIEW_VARIABLES} variables"),
            ));
        }
        let mut out = html::card("BooleanFunction", "Boolean truth table", &rows);
        out.push_str(&truth_preview(variables, values));
        if let Some(spectrum) = spectrum {
            out.push_str(&walsh_preview(variables, &spectrum));
        }
        out
    }
}

/// An exact rational table in increasing point-mask order.
#[pyclass(frozen, module = "symrs.tcs.boolean")]
struct RationalCubeFunction(native::RationalCubeFunction);

#[pymethods]
impl RationalCubeFunction {
    /// Construct a rational truth table.
    #[new]
    #[pyo3(signature = (values, *, limits=None))]
    fn new(
        py: Python<'_>,
        values: &Bound<'_, PyAny>,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<Self> {
        let values = rationals(values)?;
        py.detach(|| {
            native::RationalCubeFunction::from_rational_values(values, &PyTcsLimits::native(limits))
        })
        .map(Self)
        .map_err(symrs_error)
    }

    /// Number of cube coordinates.
    #[getter]
    fn variables(&self) -> usize {
        self.0.variables()
    }

    /// Rational values in numeric point-mask order.
    #[getter]
    fn values(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.values())
    }

    /// Return the uniform mean of the squared values.
    fn mean_square(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &py.detach(|| self.0.mean_square()))
    }

    /// Return the uniform variance.
    fn variance(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &py.detach(|| self.0.variance()))
    }

    /// Compute the normalized Walsh transform without changing value encoding.
    #[pyo3(signature = (*, limits=None))]
    fn fourier(&self, py: Python<'_>, limits: Option<&PyTcsLimits>) -> PyResult<WalshSpectrum> {
        py.detach(|| self.0.fourier(&PyTcsLimits::native(limits)))
            .map(WalshSpectrum)
            .map_err(symrs_error)
    }

    /// Check a dual degree lower bound with unit L1 norm and zero low-degree moments.
    #[pyo3(signature = (degree, epsilon, witness, *, limits=None))]
    fn verify_dual_polynomial(
        &self,
        py: Python<'_>,
        degree: usize,
        epsilon: &Bound<'_, PyAny>,
        witness: &Bound<'_, PyAny>,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<bool> {
        let epsilon = rational(epsilon)?;
        let witness = rationals(witness)?;
        py.detach(|| {
            self.0
                .verify_dual_polynomial(degree, &epsilon, &witness, &PyTcsLimits::native(limits))
        })
        .map_err(symrs_error)
    }
    /// Render a bounded exact value preview without enumerating a new table.
    fn _repr_html_(&self) -> String {
        let variables = self.0.variables();
        let values = self.0.values();
        let mut rows = vec![
            ("Variables", variables.to_string()),
            ("Truth values", values.len().to_string()),
        ];
        if values.len() <= AGGREGATE_PREVIEW_POINTS {
            rows.push(("Mean square", self.0.mean_square().to_string()));
            rows.push(("Variance", self.0.variance().to_string()));
        } else {
            rows.push((
                "Aggregates",
                format!("omitted above {AGGREGATE_PREVIEW_POINTS} points"),
            ));
        }
        let mut out = html::card("RationalCubeFunction", "Exact rational truth table", &rows);
        out.push_str(&value_preview(variables, values));
        out
    }
}

/// Normalized Walsh coefficients and their exact invariants.
#[pyclass(frozen, module = "symrs.tcs.boolean")]
struct WalshSpectrum(native::WalshSpectrum);

#[pymethods]
impl WalshSpectrum {
    /// Coefficients indexed by numeric subset mask, including zeros.
    #[getter]
    fn coefficients(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.coefficients())
    }

    /// Invert the normalized Walsh transform.
    #[pyo3(signature = (*, limits=None))]
    fn inverse(
        &self,
        py: Python<'_>,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<RationalCubeFunction> {
        py.detach(|| self.0.inverse(&PyTcsLimits::native(limits)))
            .map(RationalCubeFunction)
            .map_err(symrs_error)
    }

    /// Return the squared spectral mass.
    fn parseval_sum(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &py.detach(|| self.0.parseval_sum()))
    }

    /// Compare the squared spectral mass with the table mean square.
    fn verify_parseval(&self, py: Python<'_>, function: &RationalCubeFunction) -> bool {
        py.detach(|| self.0.verify_parseval(&function.0))
    }

    /// Return the squared spectral mass excluding the constant mode.
    fn variance(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &py.detach(|| self.0.variance()))
    }

    /// Largest subset size with a nonzero coefficient.
    fn degree(&self, py: Python<'_>) -> usize {
        py.detach(|| self.0.degree())
    }

    /// Number of nonzero Walsh coefficients.
    fn sparsity(&self, py: Python<'_>) -> usize {
        py.detach(|| self.0.sparsity())
    }

    /// Return the sum of absolute Fourier coefficients.
    fn l1_norm(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &py.detach(|| self.0.l1_norm()))
    }

    /// Return the squared mass of modes containing the requested coordinate.
    fn influence(&self, py: Python<'_>, variable: usize) -> PyResult<Py<PyAny>> {
        let value = py
            .detach(|| self.0.influence(variable))
            .map_err(symrs_error)?;
        fraction(py, &value)
    }

    /// Return the sum of coordinate influences.
    fn total_influence(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &py.detach(|| self.0.total_influence()))
    }

    /// Apply the noise operator at an exact correlation in [-1, 1].
    ///
    /// Parameters
    /// ----------
    /// correlation : exact rational
    ///     Independent coordinate flips occur with probability (1 - correlation) / 2.
    /// limits : TcsLimits or None, optional
    ///     State and arithmetic work budgets.
    #[pyo3(signature = (correlation, *, limits=None))]
    fn noise_operator(
        &self,
        py: Python<'_>,
        correlation: &Bound<'_, PyAny>,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<RationalCubeFunction> {
        let correlation = rational(correlation)?;
        py.detach(|| {
            self.0
                .noise_operator(&correlation, &PyTcsLimits::native(limits))
        })
        .map(RationalCubeFunction)
        .map_err(symrs_error)
    }

    /// Evaluate the noise stability at an exact correlation in [-1, 1].
    fn noise_stability(
        &self,
        py: Python<'_>,
        correlation: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let correlation = rational(correlation)?;
        let value = py
            .detach(|| self.0.noise_stability(&correlation))
            .map_err(symrs_error)?;
        fraction(py, &value)
    }

    /// Return the noise-stability polynomial in the given symbol.
    fn noise_stability_expr(&self, py: Python<'_>, correlation: Variable) -> PyExpr {
        PyExpr::from_expr(py.detach(|| self.0.noise_stability_expr(&correlation.0)))
    }

    /// Return the stability polynomial coefficients in ascending degree order.
    fn stability_coefficients(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, py.detach(|| self.0.stability_coefficients()))
    }
    /// Render bounded spectral invariants and a bounded coefficient preview.
    fn _repr_html_(&self) -> String {
        let coefficients = self.0.coefficients();
        let bounded = coefficients.len() <= AGGREGATE_PREVIEW_POINTS;
        let mut rows = vec![("Coefficients", coefficients.len().to_string())];
        let mut sparsity = None;
        if bounded {
            rows.push(("Degree", self.0.degree().to_string()));
            rows.push(("Sparsity", self.0.sparsity().to_string()));
            rows.push(("Parseval sum", self.0.parseval_sum().to_string()));
            rows.push(("Variance", self.0.variance().to_string()));
            rows.push(("L1 norm", self.0.l1_norm().to_string()));
            rows.push(("Total influence", self.0.total_influence().to_string()));
            sparsity = Some(self.0.sparsity());
        } else {
            rows.push((
                "Aggregates",
                format!("omitted above {AGGREGATE_PREVIEW_POINTS} coefficients"),
            ));
        }
        let mut out = html::card(
            "WalshSpectrum",
            "Normalized Walsh coefficients in subset-mask order",
            &rows,
        );
        let preview = if bounded {
            coefficients
                .iter()
                .enumerate()
                .filter(|(_, coefficient)| !coefficient.is_zero())
                .take(TABLE_PREVIEW_ROWS)
                .collect::<Vec<_>>()
        } else {
            coefficients
                .iter()
                .enumerate()
                .take(TABLE_PREVIEW_ROWS)
                .collect::<Vec<_>>()
        };
        let table_rows = preview
            .iter()
            .map(|(mask, coefficient)| vec![mask.to_string(), coefficient.to_string()])
            .collect::<Vec<_>>();
        if !table_rows.is_empty() {
            let summary = match sparsity {
                Some(sparsity) if table_rows.len() == sparsity => {
                    format!("Nonzero coefficients ({sparsity})")
                }
                Some(sparsity) => format!(
                    "First {} nonzero coefficients of {sparsity}",
                    table_rows.len()
                ),
                None => format!(
                    "First {} coefficients (aggregates omitted above {AGGREGATE_PREVIEW_POINTS} coefficients)",
                    table_rows.len()
                ),
            };
            out.push_str(&html::details(
                &summary,
                &html::table(&["Subset mask", "Coefficient"], &table_rows),
            ));
        }
        out
    }
}

/// Maximum coordinate sensitivity, split by truth value.
#[pyclass(frozen, module = "symrs.tcs.boolean")]
struct Sensitivity(native::Sensitivity);

#[pymethods]
impl Sensitivity {
    /// Maximum sensitivity at false inputs.
    #[getter]
    fn zero(&self) -> usize {
        self.0.zero()
    }

    /// Maximum sensitivity at true inputs.
    #[getter]
    fn one(&self) -> usize {
        self.0.one()
    }

    /// Maximum sensitivity over the cube.
    #[getter]
    fn overall(&self) -> usize {
        self.0.overall()
    }
    /// Render the maximum sensitivity on each output fiber.
    fn _repr_html_(&self) -> String {
        html::card(
            "Sensitivity",
            "Maximum coordinate sensitivity by output",
            &[
                ("s₀(f), false inputs", self.0.zero().to_string()),
                ("s₁(f), true inputs", self.0.one().to_string()),
                ("s(f), all inputs", self.0.overall().to_string()),
            ],
        )
    }
}

/// A set of fixed coordinates certifying the value at one input.
#[pyclass(frozen, module = "symrs.tcs.boolean")]
struct Certificate(native::Certificate);

#[pymethods]
impl Certificate {
    /// Certified point mask.
    #[getter]
    fn input(&self) -> usize {
        self.0.input()
    }

    /// Mask of fixed coordinates; their values are read from the input.
    #[getter]
    fn fixed_mask(&self) -> usize {
        self.0.fixed_mask()
    }

    /// Number of fixed coordinates.
    #[getter]
    fn size(&self) -> usize {
        self.0.size()
    }
    /// Render the fixed-coordinate witness for one input.
    fn _repr_html_(&self) -> String {
        let fixed_mask = self.0.fixed_mask();
        let coordinates = (0..usize::BITS as usize)
            .filter(|coordinate| (fixed_mask >> *coordinate) & 1 == 1)
            .map(|coordinate| coordinate.to_string())
            .collect::<Vec<_>>();
        html::card(
            "Certificate",
            "Fixed coordinates certifying the value at one input",
            &[
                ("Input mask", self.0.input().to_string()),
                ("Fixed mask", fixed_mask.to_string()),
                ("Certificate size", self.0.size().to_string()),
                (
                    "Fixed coordinates",
                    if coordinates.is_empty() {
                        "none".to_owned()
                    } else {
                        coordinates.join(", ")
                    },
                ),
            ],
        )
    }
}

/// A symmetric Boolean function specified by values on Hamming-weight layers.
#[pyclass(frozen, module = "symrs.tcs.boolean")]
struct SymmetricFunction(native::SymmetricFunction);

#[pymethods]
impl SymmetricFunction {
    /// Construct from Boolean values on consecutive weights starting at zero.
    #[new]
    #[pyo3(signature = (weight_values, *, limits=None))]
    fn new(
        py: Python<'_>,
        weight_values: Vec<bool>,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<Self> {
        py.detach(|| {
            native::SymmetricFunction::from_weight_values(
                weight_values,
                &PyTcsLimits::native(limits),
            )
        })
        .map(Self)
        .map_err(symrs_error)
    }

    /// Build the layer table after checking symmetry of the truth table.
    #[staticmethod]
    #[pyo3(signature = (table, *, limits=None))]
    fn from_truth_table(
        py: Python<'_>,
        table: &BooleanFunction,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<Self> {
        py.detach(|| {
            native::SymmetricFunction::from_truth_table(&table.0, &PyTcsLimits::native(limits))
        })
        .map(Self)
        .map_err(symrs_error)
    }

    /// Number of cube coordinates.
    #[getter]
    fn variables(&self) -> usize {
        self.0.variables()
    }

    /// Values in increasing Hamming-weight order.
    #[getter]
    fn weight_values(&self) -> Vec<bool> {
        self.0.weight_values().to_vec()
    }

    /// Find the least uniform approximation degree of the 0/1 table.
    ///
    /// Parameters
    /// ----------
    /// epsilon : exact rational
    ///     Maximum permitted error at each integer Hamming weight.
    /// limits : TcsLimits or None, optional
    ///     State, matrix, and arithmetic work budgets.
    ///
    /// Returns
    /// -------
    /// SymmetricApproximation
    ///     A polynomial upper bound and, for positive degree, a signed-layer lower bound.
    #[pyo3(signature = (epsilon, *, limits=None))]
    fn approximate_degree(
        &self,
        py: Python<'_>,
        epsilon: &Bound<'_, PyAny>,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<SymmetricApproximation> {
        let epsilon = rational(epsilon)?;
        py.detach(|| {
            self.0
                .approximate_degree(&epsilon, &PyTcsLimits::native(limits))
        })
        .map(SymmetricApproximation)
        .map_err(symrs_error)
    }

    /// Check the uniform error bound at all integer weights.
    #[pyo3(signature = (polynomial, epsilon, *, limits=None))]
    fn verify_approximant(
        &self,
        py: Python<'_>,
        polynomial: &WeightPolynomial,
        epsilon: &Bound<'_, PyAny>,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<bool> {
        let epsilon = rational(epsilon)?;
        py.detach(|| {
            self.0
                .verify_approximant(&polynomial.0, &epsilon, &PyTcsLimits::native(limits))
        })
        .map_err(symrs_error)
    }

    /// Check a signed mass on each Hamming layer as a dual lower bound.
    #[pyo3(signature = (degree, epsilon, witness, *, limits=None))]
    fn verify_dual_polynomial(
        &self,
        py: Python<'_>,
        degree: usize,
        epsilon: &Bound<'_, PyAny>,
        witness: &Bound<'_, PyAny>,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<bool> {
        let epsilon = rational(epsilon)?;
        let witness = rationals(witness)?;
        py.detach(|| {
            self.0
                .verify_dual_polynomial(degree, &epsilon, &witness, &PyTcsLimits::native(limits))
        })
        .map_err(symrs_error)
    }
    /// Render the weight-layer table with a bounded preview.
    fn _repr_html_(&self) -> String {
        let values = self.0.weight_values();
        let variables = self.0.variables();
        let rows = values
            .iter()
            .take(TABLE_PREVIEW_ROWS)
            .enumerate()
            .map(|(weight, value)| {
                vec![
                    weight.to_string(),
                    if *value {
                        "1".to_owned()
                    } else {
                        "0".to_owned()
                    },
                ]
            })
            .collect::<Vec<_>>();
        let summary = if values.len() <= TABLE_PREVIEW_ROWS {
            format!("Weight layers ({} values)", values.len())
        } else {
            format!(
                "First {TABLE_PREVIEW_ROWS} of {} weight layers",
                values.len()
            )
        };
        let mut out = html::card(
            "SymmetricFunction",
            "Boolean values on Hamming-weight layers",
            &[
                ("Variables", variables.to_string()),
                ("Weight layers", values.len().to_string()),
            ],
        );
        out.push_str(&html::details(
            &summary,
            &html::table(&["Hamming weight", "Value"], &rows),
        ));
        out
    }
}

/// A univariate polynomial in the binomial basis C(weight, k).
#[pyclass(frozen, module = "symrs.tcs.boolean")]
struct WeightPolynomial(native::WeightPolynomial);

#[pymethods]
impl WeightPolynomial {
    /// Construct from coefficients in ascending binomial index order.
    #[new]
    #[pyo3(signature = (binomial_coefficients, *, limits=None))]
    fn new(
        py: Python<'_>,
        binomial_coefficients: &Bound<'_, PyAny>,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<Self> {
        let coefficients = rationals(binomial_coefficients)?;
        py.detach(|| {
            native::WeightPolynomial::from_binomial_coefficients(
                coefficients,
                &PyTcsLimits::native(limits),
            )
        })
        .map(Self)
        .map_err(symrs_error)
    }

    /// Coefficients in ascending binomial index order.
    #[getter]
    fn binomial_coefficients(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.binomial_coefficients())
    }

    /// Degree of the weight polynomial.
    #[getter]
    fn degree(&self) -> usize {
        self.0.degree()
    }

    /// Evaluate at a nonnegative integer weight.
    fn evaluate(&self, py: Python<'_>, weight: usize) -> PyResult<Py<PyAny>> {
        fraction(py, &py.detach(|| self.0.evaluate(weight)))
    }
    /// Render the binomial-basis coefficients with a bounded preview.
    fn _repr_html_(&self) -> String {
        let coefficients = self.0.binomial_coefficients();
        let rows = coefficient_rows(coefficients);
        let summary = if coefficients.len() <= TABLE_PREVIEW_ROWS {
            format!("Binomial coefficients ({})", coefficients.len())
        } else {
            format!(
                "First {TABLE_PREVIEW_ROWS} of {} binomial coefficients",
                coefficients.len()
            )
        };
        let mut out = html::card(
            "WeightPolynomial",
            "Polynomial in the binomial basis C(w, k)",
            &[
                ("Degree", self.0.degree().to_string()),
                ("Coefficients", coefficients.len().to_string()),
            ],
        );
        out.push_str(&html::details(
            &summary,
            &html::table(&["Binomial index k", "Coefficient"], &rows),
        ));
        out
    }
}

/// Matching upper and lower certificates for symmetric approximate degree.
#[pyclass(frozen, module = "symrs.tcs.boolean")]
struct SymmetricApproximation(native::SymmetricApproximation);

#[pymethods]
impl SymmetricApproximation {
    /// Certified least approximation degree.
    #[getter]
    fn degree(&self) -> usize {
        self.0.degree()
    }

    /// A polynomial meeting the requested uniform error.
    #[getter]
    fn polynomial(&self) -> WeightPolynomial {
        WeightPolynomial(self.0.polynomial().clone())
    }

    /// Signed layer masses excluding degrees below the certified degree.
    #[getter]
    fn lower_degree_witness(&self, py: Python<'_>) -> PyResult<Option<Vec<Py<PyAny>>>> {
        self.0
            .lower_degree_witness()
            .map(|mass| fractions(py, mass))
            .transpose()
    }
    /// Render both approximate-degree certificates with bounded previews.
    fn _repr_html_(&self) -> String {
        let polynomial = self.0.polynomial();
        let coefficients = polynomial.binomial_coefficients();
        let mut out = html::card(
            "SymmetricApproximation",
            "Upper approximant and lower-degree dual witness",
            &[
                ("Certified degree", self.0.degree().to_string()),
                ("Approximant degree", polynomial.degree().to_string()),
                ("Approximant coefficients", coefficients.len().to_string()),
            ],
        );
        out.push_str(&html::details(
            "Approximating polynomial",
            &html::table(
                &["Binomial index k", "Coefficient"],
                &coefficient_rows(coefficients),
            ),
        ));
        if let Some(witness) = self.0.lower_degree_witness() {
            let rows = witness
                .iter()
                .take(TABLE_PREVIEW_ROWS)
                .enumerate()
                .map(|(weight, value)| vec![weight.to_string(), value.to_string()])
                .collect::<Vec<_>>();
            let summary = if witness.len() <= TABLE_PREVIEW_ROWS {
                format!("Lower-degree dual witness ({} layers)", witness.len())
            } else {
                format!(
                    "First {TABLE_PREVIEW_ROWS} of {} lower-degree witness layers",
                    witness.len()
                )
            };
            out.push_str(&html::details(
                &summary,
                &html::table(&["Hamming weight", "Signed mass"], &rows),
            ));
        }
        out
    }
}

/// Matching upper and lower certificates for full-cube minimax error.
#[pyclass(frozen, module = "symrs.tcs.boolean")]
struct WalshApproximation(native::WalshApproximation);

#[pymethods]
impl WalshApproximation {
    #[new]
    fn new(
        coefficients: &Bound<'_, PyAny>,
        dual_mass: &Bound<'_, PyAny>,
        error: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        Ok(Self(native::WalshApproximation {
            coefficients: rationals(coefficients)?,
            dual_mass: rationals(dual_mass)?,
            error: rational(error)?,
        }))
    }

    /// Approximant coefficients in increasing subset-mask order within the degree bound.
    #[getter]
    fn coefficients(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, &self.0.coefficients)
    }

    /// Signed dual masses in numeric point-mask order.
    #[getter]
    fn dual_mass(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, &self.0.dual_mass)
    }

    /// Exact optimal uniform approximation error.
    #[getter]
    fn error(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.error)
    }

    /// Verify both certificates directly against the table, without solving an LP.
    #[pyo3(signature = (function, degree, *, limits=None))]
    fn verify(
        &self,
        py: Python<'_>,
        function: &RationalCubeFunction,
        degree: usize,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<bool> {
        py.detach(|| {
            self.0
                .verify(function.0.values(), degree, &PyTcsLimits::native(limits))
        })
        .map_err(symrs_error)
    }
    /// Render the claimed minimax error and bounded certificate previews.
    fn _repr_html_(&self) -> String {
        let coefficients = &self.0.coefficients;
        let dual_mass = &self.0.dual_mass;
        let mut out = html::card(
            "WalshApproximation",
            "Walsh approximant coefficients and signed dual mass",
            &[
                ("Claimed error", self.0.error.to_string()),
                ("Approximant coefficients", coefficients.len().to_string()),
                ("Dual masses", dual_mass.len().to_string()),
            ],
        );
        let summary = if coefficients.len() <= TABLE_PREVIEW_ROWS {
            format!("Approximant coefficients ({})", coefficients.len())
        } else {
            format!(
                "First {TABLE_PREVIEW_ROWS} of {} approximant coefficients",
                coefficients.len()
            )
        };
        out.push_str(&html::details(
            &summary,
            &html::table(
                &["Subset index", "Coefficient"],
                &coefficient_rows(coefficients),
            ),
        ));
        if !dual_mass.is_empty() {
            let rows = dual_mass
                .iter()
                .take(TABLE_PREVIEW_ROWS)
                .enumerate()
                .map(|(point, value)| vec![point.to_string(), value.to_string()])
                .collect::<Vec<_>>();
            let summary = if dual_mass.len() <= TABLE_PREVIEW_ROWS {
                format!("Dual masses ({} points)", dual_mass.len())
            } else {
                format!(
                    "First {TABLE_PREVIEW_ROWS} of {} dual masses",
                    dual_mass.len()
                )
            };
            out.push_str(&html::details(
                &summary,
                &html::table(&["Point mask", "Signed mass"], &rows),
            ));
        }
        out
    }
}

/// Average a rational table on each Hamming layer.
#[pyfunction]
#[pyo3(signature = (function, *, limits=None))]
fn symmetrize(
    py: Python<'_>,
    function: &RationalCubeFunction,
    limits: Option<&PyTcsLimits>,
) -> PyResult<WeightPolynomial> {
    py.detach(|| native::symmetrize(&function.0, &PyTcsLimits::native(limits)))
        .map(WeightPolynomial)
        .map_err(symrs_error)
}

/// Average a polynomial on Boolean Hamming layers without enumerating the cube.
/// Extra cube variables can be unused by the input polynomial.
#[pyfunction]
#[pyo3(signature = (polynomial, variables, *, limits=None))]
fn symmetrize_polynomial(
    py: Python<'_>,
    polynomial: &PyPolynomial,
    variables: usize,
    limits: Option<&PyTcsLimits>,
) -> PyResult<WeightPolynomial> {
    py.detach(|| {
        native::symmetrize_polynomial(
            polynomial.as_polynomial(),
            variables,
            &PyTcsLimits::native(limits),
        )
    })
    .map(WeightPolynomial)
    .map_err(symrs_error)
}

/// Find matching exact minimax upper and lower witnesses on a rational cube.
///
/// Parameters
/// ----------
/// function : RationalCubeFunction
///     Target table in increasing point-mask order.
/// degree : int
///     Maximum degree of a Walsh mode in the approximant.
/// limits : TcsLimits or None, optional
///     State, matrix, and arithmetic work budgets.
///
/// Returns
/// -------
/// WalshApproximation
///     Exact minimax error, a Walsh approximant, and signed dual mass.
#[pyfunction]
#[pyo3(signature = (function, degree, *, limits=None))]
fn minimax_walsh_approximation(
    py: Python<'_>,
    function: &RationalCubeFunction,
    degree: usize,
    limits: Option<&PyTcsLimits>,
) -> PyResult<WalshApproximation> {
    py.detach(|| {
        native::minimax_walsh_approximation(
            function.0.values(),
            degree,
            &PyTcsLimits::native(limits),
            Default::default(),
        )
    })
    .map(WalshApproximation)
    .map_err(symrs_error)
}

const TABLE_PREVIEW_ROWS: usize = 16;
const AGGREGATE_PREVIEW_POINTS: usize = 4096;
const WALSH_PREVIEW_VARIABLES: usize = 4;

/// Point masks use coordinate zero as the least significant bit.
fn input_bits(point: usize, variables: usize) -> String {
    if variables == 0 {
        return "(empty)".to_owned();
    }
    (0..variables)
        .rev()
        .map(|coordinate| {
            if (point >> coordinate) & 1 == 1 {
                '1'
            } else {
                '0'
            }
        })
        .collect()
}

fn subset_label(mask: usize, variables: usize) -> String {
    if mask == 0 {
        return "{}".to_owned();
    }
    let members = (0..variables)
        .filter(|coordinate| (mask >> *coordinate) & 1 == 1)
        .map(|coordinate| coordinate.to_string())
        .collect::<Vec<_>>();
    format!("{{{}}}", members.join(", "))
}

fn truth_preview(variables: usize, values: &[bool]) -> String {
    let shown = values.len().min(TABLE_PREVIEW_ROWS);
    let rows = values
        .iter()
        .take(shown)
        .enumerate()
        .map(|(point, value)| {
            vec![
                point.to_string(),
                input_bits(point, variables),
                if *value {
                    "1".to_owned()
                } else {
                    "0".to_owned()
                },
            ]
        })
        .collect::<Vec<_>>();
    let summary = if shown == values.len() {
        format!("Truth table preview ({shown} points)")
    } else {
        format!(
            "Truth table preview (first {shown} of {} points)",
            values.len()
        )
    };
    html::details(&summary, &html::table(&["Point", "Input", "f(x)"], &rows))
}

fn walsh_preview(variables: usize, spectrum: &native::WalshSpectrum) -> String {
    let coefficients = spectrum.coefficients();
    let rows = coefficients
        .iter()
        .enumerate()
        .map(|(mask, coefficient)| vec![subset_label(mask, variables), coefficient.to_string()])
        .collect::<Vec<_>>();
    html::details(
        &format!(
            "Walsh spectrum preview ({} coefficients, sign encoding)",
            coefficients.len()
        ),
        &html::table(&["Subset", "Coefficient"], &rows),
    )
}

fn value_preview(variables: usize, values: &[BigRational]) -> String {
    let shown = values.len().min(TABLE_PREVIEW_ROWS);
    let rows = values
        .iter()
        .take(shown)
        .enumerate()
        .map(|(point, value)| {
            vec![
                point.to_string(),
                input_bits(point, variables),
                value.to_string(),
            ]
        })
        .collect::<Vec<_>>();
    let summary = if shown == values.len() {
        format!("Value preview ({shown} points)")
    } else {
        format!("Value preview (first {shown} of {} points)", values.len())
    };
    html::details(&summary, &html::table(&["Point", "Input", "Value"], &rows))
}

fn coefficient_rows(values: &[BigRational]) -> Vec<Vec<String>> {
    values
        .iter()
        .take(TABLE_PREVIEW_ROWS)
        .enumerate()
        .map(|(index, value)| vec![index.to_string(), value.to_string()])
        .collect()
}
