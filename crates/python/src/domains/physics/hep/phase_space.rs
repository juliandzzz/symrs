//! N-body phase space, cross-section integration, and Les Houches event I/O.

use std::sync::{Arc, OnceLock};

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;
use symrs_hep::{
    BreitWignerChannel, CrossSection, CrossSectionOptions, FourMomentum, Histogram1D, LhefError,
    LhefEvent, LhefInit, LhefParticle, LhefProcess, Observable, PhaseSpaceError,
    PhaseSpaceGenerator, PhaseSpacePoint, Rambo, read_lhef, write_lhef,
};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyFourMomentum>()?;
    module.add_class::<PyPhaseSpacePoint>()?;
    module.add_class::<PyRambo>()?;
    module.add_class::<PyBreitWignerChannel>()?;
    module.add_class::<PyHistogram1D>()?;
    module.add_class::<PyCrossSection>()?;
    module.add_function(wrap_pyfunction!(massless_phase_space_volume, module)?)?;
    module.add_function(wrap_pyfunction!(integrate_cross_section, module)?)?;
    module.add_class::<PyLhefProcess>()?;
    module.add_class::<PyLhefInit>()?;
    module.add_class::<PyLhefParticle>()?;
    module.add_class::<PyLhefEvent>()?;
    module.add_function(wrap_pyfunction!(py_read_lhef, module)?)?;
    module.add_function(wrap_pyfunction!(py_write_lhef, module)?)?;
    Ok(())
}

/// A four-momentum in metric signature (+,-,-,-).
#[pyclass(frozen, name = "FourMomentum", module = "symrs.hep")]
struct PyFourMomentum(FourMomentum);

#[pymethods]
impl PyFourMomentum {
    #[new]
    fn new(energy: f64, spatial: [f64; 3]) -> PyResult<Self> {
        if !energy.is_finite() || spatial.iter().any(|component| !component.is_finite()) {
            return Err(PyValueError::new_err(
                "four-momentum components must be finite",
            ));
        }
        Ok(Self(FourMomentum::new(energy, spatial)))
    }

    #[getter]
    fn energy(&self) -> f64 {
        self.0.energy()
    }

    #[getter]
    fn spatial(&self) -> (f64, f64, f64) {
        let [px, py, pz] = self.0.spatial();
        (px, py, pz)
    }

    fn dot(&self, other: &Self) -> f64 {
        self.0.dot(other.0)
    }

    fn mass_squared(&self) -> f64 {
        self.0.mass_squared()
    }

    fn __add__(&self, other: &Self) -> Self {
        Self(self.0 + other.0)
    }
}

/// An event with labeled outgoing momenta and a phase-space weight.
#[pyclass(frozen, name = "PhaseSpacePoint", module = "symrs.hep")]
struct PyPhaseSpacePoint {
    inner: PhaseSpacePoint,
    mass_order: Option<Arc<[usize]>>,
}

#[pymethods]
impl PyPhaseSpacePoint {
    /// For a custom event, the caller is responsible for on-shell kinematics and the measure.
    #[new]
    fn new(momenta: Vec<PyRef<'_, PyFourMomentum>>, weight: f64) -> PyResult<Self> {
        let momenta = momenta.iter().map(|p| p.0).collect();
        let inner = PhaseSpacePoint::new(momenta, weight).map_err(phase_space_error)?;
        Ok(Self {
            inner,
            mass_order: None,
        })
    }

    #[getter]
    fn momenta(&self) -> Vec<PyFourMomentum> {
        let momenta = self.inner.momenta();
        if let Some(order) = &self.mass_order {
            order
                .iter()
                .map(|&index| PyFourMomentum(momenta[index]))
                .collect()
        } else {
            momenta.iter().copied().map(PyFourMomentum).collect()
        }
    }

    #[getter]
    fn weight(&self) -> f64 {
        self.inner.weight()
    }
}

/// RAMBO sampler for massive or massless final-state particles.
#[pyclass(frozen, name = "Rambo", module = "symrs.hep")]
struct PyRambo(Rambo);

#[pymethods]
impl PyRambo {
    #[new]
    fn new(center_of_mass_energy: f64, masses: Vec<f64>) -> PyResult<Self> {
        Rambo::new(center_of_mass_energy, masses)
            .map(Self)
            .map_err(phase_space_error)
    }

    #[getter]
    fn center_of_mass_energy(&self) -> f64 {
        self.0.center_of_mass_energy()
    }

    #[getter]
    fn dimensions(&self) -> usize {
        self.0.dimensions()
    }

    /// Generates one event from a vector in the open unit cube.
    fn generate(&self, coordinates: Vec<f64>) -> PyResult<PyPhaseSpacePoint> {
        let inner = self.0.generate(&coordinates).map_err(phase_space_error)?;
        Ok(PyPhaseSpacePoint {
            inner,
            mass_order: None,
        })
    }

    /// Generates events in input order without holding the GIL.
    fn generate_batch(
        &self,
        py: Python<'_>,
        points: Vec<Vec<f64>>,
    ) -> PyResult<Vec<PyPhaseSpacePoint>> {
        generate_batch(py, &self.0, &points, None)
    }
}

/// A channel whose selected pair of final-state particles forms the resonance.
/// `pair_index` gives two distinct zero-based indices into `masses`.
/// Returned momenta follow the original order of `masses`.
#[pyclass(frozen, name = "BreitWignerChannel", module = "symrs.hep")]
struct PyBreitWignerChannel {
    inner: BreitWignerChannel,
    mass_order: Arc<[usize]>,
}

#[pymethods]
impl PyBreitWignerChannel {
    #[new]
    fn new(
        center_of_mass_energy: f64,
        masses: Vec<f64>,
        pair_index: (isize, isize),
        mass: f64,
        width: f64,
    ) -> PyResult<Self> {
        let pair = match [pair_index.0, pair_index.1].map(usize::try_from) {
            [Ok(i), Ok(j)] if i != j && i.max(j) < masses.len() => [i, j],
            _ => {
                return Err(PyValueError::new_err(
                    "pair_index must select two distinct zero-based indices in masses",
                ));
            }
        };
        let mut mass_order = vec![0; masses.len()];
        let native_masses: Vec<_> = pair
            .into_iter()
            .chain((0..masses.len()).filter(|index| !pair.contains(index)))
            .enumerate()
            .map(|(native_index, mass_index)| {
                mass_order[mass_index] = native_index;
                masses[mass_index]
            })
            .collect();
        let inner = BreitWignerChannel::new(
            center_of_mass_energy,
            native_masses,
            pair.len(),
            mass,
            width,
        )
        .map_err(phase_space_error)?;
        Ok(Self {
            inner,
            mass_order: mass_order.into(),
        })
    }

    #[getter]
    fn center_of_mass_energy(&self) -> f64 {
        self.inner.center_of_mass_energy()
    }

    #[getter]
    fn dimensions(&self) -> usize {
        self.inner.dimensions()
    }

    /// Generates one event from a vector in the open unit cube.
    fn generate(&self, coordinates: Vec<f64>) -> PyResult<PyPhaseSpacePoint> {
        let inner = self
            .inner
            .generate(&coordinates)
            .map_err(phase_space_error)?;
        Ok(PyPhaseSpacePoint {
            inner,
            mass_order: Some(self.mass_order.clone()),
        })
    }

    /// Generates events in input order without holding the GIL.
    fn generate_batch(
        &self,
        py: Python<'_>,
        points: Vec<Vec<f64>>,
    ) -> PyResult<Vec<PyPhaseSpacePoint>> {
        generate_batch(py, &self.inner, &points, Some(&self.mass_order))
    }
}

/// Returns the labeled massless n-body phase-space volume at s = E_cm².
#[pyfunction]
fn massless_phase_space_volume(s: f64, n: isize) -> PyResult<f64> {
    let n = usize::try_from(n).map_err(|_| phase_space_error(PhaseSpaceError::Multiplicity))?;
    symrs_hep::massless_phase_space_volume(s.sqrt(), n).map_err(|error| match error {
        PhaseSpaceError::InvalidKinematics => {
            PyValueError::new_err("s must be finite and positive")
        }
        error => phase_space_error(error),
    })
}

/// Weighted histogram with half-open bins; the last bin includes its right edge.
#[pyclass(name = "Histogram1D", module = "symrs.hep")]
struct PyHistogram1D(Histogram1D);

#[pymethods]
impl PyHistogram1D {
    #[new]
    fn new(edges: Vec<f64>) -> PyResult<Self> {
        Histogram1D::new(edges).map(Self).map_err(phase_space_error)
    }

    /// Adds a possibly signed weight. Returns false if the value is outside the bins.
    fn fill(&mut self, value: f64, weight: f64) -> PyResult<bool> {
        self.0.fill(value, weight).map_err(phase_space_error)
    }

    /// Returns (lower edge, upper edge, sum of weights, sqrt(sum of squared weights)) per bin.
    fn bins(&self) -> Vec<(f64, f64, f64, f64)> {
        self.0
            .bins()
            .map(|bin| (bin.lower, bin.upper, bin.weight, bin.error))
            .collect()
    }
}

/// Total cross section, Monte Carlo standard error and differential histograms.
#[pyclass(frozen, name = "CrossSection", module = "symrs.hep")]
struct PyCrossSection(CrossSection);

#[pymethods]
impl PyCrossSection {
    #[getter]
    fn value(&self) -> f64 {
        self.0.value()
    }

    #[getter]
    fn standard_error(&self) -> f64 {
        self.0.standard_error()
    }

    #[getter]
    fn histograms(&self) -> Vec<PyHistogram1D> {
        self.0
            .histograms()
            .iter()
            .cloned()
            .map(PyHistogram1D)
            .collect()
    }
}

/// Integrates a spin/color-averaged squared matrix element.
///
/// Each observable is a (bin_edges, callable) pair. Callbacks take a PhaseSpacePoint
/// and return a float, and may run on worker threads in unspecified order.
/// Histograms are returned in observable order.
#[pyfunction]
#[pyo3(signature = (generator, matrix_element, samples = 10000, seed = 0, incoming_masses = [0.0, 0.0], symmetry_factor = 1, observables = None))]
#[pyo3(
    text_signature = "(generator, matrix_element, samples=10000, seed=0, incoming_masses=(0.0, 0.0), symmetry_factor=1, observables=None)"
)]
fn integrate_cross_section(
    generator: &Bound<'_, PyAny>,
    matrix_element: Py<PyAny>,
    samples: usize,
    seed: u64,
    incoming_masses: [f64; 2],
    symmetry_factor: u64,
    observables: Option<Vec<(Vec<f64>, Py<PyAny>)>>,
) -> PyResult<PyCrossSection> {
    let py = generator.py();
    let (generator, mass_order): (&dyn PhaseSpaceGenerator, _) =
        if let Ok(rambo) = generator.cast::<PyRambo>() {
            (&rambo.get().0, None)
        } else if let Ok(channel) = generator.cast::<PyBreitWignerChannel>() {
            let channel = channel.get();
            (&channel.inner, Some(&channel.mass_order))
        } else {
            return Err(PyTypeError::new_err(
                "generator must be Rambo or BreitWignerChannel",
            ));
        };
    if !matrix_element.bind(py).is_callable() {
        return Err(PyTypeError::new_err("matrix_element must be callable"));
    }
    let observables = observables.unwrap_or_default();
    for (index, (_, measure)) in observables.iter().enumerate() {
        if !measure.bind(py).is_callable() {
            return Err(PyTypeError::new_err(format!(
                "observable {index} must have a callable measure"
            )));
        }
    }
    let options = CrossSectionOptions {
        samples,
        seed,
        incoming_masses,
        symmetry_factor,
    };
    py.detach(|| {
        integrate_with_callbacks(
            generator,
            options,
            &matrix_element,
            &observables,
            mass_order,
        )
    })
}

/// An LHEF subprocess with cross section and uncertainty in pb.
#[pyclass(frozen, name = "LhefProcess", module = "symrs.hep")]
struct PyLhefProcess(LhefProcess);

#[pymethods]
impl PyLhefProcess {
    #[new]
    fn new(process_id: i32, cross_section: f64, cross_section_error: f64, max_weight: f64) -> Self {
        Self(LhefProcess {
            process_id,
            cross_section,
            cross_section_error,
            max_weight,
        })
    }

    #[getter]
    fn process_id(&self) -> i32 {
        self.0.process_id
    }

    #[getter]
    fn cross_section(&self) -> f64 {
        self.0.cross_section
    }

    #[getter]
    fn cross_section_error(&self) -> f64 {
        self.0.cross_section_error
    }

    #[getter]
    fn max_weight(&self) -> f64 {
        self.0.max_weight
    }
}

/// LHEF initialization data: two beams (energies in GeV) and their subprocesses.
#[pyclass(frozen, name = "LhefInit", module = "symrs.hep")]
struct PyLhefInit(LhefInit);

#[pymethods]
impl PyLhefInit {
    #[new]
    #[pyo3(signature = (beam_ids, beam_energies, weight_strategy, processes, pdf_groups=(0, 0), pdf_ids=(0, 0)))]
    fn new(
        beam_ids: (i32, i32),
        beam_energies: (f64, f64),
        weight_strategy: i32,
        processes: Vec<PyRef<'_, PyLhefProcess>>,
        pdf_groups: (i32, i32),
        pdf_ids: (i32, i32),
    ) -> Self {
        Self(LhefInit {
            beam_ids: beam_ids.into(),
            beam_energies: beam_energies.into(),
            weight_strategy,
            processes: processes.iter().map(|process| process.0).collect(),
            pdf_groups: pdf_groups.into(),
            pdf_ids: pdf_ids.into(),
        })
    }

    #[getter]
    fn beam_ids(&self) -> (i32, i32) {
        self.0.beam_ids.into()
    }

    #[getter]
    fn beam_energies(&self) -> (f64, f64) {
        self.0.beam_energies.into()
    }

    #[getter]
    fn pdf_groups(&self) -> (i32, i32) {
        self.0.pdf_groups.into()
    }

    #[getter]
    fn pdf_ids(&self) -> (i32, i32) {
        self.0.pdf_ids.into()
    }

    #[getter]
    fn weight_strategy(&self) -> i32 {
        self.0.weight_strategy
    }

    #[getter]
    fn processes(&self) -> Vec<PyLhefProcess> {
        self.0
            .processes
            .iter()
            .copied()
            .map(PyLhefProcess)
            .collect()
    }
}

/// An LHEF particle row. Mother rows are one-based; 0 means absent.
#[pyclass(frozen, name = "LhefParticle", module = "symrs.hep")]
struct PyLhefParticle(LhefParticle);

#[pymethods]
impl PyLhefParticle {
    #[new]
    #[pyo3(signature = (pdg_id, status, mothers, color, momentum, mass, lifetime=0.0, spin=9.0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        pdg_id: i32,
        status: i32,
        mothers: (usize, usize),
        color: (i32, i32),
        momentum: &PyFourMomentum,
        mass: f64,
        lifetime: f64,
        spin: f64,
    ) -> PyResult<Self> {
        Ok(Self(LhefParticle {
            pdg_id,
            status: status.try_into().map_err(lhef_error)?,
            mothers: mothers.into(),
            color: color.into(),
            momentum: momentum.0,
            mass,
            lifetime,
            spin,
        }))
    }

    #[getter]
    fn pdg_id(&self) -> i32 {
        self.0.pdg_id
    }

    #[getter]
    fn status(&self) -> i32 {
        self.0.status as i32
    }

    #[getter]
    fn mothers(&self) -> (usize, usize) {
        self.0.mothers.into()
    }

    #[getter]
    fn color(&self) -> (i32, i32) {
        self.0.color.into()
    }

    #[getter]
    fn momentum(&self) -> PyFourMomentum {
        PyFourMomentum(self.0.momentum)
    }

    #[getter]
    fn mass(&self) -> f64 {
        self.0.mass
    }

    #[getter]
    fn lifetime(&self) -> f64 {
        self.0.lifetime
    }

    #[getter]
    fn spin(&self) -> f64 {
        self.0.spin
    }
}

/// An LHEF event with nominal weights and particle rows in file order.
#[pyclass(frozen, name = "LhefEvent", module = "symrs.hep")]
struct PyLhefEvent(LhefEvent);

#[pymethods]
impl PyLhefEvent {
    #[new]
    #[pyo3(signature = (process_id, weight, particles, scale=-1.0, alpha_qed=-1.0, alpha_qcd=-1.0))]
    fn new(
        process_id: i32,
        weight: f64,
        particles: Vec<PyRef<'_, PyLhefParticle>>,
        scale: f64,
        alpha_qed: f64,
        alpha_qcd: f64,
    ) -> Self {
        Self(LhefEvent {
            process_id,
            weight,
            scale,
            alpha_qed,
            alpha_qcd,
            particles: particles.iter().map(|particle| particle.0).collect(),
        })
    }

    /// Label existing outgoing momenta with (PDG ID, mass) pairs and supply
    /// two incoming particles in the same frame and units. Weight is the
    /// raw phase-space weight, not a cross section.
    #[staticmethod]
    fn from_phase_space_point(
        point: &PyPhaseSpacePoint,
        incoming: [PyRef<'_, PyLhefParticle>; 2],
        outgoing: Vec<(i32, f64)>,
        process_id: i32,
    ) -> PyResult<Self> {
        let incoming = incoming.map(|particle| particle.0);
        let mut event =
            LhefEvent::from_phase_space_point(&point.inner, incoming, &outgoing, process_id)
                .map_err(lhef_error)?;
        if let Some(order) = &point.mass_order {
            // The generator stores the selected pair first; Python labels keep the original mass order.
            for (particle, &index) in event.particles[2..].iter_mut().zip(order.iter()) {
                particle.momentum = point.inner.momenta()[index];
            }
        }
        Ok(Self(event))
    }

    #[getter]
    fn process_id(&self) -> i32 {
        self.0.process_id
    }

    #[getter]
    fn weight(&self) -> f64 {
        self.0.weight
    }

    #[getter]
    fn scale(&self) -> f64 {
        self.0.scale
    }

    #[getter]
    fn alpha_qed(&self) -> f64 {
        self.0.alpha_qed
    }

    #[getter]
    fn alpha_qcd(&self) -> f64 {
        self.0.alpha_qcd
    }

    #[getter]
    fn particles(&self) -> Vec<PyLhefParticle> {
        self.0
            .particles
            .iter()
            .copied()
            .map(PyLhefParticle)
            .collect()
    }
}

/// Parse nominal records from LHEF 3.0 XML text.
/// Headers, comments and extensions are discarded; event groups are rejected.
#[pyfunction(name = "read_lhef")]
fn py_read_lhef(py: Python<'_>, text: &str) -> PyResult<(PyLhefInit, Vec<PyLhefEvent>)> {
    let (init, events) = py.detach(|| read_lhef(text)).map_err(lhef_error)?;
    Ok((
        PyLhefInit(init),
        events.into_iter().map(PyLhefEvent).collect(),
    ))
}

/// Return LHEF 3.0 XML text for nominal initialization and event records.
#[pyfunction(name = "write_lhef")]
fn py_write_lhef(
    py: Python<'_>,
    init: &PyLhefInit,
    events: Vec<PyRef<'_, PyLhefEvent>>,
) -> PyResult<String> {
    let events: Vec<_> = events.iter().map(|event| event.0.clone()).collect();
    py.detach(|| write_lhef(&init.0, &events))
        .map_err(lhef_error)
}

fn lhef_error(error: LhefError) -> PyErr {
    PyValueError::new_err(error.to_string())
}

fn generate_batch(
    py: Python<'_>,
    generator: &impl PhaseSpaceGenerator,
    points: &[Vec<f64>],
    mass_order: Option<&Arc<[usize]>>,
) -> PyResult<Vec<PyPhaseSpacePoint>> {
    const PARALLEL_THRESHOLD: usize = 256;
    py.detach(|| -> Result<Vec<_>, _> {
        let evaluate = |(index, point): (usize, &Vec<f64>)| {
            generator
                .generate(point)
                .map(|inner| PyPhaseSpacePoint {
                    inner,
                    mass_order: mass_order.cloned(),
                })
                .map_err(|error| (index, error))
        };
        if points.len() < PARALLEL_THRESHOLD {
            points.iter().enumerate().map(evaluate).collect()
        } else {
            points
                .par_iter()
                .enumerate()
                .map(evaluate)
                .collect::<Vec<_>>()
                .into_iter()
                .collect()
        }
    })
    .map_err(|(index, error)| PyValueError::new_err(format!("point {index}: {error}")))
}

fn integrate_with_callbacks(
    generator: &dyn PhaseSpaceGenerator,
    options: CrossSectionOptions,
    matrix_element: &Py<PyAny>,
    observables: &[(Vec<f64>, Py<PyAny>)],
    mass_order: Option<&Arc<[usize]>>,
) -> PyResult<PyCrossSection> {
    let failure = OnceLock::new();
    let measures: Vec<_> = observables
        .iter()
        .map(|(_, measure)| {
            let failure = &failure;
            move |point: &PhaseSpacePoint| evaluate_callback(measure, point, mass_order, failure)
        })
        .collect();
    let native_observables: Vec<_> = observables
        .iter()
        .zip(&measures)
        .map(|((bin_edges, _), measure)| Observable { bin_edges, measure })
        .collect();
    let result = symrs_hep::integrate_cross_section(
        generator,
        options,
        |point| evaluate_callback(matrix_element, point, mass_order, &failure),
        &native_observables,
    );
    if let Some(error) = failure.into_inner() {
        return Err(error);
    }
    result.map(PyCrossSection).map_err(phase_space_error)
}

fn evaluate_callback(
    callback: &Py<PyAny>,
    point: &PhaseSpacePoint,
    mass_order: Option<&Arc<[usize]>>,
    failure: &OnceLock<PyErr>,
) -> f64 {
    // Both native callback paths reject NaN, stopping that chunk without losing the Python error.
    Python::attach(|py| {
        if failure.get().is_some() {
            return f64::NAN;
        }
        let point = PyPhaseSpacePoint {
            inner: point.clone(),
            mass_order: mass_order.cloned(),
        };
        let result = Py::new(py, point)
            .and_then(|point| callback.bind(py).call1((point,)))
            .and_then(|value| value.extract::<f64>());
        match result {
            Ok(value) => value,
            Err(error) => {
                let _ = failure.set(error);
                f64::NAN
            }
        }
    })
}

fn phase_space_error(error: PhaseSpaceError) -> PyErr {
    PyValueError::new_err(error.to_string())
}
