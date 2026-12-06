//! Multigraded EFT operator counts modulo free EOM and integration by parts.

use std::num::NonZeroU16;

use num_bigint::BigInt;
use num_rational::BigRational;
use pyo3::prelude::*;
use symrs_qft::hilbert::{
    self as eft, Chirality, Field, FieldKind, GaugeRep, HilbertSeries, Su3Rep,
};

use crate::core::latex::{inline_math, rational_latex};
use crate::display::html::{card, details, table};
use crate::support::symrs_error;

mod smeft;
mod torus;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyChirality>()?;
    module.add_class::<PyFieldKind>()?;
    module.add_class::<PySu3Rep>()?;
    module.add_class::<PyGaugeRep>()?;
    module.add_class::<PyField>()?;
    module.add_class::<PyHilbertSeries>()?;
    module.add_function(wrap_pyfunction!(hilbert_coefficient, module)?)?;
    module.add_function(wrap_pyfunction!(hilbert_series, module)?)?;
    smeft::register(module)?;
    torus::register(module)
}

/// The two spin factors of the complexified four-dimensional Lorentz group.
#[pyclass(
    eq,
    eq_int,
    from_py_object,
    frozen,
    name = "Chirality",
    module = "symrs.qft.hilbert"
)]
#[derive(Clone, Copy, PartialEq)]
enum PyChirality {
    Left,
    Right,
}

/// The shortened derivative tower of a massless free field.
#[pyclass(frozen, eq, name = "FieldKind", module = "symrs.qft.hilbert")]
#[derive(PartialEq)]
struct PyFieldKind(FieldKind);

#[pymethods]
impl PyFieldKind {
    #[staticmethod]
    fn scalar() -> Self {
        Self(FieldKind::Scalar)
    }

    #[staticmethod]
    fn weyl(chirality: PyChirality) -> Self {
        Self(FieldKind::Weyl(chirality.into()))
    }

    #[staticmethod]
    fn field_strength(chirality: PyChirality) -> Self {
        Self(FieldKind::FieldStrength(chirality.into()))
    }

    #[getter]
    fn dimension_twice(&self) -> u16 {
        self.0.dimension_twice()
    }

    /// Highest weights (twice the spins) at a derivative level after EOM/Bianchi shortening.
    fn lorentz_highest_weights(&self, derivatives: u16) -> (u32, u32) {
        let [left, right] = self.0.lorentz_highest_weights(derivatives);
        (left, right)
    }

    fn __repr__(&self) -> String {
        format!("FieldKind({:?})", self.0)
    }

    fn _repr_html_(&self) -> String {
        card(
            "Lorentz field type",
            "Shortened free-field derivative tower",
            &[
                ("Field", field_kind_name(self.0).to_owned()),
                (
                    "Engineering dimension",
                    inline_math(&dimension_latex(self.0.dimension_twice())),
                ),
            ],
        )
    }
}

/// A color representation identified by its two Dynkin labels.
#[pyclass(frozen, eq, name = "Su3Rep", module = "symrs.qft.hilbert")]
#[derive(PartialEq)]
struct PySu3Rep(Su3Rep);

#[pymethods]
impl PySu3Rep {
    #[new]
    fn new(p: u16, q: u16) -> Self {
        Self(Su3Rep::new(p, q))
    }

    #[getter]
    fn dynkin_labels(&self) -> (u16, u16) {
        let [p, q] = self.0.dynkin_labels();
        (p, q)
    }

    fn __repr__(&self) -> String {
        let (p, q) = self.dynkin_labels();
        format!("Su3Rep({p}, {q})")
    }

    fn _repr_latex_(&self) -> String {
        let [p, q] = self.0.dynkin_labels();
        inline_math(&format!(r#"\mathrm{{SU}}(3):\ ({p},{q})"#))
    }
}

/// A representation of SU(3) × SU(2) × U(1) with a common integer charge normalization.
#[pyclass(frozen, eq, name = "GaugeRep", module = "symrs.qft.hilbert")]
#[derive(PartialEq)]
struct PyGaugeRep(GaugeRep);

#[pymethods]
impl PyGaugeRep {
    #[new]
    #[pyo3(signature = (color=None, weak_highest_weight=0, abelian_charge=0))]
    fn new(color: Option<&PySu3Rep>, weak_highest_weight: u16, abelian_charge: i32) -> Self {
        Self(GaugeRep::new(
            color.map_or_else(Su3Rep::default, |rep| rep.0),
            weak_highest_weight,
            abelian_charge,
        ))
    }

    #[getter]
    fn color(&self) -> PySu3Rep {
        PySu3Rep(self.0.color())
    }

    #[getter]
    fn weak_highest_weight(&self) -> u16 {
        self.0.weak_highest_weight()
    }

    #[getter]
    fn abelian_charge(&self) -> i32 {
        self.0.abelian_charge()
    }

    fn __repr__(&self) -> String {
        format!(
            "GaugeRep(color={}, weak_highest_weight={}, abelian_charge={})",
            self.color().__repr__(),
            self.weak_highest_weight(),
            self.abelian_charge()
        )
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&gauge_rep_latex(self.0))
    }
}

/// One species of identical fields, optionally with several flavors.
#[pyclass(frozen, eq, name = "Field", module = "symrs.qft.hilbert")]
#[derive(PartialEq)]
struct PyField(Field);

#[pymethods]
impl PyField {
    #[new]
    #[pyo3(signature = (kind, gauge=None, flavors=1))]
    fn new(kind: &PyFieldKind, gauge: Option<&PyGaugeRep>, flavors: u16) -> PyResult<Self> {
        let flavors = positive_flavors(flavors)?;
        Ok(Self(Field::new(
            kind.0,
            gauge.map_or_else(GaugeRep::default, |rep| rep.0),
            flavors,
        )))
    }

    #[getter]
    fn kind(&self) -> PyFieldKind {
        PyFieldKind(self.0.kind())
    }

    #[getter]
    fn gauge(&self) -> PyGaugeRep {
        PyGaugeRep(self.0.gauge())
    }

    #[getter]
    fn flavors(&self) -> u16 {
        self.0.flavors().get()
    }

    fn __repr__(&self) -> String {
        format!(
            "Field(kind={}, gauge={}, flavors={})",
            self.kind().__repr__(),
            self.gauge().__repr__(),
            self.flavors()
        )
    }

    fn _repr_html_(&self) -> String {
        card(
            "EFT field",
            "Lorentz and gauge representation data",
            &[
                ("Field", field_kind_name(self.0.kind()).to_owned()),
                (
                    "Engineering dimension",
                    inline_math(&dimension_latex(self.0.kind().dimension_twice())),
                ),
                (
                    "Gauge representation",
                    inline_math(&gauge_rep_latex(self.0.gauge())),
                ),
                ("Flavors", self.0.flavors().get().to_string()),
            ],
        )
    }
}

/// A sparse field- and derivative-graded Hilbert series.
#[pyclass(frozen, eq, name = "HilbertSeries", module = "symrs.qft.hilbert")]
#[derive(PartialEq)]
struct PyHilbertSeries(HilbertSeries);

#[pymethods]
impl PyHilbertSeries {
    #[getter]
    fn max_dimension_twice(&self) -> u16 {
        self.0.max_dimension_twice()
    }

    /// Nonzero (doubled dimension, field powers, derivative count, multiplicity) terms.
    fn terms(&self) -> Vec<HilbertTerm> {
        self.0
            .terms()
            .map(|(dimension, class, count)| {
                (
                    dimension,
                    class.field_powers().to_vec(),
                    class.derivatives(),
                    count.clone(),
                )
            })
            .collect()
    }

    /// The sum over all classes at this dimension, or None beyond the truncation.
    fn total_at_dimension_twice(&self, dimension_twice: u16) -> Option<BigInt> {
        self.0.total_at_dimension_twice(dimension_twice)
    }

    fn __repr__(&self) -> String {
        format!(
            "HilbertSeries(max_dimension_twice={})",
            self.max_dimension_twice()
        )
    }

    fn _repr_html_(&self) -> String {
        let summary = card(
            "EFT Hilbert series",
            "Operator counts modulo free equations of motion and integration by parts",
            &[(
                "Maximum dimension",
                inline_math(&dimension_latex(self.0.max_dimension_twice())),
            )],
        );
        let mut terms = self.0.terms();
        let rows: Vec<_> = terms
            .by_ref()
            .take(12)
            .map(|(dimension, class, count)| {
                let powers = class
                    .field_powers()
                    .iter()
                    .map(u16::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                vec![
                    inline_math(&dimension_latex(dimension)),
                    format!("({powers})"),
                    class.derivatives().to_string(),
                    count.to_string(),
                ]
            })
            .collect();
        let caption = if terms.next().is_some() {
            "First 12 nonzero classes"
        } else {
            "Nonzero classes"
        };
        summary
            + &details(
                caption,
                &table(
                    &["Dimension", "Field powers", "Derivatives", "Multiplicity"],
                    &rows,
                ),
            )
    }
}

/// Count one specified class without evaluating lower orders.
#[pyfunction]
fn hilbert_coefficient(
    py: Python<'_>,
    fields: Vec<PyRef<'_, PyField>>,
    field_powers: Vec<u16>,
    derivatives: u16,
) -> PyResult<BigInt> {
    let fields = field_descriptors(fields);
    py.detach(|| eft::hilbert_coefficient(&fields, &field_powers, derivatives))
        .map_err(symrs_error)
}

/// Count 4D independent operators by Molien–Weyl projection of shortened plethystic factors.
#[pyfunction]
fn hilbert_series(
    py: Python<'_>,
    fields: Vec<PyRef<'_, PyField>>,
    max_dimension_twice: u16,
) -> PyHilbertSeries {
    let fields = field_descriptors(fields);
    PyHilbertSeries(py.detach(|| eft::hilbert_series(&fields, max_dimension_twice)))
}

impl From<PyChirality> for Chirality {
    fn from(value: PyChirality) -> Self {
        match value {
            PyChirality::Left => Self::Left,
            PyChirality::Right => Self::Right,
        }
    }
}

fn field_descriptors(fields: Vec<PyRef<'_, PyField>>) -> Vec<Field> {
    fields.into_iter().map(|field| field.0).collect()
}

fn positive_flavors(flavors: u16) -> PyResult<NonZeroU16> {
    NonZeroU16::new(flavors).ok_or_else(|| symrs_error("flavor count must be positive"))
}

type HilbertTerm = (u16, Vec<u16>, u16, BigInt);

fn field_kind_name(kind: FieldKind) -> &'static str {
    match kind {
        FieldKind::Scalar => "Scalar",
        FieldKind::Weyl(Chirality::Left) => "Left Weyl spinor",
        FieldKind::Weyl(Chirality::Right) => "Right Weyl spinor",
        FieldKind::FieldStrength(Chirality::Left) => "Left field strength",
        FieldKind::FieldStrength(Chirality::Right) => "Right field strength",
    }
}

fn dimension_latex(twice: u16) -> String {
    rational_latex(&BigRational::new(twice.into(), 2.into()))
}

fn gauge_rep_latex(rep: GaugeRep) -> String {
    let [p, q] = rep.color().dynkin_labels();
    format!(
        r#"(({p},{q}),{},{})_{{\mathrm{{SU}}(3)\times\mathrm{{SU}}(2)\times\mathrm{{U}}(1)}}"#,
        rep.weak_highest_weight(),
        rep.abelian_charge()
    )
}
