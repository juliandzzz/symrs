//! Multigraded EFT operator counts modulo free EOM and integration by parts.

use std::num::NonZeroU16;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;
use pyo3::prelude::*;
use symrs_qft::hilbert::{
    self as eft, Chirality, Field, FieldKind, GaugeRep, HilbertSeries, Parity, ParityHilbertSeries,
    Su3Rep,
};

use crate::core::latex::{inline_math, rational_latex};
use crate::display::html::{card, details, table};
use crate::support::{cancel::run_detach, symrs_error};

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
    module.add_function(wrap_pyfunction!(vacuum_gravity_5d, module)?)?;
    module.add_class::<PyParity>()?;
    module.add_class::<PyParityHilbertSeries>()?;
    module.add_function(wrap_pyfunction!(hilbert_series_parity, module)?)?;
    module.add_function(wrap_pyfunction!(hilbert_parity_coefficient, module)?)?;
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
    /// A massless scalar. With shift symmetry the first allowed jet is ∂φ,
    /// counted as one field and one derivative, also in IBP currents.
    #[staticmethod]
    #[pyo3(signature = (*, shift_symmetric = false))]
    fn scalar(shift_symmetric: bool) -> Self {
        Self(if shift_symmetric {
            FieldKind::ShiftSymmetricScalar
        } else {
            FieldKind::Scalar
        })
    }

    #[staticmethod]
    fn weyl(chirality: PyChirality) -> Self {
        Self(FieldKind::Weyl(chirality.into()))
    }

    #[staticmethod]
    fn field_strength(chirality: PyChirality) -> Self {
        Self(FieldKind::FieldStrength(chirality.into()))
    }

    /// Spin-3/2 curvature of dimension 5/2. Pair both chiralities for Majorana parity.
    #[staticmethod]
    fn gravitino_curvature(chirality: PyChirality) -> Self {
        Self(FieldKind::gravitino_curvature(chirality.into()))
    }

    /// Chiral spin-two Weyl curvature of engineering dimension two.
    #[staticmethod]
    fn weyl_curvature(chirality: PyChirality) -> Self {
        Self(FieldKind::WeylCurvature(chirality.into()))
    }

    #[getter]
    fn dimension_twice(&self) -> u16 {
        self.0.dimension_twice()
    }

    /// Highest weights (twice the spins) after EOM/Bianchi shortening. Level zero
    /// describes the field even when shift symmetry excludes this mode.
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
    run_detach(py, || {
        eft::hilbert_coefficient(&fields, &field_powers, derivatives).map_err(symrs_error)
    })
}

/// Count 4D independent operators by Molien–Weyl projection of shortened plethystic factors.
#[pyfunction]
fn hilbert_series(
    py: Python<'_>,
    fields: Vec<PyRef<'_, PyField>>,
    max_dimension_twice: u16,
) -> PyResult<PyHilbertSeries> {
    let fields = field_descriptors(fields);
    run_detach(py, || {
        eft::hilbert_series(&fields, max_dimension_twice)
            .map(PyHilbertSeries)
            .map_err(symrs_error)
    })
}

/// Count SO(5) vacuum gravity operators by Weyl tensor power and derivatives.
/// Uses doubled dimensions and includes parity-odd scalars and the identity.
#[pyfunction]
fn vacuum_gravity_5d(py: Python<'_>, max_dimension_twice: u16) -> PyResult<PyHilbertSeries> {
    py.detach(|| eft::vacuum_gravity_5d(max_dimension_twice))
        .map(PyHilbertSeries)
        .map_err(symrs_error)
}

impl From<PyChirality> for Chirality {
    fn from(value: PyChirality) -> Self {
        match value {
            PyChirality::Left => Self::Left,
            PyChirality::Right => Self::Right,
        }
    }
}

/// Intrinsic spatial parity eigenvalue for parity-invariant scalar species.
#[pyclass(
    eq,
    eq_int,
    from_py_object,
    frozen,
    name = "Parity",
    module = "symrs.qft.hilbert"
)]
#[derive(Clone, Copy, PartialEq)]
enum PyParity {
    Even,
    Odd,
}

impl From<PyParity> for Parity {
    fn from(value: PyParity) -> Self {
        match value {
            PyParity::Even => Self::Even,
            PyParity::Odd => Self::Odd,
        }
    }
}

/// O(4) parity-graded Hilbert series decomposed into P+ (even) and P- (odd) sectors.
#[pyclass(frozen, eq, name = "ParityHilbertSeries", module = "symrs.qft.hilbert")]
#[derive(PartialEq)]
struct PyParityHilbertSeries(ParityHilbertSeries);

#[pymethods]
impl PyParityHilbertSeries {
    #[getter]
    fn max_dimension_twice(&self) -> u16 {
        self.0.max_dimension_twice()
    }

    /// Parity-even (P+) Hilbert series.
    #[getter]
    fn even(&self) -> PyHilbertSeries {
        PyHilbertSeries(self.0.even().clone())
    }

    /// Parity-odd (P-) Hilbert series.
    #[getter]
    fn odd(&self) -> PyHilbertSeries {
        PyHilbertSeries(self.0.odd().clone())
    }

    /// Total connected SO(4) Hilbert series (P+ + P-).
    #[getter]
    fn total(&self) -> PyHilbertSeries {
        PyHilbertSeries(self.0.total().clone())
    }

    /// Returns (P+, P-) totals at this doubled dimension, or None beyond truncation.
    fn total_at_dimension_twice(&self, dimension_twice: u16) -> Option<(BigInt, BigInt)> {
        self.0.total_at_dimension_twice(dimension_twice)
    }

    fn __repr__(&self) -> String {
        format!(
            "ParityHilbertSeries(max_dimension_twice={})",
            self.max_dimension_twice()
        )
    }

    fn _repr_html_(&self) -> String {
        let summary = card(
            "O(4) parity-graded Hilbert series",
            "Operator counts split into P+ (even) and P- (odd) sectors modulo EOM and IBP",
            &[(
                "Maximum dimension",
                inline_math(&dimension_latex(self.0.max_dimension_twice())),
            )],
        );
        let mut rows = Vec::new();
        for dim_twice in 0..=self.0.max_dimension_twice() {
            if let Some((even, odd)) = self.0.total_at_dimension_twice(dim_twice) {
                let total = &even + &odd;
                if !total.is_zero() {
                    rows.push(vec![
                        inline_math(&dimension_latex(dim_twice)),
                        even.to_string(),
                        odd.to_string(),
                        total.to_string(),
                    ]);
                }
            }
        }
        summary
            + &details(
                "Dimensions",
                &table(&["Dimension", "P+", "P-", "Total"], &rows),
            )
    }
}

/// Count O(4) parity-graded 4D operators (P+ / P-) through `max_dimension_twice`.
/// Give one intrinsic parity per scalar in input order, including shifted scalars.
#[pyfunction]
#[pyo3(signature = (fields, max_dimension_twice, *, scalar_parities = None))]
fn hilbert_series_parity(
    py: Python<'_>,
    fields: Vec<PyRef<'_, PyField>>,
    max_dimension_twice: u16,
    scalar_parities: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyParityHilbertSeries> {
    let fields = field_descriptors(fields);
    let parities = extract_scalar_parities(scalar_parities)?;
    run_detach(py, || {
        match parities.as_deref() {
            Some(sp) => {
                eft::hilbert_series_parity_with_scalar_parities(&fields, sp, max_dimension_twice)
            }
            None => eft::hilbert_series_parity(&fields, max_dimension_twice),
        }
        .map(PyParityHilbertSeries)
        .map_err(symrs_error)
    })
}

/// Count (P+, P-) for one operator class (or its parity orbit if non-self-conjugate).
/// Give one intrinsic parity per scalar in input order, including shifted scalars.
#[pyfunction]
#[pyo3(signature = (fields, field_powers, derivatives, *, scalar_parities = None))]
fn hilbert_parity_coefficient(
    py: Python<'_>,
    fields: Vec<PyRef<'_, PyField>>,
    field_powers: Vec<u16>,
    derivatives: u16,
    scalar_parities: Option<&Bound<'_, PyAny>>,
) -> PyResult<(BigInt, BigInt)> {
    let fields = field_descriptors(fields);
    let parities = extract_scalar_parities(scalar_parities)?;
    run_detach(py, || {
        match parities.as_deref() {
            Some(sp) => eft::hilbert_parity_coefficient_with_scalar_parities(
                &fields,
                sp,
                &field_powers,
                derivatives,
            ),
            None => eft::hilbert_parity_coefficient(&fields, &field_powers, derivatives),
        }
        .map_err(symrs_error)
    })
}

fn extract_scalar_parities(value: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<Parity>>> {
    let Some(value) = value else {
        return Ok(None);
    };
    let mut out = Vec::new();
    for item in value.try_iter()? {
        let item = item?;
        if let Ok(parity) = item.extract::<PyParity>() {
            out.push(parity.into());
        } else if let Ok(sign) = item.extract::<i8>() {
            match sign {
                1 => out.push(Parity::Even),
                -1 => out.push(Parity::Odd),
                _ => {
                    return Err(symrs_error(
                        "scalar parity must be Parity.Even, Parity.Odd, +1, or -1",
                    ));
                }
            }
        } else {
            return Err(symrs_error(
                "scalar parity must be Parity.Even, Parity.Odd, +1, or -1",
            ));
        }
    }
    Ok(Some(out))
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
        FieldKind::ShiftSymmetricScalar => "Shift-symmetric scalar",
        FieldKind::Weyl(Chirality::Left) => "Left Weyl spinor",
        FieldKind::Weyl(Chirality::Right) => "Right Weyl spinor",
        FieldKind::FieldStrength(Chirality::Left) => "Left field strength",
        FieldKind::FieldStrength(Chirality::Right) => "Right field strength",
        FieldKind::GravitinoCurvature(Chirality::Left) => "Left gravitino curvature",
        FieldKind::GravitinoCurvature(Chirality::Right) => "Right gravitino curvature",
        FieldKind::WeylCurvature(Chirality::Left) => "Left Weyl curvature",
        FieldKind::WeylCurvature(Chirality::Right) => "Right Weyl curvature",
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
