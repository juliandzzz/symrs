//! SMEFT sectors and Warsaw-basis counting conventions.

use num_bigint::BigInt;
use pyo3::prelude::*;
use symrs_qft::hilbert::smeft::{self, EftOrder, Multiplet, OperatorSector, SmeftBasis};

use super::positive_flavors;
use crate::display::html::card;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyMultiplet>()?;
    module.add_class::<PySmeftBasis>()?;
    module.add_class::<PyOperatorSector>()?;
    module.add_function(wrap_pyfunction!(smeft_basis, module)?)?;
    Ok(())
}

/// The Standard Model fields, with conjugate multiplicities counted separately.
#[pyclass(
    eq,
    eq_int,
    from_py_object,
    frozen,
    name = "Multiplet",
    module = "symrs.qft.hilbert"
)]
#[derive(Clone, Copy, PartialEq)]
enum PyMultiplet {
    Higgs,
    QuarkDoublet,
    LeptonDoublet,
    UpAntiquark,
    DownAntiquark,
    Positron,
    Gluon,
    WeakStrength,
    HyperchargeStrength,
}

/// SMEFT Hilbert coefficients at one engineering dimension.
#[pyclass(frozen, name = "SmeftBasis", module = "symrs.qft.hilbert")]
struct PySmeftBasis(SmeftBasis);

#[pymethods]
impl PySmeftBasis {
    #[getter]
    fn sectors(&self) -> Vec<PyOperatorSector> {
        self.0
            .sectors()
            .iter()
            .cloned()
            .map(PyOperatorSector)
            .collect()
    }

    #[getter]
    fn total(&self) -> BigInt {
        self.0.total()
    }

    #[getter]
    fn baryon_conserving(&self) -> BigInt {
        self.0.baryon_conserving()
    }

    /// (Hermitian representatives, complex representatives) at dimension six for one generation.
    fn warsaw_representatives(&self) -> Option<(BigInt, BigInt)> {
        self.0
            .warsaw_representatives()
            .map(|count| (count.hermitian, count.complex))
    }

    fn __repr__(&self) -> String {
        format!("SmeftBasis(sectors={})", self.0.sectors().len())
    }

    fn _repr_html_(&self) -> String {
        let mut rows = vec![
            ("Sectors", self.0.sectors().len().to_string()),
            ("Independent operators", self.0.total().to_string()),
            (
                "Baryon-conserving operators",
                self.0.baryon_conserving().to_string(),
            ),
        ];
        if let Some(count) = self.0.warsaw_representatives() {
            rows.push((
                "Hermitian Warsaw representatives",
                count.hermitian.to_string(),
            ));
            rows.push(("Complex Warsaw representatives", count.complex.to_string()));
        }
        card(
            "SMEFT operator basis",
            "Independent operators grouped by field content",
            &rows,
        )
    }
}

/// Independent operators of fixed field content and derivative degree.
#[pyclass(frozen, eq, name = "OperatorSector", module = "symrs.qft.hilbert")]
#[derive(PartialEq)]
struct PyOperatorSector(OperatorSector);

#[pymethods]
impl PyOperatorSector {
    /// The powers of the field and its conjugate, in that order.
    fn field_powers(&self, field: PyMultiplet) -> (u16, u16) {
        let [field, conjugate] = self.0.field_powers(field.into());
        (field, conjugate)
    }

    #[getter]
    fn derivatives(&self) -> u16 {
        self.0.derivatives()
    }

    #[getter]
    fn multiplicity(&self) -> BigInt {
        self.0.multiplicity().clone()
    }

    #[getter]
    fn baryon_number(&self) -> i32 {
        self.0.baryon_number()
    }

    fn __repr__(&self) -> String {
        format!(
            "OperatorSector(derivatives={}, baryon_number={}, multiplicity={})",
            self.derivatives(),
            self.baryon_number(),
            self.0.multiplicity()
        )
    }

    fn _repr_html_(&self) -> String {
        let fields = [
            (Multiplet::Higgs, "H"),
            (Multiplet::QuarkDoublet, "Q"),
            (Multiplet::LeptonDoublet, "L"),
            (Multiplet::UpAntiquark, "uᶜ"),
            (Multiplet::DownAntiquark, "dᶜ"),
            (Multiplet::Positron, "eᶜ"),
            (Multiplet::Gluon, "G"),
            (Multiplet::WeakStrength, "W"),
            (Multiplet::HyperchargeStrength, "B"),
        ];
        let content = fields
            .into_iter()
            .map(|(field, name)| (name, self.0.field_powers(field)))
            .filter(|(_, [power, conjugate])| *power != 0 || *conjugate != 0)
            .map(|(name, [power, conjugate])| format!("{name}: {power}/{conjugate}"))
            .collect::<Vec<_>>()
            .join(", ");
        card(
            "SMEFT operator sector",
            "Fixed field content and derivative degree",
            &[
                ("Field / conjugate powers", content),
                ("Derivatives", self.0.derivatives().to_string()),
                ("Baryon number", self.0.baryon_number().to_string()),
                ("Multiplicity", self.0.multiplicity().to_string()),
            ],
        )
    }
}

/// Count independent SMEFT operators at engineering dimension five, six, or seven.
#[pyfunction]
#[pyo3(signature = (dimension, generations=1))]
fn smeft_basis(py: Python<'_>, dimension: u16, generations: u16) -> PyResult<PySmeftBasis> {
    let order = match dimension {
        5 => EftOrder::Five,
        6 => EftOrder::Six,
        7 => EftOrder::Seven,
        _ => return Err(symrs_error("SMEFT dimension must be 5, 6, or 7")),
    };
    let generations = positive_flavors(generations)?;
    crate::support::cancel::run_detach(py, || {
        smeft::smeft_basis(order, generations)
            .map(PySmeftBasis)
            .map_err(symrs_error)
    })
}

impl From<PyMultiplet> for Multiplet {
    fn from(value: PyMultiplet) -> Self {
        match value {
            PyMultiplet::Higgs => Self::Higgs,
            PyMultiplet::QuarkDoublet => Self::QuarkDoublet,
            PyMultiplet::LeptonDoublet => Self::LeptonDoublet,
            PyMultiplet::UpAntiquark => Self::UpAntiquark,
            PyMultiplet::DownAntiquark => Self::DownAntiquark,
            PyMultiplet::Positron => Self::Positron,
            PyMultiplet::Gluon => Self::Gluon,
            PyMultiplet::WeakStrength => Self::WeakStrength,
            PyMultiplet::HyperchargeStrength => Self::HyperchargeStrength,
        }
    }
}
