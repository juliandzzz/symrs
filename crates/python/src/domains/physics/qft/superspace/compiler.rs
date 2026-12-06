//! Kähler and superpotential action compilation and exact auxiliary elimination.

use pyo3::prelude::*;
use symrs_qft::superspace::ComponentPolynomial;
use symrs_qft::superspace::compiler::{
    self, AbelianGauge, ChiralComponent, ChiralMultiplet, KahlerFactor, LocalizedPolynomial,
    OffShellAction, OnShellAction, PolynomialTerm, VectorComponent,
};

use super::component_latex;
use super::{PyComponentPolynomial, PyJet, PyLorentzIndex, PySpinorIndex, gaussian};
use crate::coerce::rational;
use crate::core::latex::inline_math;
use crate::display::html::card;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyChiralMultiplet>()?;
    module.add_class::<PyAbelianGauge>()?;
    module.add_class::<PyKahlerFactor>()?;
    module.add_class::<PyOffShellAction>()?;
    module.add_class::<PyOnShellAction>()?;
    module.add_class::<PyLocalizedPolynomial>()?;
    module.add_function(wrap_pyfunction!(compile_action, module)?)?;
    Ok(())
}

/// An Abelian charge and a name used to generate distinct component jets.
#[pyclass(frozen, name = "ChiralMultiplet", module = "symrs.qft.superspace")]
struct PyChiralMultiplet(ChiralMultiplet);

#[pymethods]
impl PyChiralMultiplet {
    #[new]
    #[pyo3(signature = (name, charge=None))]
    fn new(name: String, charge: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let charge = charge.map(rational).transpose()?.unwrap_or_default();
        Ok(Self(ChiralMultiplet::new(name, charge)))
    }

    #[pyo3(signature = (*, conjugate=false))]
    fn scalar(&self, conjugate: bool) -> PyJet {
        let component = if conjugate {
            ChiralComponent::Antiscalar
        } else {
            ChiralComponent::Scalar
        };
        PyJet(self.0.jet(component))
    }

    #[pyo3(signature = (index, *, conjugate=false))]
    fn fermion(&self, index: PySpinorIndex, conjugate: bool) -> PyJet {
        let component = if conjugate {
            ChiralComponent::Antifermion(index.into())
        } else {
            ChiralComponent::Fermion(index.into())
        };
        PyJet(self.0.jet(component))
    }

    #[pyo3(signature = (*, conjugate=false))]
    fn auxiliary(&self, conjugate: bool) -> PyJet {
        let component = if conjugate {
            ChiralComponent::AntiAuxiliary
        } else {
            ChiralComponent::Auxiliary
        };
        PyJet(self.0.jet(component))
    }

    fn __repr__(&self) -> String {
        format!("ChiralMultiplet(scalar={:?})", self.scalar(false).0.name())
    }

    fn _repr_html_(&self) -> String {
        card(
            "Chiral multiplet",
            "Four-dimensional N = 1 matter",
            &[
                ("Scalar component", self.scalar(false).0.name().to_owned()),
                (
                    "Auxiliary component",
                    self.auxiliary(false).0.name().to_owned(),
                ),
            ],
        )
    }
}

/// One Abelian vector multiplet with exact kinetic and Fayet–Iliopoulos coefficients.
#[pyclass(frozen, name = "AbelianGauge", module = "symrs.qft.superspace")]
struct PyAbelianGauge(AbelianGauge);

#[pymethods]
impl PyAbelianGauge {
    #[new]
    #[pyo3(signature = (name, coupling, *, kinetic_coefficient=None, fayet_iliopoulos=None))]
    fn new(
        name: String,
        coupling: &Bound<'_, PyAny>,
        kinetic_coefficient: Option<&Bound<'_, PyAny>>,
        fayet_iliopoulos: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut gauge = AbelianGauge::new(name, rational(coupling)?);
        if let Some(coefficient) = kinetic_coefficient {
            gauge = gauge.with_kinetic_coefficient(gaussian(coefficient)?);
        }
        if let Some(parameter) = fayet_iliopoulos {
            gauge = gauge.with_fayet_iliopoulos(rational(parameter)?);
        }
        Ok(Self(gauge))
    }

    fn potential(&self, index: PyLorentzIndex) -> PyJet {
        PyJet(self.0.jet(VectorComponent::Potential(index.into())))
    }

    #[pyo3(signature = (index, *, conjugate=false))]
    fn gaugino(&self, index: PySpinorIndex, conjugate: bool) -> PyJet {
        let component = if conjugate {
            VectorComponent::Antigaugino(index.into())
        } else {
            VectorComponent::Gaugino(index.into())
        };
        PyJet(self.0.jet(component))
    }

    fn auxiliary(&self) -> PyJet {
        PyJet(self.0.jet(VectorComponent::Auxiliary))
    }

    fn __repr__(&self) -> String {
        format!("AbelianGauge(auxiliary={:?})", self.auxiliary().0.name())
    }

    fn _repr_html_(&self) -> String {
        card(
            "Abelian gauge multiplet",
            "Four-dimensional N = 1 vector multiplet",
            &[("Auxiliary component", self.auxiliary().0.name().to_owned())],
        )
    }
}

/// A Kähler variable indexed by its chiral multiplet position, starting at zero.
#[pyclass(frozen, eq, name = "KahlerFactor", module = "symrs.qft.superspace")]
#[derive(PartialEq)]
struct PyKahlerFactor(KahlerFactor);

#[pymethods]
impl PyKahlerFactor {
    #[staticmethod]
    fn antichiral(index: usize) -> Self {
        Self(KahlerFactor::Antichiral(index))
    }

    #[staticmethod]
    fn covariant_chiral(index: usize) -> Self {
        Self(KahlerFactor::CovariantChiral(index))
    }

    fn __repr__(&self) -> String {
        match self.0 {
            KahlerFactor::Antichiral(index) => format!("KahlerFactor.antichiral({index})"),
            KahlerFactor::CovariantChiral(index) => {
                format!("KahlerFactor.covariant_chiral({index})")
            }
        }
    }

    fn _repr_latex_(&self) -> String {
        let body = match self.0 {
            KahlerFactor::Antichiral(index) => format!(r"\bar\Phi_{{{index}}}"),
            KahlerFactor::CovariantChiral(index) => format!(r"\Phi^{{\mathrm{{cov}}}}_{{{index}}}"),
        };
        inline_math(&body)
    }
}

/// Off-shell component Lagrangian density, without integrations by parts.
#[pyclass(frozen, name = "OffShellAction", module = "symrs.qft.superspace")]
struct PyOffShellAction(OffShellAction);

#[pymethods]
impl PyOffShellAction {
    #[getter]
    fn lagrangian(&self) -> PyComponentPolynomial {
        PyComponentPolynomial(self.0.lagrangian().clone())
    }

    /// Solve the quadratic auxiliary equations and substitute the solutions.
    fn eliminate_auxiliaries(&self, py: Python<'_>) -> PyResult<PyOnShellAction> {
        py.detach(|| self.0.eliminate_auxiliaries())
            .map(PyOnShellAction)
            .map_err(symrs_error)
    }

    fn __repr__(&self) -> String {
        format!(
            "OffShellAction(lagrangian_terms={})",
            self.0.lagrangian().terms().len()
        )
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r#"\mathcal{{L}}_{{\mathrm{{off}}}}={}"#,
            component_latex(self.0.lagrangian())
        ))
    }
}

/// Component action reduced to the open domain where the auxiliary Hessian is invertible.
#[pyclass(frozen, name = "OnShellAction", module = "symrs.qft.superspace")]
struct PyOnShellAction(OnShellAction);

#[pymethods]
impl PyOnShellAction {
    #[getter]
    fn lagrangian(&self) -> PyLocalizedPolynomial {
        PyLocalizedPolynomial::from(self.0.lagrangian())
    }

    #[getter]
    fn scalar_potential(&self) -> PyLocalizedPolynomial {
        PyLocalizedPolynomial::from(self.0.scalar_potential())
    }

    fn solution(&self, auxiliary: &PyJet) -> Option<PyLocalizedPolynomial> {
        self.0
            .solution(&auxiliary.0)
            .map(PyLocalizedPolynomial::from)
    }

    fn __repr__(&self) -> String {
        format!(
            "OnShellAction(lagrangian_numerator_terms={})",
            self.0.lagrangian().numerator().terms().len()
        )
    }

    fn _repr_latex_(&self) -> String {
        let lagrangian = self.0.lagrangian();
        let potential = self.0.scalar_potential();
        inline_math(&format!(
            r#"\begin{{aligned}}\mathcal{{L}}_{{\mathrm{{on}}}}&={}\\ V&={}\end{{aligned}}"#,
            localized_latex(lagrangian.numerator(), lagrangian.denominator()),
            localized_latex(potential.numerator(), potential.denominator()),
        ))
    }
}

/// A component numerator divided by a polynomial required to be nonzero.
#[pyclass(
    frozen,
    eq,
    name = "LocalizedPolynomial",
    module = "symrs.qft.superspace"
)]
#[derive(PartialEq)]
struct PyLocalizedPolynomial {
    numerator: ComponentPolynomial,
    denominator: ComponentPolynomial,
}

#[pymethods]
impl PyLocalizedPolynomial {
    #[getter]
    fn numerator(&self) -> PyComponentPolynomial {
        PyComponentPolynomial(self.numerator.clone())
    }

    #[getter]
    fn denominator(&self) -> PyComponentPolynomial {
        PyComponentPolynomial(self.denominator.clone())
    }

    fn __repr__(&self) -> String {
        format!(
            "LocalizedPolynomial(numerator_terms={}, denominator_terms={})",
            self.numerator.terms().len(),
            self.denominator.terms().len()
        )
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&localized_latex(&self.numerator, &self.denominator))
    }
}

/// Project polynomial Kähler, superpotential and optional Abelian gauge terms to components.
/// Each input term is (coefficient, [(variable, power), …]); matter indices start at zero.
/// The caller supplies real, gauge-invariant Kähler data and a neutral superpotential.
#[pyfunction]
#[pyo3(signature = (matter, kahler, superpotential, *, gauge=None))]
fn compile_action(
    py: Python<'_>,
    matter: Vec<PyRef<'_, PyChiralMultiplet>>,
    kahler: Vec<KahlerTerm<'_>>,
    superpotential: Vec<SuperpotentialTerm<'_>>,
    gauge: Option<&PyAbelianGauge>,
) -> PyResult<PyOffShellAction> {
    let matter: Vec<_> = matter
        .into_iter()
        .map(|multiplet| multiplet.0.clone())
        .collect();
    let kahler = kahler
        .into_iter()
        .map(|(coefficient, factors)| {
            let factors = factors
                .into_iter()
                .map(|(factor, power)| (factor.0, power))
                .collect::<Vec<_>>();
            Ok(PolynomialTerm::new(gaussian(&coefficient)?, factors))
        })
        .collect::<PyResult<Vec<_>>>()?;
    let superpotential = superpotential
        .into_iter()
        .map(|(coefficient, factors)| Ok(PolynomialTerm::new(gaussian(&coefficient)?, factors)))
        .collect::<PyResult<Vec<_>>>()?;
    py.detach(|| {
        compiler::compile_action(
            &matter,
            &kahler,
            &superpotential,
            gauge.map(|sector| &sector.0),
        )
    })
    .map(PyOffShellAction)
    .map_err(symrs_error)
}

impl From<LocalizedPolynomial<'_>> for PyLocalizedPolynomial {
    fn from(value: LocalizedPolynomial<'_>) -> Self {
        Self {
            numerator: value.numerator().clone(),
            denominator: value.denominator().clone(),
        }
    }
}

type KahlerTerm<'py> = (Bound<'py, PyAny>, Vec<(PyRef<'py, PyKahlerFactor>, usize)>);
type SuperpotentialTerm<'py> = (Bound<'py, PyAny>, Vec<(usize, usize)>);

fn localized_latex(numerator: &ComponentPolynomial, denominator: &ComponentPolynomial) -> String {
    format!(
        r"\frac{{{}}}{{{}}}",
        component_latex(numerator),
        component_latex(denominator)
    )
}
