//! Elastic finite-volume quantization blocks.

use pyo3::prelude::*;
use symrs::Expr;
use symrs_qft::lattice::finite_volume::quantization::{self, ElasticChannel, QuantizationMatrix};

use crate::core::expr::PyExpr;
use crate::core::latex::{inline_math, latex};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyLuscherQuantization>()?;
    module.add_function(wrap_pyfunction!(luscher_zeta_weight, module)?)
}

/// Exact equal-mass elastic quantization block through D wave.
/// Channels: rest_A1g, rest_T1u, rest_Eg, rest_T2g, axis_A1_even,
/// axis_A1_odd, axis_E_odd. Axis-boosted channels are for momentum along z.
/// Phase shifts are ordered by partial_waves; omitted inputs are symbolic.
#[pyclass(frozen, name = "LuscherQuantization", module = "symrs.qft.lattice")]
struct PyLuscherQuantization(QuantizationMatrix);

#[pymethods]
impl PyLuscherQuantization {
    #[new]
    #[pyo3(signature = (channel, *, cot_delta=None, w00=None, w20=None, w40=None))]
    fn new(
        channel: &str,
        cot_delta: Option<Vec<Bound<'_, PyAny>>>,
        w00: Option<&Bound<'_, PyAny>>,
        w20: Option<&Bound<'_, PyAny>>,
        w40: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let channel = channel.parse::<ElasticChannel>().map_err(symrs_error)?;
        let cot_delta = match cot_delta {
            Some(values) => values
                .iter()
                .map(PyExpr::coerce_expr)
                .collect::<PyResult<_>>()?,
            None => channel
                .partial_waves()
                .iter()
                .map(|l| Expr::symbol(format!("cot_delta_{l}")))
                .collect::<Vec<_>>(),
        };
        let weight = |value: Option<&Bound<'_, PyAny>>, name| {
            value
                .map(PyExpr::coerce_expr)
                .unwrap_or_else(|| Ok(Expr::symbol(name)))
        };
        channel
            .quantization(
                &cot_delta,
                &[
                    weight(w00, "w00")?,
                    weight(w20, "w20")?,
                    weight(w40, "w40")?,
                ],
            )
            .map(Self)
            .map_err(symrs_error)
    }

    /// Identifier of this rest- or moving-frame irrep block.
    #[getter]
    fn channel(&self) -> &'static str {
        self.0.channel().name()
    }

    /// Orbital angular momenta aligned with the matrix rows.
    #[getter]
    fn partial_waves(&self) -> Vec<u32> {
        self.0
            .channel()
            .partial_waves()
            .iter()
            .map(|&l| u32::from(l))
            .collect()
    }

    /// Exact matrix M − cot(delta_l) with one row per retained partial wave.
    #[getter]
    fn matrix(&self) -> Vec<Vec<PyExpr>> {
        self.0
            .rows()
            .into_iter()
            .map(|row| row.into_iter().map(PyExpr::from_expr).collect())
            .collect()
    }

    /// Exact determinant of the block; its zeros are finite-volume levels.
    #[getter]
    fn determinant(&self) -> PyExpr {
        PyExpr::from_expr(self.0.determinant())
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!("{} = 0", latex(&self.0.determinant())))
    }
}

/// Return w_lm = Z_lm / (gamma pi^(3/2) q^(l+1)).
/// q is dimensionless (L k / (2 pi)), is nonzero, and gamma is at least one.
#[pyfunction(signature = (zeta, degree, q, gamma=None))]
fn luscher_zeta_weight(
    zeta: &Bound<'_, PyAny>,
    degree: u8,
    q: &Bound<'_, PyAny>,
    gamma: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyExpr> {
    let coerce = PyExpr::coerce_expr;
    let gamma = gamma
        .map(coerce)
        .transpose()?
        .unwrap_or_else(|| Expr::integer(1));
    quantization::zeta_weight(coerce(zeta)?, degree, coerce(q)?, gamma)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}
