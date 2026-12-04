//! Exact atomic angular couplings and weak-field shifts.

use std::num::NonZeroU32;

use pyo3::prelude::*;
use symrs_amo_optics::amo::angular::{
    self, AngularLimits, CoupledMomentum as NativeCoupling, MagneticState as NativeState, Spin,
};
use symrs_quantum::manybody::angular_momentum as wigner;

use crate::coerce::{Scalar, fraction, rational};
use crate::core::PyExpr;
use crate::core::latex::inline_math;
use crate::core::latex::rational_latex;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<MagneticState>()?;
    module.add_class::<CoupledMomentum>()?;
    module.add_class::<Parity>()?;
    module.add_class::<Multipole>()?;
    module.add_function(wrap_pyfunction!(wigner_3j, module)?)?;
    module.add_function(wrap_pyfunction!(wigner_6j, module)?)?;
    module.add_function(wrap_pyfunction!(wigner_9j, module)?)?;
    module.add_function(wrap_pyfunction!(tensor_selection_allows, module)?)?;
    module.add_function(wrap_pyfunction!(multipole_selection_allows, module)?)?;
    module.add_function(wrap_pyfunction!(wigner_eckart_coefficient, module)?)?;
    module.add_function(wrap_pyfunction!(recouple_first_factor, module)?)?;
    module.add_function(wrap_pyfunction!(recouple_tensor_product, module)?)?;
    module.add_function(wrap_pyfunction!(lande_g, module)?)?;
    module.add_function(wrap_pyfunction!(zeeman_shift, module)?)?;
    module.add_function(wrap_pyfunction!(linear_stark_element, module)?)?;
    module.add_function(wrap_pyfunction!(quadratic_stark_shift, module)?)?;
    Ok(())
}

/// An atomic magnetic sublevel, specified by integer 2j and 2m.
#[pyclass(frozen, module = "symrs.amo_optics.amo")]
struct MagneticState(NativeState);

#[pymethods]
impl MagneticState {
    #[new]
    fn new(twice_j: i64, twice_m: i64) -> PyResult<Self> {
        NativeState::new(spin(twice_j)?, twice_m)
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn twice_j(&self) -> i64 {
        self.0.j().twice_j()
    }

    #[getter]
    fn twice_m(&self) -> i64 {
        self.0.twice_m()
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\left|{}, {}\right\rangle",
            half_integer_latex(self.twice_j()),
            half_integer_latex(self.twice_m())
        ))
    }

    fn __repr__(&self) -> String {
        format!(
            "MagneticState(twice_j={}, twice_m={})",
            self.twice_j(),
            self.twice_m()
        )
    }
}

/// Two angular momenta and their coupled total, all in doubled units.
#[pyclass(frozen, module = "symrs.amo_optics.amo")]
struct CoupledMomentum(NativeCoupling);

#[pymethods]
impl CoupledMomentum {
    #[new]
    fn new(factors: [i64; 2], total: i64) -> PyResult<Self> {
        NativeCoupling::new(spins(factors)?, spin(total)?)
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn factors(&self) -> (i64, i64) {
        let [first, second] = self.0.factors().map(Spin::twice_j);
        (first, second)
    }

    #[getter]
    fn total(&self) -> i64 {
        self.0.total().twice_j()
    }

    fn _repr_latex_(&self) -> String {
        let (first, second) = self.factors();
        inline_math(&format!(
            r"\left({}\otimes{}\right)_{{J={}}}",
            half_integer_latex(first),
            half_integer_latex(second),
            half_integer_latex(self.total())
        ))
    }

    fn __repr__(&self) -> String {
        format!(
            "CoupledMomentum(factors={:?}, total={})",
            self.factors(),
            self.total()
        )
    }
}

fn half_integer_latex(twice: i64) -> String {
    rational_latex(&num_rational::BigRational::new(twice.into(), 2.into()))
}

/// Inversion parity of an atomic state.
#[pyclass(eq, eq_int, from_py_object, frozen, module = "symrs.amo_optics.amo")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum Parity {
    Even,
    Odd,
}

/// Electric or magnetic radiation of positive integer rank (not doubled).
#[pyclass(frozen, module = "symrs.amo_optics.amo")]
struct Multipole(angular::Multipole);

#[pymethods]
impl Multipole {
    #[staticmethod]
    fn electric(rank: u32) -> PyResult<Self> {
        let rank =
            NonZeroU32::new(rank).ok_or_else(|| symrs_error("multipole rank must be positive"))?;
        Ok(Self(angular::Multipole::Electric(rank)))
    }

    #[staticmethod]
    fn magnetic(rank: u32) -> PyResult<Self> {
        let rank =
            NonZeroU32::new(rank).ok_or_else(|| symrs_error("multipole rank must be positive"))?;
        Ok(Self(angular::Multipole::Magnetic(rank)))
    }

    #[getter]
    fn rank(&self) -> u32 {
        match self.0 {
            angular::Multipole::Electric(rank) | angular::Multipole::Magnetic(rank) => rank.get(),
        }
    }

    #[getter]
    fn is_electric(&self) -> bool {
        matches!(self.0, angular::Multipole::Electric(_))
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\mathrm{{{}}}_{{{}}}",
            if self.is_electric() { "E" } else { "M" },
            self.rank()
        ))
    }

    fn __repr__(&self) -> String {
        let kind = if self.is_electric() {
            "electric"
        } else {
            "magnetic"
        };
        format!("Multipole.{kind}({})", self.rank())
    }
}

/// Wigner 3j symbol in doubled angular-momentum and projection units.
#[pyfunction]
fn wigner_3j(py: Python<'_>, twice_j: [i64; 3], twice_m: [i64; 3]) -> PyResult<PyExpr> {
    let angular_momenta = spins(twice_j)?;
    py.detach(|| wigner::wigner_3j(angular_momenta, twice_m, AngularLimits::default()))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Wigner 6j symbol; entries are doubled angular momenta.
#[pyfunction]
fn wigner_6j(py: Python<'_>, rows: [[i64; 3]; 2]) -> PyResult<PyExpr> {
    let [first, second] = rows;
    let rows = [spins(first)?, spins(second)?];
    py.detach(|| wigner::wigner_6j(rows, AngularLimits::default()))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Wigner 9j symbol; entries are doubled angular momenta.
#[pyfunction]
fn wigner_9j(py: Python<'_>, rows: [[i64; 3]; 3]) -> PyResult<PyExpr> {
    let [first, second, third] = rows;
    let rows = [spins(first)?, spins(second)?, spins(third)?];
    py.detach(|| wigner::wigner_9j(rows, AngularLimits::default()))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

#[pyfunction]
fn tensor_selection_allows(
    bra: &MagneticState,
    twice_rank: i64,
    twice_q: i64,
    ket: &MagneticState,
) -> PyResult<bool> {
    Ok(angular::tensor_selection_allows(
        bra.0,
        spin(twice_rank)?,
        twice_q,
        ket.0,
    ))
}

#[pyfunction]
fn multipole_selection_allows(
    bra: (PyRef<'_, MagneticState>, Parity),
    multipole: &Multipole,
    twice_q: i64,
    ket: (PyRef<'_, MagneticState>, Parity),
) -> bool {
    angular::multipole_selection_allows(
        (bra.0.0, bra.1.into()),
        multipole.0,
        twice_q,
        (ket.0.0, ket.1.into()),
    )
}

/// Factor multiplying the reduced matrix element in the Condon–Shortley convention.
#[pyfunction]
fn wigner_eckart_coefficient(
    py: Python<'_>,
    bra: &MagneticState,
    twice_rank: i64,
    twice_q: i64,
    ket: &MagneticState,
) -> PyResult<PyExpr> {
    let rank = spin(twice_rank)?;
    py.detach(|| {
        angular::wigner_eckart_coefficient(bra.0, rank, twice_q, ket.0, AngularLimits::default())
    })
    .map(PyExpr::from_expr)
    .map_err(symrs_error)
}

/// Factor multiplying a reduced matrix element acting on the first coupled factor.
#[pyfunction]
fn recouple_first_factor(
    py: Python<'_>,
    bra: &CoupledMomentum,
    twice_rank: i64,
    ket: &CoupledMomentum,
) -> PyResult<PyExpr> {
    let rank = spin(twice_rank)?;
    py.detach(|| angular::recouple_first_factor(bra.0, rank, ket.0, AngularLimits::default()))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Factor multiplying two single-factor reduced matrix elements.
#[pyfunction]
fn recouple_tensor_product(
    py: Python<'_>,
    bra: &CoupledMomentum,
    twice_factor_ranks: [i64; 2],
    twice_rank: i64,
    ket: &CoupledMomentum,
) -> PyResult<PyExpr> {
    let ranks = spins(twice_factor_ranks)?;
    let rank = spin(twice_rank)?;
    py.detach(|| {
        angular::recouple_tensor_product(bra.0, ranks, rank, ket.0, AngularLimits::default())
    })
    .map(PyExpr::from_expr)
    .map_err(symrs_error)
}

#[pyfunction]
fn lande_g(
    py: Python<'_>,
    term: &CoupledMomentum,
    g: [Bound<'_, PyAny>; 2],
) -> PyResult<Option<Py<PyAny>>> {
    let [first, second] = g;
    angular::lande_g(term.0, [&rational(&first)?, &rational(&second)?])
        .map(|value| fraction(py, &value))
        .transpose()
}

#[pyfunction]
fn zeeman_shift(
    state: &MagneticState,
    g: &Bound<'_, PyAny>,
    bohr_magneton: Scalar,
    field: Scalar,
) -> PyResult<PyExpr> {
    Ok(PyExpr::from_expr(angular::zeeman_shift(
        state.0,
        &rational(g)?,
        &bohr_magneton.0,
        &field.0,
    )))
}

#[pyfunction]
fn linear_stark_element(
    py: Python<'_>,
    bra: (PyRef<'_, MagneticState>, Parity),
    ket: (PyRef<'_, MagneticState>, Parity),
    reduced_dipole: Scalar,
    field: Scalar,
) -> PyResult<PyExpr> {
    let bra = (bra.0.0, bra.1.into());
    let ket = (ket.0.0, ket.1.into());
    py.detach(|| {
        angular::linear_stark_element(
            bra,
            ket,
            &reduced_dipole.0,
            &field.0,
            AngularLimits::default(),
        )
    })
    .map(PyExpr::from_expr)
    .map_err(symrs_error)
}

#[pyfunction]
fn quadratic_stark_shift(
    state: &MagneticState,
    scalar_polarizability: Scalar,
    tensor_polarizability: Scalar,
    field: Scalar,
) -> PyExpr {
    PyExpr::from_expr(angular::quadratic_stark_shift(
        state.0,
        &scalar_polarizability.0,
        &tensor_polarizability.0,
        &field.0,
    ))
}

impl From<Parity> for angular::Parity {
    fn from(value: Parity) -> Self {
        match value {
            Parity::Even => Self::Even,
            Parity::Odd => Self::Odd,
        }
    }
}

fn spin(twice_j: i64) -> PyResult<Spin> {
    Spin::new(twice_j).map_err(symrs_error)
}
fn spins<const N: usize>(twice_j: [i64; N]) -> PyResult<[Spin; N]> {
    let mut values = [Spin::new(0).map_err(symrs_error)?; N];
    for (value, doubled) in values.iter_mut().zip(twice_j) {
        *value = spin(doubled)?;
    }
    Ok(values)
}
