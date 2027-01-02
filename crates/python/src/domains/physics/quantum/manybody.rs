//! Exact ladder-operator algebra and angular momentum coefficients.

use std::collections::BTreeSet;

use num_traits::{One, Signed, ToPrimitive};
use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::prelude::*;
use symrs::math::SymbolicMatrixLimits;
use symrs::{DomainCondition, Expr};
use symrs_quantum::manybody::{
    angular_momentum as am, bch as expansion, coupled_cluster as cc, fermion_encoding as encoding,
    schrieffer_wolff as sw, second_quant as sq, wick,
};

use super::qinfo::PauliString;
use crate::coerce::{Rows, Scalar, Variable, matrix, matrix_rows, scalars, wrap_exprs};
use crate::core::PyExpr;
use crate::core::assumptions::{
    integer_proof, kernel_assumptions, simplify_conditions_with_assumptions,
};
use crate::core::latex::{inline_math, rational_latex, symbol_latex};
use crate::support::symrs_error;

type BchTerms = Vec<(Vec<String>, PyExpr)>;
type MagnusTerms = Vec<(Vec<usize>, PyExpr)>;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Orbital>()?;
    module.add_class::<SqExpr>()?;
    module.add_class::<PauliExpansion>()?;
    module.add_class::<SchriefferWolff>()?;
    module.add_class::<CcsdSimilarity>()?;
    module.add_function(wrap_pyfunction!(jordan_wigner, module)?)?;
    module.add_function(wrap_pyfunction!(bravyi_kitaev, module)?)?;
    module.add_function(wrap_pyfunction!(schrieffer_wolff, module)?)?;
    module.add_function(wrap_pyfunction!(ccsd, module)?)?;
    module.add_function(wrap_pyfunction!(bch, module)?)?;
    module.add_function(wrap_pyfunction!(magnus, module)?)?;
    module.add_function(wrap_pyfunction!(hausdorff, module)?)?;
    module.add_function(wrap_pyfunction!(wigner_3j, module)?)?;
    module.add_function(wrap_pyfunction!(wigner_6j, module)?)?;
    module.add_function(wrap_pyfunction!(wigner_9j, module)?)?;
    module.add_function(wrap_pyfunction!(clebsch_gordan, module)?)?;
    Ok(())
}

/// Concrete, free, or dummy index in a spin-orbital space.
#[pyclass(frozen, module = "symrs.quantum")]
struct Orbital(sq::Index);

#[pymethods]
impl Orbital {
    #[staticmethod]
    #[pyo3(signature = (index, space="general"))]
    fn concrete(index: u64, space: &str) -> PyResult<Self> {
        Ok(Self(sq::Index::concrete(orbital_space(space)?, index)))
    }

    #[staticmethod]
    #[pyo3(signature = (label, space="general"))]
    fn free(label: String, space: &str) -> PyResult<Self> {
        Ok(Self(sq::Index::free(orbital_space(space)?, label)))
    }

    #[staticmethod]
    #[pyo3(signature = (label, space="general"))]
    fn dummy(label: String, space: &str) -> PyResult<Self> {
        Ok(Self(sq::Index::dummy(orbital_space(space)?, label)))
    }
}

/// Exact polynomial in fermionic or bosonic ladder operators.
#[pyclass(frozen, eq, module = "symrs.quantum")]
#[derive(PartialEq)]
struct SqExpr(sq::SqExpr);

#[pymethods]
impl SqExpr {
    #[new]
    #[pyo3(signature = (coefficient=None, *, statistics="fermion"))]
    fn new(coefficient: Option<Scalar>, statistics: &str) -> PyResult<Self> {
        let value = coefficient.map_or_else(|| symrs::Expr::integer(0), |x| x.0);
        let value = value
            .as_rational()
            .ok_or_else(|| PyValueError::new_err("coefficient must be rational"))?;
        Ok(Self(sq::SqExpr::scalar(
            parse_statistics(statistics)?,
            value.clone(),
        )))
    }

    #[staticmethod]
    #[pyo3(signature = (orbital, *, statistics="fermion"))]
    fn create(orbital: &Orbital, statistics: &str) -> PyResult<Self> {
        let word = sq::OperatorBlock::raw([sq::Ladder::create(orbital.0.clone())]);
        let term = sq::SqTerm::new([], [], [word]);
        Ok(Self(sq::SqExpr::from_terms(
            parse_statistics(statistics)?,
            [(term, num_rational::BigRational::from_integer(1.into()))],
        )))
    }

    #[staticmethod]
    #[pyo3(signature = (orbital, *, statistics="fermion"))]
    fn annihilate(orbital: &Orbital, statistics: &str) -> PyResult<Self> {
        let word = sq::OperatorBlock::raw([sq::Ladder::annihilate(orbital.0.clone())]);
        let term = sq::SqTerm::new([], [], [word]);
        Ok(Self(sq::SqExpr::from_terms(
            parse_statistics(statistics)?,
            [(term, num_rational::BigRational::from_integer(1.into()))],
        )))
    }

    fn _repr_latex_(&self) -> String {
        if self.0.is_zero() {
            return inline_math("0");
        }
        let operator = match self.0.statistics() {
            sq::Statistics::Fermionic => "a",
            sq::Statistics::Bosonic => "b",
        };
        let mut body = String::new();
        for (term, coefficient) in self.0.terms() {
            let magnitude = coefficient.abs();
            let product = sq_term_latex(term, operator);
            body.push_str(match (body.is_empty(), coefficient.is_negative()) {
                (true, true) => "-",
                (true, false) => "",
                (false, true) => " - ",
                (false, false) => " + ",
            });
            if product.is_empty() || !magnitude.is_one() {
                body.push_str(&rational_latex(&magnitude));
                if !product.is_empty() {
                    body.push_str(r"\,");
                }
            }
            body.push_str(&product);
        }
        inline_math(&body)
    }

    #[getter]
    fn is_zero(&self) -> bool {
        self.0.is_zero()
    }

    #[getter]
    fn term_count(&self) -> usize {
        self.0.terms().len()
    }

    /// Exact scalar coefficient, or None if operators or indexed factors remain.
    fn scalar_value(&self) -> PyResult<Option<PyExpr>> {
        let mut terms = self.0.terms();
        if let Some((term, coefficient)) = terms.next() {
            if terms.next().is_some()
                || !term.blocks().is_empty()
                || !term.tensors().is_empty()
                || !term.deltas().is_empty()
            {
                return Ok(None);
            }
            return symrs::Expr::from_rational(coefficient.clone())
                .map(PyExpr::from_expr)
                .map(Some)
                .map_err(symrs_error);
        }
        Ok(Some(PyExpr::from_expr(symrs::Expr::integer(0))))
    }

    fn scale(&self, coefficient: Scalar) -> PyResult<Self> {
        Ok(Self(
            self.0.scale(&crate::coerce::expr_rational(&coefficient.0)?),
        ))
    }

    fn __add__(&self, rhs: &Self) -> PyResult<Self> {
        self.0.add(&rhs.0).map(Self).map_err(symrs_error)
    }

    fn __sub__(&self, rhs: &Self) -> PyResult<Self> {
        self.0.sub(&rhs.0).map(Self).map_err(symrs_error)
    }

    fn __mul__(&self, py: Python<'_>, rhs: &Self) -> PyResult<Self> {
        py.detach(|| {
            self.0
                .multiply(&rhs.0, sq::SqLimits::default())
                .map(Self)
                .map_err(symrs_error)
        })
    }

    #[pyo3(signature = (vacuum="true"))]
    fn normal_order(&self, py: Python<'_>, vacuum: &str) -> PyResult<Self> {
        let vacuum = parse_vacuum(vacuum)?;
        py.detach(|| {
            self.0
                .normal_order(vacuum, sq::SqLimits::default())
                .map(Self)
                .map_err(symrs_error)
        })
    }

    #[pyo3(signature = (vacuum="true"))]
    fn wick_expand(&self, py: Python<'_>, vacuum: &str) -> PyResult<Self> {
        let vacuum = parse_vacuum(vacuum)?;
        py.detach(|| {
            wick::wick_expand(&self.0, vacuum, sq::SqLimits::default())
                .map(Self)
                .map_err(symrs_error)
        })
    }

    #[pyo3(signature = (vacuum="true"))]
    fn wick_vev(&self, py: Python<'_>, vacuum: &str) -> PyResult<Self> {
        let vacuum = parse_vacuum(vacuum)?;
        py.detach(|| {
            wick::wick_vev(&self.0, vacuum, sq::SqLimits::default())
                .map(Self)
                .map_err(symrs_error)
        })
    }

    fn canonicalize_contractions(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| {
            wick::canonicalize_contractions(&self.0, sq::SqLimits::default())
                .map(Self)
                .map_err(symrs_error)
        })
    }
}

fn sq_term_latex(term: &sq::SqTerm, operator: &str) -> String {
    let mut factors = Vec::new();
    let dummy_indices: BTreeSet<_> = term.indices().filter(|index| index.is_dummy()).collect();
    if !dummy_indices.is_empty() {
        let indices = dummy_indices
            .into_iter()
            .map(sq_index_latex)
            .collect::<Vec<_>>()
            .join(", ");
        factors.push(format!(r"\sum_{{{indices}}}"));
    }
    factors.extend(term.tensors().iter().map(|tensor| {
        let name = symbol_latex(tensor.name());
        if tensor.indices().is_empty() {
            return name;
        }
        let indices = tensor
            .indices()
            .iter()
            .map(sq_index_latex)
            .collect::<Vec<_>>()
            .join(", ");
        format!("{{{name}}}_{{{indices}}}")
    }));
    factors.extend(term.deltas().iter().map(|delta| {
        let (left, right) = delta.indices();
        let space = orbital_space_latex(delta.space());
        format!(
            r"\delta{space}_{{{}, {}}}",
            sq_index_latex(left),
            sq_index_latex(right)
        )
    }));
    factors.extend(
        term.blocks()
            .iter()
            .map(|block| sq_block_latex(block, operator)),
    );
    factors.join(r"\,")
}

fn sq_block_latex(block: &sq::OperatorBlock, operator: &str) -> String {
    let word = block
        .word()
        .iter()
        .map(|ladder| {
            let index = sq_index_latex(ladder.index());
            let power = match ladder.kind() {
                sq::LadderKind::Create => r"^{\dagger}",
                sq::LadderKind::Annihilate => "",
            };
            format!("{operator}{power}_{{{index}}}")
        })
        .collect::<Vec<_>>()
        .join(r"\,");
    match block.reference() {
        None => word,
        Some(sq::Vacuum::True) => format!(r":\!{word}\!:"),
        Some(sq::Vacuum::Fermi) => format!(r":\!{word}\!:_{{\mathrm{{F}}}}"),
    }
}

fn sq_index_latex(index: &sq::Index) -> String {
    let label = match index.label() {
        sq::IndexLabel::Concrete(orbital) => orbital.to_string(),
        sq::IndexLabel::Free(label) => symbol_latex(label),
        sq::IndexLabel::Dummy(label) => format!(r"\widetilde{{{}}}", symbol_latex(label)),
        sq::IndexLabel::Generated(id) => format!(r"\widetilde{{d}}_{{{id}}}"),
    };
    let space = orbital_space_latex(index.space());
    if space.is_empty() {
        label
    } else {
        format!("{{{label}}}{space}")
    }
}

fn orbital_space_latex(space: sq::OrbitalSpace) -> &'static str {
    match space {
        sq::OrbitalSpace::General => "",
        sq::OrbitalSpace::Occupied => r"^{\mathrm{occ}}",
        sq::OrbitalSpace::Virtual => r"^{\mathrm{virt}}",
    }
}

/// Sparse Pauli sum; each exact coefficient multiplies the entire phased string.
#[pyclass(frozen, module = "symrs.quantum")]
struct PauliExpansion(encoding::PauliExpansion);

#[pymethods]
impl PauliExpansion {
    #[getter]
    fn qubit_count(&self) -> usize {
        self.0.qubit_count()
    }

    fn terms(&self, py: Python<'_>) -> PyResult<Vec<(PauliString, PyExpr)>> {
        py.detach(|| {
            self.0
                .terms()
                .map(|(pauli, coefficient)| {
                    let coefficient =
                        Expr::from_rational(coefficient.clone()).map_err(symrs_error)?;
                    Ok((pauli.into(), PyExpr::from_expr(coefficient)))
                })
                .collect()
        })
    }
}

/// Map raw fermion words with concrete orbital IDs to occupation qubits.
#[pyfunction]
fn jordan_wigner(py: Python<'_>, expr: &SqExpr, qubits: usize) -> PyResult<PauliExpansion> {
    py.detach(|| encoding::jordan_wigner(&expr.0, qubits, sq::SqLimits::default()))
        .map(PauliExpansion)
        .map_err(symrs_error)
}

/// Map raw fermion words with concrete orbital IDs to Fenwick-parity qubits.
#[pyfunction]
fn bravyi_kitaev(py: Python<'_>, expr: &SqExpr, qubits: usize) -> PyResult<PauliExpansion> {
    py.detach(|| encoding::bravyi_kitaev(&expr.0, qubits, sq::SqLimits::default()))
        .map(PauliExpansion)
        .map_err(symrs_error)
}

/// Formal generator and effective Hamiltonian coefficients in the original eigenbasis.
#[pyclass(frozen, module = "symrs.quantum")]
struct SchriefferWolff(sw::SchriefferWolff);

#[pymethods]
impl SchriefferWolff {
    /// Generator coefficients (S1, S2) in the zero block-diagonal gauge.
    fn generators(&self, py: Python<'_>) -> PyResult<(Rows, Rows)> {
        let [first, second] = self.0.generators();
        py.detach(|| Ok((matrix_rows(first)?, matrix_rows(second)?)))
    }

    /// Effective Hamiltonian coefficients of orders zero through three.
    fn effective(&self, py: Python<'_>) -> PyResult<(Rows, Rows, Rows, Rows)> {
        let [h0, h1, h2, h3] = self.0.effective();
        py.detach(|| {
            Ok((
                matrix_rows(h0)?,
                matrix_rows(h1)?,
                matrix_rows(h2)?,
                matrix_rows(h3)?,
            ))
        })
    }

    /// Guard pairs (predicate name, arguments); None denotes a nonzero test.
    #[getter]
    fn domain_conditions(&self) -> Vec<(Option<String>, Vec<PyExpr>)> {
        self.0
            .domain_conditions()
            .iter()
            .map(|condition| match condition {
                DomainCondition::NonZero(expr) => (None, vec![PyExpr::from_expr(expr.clone())]),
                DomainCondition::Predicate { name, args } => {
                    (Some(name.to_string()), wrap_exprs(args.iter().cloned()))
                }
            })
            .collect()
    }
}

/// Block-diagonalize diag(energies) + λ V through third order; equal labels form a block.
#[pyfunction]
fn schrieffer_wolff(
    py: Python<'_>,
    energies: Vec<Scalar>,
    v: Vec<Vec<Scalar>>,
    blocks: Vec<usize>,
) -> PyResult<SchriefferWolff> {
    py.detach(|| {
        sw::schrieffer_wolff(
            &scalars(energies),
            &matrix(v)?,
            &blocks,
            SymbolicMatrixLimits::default(),
        )
        .map(SchriefferWolff)
        .map_err(symrs_error)
    })
}

/// Wick-normal-ordered coupled-cluster similarity transform for a Fermi reference.
#[pyclass(frozen, module = "symrs.quantum")]
struct CcsdSimilarity(cc::CcsdSimilarity);

#[pymethods]
impl CcsdSimilarity {
    fn reference(&self, py: Python<'_>) -> SqExpr {
        py.detach(|| SqExpr(self.0.reference()))
    }

    fn single(&self, py: Python<'_>, hole: &Orbital, particle: &Orbital) -> PyResult<SqExpr> {
        py.detach(|| self.0.single(&hole.0, &particle.0, sq::SqLimits::default()))
            .map(SqExpr)
            .map_err(symrs_error)
    }

    /// Project onto a double excitation; swapping either ordered pair flips the sign.
    fn double(
        &self,
        py: Python<'_>,
        holes: (PyRef<'_, Orbital>, PyRef<'_, Orbital>),
        particles: (PyRef<'_, Orbital>, PyRef<'_, Orbital>),
    ) -> PyResult<SqExpr> {
        let (i, j) = holes;
        let (a, b) = particles;
        let holes = [&i.0, &j.0];
        let particles = [&a.0, &b.0];
        py.detach(|| self.0.double(holes, particles, sq::SqLimits::default()))
            .map(SqExpr)
            .map_err(symrs_error)
    }
}

/// Compute exp(-t) h exp(t) for a two-body-or-lower Hamiltonian and pure singles/doubles t.
#[pyfunction]
fn ccsd(py: Python<'_>, h: &SqExpr, t: &SqExpr) -> PyResult<CcsdSimilarity> {
    py.detach(|| cc::ccsd(&h.0, &t.0, sq::SqLimits::default()))
        .map(CcsdSimilarity)
        .map_err(symrs_error)
}

/// Returns (nested bracket argument names, exact coefficient) pairs.
#[pyfunction]
#[pyo3(signature = (a, b, order, *, steps=1_000_000))]
fn bch(py: Python<'_>, a: Variable, b: Variable, order: usize, steps: usize) -> PyResult<BchTerms> {
    py.detach(|| {
        expansion::bch(&a.0, &b.0, order, steps)
            .map_err(symrs_error)?
            .commutators()
            .iter()
            .map(|term| {
                let coefficient =
                    symrs::Expr::from_rational(term.coefficient().clone()).map_err(symrs_error)?;
                Ok((
                    term.arguments()
                        .iter()
                        .map(|arg| arg.name().to_owned())
                        .collect(),
                    PyExpr::from_expr(coefficient),
                ))
            })
            .collect()
    })
}

/// Returns (time indices of a nested bracket, exact coefficient) pairs.
#[pyfunction]
fn magnus(py: Python<'_>, order: usize) -> PyResult<MagnusTerms> {
    py.detach(|| {
        expansion::magnus(order)
            .map_err(symrs_error)?
            .iter()
            .map(|term| {
                let coefficient =
                    symrs::Expr::from_rational(term.coefficient().clone()).map_err(symrs_error)?;
                Ok((term.arguments().to_vec(), PyExpr::from_expr(coefficient)))
            })
            .collect()
    })
}

#[pyfunction]
#[pyo3(signature = (h, t, order, vacuum="true"))]
fn hausdorff(
    py: Python<'_>,
    h: &SqExpr,
    t: &SqExpr,
    order: usize,
    vacuum: &str,
) -> PyResult<SqExpr> {
    let vacuum = parse_vacuum(vacuum)?;
    py.detach(|| {
        expansion::hausdorff(&h.0, &t.0, order, vacuum, sq::SqLimits::default())
            .map(SqExpr)
            .map_err(symrs_error)
    })
}

/// All angular momenta and magnetic projections are specified as twice their value.
#[pyfunction]
fn wigner_3j(py: Python<'_>, twice_j: [i64; 3], twice_m: [i64; 3]) -> PyResult<PyExpr> {
    py.detach(|| {
        am::wigner_3j(spins(twice_j)?, twice_m, am::AngularLimits::default())
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    })
}

/// Doubled values define the Condon–Shortley coupling coefficient.
/// Symbolic affine inputs are supported for coupling the first spin to spin 1/2
/// when the integer projection selection rules follow from declared assumptions.
#[pyfunction]
fn clebsch_gordan(py: Python<'_>, twice_j: [Scalar; 3], twice_m: [Scalar; 3]) -> PyResult<PyExpr> {
    let twice_j = twice_j.map(|Scalar(value)| value);
    let twice_m = twice_m.map(|Scalar(value)| value);
    let inputs = twice_j.iter().chain(&twice_m);
    if inputs.clone().all(|value| value.as_rational().is_some()) {
        let [j1, j2, j3] = &twice_j;
        let conditions = inputs
            .flat_map(|value| value.domain_conditions().iter().cloned())
            .collect::<Vec<_>>();
        let [m1, m2, m3] = &twice_m;
        let j = [
            doubled_integer(j1)?,
            doubled_integer(j2)?,
            doubled_integer(j3)?,
        ];
        let m = [
            doubled_integer(m1)?,
            doubled_integer(m2)?,
            doubled_integer(m3)?,
        ];
        return py.detach(|| {
            am::clebsch_gordan(spins(j)?, m, am::AngularLimits::default())
                .map(|value| PyExpr::from_expr(value.with_conditions(conditions)))
                .map_err(symrs_error)
        });
    }
    let declarations = Expr::add(inputs.clone().cloned());
    let integrality = integer_proof(&declarations)?;
    let facts = kernel_assumptions(None, inputs)?;
    py.detach(|| {
        let coefficient = am::clebsch_gordan_spin_half(&twice_j, &twice_m, &facts, integrality)
            .map_err(symrs_error)?;
        Ok(PyExpr::from_expr(simplify_conditions_with_assumptions(
            coefficient,
            Some(&facts),
        )))
    })
}

fn doubled_integer(value: &Expr) -> PyResult<i64> {
    let Some(value) = value.as_rational().filter(|value| value.is_integer()) else {
        return Err(PyValueError::new_err(
            "doubled quantum numbers must be integers",
        ));
    };
    value
        .numer()
        .to_i64()
        .ok_or_else(|| PyOverflowError::new_err("doubled quantum number does not fit in i64"))
}

/// All angular momenta are specified as twice their value.
#[pyfunction]
fn wigner_6j(py: Python<'_>, rows: [[i64; 3]; 2]) -> PyResult<PyExpr> {
    let [a, b] = rows;
    py.detach(|| {
        am::wigner_6j([spins(a)?, spins(b)?], am::AngularLimits::default())
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    })
}

/// All angular momenta are specified as twice their value.
#[pyfunction]
fn wigner_9j(py: Python<'_>, rows: [[i64; 3]; 3]) -> PyResult<PyExpr> {
    let [a, b, c] = rows;
    py.detach(|| {
        am::wigner_9j(
            [spins(a)?, spins(b)?, spins(c)?],
            am::AngularLimits::default(),
        )
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
    })
}

fn spins([a, b, c]: [i64; 3]) -> PyResult<[am::Spin; 3]> {
    let spin = |j| am::Spin::new(j).map_err(symrs_error);
    Ok([spin(a)?, spin(b)?, spin(c)?])
}

fn orbital_space(space: &str) -> PyResult<sq::OrbitalSpace> {
    match space {
        "general" => Ok(sq::OrbitalSpace::General),
        "occupied" => Ok(sq::OrbitalSpace::Occupied),
        "virtual" => Ok(sq::OrbitalSpace::Virtual),
        _ => Err(PyValueError::new_err(
            "space must be general, occupied, or virtual",
        )),
    }
}

fn parse_statistics(value: &str) -> PyResult<sq::Statistics> {
    match value {
        "fermion" => Ok(sq::Statistics::Fermionic),
        "boson" => Ok(sq::Statistics::Bosonic),
        _ => Err(PyValueError::new_err("statistics must be fermion or boson")),
    }
}

fn parse_vacuum(value: &str) -> PyResult<sq::Vacuum> {
    match value {
        "true" => Ok(sq::Vacuum::True),
        "fermi" => Ok(sq::Vacuum::Fermi),
        _ => Err(PyValueError::new_err("vacuum must be true or fermi")),
    }
}
