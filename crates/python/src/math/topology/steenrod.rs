//! Steenrod operations and bounded minimal resolutions for the mod-two Adams E2 page.

use std::collections::BTreeMap;

use pyo3::prelude::*;
use symrs_topology::steenrod::{
    adem::Mod2Adem,
    milnor::Mod2Milnor,
    odd::{OddAdem, OddOperation},
    resolution::{AdamsBidegree, AdamsLimits, AdamsResolution, SquareAction, SteenrodModule},
};

use crate::display::html;
use crate::support::symrs_error;

type Word = Vec<usize>;
type OddWord = Vec<Option<usize>>;
type OddTensorTerm = (OddWord, OddWord, u64);
type ExtDimensions = BTreeMap<(usize, i32), usize>;
type Cochain = (usize, i32, Vec<bool>);

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyMod2Adem>()?;
    module.add_class::<PyMod2Milnor>()?;
    module.add_class::<PyOddAdem>()?;
    module.add_class::<PyAdamsResolution>()?;
    module.add_function(wrap_pyfunction!(adams_ext, module)?)
}

/// A mod-two Steenrod operation in the admissible Adem basis.
#[pyclass(name = "Mod2Adem", module = "symrs.topology", frozen)]
struct PyMod2Adem(Mod2Adem);

#[pymethods]
impl PyMod2Adem {
    /// Reduces a word of squares written in product order.
    #[new]
    fn new(py: Python<'_>, word: Word) -> PyResult<Self> {
        py.detach(|| Mod2Adem::from_word(&word).map(Self))
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn zero() -> Self {
        Self(Mod2Adem::zero())
    }

    #[staticmethod]
    fn one() -> Self {
        Self(Mod2Adem::one())
    }

    #[staticmethod]
    fn sq(exponent: usize) -> Self {
        Self(Mod2Adem::sq(exponent))
    }

    #[staticmethod]
    fn basis(py: Python<'_>, degree: usize) -> Vec<Self> {
        py.detach(|| Mod2Adem::basis(degree).into_iter().map(Self).collect())
    }

    #[getter]
    fn terms(&self, py: Python<'_>) -> Vec<Word> {
        py.detach(|| self.0.terms().map(<[_]>::to_vec).collect())
    }

    fn __eq__(&self, py: Python<'_>, other: &Self) -> bool {
        py.detach(|| self.0 == other.0)
    }

    fn __add__(&self, py: Python<'_>, other: &Self) -> Self {
        py.detach(|| Self(self.0.add(&other.0)))
    }

    fn __mul__(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.multiply(&other.0).map(Self))
            .map_err(symrs_error)
    }

    fn coproduct(&self, py: Python<'_>) -> Vec<(Word, Word)> {
        py.detach(|| self.0.coproduct().into_iter().collect())
    }

    fn to_milnor(&self, py: Python<'_>) -> PyMod2Milnor {
        py.detach(|| PyMod2Milnor(Mod2Milnor::from_adem(&self.0)))
    }

    fn _repr_latex_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            latex_sum(self.0.terms().map(|word| {
                latex_word(
                    word.iter()
                        .map(|power| format!(r"\mathrm{{Sq}}^{{{power}}}")),
                )
            }))
        })
    }
}

/// A mod-two Steenrod operation in the Milnor basis.
#[pyclass(name = "Mod2Milnor", module = "symrs.topology", frozen)]
struct PyMod2Milnor(Mod2Milnor);

#[pymethods]
impl PyMod2Milnor {
    /// Constructs the basis element dual to xi_1^r_1 xi_2^r_2 ... .
    #[new]
    fn new(py: Python<'_>, exponents: Word) -> PyResult<Self> {
        py.detach(|| Mod2Milnor::from_exponents(&exponents).map(Self))
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn zero() -> Self {
        Self(Mod2Milnor::zero())
    }

    #[staticmethod]
    fn one() -> Self {
        Self(Mod2Milnor::one())
    }

    #[staticmethod]
    fn basis(py: Python<'_>, degree: usize) -> Vec<Self> {
        py.detach(|| Mod2Milnor::basis(degree).into_iter().map(Self).collect())
    }

    #[getter]
    fn terms(&self, py: Python<'_>) -> Vec<Word> {
        py.detach(|| self.0.terms().map(<[_]>::to_vec).collect())
    }

    fn __eq__(&self, py: Python<'_>, other: &Self) -> bool {
        py.detach(|| self.0 == other.0)
    }

    fn __add__(&self, py: Python<'_>, other: &Self) -> Self {
        py.detach(|| Self(self.0.add(&other.0)))
    }

    fn __mul__(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.multiply(&other.0).map(Self))
            .map_err(symrs_error)
    }

    fn coproduct(&self, py: Python<'_>) -> Vec<(Word, Word)> {
        py.detach(|| self.0.coproduct().into_iter().collect())
    }

    fn to_adem(&self, py: Python<'_>) -> PyMod2Adem {
        py.detach(|| PyMod2Adem(self.0.to_adem()))
    }

    fn _repr_latex_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            latex_sum(self.0.terms().map(|powers| {
                if powers.is_empty() {
                    return "1".to_owned();
                }
                let powers = powers
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                format!(r"\mathrm{{Sq}}({powers})")
            }))
        })
    }
}

/// An odd-primary Steenrod operation in the admissible reduced-power and Bockstein basis.
#[pyclass(name = "OddAdem", module = "symrs.topology", frozen)]
struct PyOddAdem(OddAdem);

#[pymethods]
impl PyOddAdem {
    /// Reduces a product of reduced powers (integers) and Bocksteins (None).
    #[new]
    fn new(py: Python<'_>, prime: u64, word: OddWord) -> PyResult<Self> {
        py.detach(|| {
            let word = word
                .into_iter()
                .map(|part| part.map_or(OddOperation::Beta, OddOperation::P))
                .collect::<Vec<_>>();
            OddAdem::from_word(prime, &word).map(Self)
        })
        .map_err(symrs_error)
    }

    #[staticmethod]
    fn zero(py: Python<'_>, prime: u64) -> PyResult<Self> {
        py.detach(|| OddAdem::zero(prime).map(Self))
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn one(py: Python<'_>, prime: u64) -> PyResult<Self> {
        py.detach(|| OddAdem::one(prime).map(Self))
            .map_err(symrs_error)
    }

    #[getter]
    fn prime(&self) -> u64 {
        self.0.prime()
    }

    /// Canonical admissible words and their nonzero coefficients.
    #[getter]
    fn terms(&self, py: Python<'_>) -> Vec<(OddWord, u64)> {
        py.detach(|| {
            self.0
                .terms()
                .map(|(word, coeff)| (odd_word(word), coeff))
                .collect()
        })
    }

    fn __eq__(&self, py: Python<'_>, other: &Self) -> bool {
        py.detach(|| self.0 == other.0)
    }

    fn __add__(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.add(&other.0).map(Self))
            .map_err(symrs_error)
    }

    fn __mul__(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.multiply(&other.0).map(Self))
            .map_err(symrs_error)
    }

    fn coproduct(&self, py: Python<'_>) -> Vec<OddTensorTerm> {
        py.detach(|| {
            self.0
                .coproduct()
                .into_iter()
                .map(|((left, right), coeff)| (odd_word(&left), odd_word(&right), coeff))
                .collect()
        })
    }

    fn _repr_latex_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            latex_sum(self.0.terms().map(|(word, coeff)| {
                let monomial = latex_word(word.iter().map(|op| match op {
                    OddOperation::P(power) => format!(r"P^{{{power}}}"),
                    OddOperation::Beta => r"\beta".to_owned(),
                }));
                match (word.is_empty(), coeff) {
                    (true, _) => coeff.to_string(),
                    (false, 1) => monomial,
                    (false, _) => format!("{coeff} {monomial}"),
                }
            }))
        })
    }
}

/// A bounded minimal free resolution over the mod-two Steenrod algebra.
#[pyclass(name = "AdamsResolution", module = "symrs.topology", frozen)]
struct PyAdamsResolution(AdamsResolution);

#[pymethods]
impl PyAdamsResolution {
    /// Computes the resolution of the sphere (the degree-zero augmentation module).
    #[staticmethod]
    #[pyo3(signature = (*, max_s = None, max_t = None))]
    fn sphere(py: Python<'_>, max_s: Option<usize>, max_t: Option<i32>) -> Self {
        py.detach(|| Self(AdamsResolution::sphere(adams_limits(max_s, max_t))))
    }

    /// Resolves a graded module given its basis degrees and nonzero (square, source, target) entries.
    #[staticmethod]
    #[pyo3(signature = (degrees, actions, *, max_s = None, max_t = None))]
    fn from_square_actions(
        py: Python<'_>,
        degrees: Vec<i32>,
        actions: Vec<(usize, usize, usize)>,
        max_s: Option<usize>,
        max_t: Option<i32>,
    ) -> PyResult<Self> {
        py.detach(|| {
            let actions = actions
                .into_iter()
                .map(|(square, source, target)| SquareAction {
                    square,
                    source,
                    target,
                });
            let module = SteenrodModule::from_square_actions(degrees, actions)?;
            Ok(Self(AdamsResolution::compute(
                &module,
                adams_limits(max_s, max_t),
            )))
        })
        .map_err(|error: symrs_topology::TopologyError| symrs_error(error))
    }

    /// Dimension of Ext in filtration s and internal degree t (stem t-s).
    fn dimension(&self, s: usize, t: i32) -> PyResult<usize> {
        self.0
            .dimension(AdamsBidegree { s, t })
            .map_err(symrs_error)
    }

    /// Nonzero E2 dimensions keyed by (s, t), not (stem, s).
    fn ext_dimensions(&self, py: Python<'_>) -> ExtDimensions {
        py.detach(|| ext_dimensions(&self.0))
    }

    /// The ordered internal degrees of the free generators, or None outside the filtration bound.
    fn generator_degrees(&self, py: Python<'_>, s: usize) -> Option<Vec<i32>> {
        py.detach(|| self.0.generator_degrees(s).map(Iterator::collect))
    }

    fn augmentation_target(&self, generator: usize) -> Option<usize> {
        self.0.augmentation_target(generator)
    }

    /// Terms (target generator index, admissible Sq word) in the preceding stage.
    fn differential(
        &self,
        py: Python<'_>,
        s: usize,
        generator: usize,
    ) -> Option<Vec<(usize, Word)>> {
        py.detach(|| {
            self.0.differential(s, generator).map(|terms| {
                terms
                    .iter()
                    .map(|term| (term.generator, term.word.clone()))
                    .collect()
            })
        })
    }

    /// Composes (s, t, coordinates) in the dual generator basis. The left resolution must be the sphere.
    #[pyo3(signature = (left, right, *, target = None))]
    fn yoneda_product(
        &self,
        py: Python<'_>,
        left: Cochain,
        right: Cochain,
        target: Option<&Self>,
    ) -> PyResult<Cochain> {
        py.detach(|| {
            let (s, t, coords) = left;
            let left = self.0.ext_class(AdamsBidegree { s, t }, &coords)?;
            let (s, t, coords) = right;
            let right = target
                .unwrap_or(self)
                .0
                .ext_class(AdamsBidegree { s, t }, &coords)?;
            let product = left.yoneda_product(&right)?;
            let AdamsBidegree { s, t } = product.degree();
            Ok((s, t, product.coordinates().collect()))
        })
        .map_err(|error: symrs_topology::TopologyError| symrs_error(error))
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let rows = ext_dimensions(&self.0)
                .into_iter()
                .map(|((s, t), dimension)| {
                    vec![
                        s.to_string(),
                        t.to_string(),
                        (i128::from(t) - s as i128).to_string(),
                        dimension.to_string(),
                    ]
                })
                .collect::<Vec<_>>();
            html::details(
                "Adams E₂ page: nonzero Ext dimensions",
                &html::table(
                    &["Filtration s", "Internal degree t", "Stem t−s", "Dimension"],
                    &rows,
                ),
            )
        })
    }
}

/// Computes the sphere’s mod-two Adams E2 page as nonzero ranks keyed by (s, t).
#[pyfunction]
#[pyo3(signature = (*, max_s = None, max_t = None))]
fn adams_ext(py: Python<'_>, max_s: Option<usize>, max_t: Option<i32>) -> ExtDimensions {
    py.detach(|| ext_dimensions(&AdamsResolution::sphere(adams_limits(max_s, max_t))))
}

fn adams_limits(max_s: Option<usize>, max_t: Option<i32>) -> AdamsLimits {
    let mut limits = AdamsLimits::default();
    if let Some(s) = max_s {
        limits = limits.with_max_s(s);
    }
    if let Some(t) = max_t {
        limits = limits.with_max_t(t);
    }
    limits
}

fn ext_dimensions(resolution: &AdamsResolution) -> ExtDimensions {
    let mut dimensions = BTreeMap::new();
    for (s, degrees) in (0..).map_while(|s| resolution.generator_degrees(s).map(|ds| (s, ds))) {
        // Once a free stage is zero through the internal-degree bound, later stages are zero there.
        if degrees.len() == 0 {
            break;
        }
        for t in degrees {
            *dimensions.entry((s, t)).or_default() += 1;
        }
    }
    dimensions
}

fn odd_word(word: &[OddOperation]) -> OddWord {
    word.iter()
        .map(|part| match part {
            OddOperation::P(power) => Some(*power),
            OddOperation::Beta => None,
        })
        .collect()
}

fn latex_word(parts: impl Iterator<Item = String>) -> String {
    let word = parts.collect::<Vec<_>>().join(" ");
    if word.is_empty() {
        "1".to_owned()
    } else {
        word
    }
}

fn latex_sum(terms: impl Iterator<Item = String>) -> String {
    let sum = terms.collect::<Vec<_>>().join(" + ");
    if sum.is_empty() {
        "$0$".to_owned()
    } else {
        format!("${sum}$")
    }
}
