//! Python bindings for derivative regular expressions and exact rational weighted automata.

use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::Zero;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyListMethods, PyMapping, PyMappingMethods};
use symrs_logic::automata::regex::RegexOperands;
use symrs_logic::automata::{Dfa, Regex, RegexKind};
use symrs_logic::{LogicError, LogicLimits, WeightedAutomaton};

use super::{PyLogicLimits, limits as resolve_limits, logic_error};
use crate::algebra::matrix::PyMatrix;
use crate::coerce::{expr_rational, fraction, guarded_matrix_rows, rational};
use crate::core::PyExpr;
use crate::core::latex::{escape_latex_text, inline_math};
use crate::display::svg::{Arrow, directed_graph_svg};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyRegex>()?;
    module.add_class::<PyDfa>()?;
    module.add_class::<PyWeightedAutomaton>()
}

/// An exact regular expression over Unicode scalar values.
///
/// Expressions are normalized when they are built: Boolean operands are
/// unordered and deduplicated, and the empty union, intersection, and
/// concatenation reduce to the empty language, the universal language, and
/// epsilon respectively.
#[pyclass(frozen, name = "Regex", module = "symrs.logic.automata")]
#[derive(Clone)]
struct PyRegex(Regex);

#[pymethods]
impl PyRegex {
    /// The empty language, which accepts no words.
    #[staticmethod]
    fn empty() -> Self {
        Self(Regex::empty())
    }

    /// The language consisting of the empty word alone.
    #[staticmethod]
    fn epsilon() -> Self {
        Self(Regex::epsilon())
    }

    /// The language consisting of the single one-character word `character`.
    #[staticmethod]
    fn literal(character: char) -> Self {
        Self(Regex::literal(character))
    }

    /// The language of all finite words, including the empty word.
    #[staticmethod]
    fn universal() -> Self {
        Self(Regex::universal())
    }

    /// Concatenates the expressions in order; no operands yields epsilon.
    #[staticmethod]
    #[pyo3(signature = (parts, *, limits=None))]
    fn concat(
        py: Python<'_>,
        parts: Vec<PyRef<'_, PyRegex>>,
        limits: Option<&PyLogicLimits>,
    ) -> PyResult<Self> {
        combine(py, Regex::concat, &parts, limits)
    }

    /// Unions the languages; no operands yields the empty language.
    #[staticmethod]
    #[pyo3(signature = (parts, *, limits=None))]
    fn union(
        py: Python<'_>,
        parts: Vec<PyRef<'_, PyRegex>>,
        limits: Option<&PyLogicLimits>,
    ) -> PyResult<Self> {
        combine(py, Regex::union, &parts, limits)
    }

    /// Intersects the languages; no operands yields the universal language.
    #[staticmethod]
    #[pyo3(signature = (parts, *, limits=None))]
    fn intersection(
        py: Python<'_>,
        parts: Vec<PyRef<'_, PyRegex>>,
        limits: Option<&PyLogicLimits>,
    ) -> PyResult<Self> {
        combine(py, Regex::intersection, &parts, limits)
    }

    /// Repeats this language zero or more times (Kleene star).
    #[pyo3(signature = (*, limits=None))]
    fn star(&self, py: Python<'_>, limits: Option<&PyLogicLimits>) -> PyResult<Self> {
        let limits = resolve_limits(limits);
        py.detach(|| self.0.star(&limits))
            .map(Self)
            .map_err(logic_error)
    }

    /// Complements this language with respect to all finite words.
    #[pyo3(signature = (*, limits=None))]
    fn complement(&self, py: Python<'_>, limits: Option<&PyLogicLimits>) -> PyResult<Self> {
        let limits = resolve_limits(limits);
        py.detach(|| self.0.complement(&limits))
            .map(Self)
            .map_err(logic_error)
    }

    /// Tests whether the language contains the empty word.
    #[getter]
    fn nullable(&self) -> bool {
        self.0.nullable()
    }

    /// The normalized top-level form.
    ///
    /// One of `empty`, `epsilon`, `char`, `concat`, `union`, `intersection`,
    /// `star`, `complement`, or `universal`.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.0.kind() {
            RegexKind::Empty => "empty",
            RegexKind::Epsilon => "epsilon",
            RegexKind::Char(_) => "char",
            RegexKind::Concat(_) => "concat",
            RegexKind::Union(_) => "union",
            RegexKind::Star(_) => "star",
            RegexKind::Inter(_) => "intersection",
            RegexKind::Complement(_) => "complement",
            RegexKind::Universal => "universal",
        }
    }

    /// Returns the left quotient by `character`: the words that continue it.
    ///
    /// The result accepts `w` exactly when `character + w` matches this
    /// expression.
    #[pyo3(signature = (character, *, limits=None))]
    fn derivative(
        &self,
        py: Python<'_>,
        character: char,
        limits: Option<&PyLogicLimits>,
    ) -> PyResult<Self> {
        let limits = resolve_limits(limits);
        py.detach(|| self.0.derivative(character, &limits))
            .map(Self)
            .map_err(logic_error)
    }

    /// Tests whole-word acceptance without Unicode normalization.
    #[pyo3(signature = (word, *, limits=None))]
    fn is_match(
        &self,
        py: Python<'_>,
        word: String,
        limits: Option<&PyLogicLimits>,
    ) -> PyResult<bool> {
        let limits = resolve_limits(limits);
        py.detach(|| self.0.is_match(&word, &limits))
            .map_err(logic_error)
    }

    /// Builds the reachable derivative DFA over all Unicode scalar values.
    #[pyo3(signature = (*, limits=None))]
    fn to_dfa(&self, py: Python<'_>, limits: Option<&PyLogicLimits>) -> PyResult<PyDfa> {
        let limits = resolve_limits(limits);
        py.detach(|| self.0.to_dfa(&limits))
            .map(PyDfa)
            .map_err(logic_error)
    }

    /// Builds the reachable derivative DFA restricted to `alphabet`.
    ///
    /// Duplicate characters are ignored and the remaining characters are
    /// ordered as Unicode scalar values. Words containing any other character
    /// are rejected.
    #[pyo3(signature = (alphabet, *, limits=None))]
    fn to_dfa_on(
        &self,
        py: Python<'_>,
        alphabet: String,
        limits: Option<&PyLogicLimits>,
    ) -> PyResult<PyDfa> {
        let alphabet: Vec<char> = alphabet.chars().collect();
        let limits = resolve_limits(limits);
        py.detach(|| self.0.to_dfa_on(&alphabet, &limits))
            .map(PyDfa)
            .map_err(logic_error)
    }

    /// Returns a shortest word matched by exactly one of the two expressions,
    /// breaking ties by ascending symbol order, or None if they are equal.
    #[pyo3(signature = (other, *, limits=None))]
    fn counterexample(
        &self,
        py: Python<'_>,
        other: &PyRegex,
        limits: Option<&PyLogicLimits>,
    ) -> PyResult<Option<String>> {
        let limits = resolve_limits(limits);
        py.detach(|| self.0.counterexample(&other.0, &limits))
            .map_err(logic_error)
    }

    /// Returns a shortest distinguishing word over `alphabet`, or None.
    #[pyo3(signature = (other, alphabet, *, limits=None))]
    fn counterexample_on(
        &self,
        py: Python<'_>,
        other: &PyRegex,
        alphabet: String,
        limits: Option<&PyLogicLimits>,
    ) -> PyResult<Option<String>> {
        let alphabet: Vec<char> = alphabet.chars().collect();
        let limits = resolve_limits(limits);
        py.detach(|| self.0.counterexample_on(&other.0, &alphabet, &limits))
            .map_err(logic_error)
    }

    fn __repr__(&self) -> String {
        format!("Regex(kind='{}')", self.kind())
    }

    fn _repr_latex_(&self) -> PyResult<String> {
        let limits = LogicLimits::default();
        let mut remaining = limits.max_nodes;
        let rendered =
            regex_latex(self.0.kind(), &mut remaining, limits.max_depth).map_err(logic_error)?;
        Ok(inline_math(&rendered))
    }
}

/// A reachable derivative DFA, not necessarily minimal.
///
/// The alphabet lists representative characters. A full DFA may combine every
/// unmentioned character into one column whose representative is returned by
/// `other_char_representative`; a restricted DFA lists every allowed character
/// and never has an other character.
#[pyclass(frozen, name = "Dfa", module = "symrs.logic.automata")]
#[derive(Clone)]
struct PyDfa(Dfa);

#[pymethods]
impl PyDfa {
    /// Number of reachable states.
    #[getter]
    fn state_count(&self) -> usize {
        self.0.state_count()
    }

    /// State from which reading begins.
    #[getter]
    fn start_state(&self) -> usize {
        self.0.start_state()
    }

    /// Representative characters of the transition columns, in ascending order.
    #[getter]
    fn alphabet_representatives(&self) -> Vec<char> {
        self.0.alphabet_representatives().to_vec()
    }

    /// Representative of the class containing all otherwise unmentioned
    /// characters, or None for a restricted DFA.
    #[getter]
    fn other_char_representative(&self) -> Option<char> {
        self.0.other_char_representative()
    }

    /// Whether `state` accepts, or None for an invalid state index.
    fn is_accepting(&self, state: usize) -> Option<bool> {
        self.0.is_accepting(state)
    }

    /// Follows the transition on `character`.
    ///
    /// Returns None for an invalid state index or for a character outside a
    /// restricted DFA's alphabet.
    fn transition(&self, state: usize, character: char) -> Option<usize> {
        self.0.transition(state, character)
    }

    /// Tests whole-word acceptance.
    #[pyo3(signature = (word, *, limits=None))]
    fn is_match(
        &self,
        py: Python<'_>,
        word: String,
        limits: Option<&PyLogicLimits>,
    ) -> PyResult<bool> {
        let limits = resolve_limits(limits);
        py.detach(|| self.0.is_match(&word, &limits))
            .map_err(logic_error)
    }

    fn __repr__(&self) -> String {
        format!(
            "Dfa(state_count={}, start_state={})",
            self.state_count(),
            self.start_state()
        )
    }

    fn _repr_svg_(&self) -> String {
        dfa_svg(&self.0)
    }
}

/// An exact linear representation of a word series over the rationals.
///
/// In dimension `n`, the weight of `a1...ak` is
/// `initial @ M[a1] @ ... @ M[ak] @ final_weights`, where the empty product is
/// the identity. Symbols with no matrix act as zero, so automata over different
/// alphabets can still be equivalent. Dimension zero is the zero series.
#[pyclass(frozen, name = "WeightedAutomaton", module = "symrs.logic.automata")]
#[derive(Clone)]
struct PyWeightedAutomaton(WeightedAutomaton);

#[pymethods]
impl PyWeightedAutomaton {
    /// Builds a representation from its initial row, symbol matrices, and final
    /// column.
    ///
    /// Parameters
    /// ----------
    /// initial : sequence of ExactScalar
    ///     Initial row vector, where ExactScalar is
    ///     `Expr | int | Fraction | str` with an exact rational value.
    /// transitions : Mapping[str, Matrix | sequence[sequence[ExactScalar]]]
    ///     Square matrices keyed by single-character strings. A value may be
    ///     a `symrs.Matrix` or nested exact rows. Matrix values must be
    ///     n x n, where n is the dimension of `initial`, and free of domain
    ///     conditions.
    /// final_weights : sequence of ExactScalar
    ///     Final column vector.
    /// limits : LogicLimits, optional
    ///     Resource budget for validation.
    #[new]
    #[pyo3(signature = (initial, transitions, final_weights, *, limits=None))]
    fn new(
        py: Python<'_>,
        initial: Vec<Bound<'_, PyAny>>,
        transitions: &Bound<'_, PyMapping>,
        final_weights: Vec<Bound<'_, PyAny>>,
        limits: Option<&PyLogicLimits>,
    ) -> PyResult<Self> {
        let initial = rationals(&initial)?;
        let final_weights = rationals(&final_weights)?;
        let dimension = initial.len();
        let transitions = transitions
            .items()?
            .iter()
            .map(|item| {
                let (symbol, matrix) = item.extract::<(String, Bound<'_, PyAny>)>()?;
                let symbol = single_char(&symbol)?;
                Ok((symbol, exact_matrix(&matrix, symbol, dimension)?))
            })
            .collect::<PyResult<BTreeMap<_, _>>>()?;
        let limits = resolve_limits(limits);
        py.detach(|| WeightedAutomaton::new(initial, transitions, final_weights, &limits))
            .map(Self)
            .map_err(logic_error)
    }

    /// The dimension of this representation, not necessarily minimal.
    #[getter]
    fn dimension(&self) -> usize {
        self.0.dimension()
    }

    /// The explicitly represented alphabet, in ascending symbol order.
    #[getter]
    fn alphabet(&self) -> Vec<char> {
        self.0.alphabet().collect()
    }

    /// The initial row vector.
    #[getter]
    fn initial(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.initial())
    }

    /// The final column vector.
    #[getter]
    fn final_weights(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.final_weights())
    }

    /// The matrix for `symbol` given by rows, or None for an absent symbol.
    fn transition(&self, py: Python<'_>, symbol: char) -> PyResult<Option<Vec<Vec<Py<PyAny>>>>> {
        self.0
            .transition(symbol)
            .map(|matrix| fraction_rows(py, matrix))
            .transpose()
    }

    /// Evaluates a word exactly, including the empty word.
    #[pyo3(signature = (word, *, limits=None))]
    fn word_weight(
        &self,
        py: Python<'_>,
        word: String,
        limits: Option<&PyLogicLimits>,
    ) -> PyResult<Py<PyAny>> {
        let word: Vec<char> = word.chars().collect();
        let limits = resolve_limits(limits);
        let weight = py
            .detach(|| self.0.word_weight(&word, &limits))
            .map_err(logic_error)?;
        fraction(py, &weight)
    }

    /// Decides equality of the two rational word series.
    #[pyo3(signature = (other, *, limits=None))]
    fn equivalent(
        &self,
        py: Python<'_>,
        other: &PyWeightedAutomaton,
        limits: Option<&PyLogicLimits>,
    ) -> PyResult<bool> {
        let limits = resolve_limits(limits);
        py.detach(|| self.0.equivalent(&other.0, &limits))
            .map_err(logic_error)
    }

    /// Returns a shortest word of unequal weight, breaking ties by ascending
    /// symbol order, or None if the series agree on every word.
    #[pyo3(signature = (other, *, limits=None))]
    fn distinguishing_word(
        &self,
        py: Python<'_>,
        other: &PyWeightedAutomaton,
        limits: Option<&PyLogicLimits>,
    ) -> PyResult<Option<String>> {
        let limits = resolve_limits(limits);
        py.detach(|| self.0.distinguishing_word(&other.0, &limits))
            .map(|word| word.map(|symbols| symbols.into_iter().collect()))
            .map_err(logic_error)
    }

    /// Constructs an equivalent representation of dimension equal to the
    /// Hankel rank.
    #[pyo3(signature = (*, limits=None))]
    fn minimize(&self, py: Python<'_>, limits: Option<&PyLogicLimits>) -> PyResult<Self> {
        let limits = resolve_limits(limits);
        py.detach(|| self.0.minimize(&limits))
            .map(Self)
            .map_err(logic_error)
    }

    fn __repr__(&self) -> String {
        format!(
            "WeightedAutomaton(dimension={}, alphabet={:?})",
            self.dimension(),
            self.alphabet()
        )
    }

    fn _repr_svg_(&self) -> String {
        weighted_automaton_svg(&self.0)
    }
}

fn combine(
    py: Python<'_>,
    operation: fn(&[Regex], &LogicLimits) -> Result<Regex, LogicError>,
    parts: &[PyRef<'_, PyRegex>],
    limits: Option<&PyLogicLimits>,
) -> PyResult<PyRegex> {
    let parts: Vec<Regex> = parts.iter().map(|part| part.0.clone()).collect();
    let limits = resolve_limits(limits);
    py.detach(|| operation(&parts, &limits))
        .map(PyRegex)
        .map_err(logic_error)
}

fn single_char(value: &str) -> PyResult<char> {
    let mut characters = value.chars();
    match (characters.next(), characters.next()) {
        (Some(character), None) => Ok(character),
        _ => Err(PyValueError::new_err(format!(
            "automaton symbol must be a single character, got {value:?}"
        ))),
    }
}

fn rationals(values: &[Bound<'_, PyAny>]) -> PyResult<Vec<BigRational>> {
    values.iter().map(rational).collect()
}

fn rational_rows(rows: &[Vec<Bound<'_, PyAny>>]) -> PyResult<Vec<Vec<BigRational>>> {
    rows.iter().map(|row| rationals(row)).collect()
}

fn exact_matrix(
    value: &Bound<'_, PyAny>,
    symbol: char,
    dimension: usize,
) -> PyResult<Vec<Vec<BigRational>>> {
    if value.is_instance_of::<PyMatrix>() {
        let matrix = value.extract::<PyRef<'_, PyMatrix>>()?;
        let matrix = matrix.symbolic();
        let (rows, columns) = matrix.shape();
        if rows != dimension || columns != dimension {
            return Err(PyValueError::new_err(format!(
                "matrix for {symbol:?} has shape {rows}x{columns}, expected {dimension}x{dimension}"
            )));
        }
        if !matrix.domain_conditions().is_empty() {
            return Err(PyTypeError::new_err(format!(
                "matrix for {symbol:?} carries domain conditions; expected an unconditional exact rational matrix"
            )));
        }
        let guarded = guarded_matrix_rows(matrix)?;
        return unconditional_rows(&guarded);
    }
    let rows = value.extract::<Vec<Vec<Bound<'_, PyAny>>>>()?;
    rational_rows(&rows)
}

fn unconditional_rows(rows: &[Vec<PyExpr>]) -> PyResult<Vec<Vec<BigRational>>> {
    rows.iter()
        .map(|row| {
            row.iter()
                .map(|entry| {
                    if !entry.inner.domain_conditions().is_empty() {
                        return Err(PyTypeError::new_err(
                            "matrix entry carries domain conditions; expected an unconditional exact rational",
                        ));
                    }
                    expr_rational(&entry.inner)
                        .map_err(|error| PyTypeError::new_err(error.to_string()))
                })
                .collect()
        })
        .collect()
}

fn fractions(py: Python<'_>, values: &[BigRational]) -> PyResult<Vec<Py<PyAny>>> {
    values.iter().map(|value| fraction(py, value)).collect()
}

fn fraction_rows(py: Python<'_>, rows: &[Vec<BigRational>]) -> PyResult<Vec<Vec<Py<PyAny>>>> {
    rows.iter().map(|row| fractions(py, row)).collect()
}

fn regex_latex(
    kind: RegexKind<'_>,
    remaining: &mut usize,
    depth: usize,
) -> Result<String, LogicError> {
    const DISPLAY_LIMIT: LogicError = LogicError::LimitExceeded("regular expression display");
    let depth = depth.checked_sub(1).ok_or(DISPLAY_LIMIT)?;
    // A normalized regex shares subexpressions, so unfolding can exceed the stored DAG size.
    *remaining = remaining.checked_sub(1).ok_or(DISPLAY_LIMIT)?;
    Ok(match kind {
        RegexKind::Empty => r"\varnothing".into(),
        RegexKind::Epsilon => r"\varepsilon".into(),
        RegexKind::Universal => r"\Sigma^{*}".into(),
        RegexKind::Char(ch) => format!(r"\text{{{}}}", escape_latex_text(&character_label(ch))),
        RegexKind::Concat(operands) => regex_join(operands, remaining, depth, r"\;")?,
        RegexKind::Union(operands) => regex_join(operands, remaining, depth, r" \cup ")?,
        RegexKind::Inter(operands) => regex_join(operands, remaining, depth, r" \cap ")?,
        RegexKind::Star(body) => format!(
            r"\left({}\right)^{{*}}",
            regex_latex(body.kind(), remaining, depth)?
        ),
        RegexKind::Complement(body) => format!(
            r"\overline{{{}}}",
            regex_latex(body.kind(), remaining, depth)?
        ),
    })
}

fn regex_join(
    operands: RegexOperands<'_>,
    remaining: &mut usize,
    depth: usize,
    separator: &str,
) -> Result<String, LogicError> {
    let parts = operands
        .map(|part| regex_latex(part.kind(), remaining, depth))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(format!(r"\left({}\right)", parts.join(separator)))
}

fn dfa_svg(dfa: &Dfa) -> String {
    let states = 0..dfa.state_count();
    let nodes = states
        .clone()
        .map(|state| {
            if state == dfa.start_state() {
                format!("q{state} (start)")
            } else {
                format!("q{state}")
            }
        })
        .collect::<Vec<_>>();
    let accepting = states
        .clone()
        .filter(|&state| dfa.is_accepting(state) == Some(true))
        .collect::<Vec<_>>();
    let other = dfa.other_char_representative();
    let alphabet = dfa
        .alphabet_representatives()
        .iter()
        .map(|&ch| {
            let label = if Some(ch) == other {
                "other".into()
            } else {
                character_label(ch)
            };
            (ch, label)
        })
        .collect::<Vec<_>>();
    let mut edges = Vec::new();
    for from in states {
        let mut successors = BTreeMap::<_, Vec<_>>::new();
        for (ch, label) in &alphabet {
            let to = dfa
                .transition(from, *ch)
                .expect("state and alphabet representative are valid");
            successors.entry(to).or_default().push(label.as_str());
        }
        edges.extend(
            successors
                .into_iter()
                .map(|(to, labels)| (from, to, labels.join(", "), Arrow::Directed)),
        );
    }
    directed_graph_svg("DFA", &nodes, &edges, &accepting)
}

fn weighted_automaton_svg(automaton: &WeightedAutomaton) -> String {
    let dimension = automaton.dimension();
    let initial = dimension;
    let final_node = dimension + 1;
    let mut nodes = (0..dimension)
        .map(|state| format!("q{state}"))
        .collect::<Vec<_>>();
    nodes.extend(["initial".into(), "final".into()]);
    let mut edges = Vec::new();
    for (state, (start_weight, end_weight)) in automaton
        .initial()
        .iter()
        .zip(automaton.final_weights())
        .enumerate()
    {
        if !start_weight.is_zero() {
            edges.push((initial, state, start_weight.to_string(), Arrow::Directed));
        }
        if !end_weight.is_zero() {
            edges.push((state, final_node, end_weight.to_string(), Arrow::Directed));
        }
    }
    for ch in automaton.alphabet() {
        let label = character_label(ch);
        let matrix = automaton
            .transition(ch)
            .expect("alphabet symbol has a transition matrix");
        for (from, row) in matrix.iter().enumerate() {
            for (to, weight) in row.iter().enumerate() {
                if !weight.is_zero() {
                    edges.push((from, to, format!("{label}: {weight}"), Arrow::Directed));
                }
            }
        }
    }
    directed_graph_svg("Weighted automaton", &nodes, &edges, &[])
}

fn character_label(ch: char) -> String {
    if ch.is_control() || ch.is_whitespace() {
        format!("U+{:04X}", u32::from(ch))
    } else {
        ch.to_string()
    }
}
