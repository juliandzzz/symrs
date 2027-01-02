//! Context-free grammars, pushdown automata, and exact derivation counts.

use std::collections::BTreeMap;

use num_bigint::BigUint;
use pyo3::prelude::*;
use symrs_logic::automata::cfg;

use crate::core::latex::{escape_latex_text, inline_math};
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<GrammarSymbol>()?;
    module.add_class::<ContextFreeGrammar>()?;
    module.add_class::<PushdownAutomaton>()?;
    module.add_class::<GeneratingFunctionSystem>()?;
    Ok(())
}

type Production<'py> = (String, Vec<PyRef<'py, GrammarSymbol>>);
type Monomial = (usize, Vec<String>, BigUint);

#[pyclass(frozen, module = "symrs.logic.cfg")]
struct GrammarSymbol(cfg::Symbol);

#[pymethods]
impl GrammarSymbol {
    #[staticmethod]
    fn terminal(name: String) -> Self {
        Self(cfg::Symbol::Terminal(name))
    }
    #[staticmethod]
    fn nonterminal(name: String) -> Self {
        Self(cfg::Symbol::NonTerminal(name))
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&symbol_latex(&self.0))
    }
}

#[pyclass(frozen, module = "symrs.logic.cfg")]
struct ContextFreeGrammar(cfg::ContextFreeGrammar);

#[pymethods]
impl ContextFreeGrammar {
    #[new]
    fn new(start: String, productions: Vec<Production<'_>>) -> Self {
        let productions = productions
            .into_iter()
            .map(|(lhs, rhs)| (lhs, rhs.iter().map(|s| s.0.clone()).collect()));
        Self(cfg::ContextFreeGrammar::new(start, productions))
    }
    #[getter]
    fn start(&self) -> &str {
        self.0.start()
    }
    fn is_cnf(&self) -> bool {
        self.0.is_cnf()
    }
    fn to_cnf(&self, py: Python<'_>) -> Self {
        Self(py.detach(|| self.0.to_cnf()))
    }
    fn cyk_accepts(&self, py: Python<'_>, tokens: Vec<String>) -> bool {
        py.detach(|| self.0.cyk_accepts(&tokens))
    }
    fn cyk_parse_count(&self, py: Python<'_>, tokens: Vec<String>) -> PyResult<BigUint> {
        py.detach(|| self.0.cyk_parse_count(&tokens))
            .map_err(symrs_error)
    }
    fn generating_function(&self, py: Python<'_>) -> GeneratingFunctionSystem {
        GeneratingFunctionSystem(py.detach(|| self.0.chomsky_schutzenberger_equations()))
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Context-free grammar",
            "Productions over terminal and nonterminal symbols",
            &[
                ("Start", self.0.start().to_owned()),
                ("Productions", self.0.productions().count().to_string()),
            ],
        )
    }
}

#[pyclass(frozen, module = "symrs.logic.cfg")]
struct PushdownAutomaton(cfg::PushdownAutomaton);

#[pymethods]
impl PushdownAutomaton {
    #[staticmethod]
    fn from_cfg(py: Python<'_>, grammar: &ContextFreeGrammar) -> Self {
        Self(py.detach(|| cfg::PushdownAutomaton::from_cfg(&grammar.0)))
    }
    #[pyo3(signature = (tokens, *, max_stack_depth=128, max_configurations=100_000))]
    fn accepts(
        &self,
        py: Python<'_>,
        tokens: Vec<String>,
        max_stack_depth: usize,
        max_configurations: usize,
    ) -> PyResult<bool> {
        py.detach(|| {
            self.0.accepts(
                &tokens,
                cfg::PdaLimits::default()
                    .with_max_stack_depth(max_stack_depth)
                    .with_max_configurations(max_configurations),
            )
        })
        .map_err(symrs_error)
    }
    fn to_cfg(&self, py: Python<'_>, max_productions: usize) -> PyResult<ContextFreeGrammar> {
        py.detach(|| self.0.to_cfg(max_productions))
            .map(ContextFreeGrammar)
            .map_err(symrs_error)
    }
    fn is_deterministic(&self) -> bool {
        self.0.is_deterministic()
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Pushdown automaton",
            "Finite control with an unbounded stack",
            &[("Deterministic", self.0.is_deterministic().to_string())],
        )
    }
}

#[pyclass(frozen, module = "symrs.logic.cfg")]
struct GeneratingFunctionSystem(cfg::GeneratingFunctionSystem);

#[pymethods]
impl GeneratingFunctionSystem {
    #[getter]
    fn equations(&self) -> BTreeMap<String, Vec<Monomial>> {
        self.0
            .equations()
            .iter()
            .map(|(lhs, terms)| {
                (
                    lhs.clone(),
                    terms
                        .iter()
                        .map(|(m, c)| (m.z_power, m.factors.clone(), c.clone()))
                        .collect(),
                )
            })
            .collect()
    }
    fn coefficients(&self, py: Python<'_>, degree: usize) -> PyResult<Vec<BigUint>> {
        py.detach(|| self.0.coefficients(degree))
            .map_err(symrs_error)
    }
    fn _repr_latex_(&self) -> String {
        let equations = self
            .0
            .equations()
            .iter()
            .map(|(name, terms)| {
                let rhs = terms
                    .iter()
                    .map(|(monomial, coefficient)| {
                        let mut factors = vec![
                            coefficient.to_string(),
                            format!("z^{{{}}}", monomial.z_power),
                        ];
                        factors.extend(monomial.factors.iter().map(|name| escape_latex_text(name)));
                        factors.join(r"\,")
                    })
                    .collect::<Vec<_>>()
                    .join(" + ");
                let rhs = if rhs.is_empty() { "0" } else { &rhs };
                format!("{} &= {rhs}", escape_latex_text(name))
            })
            .collect::<Vec<_>>()
            .join(r"\\");
        inline_math(&format!(r"\begin{{aligned}}{equations}\end{{aligned}}"))
    }
}

fn symbol_latex(symbol: &cfg::Symbol) -> String {
    match symbol {
        cfg::Symbol::Terminal(name) => format!(r"\mathtt{{{}}}", escape_latex_text(name)),
        cfg::Symbol::NonTerminal(name) => {
            format!(r"\langle \mathrm{{{}}} \rangle", escape_latex_text(name))
        }
    }
}
