//! Exact finite discrete- and continuous-time Markov chains.

use pyo3::prelude::*;
use symrs_stats::markov::{
    ContinuousMarkovChain, DiscreteMarkovChain, MarkovChain as Chain, MeanTime,
};

use crate::coerce::{Rows, Scalar, Variable, guarded_matrix_rows, matrix, wrap_exprs};
use crate::core::PyExpr;
use crate::core::latex::{bmatrix, inline_math, latex};
use crate::display::{html, svg};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<MarkovChain>()?;
    module.add_class::<Ctmc>()?;
    Ok(())
}

type ChainClass = (Vec<usize>, bool, Option<usize>);
type Absorption = (Vec<usize>, Vec<usize>, Rows);
type ClassAbsorption = (Vec<usize>, Vec<Vec<usize>>, Rows);

macro_rules! bind_chain {
    ($name:ident, $native:ty, $title:literal $(, $steps:item)?) => {
        #[pyclass(frozen, module = "symrs.stats")]
        struct $name($native);

        #[pymethods]
        impl $name {
            #[new]
            fn new(py: Python<'_>, rows: Vec<Vec<Scalar>>) -> PyResult<Self> {
                let matrix = matrix(rows)?;
                py.detach(|| <$native>::new(matrix)).map(Self).map_err(symrs_error)
            }

            fn classes(&self) -> Vec<ChainClass> {
                self.0.structure().classes().iter().map(|class| {
                    (class.states().to_vec(), class.is_closed(), class.period())
                }).collect()
            }

            fn stationary_distribution(&self, py: Python<'_>) -> PyResult<Vec<PyExpr>> {
                py.detach(|| self.0.stationary_distribution()).map(wrap_exprs).map_err(symrs_error)
            }

            fn stationary_distributions(&self, py: Python<'_>) -> PyResult<Rows> {
                py.detach(|| self.0.stationary_distributions())
                    .map(|laws| laws.into_iter().map(wrap_exprs).collect()).map_err(symrs_error)
            }

            fn hitting_times(&self, py: Python<'_>, target: usize) -> PyResult<Vec<Option<PyExpr>>> {
                py.detach(|| self.0.expected_hitting_times(target)).map(|times| {
                    times.into_iter().map(|time| match time {
                        MeanTime::Finite(value) => Some(PyExpr::from_expr(value)),
                        MeanTime::Infinite => None,
                    }).collect()
                }).map_err(symrs_error)
            }

            fn absorption_probabilities(&self, py: Python<'_>) -> PyResult<Absorption> {
                let result = py.detach(|| self.0.absorption_probabilities()).map_err(symrs_error)?;
                Ok((result.transient_states, result.absorbing_states, guarded_matrix_rows(&result.probabilities)?))
            }

            /// Class-entry probabilities with transient state and closed-class column labels.
            fn closed_class_absorption_probabilities(&self, py: Python<'_>) -> PyResult<ClassAbsorption> {
                let result = py.detach(|| self.0.closed_class_absorption_probabilities()).map_err(symrs_error)?;
                Ok((result.transient_states, result.closed_classes, guarded_matrix_rows(&result.probabilities)?))
            }

            fn fundamental_matrix(&self, py: Python<'_>) -> PyResult<Rows> {
                let result = py.detach(|| self.0.fundamental_matrix()).map_err(symrs_error)?;
                guarded_matrix_rows(&result)
            }

            fn _repr_latex_(&self) -> String {
                let matrix = self.0.matrix();
                inline_math(&bmatrix((0..matrix.rows()).map(|i| {
                    (0..matrix.columns()).map(move |j| latex(&matrix.entry(i, j).expect("matrix indices are in bounds")))
                })))
            }

            fn _repr_html_(&self) -> String {
                let structure = self.0.structure();
                html::card($title, "Finite state space", &[
                    ("States", self.0.matrix().rows().to_string()),
                    ("Communicating classes", structure.classes().len().to_string()),
                    ("Irreducible", structure.is_irreducible().to_string()),
                ])
            }

            fn _repr_svg_(&self) -> Option<String> {
                chain_svg(&self.0, $title)
            }

            $($steps)?
        }
    };
}

bind_chain!(
    MarkovChain,
    DiscreteMarkovChain,
    "Discrete Markov chain",
    fn transition_matrix(&self, py: Python<'_>, steps: u64) -> PyResult<Rows> {
        let power = py
            .detach(|| self.0.matrix().pow(steps))
            .map_err(symrs_error)?;
        guarded_matrix_rows(&power)
    }
);
bind_chain!(
    Ctmc,
    ContinuousMarkovChain,
    "Continuous-time Markov chain",
    fn transition_matrix(&self, py: Python<'_>, time: Variable) -> PyResult<Rows> {
        let exponential = py
            .detach(|| self.0.matrix().matrix_exp(Some(&time.0)))
            .map_err(symrs_error)?;
        guarded_matrix_rows(&exponential)
    }
);

fn chain_svg<const CONTINUOUS: bool>(chain: &Chain<CONTINUOUS>, title: &str) -> Option<String> {
    let matrix = chain.matrix();
    let n = matrix.rows();
    if n > 16 {
        return None;
    }
    let nodes = (0..n).map(|i| i.to_string()).collect::<Vec<_>>();
    let mut edges = Vec::new();
    for i in 0..n {
        for j in 0..n {
            if CONTINUOUS && i == j {
                continue;
            }
            let entry = matrix.entry(i, j).expect("matrix indices are in bounds");
            if !entry.as_rational().is_some_and(num_traits::Zero::is_zero) {
                edges.push((i, j, entry.to_string(), svg::Arrow::Directed));
            }
        }
    }
    Some(svg::directed_graph_svg(title, &nodes, &edges, &[]))
}
