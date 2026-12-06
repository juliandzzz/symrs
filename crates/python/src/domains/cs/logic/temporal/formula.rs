//! Typed CTL, LTL, and modal fixed-point syntax.

use pyo3::prelude::*;
use symrs_logic::temporal;

use crate::core::latex::{escape_latex_text, inline_math};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<CtlFormula>()?;
    module.add_class::<LtlFormula>()?;
    module.add_class::<MuFormula>()?;
    Ok(())
}

#[pyclass(frozen, module = "symrs.logic.temporal")]
pub(super) struct CtlFormula(pub(super) temporal::CtlFormula);

#[pymethods]
impl CtlFormula {
    #[staticmethod]
    fn atom(name: String) -> Self {
        Self(temporal::CtlFormula::Atom(name))
    }
    #[staticmethod]
    fn negate(child: &Self) -> Self {
        Self(temporal::CtlFormula::Not(Box::new(child.0.clone())))
    }
    #[staticmethod]
    fn conjunction(left: &Self, right: &Self) -> Self {
        Self(temporal::CtlFormula::And(
            Box::new(left.0.clone()),
            Box::new(right.0.clone()),
        ))
    }
    #[staticmethod]
    fn disjunction(left: &Self, right: &Self) -> Self {
        Self(temporal::CtlFormula::Or(
            Box::new(left.0.clone()),
            Box::new(right.0.clone()),
        ))
    }
    #[staticmethod]
    fn ex(child: &Self) -> Self {
        Self(temporal::CtlFormula::EX(Box::new(child.0.clone())))
    }
    #[staticmethod]
    fn ax(child: &Self) -> Self {
        Self(temporal::CtlFormula::AX(Box::new(child.0.clone())))
    }
    #[staticmethod]
    fn ef(child: &Self) -> Self {
        Self(temporal::CtlFormula::EF(Box::new(child.0.clone())))
    }
    #[staticmethod]
    fn af(child: &Self) -> Self {
        Self(temporal::CtlFormula::AF(Box::new(child.0.clone())))
    }
    #[staticmethod]
    fn eg(child: &Self) -> Self {
        Self(temporal::CtlFormula::EG(Box::new(child.0.clone())))
    }
    #[staticmethod]
    fn ag(child: &Self) -> Self {
        Self(temporal::CtlFormula::AG(Box::new(child.0.clone())))
    }
    #[staticmethod]
    fn eu(left: &Self, right: &Self) -> Self {
        Self(temporal::CtlFormula::EU(
            Box::new(left.0.clone()),
            Box::new(right.0.clone()),
        ))
    }
    #[staticmethod]
    fn au(left: &Self, right: &Self) -> Self {
        Self(temporal::CtlFormula::AU(
            Box::new(left.0.clone()),
            Box::new(right.0.clone()),
        ))
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&ctl_latex(&self.0))
    }
}

#[pyclass(frozen, module = "symrs.logic.temporal")]
pub(super) struct LtlFormula(pub(super) temporal::LtlFormula);

#[pymethods]
impl LtlFormula {
    #[staticmethod]
    fn atom(name: String) -> Self {
        Self(temporal::LtlFormula::Atom(name))
    }
    #[staticmethod]
    fn negate(child: &Self) -> Self {
        Self(temporal::LtlFormula::Not(Box::new(child.0.clone())))
    }
    #[staticmethod]
    fn conjunction(left: &Self, right: &Self) -> Self {
        Self(temporal::LtlFormula::And(
            Box::new(left.0.clone()),
            Box::new(right.0.clone()),
        ))
    }
    #[staticmethod]
    fn disjunction(left: &Self, right: &Self) -> Self {
        Self(temporal::LtlFormula::Or(
            Box::new(left.0.clone()),
            Box::new(right.0.clone()),
        ))
    }
    #[staticmethod]
    fn next(child: &Self) -> Self {
        Self(temporal::LtlFormula::Next(Box::new(child.0.clone())))
    }
    #[staticmethod]
    fn until(left: &Self, right: &Self) -> Self {
        Self(temporal::LtlFormula::Until(
            Box::new(left.0.clone()),
            Box::new(right.0.clone()),
        ))
    }
    #[staticmethod]
    fn release(left: &Self, right: &Self) -> Self {
        Self(temporal::LtlFormula::Release(
            Box::new(left.0.clone()),
            Box::new(right.0.clone()),
        ))
    }
    #[staticmethod]
    fn eventually(child: &Self) -> Self {
        Self(temporal::LtlFormula::Eventually(Box::new(child.0.clone())))
    }
    #[staticmethod]
    fn globally(child: &Self) -> Self {
        Self(temporal::LtlFormula::Globally(Box::new(child.0.clone())))
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&ltl_latex(&self.0))
    }
}

#[pyclass(frozen, module = "symrs.logic.temporal")]
pub(super) struct MuFormula(pub(super) temporal::MuFormula);

#[pymethods]
impl MuFormula {
    #[staticmethod]
    fn atom(name: String) -> Self {
        Self(temporal::MuFormula::Atom(name))
    }
    #[staticmethod]
    fn variable(name: String) -> Self {
        Self(temporal::MuFormula::Var(name))
    }
    #[staticmethod]
    fn negate(child: &Self) -> Self {
        Self(temporal::MuFormula::Not(Box::new(child.0.clone())))
    }
    #[staticmethod]
    fn conjunction(left: &Self, right: &Self) -> Self {
        Self(temporal::MuFormula::And(
            Box::new(left.0.clone()),
            Box::new(right.0.clone()),
        ))
    }
    #[staticmethod]
    fn disjunction(left: &Self, right: &Self) -> Self {
        Self(temporal::MuFormula::Or(
            Box::new(left.0.clone()),
            Box::new(right.0.clone()),
        ))
    }
    #[staticmethod]
    fn diamond(child: &Self) -> Self {
        Self(temporal::MuFormula::Diamond(Box::new(child.0.clone())))
    }
    #[staticmethod]
    fn box_(child: &Self) -> Self {
        Self(temporal::MuFormula::Box(Box::new(child.0.clone())))
    }
    #[staticmethod]
    fn mu(name: String, body: &Self) -> Self {
        Self(temporal::MuFormula::Mu(name, Box::new(body.0.clone())))
    }
    #[staticmethod]
    fn nu(name: String, body: &Self) -> Self {
        Self(temporal::MuFormula::Nu(name, Box::new(body.0.clone())))
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&mu_latex(&self.0))
    }
}

fn ctl_latex(formula: &temporal::CtlFormula) -> String {
    use temporal::CtlFormula as F;
    let unary = |op: &str, f: &F| format!(r"{op}\left({}\right)", ctl_latex(f));
    let binary =
        |op: &str, a: &F, b: &F| format!(r"\left({} {op} {}\right)", ctl_latex(a), ctl_latex(b));
    match formula {
        F::Atom(name) => escape_latex_text(name),
        F::Not(f) => unary(r"\neg", f),
        F::EX(f) => unary(r"EX", f),
        F::AX(f) => unary(r"AX", f),
        F::EF(f) => unary(r"EF", f),
        F::AF(f) => unary(r"AF", f),
        F::EG(f) => unary(r"EG", f),
        F::AG(f) => unary(r"AG", f),
        F::And(a, b) => binary(r"\land", a, b),
        F::Or(a, b) => binary(r"\lor", a, b),
        F::EU(a, b) => binary(r"E\,U", a, b),
        F::AU(a, b) => binary(r"A\,U", a, b),
    }
}

fn ltl_latex(formula: &temporal::LtlFormula) -> String {
    use temporal::LtlFormula as F;
    let unary = |op: &str, f: &F| format!(r"{op}\left({}\right)", ltl_latex(f));
    let binary =
        |op: &str, a: &F, b: &F| format!(r"\left({} {op} {}\right)", ltl_latex(a), ltl_latex(b));
    match formula {
        F::Atom(name) => escape_latex_text(name),
        F::Not(f) => unary(r"\neg", f),
        F::Next(f) => unary(r"X", f),
        F::Eventually(f) => unary(r"F", f),
        F::Globally(f) => unary(r"G", f),
        F::And(a, b) => binary(r"\land", a, b),
        F::Or(a, b) => binary(r"\lor", a, b),
        F::Until(a, b) => binary(r"U", a, b),
        F::Release(a, b) => binary(r"R", a, b),
    }
}

fn mu_latex(formula: &temporal::MuFormula) -> String {
    use temporal::MuFormula as F;
    let unary = |op: &str, f: &F| format!(r"{op}\left({}\right)", mu_latex(f));
    let binary =
        |op: &str, a: &F, b: &F| format!(r"\left({} {op} {}\right)", mu_latex(a), mu_latex(b));
    match formula {
        F::Atom(name) | F::Var(name) => escape_latex_text(name),
        F::Not(f) => unary(r"\neg", f),
        F::Diamond(f) => unary(r"\Diamond", f),
        F::Box(f) => unary(r"\Box", f),
        F::And(a, b) => binary(r"\land", a, b),
        F::Or(a, b) => binary(r"\lor", a, b),
        F::Mu(name, body) => format!(r"\mu {}\,.\,{}", escape_latex_text(name), mu_latex(body)),
        F::Nu(name, body) => format!(r"\nu {}\,.\,{}", escape_latex_text(name), mu_latex(body)),
    }
}
