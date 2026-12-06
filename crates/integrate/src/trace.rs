use symrs_core::{Expr, pattern::Bindings};

/// One applied rule, with its input and produced replacement.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct IntegrationStep {
    identity: (&'static str, i16),
    depth: usize,
    bindings: Bindings,
    input: Expr,
    output: Expr,
}

impl IntegrationStep {
    pub(crate) fn new(
        identity: (&'static str, i16),
        depth: usize,
        bindings: Bindings,
        input: Expr,
        output: Expr,
    ) -> Self {
        Self {
            identity,
            depth,
            bindings,
            input,
            output,
        }
    }
    /// The rule ID declared by `integ_rule!` or generated from the RUBI source.
    pub fn rule_id(&self) -> &'static str {
        self.identity.0
    }
    /// The rule's specificity rank, or zero for source-ordered static RUBI rules.
    pub fn priority(&self) -> i16 {
        self.identity.1
    }
    /// Recursion depth; the top-level integrand is zero.
    pub fn depth(&self) -> usize {
        self.depth
    }
    /// The pattern bindings. Static RUBI captures use numbered slot names.
    pub fn bindings(&self) -> impl ExactSizeIterator<Item = (&str, &Expr)> {
        self.bindings
            .iter()
            .map(|(key, value)| (key.as_str(), value))
    }
    /// The subexpression this step rewrote.
    pub fn input(&self) -> &Expr {
        &self.input
    }
    /// The rule replacement. Rust plans show unresolved requests; static RUBI
    /// bytecode evaluates recursive requests eagerly.
    pub fn output(&self) -> &Expr {
        &self.output
    }
}

/// Trace in execution order: parent rewrite, then recursive applications.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct IntegrationTrace(Vec<IntegrationStep>);

impl IntegrationTrace {
    /// All steps in execution order: parent rewrite, then recursion.
    pub fn steps(&self) -> impl ExactSizeIterator<Item = &IntegrationStep> {
        self.0.iter()
    }
    pub(crate) fn record(&mut self, step: IntegrationStep) {
        self.0.push(step);
    }

    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    pub(crate) fn drain_from(&mut self, index: usize) -> Vec<IntegrationStep> {
        self.0.split_off(index)
    }

    pub(crate) fn append(&mut self, steps: Vec<IntegrationStep>) {
        self.0.extend(steps);
    }

    pub(crate) fn insert(&mut self, index: usize, step: IntegrationStep) {
        self.0.insert(index, step);
    }
}
