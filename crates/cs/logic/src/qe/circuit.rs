//! Indexed Boolean circuits for quantified games. Children precede their gate;
//! shared variables collect polarity and unit requirements from every parent.

use std::collections::{BTreeMap, HashMap};

use symrs::math::logic::BoolExpr;

use crate::{Budget, Result};

pub(super) type Var = u32;

pub(super) enum Probe {
    Fixed(bool, Vec<Var>),
    Irrelevant,
    Pure(bool),
    Unit(bool),
    Split,
}

#[derive(Default)]
pub(super) struct Circuit {
    gates: Vec<Gate>,
    values: Vec<Option<bool>>,
    demand: Vec<Demand>,
    cost: usize,
}

enum Gate {
    Input(Var),
    Not(usize),
    // The controlling value is false for AND, true for OR.
    Junction(bool, Vec<usize>),
    Parity(bool, Vec<usize>),
}

impl Circuit {
    pub(super) fn compile(
        expr: &BoolExpr,
        scope: &BTreeMap<&str, Var>,
        budget: &Budget,
    ) -> Result<Self> {
        let mut circuit = Self::default();
        circuit.add(expr, scope, &mut HashMap::new());
        // Lowering implications can add a negation even to an input at its cap.
        budget.nodes(circuit.gates.len())?;
        circuit.values.resize(circuit.gates.len(), None);
        circuit
            .demand
            .resize(circuit.gates.len(), Demand::default());
        Ok(circuit)
    }

    pub(super) fn inputs(&self) -> impl Iterator<Item = Var> + '_ {
        self.gates.iter().filter_map(|gate| match gate {
            Gate::Input(id) => Some(*id),
            _ => None,
        })
    }

    pub(super) fn probe(
        &mut self,
        env: &[Option<bool>],
        focus: Var,
        budget: &mut Budget,
    ) -> Result<Probe> {
        budget.charge(self.cost)?;
        for (i, gate) in self.gates.iter().enumerate() {
            self.values[i] = gate.eval(env, &self.values);
        }
        let root = self.gates.len() - 1;
        self.demand.fill(Demand::default());
        self.demand[root] = Demand::positive();
        Ok(match self.values[root] {
            Some(value) => Probe::Fixed(value, self.reason()),
            None => self.propagate(focus),
        })
    }

    // A decisive child suffices at short-circuit gates. The remaining input
    // assignments form a reusable witness cube or the negation of a conflict clause.
    fn reason(&mut self) -> Vec<Var> {
        let mut support = Vec::new();
        for (i, gate) in self.gates.iter().enumerate().rev() {
            if !self.demand[i].positive {
                continue;
            }
            match gate {
                Gate::Input(id) => support.push(*id),
                Gate::Not(child) => self.demand[*child].positive = true,
                Gate::Junction(stop, children) if self.values[i] == Some(*stop) => {
                    let child = children
                        .iter()
                        .find(|&&c| self.values[c] == Some(*stop))
                        .unwrap();
                    self.demand[*child].positive = true;
                }
                Gate::Junction(_, children) | Gate::Parity(_, children) => {
                    for &child in children {
                        self.demand[child].positive = true;
                    }
                }
            }
        }
        support.sort_unstable();
        support
    }

    // Propagate units only through mandatory gates. Never commit a later
    // existential choice ahead of the universal moves it may depend on.
    fn propagate(&mut self, focus: Var) -> Probe {
        for (i, gate) in self.gates.iter().enumerate().rev() {
            let demand = self.demand[i];
            if !demand.positive && !demand.negative {
                continue;
            }
            match gate {
                Gate::Input(id) if *id == focus => return demand.probe(),
                Gate::Input(_) => {}
                Gate::Not(child) => self.demand[*child].merge(demand.inverted()),
                Gate::Junction(stop, children) => {
                    let mut live = children
                        .iter()
                        .copied()
                        .filter(|&c| self.values[c].is_none());
                    if let Some(first) = live.next() {
                        let mut next = demand;
                        if live.clone().next().is_some() {
                            if *stop {
                                next.must_true = false;
                            } else {
                                next.must_false = false;
                            }
                        }
                        self.demand[first].merge(next);
                        for child in live {
                            self.demand[child].merge(next);
                        }
                    }
                }
                Gate::Parity(base, children) => {
                    let mut live = children
                        .iter()
                        .copied()
                        .filter(|&c| self.values[c].is_none());
                    let first = live
                        .next()
                        .expect("undecided parity has an unknown operand");
                    if let Some(second) = live.next() {
                        for child in [first, second].into_iter().chain(live) {
                            self.demand[child].merge(Demand {
                                positive: true,
                                negative: true,
                                ..Demand::default()
                            });
                        }
                    } else {
                        let flip = children
                            .iter()
                            .fold(*base, |v, &c| v ^ self.values[c].unwrap_or(false));
                        self.demand[first].merge(if flip { demand.inverted() } else { demand });
                    }
                }
            }
        }
        Probe::Irrelevant
    }

    fn add(
        &mut self,
        expr: &BoolExpr,
        scope: &BTreeMap<&str, Var>,
        inputs: &mut HashMap<Var, usize>,
    ) -> usize {
        use BoolExpr::*;
        let gate = match expr {
            True => Gate::Junction(false, Vec::new()),
            False => Gate::Junction(true, Vec::new()),
            Var(name) => {
                let id = scope[name.as_str()];
                if let Some(&slot) = inputs.get(&id) {
                    return slot;
                }
                inputs.insert(id, self.gates.len());
                Gate::Input(id)
            }
            Not(child) => Gate::Not(self.add(child, scope, inputs)),
            And(parts) | Or(parts) | Xor(parts) => {
                let children = parts.iter().map(|p| self.add(p, scope, inputs)).collect();
                if matches!(expr, Xor(_)) {
                    Gate::Parity(false, children)
                } else {
                    Gate::Junction(matches!(expr, Or(_)), children)
                }
            }
            Implies(a, b) | Equivalent(a, b) => {
                let left = self.add(a, scope, inputs);
                let right = self.add(b, scope, inputs);
                if matches!(expr, Implies(..)) {
                    let negated = self.push(Gate::Not(left));
                    Gate::Junction(true, vec![negated, right])
                } else {
                    Gate::Parity(true, vec![left, right])
                }
            }
        };
        self.push(gate)
    }

    fn push(&mut self, gate: Gate) -> usize {
        self.cost += match &gate {
            Gate::Junction(_, children) | Gate::Parity(_, children) => children.len() + 1,
            _ => 1,
        };
        let index = self.gates.len();
        self.gates.push(gate);
        index
    }
}

impl Gate {
    fn eval(&self, env: &[Option<bool>], values: &[Option<bool>]) -> Option<bool> {
        match self {
            Self::Input(id) => env.get(*id as usize).copied().flatten(),
            Self::Not(child) => Some(!values[*child]?),
            Self::Junction(stop, children) => {
                let mut value = Some(!*stop);
                for &child in children {
                    match values[child] {
                        Some(v) if v == *stop => return Some(v),
                        None => value = None,
                        _ => {}
                    }
                }
                value
            }
            Self::Parity(base, children) => children
                .iter()
                .try_fold(*base, |v, &child| Some(v ^ values[child]?)),
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Demand {
    positive: bool,
    negative: bool,
    must_true: bool,
    must_false: bool,
}

impl Demand {
    fn positive() -> Self {
        Self {
            positive: true,
            must_true: true,
            ..Self::default()
        }
    }

    fn inverted(self) -> Self {
        Self {
            positive: self.negative,
            negative: self.positive,
            must_true: self.must_false,
            must_false: self.must_true,
        }
    }

    fn merge(&mut self, other: Self) {
        self.positive |= other.positive;
        self.negative |= other.negative;
        self.must_true |= other.must_true;
        self.must_false |= other.must_false;
    }

    fn probe(self) -> Probe {
        if self.positive != self.negative {
            Probe::Pure(self.positive)
        } else if self.must_true || self.must_false {
            Probe::Unit(self.must_true)
        } else {
            Probe::Split
        }
    }
}
