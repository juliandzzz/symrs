//! Algorithm W with a composed substitution and an ordered constraint trace.

use std::collections::{BTreeMap, BTreeSet};

use crate::{Budget, LogicError, LogicLimits};

/// An unannotated term of the nonrecursive, pure Hindley–Milner language.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum HmExpr {
    Var(String),
    Lambda {
        parameter: String,
        body: Box<Self>,
    },
    Apply(Box<Self>, Box<Self>),
    Let {
        name: String,
        value: Box<Self>,
        body: Box<Self>,
    },
    Bool(bool),
    Int(i64),
    If {
        condition: Box<Self>,
        then_branch: Box<Self>,
        else_branch: Box<Self>,
    },
}

/// A type variable identifier. Free variables of different assumptions with
/// the same identifier denote the same unknown type.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct TypeVariable(pub u64);

/// A monotype, with variables representing unknowns rather than rigid atoms.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum HmType {
    Var(TypeVariable),
    Bool,
    Int,
    Arrow(Box<Self>, Box<Self>),
}

/// Universally quantified variables and their scope, a single monotype.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Scheme {
    quantified: BTreeSet<TypeVariable>,
    ty: HmType,
}

impl Scheme {
    pub fn new(quantified: BTreeSet<TypeVariable>, ty: HmType) -> Self {
        Self { quantified, ty }
    }

    pub fn monomorphic(ty: HmType) -> Self {
        Self::new(BTreeSet::new(), ty)
    }

    pub fn quantified(&self) -> &BTreeSet<TypeVariable> {
        &self.quantified
    }

    pub fn ty(&self) -> &HmType {
        &self.ty
    }
}

pub type HmEnvironment = BTreeMap<String, Scheme>;

/// Why inference emitted a type equality.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ConstraintReason {
    Application,
    IfCondition,
    IfBranches,
}

/// An equality emitted by W, before applying the returned substitution.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TypeConstraint {
    reason: ConstraintReason,
    left: HmType,
    right: HmType,
}

impl TypeConstraint {
    pub fn reason(&self) -> ConstraintReason {
        self.reason
    }

    pub fn sides(&self) -> (&HmType, &HmType) {
        (&self.left, &self.right)
    }
}

/// An idempotent substitution: no right-hand side contains a bound key.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct HmSubstitution(BTreeMap<TypeVariable, HmType>);

impl HmSubstitution {
    pub fn bindings(&self) -> &BTreeMap<TypeVariable, HmType> {
        &self.0
    }

    /// Applies this simultaneous substitution to a monotype.
    pub fn apply(&self, ty: &HmType, limits: &LogicLimits) -> Result<HmType, LogicError> {
        substitute(ty, self, &mut Budget::new(limits), &mut 0, 1)
    }
}

/// The principal scheme relative to the solved assumptions and evidence of
/// the constraints solved to obtain it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HmInference {
    scheme: Scheme,
    substitution: HmSubstitution,
    constraints: Vec<TypeConstraint>,
}

impl HmInference {
    pub fn scheme(&self) -> &Scheme {
        &self.scheme
    }

    pub fn substitution(&self) -> &HmSubstitution {
        &self.substitution
    }

    pub fn constraints(&self) -> &[TypeConstraint] {
        &self.constraints
    }
}

/// Runs W, generalizing at let bindings and independently instantiating each
/// variable occurrence. Rejects unbound names, infinite types, and mismatches.
pub fn infer_hm(
    term: &HmExpr,
    assumptions: &HmEnvironment,
    limits: &LogicLimits,
) -> Result<HmInference, LogicError> {
    let mut inference = Inference::new(limits);
    let mut env = inference.import_environment(assumptions)?;
    let inferred = inference.infer(term, &mut env, 1)?;
    let principal = inference.generalize(inferred, &env)?;
    inference.export(principal)
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct TypeId(usize);

#[derive(Clone, Copy)]
enum TypeNode {
    Var(TypeVariable),
    Bool,
    Int,
    Arrow(TypeId, TypeId),
}

struct Polytype {
    quantified: BTreeSet<TypeVariable>,
    ty: TypeId,
}

impl Polytype {
    fn mono(ty: TypeId) -> Self {
        Self {
            quantified: BTreeSet::new(),
            ty,
        }
    }
}

// Links compose each unifier with all previous ones without copying the type
// graph or the typing environment. The arena preserves the raw constraints.
struct Inference {
    arena: Vec<TypeNode>,
    links: BTreeMap<TypeVariable, TypeId>,
    constraints: Vec<(ConstraintReason, TypeId, TypeId)>,
    reserved: BTreeSet<TypeVariable>,
    next: u64,
    term_nodes: usize,
    budget: Budget,
}

impl Inference {
    fn new(limits: &LogicLimits) -> Self {
        Self {
            arena: Vec::new(),
            links: BTreeMap::new(),
            constraints: Vec::new(),
            reserved: BTreeSet::new(),
            next: 0,
            term_nodes: 0,
            budget: Budget::new(limits),
        }
    }

    fn import_environment<'a>(
        &mut self,
        assumptions: &'a HmEnvironment,
    ) -> Result<BTreeMap<&'a str, Polytype>, LogicError> {
        let mut size = assumptions.len();
        self.budget.nodes(size)?;
        for (name, scheme) in assumptions {
            self.budget.charge(name.len())?;
            self.budget
                .nodes(size.saturating_add(scheme.quantified.len()))?;
            size += scheme.quantified.len();
            self.budget.charge(scheme.quantified.len())?;
            self.reserved.extend(&scheme.quantified);
            self.reserve_variables(&scheme.ty, &mut size, 1)?;
        }
        let mut env = BTreeMap::new();
        for (name, scheme) in assumptions {
            let mut renamed = BTreeMap::new();
            let mut quantified = BTreeSet::new();
            for &variable in &scheme.quantified {
                let fresh = self.fresh_variable()?;
                renamed.insert(variable, fresh);
                quantified.insert(fresh);
            }
            let ty = self.import_type(&scheme.ty, &renamed)?;
            env.insert(name.as_str(), Polytype { quantified, ty });
        }
        Ok(env)
    }

    fn reserve_variables(
        &mut self,
        ty: &HmType,
        size: &mut usize,
        depth: usize,
    ) -> Result<(), LogicError> {
        visit(&mut self.budget, size, depth)?;
        match ty {
            HmType::Var(var) => {
                self.reserved.insert(*var);
            }
            HmType::Arrow(domain, range) => {
                self.reserve_variables(domain, size, depth + 1)?;
                self.reserve_variables(range, size, depth + 1)?;
            }
            HmType::Bool | HmType::Int => {}
        }
        Ok(())
    }

    fn import_type(
        &mut self,
        ty: &HmType,
        renamed: &BTreeMap<TypeVariable, TypeVariable>,
    ) -> Result<TypeId, LogicError> {
        let node = match ty {
            HmType::Var(var) => TypeNode::Var(renamed.get(var).copied().unwrap_or(*var)),
            HmType::Bool => TypeNode::Bool,
            HmType::Int => TypeNode::Int,
            HmType::Arrow(domain, range) => TypeNode::Arrow(
                self.import_type(domain, renamed)?,
                self.import_type(range, renamed)?,
            ),
        };
        self.alloc(node)
    }

    fn infer<'a>(
        &mut self,
        term: &'a HmExpr,
        env: &mut BTreeMap<&'a str, Polytype>,
        depth: usize,
    ) -> Result<TypeId, LogicError> {
        visit(&mut self.budget, &mut self.term_nodes, depth)?;
        match term {
            HmExpr::Var(name) => {
                self.budget.charge(name.len())?;
                let scheme = env.get(name.as_str()).ok_or_else(|| {
                    LogicError::InvalidInput(format!("unbound term variable: {name}"))
                })?;
                self.instantiate(scheme)
            }
            HmExpr::Lambda { parameter, body } => {
                let argument = self.fresh()?;
                let result =
                    self.infer_under(parameter, Polytype::mono(argument), body, env, depth + 1)?;
                self.alloc(TypeNode::Arrow(argument, result))
            }
            HmExpr::Apply(function, argument) => {
                let function = self.infer(function, env, depth + 1)?;
                let argument = self.infer(argument, env, depth + 1)?;
                let result = self.fresh()?;
                let arrow = self.alloc(TypeNode::Arrow(argument, result))?;
                self.constrain(ConstraintReason::Application, function, arrow)?;
                Ok(result)
            }
            HmExpr::Let { name, value, body } => {
                let value = self.infer(value, env, depth + 1)?;
                let scheme = self.generalize(value, env)?;
                self.infer_under(name, scheme, body, env, depth + 1)
            }
            HmExpr::Bool(_) => self.alloc(TypeNode::Bool),
            HmExpr::Int(_) => self.alloc(TypeNode::Int),
            HmExpr::If {
                condition,
                then_branch,
                else_branch,
            } => {
                let condition = self.infer(condition, env, depth + 1)?;
                let boolean = self.alloc(TypeNode::Bool)?;
                self.constrain(ConstraintReason::IfCondition, condition, boolean)?;
                let then_ty = self.infer(then_branch, env, depth + 1)?;
                let else_ty = self.infer(else_branch, env, depth + 1)?;
                self.constrain(ConstraintReason::IfBranches, then_ty, else_ty)?;
                Ok(then_ty)
            }
        }
    }

    fn infer_under<'a>(
        &mut self,
        name: &'a str,
        scheme: Polytype,
        body: &'a HmExpr,
        env: &mut BTreeMap<&'a str, Polytype>,
        depth: usize,
    ) -> Result<TypeId, LogicError> {
        self.budget.charge(name.len())?;
        if !env.contains_key(name) {
            self.budget.nodes(env.len() + 1)?;
        }
        let previous = env.insert(name, scheme);
        let result = self.infer(body, env, depth);
        match previous {
            Some(previous) => {
                env.insert(name, previous);
            }
            None => {
                env.remove(name);
            }
        }
        result
    }

    fn generalize(
        &mut self,
        ty: TypeId,
        env: &BTreeMap<&str, Polytype>,
    ) -> Result<Polytype, LogicError> {
        let mut quantified = BTreeSet::new();
        self.free_vars(
            ty,
            &mut |var| {
                quantified.insert(var);
            },
            1,
        )?;
        for scheme in env.values() {
            if quantified.is_empty() {
                break;
            }
            self.free_vars(
                scheme.ty,
                &mut |var| {
                    if !scheme.quantified.contains(&var) {
                        quantified.remove(&var);
                    }
                },
                1,
            )?;
        }
        Ok(Polytype { quantified, ty })
    }

    fn free_vars(
        &mut self,
        ty: TypeId,
        on_var: &mut impl FnMut(TypeVariable),
        depth: usize,
    ) -> Result<(), LogicError> {
        self.budget.depth(depth)?;
        let id = root(&self.arena, &self.links, &mut self.budget, ty)?;
        match self.arena[id.0] {
            TypeNode::Var(var) => on_var(var),
            TypeNode::Arrow(domain, range) => {
                self.free_vars(domain, on_var, depth + 1)?;
                self.free_vars(range, on_var, depth + 1)?;
            }
            TypeNode::Bool | TypeNode::Int => {}
        }
        Ok(())
    }

    fn instantiate(&mut self, scheme: &Polytype) -> Result<TypeId, LogicError> {
        if scheme.quantified.is_empty() {
            return Ok(scheme.ty);
        }
        let mut replacements = BTreeMap::new();
        for &var in &scheme.quantified {
            replacements.insert(var, self.fresh()?);
        }
        self.instantiate_type(scheme.ty, &replacements, 1)
    }

    fn instantiate_type(
        &mut self,
        ty: TypeId,
        replacements: &BTreeMap<TypeVariable, TypeId>,
        depth: usize,
    ) -> Result<TypeId, LogicError> {
        self.budget.depth(depth)?;
        let id = root(&self.arena, &self.links, &mut self.budget, ty)?;
        match self.arena[id.0] {
            TypeNode::Var(var) => Ok(replacements.get(&var).copied().unwrap_or(id)),
            TypeNode::Arrow(domain, range) => {
                let a = self.instantiate_type(domain, replacements, depth + 1)?;
                let b = self.instantiate_type(range, replacements, depth + 1)?;
                if (a, b) == (domain, range) {
                    Ok(id)
                } else {
                    self.alloc(TypeNode::Arrow(a, b))
                }
            }
            TypeNode::Bool | TypeNode::Int => Ok(id),
        }
    }

    fn constrain(
        &mut self,
        reason: ConstraintReason,
        a: TypeId,
        b: TypeId,
    ) -> Result<(), LogicError> {
        self.budget.nodes(self.constraints.len() + 1)?;
        self.constraints.push((reason, a, b));
        self.unify(a, b, 1)
    }

    fn unify(&mut self, a: TypeId, b: TypeId, depth: usize) -> Result<(), LogicError> {
        self.budget.depth(depth)?;
        let a = root(&self.arena, &self.links, &mut self.budget, a)?;
        let b = root(&self.arena, &self.links, &mut self.budget, b)?;
        if a == b {
            return Ok(());
        }
        match (self.arena[a.0], self.arena[b.0]) {
            (TypeNode::Var(x), TypeNode::Var(y)) if x == y => Ok(()),
            (TypeNode::Var(x), _) => self.bind(x, b),
            (_, TypeNode::Var(y)) => self.bind(y, a),
            (TypeNode::Arrow(a, b), TypeNode::Arrow(c, d)) => {
                self.unify(a, c, depth + 1)?;
                self.unify(b, d, depth + 1)
            }
            (TypeNode::Bool, TypeNode::Bool) | (TypeNode::Int, TypeNode::Int) => Ok(()),
            _ => Err(LogicError::InvalidInput(
                "incompatible types in Hindley–Milner inference".into(),
            )),
        }
    }

    fn bind(&mut self, var: TypeVariable, ty: TypeId) -> Result<(), LogicError> {
        let mut occurs = false;
        self.free_vars(ty, &mut |other| occurs |= var == other, 1)?;
        if occurs {
            return Err(LogicError::InvalidInput(
                "infinite type (occurs check)".into(),
            ));
        }
        self.budget.nodes(self.links.len() + 1)?;
        self.links.insert(var, ty);
        Ok(())
    }

    fn fresh(&mut self) -> Result<TypeId, LogicError> {
        let var = self.fresh_variable()?;
        self.alloc(TypeNode::Var(var))
    }

    fn fresh_variable(&mut self) -> Result<TypeVariable, LogicError> {
        loop {
            self.budget.tick()?;
            let var = TypeVariable(self.next);
            self.next = self
                .next
                .checked_add(1)
                .ok_or(LogicError::LimitExceeded("type variables"))?;
            if !self.reserved.contains(&var) {
                return Ok(var);
            }
        }
    }

    fn alloc(&mut self, node: TypeNode) -> Result<TypeId, LogicError> {
        self.budget.tick()?;
        let id = TypeId(self.arena.len());
        self.budget.nodes(id.0 + 1)?;
        self.arena.push(node);
        Ok(id)
    }

    fn export(self, principal: Polytype) -> Result<HmInference, LogicError> {
        let Self {
            arena,
            links,
            constraints,
            mut budget,
            ..
        } = self;
        let mut output = Output {
            arena: &arena,
            links: &links,
            budget: &mut budget,
            nodes: 0,
        };
        let scheme = Scheme::new(
            principal.quantified,
            output.render(principal.ty, View::Solved, 1)?,
        );
        let mut substitution = BTreeMap::new();
        for (&var, &ty) in &links {
            substitution.insert(var, output.render(ty, View::Solved, 1)?);
        }
        let mut trace = Vec::new();
        for (reason, left, right) in constraints {
            trace.push(TypeConstraint {
                reason,
                left: output.render(left, View::Raw, 1)?,
                right: output.render(right, View::Raw, 1)?,
            });
        }
        Ok(HmInference {
            scheme,
            substitution: HmSubstitution(substitution),
            constraints: trace,
        })
    }
}

#[derive(Clone, Copy)]
enum View {
    Raw,
    Solved,
}

struct Output<'a> {
    arena: &'a [TypeNode],
    links: &'a BTreeMap<TypeVariable, TypeId>,
    budget: &'a mut Budget,
    nodes: usize,
}

impl Output<'_> {
    fn render(&mut self, ty: TypeId, view: View, depth: usize) -> Result<HmType, LogicError> {
        visit(self.budget, &mut self.nodes, depth)?;
        let ty = match view {
            View::Raw => ty,
            View::Solved => root(self.arena, self.links, self.budget, ty)?,
        };
        Ok(match self.arena[ty.0] {
            TypeNode::Var(var) => HmType::Var(var),
            TypeNode::Bool => HmType::Bool,
            TypeNode::Int => HmType::Int,
            TypeNode::Arrow(domain, range) => HmType::Arrow(
                Box::new(self.render(domain, view, depth + 1)?),
                Box::new(self.render(range, view, depth + 1)?),
            ),
        })
    }
}

fn root(
    arena: &[TypeNode],
    links: &BTreeMap<TypeVariable, TypeId>,
    budget: &mut Budget,
    mut ty: TypeId,
) -> Result<TypeId, LogicError> {
    loop {
        budget.tick()?;
        let TypeNode::Var(var) = arena[ty.0] else {
            return Ok(ty);
        };
        let Some(&next) = links.get(&var) else {
            return Ok(ty);
        };
        ty = next;
    }
}

fn substitute(
    ty: &HmType,
    substitution: &HmSubstitution,
    budget: &mut Budget,
    nodes: &mut usize,
    depth: usize,
) -> Result<HmType, LogicError> {
    visit(budget, nodes, depth)?;
    let ty = match ty {
        HmType::Var(var) => substitution.0.get(var).unwrap_or(ty),
        _ => ty,
    };
    Ok(match ty {
        HmType::Var(var) => HmType::Var(*var),
        HmType::Arrow(domain, range) => HmType::Arrow(
            Box::new(substitute(domain, substitution, budget, nodes, depth + 1)?),
            Box::new(substitute(range, substitution, budget, nodes, depth + 1)?),
        ),
        HmType::Bool => HmType::Bool,
        HmType::Int => HmType::Int,
    })
}

fn visit(budget: &mut Budget, nodes: &mut usize, depth: usize) -> Result<(), LogicError> {
    budget.depth(depth)?;
    budget.tick()?;
    *nodes += 1;
    budget.nodes(*nodes)
}
