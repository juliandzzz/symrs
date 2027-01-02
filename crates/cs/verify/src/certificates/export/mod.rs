//! Proof replay in Lean 4, Coq, and Isabelle/HOL.

mod script;
mod telescoping;

use std::collections::{BTreeMap, BTreeSet};

use num_rational::BigRational;
use num_traits::{One as _, Zero as _};
use symrs::math::real_geometry::formula::RelationOp;
use symrs_algebra::Polynomial;
use symrs_core::Symbol;
use thiserror::Error;

use self::script::{Dialect, Relation, Rule, Script, Theorem};
use super::{
    CertificateError, NullstellensatzCertificate, PositivstellensatzSosCertificate,
    ProofCertificate, RealAlgebraicWitnessCertificate, WeightedSquare, WitnessValue,
    verify_certificate,
};

/// A certificate was rejected or cannot yet be replayed in the requested prover.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ExportError {
    #[error(transparent)]
    InvalidCertificate(#[from] CertificateError),
    #[error("unsupported proof export: {0}")]
    Unsupported(&'static str),
}

/// Produces a standalone Lean 4 source file importing Mathlib.
///
/// # Errors
/// Returns an error when independent verification fails or the proof uses an unsupported
/// witness form (currently a non-rational algebraic sample).
pub fn export_lean4(certificate: &ProofCertificate) -> Result<String, ExportError> {
    export(certificate, Dialect::Lean)
}

/// Produces a standalone Coq source file using the standard library.
///
/// # Errors
/// Returns an error when independent verification fails or the proof uses an unsupported
/// witness form (currently a non-rational algebraic sample).
pub fn export_coq(certificate: &ProofCertificate) -> Result<String, ExportError> {
    export(certificate, Dialect::Coq)
}

/// Produces the source for `Symrs_Certificate.thy` in Isabelle/HOL.
///
/// # Errors
/// Returns an error when independent verification fails or the proof uses an unsupported
/// witness form (currently a non-rational algebraic sample).
pub fn export_isabelle(certificate: &ProofCertificate) -> Result<String, ExportError> {
    export(certificate, Dialect::Isabelle)
}

fn export(certificate: &ProofCertificate, dialect: Dialect) -> Result<String, ExportError> {
    verify_certificate(certificate)?;
    let mut script = Script::new(dialect);
    match certificate {
        ProofCertificate::Nullstellensatz(proof) => nullstellensatz(&mut script, dialect, proof),
        ProofCertificate::PositivstellensatzSos(proof) => positivity(&mut script, dialect, proof),
        ProofCertificate::WzTelescoping(proof) => telescoping::write(&mut script, dialect, proof)?,
        ProofCertificate::RealAlgebraicWitness(proof) => witness(&mut script, dialect, proof)?,
    }
    Ok(script.finish())
}

fn nullstellensatz(script: &mut Script, dialect: Dialect, proof: &NullstellensatzCertificate) {
    let polynomials = proof.terms.iter().flat_map(|(f, g)| [f, g]);
    let env = Environment::new(dialect, polynomials);
    let terms = vanishing_terms(&env, &proof.terms);
    let assumptions = vanishing_assumptions(&env, &terms);
    let vars = env.variable_names();
    let one = dialect.rational(&BigRational::one());
    let mut theorem = script.theorem("symrs_certificate", &vars, &assumptions, "False");
    let zero = vanishing_sum(&mut theorem, &env, &terms);
    theorem.have(
        "h_identity",
        &dialect.relation(&zero.expression, Relation::Eq, &one),
        Rule::Ring,
    );
    theorem.conclude(Rule::Contradiction(&zero.id));
}

fn positivity(script: &mut Script, dialect: Dialect, proof: &PositivstellensatzSosCertificate) {
    let polynomials = std::iter::once(&proof.target)
        .chain(proof.squares.iter().map(|(_, p)| p))
        .chain(
            proof
                .inequalities
                .iter()
                .flat_map(|(g, squares)| std::iter::once(g).chain(squares.iter().map(|(_, p)| p))),
        )
        .chain(
            proof
                .products
                .iter()
                .flat_map(|(_, squares)| squares.iter().map(|(_, p)| p)),
        )
        .chain(proof.equalities.iter().flat_map(|(h, p)| [h, p]));
    let env = Environment::new(dialect, polynomials);
    let target = env.polynomial(&proof.target);
    let goal = dialect.relation(&env.zero, Relation::Le, &target);
    let inequality_facts: Vec<_> = proof
        .inequalities
        .iter()
        .enumerate()
        .map(|(i, (g, _))| Fact {
            id: format!("h_ge{i}"),
            expression: env.polynomial(g),
        })
        .collect();
    let equality_terms = vanishing_terms(&env, &proof.equalities);
    let assumptions: Vec<_> = inequality_facts
        .iter()
        .map(|fact| {
            (
                fact.id.clone(),
                dialect.relation(&env.zero, Relation::Le, &fact.expression),
            )
        })
        .chain(vanishing_assumptions(&env, &equality_terms))
        .collect();
    let mut theorem = script.theorem(
        "symrs_certificate",
        &env.variable_names(),
        &assumptions,
        &goal,
    );
    let mut replay = PositivityReplay {
        theorem: &mut theorem,
        env: &env,
        next_id: 0,
    };
    let mut positive_terms = vec![replay.weighted_squares(&proof.squares)];
    for ((_, squares), constraint) in proof.inequalities.iter().zip(&inequality_facts) {
        let multiplier = replay.weighted_squares(squares);
        positive_terms.push(replay.multiply(constraint, &multiplier));
    }
    for (indices, squares) in &proof.products {
        let mut product = inequality_facts[indices[0]].clone();
        for &index in &indices[1..] {
            product = replay.multiply(&product, &inequality_facts[index]);
        }
        let multiplier = replay.weighted_squares(squares);
        positive_terms.push(replay.multiply(&product, &multiplier));
    }
    let positive = replay.sum(&positive_terms);
    let zero = vanishing_sum(&mut theorem, &env, &equality_terms);
    let sum = binary(&positive.expression, "+", &zero.expression);
    theorem.have(
        "h_identity",
        &dialect.relation(&target, Relation::Eq, &sum),
        Rule::Ring,
    );
    theorem.conclude(Rule::PositiveIdentity {
        fact: &positive.id,
        expression: &positive.expression,
        zeros: &zero.id,
    });
}

struct VanishingTerm {
    constraint: String,
    multiplier: String,
    premise: String,
}

fn vanishing_terms(env: &Environment, terms: &[(Polynomial, Polynomial)]) -> Vec<VanishingTerm> {
    terms
        .iter()
        .enumerate()
        .map(|(i, (constraint, multiplier))| VanishingTerm {
            constraint: env.polynomial(constraint),
            multiplier: env.polynomial(multiplier),
            premise: format!("h_eq{i}"),
        })
        .collect()
}

fn vanishing_assumptions(env: &Environment, terms: &[VanishingTerm]) -> Vec<(String, String)> {
    terms
        .iter()
        .map(|term| (term.premise.clone(), env.equals_zero(&term.constraint)))
        .collect()
}

fn vanishing_sum(theorem: &mut Theorem<'_>, env: &Environment, terms: &[VanishingTerm]) -> Fact {
    fn prove(
        theorem: &mut Theorem<'_>,
        env: &Environment,
        terms: &[VanishingTerm],
        next: &mut usize,
    ) -> Fact {
        let id = format!("h_zero{}", *next);
        *next += 1;
        let expression = match terms {
            [] => {
                theorem.have(&id, &env.equals_zero(&env.zero), Rule::Number);
                env.zero.clone()
            }
            [term] => {
                let value = binary(&term.multiplier, "*", &term.constraint);
                theorem.have(
                    &id,
                    &env.equals_zero(&value),
                    Rule::VanishingProduct(&term.multiplier, &term.premise),
                );
                value
            }
            _ => {
                let (left, right) = terms.split_at(terms.len() / 2);
                let left = prove(theorem, env, left, next);
                let right = prove(theorem, env, right, next);
                let value = binary(&left.expression, "+", &right.expression);
                theorem.have(
                    &id,
                    &env.equals_zero(&value),
                    Rule::VanishingSum(&left.id, &right.id),
                );
                value
            }
        };
        Fact { id, expression }
    }
    prove(theorem, env, terms, &mut 0)
}

#[derive(Clone)]
struct Fact {
    id: String,
    expression: String,
}

struct PositivityReplay<'a, 'b> {
    theorem: &'a mut Theorem<'b>,
    env: &'a Environment,
    next_id: usize,
}

impl PositivityReplay<'_, '_> {
    fn weighted_squares(&mut self, squares: &[WeightedSquare]) -> Fact {
        let terms: Vec<_> = squares
            .iter()
            .map(|(weight, p)| {
                let weight = self.prove(self.env.rational(weight), Rule::Number);
                let polynomial = self.env.polynomial(p);
                let square = self.prove(format!("({polynomial} ^ 2)"), Rule::Square(&polynomial));
                self.multiply(&weight, &square)
            })
            .collect();
        self.sum(&terms)
    }

    fn sum(&mut self, terms: &[Fact]) -> Fact {
        match terms {
            [] => self.prove(self.env.zero.clone(), Rule::Number),
            [term] => Fact {
                id: term.id.clone(),
                expression: term.expression.clone(),
            },
            _ => {
                let (left, right) = terms.split_at(terms.len() / 2);
                let left = self.sum(left);
                let right = self.sum(right);
                self.prove(
                    binary(&left.expression, "+", &right.expression),
                    Rule::AddNonnegative(&left.id, &right.id),
                )
            }
        }
    }

    fn multiply(&mut self, left: &Fact, right: &Fact) -> Fact {
        self.prove(
            binary(&left.expression, "*", &right.expression),
            Rule::MulNonnegative(&left.id, &right.id),
        )
    }

    fn prove(&mut self, expression: String, rule: Rule<'_>) -> Fact {
        let id = format!("h_pos{}", self.next_id);
        self.next_id += 1;
        let proposition = self.env.nonnegative(&expression);
        self.theorem.have(&id, &proposition, rule);
        Fact { id, expression }
    }
}

fn witness(
    script: &mut Script,
    dialect: Dialect,
    proof: &RealAlgebraicWitnessCertificate,
) -> Result<(), ExportError> {
    let env = Environment::with_symbols(dialect, proof.assignments.keys().cloned());
    let vars = env.variable_names();
    let values = proof
        .assignments
        .values()
        .map(|sample| {
            let rational = match sample {
                WitnessValue::Rational(r) => r.clone(),
                WitnessValue::Algebraic(a) => a.exact_rational().ok_or(
                    ExportError::Unsupported("non-rational real-algebraic sample"),
                )?,
            };
            Ok(dialect.rational(&rational))
        })
        .collect::<Result<Vec<_>, ExportError>>()?;
    let statements: Vec<_> = proof
        .constraints
        .iter()
        .map(|(polynomial, relation)| {
            let value = env.polynomial(polynomial);
            let zero = &env.zero;
            let (left, op, right) = match relation {
                RelationOp::Eq => (&value, Relation::Eq, zero),
                RelationOp::Ne => (&value, Relation::Ne, zero),
                RelationOp::Lt => (&value, Relation::Lt, zero),
                RelationOp::Le => (&value, Relation::Le, zero),
                RelationOp::Gt => (zero, Relation::Lt, &value),
                RelationOp::Ge => (zero, Relation::Le, &value),
            };
            dialect.relation(left, op, right)
        })
        .collect();
    let goal = dialect.exists(&vars, &dialect.conjunction(&statements));
    script
        .theorem("symrs_certificate", &[], &[], &goal)
        .conclude(Rule::Witness(&values));
    Ok(())
}

struct Environment {
    dialect: Dialect,
    names: BTreeMap<Symbol, String>,
    zero: String,
}

impl Environment {
    fn new<'a>(dialect: Dialect, polynomials: impl Iterator<Item = &'a Polynomial>) -> Self {
        Self::with_symbols(
            dialect,
            polynomials.flat_map(|p| p.variables().iter().cloned()),
        )
    }

    fn with_symbols(dialect: Dialect, symbols: impl IntoIterator<Item = Symbol>) -> Self {
        let symbols: BTreeSet<_> = symbols.into_iter().collect();
        let names = symbols
            .into_iter()
            .enumerate()
            .map(|(i, symbol)| (symbol, format!("x{i}")))
            .collect();
        Self {
            dialect,
            names,
            zero: dialect.rational(&BigRational::zero()),
        }
    }

    fn rational(&self, value: &BigRational) -> String {
        self.dialect.rational(value)
    }

    fn equal(&self, left: &str, right: &str) -> String {
        self.dialect.relation(left, Relation::Eq, right)
    }

    fn nonzero(&self, expression: &str) -> String {
        self.dialect.relation(expression, Relation::Ne, &self.zero)
    }

    fn equals_zero(&self, expression: &str) -> String {
        self.equal(expression, &self.zero)
    }

    fn nonnegative(&self, expression: &str) -> String {
        self.dialect.relation(&self.zero, Relation::Le, expression)
    }

    fn variable_name(&self, symbol: &Symbol) -> &str {
        &self.names[symbol]
    }

    fn variable_names(&self) -> Vec<String> {
        self.names.values().cloned().collect()
    }

    fn polynomial(&self, polynomial: &Polynomial) -> String {
        let terms: Vec<_> = polynomial
            .terms()
            .map(|(powers, coefficient)| {
                let monomial = powers
                    .iter()
                    .zip(polynomial.variables())
                    .filter(|(exponent, _)| **exponent != 0)
                    .map(|(&exponent, symbol)| {
                        let variable = self.variable_name(symbol);
                        if exponent == 1 {
                            variable.to_owned()
                        } else {
                            format!("({variable} ^ {exponent})")
                        }
                    })
                    .reduce(|product, factor| binary(&product, "*", &factor));
                match monomial {
                    Some(product) if coefficient.is_one() => product,
                    Some(product) => binary(&self.rational(coefficient), "*", &product),
                    None => self.rational(coefficient),
                }
            })
            .collect();
        self.sum(&terms)
    }

    fn sum(&self, terms: &[String]) -> String {
        match terms {
            [] => self.zero.clone(),
            [term] => term.clone(),
            _ => {
                let (left, right) = terms.split_at(terms.len() / 2);
                binary(&self.sum(left), "+", &self.sum(right))
            }
        }
    }
}

fn binary(left: &str, op: &str, right: &str) -> String {
    format!("({left} {op} {right})")
}

#[cfg(test)]
mod tests;
