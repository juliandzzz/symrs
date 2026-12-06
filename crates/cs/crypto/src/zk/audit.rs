use symrs_algebra::modular::finite_field::PrimeField;

use crate::boolean_gb::{FqPolynomial, GroebnerError, GroebnerLimits, WorkBudget};

use super::fiber::FieldFiber;
use super::{R1csConstraint, R1csSystem, WitnessMultiplicity, ZkError, validate_wire};

pub(super) fn classify(
    system: &R1csSystem,
    fixed: &[(usize, u64)],
    limits: GroebnerLimits,
) -> Result<WitnessMultiplicity, ZkError> {
    let mut work = WorkBudget::new(limits);
    let wires = FixedWires::new(system, fixed, &mut work)?;
    let ring = FieldFiber::new(system.field, wires.variables)?;
    let generators = wires.equations(&ring, system, &mut work)?;
    Ok(ring.classify(generators, &mut work, |point, work| {
        wires.witness(system, point, work)
    })?)
}

#[derive(Clone, Copy)]
enum Coordinate {
    Fixed(u64),
    Free(usize),
}

struct FixedWires {
    field: PrimeField,
    variables: usize,
    coordinates: Vec<Coordinate>,
}

impl FixedWires {
    fn new(
        system: &R1csSystem,
        fixed: &[(usize, u64)],
        work: &mut WorkBudget,
    ) -> Result<Self, ZkError> {
        work.charge(system.wire_count)?;
        work.charge(fixed.len())?;
        let mut assignments = vec![None; system.wire_count];
        assignments[0] = Some(1);
        for &(wire, value) in fixed {
            validate_wire(system.wire_count, wire)?;
            if wire == 0 {
                return Err(ZkError::FixedConstantWire);
            }
            if assignments[wire]
                .replace(system.field.normalize(value))
                .is_some()
            {
                return Err(ZkError::DuplicateFixedWire { wire });
            }
        }
        let mut variables = 0;
        let coordinates = assignments
            .into_iter()
            .map(|assignment| match assignment {
                Some(value) => Coordinate::Fixed(value),
                None => {
                    let index = variables;
                    variables += 1;
                    Coordinate::Free(index)
                }
            })
            .collect();
        Ok(Self {
            field: system.field,
            variables,
            coordinates,
        })
    }

    fn equations(
        &self,
        ring: &FieldFiber,
        system: &R1csSystem,
        work: &mut WorkBudget,
    ) -> Result<Vec<FqPolynomial>, GroebnerError> {
        work.charge(system.constraints.len())?;
        let mut generators = Vec::with_capacity(system.constraints.len());
        for constraint in &system.constraints {
            generators.push(self.constraint_polynomial(ring, constraint, work)?);
        }
        Ok(generators)
    }

    fn constraint_polynomial(
        &self,
        ring: &FieldFiber,
        constraint: &R1csConstraint,
        work: &mut WorkBudget,
    ) -> Result<FqPolynomial, GroebnerError> {
        let [left, right, output] = constraint.forms.each_ref();
        work.charge(left.len())?;
        let mut terms = Vec::new();
        for &(a, ca) in left {
            work.charge(right.len())?;
            for &(b, cb) in right {
                terms.push(self.substituted_term([a, b], self.field.multiply(ca, cb)));
            }
        }
        work.charge(output.len())?;
        for &(wire, coefficient) in output {
            terms.push(self.substituted_term([wire], self.field.negate(coefficient)));
        }
        Ok(ring.polynomial(terms))
    }

    fn substituted_term(
        &self,
        wires: impl IntoIterator<Item = usize>,
        mut coefficient: u64,
    ) -> (Vec<u64>, u64) {
        let mut powers = vec![0; self.variables];
        for wire in wires {
            match self.coordinates[wire] {
                Coordinate::Free(index) => powers[index] += 1,
                Coordinate::Fixed(value) => coefficient = self.field.multiply(coefficient, value),
            }
        }
        (powers, coefficient)
    }

    fn witness(
        &self,
        system: &R1csSystem,
        point: &[u64],
        work: &mut WorkBudget,
    ) -> Result<Vec<u64>, GroebnerError> {
        work.charge(self.coordinates.len())?;
        let witness: Vec<_> = self
            .coordinates
            .iter()
            .map(|coordinate| match *coordinate {
                Coordinate::Fixed(value) => value,
                Coordinate::Free(index) => point[index],
            })
            .collect();
        work.charge(system.constraints.len())?;
        for constraint in &system.constraints {
            for form in &constraint.forms {
                work.charge(form.len())?;
            }
        }
        assert!(
            system.satisfies_constraints(&witness),
            "basis point failed the original R1CS"
        );
        Ok(witness)
    }
}
