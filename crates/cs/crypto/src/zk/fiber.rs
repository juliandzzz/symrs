use std::borrow::Cow;

use symrs_algebra::modular::finite_field::PrimeField;

use crate::boolean_gb::{
    FqGroebnerBasis, FqPolynomial, GroebnerError, WorkBudget, validate_variable_count,
};

use super::WitnessMultiplicity;

pub(super) struct FieldFiber {
    field: PrimeField,
    variables: usize,
}

impl FieldFiber {
    pub(super) fn new(field: PrimeField, variables: usize) -> Result<Self, GroebnerError> {
        validate_variable_count(variables)?;
        Ok(Self { field, variables })
    }

    pub(super) fn classify(
        &self,
        mut generators: Vec<FqPolynomial>,
        work: &mut WorkBudget,
        mut witness: impl FnMut(&[u64], &mut WorkBudget) -> Result<Vec<u64>, GroebnerError>,
    ) -> Result<WitnessMultiplicity, GroebnerError> {
        for variable in 0..self.variables {
            work.charge(2)?;
            generators.push(self.polynomial([
                (self.power(variable, self.field.characteristic()), 1),
                (self.power(variable, 1), self.field.negate(1)),
            ]));
        }
        let basis =
            FqGroebnerBasis::compute_with_budget(self.field, self.variables, &generators, work)?;
        if basis.is_unit() {
            return Ok(WitnessMultiplicity::NoWitness);
        }

        // The field equations make the coordinate ring a product of copies of F_p.
        // A nonpivot xᵢ cannot equal a constant on the fiber; all linear pivots
        // leave only the constant standard monomial and certify a singleton.
        let varying = self.varying_coordinate(&basis, work)?;
        let first = self.find_point(&basis, varying, work)?;
        let first_witness = witness(&first, work)?;
        let Some(variable) = varying else {
            return Ok(WitnessMultiplicity::Unique {
                witness: first_witness,
            });
        };

        let different = self.coordinate_equation(variable, first[variable]);
        let branch = basis.with_disequation(&different, work)?;
        let varying = self.varying_coordinate(&branch, work)?;
        let second = self.find_point(&branch, varying, work)?;
        let second_witness = witness(&second, work)?;
        assert_ne!(
            first_witness, second_witness,
            "second branch must differ from the first point"
        );
        Ok(WitnessMultiplicity::Underconstrained {
            first: first_witness,
            second: second_witness,
        })
    }

    pub(super) const fn field(&self) -> PrimeField {
        self.field
    }

    pub(super) fn function_power(&self, left: u64, right: u64) -> u64 {
        let sum = u128::from(left) + u128::from(right);
        if sum == 0 {
            return 0;
        }
        // Reduce modulo x^p - x without conflating positive powers with x^0.
        let period = u128::from(self.field.characteristic() - 1);
        (1 + (sum - 1) % period) as u64
    }

    pub(super) fn exponents(&self) -> Vec<u64> {
        vec![0; self.variables]
    }

    pub(super) fn polynomial(
        &self,
        terms: impl IntoIterator<Item = (Vec<u64>, u64)>,
    ) -> FqPolynomial {
        FqPolynomial::new(self.field, self.variables, terms)
            .expect("fiber powers use the fiber ring")
    }

    fn varying_coordinate(
        &self,
        basis: &FqGroebnerBasis,
        work: &mut WorkBudget,
    ) -> Result<Option<usize>, GroebnerError> {
        assert!(
            !basis.is_unit(),
            "empty fibers have no coordinates to classify"
        );
        let mut pivots = vec![false; self.variables];
        for polynomial in basis.polynomials() {
            work.charge(1)?;
            let (leading, _) = polynomial.terms().next().expect("nonzero basis row");
            let mut active = leading.iter().enumerate().filter(|&(_, &power)| power != 0);
            if let Some((variable, &1)) = active.next()
                && active.next().is_none()
            {
                pivots[variable] = true;
            }
        }
        Ok(pivots.into_iter().position(|pivot| !pivot))
    }

    fn find_point(
        &self,
        basis: &FqGroebnerBasis,
        mut varying: Option<usize>,
        work: &mut WorkBudget,
    ) -> Result<Vec<u64>, GroebnerError> {
        let mut basis = Cow::Borrowed(basis);
        while let Some(variable) = varying {
            let branch = self.nonempty_branch(&basis, variable, work)?;
            varying = self.varying_coordinate(&branch, work)?;
            basis = Cow::Owned(branch);
        }
        (0..self.variables)
            .map(|variable| {
                work.charge(1)?;
                let polynomial = self.polynomial([(self.power(variable, 1), 1)]);
                let normal = basis.reduce_with_budget(&polynomial, work)?;
                let mut terms = normal.terms();
                let Some((powers, value)) = terms.next() else {
                    return Ok(0);
                };
                assert!(
                    powers.iter().all(|&power| power == 0) && terms.next().is_none(),
                    "singleton fiber has constant normal forms"
                );
                Ok(value)
            })
            .collect()
    }

    fn nonempty_branch(
        &self,
        basis: &FqGroebnerBasis,
        variable: usize,
        work: &mut WorkBudget,
    ) -> Result<FqGroebnerBasis, GroebnerError> {
        for value in 0..self.field.characteristic() {
            work.charge(1)?;
            let branch = basis.with_equation(self.coordinate_equation(variable, value), work)?;
            if !branch.is_unit() {
                return Ok(branch);
            }
        }
        unreachable!("a varying coordinate has at least two feasible field values")
    }

    fn coordinate_equation(&self, variable: usize, value: u64) -> FqPolynomial {
        self.polynomial([
            (self.power(variable, 1), 1),
            (self.exponents(), self.field.negate(value)),
        ])
    }

    fn power(&self, variable: usize, exponent: u64) -> Vec<u64> {
        let mut powers = self.exponents();
        powers[variable] = exponent;
        powers
    }
}
