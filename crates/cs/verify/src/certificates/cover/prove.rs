use symrs::math::real_geometry::calc::cover::Cover;
use symrs::math::real_geometry::formula::{PolyConstraint, RelationOp};
use symrs::{Polynomial, RealAlgebraic, Symbol};

use super::{
    Atom, Branch, CellCover, EXACT, InvalidWitness, Kernel, Point, Rational, Result, Sample,
    SparsePolynomial, Step, encode, holds,
};
use crate::nlsat::NlsatLimits;

impl CellCover {
    /// Construct a refutation, lifting in the given variable order. `None`
    /// means an exact satisfying sample was found. Kernel errors propagate.
    pub fn prove(variables: &[Symbol], constraints: &[PolyConstraint]) -> Result<Option<Self>> {
        symrs_core::check_cancelled()?;
        super::super::sparse::variable_slots(variables)?;
        let mut atoms = Vec::new();
        let mut stages = vec![Vec::new(); variables.len()];
        let mut constant_conflict = None;
        for (index, atom) in constraints.iter().enumerate() {
            symrs_core::check_cancelled()?;
            let polynomial = SparsePolynomial::from_polynomial(atom.polynomial(), variables)?;
            atoms.push(Atom(polynomial, atom.clone().into_parts().1));
            let symbols = atom.polynomial().variables();
            if let Some(level) = variables
                .iter()
                .rposition(|v| symbols.binary_search(v).is_ok())
            {
                stages[level].push(index);
            } else if !holds(atom, &[])? {
                constant_conflict = Some(index);
            }
        }
        let steps = if let Some(atom) = constant_conflict {
            vec![Step::Conflict { atom }]
        } else if let Some(steps) = search(variables, constraints, &stages)? {
            steps
        } else {
            return Ok(None);
        };
        Ok(Some(Self {
            constraints: atoms,
            steps,
        }))
    }
}

#[derive(Default)]
struct Stage {
    excluded: Cover<()>,
    cells: Vec<Branch>,
    support: Vec<Polynomial>,
}

fn search(
    variables: &[Symbol],
    atoms: &[PolyConstraint],
    stages: &[Vec<usize>],
) -> Result<Option<Vec<Step>>> {
    let mut kernel = Kernel::default();
    let mut steps = Vec::new();
    let mut stack = Vec::<Stage>::new();
    let mut point = Vec::new();
    while let Some(axis) = variables.get(point.len()) {
        symrs_core::check_cancelled()?;
        let level = point.len();
        if stack.len() == level {
            stack.push(Stage::default());
        }
        let (step, support) = if let Some(sample) = stack[level].excluded.sample(EXACT)? {
            point.push((axis.clone(), sample));
            let Some(atom) = conflict(&stages[level], atoms, &point)? else {
                continue;
            };
            (
                Step::Conflict { atom },
                vec![atoms[atom].polynomial().clone()],
            )
        } else {
            let stage = stack.pop().expect("active covering stage");
            let lower = kernel.project(&stage.support, axis, &point)?;
            let projection = encode(&lower, variables)?;
            (
                Step::Cover {
                    projection,
                    cells: stage.cells,
                },
                lower,
            )
        };
        let premise = steps.len();
        steps.push(step);
        let Some(parent) = stack.last_mut() else {
            return Ok(Some(steps));
        };
        let signs = support
            .iter()
            .map(|p| sign(p, &point))
            .collect::<Result<_>>()?;
        let (variable, sample) = point.pop().expect("assigned parent coordinate");
        let cell = kernel.cell(&support, &variable, &point, &sample)?;
        parent.excluded.ban(cell, (), EXACT)?;
        parent.support.extend(support);
        parent.cells.push(Branch {
            premise,
            sample: kernel.encode_sample(&sample)?,
            signs,
        });
    }
    Ok(None)
}

fn conflict(stage: &[usize], atoms: &[PolyConstraint], point: &Point) -> Result<Option<usize>> {
    for &index in stage {
        symrs_core::check_cancelled()?;
        if !holds(&atoms[index], point)? {
            return Ok(Some(index));
        }
    }
    Ok(None)
}

fn sign(p: &Polynomial, point: &Point) -> Result<i32> {
    if holds(&PolyConstraint::new(p.clone(), RelationOp::Eq), point)? {
        return Ok(0);
    }
    if holds(&PolyConstraint::new(p.clone(), RelationOp::Lt), point)? {
        return Ok(-1);
    }
    Ok(1)
}

impl Kernel {
    fn encode_sample(&mut self, value: &RealAlgebraic) -> Result<Sample> {
        if let Some(q) = value.exact_rational() {
            return Ok(Sample::Rational(Rational(q)));
        }
        let p = value.defining_polynomial();
        let [axis] = p.variables() else {
            return Err(InvalidWitness("expected univariate sample polynomial"));
        };
        let candidates = self.fibers.roots(p, axis, &[], NlsatLimits::unbounded())?;
        for (root, candidate) in candidates.iter().enumerate() {
            symrs_core::check_cancelled()?;
            if candidate.compare_with_limits(value, EXACT)?.is_eq() {
                let polynomial = SparsePolynomial::from_polynomial(p, p.variables())?;
                return Ok(Sample::Root { polynomial, root });
            }
        }
        Err(InvalidWitness("sample missing from defining roots"))
    }
}
