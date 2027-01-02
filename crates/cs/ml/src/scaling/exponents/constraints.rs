use std::num::NonZeroUsize;

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::math::{
    LinearProgramError, LinearProgramLimits, LinearProgramOutcome, LinearProgramResource,
    StandardFormLinearProgram,
};

use super::{
    AbcAnalysis, AbcError, AbcExponent, AbcGoal, AbcParameters, HiddenScales, LayerExponents,
    ReadoutScales, WeightMatrix, normalize,
};

#[derive(Clone, Copy)]
struct ExponentLayout {
    depth: usize,
    free_columns: usize,
}

struct WidthForms {
    hidden: Vec<HiddenForms>,
    initial_readout: DecayForm,
    direct_readout: DecayForm,
}

struct HiddenForms {
    initialization: DecayForm,
    via_initial_readout: UpdatePath,
    via_updated_readout: UpdatePath,
}

struct UpdatePath {
    hidden: DecayForm,
    readout: DecayForm,
}

struct DecayForm {
    terms: Vec<(AbcExponent, i32)>,
    offset: BigRational,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Relation {
    Equal,
    AtLeast,
    Greater,
}

struct Bound<'a> {
    decay: &'a DecayForm,
    relation: Relation,
    target: BigRational,
}

pub(super) fn analyze(params: &AbcParameters) -> AbcAnalysis {
    let forms = WidthForms::new(params.hidden_depth().get());
    let eval = |decay: &DecayForm| decay.evaluate(params);
    AbcAnalysis {
        hidden: forms
            .hidden
            .iter()
            .map(|layer| HiddenScales {
                initial_preactivation: eval(&layer.initialization),
                direct_update: eval(&layer.via_initial_readout.hidden)
                    .min(eval(&layer.via_updated_readout.hidden)),
            })
            .collect(),
        readout: ReadoutScales {
            initial_rms: eval(&forms.initial_readout),
            direct_update: eval(&forms.direct_readout),
            feature_update: forms
                .paths()
                .map(|path| eval(&path.readout))
                .min()
                .expect("abc MLP has hidden layers"),
        },
    }
}

pub(super) fn solve(
    depth: NonZeroUsize,
    goal: AbcGoal,
    pins: &[(AbcExponent, BigRational)],
    limits: LinearProgramLimits,
) -> Result<Option<AbcParameters>, AbcError> {
    use Relation::{AtLeast, Equal, Greater};

    let depth = depth.get();
    let free_columns = depth
        .checked_mul(4)
        .and_then(|n| n.checked_add(6))
        .filter(|&n| n <= limits.max_variables)
        .ok_or_else(|| resource(LinearProgramResource::Variables, limits.max_variables))?;
    let layout = ExponentLayout {
        depth,
        free_columns,
    };
    let base_rows = depth
        .checked_mul(5)
        .and_then(|n| n.checked_add(2))
        .and_then(|n| n.checked_add(pins.len()))
        .ok_or_else(|| resource(LinearProgramResource::Constraints, limits.max_constraints))?;
    check_shape(base_rows, free_columns, limits)?;

    let forms = WidthForms::new(depth);
    let pin_forms = pins
        .iter()
        .map(|(exponent, value)| match *exponent {
            AbcExponent::Multiplier(WeightMatrix::Hidden(index))
            | AbcExponent::InitializationStd(WeightMatrix::Hidden(index))
                if index >= depth =>
            {
                Err(AbcError::HiddenLayer(index))
            }
            _ => Ok((
                DecayForm::new(vec![(*exponent, 1)], integer(0)),
                normalize(*exponent, value)?,
            )),
        })
        .collect::<Result<Vec<_>, _>>()?;

    let mut base = Vec::with_capacity(base_rows);
    base.extend(
        forms
            .hidden
            .iter()
            .map(|layer| layer.initialization.bound(Equal)),
    );
    base.push(forms.initial_readout.bound(AtLeast));
    base.push(forms.direct_readout.bound(AtLeast));
    for path in forms.paths() {
        base.push(path.hidden.bound(AtLeast));
        base.push(path.readout.bound(AtLeast));
    }
    base.extend(pin_forms.iter().map(|(decay, target)| Bound {
        decay,
        relation: Equal,
        target: target.clone(),
    }));

    match goal {
        AbcGoal::Stable => solve_cell(&base, &[], layout, limits),
        AbcGoal::FrozenOutput => {
            base.push(forms.direct_readout.bound(Greater));
            base.extend(forms.paths().map(|path| path.readout.bound(Greater)));
            solve_cell(&base, &[], layout, limits)
        }
        AbcGoal::Kernel => {
            base.extend(forms.paths().map(|path| path.hidden.bound(Greater)));
            let readout_faces = std::iter::once(&forms.direct_readout)
                .chain(forms.paths().map(|path| &path.readout));
            for face in readout_faces {
                if let Some(params) = solve_cell(&base, &[face.bound(Equal)], layout, limits)? {
                    return Ok(Some(params));
                }
            }
            Ok(None)
        }
        AbcGoal::FeatureLearning => {
            // On r = 0, the feature-mediated readout face is exactly S = 1.
            for path in forms.paths() {
                for readout_face in [
                    forms.direct_readout.bound(Equal),
                    forms.initial_readout.at_half(),
                ] {
                    let faces = [path.hidden.bound(Equal), readout_face];
                    if let Some(params) = solve_cell(&base, &faces, layout, limits)? {
                        return Ok(Some(params));
                    }
                }
            }
            Ok(None)
        }
        AbcGoal::MaximalUpdate => {
            // Maximal readout and maximal hidden updates force S = G = 1.
            base.push(forms.direct_readout.bound(Equal));
            base.push(forms.initial_readout.at_half());
            base.extend(
                forms
                    .hidden
                    .iter()
                    .map(|layer| layer.via_initial_readout.hidden.bound(Equal)),
            );
            solve_cell(&base, &[], layout, limits)
        }
    }
}

/// In any fixed cell, free exponents are differences of two nonnegative
/// variables. A single margin `0 <= t <= 1` is maximized when strict
/// inequalities are present: a feasible strict point exists iff `t > 0`.
fn solve_cell(
    base: &[Bound<'_>],
    faces: &[Bound<'_>],
    layout: ExponentLayout,
    limits: LinearProgramLimits,
) -> Result<Option<AbcParameters>, AbcError> {
    let ExponentLayout {
        depth,
        free_columns,
    } = layout;
    let bounds = || base.iter().chain(faces);
    let strict = bounds().any(|bound| bound.relation == Relation::Greater);
    let slack = bounds()
        .filter(|bound| bound.relation != Relation::Equal)
        .count();
    let columns = free_columns
        .checked_add(slack)
        .and_then(|n| n.checked_add(2 * usize::from(strict)))
        .ok_or_else(|| resource(LinearProgramResource::Variables, limits.max_variables))?;
    let rows = base
        .len()
        .checked_add(faces.len())
        .and_then(|n| n.checked_add(usize::from(strict)))
        .ok_or_else(|| resource(LinearProgramResource::Constraints, limits.max_constraints))?;
    check_shape(rows, columns, limits)?;
    let mut matrix = Vec::with_capacity(rows);
    let mut rhs = Vec::with_capacity(rows);
    let mut objective = vec![BigRational::zero(); columns];
    let mut slack_column = free_columns;
    let margin_column = free_columns + slack;
    for bound in bounds() {
        let mut row = vec![BigRational::zero(); columns];
        for &(exponent, coefficient) in &bound.decay.terms {
            let column = 2 * exponent_index(exponent, depth);
            row[column] += integer(coefficient);
            row[column + 1] -= integer(coefficient);
        }
        if bound.relation != Relation::Equal {
            row[slack_column] = -BigRational::one();
            slack_column += 1;
        }
        if bound.relation == Relation::Greater {
            row[margin_column] = -BigRational::one();
        }
        matrix.push(row);
        rhs.push(&bound.target - &bound.decay.offset);
    }
    if strict {
        objective[margin_column] = BigRational::one();
        let mut cap = vec![BigRational::zero(); columns];
        cap[margin_column] = BigRational::one();
        cap[margin_column + 1] = BigRational::one();
        matrix.push(cap);
        rhs.push(BigRational::one());
    }
    match StandardFormLinearProgram::new(matrix, rhs, objective)?.solve_with_limits(limits)? {
        LinearProgramOutcome::Optimal(cert) if !strict || cert.objective_value.is_positive() => {
            Ok(Some(layout.decode(&cert.primal)))
        }
        LinearProgramOutcome::Optimal(_) | LinearProgramOutcome::Infeasible(_) => Ok(None),
        LinearProgramOutcome::Unbounded(_) => Err(LinearProgramError::InvariantViolation(
            "abc feasibility objective is bounded by construction",
        )
        .into()),
    }
}

fn check_shape(rows: usize, columns: usize, limits: LinearProgramLimits) -> Result<(), AbcError> {
    if columns > limits.max_variables {
        return Err(resource(
            LinearProgramResource::Variables,
            limits.max_variables,
        ));
    }
    if rows > limits.max_constraints {
        return Err(resource(
            LinearProgramResource::Constraints,
            limits.max_constraints,
        ));
    }
    let cells = columns
        .checked_add(rows)
        .and_then(|n| n.checked_add(1))
        .and_then(|n| n.checked_mul(rows));
    if cells.is_none_or(|n| n > limits.max_tableau_cells) {
        return Err(resource(
            LinearProgramResource::TableauCells,
            limits.max_tableau_cells,
        ));
    }
    Ok(())
}

impl WidthForms {
    fn new(depth: usize) -> Self {
        use WeightMatrix::{Hidden, Readout};

        let half = BigRational::new(1.into(), 2.into());
        let s = DecayForm::initialization(Readout);
        let g = DecayForm::step(Readout);
        let initial_readout = s.shifted(-&half);
        let direct_readout = g.shifted(integer(-1));
        let hidden = (0..depth)
            .map(|index| {
                // Centered initialization sums at square-root fan-in; an SGD
                // outer-product update contracts at full fan-in.
                let fan = i32::from(index != 0);
                let initialization =
                    DecayForm::initialization(Hidden(index)).shifted(-&half * integer(fan));
                let step = DecayForm::step(Hidden(index)).shifted(integer(-fan));
                let path = |seed: &DecayForm| {
                    let hidden = step.plus(seed);
                    let readout = s.plus(&hidden).shifted(integer(-1));
                    UpdatePath { hidden, readout }
                };
                HiddenForms {
                    initialization,
                    via_initial_readout: path(&s),
                    via_updated_readout: path(&g),
                }
            })
            .collect();
        Self {
            hidden,
            initial_readout,
            direct_readout,
        }
    }

    fn paths(&self) -> impl Iterator<Item = &UpdatePath> {
        self.hidden
            .iter()
            .flat_map(|layer| [&layer.via_initial_readout, &layer.via_updated_readout])
    }
}

impl DecayForm {
    fn new(terms: Vec<(AbcExponent, i32)>, offset: BigRational) -> Self {
        Self { terms, offset }
    }

    fn initialization(matrix: WeightMatrix) -> Self {
        Self::new(
            vec![
                (AbcExponent::Multiplier(matrix), 1),
                (AbcExponent::InitializationStd(matrix), 1),
            ],
            integer(0),
        )
    }

    fn step(matrix: WeightMatrix) -> Self {
        Self::new(
            vec![
                (AbcExponent::Multiplier(matrix), 2),
                (AbcExponent::LearningRate, 1),
            ],
            integer(0),
        )
    }

    fn shifted(&self, shift: BigRational) -> Self {
        Self::new(self.terms.clone(), &self.offset + shift)
    }

    fn plus(&self, other: &Self) -> Self {
        Self::new(
            self.terms.iter().chain(&other.terms).copied().collect(),
            &self.offset + &other.offset,
        )
    }

    fn evaluate(&self, params: &AbcParameters) -> BigRational {
        self.terms
            .iter()
            .fold(self.offset.clone(), |sum, &(exponent, coefficient)| {
                sum + params.exponent(exponent).expect("valid abc model exponent")
                    * integer(coefficient)
            })
    }

    fn bound(&self, relation: Relation) -> Bound<'_> {
        Bound {
            decay: self,
            relation,
            target: integer(0),
        }
    }

    fn at_half(&self) -> Bound<'_> {
        Bound {
            decay: self,
            relation: Relation::Equal,
            target: BigRational::new(1.into(), 2.into()),
        }
    }
}

impl ExponentLayout {
    fn decode(self, primal: &[BigRational]) -> AbcParameters {
        let value = |exponent| {
            let column = 2 * exponent_index(exponent, self.depth);
            &primal[column] - &primal[column + 1]
        };
        let layer = |matrix| LayerExponents {
            multiplier: value(AbcExponent::Multiplier(matrix)),
            initialization_std: value(AbcExponent::InitializationStd(matrix)),
        };
        AbcParameters {
            hidden: (0..self.depth)
                .map(|i| layer(WeightMatrix::Hidden(i)))
                .collect(),
            readout: layer(WeightMatrix::Readout),
            learning_rate: value(AbcExponent::LearningRate),
        }
    }
}

fn exponent_index(exponent: AbcExponent, depth: usize) -> usize {
    let index = |matrix| match matrix {
        WeightMatrix::Hidden(index) => index,
        WeightMatrix::Readout => depth,
    };
    match exponent {
        AbcExponent::Multiplier(matrix) => 2 * index(matrix),
        AbcExponent::InitializationStd(matrix) => 2 * index(matrix) + 1,
        AbcExponent::LearningRate => 2 * (depth + 1),
    }
}

fn resource(resource: LinearProgramResource, limit: usize) -> AbcError {
    LinearProgramError::ResourceLimit {
        resource,
        limit: u64::try_from(limit).unwrap_or(u64::MAX),
    }
    .into()
}

fn integer(value: i32) -> BigRational {
    BigRational::from_integer(value.into())
}
