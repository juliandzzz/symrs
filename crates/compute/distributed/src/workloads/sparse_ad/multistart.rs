//! Rank-local NLP solves with a deterministic tree reduction of winners.

use std::{borrow::Cow, collections::BTreeMap};

use symrs_core::{Expr, Symbol};
use symrs_sparse_ad::{
    kkt::NlpProblem,
    nlp::{KktResiduals, NlpOptions, NlpSolution, NlpStatus, solve},
};

use super::workload_error;
use crate::coordination::prepare_on_each_rank;
use crate::scheduler::{Reduction, ScheduleOptions, distributed_map_reduce};
use crate::wire::{Codec, WireCodec, WireError, WireReader, WireWriter};
use crate::{Communicator, DistError, Result};

const SETUP_KIND: u16 = 0x420;
const START_KIND: u16 = 0x421;
const WINNER_KIND: u16 = 0x422;

/// Winning local solution and its zero-based index in the root’s starts.
#[derive(Clone, Debug)]
pub struct MultiStartSolution {
    pub start_index: usize,
    pub solution: NlpSolution,
}

/// Finds the lowest-objective converged solution among independent starts.
///
/// Call collectively. Rank zero supplies the problem, starts, fixed parameters and
/// solver options. With either scheduling mode, each rank owns a balanced
/// contiguous range of starts and evaluates sufficiently large local chunks with
/// Rayon. Only rank zero receives the winner, or `None` for empty input or if no
/// start converges. Workers always return `None` on success.
///
/// A candidate must attain [`NlpStatus::Converged`], ensuring finite evaluation
/// and equality and inequality feasibility within the solver’s KKT tolerance.
/// Infeasible *initial* points can still converge. Exact objective ties (including
/// differently signed zeros) go to the lowest original start index. Convergence
/// is not a certificate of a local or global minimum.
///
/// # Errors
/// Solver errors (including malformed starts or out-of-domain initial evaluations)
/// and codec failures are collective when the transport remains intact. An
/// unsuccessful solver termination is not an error and does not compete.
pub fn distributed_nlp_multistart(
    comm: &(impl Communicator + ?Sized),
    problem: &NlpProblem,
    starts: &[Vec<f64>],
    parameters: &BTreeMap<Symbol, f64>,
    options: &NlpOptions,
    schedule: &ScheduleOptions,
) -> Result<Option<MultiStartSolution>> {
    let setup = prepare_on_each_rank(
        comm,
        || encode_setup(problem, parameters, options),
        decode_setup,
    )?;
    let starts: Vec<_> = if comm.rank() == 0 {
        starts
            .iter()
            .enumerate()
            .map(|(index, point)| (index, Cow::Borrowed(point)))
            .collect()
    } else {
        Vec::new()
    };
    distributed_map_reduce(
        comm,
        &starts,
        Codec::new(encode_start, decode_start),
        |(index, point)| solve_candidate(&setup, *index, point),
        Reduction::new(
            Codec::new(encode_winner, decode_winner),
            || None,
            |left, right| Ok(choose_best(left, right)),
        ),
        schedule,
    )
    .map(Option::flatten)
}

fn solve_candidate(
    setup: &NlpSetup,
    index: usize,
    point: &[f64],
) -> Result<Option<MultiStartSolution>> {
    let solution = solve(&setup.problem, point, &setup.parameters, &setup.options)
        .map_err(|error| DistError::Workload(format!("NLP start {index}: {error}")))?;
    if solution.status != NlpStatus::Converged {
        return Ok(None);
    }
    if !valid_numeric_solution(&solution)
        || residual_norms(solution.residuals)
            .into_iter()
            .any(|norm| norm > setup.options.tolerance)
    {
        return Err(DistError::Workload(format!(
            "NLP start {index}: invalid converged solution"
        )));
    }
    Ok(Some(MultiStartSolution {
        start_index: index,
        solution,
    }))
}

fn choose_best(
    left: Option<MultiStartSolution>,
    right: Option<MultiStartSolution>,
) -> Option<MultiStartSolution> {
    match (left, right) {
        (Some(left), Some(right)) => {
            let lhs = left.solution.objective;
            let rhs = right.solution.objective;
            if lhs < rhs || (lhs == rhs && left.start_index <= right.start_index) {
                Some(left)
            } else {
                Some(right)
            }
        }
        (winner, None) | (None, winner) => winner,
    }
}

struct NlpSetup {
    problem: NlpProblem,
    parameters: BTreeMap<Symbol, f64>,
    options: NlpOptions,
}

fn encode_setup(
    problem: &NlpProblem,
    parameters: &BTreeMap<Symbol, f64>,
    options: &NlpOptions,
) -> Result<Vec<u8>> {
    let mut frame = WireWriter::new(SETUP_KIND);
    write_value(&mut frame, &problem.variables().to_vec())?;
    write_value(&mut frame, problem.objective())?;
    write_value(&mut frame, &problem.equalities().to_vec())?;
    write_value(&mut frame, &problem.inequalities().to_vec())?;
    write_value(&mut frame, parameters)?;
    frame.put_f64(options.tolerance)?;
    frame.put_u64(options.max_iterations as u64)?;
    Ok(frame.finish())
}

fn decode_setup(bytes: &[u8]) -> Result<NlpSetup> {
    let mut frame = WireReader::new(SETUP_KIND, bytes)?;
    let variables = read_value::<Vec<Symbol>>(&mut frame)?;
    let objective = read_value::<Expr>(&mut frame)?;
    let equalities = read_value::<Vec<Expr>>(&mut frame)?;
    let inequalities = read_value::<Vec<Expr>>(&mut frame)?;
    let parameters = read_value::<BTreeMap<Symbol, f64>>(&mut frame)?;
    let tolerance = frame.get_f64()?;
    let max_iterations = read_index(&mut frame)?;
    frame.finish()?;
    let problem =
        NlpProblem::new(variables, objective, equalities, inequalities).map_err(workload_error)?;
    Ok(NlpSetup {
        problem,
        parameters,
        options: NlpOptions {
            tolerance,
            max_iterations,
        },
    })
}

type IndexedStart<'a> = (usize, Cow<'a, Vec<f64>>);

fn encode_start((index, point): &IndexedStart<'_>) -> Result<Vec<u8>> {
    let mut frame = WireWriter::new(START_KIND);
    frame.put_u64(*index as u64)?;
    write_value(&mut frame, point.as_ref())?;
    Ok(frame.finish())
}

fn decode_start<'a>(bytes: &[u8]) -> Result<IndexedStart<'a>> {
    let mut frame = WireReader::new(START_KIND, bytes)?;
    let index = read_index(&mut frame)?;
    let point = read_value(&mut frame)?;
    frame.finish()?;
    Ok((index, Cow::Owned(point)))
}

fn encode_winner(winner: &Option<MultiStartSolution>) -> Result<Vec<u8>> {
    let mut frame = WireWriter::new(WINNER_KIND);
    frame.put_u8(u8::from(winner.is_some()))?;
    if let Some(MultiStartSolution {
        start_index,
        solution,
    }) = winner
    {
        frame.put_u64(*start_index as u64)?;
        frame.put_f64(solution.objective)?;
        frame.put_u64(solution.iterations as u64)?;
        for norm in residual_norms(solution.residuals) {
            frame.put_f64(norm)?;
        }
        for vector in [
            &solution.primal,
            &solution.equality_multipliers,
            &solution.inequality_multipliers,
            &solution.slacks,
        ] {
            write_value(&mut frame, vector)?;
        }
    }
    Ok(frame.finish())
}

fn decode_winner(bytes: &[u8]) -> Result<Option<MultiStartSolution>> {
    let mut frame = WireReader::new(WINNER_KIND, bytes)?;
    let winner = match frame.get_u8()? {
        0 => None,
        1 => Some(MultiStartSolution {
            start_index: read_index(&mut frame)?,
            solution: NlpSolution {
                status: NlpStatus::Converged,
                objective: frame.get_f64()?,
                iterations: read_index(&mut frame)?,
                residuals: KktResiduals {
                    stationarity: frame.get_f64()?,
                    equality: frame.get_f64()?,
                    inequality: frame.get_f64()?,
                    complementarity: frame.get_f64()?,
                },
                primal: read_value(&mut frame)?,
                equality_multipliers: read_value(&mut frame)?,
                inequality_multipliers: read_value(&mut frame)?,
                slacks: read_value(&mut frame)?,
            },
        }),
        _ => return Err(WireError::InvalidValue("invalid NLP winner tag").into()),
    };
    frame.finish()?;
    if let Some(winner) = &winner
        && !valid_numeric_solution(&winner.solution)
    {
        return Err(WireError::InvalidValue("invalid converged NLP solution").into());
    }
    Ok(winner)
}

fn residual_norms(residuals: KktResiduals) -> [f64; 4] {
    [
        residuals.stationarity,
        residuals.equality,
        residuals.inequality,
        residuals.complementarity,
    ]
}

fn valid_numeric_solution(solution: &NlpSolution) -> bool {
    solution.objective.is_finite()
        && residual_norms(solution.residuals)
            .into_iter()
            .all(|x| x.is_finite() && x >= 0.0)
        && solution
            .primal
            .iter()
            .chain(&solution.equality_multipliers)
            .all(|x| x.is_finite())
        && solution.slacks.len() == solution.inequality_multipliers.len()
        && solution
            .slacks
            .iter()
            .chain(&solution.inequality_multipliers)
            .all(|x| x.is_finite() && *x > 0.0)
}

fn read_index(frame: &mut WireReader<'_>) -> Result<usize> {
    Ok(usize::try_from(frame.get_u64()?).map_err(|_| WireError::Limit)?)
}

fn write_value<T: WireCodec>(frame: &mut WireWriter, value: &T) -> Result<()> {
    Ok(frame.put_bytes(&T::CODEC.encode(value)?)?)
}

fn read_value<T: WireCodec>(frame: &mut WireReader<'_>) -> Result<T> {
    T::CODEC.decode(frame.get_bytes()?)
}
