//! Ordered rank/Rayon batches and an SMT portfolio over exact sequential engines.

mod inputs;
mod limits;
mod portfolio;

pub use portfolio::{SmtPortfolioDecision, distributed_smt_portfolio};

use symrs_algebra::Polynomial;
use symrs_logic::LogicLimits;
use symrs_logic::qe::{PresburgerFormula, decide_presburger};
use symrs_logic::sequent::{self, Sequent, SequentLogic, SequentResult};
use symrs_tcs::TcsLimits;
use symrs_tcs::spectral_graph::{WeightedGraph, tutte_polynomial};
use symrs_verify::smt::{self, SmtFormula, SmtLimits, SmtResult, SmtUnknown};

use crate::scheduler::{ScheduleOptions, distributed_rayon_map};
use crate::wire::codecs::polynomial_codec;
use crate::wire::{Codec, WireError, WireReader, WireWriter};
use crate::{Communicator, DistError, Result};

/// Decision of the exact CAD-backed SMT engine, without the model for `Sat`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SmtStatus {
    Sat,
    Unsat,
    Unknown(SmtUnknownReason),
}

/// Reason the SMT engine did not certify a decision. Nested theory diagnostics
/// are not transported; use the sequential solver when those are needed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SmtUnknownReason {
    FormulaSize,
    TheoryChecks,
    Theory,
    InvalidWitness,
}

/// Decision of the sequent engine, without the proof or countermodel.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SequentDecision {
    Valid,
    Invalid,
}

/// Decide each quantifier-free SMT formula independently using exact CAD.
/// Only rank zero supplies formulas and receives ordered outcomes. All ranks
/// must pass identical `limits`; each formula gets its own solver budget.
/// Uncertified outcomes stay `Unknown`, not `Unsat` or a failed batch.
///
/// # Errors
/// Returns an error on scheduling, wire (including frame size or syntax depth),
/// or communication failure.
pub fn distributed_smt_batch(
    comm: &(impl Communicator + ?Sized),
    formulas: &[SmtFormula],
    limits: SmtLimits,
    options: &ScheduleOptions,
) -> Result<Option<Vec<SmtStatus>>> {
    distributed_rayon_map(
        comm,
        formulas,
        inputs::SMT_FORMULA,
        |formula| Ok(smt_status(smt::solve(formula, limits))),
        SMT_STATUS,
        options,
    )
}

/// Decide each closed Presburger sentence using exact Cooper elimination.
/// Only rank zero supplies sentences and limits and receives the ordered truths.
/// Limits apply separately to each sentence.
///
/// # Errors
/// A sequential decision error (e.g. an open sentence or exhausted budget)
/// fails the collective, as do wire and communication errors.
pub fn distributed_presburger_batch(
    comm: &(impl Communicator + ?Sized),
    formulas: &[PresburgerFormula],
    limits: &LogicLimits,
    options: &ScheduleOptions,
) -> Result<Option<Vec<bool>>> {
    let limits = limits::broadcast_logic(comm, limits)?;
    distributed_rayon_map(
        comm,
        formulas,
        inputs::PRESBURGER_FORMULA,
        |formula| {
            decide_presburger(formula, &limits)
                .map_err(|error| DistError::Workload(format!("Presburger decision: {error}")))
        },
        TRUTH,
        options,
    )
}

/// Decide sequents in their requested classical, intuitionistic, or modal logic.
/// Only rank zero supplies `(sequent, logic)` jobs and limits and receives the
/// ordered decisions. Limits apply separately to each sequent.
///
/// # Errors
/// Invalid sequents, exhausted budgets, and certificate failures from the
/// sequential engine fail the collective; so do wire and communication errors.
pub fn distributed_sequent_batch(
    comm: &(impl Communicator + ?Sized),
    sequents: &[(Sequent, SequentLogic)],
    limits: &LogicLimits,
    options: &ScheduleOptions,
) -> Result<Option<Vec<SequentDecision>>> {
    let limits = limits::broadcast_logic(comm, limits)?;
    distributed_rayon_map(
        comm,
        sequents,
        inputs::SEQUENT,
        |(sequent, logic)| match sequent::decide(sequent, *logic, &limits) {
            Ok(SequentResult::Proof(_)) => Ok(SequentDecision::Valid),
            Ok(SequentResult::Countermodel(_)) => Ok(SequentDecision::Invalid),
            Err(error) => Err(DistError::Workload(format!("sequent decision: {error}"))),
        },
        SEQUENT_DECISION,
        options,
    )
}

/// Compute exact Tutte polynomials in `Q[x, y]` for an edge multiset per job.
/// As in the sequential invariant, loops and parallel edges count separately
/// and weights are not used. Only rank zero supplies graphs and limits and
/// receives exact polynomials in input order. Limits apply per graph.
///
/// # Errors
/// An unfinished Tutte computation (e.g. because of exhausted budgets) fails
/// the collective, as do wire and communication errors.
pub fn distributed_tutte_batch(
    comm: &(impl Communicator + ?Sized),
    graphs: &[WeightedGraph],
    limits: TcsLimits,
    options: &ScheduleOptions,
) -> Result<Option<Vec<Polynomial>>> {
    let limits = limits::broadcast_tcs(comm, limits)?;
    distributed_rayon_map(
        comm,
        graphs,
        inputs::GRAPH,
        |graph| {
            tutte_polynomial(graph, limits)
                .map_err(|error| DistError::Workload(format!("Tutte polynomial: {error}")))
        },
        polynomial_codec(),
        options,
    )
}

fn smt_status(result: SmtResult) -> SmtStatus {
    match result {
        SmtResult::Sat(_) => SmtStatus::Sat,
        SmtResult::Unsat => SmtStatus::Unsat,
        SmtResult::Unknown(reason) => SmtStatus::Unknown(match reason {
            SmtUnknown::FormulaSize => SmtUnknownReason::FormulaSize,
            SmtUnknown::TheoryChecks => SmtUnknownReason::TheoryChecks,
            SmtUnknown::Theory(_) => SmtUnknownReason::Theory,
            SmtUnknown::InvalidWitness => SmtUnknownReason::InvalidWitness,
        }),
    }
}

const SMT_STATUS: Codec<SmtStatus> = Codec::new(encode_status, decode_status);
const TRUTH: Codec<bool> = Codec::new(encode_truth, decode_truth);
const SEQUENT_DECISION: Codec<SequentDecision> = Codec::new(encode_decision, decode_decision);

const SMT_STATUS_KIND: u16 = 0x724;
const TRUTH_KIND: u16 = 0x725;
const SEQUENT_DECISION_KIND: u16 = 0x726;

fn encode_status(value: &SmtStatus) -> Result<Vec<u8>> {
    let tag = match value {
        SmtStatus::Sat => 0,
        SmtStatus::Unsat => 1,
        SmtStatus::Unknown(SmtUnknownReason::FormulaSize) => 2,
        SmtStatus::Unknown(SmtUnknownReason::TheoryChecks) => 3,
        SmtStatus::Unknown(SmtUnknownReason::Theory) => 4,
        SmtStatus::Unknown(SmtUnknownReason::InvalidWitness) => 5,
    };
    write_frame(SMT_STATUS_KIND, |wire| Ok(wire.put_u8(tag)?))
}

fn decode_status(bytes: &[u8]) -> Result<SmtStatus> {
    read_frame(SMT_STATUS_KIND, bytes, |wire| {
        Ok(match wire.get_u8()? {
            0 => SmtStatus::Sat,
            1 => SmtStatus::Unsat,
            2 => SmtStatus::Unknown(SmtUnknownReason::FormulaSize),
            3 => SmtStatus::Unknown(SmtUnknownReason::TheoryChecks),
            4 => SmtStatus::Unknown(SmtUnknownReason::Theory),
            5 => SmtStatus::Unknown(SmtUnknownReason::InvalidWitness),
            _ => return Err(invalid_wire("SMT status")),
        })
    })
}

fn encode_truth(value: &bool) -> Result<Vec<u8>> {
    write_frame(TRUTH_KIND, |wire| Ok(wire.put_u8(u8::from(*value))?))
}

fn decode_truth(bytes: &[u8]) -> Result<bool> {
    read_frame(TRUTH_KIND, bytes, |wire| match wire.get_u8()? {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(invalid_wire("Presburger truth value")),
    })
}

fn encode_decision(value: &SequentDecision) -> Result<Vec<u8>> {
    let tag = match value {
        SequentDecision::Valid => 0,
        SequentDecision::Invalid => 1,
    };
    write_frame(SEQUENT_DECISION_KIND, |wire| Ok(wire.put_u8(tag)?))
}

fn decode_decision(bytes: &[u8]) -> Result<SequentDecision> {
    read_frame(SEQUENT_DECISION_KIND, bytes, |wire| {
        match wire.get_u8()? {
            0 => Ok(SequentDecision::Valid),
            1 => Ok(SequentDecision::Invalid),
            _ => Err(invalid_wire("sequent decision")),
        }
    })
}

fn write_frame(kind: u16, put: impl FnOnce(&mut WireWriter) -> Result<()>) -> Result<Vec<u8>> {
    let mut wire = WireWriter::new(kind);
    put(&mut wire)?;
    Ok(wire.finish())
}

fn read_frame<T>(
    kind: u16,
    bytes: &[u8],
    get: impl FnOnce(&mut WireReader<'_>) -> Result<T>,
) -> Result<T> {
    let mut wire = WireReader::new(kind, bytes)?;
    let value = get(&mut wire)?;
    wire.finish()?;
    Ok(value)
}

fn put_usize(wire: &mut WireWriter, value: usize) -> Result<()> {
    wire.put_u64(u64::try_from(value).map_err(|_| WireError::Limit)?)?;
    Ok(())
}

fn get_usize(wire: &mut WireReader<'_>) -> Result<usize> {
    usize::try_from(wire.get_u64()?).map_err(|_| WireError::Limit.into())
}

fn invalid_wire(field: &'static str) -> DistError {
    WireError::InvalidValue(field).into()
}
