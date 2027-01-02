//! Deterministic portfolio of exact CAD, NLSAT and CAlC for a single SMT formula.

use symrs_verify::{SmtBackend, SmtFormula, SmtLimits, SmtResult, SmtSolver};

use super::{inputs::SMT_FORMULA, invalid_wire, read_frame, write_frame};
use crate::coordination::prepare_on_each_rank;
use crate::scheduler::{ScheduleOptions, distributed_race_first};
use crate::wire::{Codec, WireReader, WireWriter};
use crate::{Communicator, DistError, Result};

/// Certified SMT decision and the backend that established it. Exact models
/// are not transported; use the corresponding sequential solver to obtain one.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SmtPortfolioDecision {
    Sat(SmtBackend),
    Unsat(SmtBackend),
}

/// Run a priority-ordered portfolio of native SMT backends on the same formula.
///
/// Rank zero passes `Some(formula)` and the backend list in priority order;
/// other ranks can pass `None` and an empty slice. All ranks must pass the same
/// `limits`; each backend has its own full solver budget. All ranks receive
/// the decision of the lowest-index backend that certifies SAT or UNSAT.
/// If no backend certifies a decision (including an empty portfolio), all ranks
/// receive `None`, which does not establish unsatisfiability.
///
/// # Errors
/// Missing rank-zero formula, wire encoding or decoding errors, scheduling
/// failures, and communication errors fail the collective.
pub fn distributed_smt_portfolio(
    comm: &(impl Communicator + ?Sized),
    formula: Option<&SmtFormula>,
    backends: &[SmtBackend],
    limits: SmtLimits,
    options: &ScheduleOptions,
) -> Result<Option<SmtPortfolioDecision>> {
    let formula = prepare_on_each_rank(
        comm,
        || {
            let formula = formula.ok_or_else(|| {
                DistError::Workload("rank zero must provide the SMT portfolio formula".into())
            })?;
            SMT_FORMULA.encode(formula)
        },
        |bytes| SMT_FORMULA.decode(bytes),
    )?;
    distributed_race_first(
        comm,
        backends,
        BACKEND,
        |&backend| {
            let result = SmtSolver::new(limits).with_backend(backend).solve(&formula);
            Ok(match result {
                Ok(SmtResult::Sat(_)) => Some(SmtPortfolioDecision::Sat(backend)),
                Ok(SmtResult::Unsat) => Some(SmtPortfolioDecision::Unsat(backend)),
                Ok(SmtResult::Unknown(_)) | Err(_) => None,
            })
        },
        DECISION,
        options,
    )
}

const BACKEND: Codec<SmtBackend> = Codec::new(encode_backend, decode_backend);
const DECISION: Codec<SmtPortfolioDecision> = Codec::new(encode_decision, decode_decision);
const BACKEND_KIND: u16 = 0x729;
const DECISION_KIND: u16 = 0x72a;

fn encode_backend(backend: &SmtBackend) -> Result<Vec<u8>> {
    write_frame(BACKEND_KIND, |wire| put_backend(wire, *backend))
}

fn decode_backend(bytes: &[u8]) -> Result<SmtBackend> {
    read_frame(BACKEND_KIND, bytes, get_backend)
}

fn encode_decision(decision: &SmtPortfolioDecision) -> Result<Vec<u8>> {
    write_frame(DECISION_KIND, |wire| {
        let (tag, backend) = match decision {
            SmtPortfolioDecision::Sat(backend) => (0, *backend),
            SmtPortfolioDecision::Unsat(backend) => (1, *backend),
        };
        wire.put_u8(tag)?;
        put_backend(wire, backend)
    })
}

fn decode_decision(bytes: &[u8]) -> Result<SmtPortfolioDecision> {
    read_frame(DECISION_KIND, bytes, |wire| match wire.get_u8()? {
        0 => Ok(SmtPortfolioDecision::Sat(get_backend(wire)?)),
        1 => Ok(SmtPortfolioDecision::Unsat(get_backend(wire)?)),
        _ => Err(invalid_wire("SMT portfolio decision")),
    })
}

fn put_backend(wire: &mut WireWriter, backend: SmtBackend) -> Result<()> {
    wire.put_u8(match backend {
        SmtBackend::Cad => 0,
        SmtBackend::Nlsat => 1,
        SmtBackend::Calc => 2,
    })?;
    Ok(())
}

fn get_backend(wire: &mut WireReader<'_>) -> Result<SmtBackend> {
    match wire.get_u8()? {
        0 => Ok(SmtBackend::Cad),
        1 => Ok(SmtBackend::Nlsat),
        2 => Ok(SmtBackend::Calc),
        _ => Err(invalid_wire("SMT portfolio backend")),
    }
}
