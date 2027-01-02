//! Root-authoritative budgets for the logic and graph backends.

use symrs_logic::LogicLimits;
use symrs_tcs::TcsLimits;

use super::{get_usize, put_usize, read_frame, write_frame};
use crate::coordination::prepare_on_each_rank;
use crate::wire::{WireReader, WireWriter};
use crate::{Communicator, Result};

const LOGIC_LIMITS_KIND: u16 = 0x727;
const TCS_LIMITS_KIND: u16 = 0x728;

pub(super) fn broadcast_logic(
    comm: &(impl Communicator + ?Sized),
    limits: &LogicLimits,
) -> Result<LogicLimits> {
    broadcast_limits(
        comm,
        LOGIC_LIMITS_KIND,
        |wire| {
            put_usize(wire, limits.max_steps)?;
            put_usize(wire, limits.max_nodes)?;
            put_usize(wire, limits.max_depth)
        },
        |wire| {
            Ok(LogicLimits {
                max_steps: get_usize(wire)?,
                max_nodes: get_usize(wire)?,
                max_depth: get_usize(wire)?,
            })
        },
    )
}

pub(super) fn broadcast_tcs(
    comm: &(impl Communicator + ?Sized),
    limits: TcsLimits,
) -> Result<TcsLimits> {
    broadcast_limits(
        comm,
        TCS_LIMITS_KIND,
        |wire| {
            put_usize(wire, limits.max_states)?;
            put_usize(wire, limits.max_matrix_entries)?;
            put_usize(wire, limits.max_work)
        },
        |wire| {
            Ok(TcsLimits {
                max_states: get_usize(wire)?,
                max_matrix_entries: get_usize(wire)?,
                max_work: get_usize(wire)?,
            })
        },
    )
}

fn broadcast_limits<T>(
    comm: &(impl Communicator + ?Sized),
    kind: u16,
    put: impl FnOnce(&mut WireWriter) -> Result<()>,
    get: impl FnOnce(&mut WireReader<'_>) -> Result<T>,
) -> Result<T> {
    prepare_on_each_rank(
        comm,
        || write_frame(kind, put),
        |bytes| read_frame(kind, bytes, get),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LocalCluster;

    #[test]
    fn root_limits_keep_zero_large_and_unbounded_fields_on_all_ranks() {
        let logic = LogicLimits::unbounded()
            .with_max_steps(0)
            .with_max_depth(usize::MAX - 1);
        let tcs = TcsLimits::unbounded()
            .with_max_matrix_entries(usize::MAX - 1)
            .with_max_work(0);
        LocalCluster::run(3, |comm| {
            let root = comm.rank() == 0;
            let local_logic = if root { logic } else { LogicLimits::default() };
            let local_tcs = if root { tcs } else { TcsLimits::default() };
            assert_eq!(broadcast_logic(comm, &local_logic).unwrap(), logic);
            assert_eq!(broadcast_tcs(comm, local_tcs).unwrap(), tcs);
        });
    }
}
