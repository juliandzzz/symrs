use std::{
    cell::Cell,
    sync::{Arc, mpsc},
    thread,
};

use super::{
    mailbox::{Inbox, InboxEvent, Message},
    protocol::{CommError, Communicator, validate_payload, validate_rank},
};

thread_local! {
    // A joining Rayon worker cannot service jobs from its rank threads.
    static JOINED_BY_RAYON: Cell<bool> = const { Cell::new(false) };
}

/// In-process cluster. A single rank runs inline; multiple ranks use scoped threads.
pub struct LocalCluster;

impl LocalCluster {
    /// Runs one callback per rank and returns the results in rank order.
    ///
    /// # Panics
    /// Panics if there are no ranks or if a rank callback panics.
    pub fn run<T: Send>(
        num_ranks: usize,
        run_rank: impl Fn(&LocalCommunicator) -> T + Sync,
    ) -> Vec<T> {
        assert!(num_ranks > 0, "a local cluster must have at least one rank");
        let (inboxes, senders): (Vec<_>, Vec<_>) = (0..num_ranks)
            .map(|rank| Inbox::new(rank, num_ranks))
            .unzip();
        let senders: Arc<[_]> = senders.into();
        let mut ranks = inboxes
            .into_iter()
            .enumerate()
            .map(|(rank, inbox)| LocalCommunicator {
                rank,
                inbox,
                senders: Arc::clone(&senders),
            });
        if num_ranks == 1 {
            return vec![run_rank(&ranks.next().unwrap())];
        }
        let nested = Self::joined_by_rayon() || rayon::current_thread_index().is_some();
        let run_rank = &run_rank;
        thread::scope(|scope| {
            let handles: Vec<_> = ranks
                .map(|comm| {
                    scope.spawn(move || {
                        JOINED_BY_RAYON.set(nested);
                        run_rank(&comm)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|rank| {
                    rank.join()
                        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
                })
                .collect()
        })
    }

    pub(crate) fn joined_by_rayon() -> bool {
        JOINED_BY_RAYON.get()
    }
}

/// A rank endpoint borrowed by a [`LocalCluster::run`] callback.
pub struct LocalCommunicator {
    rank: usize,
    inbox: Inbox,
    senders: Arc<[mpsc::Sender<InboxEvent>]>,
}

impl Communicator for LocalCommunicator {
    fn rank(&self) -> usize {
        self.rank
    }

    fn size(&self) -> usize {
        self.senders.len()
    }

    fn send_bytes(&self, dest: usize, tag: u32, payload: &[u8]) -> Result<(), CommError> {
        validate_rank(dest, self.size())?;
        validate_payload(payload.len())?;
        if dest == self.rank {
            self.inbox.send_loopback(tag, payload);
            return Ok(());
        }
        self.senders[dest]
            .send(InboxEvent::Message((self.rank, tag, payload.to_vec())))
            .map_err(|_| CommError::PeerClosed {
                rank: dest,
                cause: None,
            })
    }

    fn recv_bytes(&self, source: Option<usize>, tag: Option<u32>) -> Result<Message, CommError> {
        self.inbox.recv(source, tag)
    }
}

impl Drop for LocalCommunicator {
    fn drop(&mut self) {
        for (_, sender) in self
            .senders
            .iter()
            .enumerate()
            .filter(|(rank, _)| *rank != self.rank)
        {
            let _ = sender.send(InboxEvent::Closed(self.rank, None));
        }
    }
}
