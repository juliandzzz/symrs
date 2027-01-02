use std::{
    cell::RefCell,
    collections::VecDeque,
    sync::{Arc, mpsc},
};

use super::protocol::{CommError, validate_rank};

pub(super) type Message = (usize, u32, Vec<u8>);

pub(super) enum InboxEvent {
    Message(Message),
    Closed(usize, Option<CommError>),
}

pub(super) struct Inbox {
    rank: usize,
    events: mpsc::Receiver<InboxEvent>,
    state: RefCell<ReceiveState>,
}

impl Inbox {
    pub(super) fn new(rank: usize, size: usize) -> (Self, mpsc::Sender<InboxEvent>) {
        let (sender, events) = mpsc::channel();
        (
            Self {
                rank,
                events,
                state: RefCell::new(ReceiveState {
                    pending: VecDeque::new(),
                    disconnected: vec![None; size],
                }),
            },
            sender,
        )
    }

    pub(super) fn send_loopback(&self, tag: u32, payload: &[u8]) {
        self.state
            .borrow_mut()
            .pending
            .push_back((self.rank, tag, payload.to_vec()));
    }

    pub(super) fn recv(
        &self,
        source: Option<usize>,
        tag: Option<u32>,
    ) -> Result<Message, CommError> {
        let mut state = self.state.borrow_mut();
        if let Some(rank) = source {
            validate_rank(rank, state.disconnected.len())?;
        }
        if let Some(message) = take_matching(&mut state.pending, source, tag) {
            return Ok(message);
        }
        state.ensure_progress(self.rank, source)?;
        loop {
            let event = self.events.recv().expect("live peers own inbox senders");
            let disconnected = matches!(event, InboxEvent::Closed(..));
            if let Some(message) = state.accept(event, source, tag) {
                return Ok(message);
            }
            if disconnected {
                state.ensure_progress(self.rank, source)?;
            }
        }
    }
}

pub(super) fn take_matching(
    queue: &mut VecDeque<Message>,
    source: Option<usize>,
    tag: Option<u32>,
) -> Option<Message> {
    let pos = queue
        .iter()
        .position(|message| matches(message, source, tag))?;
    queue.remove(pos)
}

pub(super) fn matches(message: &Message, source: Option<usize>, tag: Option<u32>) -> bool {
    source.is_none_or(|rank| message.0 == rank) && tag.is_none_or(|tag| message.1 == tag)
}

struct ReceiveState {
    pending: VecDeque<Message>,
    disconnected: Vec<Option<Disconnected>>,
}

#[derive(Clone)]
struct Disconnected {
    cause: Option<Arc<CommError>>,
}

impl ReceiveState {
    fn accept(
        &mut self,
        event: InboxEvent,
        source: Option<usize>,
        tag: Option<u32>,
    ) -> Option<Message> {
        match event {
            InboxEvent::Message(message) if matches(&message, source, tag) => Some(message),
            InboxEvent::Message(message) => {
                self.pending.push_back(message);
                None
            }
            InboxEvent::Closed(rank, cause) => {
                self.disconnected[rank] = Some(Disconnected {
                    cause: cause.map(Arc::new),
                });
                None
            }
        }
    }

    fn ensure_progress(&self, local: usize, source: Option<usize>) -> Result<(), CommError> {
        let peer_error = |rank: usize, closed: &Disconnected| CommError::PeerClosed {
            rank,
            cause: closed.cause.clone(),
        };
        if let Some(rank) = source {
            if rank == local {
                return Err(CommError::NoMatchingMessage);
            }
            return match &self.disconnected[rank] {
                Some(closed) => Err(peer_error(rank, closed)),
                None => Ok(()),
            };
        }
        let mut failure = CommError::NoMatchingMessage;
        for (rank, closed) in self
            .disconnected
            .iter()
            .enumerate()
            .filter(|(rank, _)| *rank != local)
        {
            match closed {
                None => return Ok(()),
                Some(closed) if closed.cause.is_some() => failure = peer_error(rank, closed),
                Some(_) => {}
            }
        }
        Err(failure)
    }
}
