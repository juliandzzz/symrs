use std::{
    cell::RefCell,
    collections::HashSet,
    env,
    ffi::OsString,
    io::{self, Read, Write},
    net::{Shutdown, SocketAddr, TcpListener, TcpStream},
    sync::mpsc,
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use crate::wire::fnv1a64;

use super::{
    mailbox::{Inbox, InboxEvent, Message},
    protocol::{CommError, Communicator, validate_payload, validate_rank},
};

const STARTUP_TIMEOUT: Duration = Duration::from_secs(30);
const INITIAL_RETRY_INTERVAL: Duration = Duration::from_millis(2);
const MAX_RETRY_INTERVAL: Duration = Duration::from_millis(100);
const HELLO_MAGIC: [u8; 4] = *b"CTP2";
const FRAME_HEADER_LEN: usize = 16;

/// The local rank and a common, rank-ordered list of TCP endpoints.
pub struct TcpClusterConfig {
    rank: usize,
    addresses: Vec<SocketAddr>,
}

impl TcpClusterConfig {
    /// Configures one distinct, dialable socket address per rank.
    pub fn new(rank: usize, addresses: Vec<SocketAddr>) -> Result<Self, CommError> {
        validate_rank(rank, addresses.len())?;
        if addresses
            .iter()
            .any(|addr| addr.port() == 0 || addr.ip().is_unspecified())
        {
            return Err(CommError::InvalidConfig(
                "TCP addresses need a specific IP and nonzero port".into(),
            ));
        }
        if addresses.iter().collect::<HashSet<_>>().len() != addresses.len() {
            return Err(CommError::InvalidConfig(
                "TCP addresses must be distinct".into(),
            ));
        }
        Ok(Self { rank, addresses })
    }

    /// Reads comma-separated socket addresses from `SYMRS_DIST_ADDRS`. Uses `SYMRS_DIST_RANK`
    /// and `SYMRS_DIST_SIZE` if set, otherwise `SLURM_PROCID` and `SLURM_NTASKS`, respectively.
    pub fn from_env() -> Result<Self, CommError> {
        Self::from_environment(|name| env::var_os(name))
    }

    fn from_environment(get: impl Fn(&str) -> Option<OsString>) -> Result<Self, CommError> {
        let rank: usize = env_value(&get, "SYMRS_DIST_RANK", Some("SLURM_PROCID"))?;
        let size: usize = env_value(&get, "SYMRS_DIST_SIZE", Some("SLURM_NTASKS"))?;
        let raw: String = env_value(&get, "SYMRS_DIST_ADDRS", None)?;
        let addresses = raw
            .split(',')
            .map(|address| {
                address.trim().parse().map_err(|_| {
                    CommError::InvalidConfig(format!("invalid SYMRS_DIST_ADDRS entry: {address:?}"))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        if addresses.len() != size {
            return Err(CommError::InvalidConfig(format!(
                "cluster size {size} differs from address count {}",
                addresses.len()
            )));
        }
        Self::new(rank, addresses)
    }
}

/// TCP full mesh with one dedicated connection to each remote rank.
///
/// Each connection has a background reader. Unexpected messages queue in memory;
/// callers should bound the volume of in-flight messages. Use on a trusted network:
/// rank handshakes and frame checksums detect protocol errors, not malicious peers.
pub struct TcpCommunicator {
    rank: usize,
    peers: Vec<Option<Peer>>,
    inbox: Inbox,
}

impl TcpCommunicator {
    /// Binds the local address and waits for the full mesh to connect.
    pub fn connect(config: TcpClusterConfig) -> Result<Self, CommError> {
        let listener = TcpListener::bind(config.addresses[config.rank])?;
        Self::connect_with_listener(config, listener)
    }

    /// Connects using a listener already bound to this rank’s configured address.
    pub fn connect_with_listener(
        config: TcpClusterConfig,
        listener: TcpListener,
    ) -> Result<Self, CommError> {
        let TcpClusterConfig { rank, addresses } = config;
        let local = listener.local_addr()?;
        if local != addresses[rank] {
            return Err(CommError::InvalidConfig(format!(
                "listener bound to {local}, expected {}",
                addresses[rank]
            )));
        }
        let streams = connect_mesh(
            rank,
            &addresses,
            &listener,
            Instant::now() + STARTUP_TIMEOUT,
        )?;
        let (inbox, events) = Inbox::new(rank, addresses.len());
        let mut comm = Self {
            rank,
            peers: Vec::with_capacity(addresses.len()),
            inbox,
        };
        for (remote, stream) in streams.into_iter().enumerate() {
            comm.peers.push(
                stream
                    .map(|stream| Peer::start(remote, stream, events.clone()))
                    .transpose()?,
            );
        }
        Ok(comm)
    }
}

impl Communicator for TcpCommunicator {
    fn rank(&self) -> usize {
        self.rank
    }

    fn size(&self) -> usize {
        self.peers.len()
    }

    fn send_bytes(&self, dest: usize, tag: u32, payload: &[u8]) -> Result<(), CommError> {
        validate_rank(dest, self.size())?;
        validate_payload(payload.len())?;
        match &self.peers[dest] {
            Some(peer) => write_frame(&mut *peer.writer.borrow_mut(), tag, payload),
            None => {
                self.inbox.send_loopback(tag, payload);
                Ok(())
            }
        }
    }

    fn recv_bytes(&self, source: Option<usize>, tag: Option<u32>) -> Result<Message, CommError> {
        self.inbox.recv(source, tag)
    }
}

impl Drop for TcpCommunicator {
    fn drop(&mut self) {
        for peer in self.peers.drain(..).flatten() {
            let _ = peer.writer.into_inner().shutdown(Shutdown::Both);
            peer.reader.join().expect("TCP reader panicked");
        }
    }
}

struct Peer {
    writer: RefCell<TcpStream>,
    reader: JoinHandle<()>,
}

impl Peer {
    fn start(
        rank: usize,
        stream: TcpStream,
        events: mpsc::Sender<InboxEvent>,
    ) -> Result<Self, CommError> {
        let reader = stream.try_clone()?;
        let reader = thread::Builder::new()
            .name(format!("symrs-tcp-peer-{rank}"))
            .spawn(move || read_peer(rank, reader, &events))?;
        Ok(Self {
            writer: RefCell::new(stream),
            reader,
        })
    }
}

fn env_value<T: std::str::FromStr>(
    get: &impl Fn(&str) -> Option<OsString>,
    key: &str,
    fallback: Option<&str>,
) -> Result<T, CommError> {
    let (source, value) = match get(key) {
        Some(value) => (key, value),
        None => match fallback.and_then(|name| get(name).map(|value| (name, value))) {
            Some(value) => value,
            None => {
                let variables = match fallback {
                    Some(name) => format!("{key} or {name}"),
                    None => key.to_owned(),
                };
                return Err(CommError::InvalidConfig(format!("set {variables}")));
            }
        },
    };
    value
        .to_str()
        .and_then(|value| value.parse().ok())
        .ok_or_else(|| CommError::InvalidConfig(format!("invalid {source}: {value:?}")))
}

fn connect_mesh(
    rank: usize,
    addresses: &[SocketAddr],
    listener: &TcpListener,
    deadline: Instant,
) -> Result<Vec<Option<TcpStream>>, CommError> {
    listener.set_nonblocking(true)?;
    let topology = topology_fingerprint(addresses);
    let mut peers: Vec<Option<TcpStream>> = (0..addresses.len()).map(|_| None).collect();
    // Dial only lower ranks; the handshake dependency graph is strictly descending.
    for (remote, addr) in addresses[..rank].iter().enumerate() {
        let mut stream = dial(addr, rank, remote, deadline)?;
        let announced = exchange_hello(&mut stream, rank, topology, deadline)?;
        if announced != remote {
            return Err(CommError::Protocol(format!(
                "connected to rank {announced}, expected {remote}"
            )));
        }
        peers[remote] = Some(ready(stream)?);
    }
    for slot in rank + 1..addresses.len() {
        let mut stream = accept(listener, rank, slot, deadline)?;
        stream.set_nonblocking(false)?;
        let remote = exchange_hello(&mut stream, rank, topology, deadline)?;
        match peers.get_mut(remote) {
            Some(slot) if remote > rank && slot.is_none() => {
                *slot = Some(ready(stream)?);
            }
            _ => {
                return Err(CommError::Protocol(format!(
                    "invalid or duplicate connecting rank {remote}"
                )));
            }
        }
    }
    Ok(peers)
}

pub(super) fn retry_delay(attempt: u32, rank: usize, peer_hint: usize) -> Duration {
    let shift = attempt.min(6);
    let base_ms = ((INITIAL_RETRY_INTERVAL.as_millis() as u64) << shift)
        .min(MAX_RETRY_INTERVAL.as_millis() as u64);
    let mut key = [0_u8; 20];
    key[..8].copy_from_slice(&(rank as u64).to_le_bytes());
    key[8..16].copy_from_slice(&(peer_hint as u64).to_le_bytes());
    key[16..].copy_from_slice(&attempt.to_le_bytes());
    let max_jitter = (base_ms / 2).max(1);
    let jitter_ms = fnv1a64(key.into_iter()) % (max_jitter + 1);
    Duration::from_millis(base_ms + jitter_ms)
}

fn dial(addr: &SocketAddr, rank: usize, remote: usize, deadline: Instant) -> io::Result<TcpStream> {
    let mut attempt = 0_u32;
    loop {
        match TcpStream::connect_timeout(addr, remaining(deadline)?) {
            Err(err) if err.kind() == io::ErrorKind::ConnectionRefused => {
                let delay = retry_delay(attempt, rank, remote);
                attempt = attempt.saturating_add(1);
                thread::sleep(delay.min(remaining(deadline)?));
            }
            result => return result,
        }
    }
}

fn accept(
    listener: &TcpListener,
    rank: usize,
    slot: usize,
    deadline: Instant,
) -> io::Result<TcpStream> {
    let mut attempt = 0_u32;
    loop {
        let time_left = remaining(deadline)?;
        match listener.accept() {
            Ok((stream, _)) => return Ok(stream),
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                let delay = retry_delay(attempt, rank, slot);
                attempt = attempt.saturating_add(1);
                thread::sleep(delay.min(time_left));
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
            Err(err) => return Err(err),
        }
    }
}

fn remaining(deadline: Instant) -> io::Result<Duration> {
    let duration = deadline.saturating_duration_since(Instant::now());
    if duration.is_zero() {
        return Err(io::Error::new(
            io::ErrorKind::TimedOut,
            "TCP cluster startup deadline expired",
        ));
    }
    Ok(duration)
}

fn ready(stream: TcpStream) -> io::Result<TcpStream> {
    stream.set_read_timeout(None)?;
    stream.set_write_timeout(None)?;
    stream.set_nodelay(true)?;
    Ok(stream)
}

fn exchange_hello(
    stream: &mut TcpStream,
    rank: usize,
    topology: u64,
    deadline: Instant,
) -> Result<usize, CommError> {
    let mut hello = [0; 20];
    hello[..4].copy_from_slice(&HELLO_MAGIC);
    hello[4..12].copy_from_slice(&(rank as u64).to_le_bytes());
    hello[12..].copy_from_slice(&topology.to_le_bytes());
    // Both sides announce first so each can report disagreement instead of a peer EOF.
    stream.set_write_timeout(Some(remaining(deadline)?))?;
    stream.write_all(&hello)?;
    stream.set_read_timeout(Some(remaining(deadline)?))?;
    stream.read_exact(&mut hello)?;
    if hello[..4] != HELLO_MAGIC {
        return Err(CommError::Protocol("invalid TCP rank handshake".into()));
    }
    if hello[12..] != topology.to_le_bytes() {
        return Err(CommError::Protocol(
            "TCP rank endpoint lists disagree".into(),
        ));
    }
    let rank = u64::from_le_bytes(hello[4..12].try_into().unwrap());
    usize::try_from(rank).map_err(|_| CommError::Protocol("TCP rank outside usize range".into()))
}

fn topology_fingerprint(addresses: &[SocketAddr]) -> u64 {
    fnv1a64(addresses.iter().flat_map(|address| {
        let mut bytes = [0; 27];
        bytes[17..19].copy_from_slice(&address.port().to_le_bytes());
        match address {
            SocketAddr::V4(addr) => {
                bytes[0] = 4;
                bytes[1..5].copy_from_slice(&addr.ip().octets());
            }
            SocketAddr::V6(addr) => {
                bytes[0] = 6;
                bytes[1..17].copy_from_slice(&addr.ip().octets());
                bytes[19..23].copy_from_slice(&addr.flowinfo().to_le_bytes());
                bytes[23..27].copy_from_slice(&addr.scope_id().to_le_bytes());
            }
        }
        bytes
    }))
}

fn read_peer(rank: usize, mut stream: TcpStream, events: &mpsc::Sender<InboxEvent>) {
    let cause = loop {
        match read_frame(&mut stream) {
            Ok(Some((tag, payload))) => {
                if events
                    .send(InboxEvent::Message((rank, tag, payload)))
                    .is_err()
                {
                    return;
                }
            }
            Ok(None) => break None,
            Err(err) => {
                let _ = stream.shutdown(Shutdown::Both);
                break Some(err);
            }
        }
    };
    let _ = events.send(InboxEvent::Closed(rank, cause));
}

fn write_frame(stream: &mut impl Write, tag: u32, payload: &[u8]) -> Result<(), CommError> {
    let mut header = [0; FRAME_HEADER_LEN];
    header[..4].copy_from_slice(&tag.to_le_bytes());
    header[4..8].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    let checksum = frame_checksum(&header[..8], payload);
    header[8..].copy_from_slice(&checksum.to_le_bytes());
    stream.write_all(&header)?;
    stream.write_all(payload)?;
    Ok(())
}

fn read_frame(stream: &mut impl Read) -> Result<Option<(u32, Vec<u8>)>, CommError> {
    let mut header = [0; FRAME_HEADER_LEN];
    loop {
        match stream.read(&mut header[..1]) {
            Ok(0) => return Ok(None),
            Ok(_) => break,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
            Err(err) => return Err(err.into()),
        }
    }
    stream.read_exact(&mut header[1..])?;
    let len = u32::from_le_bytes(header[4..8].try_into().unwrap()) as usize;
    validate_payload(len)?;
    let mut payload = vec![0; len];
    stream.read_exact(&mut payload)?;
    let expected = u64::from_le_bytes(header[8..].try_into().unwrap());
    if frame_checksum(&header[..8], &payload) != expected {
        return Err(CommError::Protocol("TCP frame checksum mismatch".into()));
    }
    let tag = u32::from_le_bytes(header[..4].try_into().unwrap());
    Ok(Some((tag, payload)))
}

fn frame_checksum(prefix: &[u8], payload: &[u8]) -> u64 {
    fnv1a64(prefix.iter().chain(payload).copied())
}

#[cfg(test)]
mod tests {
    use std::{
        net::TcpListener,
        thread,
        time::{Duration, Instant},
    };

    use super::{
        CommError, FRAME_HEADER_LEN, TcpClusterConfig, connect_mesh, read_frame, write_frame,
    };
    use crate::transport::protocol::MAX_MESSAGE;

    #[test]
    fn conflicting_topologies_fail_startup_on_both_ranks() {
        for same_size in [false, true] {
            let lower = TcpListener::bind("127.0.0.1:0").unwrap();
            let higher = TcpListener::bind("127.0.0.1:0").unwrap();
            let common = [lower.local_addr().unwrap(), higher.local_addr().unwrap()];
            let mut lower_addresses = common.to_vec();
            let mut higher_addresses = common.to_vec();
            higher_addresses.push("127.0.0.1:1".parse().unwrap());
            if same_size {
                lower_addresses.push("127.0.0.1:2".parse().unwrap());
            }
            let deadline = Instant::now() + Duration::from_secs(3);
            let results = thread::scope(|scope| {
                let a = scope.spawn(|| connect_mesh(0, &lower_addresses, &lower, deadline));
                let b = scope.spawn(|| connect_mesh(1, &higher_addresses, &higher, deadline));
                [a.join().unwrap(), b.join().unwrap()]
            });
            for result in results {
                assert!(
                    matches!(result, Err(CommError::Protocol(message)) if message.contains("endpoint lists disagree"))
                );
            }
        }
    }

    #[test]
    fn environment_uses_slurm_only_for_missing_explicit_values() {
        let address_list = "127.0.0.1:1000, [::1]:1001";
        let config = TcpClusterConfig::from_environment(|name| {
            Some(
                match name {
                    "SYMRS_DIST_RANK" => "1",
                    "SLURM_PROCID" => "99",
                    "SLURM_NTASKS" => "2",
                    "SYMRS_DIST_ADDRS" => address_list,
                    _ => return None,
                }
                .into(),
            )
        })
        .unwrap();
        assert_eq!(config.rank, 1);
        assert_eq!(
            config.addresses,
            [
                "127.0.0.1:1000".parse().unwrap(),
                "[::1]:1001".parse().unwrap()
            ]
        );
        let config = TcpClusterConfig::from_environment(|name| {
            Some(
                match name {
                    "SLURM_PROCID" => "0",
                    "SYMRS_DIST_SIZE" => "2",
                    "SLURM_NTASKS" => "999",
                    "SYMRS_DIST_ADDRS" => address_list,
                    _ => return None,
                }
                .into(),
            )
        })
        .unwrap();
        assert_eq!(config.rank, 0);
        assert!(matches!(
            TcpClusterConfig::from_environment(|name| {
                Some(
                    match name {
                        "SYMRS_DIST_RANK" => "bad",
                        "SLURM_PROCID" => "0",
                        "SYMRS_DIST_SIZE" => "2",
                        "SYMRS_DIST_ADDRS" => address_list,
                        _ => return None,
                    }
                    .into(),
                )
            }),
            Err(CommError::InvalidConfig(_))
        ));
    }

    #[test]
    fn framed_message_binds_tag_and_body_to_checksum() {
        let mut bytes = Vec::new();
        let tag = u32::MAX;
        write_frame(&mut bytes, tag, b"test").unwrap();
        assert_eq!(
            read_frame(&mut bytes.as_slice()).unwrap(),
            Some((tag, b"test".to_vec()))
        );
        for offset in [0, FRAME_HEADER_LEN] {
            let mut corrupt = bytes.clone();
            corrupt[offset] ^= 1;
            assert!(matches!(
                read_frame(&mut corrupt.as_slice()),
                Err(CommError::Protocol(_))
            ));
        }
        assert!(matches!(
            read_frame(&mut &bytes[..FRAME_HEADER_LEN + 1]),
            Err(CommError::Io(error)) if error.kind() == std::io::ErrorKind::UnexpectedEof
        ));
        assert!(read_frame(&mut [].as_slice()).unwrap().is_none());
    }

    #[test]
    fn frame_rejects_oversize_declaration_before_reading_body() {
        let actual = MAX_MESSAGE + 1;
        let mut header = [0; FRAME_HEADER_LEN];
        header[4..8].copy_from_slice(&(actual as u32).to_le_bytes());
        assert!(matches!(
            read_frame(&mut header.as_slice()),
            Err(CommError::PayloadTooLarge { actual: out }) if out == actual
        ));
    }
}
