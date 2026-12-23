//! Control connections: length-prefixed JSON frames under one deadline, and
//! an accept loop whose per-client state lives as long as the client's
//! connection.

use serde::{Deserialize, Serialize};
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::fd::AsRawFd;
use std::time::{Duration, Instant};

/// Maximum control plane message size (64 KiB). Prevents DoS from
/// malicious length prefixes causing multi-GB allocations.
const MAX_MSG_SIZE: usize = 64 * 1024;

/// Wall-clock bound on a whole handshake, however the peer paces its
/// bytes. Keeps a slow or stalled client from holding the single-threaded
/// accept loop.
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);

/// Pause after a failed `accept`. Running out of descriptors fails it
/// instantly, and would otherwise spin.
const ACCEPT_RETRY: Duration = Duration::from_millis(10);

/// Keepalive on a held connection. A probe a minute keeps firewalls from
/// expiring an idle flow whose QP is busy; ten unanswered ones end the session
/// of a peer that vanished without closing.
const KEEPALIVE_SECS: libc::c_int = 60;
const KEEPALIVE_PROBES: libc::c_int = 10;

/// A fresh deadline for one handshake.
pub(crate) fn handshake_deadline() -> Instant {
    Instant::now() + HANDSHAKE_TIMEOUT
}

/// Point `conn`'s socket timeout at what is left of `deadline`.
fn arm_timeout(conn: &TcpStream, deadline: Instant, write: bool) -> io::Result<()> {
    let left = deadline.saturating_duration_since(Instant::now());
    if left.is_zero() {
        return Err(io::Error::new(
            io::ErrorKind::TimedOut,
            "control-plane handshake deadline passed",
        ));
    }
    if write {
        conn.set_write_timeout(Some(left))
    } else {
        conn.set_read_timeout(Some(left))
    }
}

/// `read_exact`, bounded by `deadline` across all the reads it takes rather
/// than per syscall.
fn read_exact_by(conn: &mut TcpStream, buf: &mut [u8], deadline: Instant) -> io::Result<()> {
    let mut filled = 0;
    while filled < buf.len() {
        arm_timeout(conn, deadline, false)?;
        match conn.read(&mut buf[filled..]) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "peer closed mid-message",
                ));
            }
            Ok(n) => filled += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// `write_all`, bounded by `deadline` across all the writes it takes.
fn write_all_by(conn: &mut TcpStream, mut buf: &[u8], deadline: Instant) -> io::Result<()> {
    while !buf.is_empty() {
        arm_timeout(conn, deadline, true)?;
        match conn.write(buf) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "peer stopped accepting bytes",
                ));
            }
            Ok(n) => buf = &buf[n..],
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Send `msg` as one length-prefixed JSON frame.
pub(crate) fn send<T: Serialize>(
    conn: &mut TcpStream,
    msg: &T,
    deadline: Instant,
) -> io::Result<()> {
    let body =
        serde_json::to_vec(msg).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    // The peer enforces the same cap, so anything larger is a local bug to
    // report here; it also keeps the length inside the u32 prefix.
    if body.len() > MAX_MSG_SIZE {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "control message is {} bytes (max {MAX_MSG_SIZE})",
                body.len()
            ),
        ));
    }
    let mut frame = Vec::with_capacity(4 + body.len());
    frame.extend_from_slice(&(body.len() as u32).to_le_bytes());
    frame.extend_from_slice(&body);
    write_all_by(conn, &frame, deadline)
}

/// Receive one length-prefixed JSON frame.
pub(crate) fn recv<T: for<'a> Deserialize<'a>>(
    conn: &mut TcpStream,
    deadline: Instant,
) -> io::Result<T> {
    let mut len_buf = [0u8; 4];
    read_exact_by(conn, &mut len_buf, deadline)?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len > MAX_MSG_SIZE {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("message too large: {len} bytes (max {MAX_MSG_SIZE})"),
        ));
    }
    let mut buf = vec![0u8; len];
    read_exact_by(conn, &mut buf, deadline)?;
    serde_json::from_slice(&buf).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

/// A client's state, released by dropping it when `conn` closes.
struct Session<T> {
    _state: T,
    conn: TcpStream,
}

impl<T> Session<T> {
    fn is_live(&self) -> bool {
        // The client sends nothing after its handshake, so the only thing
        // that can become readable is the end of the stream.
        match self.conn.peek(&mut [0u8; 1]) {
            Ok(_) => false,
            Err(e) => matches!(
                e.kind(),
                io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
            ),
        }
    }
}

/// Make a finished handshake's connection watchable: reads no longer block,
/// and the kernel probes the peer while the connection is idle.
fn watch(conn: &TcpStream) -> io::Result<()> {
    conn.set_nonblocking(true)?;
    for (level, option, value) in [
        (libc::SOL_SOCKET, libc::SO_KEEPALIVE, 1),
        (libc::IPPROTO_TCP, libc::TCP_KEEPIDLE, KEEPALIVE_SECS),
        (libc::IPPROTO_TCP, libc::TCP_KEEPINTVL, KEEPALIVE_SECS),
        (libc::IPPROTO_TCP, libc::TCP_KEEPCNT, KEEPALIVE_PROBES),
    ] {
        // SAFETY: `conn` is an open socket; `value` is a c_int, whose size is
        // the length passed.
        let rc = unsafe {
            libc::setsockopt(
                conn.as_raw_fd(),
                level,
                option,
                (&raw const value).cast(),
                size_of::<libc::c_int>() as libc::socklen_t,
            )
        };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

/// Accept clients on `bind_addr` forever, running `handshake` on each and
/// holding what it returns until that client closes its connection; `None`
/// ends the conversation there.
///
/// Handshakes run one at a time, each under its own deadline. Ended sessions
/// are released as the next client connects, so the state held never exceeds
/// the live clients plus those that left since the last arrival. A failed
/// handshake is logged and costs only that client.
pub(crate) fn serve<T>(
    bind_addr: &str,
    what: &str,
    mut handshake: impl FnMut(&mut TcpStream, Instant) -> io::Result<Option<T>>,
) -> io::Result<()> {
    let listener = TcpListener::bind(bind_addr)?;
    tracing::info!(addr = bind_addr, "{what} listening");

    let mut sessions: Vec<Session<T>> = Vec::new();
    for conn in listener.incoming() {
        let mut conn = match conn {
            Ok(conn) => conn,
            Err(e) => {
                tracing::warn!(error = %e, "{what}: accept failed");
                std::thread::sleep(ACCEPT_RETRY);
                continue;
            }
        };
        sessions.retain(Session::is_live);

        let peer = conn.peer_addr().ok();
        let kept = handshake(&mut conn, handshake_deadline()).and_then(|state| {
            let Some(state) = state else {
                return Ok(None);
            };
            watch(&conn)?;
            Ok(Some(Session {
                _state: state,
                conn,
            }))
        });
        match kept {
            Ok(session) => {
                sessions.extend(session);
                tracing::info!(?peer, sessions = sessions.len(), "{what}: client served");
            }
            Err(e) => tracing::warn!(?peer, error = %e, "{what}: handshake failed"),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn pair() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        (client, listener.accept().unwrap().0)
    }

    /// A peer that trickles one byte per poll never trips a per-syscall
    /// timeout; the whole-message deadline still fires.
    #[test]
    fn trickling_peer_hits_the_message_deadline() {
        let (mut peer, mut conn) = pair();
        let writer = std::thread::spawn(move || {
            // Announce 8 bytes, then dribble them slower than the deadline.
            let _ = peer.write_all(&8u32.to_le_bytes());
            for b in 0..8u8 {
                std::thread::sleep(Duration::from_millis(60));
                if peer.write_all(&[b]).is_err() {
                    return;
                }
            }
        });
        let deadline = Instant::now() + Duration::from_millis(200);
        let err = recv::<String>(&mut conn, deadline).unwrap_err();
        assert!(
            matches!(
                err.kind(),
                io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
            ),
            "{err:?}"
        );
        drop(conn);
        writer.join().unwrap();
    }

    #[test]
    fn framed_messages_round_trip() {
        let (mut a, mut b) = pair();
        send(&mut a, &"hello", handshake_deadline()).unwrap();
        assert_eq!(
            recv::<String>(&mut b, handshake_deadline()).unwrap(),
            "hello"
        );
    }

    #[test]
    fn oversized_length_prefix_is_rejected_before_allocating() {
        let (mut peer, mut conn) = pair();
        peer.write_all(&u32::MAX.to_le_bytes()).unwrap();
        let err = recv::<String>(&mut conn, handshake_deadline()).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn a_session_ends_with_its_connection() {
        let (client, server) = pair();
        watch(&server).unwrap();
        let session = Session {
            _state: (),
            conn: server,
        };
        assert!(session.is_live());
        drop(client);
        let deadline = Instant::now() + Duration::from_secs(5);
        while session.is_live() {
            assert!(Instant::now() < deadline, "close never observed");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Clients that leave have their state dropped as later ones arrive;
    /// clients that stay keep theirs.
    #[test]
    fn serve_releases_departed_clients() {
        let addr = {
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            l.local_addr().unwrap().to_string()
        };
        let token = Arc::new(());
        let (bind, held) = (addr.clone(), token.clone());
        std::thread::spawn(move || {
            serve(&bind, "test", move |conn, deadline| {
                send(conn, &"hi", deadline)?;
                Ok(Some(held.clone()))
            })
        });
        let join = || {
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                if let Ok(mut c) = TcpStream::connect(&addr) {
                    let _: String = recv(&mut c, deadline).unwrap();
                    return c;
                }
                assert!(Instant::now() < deadline, "server never bound");
                std::thread::sleep(Duration::from_millis(5));
            }
        };
        let stays = join();
        for _ in 0..50 {
            drop(join());
        }
        // Each arrival reaps those before it; poll until the last close lands.
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let _probe = join();
            // Ours, the handshake closure's, `stays`, and the probe.
            if Arc::strong_count(&token) <= 5 {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "{} handles still held",
                Arc::strong_count(&token)
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        drop(stays);
    }
}
