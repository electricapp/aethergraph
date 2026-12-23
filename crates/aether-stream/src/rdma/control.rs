//! TCP control plane for RDMA advertisement and QP endpoint exchange.
//!
//! GPU nodes connect via TCP, exchange QP endpoints for bidirectional
//! RDMA connection, then perform one-sided RDMA reads directly into
//! GPU memory to fetch node features at <5μs without waking the CPU.
//!
//! The advertisement is parsed into a [`RemoteTable`] the moment it
//! arrives; nothing past [`connect_with_qp`] sees the raw schema.

use super::context::RdmaContext;
use super::layout::RemoteTable;
use super::qp::{DEFAULT_QP_CAP, QpEndpoint, RESPONDER_QP_CAP, RdmaQp};
use super::session;
use crate::feature_table::FeatureSchema;
use serde::{Deserialize, Serialize};
use std::io;
use std::net::TcpStream;
use std::time::Instant;

/// Advertisement sent to GPU nodes over the TCP control channel.
///
/// The region exposed for one-sided reads is bounded by `schema.node_count`
/// slots of `schema.slot_size` bytes starting at `base_addr`. Clients parse
/// it into a [`RemoteTable`], which proves that span and checks every node
/// id against it. No separate region-length field is carried because
/// `schema.node_count` already pins the logical slot count and the server
/// registers at least `node_count * slot_size` bytes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RdmaAdvertisement {
    /// Base virtual address of the feature table (for computing RDMA offsets).
    pub base_addr: u64,
    /// Remote key from `ibv_reg_mr` — needed for RDMA reads.
    pub rkey: u32,
    /// Feature table layout so the reader knows slot sizes and offsets.
    pub schema: FeatureSchema,
}

/// Server-side response: advertisement + server's QP endpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct ServerHello {
    advertisement: RdmaAdvertisement,
    server_endpoint: QpEndpoint,
}

/// Client-side response: client's QP endpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct ClientHello {
    client_endpoint: QpEndpoint,
}

/// Server's last word: whether its QP reached RTR against the client's
/// endpoint. A client posts nothing until it has read `Ok`.
#[derive(Debug, Clone, Serialize, Deserialize)]
enum ServerAck {
    Ok,
    Err(String),
}

/// Serve RDMA advertisements, without a QP exchange, to connecting nodes.
///
/// Blocks forever, accepting connections and sending the advertisement.
/// Run this in a dedicated thread.
///
/// # Trust model
/// This handshake is UNAUTHENTICATED. The advertisement carries the MR `rkey`
/// and `base_addr`, so any TCP peer that connects can obtain everything needed
/// to issue one-sided RDMA reads against the registered region — i.e. the
/// region is effectively readable by every host that can reach this port. The
/// region is registered `IBV_ACCESS_REMOTE_READ` only (no remote write/atomic),
/// so exposure is limited to reading feature bytes. Deploy this only on a
/// trusted fabric / private network, or front it with an authenticated channel.
pub fn serve_control_plane(bind_addr: &str, advertisement: &RdmaAdvertisement) -> io::Result<()> {
    session::serve(bind_addr, "RDMA control plane", |conn, deadline| {
        session::send(conn, advertisement, deadline)?;
        Ok(None::<()>)
    })
}

/// Serve RDMA advertisements with bidirectional QP endpoint exchange.
///
/// For each connecting client:
/// 1. Creates a server-side responder QP
/// 2. Sends advertisement + server QP endpoint
/// 3. Receives client QP endpoint
/// 4. Connects the server QP to it and answers whether that worked, so the
///    client never posts against a QP not yet ready to receive
///
/// Blocks forever. Run in a dedicated thread.
///
/// # Concurrency and lifetime
/// Handshakes run one at a time, so a stalled client delays others by at
/// most the handshake timeout. A server QP lives as long as the control
/// connection that set it up: [`connect_with_qp`] keeps that connection inside
/// the client's QP, and when it closes the server releases its side before
/// serving the next client. Server QPs post nothing, so they share the
/// context's CQ.
///
/// # Trust model
/// Like [`serve_control_plane`], the handshake is UNAUTHENTICATED — any peer
/// that connects receives the MR `rkey` + `base_addr` and can read the
/// registered (REMOTE_READ-only) region. Deploy on a trusted fabric only.
pub fn serve_control_plane_with_qp(
    bind_addr: &str,
    advertisement: &RdmaAdvertisement,
    ctx: &RdmaContext,
) -> io::Result<()> {
    session::serve(
        bind_addr,
        "RDMA control plane (QP exchange)",
        |conn, deadline| serve_one(conn, deadline, advertisement, ctx),
    )
}

fn serve_one(
    conn: &mut TcpStream,
    deadline: Instant,
    advertisement: &RdmaAdvertisement,
    ctx: &RdmaContext,
) -> io::Result<Option<RdmaQp>> {
    let qp = RdmaQp::create_with_cqs(ctx, &RESPONDER_QP_CAP, ctx.cq(), ctx.cq())?;
    let hello = ServerHello {
        advertisement: advertisement.clone(),
        server_endpoint: qp.endpoint(ctx),
    };
    session::send(conn, &hello, deadline)?;

    let client: ClientHello = session::recv(conn, deadline)?;
    let connected = qp.connect(ctx, &client.client_endpoint);
    let ack = match &connected {
        Ok(_) => ServerAck::Ok,
        Err(e) => ServerAck::Err(e.to_string()),
    };
    // Tell the client either way; a send failure only matters on success.
    let sent = session::send(conn, &ack, deadline);
    let qp = connected?;
    sent?;
    Ok(Some(qp))
}

/// Fetch the RDMA advertisement from a [`serve_control_plane`] server.
///
/// Used by GPU nodes to discover the feature table's memory layout.
pub fn fetch_advertisement(addr: &str) -> io::Result<RdmaAdvertisement> {
    let mut conn = TcpStream::connect(addr)?;
    session::recv(&mut conn, session::handshake_deadline())
}

/// Fetch the advertisement, parse it, and exchange QP endpoints with the
/// server.
///
/// Returns the validated remote table and the connected client QP, once the
/// server has confirmed its side reached RTR — the QP is ready to post. It
/// carries the control connection, so dropping it releases the server's QP
/// too.
pub fn connect_with_qp(addr: &str, ctx: &RdmaContext) -> io::Result<(RemoteTable, RdmaQp)> {
    let mut conn = TcpStream::connect(addr)?;
    let deadline = session::handshake_deadline();

    let server: ServerHello = session::recv(&mut conn, deadline)?;
    let adv = &server.advertisement;
    let table = RemoteTable::parse(adv.base_addr, adv.rkey, &adv.schema)?;

    let qp = RdmaQp::create(ctx, &DEFAULT_QP_CAP)?;
    let hello = ClientHello {
        client_endpoint: qp.endpoint(ctx),
    };
    session::send(&mut conn, &hello, deadline)?;
    let qp = qp.connect(ctx, &server.server_endpoint)?;

    match session::recv(&mut conn, deadline)? {
        ServerAck::Ok => Ok((table, qp.with_session(conn))),
        ServerAck::Err(e) => Err(io::Error::other(format!(
            "server refused the connection: {e}"
        ))),
    }
}
