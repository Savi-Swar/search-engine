//! A compiled HTTP/1.1 load generator for the serving benchmarks.
//!
//! The Python generator in `bench/load.py` shares a process and the GIL with
//! its own bookkeeping, and on a 4-core runner it reached 99% of a core before
//! the server did. This one runs the same two loads, driven by a JSON spec that
//! `bench/loadgen.py` writes, and returns the raw samples; the summary
//! (percentiles, sustained share) is computed in Python by the same code that
//! summarises the Python generator, so the two can be compared row for row.
//!
//! - closed loop: `concurrency` clients, each on its own keep-alive
//!   connection, sends the next request when the last one is answered; request
//!   paths come from `sequence`, taken in order by whichever client is free;
//! - open loop: requests leave at the scheduled `offsets` (seconds from the
//!   start) whether or not earlier ones were answered; latency is measured
//!   from the scheduled time; a request whose turn comes while `max_in_flight`
//!   are open is shed; `drain` seconds after the schedule ends, what is still
//!   open is cancelled (unfinished).
//!
//! Statuses: an HTTP status, or 0 (transport error), -1 (shed), -2
//! (unfinished), as in `bench/load.py`.

use std::convert::Infallible;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use bytes::Bytes;
use http_body_util::{BodyExt, Empty, Full};
use hyper::client::conn::http1 as client_http1;
use hyper::server::conn::http1 as server_http1;
use hyper::service::service_fn;
use hyper::{Request, Response};
use hyper_util::rt::TokioIo;
use serde::{Deserialize, Serialize};
use tokio::net::{TcpListener, TcpStream};

pub const TRANSPORT_ERROR: i32 = 0;
pub const SHED: i32 = -1;
pub const UNFINISHED: i32 = -2;

#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Spec {
    Closed {
        /// `host:port`
        addr: String,
        /// Request paths with their query strings, already encoded.
        paths: Vec<String>,
        /// Indices into `paths`, taken in turn (wrapping around).
        sequence: Vec<usize>,
        concurrency: usize,
        warmup: f64,
        seconds: f64,
    },
    Open {
        addr: String,
        paths: Vec<String>,
        /// Scheduled send times, seconds from the start, ascending.
        offsets: Vec<f64>,
        /// The path index of each scheduled request.
        picks: Vec<usize>,
        warmup: f64,
        seconds: f64,
        max_in_flight: usize,
        drain: f64,
    },
}

#[derive(Debug, Default, Serialize)]
pub struct ClosedOut {
    /// Latency in ms of every 200 sent after the warm-up.
    pub external_ms: Vec<f64>,
    /// The server's `took_ms` of those answers, where the body had one.
    pub took_ms: Vec<f64>,
    /// Every non-200 answer or transport failure, warm-up included.
    pub errors: u64,
    /// Seconds from the end of the warm-up to the last client's stop.
    pub wall_s: f64,
}

#[derive(Debug, Default, Serialize)]
pub struct OpenOut {
    /// `(scheduled offset from the end of the warm-up, latency ms or None, status)`
    /// for every request scheduled after the warm-up.
    pub records: Vec<(f64, Option<f64>, i32)>,
    /// Completion time from the end of the warm-up of each window request answered 200.
    pub finished_at: Vec<f64>,
    /// How late each window request was sent, in ms.
    pub send_lag_ms: Vec<f64>,
    /// The server's `took_ms` of each window 200.
    pub took_ms: Vec<f64>,
    /// Seconds from the start to the end of the drain.
    pub wall_s: f64,
}

type Sender = client_http1::SendRequest<Empty<Bytes>>;

#[derive(Deserialize)]
struct Took {
    took_ms: Option<f64>,
}

async fn connect(addr: &str) -> Option<Sender> {
    let stream = TcpStream::connect(addr).await.ok()?;
    stream.set_nodelay(true).ok()?;
    let (tx, conn) = client_http1::handshake(TokioIo::new(stream)).await.ok()?;
    tokio::spawn(async move {
        let _ = conn.await;
    });
    Some(tx)
}

/// One GET on `tx`: the status and, for a 200, the body's `took_ms`.
/// `Err` means the connection is unusable.
async fn get(tx: &mut Sender, addr: &str, path: &str) -> Result<(u16, Option<f64>), ()> {
    tx.ready().await.map_err(|_| ())?;
    let req = Request::get(path)
        .header("host", addr)
        .body(Empty::new())
        .map_err(|_| ())?;
    let resp = tx.send_request(req).await.map_err(|_| ())?;
    let status = resp.status().as_u16();
    let body = resp.into_body().collect().await.map_err(|_| ())?.to_bytes();
    let took = if status == 200 {
        serde_json::from_slice::<Took>(&body)
            .ok()
            .and_then(|t| t.took_ms)
    } else {
        None
    };
    Ok((status, took))
}

pub async fn closed(
    addr: &str,
    paths: &[String],
    sequence: &[usize],
    concurrency: usize,
    warmup: f64,
    seconds: f64,
) -> ClosedOut {
    assert!(!sequence.is_empty(), "empty sequence");
    let t0 = Instant::now();
    let stop = warmup + seconds;
    let next = Arc::new(AtomicUsize::new(0));
    let paths: Arc<Vec<String>> = Arc::new(paths.to_vec());
    let sequence: Arc<Vec<usize>> = Arc::new(sequence.to_vec());
    let mut tasks = Vec::with_capacity(concurrency);
    for _ in 0..concurrency {
        let (addr, paths, sequence, next) = (
            addr.to_string(),
            paths.clone(),
            sequence.clone(),
            next.clone(),
        );
        tasks.push(tokio::spawn(async move {
            let mut out = ClosedOut::default();
            let mut tx: Option<Sender> = None;
            while t0.elapsed().as_secs_f64() < stop {
                let i = next.fetch_add(1, Ordering::Relaxed) % sequence.len();
                let path = &paths[sequence[i]];
                if tx.is_none() {
                    tx = connect(&addr).await;
                    if tx.is_none() {
                        out.errors += 1;
                        tokio::time::sleep(Duration::from_millis(1)).await;
                        continue;
                    }
                }
                let sent = t0.elapsed().as_secs_f64();
                match get(tx.as_mut().expect("connected"), &addr, path).await {
                    Ok((200, took)) => {
                        if sent >= warmup {
                            out.external_ms
                                .push((t0.elapsed().as_secs_f64() - sent) * 1e3);
                            if let Some(t) = took {
                                out.took_ms.push(t);
                            }
                        }
                    }
                    Ok(_) => out.errors += 1,
                    Err(()) => {
                        out.errors += 1;
                        tx = None;
                    }
                }
            }
            out
        }));
    }
    let mut out = ClosedOut::default();
    for t in tasks {
        let r = t.await.expect("client task");
        out.external_ms.extend(r.external_ms);
        out.took_ms.extend(r.took_ms);
        out.errors += r.errors;
    }
    out.wall_s = t0.elapsed().as_secs_f64() - warmup;
    out
}

#[allow(clippy::too_many_arguments)]
pub async fn open(
    addr: &str,
    paths: &[String],
    offsets: &[f64],
    picks: &[usize],
    warmup: f64,
    seconds: f64,
    max_in_flight: usize,
    drain: f64,
) -> OpenOut {
    assert_eq!(offsets.len(), picks.len(), "one pick per offset");
    let t0 = Instant::now();
    let pool: Arc<Mutex<Vec<Sender>>> = Arc::new(Mutex::new(Vec::new()));
    let in_flight = Arc::new(AtomicUsize::new(0));
    let paths: Arc<Vec<String>> = Arc::new(paths.to_vec());
    let mut out = OpenOut::default();
    // (scheduled offset, handle) of every request sent inside the window.
    let mut tasks = Vec::new();
    for (&off, &pick) in offsets.iter().zip(picks) {
        tokio::time::sleep_until((t0 + Duration::from_secs_f64(off)).into()).await;
        let now = t0.elapsed().as_secs_f64();
        if in_flight.load(Ordering::Relaxed) >= max_in_flight {
            if off >= warmup {
                out.records.push((off - warmup, None, SHED));
            }
            continue;
        }
        if off >= warmup {
            out.send_lag_ms.push((now - off) * 1e3);
        }
        in_flight.fetch_add(1, Ordering::Relaxed);
        let (addr, paths, pool, in_flight) = (
            addr.to_string(),
            paths.clone(),
            pool.clone(),
            in_flight.clone(),
        );
        let handle = tokio::spawn(async move {
            let pooled = pool.lock().expect("pool").pop();
            let tx = match pooled {
                Some(tx) => Some(tx),
                None => connect(&addr).await,
            };
            let (status, took) = match tx {
                None => (TRANSPORT_ERROR, None),
                Some(mut tx) => match get(&mut tx, &addr, &paths[pick]).await {
                    Ok((s, took)) => {
                        pool.lock().expect("pool").push(tx);
                        (i32::from(s), took)
                    }
                    Err(()) => (TRANSPORT_ERROR, None),
                },
            };
            in_flight.fetch_sub(1, Ordering::Relaxed);
            (t0.elapsed().as_secs_f64(), status, took)
        });
        if off >= warmup {
            tasks.push((off, handle));
        }
    }
    let end = t0 + Duration::from_secs_f64(warmup + seconds);
    tokio::time::sleep_until(end.into()).await;
    let deadline = end + Duration::from_secs_f64(drain);
    for (off, mut handle) in tasks {
        match tokio::time::timeout_at(deadline.into(), &mut handle).await {
            Ok(Ok((done, status, took))) => {
                let lat = (status == 200).then_some((done - off) * 1e3);
                out.records.push((off - warmup, lat, status));
                if status == 200 {
                    out.finished_at.push(done - warmup);
                    if let Some(t) = took {
                        out.took_ms.push(t);
                    }
                }
            }
            Ok(Err(_)) => out.records.push((off - warmup, None, TRANSPORT_ERROR)),
            Err(_) => {
                handle.abort();
                out.records.push((off - warmup, None, UNFINISHED));
            }
        }
    }
    out.records.sort_by(|a, b| a.0.total_cmp(&b.0));
    out.wall_s = t0.elapsed().as_secs_f64();
    out
}

pub async fn run(spec: Spec) -> serde_json::Value {
    match spec {
        Spec::Closed {
            addr,
            paths,
            sequence,
            concurrency,
            warmup,
            seconds,
        } => serde_json::to_value(
            closed(&addr, &paths, &sequence, concurrency, warmup, seconds).await,
        ),
        Spec::Open {
            addr,
            paths,
            offsets,
            picks,
            warmup,
            seconds,
            max_in_flight,
            drain,
        } => serde_json::to_value(
            open(
                &addr,
                &paths,
                &offsets,
                &picks,
                warmup,
                seconds,
                max_in_flight,
                drain,
            )
            .await,
        ),
    }
    .expect("serialise")
}

/// A server that answers every request with `{"took_ms": 0.0}` after
/// `delay`: the generator's own ceiling, with nothing else to wait for.
pub async fn null_server(listener: TcpListener, delay: Duration) {
    loop {
        let Ok((stream, _)) = listener.accept().await else {
            continue;
        };
        let _ = stream.set_nodelay(true);
        tokio::spawn(async move {
            let svc = service_fn(move |_req| async move {
                if !delay.is_zero() {
                    tokio::time::sleep(delay).await;
                }
                Ok::<_, Infallible>(Response::new(Full::new(Bytes::from_static(
                    b"{\"took_ms\": 0.0}",
                ))))
            });
            let _ = server_http1::Builder::new()
                .serve_connection(TokioIo::new(stream), svc)
                .await;
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn server(delay_ms: u64) -> String {
        let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap().to_string();
        tokio::spawn(null_server(l, Duration::from_millis(delay_ms)));
        addr
    }

    fn paths() -> Vec<String> {
        vec!["/search?q=a".into(), "/search?q=b".into()]
    }

    #[tokio::test]
    async fn closed_loop_counts_answers_after_the_warmup_only() {
        let addr = server(0).await;
        let out = closed(&addr, &paths(), &[0, 1], 4, 0.1, 0.2).await;
        assert!(!out.external_ms.is_empty());
        assert_eq!(out.errors, 0);
        assert_eq!(out.took_ms.len(), out.external_ms.len());
        assert!(out.took_ms.iter().all(|&t| t == 0.0));
        assert!(out.wall_s >= 0.2 && out.wall_s < 1.0, "{}", out.wall_s);
    }

    #[tokio::test]
    async fn closed_loop_latency_includes_the_servers_delay() {
        let addr = server(20).await;
        let out = closed(&addr, &paths(), &[0], 2, 0.0, 0.3).await;
        assert!(out.external_ms.iter().all(|&l| l >= 20.0));
        // Two clients, each waiting 20 ms per answer: at most ~30 in 0.3 s.
        assert!(out.external_ms.len() <= 32, "{}", out.external_ms.len());
    }

    #[tokio::test]
    async fn closed_loop_against_nothing_counts_errors() {
        let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap().to_string();
        drop(l);
        let out = closed(&addr, &paths(), &[0], 1, 0.0, 0.05).await;
        assert!(out.errors > 0);
        assert!(out.external_ms.is_empty());
    }

    #[tokio::test]
    async fn open_loop_records_every_window_request_from_its_scheduled_time() {
        let addr = server(5).await;
        let offsets: Vec<f64> = (0..40).map(|i| i as f64 * 0.01).collect();
        let picks = vec![1; offsets.len()];
        let out = open(&addr, &paths(), &offsets, &picks, 0.1, 0.3, 64, 1.0).await;
        // Offsets 0.10 .. 0.39 are in the window (30 of them).
        assert_eq!(out.records.len(), 30);
        assert_eq!(out.send_lag_ms.len(), 30);
        assert!(out.records.iter().all(|r| r.2 == 200));
        assert!((out.records[0].0 - 0.0).abs() < 1e-9);
        assert!(out.records.iter().all(|r| r.1.unwrap() >= 5.0));
        assert_eq!(out.finished_at.len(), 30);
        assert_eq!(out.took_ms.len(), 30);
    }

    #[tokio::test]
    async fn open_loop_sheds_above_max_in_flight() {
        let addr = server(200).await;
        let offsets = vec![0.0, 0.001, 0.002, 0.003];
        let out = open(&addr, &paths(), &offsets, &[0, 0, 0, 0], 0.0, 0.01, 2, 1.0).await;
        let shed = out.records.iter().filter(|r| r.2 == SHED).count();
        let ok = out.records.iter().filter(|r| r.2 == 200).count();
        assert_eq!((shed, ok), (2, 2));
    }

    #[tokio::test]
    async fn open_loop_cancels_what_the_drain_does_not_finish() {
        let addr = server(500).await;
        let out = open(&addr, &paths(), &[0.0], &[0], 0.0, 0.01, 8, 0.05).await;
        assert_eq!(out.records, vec![(0.0, None, UNFINISHED)]);
        assert!(out.finished_at.is_empty());
        assert!(out.wall_s < 0.4, "{}", out.wall_s);
    }

    #[tokio::test]
    async fn the_spec_is_read_from_json() {
        let addr = server(0).await;
        let spec: Spec = serde_json::from_value(serde_json::json!({
            "kind": "open", "addr": addr, "paths": ["/health"], "offsets": [0.0, 0.01],
            "picks": [0, 0], "warmup": 0.0, "seconds": 0.05, "max_in_flight": 4, "drain": 1.0
        }))
        .unwrap();
        let v = run(spec).await;
        assert_eq!(v["records"].as_array().unwrap().len(), 2);
    }
}
