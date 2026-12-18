//! Compiled query coordinator: `search_engine/coordinator.py`'s rules in one
//! tokio process.
//!
//! Every shard is an ordinary `search_engine.serve` process. A query first
//! tries one round trip: the coordinator analyzes it with the shards' analyzer
//! (`searchcore::analyzer`), keeps each replica's document count, total length
//! and per-term document frequencies tagged with the replica's generation
//! token, fetches only terms it has not seen (`GET /stats?terms=`), and sends
//! `GET /search?...&stats=&gen=` to the first replica each group offers. A
//! shard whose generation moved on answers 409. Any answer there but a 2xx (a
//! connection error, a 5xx, any 4xx) drops that replica's cache, marks it down
//! when it failed to answer or answered 5xx, and runs the query in two phases
//! (`/stats?q=` on one replica of every group, then `/search?stats=`), which
//! decide what the caller sees.
//!
//! In the two phases replicas are tried in rotation; one that fails
//! (connection error, 5xx) is skipped for the cooldown and the next is used. A
//! group with no reachable replica makes the query fail with 503 rather than
//! return a partial result.
//!
//! Where this differs from the Python coordinator, on purpose:
//! - several requests may be in a replica's cache update at once (and on
//!   several threads with `SE_COORD_THREADS`), so a fetched answer is merged
//!   into the cache entry only while that entry is of the answer's generation;
//!   otherwise every term of the query is fetched again. A cached number is
//!   therefore always of its entry's generation, and the shard's check of
//!   `gen` still decides whether a score is served.
//! - a 2xx whose body is not the expected JSON (not JSON, a missing field, a
//!   count that is not a non-negative integer, sums past 64 bits) falls back
//!   on the one-trip path and is a 502 in the two phases (Python raises a 500).
//! - every group's request runs to its end before a failure is acted on, so a
//!   hung replica delays the fallback by up to the timeout; Python falls back
//!   on the first failure and lets the others finish behind it. The timeout
//!   (10 s) covers a whole request, where httpx's applies to each of connect,
//!   write and read.
//! - connections to a replica are not capped (httpx stops at 100), so a burst
//!   of callers opens as many; a connection the shard refuses is a failed
//!   request like any other.
//! - replicas are `http://` only (no TLS, no proxy from the environment);
//!   `check_replicas` refuses anything else at start.
//! - `SE_COORD_LEAD=1` (off by default; Python has no such switch) searches
//!   in two rounds on the one-trip path: shard 0's group first, then every
//!   other group at once with `floor=` set to the k-th score shard 0 returned
//!   (`kth_floor`; none when it returned fewer than k hits). The k-th score of
//!   one shard over the summed statistics is a lower bound on the whole
//!   collection's, so a floored shard still returns every document that can
//!   reach the top k (`Bm25Params::floor` in searchcore) and the merge is the
//!   same; a shard that ignores `floor=` (serve) returns its whole top k,
//!   which merges to the same result too. A failure in either round falls back
//!   on the two phases, which never use a floor. `/health` counts the queries
//!   served in two rounds (`lead`) and those whose second round carried a
//!   floor (`floored`).
//! - only `/search` and `/health` exist (no `/docs`), a refused request's
//!   `detail` is one string where FastAPI lists error objects, and JSON keys
//!   come out in alphabetical order.

use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use bytes::Bytes;
use futures_util::future::join_all;
use http_body_util::{BodyExt, Empty, Full};
use hyper::body::Incoming;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, Uri};
use hyper_util::client::legacy::Client;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::rt::{TokioExecutor, TokioIo, TokioTimer};
use searchcore::analyzer::Analyzer;
use serde_json::{Map, Value, json};
use tokio::net::TcpListener;

/// `SE_SHARDS`: groups separated by `;`, replicas within a group by `,`;
/// trailing slashes and empty entries dropped.
pub fn parse_shards(spec: &str) -> Vec<Vec<String>> {
    spec.split(';')
        .map(|g| {
            g.split(',')
                .map(|r| r.trim().trim_end_matches('/').to_string())
                .filter(|r| !r.is_empty())
                .collect::<Vec<_>>()
        })
        .filter(|g| !g.is_empty())
        .collect()
}

/// Percent-encode a query-string value (everything but unreserved bytes).
pub fn encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for &b in s.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// Decode a query-string value: `+` is a space, `%XX` a byte; bytes that are
/// not UTF-8 become U+FFFD and a malformed escape stays as written.
pub fn decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        let hex = |x: u8| (x as char).to_digit(16).map(|d| d as u8);
        match b[i] {
            b'+' => out.push(b' '),
            b'%' if i + 2 < b.len() && hex(b[i + 1]).is_some() && hex(b[i + 2]).is_some() => {
                out.push(hex(b[i + 1]).unwrap() * 16 + hex(b[i + 2]).unwrap());
                i += 2;
            }
            c => out.push(c),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// The pairs of a query string, decoded; a later key wins.
pub fn parse_query(query: &str) -> HashMap<String, String> {
    query
        .split('&')
        .filter(|p| !p.is_empty())
        .map(|p| {
            let (k, v) = p.split_once('=').unwrap_or((p, ""));
            (decode(k), decode(v))
        })
        .collect()
}

struct GroupState {
    down_until: HashMap<String, Instant>,
    rr: usize,
}

/// One shard group: its replicas, which of them are cooling down, and the
/// rotation.
pub struct Group {
    pub replicas: Vec<String>,
    state: Mutex<GroupState>,
}

impl Group {
    fn new(replicas: Vec<String>) -> Self {
        let state = GroupState {
            down_until: HashMap::new(),
            rr: 0,
        };
        Group {
            replicas,
            state: Mutex::new(state),
        }
    }

    /// Replicas to try, in order: healthy ones first, rotating.
    pub fn candidates(&self, now: Instant) -> Vec<String> {
        let mut s = self.state.lock().unwrap();
        let n = self.replicas.len();
        let order: Vec<&String> = (0..n).map(|i| &self.replicas[(s.rr + i) % n]).collect();
        s.rr = (s.rr + 1) % n;
        let up = |r: &&&String| s.down_until.get(**r).is_none_or(|t| *t <= now);
        let healthy = order.iter().filter(up);
        let cooling = order.iter().filter(|r| !up(r));
        healthy.chain(cooling).map(|r| (*r).clone()).collect()
    }

    fn mark_down(&self, replica: &str, until: Instant) {
        let mut s = self.state.lock().unwrap();
        s.down_until.insert(replica.to_string(), until);
    }

    fn mark_up(&self, replica: &str) {
        self.state.lock().unwrap().down_until.remove(replica);
    }

    fn cooling(&self, replica: &str, now: Instant) -> bool {
        let s = self.state.lock().unwrap();
        s.down_until.get(replica).is_some_and(|t| *t > now)
    }
}

/// One replica's collection statistics at one generation; `df` holds the terms
/// seen so far.
struct ReplicaStats {
    generation: String,
    num_docs: u64,
    total_len: u64,
    df: HashMap<String, u64>,
}

/// What one query takes from a replica's statistics: the numbers for its terms,
/// in the terms' order.
struct Snap {
    generation: String,
    num_docs: u64,
    total_len: u64,
    df: Vec<u64>,
}

impl ReplicaStats {
    /// The snapshot for `terms`, when every one of them is here.
    fn snap(&self, terms: &[String]) -> Option<Snap> {
        let df = terms
            .iter()
            .map(|t| self.df.get(t).copied())
            .collect::<Option<Vec<u64>>>()?;
        Some(Snap {
            generation: self.generation.clone(),
            num_docs: self.num_docs,
            total_len: self.total_len,
            df,
        })
    }
}

/// The one-trip path could not answer; run the two phases.
#[derive(Debug)]
struct Fallback;

/// An answer for the caller that is not a 200.
#[derive(Debug, PartialEq)]
pub struct HttpError {
    pub status: u16,
    pub detail: String,
}

fn err(status: u16, detail: impl Into<String>) -> HttpError {
    HttpError {
        status,
        detail: detail.into(),
    }
}

pub struct Config {
    pub cooldown: Duration,
    pub timeout: Duration,
    /// A replica's cached terms are cut back to the query's when they pass this.
    pub cache_terms: usize,
    pub one_trip: bool,
    /// Two rounds on the one-trip path: shard 0's group first, its k-th
    /// score the other groups' `floor` (`SE_COORD_LEAD=1`).
    pub lead: bool,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            cooldown: Duration::from_secs(5),
            timeout: Duration::from_secs(10),
            cache_terms: 1_000_000,
            one_trip: true,
            lead: false,
        }
    }
}

#[derive(Default)]
struct Counts {
    one_trip: AtomicU64,
    two_phase: AtomicU64,
    stale: AtomicU64,
    stats_fetches: AtomicU64,
    lead: AtomicU64,
    floored: AtomicU64,
}

pub struct Coordinator {
    pub groups: Vec<Group>,
    /// The group of each replica (the last group naming it, as in Python).
    group_of: HashMap<String, usize>,
    config: Config,
    client: Client<HttpConnector, Empty<Bytes>>,
    cache: Mutex<HashMap<String, ReplicaStats>>,
    counts: Counts,
    analyzer: Analyzer,
}

/// The floor a lead shard's `/search` answer gives the other shards: the
/// smallest of its first `k` scores, when it returned at least `k` hits and
/// they are all finite numbers. Scores are an `f32` written in full, so the
/// `f64` read here, written with `Display` (shortest round trip), names it
/// exactly; the shard rounds what it reads down to an `f32` in any case.
pub fn kth_floor(answer: &Value, k: usize) -> Option<f64> {
    let hits = answer.get("hits")?.as_array()?;
    if k == 0 || hits.len() < k {
        return None;
    }
    let mut floor = f64::INFINITY;
    for h in &hits[..k] {
        let s = h.get("score")?.as_f64()?;
        if !s.is_finite() {
            return None;
        }
        floor = floor.min(s);
    }
    Some(floor)
}

/// The generation of a `/stats` body as the string sent back as `gen`.
fn generation(body: &Value) -> Option<String> {
    match body.get("generation")? {
        Value::String(s) => Some(s.clone()),
        Value::Null => None,
        other => Some(other.to_string()),
    }
}

fn stats_numbers(body: &Value) -> Option<(u64, u64, &Map<String, Value>)> {
    Some((
        body.get("num_docs")?.as_u64()?,
        body.get("total_len")?.as_u64()?,
        body.get("df")?.as_object()?,
    ))
}

/// The collection statistics sent to every shard, `df` in the terms' order.
fn stats_json(num_docs: u64, total_len: u64, df: &[(&str, u64)]) -> String {
    let df = df
        .iter()
        .map(|(t, n)| format!("{}: {n}", Value::String((*t).to_string())))
        .collect::<Vec<_>>()
        .join(", ");
    format!("{{\"num_docs\": {num_docs}, \"total_len\": {total_len}, \"df\": {{{df}}}}}")
}

/// How long an idle connection to a shard is kept.
const POOL_IDLE: Duration = Duration::from_secs(2);

/// `SE_SHARD_COOLDOWN_S`: seconds a failed replica is skipped (default 5). A
/// negative value means no cooldown, as in Python; anything that is not a
/// number is refused.
pub fn parse_cooldown(text: Option<&str>) -> Result<Duration, String> {
    let Some(text) = text else {
        return Ok(Duration::from_secs(5));
    };
    match text.trim().parse::<f64>() {
        Ok(s) if s.is_nan() => Err(format!("SE_SHARD_COOLDOWN_S={text:?} is not a number")),
        // a day is as good as forever, and keeps `Instant + cooldown` in range
        Ok(s) => Ok(Duration::from_secs_f64(s.clamp(0.0, 86_400.0))),
        Err(_) => Err(format!("SE_SHARD_COOLDOWN_S={text:?} is not a number")),
    }
}

/// Every replica must be a plain `http://` URL: this client has no TLS.
pub fn check_replicas(groups: &[Vec<String>]) -> Result<(), String> {
    for r in groups.iter().flatten() {
        let ok = r.strip_prefix("http://").is_some_and(|rest| {
            !rest.is_empty() && !rest.starts_with('/') && !rest.contains(['?', '#', '@'])
        });
        if !ok {
            return Err(format!("replica {r:?} is not an http://host[:port] URL"));
        }
    }
    Ok(())
}

/// `k` as pydantic reads an integer from a query string: white space around
/// it, a sign, single underscores between digits and a fraction of zeros are
/// accepted. A value past 64 bits is still an integer (the nearest one that
/// fits, so it is out of range rather than malformed).
pub fn parse_k(text: &str) -> Option<i64> {
    let s = text.trim();
    let (negative, s) = match s.as_bytes().first()? {
        b'-' => (true, &s[1..]),
        b'+' => (false, &s[1..]),
        _ => (false, s),
    };
    let (int, frac) = match s.split_once('.') {
        Some((int, frac)) => (int, Some(frac)),
        None => (s, None),
    };
    if frac.is_some_and(|f| f.is_empty() || f.bytes().any(|b| b != b'0')) || s.len() > 4300 {
        return None;
    }
    let mut value: i64 = 0;
    let mut last = b'_';
    for b in int.bytes() {
        match b {
            b'0'..=b'9' => {
                let d = i64::from(b - b'0');
                value = value.saturating_mul(10).saturating_add(d);
            }
            b'_' if last != b'_' => {}
            _ => return None,
        }
        last = b;
    }
    if last == b'_' {
        // empty, or an underscore at an end
        return None;
    }
    Some(if negative { -value } else { value })
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

impl Coordinator {
    pub fn new(groups: Vec<Vec<String>>, config: Config) -> Self {
        let mut group_of = HashMap::new();
        for (i, g) in groups.iter().enumerate() {
            for r in g {
                group_of.insert(r.clone(), i);
            }
        }
        let mut connector = HttpConnector::new();
        connector.set_nodelay(true);
        let client = Client::builder(TokioExecutor::new())
            .pool_timer(TokioTimer::new())
            // under uvicorn's 5 s keep-alive, so a pooled connection is not
            // one the shard is about to close (a request written into a
            // closing connection is an error, and would mark the replica down)
            .pool_idle_timeout(POOL_IDLE)
            .build(connector);
        Coordinator {
            groups: groups.into_iter().map(Group::new).collect(),
            group_of,
            config,
            client,
            cache: Mutex::new(HashMap::new()),
            counts: Counts::default(),
            analyzer: Analyzer::new(),
        }
    }

    /// The counts `/health` reports under `queries`.
    pub fn counts(&self) -> Value {
        json!({
            "one_trip": self.counts.one_trip.load(Relaxed),
            "two_phase": self.counts.two_phase.load(Relaxed),
            "stale": self.counts.stale.load(Relaxed),
            "stats_fetches": self.counts.stats_fetches.load(Relaxed),
            "lead": self.counts.lead.load(Relaxed),
            "floored": self.counts.floored.load(Relaxed),
        })
    }

    /// GET `path` on `replica`: the status and body, or why no answer came (a
    /// bad URL, a connection error, a timeout).
    async fn get(
        &self,
        replica: &str,
        path: &str,
        params: &[(&str, &str)],
    ) -> Result<(u16, Bytes), String> {
        let query = params
            .iter()
            .map(|(k, v)| format!("{k}={}", encode(v)))
            .collect::<Vec<_>>()
            .join("&");
        let sep = if query.is_empty() { "" } else { "?" };
        let uri: Uri = format!("{replica}{path}{sep}{query}")
            .parse()
            .map_err(|e| format!("bad URL for {replica}: {e}"))?;
        let answer = async {
            let resp = self.client.get(uri).await.map_err(|e| e.to_string())?;
            let status = resp.status().as_u16();
            let body = resp
                .into_body()
                .collect()
                .await
                .map_err(|e| e.to_string())?;
            Ok::<_, String>((status, body.to_bytes()))
        };
        match tokio::time::timeout(self.config.timeout, answer).await {
            Ok(r) => r,
            Err(_) => Err(format!("timeout from {replica}")),
        }
    }

    fn down_until(&self) -> Instant {
        Instant::now() + self.config.cooldown
    }

    fn drop_cache(&self, replica: &str, down: bool) {
        self.cache.lock().unwrap().remove(replica);
        if down && let Some(&g) = self.group_of.get(replica) {
            self.groups[g].mark_down(replica, self.down_until());
        }
    }

    /// GET on one replica for the one-trip path. Every answer but a 2xx drops
    /// the replica's cache and falls back to the two phases: 409 means its
    /// statistics moved on; a connection error or 5xx also marks it down, so
    /// the fallback skips it; any other 4xx is left to the two phases.
    async fn get_one_trip(
        &self,
        replica: &str,
        path: &str,
        params: &[(&str, &str)],
    ) -> Result<Value, Fallback> {
        match self.get(replica, path, params).await {
            Err(_) => {
                self.drop_cache(replica, true);
                Err(Fallback)
            }
            Ok((409, _)) => {
                self.drop_cache(replica, false);
                self.counts.stale.fetch_add(1, Relaxed);
                Err(Fallback)
            }
            Ok((status, _)) if status >= 300 => {
                self.drop_cache(replica, status >= 500);
                Err(Fallback)
            }
            Ok((_, body)) => serde_json::from_slice(&body).map_err(|_| {
                self.drop_cache(replica, false);
                Fallback
            }),
        }
    }

    /// The replica's statistics covering `terms`, from the cache when it has
    /// them all; a new generation replaces everything cached.
    async fn replica_stats(&self, replica: &str, terms: &[String]) -> Result<Snap, Fallback> {
        let mut ask: Vec<&String> = {
            let cache = self.cache.lock().unwrap();
            match cache.get(replica) {
                Some(c) => match c.snap(terms) {
                    Some(snap) => return Ok(snap),
                    None => terms.iter().filter(|t| !c.df.contains_key(*t)).collect(),
                },
                None => terms.iter().collect(),
            }
        };
        loop {
            let asked_all = ask.len() == terms.len();
            let list = serde_json::to_string(&ask).expect("terms are strings");
            let body = self
                .get_one_trip(replica, "/stats", &[("terms", &list)])
                .await?;
            self.counts.stats_fetches.fetch_add(1, Relaxed);
            let parsed = generation(&body).zip(stats_numbers(&body));
            let Some((generation, (num_docs, total_len, df))) = parsed else {
                self.drop_cache(replica, false);
                return Err(Fallback);
            };
            let fetched = || {
                df.iter()
                    .filter_map(|(t, n)| Some((t.clone(), n.as_u64()?)))
                    .collect::<Vec<_>>()
            };
            {
                let mut cache = self.cache.lock().unwrap();
                match cache.get_mut(replica) {
                    Some(c) if c.generation == generation => {
                        if c.df.len() + ask.len() > self.config.cache_terms {
                            c.df.retain(|t, _| terms.contains(t));
                        }
                        c.df.extend(fetched());
                        if let Some(snap) = c.snap(terms) {
                            return Ok(snap);
                        }
                    }
                    // what is cached, if anything, is of another generation
                    _ if asked_all => {
                        let c = ReplicaStats {
                            generation,
                            num_docs,
                            total_len,
                            df: fetched().into_iter().collect(),
                        };
                        // a shard that left out a term is not cached
                        if let Some(snap) = c.snap(terms) {
                            cache.insert(replica.to_string(), c);
                            return Ok(snap);
                        }
                    }
                    _ => {}
                }
            }
            if asked_all {
                // the shard left out a term it was asked for
                self.drop_cache(replica, false);
                return Err(Fallback);
            }
            // the terms cached before this fetch are of another generation,
            // or went away meanwhile: fetch every term of the query
            ask = terms.iter().collect();
        }
    }

    fn needs_fetch(&self, replica: &str, terms: &[String]) -> bool {
        let cache = self.cache.lock().unwrap();
        cache
            .get(replica)
            .is_none_or(|c| terms.iter().any(|t| !c.df.contains_key(t)))
    }

    pub async fn search(&self, q: &str, k: usize) -> Result<Value, HttpError> {
        if self.config.one_trip
            && let Ok(out) = self.search_one_trip(q, k).await
        {
            self.counts.one_trip.fetch_add(1, Relaxed);
            return Ok(out);
        }
        let out = self.search_two_phase(q, k).await?;
        self.counts.two_phase.fetch_add(1, Relaxed);
        Ok(out)
    }

    /// The query's analyzed terms, each once, in first-seen order.
    fn terms(&self, q: &str) -> Vec<String> {
        let mut terms: Vec<String> = Vec::new();
        for t in self.analyzer.analyze(q) {
            if !terms.contains(&t) {
                terms.push(t);
            }
        }
        terms
    }

    /// Cached statistics, one `/search` per group (plus `/stats` for terms not
    /// yet cached): the first replica each group offers.
    async fn search_one_trip(&self, q: &str, k: usize) -> Result<Value, Fallback> {
        let t0 = Instant::now();
        let terms = self.terms(q);
        let picks: Vec<String> = self
            .groups
            .iter()
            .map(|g| g.candidates(t0).swap_remove(0))
            .collect();
        let fetched = picks.iter().any(|r| self.needs_fetch(r, &terms));
        // every replica's fetch runs to its end, so each failure is recorded
        let stats = join_all(picks.iter().map(|r| self.replica_stats(r, &terms)))
            .await
            .into_iter()
            .collect::<Result<Vec<Snap>, Fallback>>()?;
        // sums past 64 bits are left to the two phases, which refuse them
        let sum = |of: &dyn Fn(&Snap) -> u64| {
            let total = stats.iter().try_fold(0u64, |a, s| a.checked_add(of(s)));
            total.ok_or(Fallback)
        };
        let num_docs = sum(&|s| s.num_docs)?;
        let total_len = sum(&|s| s.total_len)?;
        let mut df: Vec<(&str, u64)> = Vec::with_capacity(terms.len());
        for (i, t) in terms.iter().enumerate() {
            df.push((t.as_str(), sum(&|s| s.df[i])?));
        }
        let merged = stats_json(num_docs, total_len, &df);
        let t_stats = Instant::now();
        let k_text = k.to_string();
        let lead = self.config.lead && picks.len() > 1;
        let mut floored = false;
        let results = if lead {
            let first = self
                .search_shard(&picks[0], q, &k_text, &merged, &stats[0].generation, None)
                .await?;
            let floor = kth_floor(&first, k);
            floored = floor.is_some();
            let floor = floor.map(|f| f.to_string());
            let rest = join_all(picks[1..].iter().zip(&stats[1..]).map(|(r, s)| {
                let f = floor.as_deref();
                self.search_shard(r, q, &k_text, &merged, &s.generation, f)
            }))
            .await
            .into_iter()
            .collect::<Result<Vec<Value>, Fallback>>()?;
            std::iter::once(first).chain(rest).collect()
        } else {
            join_all(
                picks
                    .iter()
                    .zip(&stats)
                    .map(|(r, s)| self.search_shard(r, q, &k_text, &merged, &s.generation, None)),
            )
            .await
            .into_iter()
            .collect::<Result<Vec<Value>, Fallback>>()?
        };
        for r in &picks {
            if let Some(&g) = self.group_of.get(r) {
                self.groups[g].mark_up(r);
            }
        }
        let round_trips = u32::from(fetched) + 1 + u32::from(lead);
        let out = self
            .merge(q, k, num_docs, &results, t0, t_stats, round_trips)
            .map_err(|_| Fallback)?;
        if lead {
            self.counts.lead.fetch_add(1, Relaxed);
            if floored {
                self.counts.floored.fetch_add(1, Relaxed);
            }
        }
        Ok(out)
    }

    /// One shard's `/search` on the one-trip path, with the summed statistics,
    /// the replica's generation and, in the second round, the lead's floor.
    async fn search_shard(
        &self,
        replica: &str,
        q: &str,
        k: &str,
        stats: &str,
        generation: &str,
        floor: Option<&str>,
    ) -> Result<Value, Fallback> {
        let mut params = vec![
            ("q", q),
            ("k", k),
            ("mode", "bm25"),
            ("stats", stats),
            ("gen", generation),
        ];
        if let Some(f) = floor {
            params.push(("floor", f));
        }
        self.get_one_trip(replica, "/search", &params).await
    }

    /// GET `path` on the first replica of `group` that answers.
    async fn call(
        &self,
        group: &Group,
        path: &str,
        params: &[(&str, &str)],
    ) -> Result<Value, HttpError> {
        let mut last = "None".to_string();
        for replica in group.candidates(Instant::now()) {
            match self.get(&replica, path, params).await {
                Err(e) => {
                    group.mark_down(&replica, self.down_until());
                    last = e;
                }
                Ok((status, _)) if status >= 500 => {
                    group.mark_down(&replica, self.down_until());
                    last = format!("{status} from {replica}");
                }
                Ok((status, body)) if status >= 400 => {
                    return Err(err(status, String::from_utf8_lossy(&body)));
                }
                Ok((_, body)) => {
                    group.mark_up(&replica);
                    return serde_json::from_slice(&body)
                        .map_err(|e| err(502, format!("{replica}{path}: not JSON: {e}")));
                }
            }
        }
        let names = format!("{:?}", group.replicas);
        Err(err(503, format!("no replica answered for {names}: {last}")))
    }

    async fn search_two_phase(&self, q: &str, k: usize) -> Result<Value, HttpError> {
        let t0 = Instant::now();
        let ask = [("q", q)];
        let stats = join_all(self.groups.iter().map(|g| self.call(g, "/stats", &ask)))
            .await
            .into_iter()
            .collect::<Result<Vec<Value>, HttpError>>()?;
        let (mut num_docs, mut total_len) = (0u64, 0u64);
        let mut df: Vec<(&str, u64)> = Vec::new();
        for s in &stats {
            let bad = || err(502, "a shard's /stats lacks a field");
            let over = || err(502, "the shards' statistics pass 64 bits");
            let (n, len, shard_df) = stats_numbers(s).ok_or_else(bad)?;
            num_docs = num_docs.checked_add(n).ok_or_else(over)?;
            total_len = total_len.checked_add(len).ok_or_else(over)?;
            for (term, n) in shard_df {
                // a count that is not a count is refused, not scored as 0
                let n = n.as_u64().ok_or_else(bad)?;
                match df.iter_mut().find(|(t, _)| *t == term.as_str()) {
                    Some(entry) => entry.1 = entry.1.checked_add(n).ok_or_else(over)?,
                    None => df.push((term.as_str(), n)),
                }
            }
        }
        let merged = stats_json(num_docs, total_len, &df);
        let t_stats = Instant::now();
        let k_text = k.to_string();
        let params = [
            ("q", q),
            ("k", k_text.as_str()),
            ("mode", "bm25"),
            ("stats", merged.as_str()),
        ];
        let results = join_all(self.groups.iter().map(|g| self.call(g, "/search", &params)))
            .await
            .into_iter()
            .collect::<Result<Vec<Value>, HttpError>>()?;
        self.merge(q, k, num_docs, &results, t0, t_stats, 2)
    }

    /// The shards' lists merged by score, then document id; the first `k`.
    #[allow(clippy::too_many_arguments)]
    fn merge(
        &self,
        q: &str,
        k: usize,
        num_docs: u64,
        results: &[Value],
        t0: Instant,
        t_stats: Instant,
        round_trips: u32,
    ) -> Result<Value, HttpError> {
        let bad = || err(502, "a shard's /search lacks a field");
        let mut hits: Vec<(f64, &str, Value)> = Vec::new();
        let mut took_max = f64::NEG_INFINITY;
        for (shard_no, r) in results.iter().enumerate() {
            took_max = took_max.max(r.get("took_ms").and_then(Value::as_f64).ok_or_else(bad)?);
            for h in r.get("hits").and_then(Value::as_array).ok_or_else(bad)? {
                let doc_id = h.get("doc_id").and_then(Value::as_str).ok_or_else(bad)?;
                let score = h.get("score").and_then(Value::as_f64).ok_or_else(bad)?;
                let text = |key: &str| h.get(key).and_then(Value::as_str).unwrap_or("");
                let hit = json!({
                    "doc_id": doc_id,
                    "score": score,
                    "title": text("title"),
                    "snippet": text("snippet"),
                    "shard": shard_no,
                });
                hits.push((score, doc_id, hit));
            }
        }
        // stable, so equal (score, doc_id) keep the shards' order
        hits.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(b.1)));
        hits.truncate(k);
        let hits: Vec<Value> = hits.into_iter().map(|h| h.2).collect();
        Ok(json!({
            "query": q,
            "k": k,
            "hits": hits,
            "shards": self.groups.len(),
            "corpus_docs": num_docs,
            "stats_ms": ms(t_stats - t0),
            "round_trips": round_trips,
            "shard_took_ms_max": took_max,
            "took_ms": ms(t0.elapsed()),
        }))
    }

    pub async fn health(&self) -> Value {
        let probes = self.groups.iter().enumerate().flat_map(|(gi, g)| {
            g.replicas.iter().map(move |replica| async move {
                let body: Option<Value> = match self.get(replica, "/health", &[]).await {
                    Ok((200, body)) => Some(serde_json::from_slice(&body).unwrap_or(Value::Null)),
                    _ => None,
                };
                let docs = body.as_ref().and_then(|b| b.get("lexical_docs")).cloned();
                json!({
                    "group": gi,
                    "replica": replica,
                    "up": body.is_some(),
                    "docs": docs,
                    "cooling_down": g.cooling(replica, Instant::now()),
                })
            })
        });
        let replicas = join_all(probes).await;
        let groups_up = (0..self.groups.len())
            .filter(|gi| {
                replicas
                    .iter()
                    .any(|r| r["group"] == json!(gi) && r["up"] == json!(true))
            })
            .count();
        json!({
            "status": if groups_up == self.groups.len() { "ok" } else { "degraded" },
            "one_trip": self.config.one_trip,
            "lead": self.config.lead,
            "queries": self.counts(),
            "groups": self.groups.len(),
            "groups_up": groups_up,
            "replicas": replicas,
        })
    }
}

fn respond(status: u16, body: &Value) -> Response<Full<Bytes>> {
    Response::builder()
        .status(status)
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from(body.to_string())))
        .expect("a valid response")
}

/// Answer one request: `GET /search?q=&k=` and `GET /health`, with FastAPI's
/// statuses for what the Python coordinator refuses.
pub async fn handle(coord: &Coordinator, method: &Method, path: &str, query: &str) -> (u16, Value) {
    let detail = |status: u16, text: &str| (status, json!({"detail": text}));
    match path {
        "/health" | "/search" if method != Method::GET => detail(405, "Method Not Allowed"),
        "/health" => (200, coord.health().await),
        "/search" => {
            let params = parse_query(query);
            let Some(q) = params.get("q") else {
                return detail(422, "q is required");
            };
            let k = match params.get("k").map(|k| parse_k(k)) {
                None => 10,
                Some(Some(k)) => k,
                Some(None) => return detail(422, "k must be an integer"),
            };
            if !(1..=1000).contains(&k) {
                return detail(400, "k must be in 1..1000");
            }
            match coord.search(q, k as usize).await {
                Ok(body) => (200, body),
                Err(e) => detail(e.status, &e.detail),
            }
        }
        _ => detail(404, "Not Found"),
    }
}

/// Serve `coord` on `listener` until the task is dropped.
pub async fn serve(listener: TcpListener, coord: Arc<Coordinator>) {
    loop {
        let Ok((stream, _)) = listener.accept().await else {
            // out of file descriptors, most likely: let some close
            tokio::time::sleep(Duration::from_millis(100)).await;
            continue;
        };
        let _ = stream.set_nodelay(true);
        let coord = coord.clone();
        tokio::spawn(async move {
            let service = service_fn(move |req: Request<Incoming>| {
                let coord = coord.clone();
                async move {
                    let query = req.uri().query().unwrap_or("");
                    let (status, body) =
                        handle(&coord, req.method(), req.uri().path(), query).await;
                    Ok::<_, Infallible>(respond(status, &body))
                }
            });
            let mut conn = hyper::server::conn::http1::Builder::new();
            // a client that sends its request and closes its sending side
            // still gets its answer, as from uvicorn
            conn.half_close(true);
            let _ = conn.serve_connection(TokioIo::new(stream), service).await;
        });
    }
}

#[cfg(test)]
mod tests;
