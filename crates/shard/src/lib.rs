//! Compiled shard server: a `search_engine.serve` process that holds only a
//! lexical index (`SE_LEXICAL_INDEX`), as the coordinators use one.
//!
//! It serves `GET /health`, `GET /stats` and `GET /search` with serve.py's
//! rules, statuses and JSON, byte for byte where the two can be compared:
//! keys in FastAPI's order, floats as Python's `repr` writes them (a score is
//! the `f32` the index returns, widened to `f64` as pyo3 does), 422s with
//! pydantic's error objects, 405s with `allow: GET`, a 307 from `/search/` to
//! `/search` as Starlette redirects a trailing slash, and a plain-text 500
//! where serve raises past its handler (global statistics that pyo3 cannot
//! convert). A score that is not finite is written `null` with a 200, as
//! serve's response model writes it (`score_json`).
//!
//! Searches run on a pool of `threads` blocking threads (tokio's
//! `spawn_blocking`, capped by the runtime's `max_blocking_threads`); the
//! accept loop and every connection run on one other thread, so a long search
//! never holds up accepting, `/health` or `/stats` (a dictionary lookup per
//! term, answered on the I/O thread). A search waiting for a pool thread
//! queues in order.
//!
//! Where this differs from serve.py, on purpose or as a limit:
//! - the index is loaded before the port is bound, so a client sees a refused
//!   connection until it is ready (serve builds its engine at the first
//!   request); the generation is one random 16-hex token per process either way.
//! - only `/health`, `/stats` and `/search` exist: no `/docs`, `/openapi.json`,
//!   `/suggest`, `/answer`, `/click`, `/index` (404 here), no CORS headers.
//! - a `stats` or `terms` value that is not JSON is a 400 as in serve, but the
//!   message after `bad stats: ` / `bad terms: ` is serde_json's, not Python's;
//!   `NaN`, `Infinity` and numbers past `f64` (which Python's json accepts) are
//!   not JSON here, and a lone surrogate escape is a 400 where pyo3 raises a
//!   500. `int()` of a string takes ASCII digits and white space only.
//! - `repr` of a string in a message escapes ASCII control characters and
//!   leaves every other character as it is (Python also escapes non-printable
//!   characters past ASCII).
//! - a raw non-ASCII byte in the request target is refused by hyper (400);
//!   Starlette reads it as Latin-1.
//! - `took_ms` times the search and its checks, not the request's parsing.
//! - `/search` takes `floor=` (serve does not, and ignores it as an unknown
//!   parameter): a lower bound on the collection's k-th score, such as the
//!   k-th score another shard returned with the same statistics
//!   (`se-coordinator` with `SE_COORD_LEAD=1`). It starts MaxScore's
//!   threshold there (`Bm25Params::floor`); the hits are then the documents
//!   that can reach it, possibly fewer than `k`, and while the floor is at
//!   most the collection's k-th score a merge over the shards is unchanged.
//!   It is read as an `f64` and rounded down to an `f32` (`parse_floor`), so a
//!   floor sent as a score this server wrote is that score exactly; empty is
//!   no floor, and a value that is not a number, NaN or +inf is a 400.

use std::collections::HashMap;
use std::convert::Infallible;
use std::io::Read;
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use http_body_util::Full;
use hyper::body::Incoming;
use hyper::service::service_fn;
use hyper::{Method, Request, Response};
use hyper_util::rt::{TokioIo, TokioTimer};
use searchcore::inverted_index::{Bm25Params, CollectionStats, InvertedIndex};
use serde_json::Value;
use tokio::net::TcpListener;

/// How long a connection may sit idle between requests: uvicorn's
/// `timeout_keep_alive` is 5 s and the coordinators' pools idle out at 2 s.
pub const KEEP_ALIVE: Duration = Duration::from_secs(6);

/// Variables that give serve.py something this server does not have.
pub const REFUSED_ENV: [&str; 7] = [
    "SE_DOCS",
    "SE_LIVE_INDEX",
    "SE_DENSE_INDEX",
    "SE_CLICK_LOG",
    "SE_SPELLER",
    "SE_AUTOCOMPLETE",
    "SE_PUBLIC",
];

/// The first variable of `REFUSED_ENV` that is set (non-empty, as serve.py's
/// `if p := os.environ.get(...)` reads it; `SE_PUBLIC` only as "1").
pub fn refused_env(get: impl Fn(&str) -> Option<String>) -> Option<&'static str> {
    REFUSED_ENV.into_iter().find(|&k| match get(k) {
        None => false,
        Some(v) if k == "SE_PUBLIC" => v == "1",
        Some(v) => !v.is_empty(),
    })
}

/// `SE_PREFETCH` as serve.py reads it: `int(value or 0)`, then a `u8`.
pub fn parse_prefetch(text: Option<&str>) -> Result<u8, String> {
    let text = text.unwrap_or("");
    if text.is_empty() {
        return Ok(0);
    }
    match py_int(text) {
        Ok(PyInt::Fits(n)) if (0..=255).contains(&n) => Ok(n as u8),
        Ok(_) => Err(format!("SE_PREFETCH must be in 0..255, not {text:?}")),
        Err(e) => Err(format!("SE_PREFETCH: {e}")),
    }
}

/// A random 16-hex token, as `secrets.token_hex(8)`.
pub fn new_epoch() -> String {
    let mut b = [0u8; 8];
    let read = std::fs::File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut b));
    if read.is_err() {
        // no /dev/urandom: the hasher's random keys and the clock
        use std::hash::{BuildHasher, Hasher};
        let mut h = std::collections::hash_map::RandomState::new().build_hasher();
        h.write_u128(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos()),
        );
        b = h.finish().to_le_bytes();
    }
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// One shard: the index, the scoring switches it searches with, its
/// generation token and its number of search threads.
pub struct Shard {
    index: InvertedIndex,
    params: Bm25Params,
    epoch: String,
    threads: usize,
}

impl Shard {
    /// `params` as `InvertedIndex.load` sets them (k1 0.9, b 0.4, MaxScore)
    /// plus serve.py's two opt-in switches.
    pub fn new(index: InvertedIndex, norm_table: bool, prefetch: u8, threads: usize) -> Self {
        let params = Bm25Params {
            norm_table,
            prefetch,
            ..Bm25Params::default()
        };
        Shard {
            index,
            params,
            epoch: new_epoch(),
            threads: threads.max(1),
        }
    }

    pub fn epoch(&self) -> &str {
        &self.epoch
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Top-k `(doc_id, score)`, as `InvertedIndex.search(q, k, stats)`, from
    /// MaxScore's threshold at `floor` (`f32::NEG_INFINITY` for none).
    pub fn search(
        &self,
        q: &str,
        k: usize,
        stats: Option<&CollectionStats>,
        floor: f32,
    ) -> Vec<(String, f32)> {
        let params = Bm25Params {
            floor,
            ..self.params
        };
        self.index
            .search_with(q, k, params, stats, None)
            .into_iter()
            .map(|h| (self.index.ext_id(h.doc).to_string(), h.score))
            .collect()
    }

    fn health(&self) -> String {
        format!(
            concat!(
                r#"{{"status":"ok","modes":["bm25"],"answers":true,"lexical_docs":{},"#,
                r#""evaluator":{{"norm_table":{},"prefetch":{}}},"dense_vectors":0,"#,
                r#""crawler":null,"interleave":null,"server":"se-shard","search_threads":{}}}"#
            ),
            self.index.num_docs(),
            self.params.norm_table,
            self.params.prefetch,
            self.threads,
        )
    }

    /// `{"generation", "num_docs", "total_len", "df"}` with `df` in the order
    /// Python's `dict` keeps: each term where it first appears (a repeated
    /// term has the same count each time).
    fn stats_body(&self, df: &[(String, u64)]) -> String {
        let mut seen: Vec<(&str, u64)> = Vec::with_capacity(df.len());
        for (t, n) in df {
            if !seen.iter().any(|(s, _)| s == t) {
                seen.push((t, *n));
            }
        }
        let df: Vec<String> = seen.iter().map(|(t, n)| format!("{}:{n}", js(t))).collect();
        format!(
            r#"{{"generation":{},"num_docs":{},"total_len":{},"df":{{{}}}}}"#,
            js(&self.epoch),
            self.index.num_docs(),
            self.index.total_len(),
            df.join(",")
        )
    }
}

/// A JSON string, escaped as Python's `json.dumps(..., ensure_ascii=False)`
/// escapes one (serde_json's escapes are the same).
pub fn js(s: &str) -> String {
    serde_json::to_string(s).expect("a string serializes")
}

/// `repr(x)` of a Python float: the shortest digits that round-trip, fixed
/// notation for a decimal point position in -3..=16, else `1.5e-05` style.
pub fn py_float(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf" } else { "-inf" }.into();
    }
    let sign = if x.is_sign_negative() { "-" } else { "" };
    // the fewest digits that round-trip, then those digits correctly rounded
    // (ties to even), as Python's dtoa picks the nearest of the shortest;
    // where the nearest does not round-trip (beside a power of two), the
    // shortest one does
    let shortest = format!("{:e}", x.abs());
    let n = shortest
        .split_once('e')
        .map_or(1, |(m, _)| m.len() - m.contains('.') as usize);
    let nearest = format!("{:.*e}", n - 1, x.abs());
    let sci = if nearest.parse::<f64>() == Ok(x.abs()) {
        nearest
    } else {
        shortest
    };
    let (mant, exp) = sci.split_once('e').expect("LowerExp writes an e");
    let exp: i32 = exp.parse().expect("an exponent");
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    let decpt = exp + 1;
    if decpt <= -4 || decpt > 16 {
        let rest = &digits[1..];
        let e = decpt - 1;
        let dot = if rest.is_empty() {
            String::new()
        } else {
            format!(".{rest}")
        };
        let esign = if e < 0 { '-' } else { '+' };
        return format!("{sign}{}{dot}e{esign}{:02}", &digits[..1], e.abs());
    }
    let n = digits.len() as i32;
    let body = if decpt <= 0 {
        format!("0.{}{digits}", "0".repeat((-decpt) as usize))
    } else if decpt >= n {
        format!("{digits}{}.0", "0".repeat((decpt - n) as usize))
    } else {
        let (a, b) = digits.split_at(decpt as usize);
        format!("{a}.{b}")
    };
    format!("{sign}{body}")
}

/// `repr(s)` of a Python string, for ASCII text: single quotes unless the
/// text holds a single quote and no double one.
pub fn py_repr(s: &str) -> String {
    let q = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(q);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == q => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                out.push_str(&format!("\\x{:02x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push(q);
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

/// The pairs of a query string, decoded; a later key wins (Starlette's
/// `query_params.get`).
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

/// `k` as pydantic reads an integer from a query string: white space around
/// it, a sign, single underscores between digits and a fraction of zeros are
/// accepted. A value past 64 bits is still an integer (the nearest one that
/// fits, so it is out of range rather than malformed). Copied from
/// `crates/coordinator`.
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

/// A query-string boolean as pydantic reads one (case-insensitive, no white
/// space): `None` if it is not one.
pub fn parse_bool(text: &str) -> Option<bool> {
    match text.to_ascii_lowercase().as_str() {
        "1" | "on" | "t" | "true" | "y" | "yes" => Some(true),
        "0" | "off" | "f" | "false" | "n" | "no" => Some(false),
        _ => None,
    }
}

/// A Python `int` as far as a `u64` conversion cares.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PyInt {
    /// fits in an `i128` (every JSON integer does)
    Fits(i128),
    /// past `i128`: a `u64` conversion overflows
    Huge,
}

impl PyInt {
    fn to_u64(self) -> Option<u64> {
        match self {
            PyInt::Fits(n) => u64::try_from(n).ok(),
            PyInt::Huge => None,
        }
    }
}

/// `int(s)` of a Python string, ASCII only: white space around it, a sign,
/// single underscores between digits.
pub fn py_int(s: &str) -> Result<PyInt, String> {
    let bad = || format!("invalid literal for int() with base 10: {}", py_repr(s));
    let t = s.trim_matches(|c: char| c.is_ascii_whitespace() || c == '\x0b');
    let (negative, t) = match t.as_bytes().first() {
        Some(b'-') => (true, &t[1..]),
        Some(b'+') => (false, &t[1..]),
        _ => (false, t),
    };
    if t.is_empty() || t.starts_with('_') || t.ends_with('_') || t.contains("__") {
        return Err(bad());
    }
    if !t.bytes().all(|b| b.is_ascii_digit() || b == b'_') {
        return Err(bad());
    }
    let digits = t.bytes().filter(u8::is_ascii_digit).count();
    if digits > 4300 {
        return Err(format!(
            "Exceeds the limit (4300 digits) for integer string conversion: value has {digits} digits; use sys.set_int_max_str_digits() to increase the limit"
        ));
    }
    let mut v: i128 = 0;
    for b in t.bytes().filter(u8::is_ascii_digit) {
        v = match v
            .checked_mul(10)
            .and_then(|x| x.checked_add(i128::from(b - b'0')))
        {
            Some(x) => x,
            None => return Ok(PyInt::Huge),
        };
    }
    Ok(PyInt::Fits(if negative { -v } else { v }))
}

/// Python's type name of a JSON value.
fn py_type(v: &Value) -> &'static str {
    match v {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_f64() => "float",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

/// `int(v)` of a value from `json.loads`.
fn int_of(v: &Value) -> Result<PyInt, String> {
    match v {
        Value::Bool(b) => Ok(PyInt::Fits(i128::from(*b))),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(PyInt::Fits(i128::from(i)))
            } else if let Some(u) = n.as_u64() {
                Ok(PyInt::Fits(i128::from(u)))
            } else {
                // truncated; the cast saturates past i128, which overflows
                // a u64 as the true value would
                let f = n.as_f64().expect("a JSON number");
                Ok(PyInt::Fits(f.trunc() as i128))
            }
        }
        Value::String(s) => py_int(s),
        other => Err(format!(
            "int() argument must be a string, a bytes-like object or a real number, not '{}'",
            py_type(other)
        )),
    }
}

/// What `dict(v)` holds, as far as pyo3's `HashMap<String, u64>` conversion
/// cares: a key that is not a `str` or a value that is not an `int` (or
/// `bool`) in `u64` range fails there.
type Pairs = Vec<(Option<String>, Option<u64>)>;

fn pair_value(v: &Value) -> Option<u64> {
    match v {
        Value::Bool(b) => Some(u64::from(*b)),
        Value::Number(n) if !n.is_f64() => n.as_u64(),
        _ => None,
    }
}

/// `dict(v)` of a value from `json.loads`.
fn dict_of(v: &Value) -> Result<Pairs, String> {
    let seq_len = |i: usize, n: usize| {
        format!("dictionary update sequence element #{i} has length {n}; 2 is required")
    };
    match v {
        Value::Object(m) => Ok(m
            .iter()
            .map(|(k, v)| (Some(k.clone()), pair_value(v)))
            .collect()),
        Value::String(s) => match s.chars().count() {
            0 => Ok(Vec::new()),
            _ => Err(seq_len(0, 1)),
        },
        Value::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for (i, item) in items.iter().enumerate() {
                match item {
                    Value::Array(p) if p.len() == 2 => {
                        let key = match &p[0] {
                            Value::Array(_) | Value::Object(_) => {
                                return Err(format!("unhashable type: '{}'", py_type(&p[0])));
                            }
                            Value::String(s) => Some(s.clone()),
                            _ => None,
                        };
                        out.push((key, pair_value(&p[1])));
                    }
                    Value::Array(p) => return Err(seq_len(i, p.len())),
                    Value::String(s) if s.chars().count() == 2 => {
                        out.push((Some(s.chars().take(1).collect()), None));
                    }
                    Value::String(s) => return Err(seq_len(i, s.chars().count())),
                    Value::Object(m) if m.len() == 2 => {
                        let first = m.keys().next().cloned();
                        out.push((first, None));
                    }
                    Value::Object(m) => return Err(seq_len(i, m.len())),
                    _ => {
                        return Err(format!(
                            "cannot convert dictionary update sequence element #{i} to a sequence"
                        ));
                    }
                }
            }
            Ok(out)
        }
        other => Err(format!("'{}' object is not iterable", py_type(other))),
    }
}

/// A `stats` value that serve.py refuses: with a 400 (its handler catches
/// the error) or a 500 (pyo3 raises it during the search).
#[derive(Debug, PartialEq)]
pub enum StatsError {
    Bad(String),
    Internal,
}

/// `stats` as serve.py reads it: `json.loads`, then `(int(st["num_docs"]),
/// int(st["total_len"]), dict(st["df"]))` in that order, then pyo3's
/// conversion to `(u64, u64, HashMap<String, u64>)`.
pub fn parse_stats(text: &str) -> Result<CollectionStats, StatsError> {
    let bad = |m: String| StatsError::Bad(format!("bad stats: {m}"));
    let st: Value = serde_json::from_str(text).map_err(|e| bad(e.to_string()))?;
    let get = |key: &str| -> Result<&Value, StatsError> {
        match &st {
            Value::Object(m) => m.get(key).ok_or_else(|| bad(format!("'{key}'"))),
            Value::Array(_) => Err(bad(
                "list indices must be integers or slices, not str".into()
            )),
            Value::String(_) => Err(bad("string indices must be integers, not 'str'".into())),
            other => Err(bad(format!(
                "'{}' object is not subscriptable",
                py_type(other)
            ))),
        }
    };
    let num_docs = int_of(get("num_docs")?).map_err(bad)?;
    let total_len = int_of(get("total_len")?).map_err(bad)?;
    let pairs = dict_of(get("df")?).map_err(bad)?;
    let mut df = HashMap::with_capacity(pairs.len());
    for (k, v) in pairs {
        df.insert(
            k.ok_or(StatsError::Internal)?,
            v.ok_or(StatsError::Internal)?,
        );
    }
    Ok(CollectionStats {
        num_docs: num_docs.to_u64().ok_or(StatsError::Internal)?,
        total_len: total_len.to_u64().ok_or(StatsError::Internal)?,
        df,
    })
}

/// `terms` of `/stats` as serve.py reads it.
pub fn parse_terms(text: &str) -> Result<Vec<String>, String> {
    let v: Value = serde_json::from_str(text).map_err(|e| format!("bad terms: {e}"))?;
    let not_list = || "bad terms: terms must be a JSON list of strings".to_string();
    let Value::Array(items) = v else {
        return Err(not_list());
    };
    items
        .into_iter()
        .map(|t| match t {
            Value::String(s) => Ok(s),
            _ => Err(not_list()),
        })
        .collect()
}

/// An answer: status, content type, body, and whether it carries `allow: GET`
/// (a 405) or a `location` (a 307).
#[derive(Debug, PartialEq)]
pub struct Reply {
    pub status: u16,
    pub content_type: Option<&'static str>,
    pub body: String,
    pub allow: bool,
    pub location: Option<String>,
}

impl Reply {
    fn json(status: u16, body: String) -> Reply {
        Reply {
            status,
            content_type: Some("application/json"),
            body,
            allow: false,
            location: None,
        }
    }

    fn detail(status: u16, text: &str) -> Reply {
        Reply::json(status, format!(r#"{{"detail":{}}}"#, js(text)))
    }

    fn internal() -> Reply {
        Reply {
            status: 500,
            content_type: Some("text/plain; charset=utf-8"),
            body: "Internal Server Error".into(),
            allow: false,
            location: None,
        }
    }
}

const ROUTES: [&str; 3] = ["/health", "/stats", "/search"];

/// One pydantic error object of a 422 for a query parameter.
fn error_object(
    kind: &str,
    loc: &str,
    msg: &str,
    input: Option<&str>,
    ctx: Option<&str>,
) -> String {
    let input = input.map_or("null".to_string(), js);
    let ctx = ctx.map_or(String::new(), |c| {
        format!(r#","ctx":{{"expected":{}}}"#, js(c))
    });
    format!(
        r#"{{"type":{},"loc":["query",{}],"msg":{},"input":{input}{ctx}}}"#,
        js(kind),
        js(loc),
        js(msg)
    )
}

/// Answer one request. `host` is the request's `Host` header, for the
/// trailing-slash redirect.
pub async fn handle(
    shard: &Arc<Shard>,
    method: &Method,
    path: &str,
    query: &str,
    host: Option<&str>,
) -> Reply {
    if !ROUTES.contains(&path) {
        // Starlette strips every trailing slash and redirects if that matches
        let stripped = path.trim_end_matches('/');
        if path.ends_with('/') && ROUTES.contains(&stripped) {
            let q = if query.is_empty() {
                String::new()
            } else {
                format!("?{query}")
            };
            return Reply {
                status: 307,
                content_type: None,
                body: String::new(),
                allow: false,
                location: Some(format!(
                    "http://{}{stripped}{q}",
                    host.unwrap_or("localhost")
                )),
            };
        }
        return Reply::detail(404, "Not Found");
    }
    if method != Method::GET {
        let mut r = Reply::detail(405, "Method Not Allowed");
        r.allow = true;
        return r;
    }
    let params = parse_query(query);
    match path {
        "/health" => Reply::json(200, shard.health()),
        "/stats" => stats(shard, &params),
        _ => search(shard, &params).await,
    }
}

fn stats(shard: &Shard, params: &HashMap<String, String>) -> Reply {
    match (params.get("q"), params.get("terms")) {
        (Some(q), None) => Reply::json(200, shard.stats_body(&shard.index.term_stats(q))),
        (None, Some(terms)) => match parse_terms(terms) {
            Ok(ts) => {
                let dfs = shard.index.doc_freqs(&ts);
                let pairs: Vec<(String, u64)> = ts.into_iter().zip(dfs).collect();
                Reply::json(200, shard.stats_body(&pairs))
            }
            Err(m) => Reply::detail(400, &m),
        },
        _ => Reply::detail(400, "give exactly one of q and terms"),
    }
}

async fn search(shard: &Arc<Shard>, params: &HashMap<String, String>) -> Reply {
    // what FastAPI refuses before the handler runs, in parameter order
    let mut errors = Vec::new();
    let q = params.get("q");
    if q.is_none() {
        errors.push(error_object("missing", "q", "Field required", None, None));
    }
    let modes = "'bm25', 'dense' or 'hybrid'";
    let mode = params.get("mode").map_or("bm25", String::as_str);
    if !["bm25", "dense", "hybrid"].contains(&mode) {
        let msg = format!("Input should be {modes}");
        errors.push(error_object(
            "literal_error",
            "mode",
            &msg,
            Some(mode),
            Some(modes),
        ));
    }
    let k = match params.get("k") {
        None => 10,
        Some(text) => parse_k(text).unwrap_or_else(|| {
            let msg = "Input should be a valid integer, unable to parse string as an integer";
            errors.push(error_object("int_parsing", "k", msg, Some(text), None));
            0
        }),
    };
    if let Some(text) = params.get("correct")
        && parse_bool(text).is_none()
    {
        let msg = "Input should be a valid boolean, unable to interpret input";
        errors.push(error_object(
            "bool_parsing",
            "correct",
            msg,
            Some(text),
            None,
        ));
    }
    if !errors.is_empty() {
        return Reply::json(422, format!(r#"{{"detail":[{}]}}"#, errors.join(",")));
    }
    let q = q.expect("checked above").clone();
    // the handler's own checks, in serve.py's order
    if mode != "bm25" {
        return Reply::detail(400, &format!("mode '{mode}' not available; have ['bm25']"));
    }
    if !(1..=1000).contains(&k) {
        return Reply::detail(400, "k must be in 1..1000");
    }
    let t0 = Instant::now();
    // `correct` without a speller changes nothing
    if params.get("interleave").is_some_and(|s| !s.is_empty()) {
        return Reply::detail(400, "interleaving needs click logging (SE_CLICK_LOG)");
    }
    let stats = match params.get("stats").filter(|s| !s.is_empty()) {
        None => None,
        Some(text) => match parse_stats(text) {
            Ok(st) => Some(st),
            Err(StatsError::Bad(m)) => return Reply::detail(400, &m),
            Err(StatsError::Internal) => return Reply::internal(),
        },
    };
    let floor = match params.get("floor").filter(|s| !s.is_empty()) {
        None => f32::NEG_INFINITY,
        Some(text) => match parse_floor(text) {
            Ok(f) => f,
            Err(m) => return Reply::detail(400, &m),
        },
    };
    let s = shard.clone();
    let query = q.clone();
    let ranked =
        tokio::task::spawn_blocking(move || s.search(&query, k as usize, stats.as_ref(), floor))
            .await
            .expect("a search does not panic");
    if let Some(caller) = params.get("gen")
        && *caller != shard.epoch
    {
        let now = &shard.epoch;
        return Reply::detail(
            409,
            &format!("stale statistics: generation {caller}, now {now}"),
        );
    }
    let took = t0.elapsed().as_secs_f64() * 1e3;
    let mut hits = Vec::with_capacity(ranked.len());
    for (doc_id, score) in &ranked {
        let score = score_json(*score);
        hits.push(format!(
            r#"{{"doc_id":{},"score":{score},"title":"","snippet":"","team":null}}"#,
            js(doc_id)
        ));
    }
    Reply::json(
        200,
        format!(
            r#"{{"query":{},"mode":"bm25","hits":[{}],"took_ms":{},"query_id":null,"interleave":null}}"#,
            js(&q),
            hits.join(","),
            py_float(took)
        ),
    )
}

/// The largest `f32` at most `x`: a lower bound stays a lower bound.
pub fn f32_at_most(x: f64) -> f32 {
    let f = x as f32;
    if f64::from(f) > x { f.next_down() } else { f }
}

/// `floor=` as `/search` reads it: an `f64` (Rust's grammar, which takes
/// `-inf`) rounded down to an `f32`; NaN and +inf are refused, since neither
/// is a lower bound on a score.
pub fn parse_floor(text: &str) -> Result<f32, String> {
    let bad = || format!("floor must be a number or -inf, got {}", py_repr(text));
    let x: f64 = text.parse().map_err(|_| bad())?;
    if x.is_nan() || x == f64::INFINITY {
        return Err(bad());
    }
    Ok(f32_at_most(x))
}

/// A hit's score as serve's response model writes it: the `f32` widened to
/// `f64` in Python's `repr`, and `null` for a score that is not finite
/// (pydantic's JSON for NaN and infinities; FastAPI still answers 200).
/// Statistics a coordinator sums never give one, but `parse_stats` accepts
/// some that do: `num_docs` 1, `total_len` 0 and a document frequency of
/// 2^64 - 1 score every hit `-inf`, and serve and this server both write
/// `null` (`tests/test_shard_bin.py` compares them on it).
pub fn score_json(score: f32) -> String {
    let score = f64::from(score);
    if score.is_finite() {
        py_float(score)
    } else {
        "null".into()
    }
}

fn respond(r: Reply) -> Response<Full<Bytes>> {
    let mut b = Response::builder().status(r.status);
    if let Some(ct) = r.content_type {
        b = b.header("content-type", ct);
    }
    if r.allow {
        b = b.header("allow", "GET");
    }
    if let Some(loc) = r.location {
        b = b.header("location", loc);
    }
    b.body(Full::new(Bytes::from(r.body)))
        .expect("a valid response")
}

/// Serve `shard` on `listener` until the task is dropped, closing a
/// connection idle for `keep_alive` between requests.
pub async fn serve(listener: TcpListener, shard: Arc<Shard>, keep_alive: Duration) {
    loop {
        let Ok((stream, _)) = listener.accept().await else {
            // out of file descriptors, most likely: let some close
            tokio::time::sleep(Duration::from_millis(100)).await;
            continue;
        };
        let _ = stream.set_nodelay(true);
        let shard = shard.clone();
        tokio::spawn(async move {
            let service = service_fn(move |req: Request<Incoming>| {
                let shard = shard.clone();
                async move {
                    let query = req.uri().query().unwrap_or("");
                    let host = req.headers().get("host").and_then(|h| h.to_str().ok());
                    let reply = handle(&shard, req.method(), req.uri().path(), query, host).await;
                    Ok::<_, Infallible>(respond(reply))
                }
            });
            let mut conn = hyper::server::conn::http1::Builder::new();
            // a client that sends its request and closes its sending side
            // still gets its answer, as from uvicorn
            conn.half_close(true);
            // the header timer starts when the connection waits for a
            // request, so it is also the idle keep-alive timeout
            conn.timer(TokioTimer::new())
                .header_read_timeout(keep_alive);
            let _ = conn.serve_connection(TokioIo::new(stream), service).await;
        });
    }
}

#[cfg(test)]
mod tests;
