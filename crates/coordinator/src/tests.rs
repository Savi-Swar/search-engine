//! The coordinator against scriptable shards: the rules of
//! `tests/test_coordinator.py` that live on the coordinator's side.

use super::*;

/// What a shard is made to do with its next requests to one path.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Forced {
    /// Answer with this status and a `detail` body.
    Status(u16),
    /// Answer 200 with this body.
    Body(&'static str),
    /// Close the connection without an answer.
    HangUp,
    /// Work out the usual answer now and send it `HOLD` later.
    Hold,
}

const HOLD: Duration = Duration::from_millis(300);

enum Answer {
    Send(u16, String),
    HangUp,
    Hold(u16, String),
}

/// A shard that answers `/stats`, `/search` and `/health` from fixed numbers,
/// checks `gen` as a serve process does, and records every request.
struct Shard {
    /// The generation token and how many times it has changed.
    generation: Mutex<(String, u64)>,
    /// Every count grows by one with each new generation, so numbers of two
    /// generations never agree.
    varying: bool,
    num_docs: u64,
    total_len: u64,
    df: HashMap<String, u64>,
    hits: Vec<(&'static str, f64)>,
    fail: Mutex<HashMap<String, (Forced, usize)>>,
    /// A term `/stats` leaves out of its answer.
    omit: Mutex<Option<String>>,
    log: Mutex<Vec<(String, HashMap<String, String>)>>,
    /// On a `varying` shard, alone in its group: every `/search` it accepted
    /// for `gen` whose `stats` were not its own numbers at that generation.
    wrong: Mutex<Vec<String>>,
}

fn dedup(terms: Vec<String>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for t in terms {
        if !out.contains(&t) {
            out.push(t);
        }
    }
    out
}

impl Shard {
    fn build(
        varying: bool,
        n: u64,
        len: u64,
        df: &[(&str, u64)],
        hits: &[(&'static str, f64)],
    ) -> Arc<Shard> {
        Arc::new(Shard {
            generation: Mutex::new(("g1".to_string(), 0)),
            varying,
            num_docs: n,
            total_len: len,
            df: df.iter().map(|(t, n)| (t.to_string(), *n)).collect(),
            hits: hits.to_vec(),
            fail: Mutex::new(HashMap::new()),
            omit: Mutex::new(None),
            log: Mutex::new(Vec::new()),
            wrong: Mutex::new(Vec::new()),
        })
    }

    fn new(n: u64, len: u64, df: &[(&str, u64)], hits: &[(&'static str, f64)]) -> Arc<Shard> {
        Shard::build(false, n, len, df, hits)
    }

    /// A shard whose numbers differ from one generation to the next.
    fn varying(n: u64, len: u64, df: &[(&str, u64)], hits: &[(&'static str, f64)]) -> Arc<Shard> {
        Shard::build(true, n, len, df, hits)
    }

    fn set_generation(&self, g: &str) {
        let mut generation = self.generation.lock().unwrap();
        *generation = (g.to_string(), generation.1 + 1);
    }

    fn fail(&self, path: &str, forced: Forced, times: usize) {
        let mut fail = self.fail.lock().unwrap();
        fail.insert(path.to_string(), (forced, times));
    }

    /// The parameters of every request to `path` so far.
    fn seen(&self, path: &str) -> Vec<HashMap<String, String>> {
        let log = self.log.lock().unwrap();
        log.iter()
            .filter(|(p, _)| p == path)
            .map(|(_, q)| q.clone())
            .collect()
    }

    /// The `terms` lists `/stats` was asked for, in order.
    fn term_fetches(&self) -> Vec<Vec<String>> {
        self.seen("/stats")
            .iter()
            .filter_map(|p| serde_json::from_str(p.get("terms")?).ok())
            .collect()
    }

    /// This shard's statistics for `terms` after `changes` generation changes.
    fn numbers(&self, terms: &[String], changes: u64) -> Value {
        let grown = |n: u64| n + if self.varying { changes } else { 0 };
        let omit = self.omit.lock().unwrap().clone();
        let df: Map<String, Value> = terms
            .iter()
            .filter(|t| omit.as_ref() != Some(t))
            .map(|t| (t.clone(), json!(self.df.get(t).map_or(0, |n| grown(*n)))))
            .collect();
        json!({"num_docs": grown(self.num_docs), "total_len": grown(self.total_len), "df": df})
    }

    fn answer(&self, path: &str, params: &HashMap<String, String>) -> Answer {
        let mut log = self.log.lock().unwrap();
        log.push((path.to_string(), params.clone()));
        drop(log);
        let mut forced = None;
        if let Some((what, left)) = self.fail.lock().unwrap().get_mut(path)
            && *left > 0
        {
            *left -= 1;
            forced = Some(*what);
        }
        let (status, body) = self.usual(path, params);
        match forced {
            None => Answer::Send(status, body),
            Some(Forced::Status(status)) => Answer::Send(
                status,
                json!({"detail": format!("forced {status}")}).to_string(),
            ),
            Some(Forced::Body(body)) => Answer::Send(200, body.to_string()),
            Some(Forced::HangUp) => Answer::HangUp,
            Some(Forced::Hold) => Answer::Hold(status, body),
        }
    }

    fn usual(&self, path: &str, params: &HashMap<String, String>) -> (u16, String) {
        let (generation, changes) = self.generation.lock().unwrap().clone();
        let stats = |terms: Vec<String>| {
            let mut body = self.numbers(&terms, changes);
            body["generation"] = json!(generation);
            body.to_string()
        };
        match path {
            "/health" => (200, json!({"lexical_docs": self.num_docs}).to_string()),
            "/stats" => match params.get("terms") {
                Some(t) => (200, stats(serde_json::from_str(t).unwrap())),
                None => (200, stats(dedup(Analyzer::new().analyze(&params["q"])))),
            },
            "/search" => {
                if params.get("gen").is_some_and(|g| *g != generation) {
                    return (409, json!({"detail": "stale statistics"}).to_string());
                }
                if self.varying && params.contains_key("gen") {
                    let sent: Value = serde_json::from_str(&params["stats"]).unwrap();
                    let terms: Vec<String> =
                        sent["df"].as_object().unwrap().keys().cloned().collect();
                    if sent != self.numbers(&terms, changes) {
                        self.wrong
                            .lock()
                            .unwrap()
                            .push(format!("{generation}: {sent}"));
                    }
                }
                // a floored shard keeps the hits that reach the floor
                let floor = params
                    .get("floor")
                    .map_or(f64::NEG_INFINITY, |f| f.parse::<f64>().unwrap());
                let hits: Vec<Value> = self
                    .hits
                    .iter()
                    .filter(|(_, score)| *score >= floor)
                    .map(|(id, score)| {
                        // "a1" comes without a title or a snippet
                        if *id == "a1" {
                            return json!({"doc_id": id, "score": score});
                        }
                        json!({"doc_id": id, "score": score, "title": format!("T {id}"),
                               "snippet": format!("S {id}"), "extra": 1})
                    })
                    .collect();
                // the shard with fewer documents reports the longer time
                let took = 30.0 / self.num_docs as f64;
                (200, json!({"hits": hits, "took_ms": took}).to_string())
            }
            _ => (404, json!({"detail": "Not Found"}).to_string()),
        }
    }
}

/// Serve `shard` on a free port; its base URL.
async fn start(shard: &Arc<Shard>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let shard = shard.clone();
    tokio::spawn(async move {
        loop {
            let (stream, _) = listener.accept().await.unwrap();
            let shard = shard.clone();
            tokio::spawn(async move {
                let service = service_fn(move |req: Request<Incoming>| {
                    let shard = shard.clone();
                    async move {
                        let params = parse_query(req.uri().query().unwrap_or(""));
                        let (status, body) = match shard.answer(req.uri().path(), &params) {
                            Answer::Send(status, body) => (status, body),
                            Answer::HangUp => return Err(std::io::Error::other("forced hang-up")),
                            Answer::Hold(status, body) => {
                                tokio::time::sleep(HOLD).await;
                                (status, body)
                            }
                        };
                        let resp = Response::builder()
                            .status(status)
                            .body(Full::new(Bytes::from(body)))
                            .unwrap();
                        Ok::<_, std::io::Error>(resp)
                    }
                });
                let conn = hyper::server::conn::http1::Builder::new();
                let _ = conn.serve_connection(TokioIo::new(stream), service).await;
            });
        }
    });
    format!("http://{addr}")
}

/// An address nothing listens on. Port 1, not a port freed for the occasion:
/// binding port 0 can hand a freed one to another test's server, and never
/// hands out a port this low.
fn dead() -> String {
    "http://127.0.0.1:1".into()
}

fn coordinator_within(groups: Vec<Vec<String>>, timeout: Duration) -> Coordinator {
    let config = Config {
        cooldown: Duration::from_secs(60),
        timeout,
        ..Config::default()
    };
    Coordinator::new(groups, config)
}

fn coordinator(groups: Vec<Vec<String>>, one_trip: bool, cache_terms: usize) -> Coordinator {
    let config = Config {
        cooldown: Duration::from_secs(60),
        timeout: Duration::from_secs(5),
        cache_terms,
        one_trip,
        lead: false,
    };
    Coordinator::new(groups, config)
}

/// Shard A and shard B of the tests below, one replica each.
async fn two_shards() -> (Arc<Shard>, Arc<Shard>, Vec<Vec<String>>) {
    let a = Shard::new(
        10,
        100,
        &[("search", 3), ("engin", 2), ("index", 1)],
        &[("c2", 3.0), ("a1", 1.0)],
    );
    let b = Shard::new(
        20,
        300,
        &[("search", 5), ("engin", 1), ("index", 4)],
        &[("b1", 3.0), ("b3", 2.0)],
    );
    let groups = vec![vec![start(&a).await], vec![start(&b).await]];
    (a, b, groups)
}

fn ids(out: &Value) -> Vec<&str> {
    let hits = out["hits"].as_array().unwrap();
    hits.iter().map(|h| h["doc_id"].as_str().unwrap()).collect()
}

fn count(c: &Coordinator, key: &str) -> u64 {
    c.counts()[key].as_u64().unwrap()
}

fn strings(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

#[test]
fn shards_are_parsed_into_groups_of_replicas() {
    let g = parse_shards(" http://a:1/ , http://b:2 ;; http://c:3// ; , ");
    assert_eq!(
        g,
        vec![
            strings(&["http://a:1", "http://b:2"]),
            strings(&["http://c:3"])
        ]
    );
    assert!(parse_shards("").is_empty());
}

#[test]
fn query_values_round_trip_through_the_encoding() {
    for s in ["c++ naïve café", "a&b=c", "100% sure", "日本語", "~-_.", ""] {
        assert_eq!(decode(&encode(s)), s, "{s:?}");
        assert!(
            encode(s)
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-_.~%".contains(&b))
        );
    }
    assert_eq!(decode("a+b%20c"), "a b c");
    assert_eq!(decode("50%"), "50%");
    assert_eq!(decode("%zz%4"), "%zz%4");
    assert_eq!(decode("%41%4a"), "AJ");
    let q = parse_query("q=a+b&k=3&&flag&k=4");
    assert_eq!(q["q"], "a b");
    assert_eq!(q["k"], "4");
    assert_eq!(q["flag"], "");
}

#[test]
fn k_is_read_as_pydantic_reads_an_integer() {
    let long = "9".repeat(400);
    let too_long = "9".repeat(4301);
    for (text, want) in [
        ("7", Some(7)),
        (" 7\n", Some(7)),
        ("\u{a0}7", Some(7)),
        ("+7", Some(7)),
        ("-7", Some(-7)),
        ("-0", Some(0)),
        ("007", Some(7)),
        ("1_000", Some(1000)),
        ("0_5", Some(5)),
        ("7.0", Some(7)),
        ("-7.00", Some(-7)),
        ("1_0.0", Some(10)),
        ("9223372036854775807", Some(i64::MAX)),
        ("9223372036854775808", Some(i64::MAX)),
        ("-99999999999999999999", Some(-i64::MAX)),
        (long.as_str(), Some(i64::MAX)),
        (too_long.as_str(), None),
        ("", None),
        (" ", None),
        ("+", None),
        ("-", None),
        (".", None),
        ("7.", None),
        (".0", None),
        ("7.5", None),
        ("7.0_0", None),
        ("1__0", None),
        ("_1", None),
        ("1_", None),
        ("+ 7", None),
        ("--7", None),
        ("+-7", None),
        ("7e0", None),
        ("0x10", None),
        ("\u{ff17}", None),
        ("7\0", None),
    ] {
        assert_eq!(parse_k(text), want, "{text:?}");
    }
}

#[test]
fn the_cooldown_is_seconds_and_never_negative() {
    let secs = |text| parse_cooldown(Some(text)).map(|d| d.as_secs_f64());
    assert_eq!(parse_cooldown(None), Ok(Duration::from_secs(5)));
    assert_eq!(secs("2.5"), Ok(2.5));
    assert_eq!(secs(" 3 "), Ok(3.0));
    assert_eq!(secs("0"), Ok(0.0));
    assert_eq!(secs("-1"), Ok(0.0));
    assert_eq!(secs("inf"), Ok(86_400.0));
    assert_eq!(secs("1e19"), Ok(86_400.0));
    for bad in ["nan", "soon", ""] {
        let e = secs(bad).unwrap_err();
        assert!(
            e.contains("SE_SHARD_COOLDOWN_S") && e.contains(&format!("{bad:?}")),
            "{e}"
        );
    }
}

#[test]
fn pooled_connections_expire_before_a_shards_keep_alive() {
    // uvicorn closes a connection idle for 5 s; a pooled one must be gone
    // well before that (a pin on the constant, not a run against uvicorn)
    assert!(POOL_IDLE <= Duration::from_secs(3));
}

#[test]
fn only_http_replicas_are_accepted() {
    let ok = vec![
        strings(&["http://a:1", "http://127.0.0.1:8000"]),
        strings(&["http://b/shard"]),
    ];
    assert_eq!(check_replicas(&ok), Ok(()));
    for bad in [
        "https://a:1",
        "a:1",
        "http://",
        "http:///x",
        "http://u@a:1",
        "http://a:1?x=1",
    ] {
        let e = check_replicas(&[strings(&["http://a:1"]), strings(&[bad])]).unwrap_err();
        assert!(e.contains(&format!("{bad:?}")), "{e}");
    }
}

#[test]
fn a_generation_is_sent_back_as_its_text() {
    assert_eq!(
        generation(&json!({"generation": "e1:4"})),
        Some("e1:4".into())
    );
    assert_eq!(generation(&json!({"generation": 7})), Some("7".into()));
    assert_eq!(generation(&json!({"generation": null})), None);
    assert_eq!(generation(&json!({})), None);
}

#[test]
fn candidates_rotate_and_put_cooling_replicas_last() {
    let g = Group::new(strings(&["a", "b", "c"]));
    let now = Instant::now();
    assert_eq!(g.candidates(now), strings(&["a", "b", "c"]));
    assert_eq!(g.candidates(now), strings(&["b", "c", "a"]));
    assert_eq!(g.candidates(now), strings(&["c", "a", "b"]));
    g.mark_down("a", now + Duration::from_secs(5));
    assert!(g.cooling("a", now) && !g.cooling("b", now));
    assert_eq!(g.candidates(now), strings(&["b", "c", "a"]));
    assert_eq!(g.candidates(now), strings(&["b", "c", "a"]));
    // once the cooldown has passed it is healthy again, in rotation order
    let later = now + Duration::from_secs(5);
    assert!(!g.cooling("a", later));
    assert_eq!(g.candidates(later), strings(&["c", "a", "b"]));
    g.mark_down("b", now + Duration::from_secs(5));
    g.mark_up("b");
    assert!(!g.cooling("b", now));
}

#[tokio::test]
async fn one_trip_caches_each_replicas_statistics_and_merges_by_score() {
    let (a, b, groups) = two_shards().await;
    let c = coordinator(groups, true, 1_000_000);
    let out = c.search("Search engines, searching", 3).await.unwrap();
    // score first, then document id; the first k
    assert_eq!(ids(&out), ["b1", "c2", "b3"]);
    assert_eq!(
        out["hits"][1],
        json!({"doc_id": "c2", "score": 3.0, "title": "T c2", "snippet": "S c2", "shard": 0})
    );
    assert_eq!(out["hits"][0]["shard"], 1);
    assert_eq!(out["query"], "Search engines, searching");
    assert_eq!(
        (&out["k"], &out["shards"], &out["corpus_docs"]),
        (&json!(3), &json!(2), &json!(30))
    );
    assert_eq!(
        (&out["round_trips"], &out["shard_took_ms_max"]),
        (&json!(2), &json!(3.0))
    );
    assert!(out["took_ms"].as_f64().unwrap() >= out["stats_ms"].as_f64().unwrap());
    // each replica was asked once, for the analyzed terms, each once
    for s in [&a, &b] {
        assert_eq!(s.term_fetches(), vec![strings(&["search", "engin"])]);
        let searches = s.seen("/search");
        assert_eq!(searches.len(), 1);
        let p = &searches[0];
        assert_eq!(
            (p["q"].as_str(), p["k"].as_str()),
            ("Search engines, searching", "3")
        );
        assert_eq!((p["mode"].as_str(), p["gen"].as_str()), ("bm25", "g1"));
        // the whole collection's numbers, summed over the shards
        let stats: Value = serde_json::from_str(&p["stats"]).unwrap();
        let want = json!({"num_docs": 30, "total_len": 400, "df": {"search": 8, "engin": 3}});
        assert_eq!(stats, want);
    }
    // cached: one round trip and no fetch
    let again = c.search("engine search", 10).await.unwrap();
    assert_eq!(again["round_trips"], 1);
    // a hit without a title or a snippet gets empty ones
    assert_eq!(
        again["hits"][3],
        json!({"doc_id": "a1", "score": 1.0, "title": "", "snippet": "", "shard": 0})
    );
    assert_eq!(ids(&again), ["b1", "c2", "b3", "a1"]);
    assert_eq!(a.term_fetches().len(), 1);
    // a new term: only it is fetched
    let third = c.search("search index", 10).await.unwrap();
    assert_eq!(third["round_trips"], 2);
    for s in [&a, &b] {
        assert_eq!(s.term_fetches()[1..], [strings(&["index"])]);
        let stats: Value = serde_json::from_str(&s.seen("/search")[2]["stats"]).unwrap();
        assert_eq!(stats["df"], json!({"search": 8, "index": 5}));
    }
    assert_eq!(
        c.counts(),
        json!({"one_trip": 3, "two_phase": 0, "stale": 0, "stats_fetches": 4, "lead": 0, "floored": 0})
    );
}

#[tokio::test]
async fn a_409_drops_that_replicas_cache_and_runs_the_two_phases() {
    let (a, b, groups) = two_shards().await;
    let c = coordinator(groups, true, 1_000_000);
    c.search("search engines", 10).await.unwrap();
    a.set_generation("g2");
    let out = c.search("search engines", 10).await.unwrap();
    assert_eq!(out["round_trips"], 2);
    assert_eq!(ids(&out), ["b1", "c2", "b3", "a1"]);
    assert_eq!(
        c.counts(),
        json!({"one_trip": 1, "two_phase": 1, "stale": 1, "stats_fetches": 2, "lead": 0, "floored": 0})
    );
    // the two phases ask by query and send no generation
    let two_phase = a.seen("/search").pop().unwrap();
    assert!(!two_phase.contains_key("gen"));
    assert_eq!(a.seen("/stats").pop().unwrap()["q"], "search engines");
    // a stale shard is not a failed one
    assert!(!c.groups[0].cooling(&c.groups[0].replicas[0], Instant::now()));
    // only the stale replica's statistics were dropped
    let out = c.search("search engines", 10).await.unwrap();
    assert_eq!(out["round_trips"], 2);
    assert_eq!((a.term_fetches().len(), b.term_fetches().len()), (2, 1));
    assert_eq!(a.seen("/search").pop().unwrap()["gen"], "g2");
    assert_eq!(count(&c, "one_trip"), 2);
}

#[tokio::test]
async fn a_new_generation_on_stats_fetches_every_term_again() {
    let (a, _b, groups) = two_shards().await;
    let c = coordinator(groups, true, 1_000_000);
    c.search("search", 10).await.unwrap();
    a.set_generation("g2");
    // "search" is cached at g1; the fetch of "index" answers g2
    let out = c.search("search index", 10).await.unwrap();
    assert_eq!(out["round_trips"], 2);
    assert_eq!(
        a.term_fetches(),
        vec![
            strings(&["search"]),
            strings(&["index"]),
            strings(&["search", "index"])
        ]
    );
    assert_eq!(a.seen("/search").pop().unwrap()["gen"], "g2");
    assert_eq!(
        c.counts(),
        json!({"one_trip": 2, "two_phase": 0, "stale": 0, "stats_fetches": 5, "lead": 0, "floored": 0})
    );
    // and the cache is of g2 now: nothing more to fetch
    let out = c.search("index search", 10).await.unwrap();
    assert_eq!(out["round_trips"], 1);
    assert_eq!(a.term_fetches().len(), 3);
    // a query with no cached term at a new generation needs one fetch only
    a.set_generation("g3");
    c.search("engines", 10).await.unwrap();
    assert_eq!(a.term_fetches()[3..], [strings(&["engin"])]);
    assert_eq!(a.seen("/search").pop().unwrap()["gen"], "g3");
    // and what was cached at g2 is gone with it
    assert!(
        !c.cache.lock().unwrap()[&c.groups[0].replicas[0]]
            .df
            .contains_key("search")
    );
}

#[tokio::test]
async fn a_dead_replica_falls_back_fails_over_and_cools_down() {
    let a = Shard::new(10, 100, &[("search", 3)], &[("a1", 1.0)]);
    let (gone, live) = (dead(), start(&a).await);
    let c = coordinator(vec![vec![gone.clone(), live.clone()]], true, 1_000_000);
    let out = c.search("search", 10).await.unwrap();
    assert_eq!(ids(&out), ["a1"]);
    assert_eq!(
        c.counts(),
        json!({"one_trip": 0, "two_phase": 1, "stale": 0, "stats_fetches": 0, "lead": 0, "floored": 0})
    );
    let now = Instant::now();
    assert!(c.groups[0].cooling(&gone, now) && !c.groups[0].cooling(&live, now));
    // while it cools down the live replica is offered first, whatever the rotation
    for _ in 0..3 {
        assert_eq!(
            c.search("search", 10).await.unwrap()["hits"][0]["doc_id"],
            "a1"
        );
    }
    assert_eq!((count(&c, "one_trip"), count(&c, "two_phase")), (3, 1));
}

#[tokio::test]
async fn a_group_with_no_replica_left_is_a_503_not_a_partial_answer() {
    let a = Shard::new(10, 100, &[("search", 3)], &[("a1", 1.0)]);
    let gone = dead();
    let c = coordinator(
        vec![vec![start(&a).await], vec![gone.clone()]],
        true,
        1_000_000,
    );
    let e = c.search("search", 10).await.unwrap_err();
    assert_eq!(e.status, 503);
    assert!(
        e.detail
            .starts_with(&format!("no replica answered for [{gone:?}]: ")),
        "{}",
        e.detail
    );
    // a failed query is counted on neither path
    assert_eq!((count(&c, "one_trip"), count(&c, "two_phase")), (0, 0));
}

#[tokio::test]
async fn any_answer_but_a_2xx_on_the_one_trip_path_falls_back() {
    use Forced::{Body, HangUp, Status};
    let cases = [
        Status(302),
        Status(400),
        Status(404),
        Status(409),
        Status(422),
        Status(500),
        Status(503),
        Body("oops"),
        HangUp,
    ];
    for path in ["/stats", "/search"] {
        for forced in cases {
            let (a, _b, groups) = two_shards().await;
            let c = coordinator(groups, true, 1_000_000);
            let replica = c.groups[0].replicas[0].clone();
            c.search("search", 10).await.unwrap();
            a.fail(path, forced, 1);
            // "/stats" is only asked for a term not cached yet
            let q = if path == "/stats" {
                "search index"
            } else {
                "search"
            };
            assert!(c.search_one_trip(q, 10).await.is_err(), "{path} {forced:?}");
            // its cache is dropped; only a 5xx or no answer marks it down, and
            // only a 409 counts as stale
            assert!(
                !c.cache.lock().unwrap().contains_key(&replica),
                "{path} {forced:?}"
            );
            let down = matches!(forced, HangUp | Status(500..));
            let cooling = c.groups[0].cooling(&replica, Instant::now());
            assert_eq!(cooling, down, "{path} {forced:?}");
            assert_eq!(count(&c, "stale"), u64::from(forced == Status(409)));
            // the same again in a whole search: the two phases answer it
            c.groups[0].mark_up(&replica);
            c.search("search", 10).await.unwrap();
            a.fail(path, forced, 1);
            let out = c.search(q, 10).await.unwrap();
            assert_eq!(out["round_trips"], 2, "{path} {forced:?}");
            assert_eq!(ids(&out), ["b1", "c2", "b3", "a1"]);
            assert_eq!((count(&c, "one_trip"), count(&c, "two_phase")), (2, 1));
        }
    }
}

#[tokio::test]
async fn a_stats_answer_without_its_fields_drops_the_cache() {
    for body in [
        "{}",
        r#"{"generation": "g1", "num_docs": 10, "total_len": 100}"#,
        r#"{"generation": null, "num_docs": 10, "total_len": 100, "df": {"index": 1}}"#,
        r#"{"generation": "g1", "num_docs": -1, "total_len": 100, "df": {"index": 1}}"#,
        r#"{"generation": "g1", "num_docs": 10, "total_len": 1.5, "df": {"index": 1}}"#,
        // a count that is not a count is a term left out
        r#"{"generation": "g1", "num_docs": 10, "total_len": 100, "df": {"index": -1}}"#,
        r#"{"generation": "g1", "num_docs": 10, "total_len": 100, "df": {"index": 1.5}}"#,
    ] {
        let (a, _b, groups) = two_shards().await;
        let c = coordinator(groups, true, 1_000_000);
        let replica = c.groups[0].replicas[0].clone();
        c.search("search", 10).await.unwrap();
        // the partial fetch, and the fetch of every term that may follow it
        a.fail("/stats", Forced::Body(body), 2);
        assert!(
            c.search_one_trip("search index", 10).await.is_err(),
            "{body}"
        );
        assert!(!c.cache.lock().unwrap().contains_key(&replica), "{body}");
        assert!(!c.groups[0].cooling(&replica, Instant::now()));
        // nothing was searched with a guess
        assert_eq!(a.seen("/search").len(), 1, "{body}");
    }
}

#[tokio::test]
async fn a_search_answer_without_its_fields_is_left_to_the_two_phases() {
    let (a, _b, groups) = two_shards().await;
    let c = coordinator(groups, true, 1_000_000);
    a.fail(
        "/search",
        Forced::Body(r#"{"hits": [{"doc_id": "x"}], "took_ms": 1}"#),
        1,
    );
    let out = c.search("search", 10).await.unwrap();
    assert_eq!(
        (ids(&out), &out["round_trips"]),
        (vec!["b1", "c2", "b3", "a1"], &json!(2))
    );
    assert_eq!((count(&c, "one_trip"), count(&c, "two_phase")), (0, 1));
    // and in the two phases it is a bad gateway
    for body in [
        "{}",
        r#"{"hits": [], "took_ms": "fast"}"#,
        r#"{"hits": {}, "took_ms": 1}"#,
        r#"{"hits": [{"doc_id": "x"}], "took_ms": 1}"#,
        r#"{"hits": [{"score": 1.0}], "took_ms": 1}"#,
        r#"{"hits": [{"doc_id": 7, "score": 1.0}], "took_ms": 1}"#,
    ] {
        a.fail("/search", Forced::Body(body), 2);
        let e = c.search("search", 10).await.unwrap_err();
        assert_eq!(
            (e.status, e.detail.as_str()),
            (502, "a shard's /search lacks a field")
        );
    }
}

#[tokio::test]
async fn a_score_is_passed_on_digit_for_digit() {
    // 17 significant digits, as a float32 score widened to a double prints
    let a = Shard::new(
        10,
        100,
        &[("search", 3)],
        &[("x", 10.575226783752441), ("y", 0.1)],
    );
    let c = coordinator(vec![vec![start(&a).await]], true, 1_000_000);
    let out = c.search("search", 10).await.unwrap();
    assert_eq!(out["hits"][0]["score"].as_f64(), Some(10.575226783752441));
    assert!(
        out.to_string().contains(r#""score":10.575226783752441,"#),
        "{out}"
    );
    assert!(out.to_string().contains(r#""score":0.1,"#), "{out}");
}

#[tokio::test]
async fn sums_past_64_bits_are_refused() {
    let big = u64::MAX / 2 + 1;
    let a = Shard::new(big, 100, &[("search", 3)], &[("a1", 1.0)]);
    let b = Shard::new(big, 100, &[("search", 3)], &[("b1", 1.0)]);
    for one_trip in [true, false] {
        let groups = vec![vec![start(&a).await], vec![start(&b).await]];
        let c = coordinator(groups, one_trip, 1_000_000);
        let e = c.search("search", 10).await.unwrap_err();
        assert_eq!(
            (e.status, e.detail.as_str()),
            (502, "the shards' statistics pass 64 bits")
        );
    }
    // one under the limit is fine
    let b = Shard::new(big - 1, 100, &[("search", 3)], &[("b1", 1.0)]);
    let c = coordinator(
        vec![vec![start(&a).await], vec![start(&b).await]],
        true,
        1_000_000,
    );
    assert_eq!(
        c.search("search", 10).await.unwrap()["corpus_docs"],
        json!(u64::MAX)
    );
}

#[tokio::test]
async fn a_replica_that_does_not_answer_in_time_is_a_failed_one() {
    let a = Shard::new(10, 100, &[("search", 3)], &[("a1", 1.0)]);
    let c = coordinator_within(vec![vec![start(&a).await]], HOLD / 3);
    // held on the one trip and again in the two phases
    a.fail("/stats", Forced::Hold, 2);
    let t0 = Instant::now();
    let e = c.search("search", 10).await.unwrap_err();
    assert!(t0.elapsed() < HOLD * 5 / 6, "{:?}", t0.elapsed());
    assert_eq!(e.status, 503);
    assert!(
        e.detail
            .ends_with(&format!("timeout from {}", c.groups[0].replicas[0])),
        "{}",
        e.detail
    );
    assert!(c.groups[0].cooling(&c.groups[0].replicas[0], Instant::now()));
}

#[tokio::test]
async fn a_one_trip_answer_clears_a_replicas_down_mark() {
    let a = Shard::new(10, 100, &[("search", 3)], &[("a1", 1.0)]);
    let c = coordinator(vec![vec![start(&a).await]], true, 1_000_000);
    let replica = c.groups[0].replicas[0].clone();
    // the one trip and then the two phases both get a 500: no answer at all
    a.fail("/stats", Forced::Status(500), 2);
    assert_eq!(c.search("search", 10).await.unwrap_err().status, 503);
    assert!(c.groups[0].cooling(&replica, Instant::now()));
    // it is still the group's only candidate, and its answer clears the mark
    let out = c.search("search", 10).await.unwrap();
    assert_eq!((ids(&out), &out["round_trips"]), (vec!["a1"], &json!(2)));
    assert!(!c.groups[0].cooling(&replica, Instant::now()));
    assert_eq!(
        c.counts(),
        json!({"one_trip": 1, "two_phase": 0, "stale": 0, "stats_fetches": 1, "lead": 0, "floored": 0})
    );
}

#[tokio::test]
async fn a_shard_that_leaves_out_a_term_is_not_scored_with_a_guess() {
    for cached in [false, true] {
        let (a, _b, groups) = two_shards().await;
        let c = coordinator(groups, true, 1_000_000);
        let replica = c.groups[0].replicas[0].clone();
        if cached {
            c.search("search", 10).await.unwrap();
        }
        *a.omit.lock().unwrap() = Some("index".to_string());
        assert!(c.search_one_trip("search index", 10).await.is_err());
        assert!(!c.cache.lock().unwrap().contains_key(&replica), "{cached}");
        assert_eq!(a.seen("/search").len(), usize::from(cached));
        // asked for the missing term, then (with a cache) for every term
        let asked = a.term_fetches();
        let want: &[&[&str]] = if cached {
            &[&["search"], &["index"], &["search", "index"]]
        } else {
            &[&["search", "index"]]
        };
        assert_eq!(asked, want, "{cached}");
    }
}

#[tokio::test]
async fn the_two_phases_pass_on_a_4xx_and_fail_over_on_a_5xx() {
    let a = Shard::new(10, 100, &[("search", 3)], &[("a1", 1.0)]);
    let a2 = Shard::new(10, 100, &[("search", 3)], &[("a1", 1.0)]);
    let c = coordinator(
        vec![vec![start(&a).await, start(&a2).await]],
        false,
        1_000_000,
    );
    // a 4xx is the shard's answer to the caller
    a.fail("/stats", Forced::Status(400), 1);
    let e = c.search("search", 10).await.unwrap_err();
    assert_eq!(
        e,
        HttpError {
            status: 400,
            detail: r#"{"detail":"forced 400"}"#.to_string()
        }
    );
    assert_eq!(a2.seen("/stats").len(), 0);
    assert!(!c.groups[0].cooling(&c.groups[0].replicas[0], Instant::now()));
    // a 5xx marks the replica down and the next one answers (rotation: a2, then a)
    a2.fail("/stats", Forced::Status(500), 1);
    let out = c.search("search", 10).await.unwrap();
    assert_eq!(ids(&out), ["a1"]);
    let now = Instant::now();
    assert!(c.groups[0].cooling(&c.groups[0].replicas[1], now));
    assert!(!c.groups[0].cooling(&c.groups[0].replicas[0], now));
    // an answer from a cooling replica clears its mark
    a.fail("/stats", Forced::Status(500), 1);
    c.search("search", 10).await.unwrap();
    assert!(!c.groups[0].cooling(&c.groups[0].replicas[1], Instant::now()));
    // a replica that hangs up is marked down like one that answers 5xx
    // (rotation: a2 first, then a for /search)
    c.groups[0].mark_up(&c.groups[0].replicas[0]);
    a2.fail("/stats", Forced::HangUp, 1);
    assert_eq!(ids(&c.search("search", 10).await.unwrap()), ["a1"]);
    let now = Instant::now();
    assert!(c.groups[0].cooling(&c.groups[0].replicas[1], now));
    assert!(!c.groups[0].cooling(&c.groups[0].replicas[0], now));
    c.groups[0].mark_up(&c.groups[0].replicas[1]);
    // statistics that are not counts are a bad gateway, not a guess
    for body in [
        "{}",
        r#"{"num_docs": 10, "total_len": 100, "df": {"search": -1}}"#,
        r#"{"num_docs": 10, "total_len": 100, "df": {"search": "3"}}"#,
        r#"{"num_docs": 10.5, "total_len": 100, "df": {"search": 3}}"#,
    ] {
        a.fail("/stats", Forced::Body(body), 1);
        a2.fail("/stats", Forced::Body(body), 1);
        let e = c.search("search", 10).await.unwrap_err();
        assert_eq!(
            (e.status, e.detail.as_str()),
            (502, "a shard's /stats lacks a field")
        );
    }
    // a 2xx that is not JSON is a bad gateway, and both replicas down is a 503
    a.fail("/search", Forced::Body("oops"), 1);
    a2.fail("/search", Forced::Body("oops"), 1);
    assert_eq!(c.search("search", 10).await.unwrap_err().status, 502);
    a.fail("/stats", Forced::Status(503), 1);
    a2.fail("/stats", Forced::Status(502), 1);
    let e = c.search("search", 10).await.unwrap_err();
    assert_eq!(e.status, 503);
    assert!(e.detail.contains("no replica answered for") && e.detail.contains(" from http://"));
    assert_eq!(
        c.counts(),
        json!({"one_trip": 0, "two_phase": 3, "stale": 0, "stats_fetches": 0, "lead": 0, "floored": 0})
    );
}

#[tokio::test]
async fn one_trip_can_be_turned_off() {
    let (a, b, groups) = two_shards().await;
    let c = coordinator(groups, false, 1_000_000);
    for _ in 0..2 {
        let out = c.search("search engines", 10).await.unwrap();
        assert_eq!(
            (ids(&out), &out["round_trips"]),
            (vec!["b1", "c2", "b3", "a1"], &json!(2))
        );
    }
    for s in [&a, &b] {
        assert!(s.term_fetches().is_empty());
        assert!(s.seen("/search").iter().all(|p| !p.contains_key("gen")));
        let stats: Value = serde_json::from_str(&s.seen("/search")[0]["stats"]).unwrap();
        let want = json!({"num_docs": 30, "total_len": 400, "df": {"search": 8, "engin": 3}});
        assert_eq!(stats, want);
    }
    assert_eq!(
        c.counts(),
        json!({"one_trip": 0, "two_phase": 2, "stale": 0, "stats_fetches": 0, "lead": 0, "floored": 0})
    );
}

#[tokio::test]
async fn the_term_cache_is_bounded_and_keeps_the_querys_terms() {
    let (a, _b, groups) = two_shards().await;
    let c = coordinator(groups, true, 3);
    let replica = c.groups[0].replicas[0].clone();
    let cached = |c: &Coordinator| {
        let cache = c.cache.lock().unwrap();
        let mut terms: Vec<String> = cache[&replica].df.keys().cloned().collect();
        terms.sort();
        terms
    };
    c.search("search engines", 10).await.unwrap();
    c.search("index", 10).await.unwrap();
    assert_eq!(cached(&c), ["engin", "index", "search"]);
    // a fourth term passes the bound: only the query's terms stay
    let out = c.search("search alpha", 10).await.unwrap();
    assert_eq!(ids(&out), ["b1", "c2", "b3", "a1"]);
    assert_eq!(cached(&c), ["alpha", "search"]);
    assert_eq!(a.term_fetches().pop().unwrap(), ["alpha"]);
    // the term cut loose is fetched again, not guessed
    c.search("engines", 10).await.unwrap();
    assert_eq!(a.term_fetches().pop().unwrap(), ["engin"]);
    assert_eq!(cached(&c), ["alpha", "engin", "search"]);
}

#[tokio::test]
async fn a_late_answer_of_an_old_generation_is_not_merged_into_a_newer_entry() {
    let s = Shard::varying(10, 100, &[("search", 3), ("index", 1)], &[("a1", 1.0)]);
    let c = Arc::new(coordinator(vec![vec![start(&s).await]], true, 1_000_000));
    c.search("search", 10).await.unwrap();
    // "index" is fetched alone; the shard works its answer out at g1 and holds it
    s.fail("/stats", Forced::Hold, 1);
    let late = {
        let c = c.clone();
        tokio::spawn(async move { c.search("search index", 10).await })
    };
    while s.term_fetches().len() < 2 {
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    // meanwhile the shard moves on: a 409 drops the entry, the next search
    // caches "search" at g2
    s.set_generation("g2");
    c.search("search", 10).await.unwrap();
    c.search("search", 10).await.unwrap();
    assert_eq!(count(&c, "stale"), 1);
    assert_eq!(s.seen("/search").pop().unwrap()["gen"], "g2");
    // the held answer is g1's: it is thrown away and both terms are fetched at g2
    let out = late.await.unwrap().unwrap();
    assert_eq!(out["round_trips"], 2);
    let fetches = s.term_fetches();
    assert_eq!(
        fetches[1..],
        [
            strings(&["index"]),
            strings(&["search"]),
            strings(&["search", "index"])
        ]
    );
    let sent = s.seen("/search").pop().unwrap();
    assert_eq!(sent["gen"], "g2");
    let stats: Value = serde_json::from_str(&sent["stats"]).unwrap();
    let want = json!({"num_docs": 11, "total_len": 101, "df": {"search": 4, "index": 2}});
    assert_eq!(stats, want);
    assert_eq!(*s.wrong.lock().unwrap(), Vec::<String>::new());
    assert_eq!(
        c.counts(),
        json!({"one_trip": 3, "two_phase": 1, "stale": 1, "stats_fetches": 4, "lead": 0, "floored": 0})
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn searches_at_once_across_generation_changes_never_mix_generations() {
    let s = Shard::varying(
        10,
        100,
        &[("search", 3), ("engin", 2), ("index", 1), ("alpha", 5)],
        &[("a1", 1.0)],
    );
    let c = Arc::new(coordinator(vec![vec![start(&s).await]], true, 3));
    let queries = [
        "search",
        "search engines",
        "index",
        "engines index",
        "alpha search",
        "beta",
    ];
    // 32 searches in flight at a time, so the shard's listen queue is never
    // the thing under test
    let in_flight = Arc::new(tokio::sync::Semaphore::new(32));
    let mut tasks = Vec::new();
    for i in 0..400usize {
        let (c, s, in_flight) = (c.clone(), s.clone(), in_flight.clone());
        tasks.push(tokio::spawn(async move {
            let _permit = in_flight.acquire().await.unwrap();
            if i % 40 == 20 {
                s.set_generation(&format!("g{i}"));
            }
            c.search(queries[i % queries.len()], 10).await
        }));
    }
    for t in tasks {
        assert_eq!(ids(&t.await.unwrap().unwrap()), ["a1"]);
    }
    assert_eq!(count(&c, "one_trip") + count(&c, "two_phase"), 400);
    // the generation changed under searches on the one-trip path
    assert!(count(&c, "one_trip") > 0 && count(&c, "stats_fetches") > 10);
    // every search the shard accepted for a generation carried the shard's
    // own numbers at that generation, and the cache never passed its bound
    assert_eq!(*s.wrong.lock().unwrap(), Vec::<String>::new());
    assert!(c.cache.lock().unwrap().values().all(|e| e.df.len() <= 3));
}

#[tokio::test]
async fn the_http_layer_answers_as_the_python_app_does() {
    let (a, _b, mut groups) = two_shards().await;
    let gone = dead();
    groups.push(vec![gone.clone()]);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(serve(
        listener,
        Arc::new(coordinator(groups[..2].to_vec(), true, 1_000_000)),
    ));
    let probe = coordinator(vec![], true, 0);
    let get = async |path: &str, params: &[(&str, &str)]| {
        let (status, body) = probe.get(&url, path, params).await.unwrap();
        (status, serde_json::from_slice::<Value>(&body).unwrap())
    };
    let q = "c++ naïve search & engines";
    let (status, out) = get("/search", &[("q", q), ("k", "2")]).await;
    assert_eq!((status, ids(&out)), (200, vec!["b1", "c2"]));
    assert_eq!(a.seen("/search")[0]["q"], q);
    let (status, out) = get("/search", &[("q", "search")]).await;
    assert_eq!((status, &out["k"]), (200, &json!(10)));
    for (k, status, detail) in [
        ("0", 400, "k must be in 1..1000"),
        ("1001", 400, "k must be in 1..1000"),
        ("-3", 400, "k must be in 1..1000"),
        ("99999999999999999999", 400, "k must be in 1..1000"),
        ("ten", 422, "k must be an integer"),
        ("", 422, "k must be an integer"),
        ("2.5", 422, "k must be an integer"),
    ] {
        assert_eq!(
            get("/search", &[("q", "x"), ("k", k)]).await,
            (status, json!({"detail": detail}))
        );
    }
    assert_eq!(
        get("/search", &[("k", "1000")]).await,
        (422, json!({"detail": "q is required"}))
    );
    // the ends of the range, and what pydantic also reads as an integer
    for (k, want) in [("1", 1), (" 2 ", 2), ("+3", 3), ("1_0", 10), ("4.0", 4)] {
        let (status, out) = get("/search", &[("q", "search"), ("k", k)]).await;
        assert_eq!(
            (status, &out["k"], ids(&out).len()),
            (200, &json!(want), want.min(4)),
            "{k:?}"
        );
    }
    assert_eq!(
        get("/search", &[("q", "search"), ("k", "1000")]).await.0,
        200
    );
    assert_eq!(
        get("/nope", &[]).await,
        (404, json!({"detail": "Not Found"}))
    );
    let (status, health) = get("/health", &[]).await;
    assert_eq!(status, 200);
    assert_eq!(
        (&health["status"], &health["groups"], &health["groups_up"]),
        (&json!("ok"), &json!(2), &json!(2))
    );
    assert_eq!(health["one_trip"], true);
    assert_eq!(
        health["queries"],
        json!({"one_trip": 8, "two_phase": 0, "stale": 0, "stats_fetches": 2, "lead": 0, "floored": 0})
    );
    let first = &health["replicas"][0];
    assert_eq!(
        (&first["group"], &first["up"], &first["docs"]),
        (&json!(0), &json!(true), &json!(10))
    );
    assert_eq!(
        (&first["cooling_down"], &health["replicas"][1]["docs"]),
        (&json!(false), &json!(20))
    );
    // a replica whose own /health is not a 200 is not up, and its group with it
    a.fail("/health", Forced::Status(500), 1);
    let (_, health) = get("/health", &[]).await;
    assert_eq!(
        (&health["status"], &health["groups_up"]),
        (&json!("degraded"), &json!(1))
    );
    let first = &health["replicas"][0];
    assert_eq!(
        (&first["up"], &first["docs"], &first["cooling_down"]),
        (&json!(false), &Value::Null, &json!(false))
    );
    // only GET, as the Python app
    let direct = coordinator(groups[..2].to_vec(), true, 1_000_000);
    for path in ["/search", "/health"] {
        for method in [Method::POST, Method::HEAD, Method::PUT] {
            let got = handle(&direct, &method, path, "q=search").await;
            assert_eq!(got, (405, json!({"detail": "Method Not Allowed"})));
        }
    }
    assert_eq!(handle(&direct, &Method::POST, "/nope", "").await.0, 404);
    assert_eq!(direct.counts()["one_trip"], 0);
    // a group whose only replica is gone: degraded, and its searches are 503s
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(serve(
        listener,
        Arc::new(coordinator(groups, true, 1_000_000)),
    ));
    let (status, out) = get_from(&probe, &url, "/search", &[("q", "search")]).await;
    assert_eq!(status, 503);
    assert!(
        out["detail"]
            .as_str()
            .unwrap()
            .starts_with("no replica answered for")
    );
    let (_, health) = get_from(&probe, &url, "/health", &[]).await;
    assert_eq!(
        (&health["status"], &health["groups_up"]),
        (&json!("degraded"), &json!(2))
    );
    let last = &health["replicas"][2];
    assert_eq!(
        (&last["replica"], &last["up"], &last["docs"]),
        (&json!(gone), &json!(false), &Value::Null)
    );
    assert_eq!(last["cooling_down"], true);
}

#[tokio::test]
async fn a_client_that_closes_its_sending_side_still_gets_its_answer() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let a = Shard::new(10, 100, &[("search", 3)], &[("a1", 1.0)]);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let c = coordinator(vec![vec![start(&a).await]], true, 1_000_000);
    tokio::spawn(serve(listener, Arc::new(c)));
    // the answer takes a while, so the half-close is seen before it is ready
    a.fail("/health", Forced::Hold, 1);
    let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    let request = "GET /health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n";
    stream.write_all(request.as_bytes()).await.unwrap();
    stream.shutdown().await.unwrap();
    let mut answer = String::new();
    stream.read_to_string(&mut answer).await.unwrap();
    assert!(answer.starts_with("HTTP/1.1 200 OK\r\n"), "{answer:?}");
    assert!(
        answer.contains("content-type: application/json\r\n"),
        "{answer:?}"
    );
    assert!(
        answer.ends_with("}") && answer.contains(r#""status":"ok""#),
        "{answer:?}"
    );
}

async fn get_from(
    probe: &Coordinator,
    url: &str,
    path: &str,
    params: &[(&str, &str)],
) -> (u16, Value) {
    let (status, body) = probe.get(url, path, params).await.unwrap();
    (status, serde_json::from_slice(&body).unwrap())
}

fn lead_coordinator(groups: Vec<Vec<String>>) -> Coordinator {
    let config = Config {
        cooldown: Duration::from_secs(60),
        timeout: Duration::from_secs(5),
        lead: true,
        ..Config::default()
    };
    Coordinator::new(groups, config)
}

fn hits_of(out: &Value) -> Vec<(String, f64)> {
    let hits = out["hits"].as_array().unwrap();
    hits.iter()
        .map(|h| {
            (
                h["doc_id"].as_str().unwrap().to_string(),
                h["score"].as_f64().unwrap(),
            )
        })
        .collect()
}

#[test]
fn the_kth_floor_is_the_smallest_of_the_first_k_finite_scores() {
    let answer = |scores: &[Value]| {
        let hits: Vec<Value> = scores
            .iter()
            .map(|s| json!({"doc_id": "x", "score": s}))
            .collect();
        json!({"hits": hits})
    };
    let a = answer(&[json!(3.0), json!(1.5), json!(2.0), json!(0.25)]);
    assert_eq!(kth_floor(&a, 1), Some(3.0));
    assert_eq!(kth_floor(&a, 2), Some(1.5));
    assert_eq!(kth_floor(&a, 3), Some(1.5));
    assert_eq!(kth_floor(&a, 4), Some(0.25));
    // fewer than k hits, k of 0, a score that is not a finite number
    assert_eq!(kth_floor(&a, 5), None);
    assert_eq!(kth_floor(&a, 0), None);
    assert_eq!(kth_floor(&answer(&[json!(2.0), Value::Null]), 2), None);
    assert_eq!(kth_floor(&answer(&[json!(2.0), json!("1")]), 2), None);
    assert_eq!(kth_floor(&answer(&[json!(2.0), Value::Null]), 1), Some(2.0));
    assert_eq!(kth_floor(&json!({"took_ms": 1}), 1), None);
}

#[tokio::test]
async fn lead_asks_shard_0_first_and_floors_the_others_at_its_kth_score() {
    let a = Shard::new(
        10,
        100,
        &[("search", 3), ("engin", 2), ("index", 1)],
        &[("a3", 4.0), ("c2", 3.0), ("a2", 2.5), ("a1", 1.0)],
    );
    let b = Shard::new(
        20,
        300,
        &[("search", 5), ("engin", 1), ("index", 4)],
        &[("b1", 3.0), ("b2", 2.5), ("b3", 2.0), ("b4", 0.5)],
    );
    let c = Shard::new(5, 50, &[("search", 1)], &[("e1", 2.5), ("e2", 1.0)]);
    let groups = vec![
        vec![start(&a).await],
        vec![start(&b).await],
        vec![start(&c).await],
    ];
    let plain = coordinator(groups.clone(), true, 1_000_000);
    let lead = lead_coordinator(groups);
    let mut asked = 0;
    for k in 1..=6 {
        let want = plain.search("search index", k).await.unwrap();
        let got = lead.search("search index", k).await.unwrap();
        assert_eq!(hits_of(&got), hits_of(&want), "k={k}");
        // whole hits, each still naming the group it came from
        assert_eq!(got["hits"], want["hits"], "k={k}");
        assert!(
            got["hits"]
                .as_array()
                .unwrap()
                .iter()
                .any(|h| h["shard"] == 0)
        );
        assert_eq!(
            got["round_trips"],
            json!(if k == 1 { 3 } else { 2 }),
            "k={k}"
        );
        asked += 1;
        let last = |s: &Shard| s.seen("/search").last().unwrap().clone();
        assert!(!last(&a).contains_key("floor"), "k={k}");
        // shard 0's k-th score, when it returned k hits
        let want_floor = [4.0, 3.0, 2.5, 1.0].get(k - 1).map(|f: &f64| f.to_string());
        for s in [&b, &c] {
            assert_eq!(last(s).get("floor").cloned(), want_floor, "k={k}");
        }
    }
    assert_eq!(count(&lead, "lead"), asked);
    assert_eq!(count(&lead, "floored"), 4);
    assert_eq!(count(&lead, "one_trip"), asked);
    assert_eq!((count(&plain, "lead"), count(&plain, "floored")), (0, 0));
    // /health names the switch
    let h = lead.health().await;
    assert_eq!(
        (h["lead"].clone(), plain.health().await["lead"].clone()),
        (json!(true), json!(false))
    );
}

#[tokio::test]
async fn lead_waits_for_shard_0_before_the_others() {
    let (a, b, groups) = two_shards().await;
    let lead = lead_coordinator(groups);
    // shard 0 holds its answer; nothing reaches b until it is sent
    a.fail("/search", Forced::Hold, 1);
    let t0 = Instant::now();
    let out = lead.search("search index", 2).await.unwrap();
    assert!(t0.elapsed() >= HOLD);
    assert_eq!(ids(&out), ["b1", "c2"]);
    assert_eq!(b.seen("/search").last().unwrap()["floor"], "1");
    // b's floor is a's k-th score, which exists only once a has answered
    assert_eq!(b.seen("/search").len(), 1);
}

#[tokio::test]
async fn a_failure_in_either_round_falls_back_on_the_two_phases_without_a_floor() {
    for first in [true, false] {
        let (a, b, groups) = two_shards().await;
        let lead = lead_coordinator(groups);
        let failing = if first { &a } else { &b };
        failing.fail("/search", Forced::Status(500), 1);
        let out = lead.search("search index", 2).await.unwrap();
        assert_eq!(ids(&out), ["b1", "c2"], "first={first}");
        assert_eq!(
            (count(&lead, "two_phase"), count(&lead, "lead")),
            (1, 0),
            "first={first}"
        );
        // after shard 0 failed, b was never asked on the one-trip path
        let floored = b
            .seen("/search")
            .iter()
            .filter(|p| p.contains_key("floor"))
            .count();
        assert_eq!(floored, usize::from(!first), "first={first}");
        assert!(a.seen("/search").iter().all(|p| !p.contains_key("floor")));
        // the two phases send no floor
        let last_b = b.seen("/search").last().unwrap().clone();
        assert!(!last_b.contains_key("floor") && !last_b.contains_key("gen"));
    }
}

#[tokio::test]
async fn lead_with_one_group_is_one_round() {
    let (a, _b, groups) = two_shards().await;
    let lead = lead_coordinator(vec![groups[0].clone()]);
    let out = lead.search("search index", 1).await.unwrap();
    assert_eq!(ids(&out), ["c2"]);
    assert_eq!(out["round_trips"], json!(2));
    assert_eq!((count(&lead, "lead"), count(&lead, "one_trip")), (0, 1));
    assert!(!a.seen("/search")[0].contains_key("floor"));
}
