//! The coordinator against scriptable shards: the rules of
//! `tests/test_coordinator.py` that live on the coordinator's side.

use super::*;

/// A shard that answers `/stats`, `/search` and `/health` from fixed numbers,
/// checks `gen` as a serve process does, and records every request.
struct Shard {
    generation: Mutex<String>,
    num_docs: u64,
    total_len: u64,
    df: HashMap<String, u64>,
    hits: Vec<(&'static str, f64)>,
    /// path -> (status, how many more requests get it); 200 sends a body that
    /// is not JSON, and 0 hangs up without an answer.
    fail: Mutex<HashMap<String, (u16, usize)>>,
    /// A term `/stats` leaves out of its answer.
    omit: Mutex<Option<String>>,
    log: Mutex<Vec<(String, HashMap<String, String>)>>,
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
    fn new(n: u64, len: u64, df: &[(&str, u64)], hits: &[(&'static str, f64)]) -> Arc<Shard> {
        Arc::new(Shard {
            generation: Mutex::new("g1".to_string()),
            num_docs: n,
            total_len: len,
            df: df.iter().map(|(t, n)| (t.to_string(), *n)).collect(),
            hits: hits.to_vec(),
            fail: Mutex::new(HashMap::new()),
            omit: Mutex::new(None),
            log: Mutex::new(Vec::new()),
        })
    }

    fn set_generation(&self, g: &str) {
        *self.generation.lock().unwrap() = g.to_string();
    }

    fn fail(&self, path: &str, status: u16, times: usize) {
        let mut fail = self.fail.lock().unwrap();
        fail.insert(path.to_string(), (status, times));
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

    fn answer(&self, path: &str, params: &HashMap<String, String>) -> (u16, String) {
        let mut log = self.log.lock().unwrap();
        log.push((path.to_string(), params.clone()));
        drop(log);
        if let Some((status, left)) = self.fail.lock().unwrap().get_mut(path)
            && *left > 0
        {
            *left -= 1;
            let body = json!({"detail": format!("forced {status}")}).to_string();
            return (*status, if *status == 200 { "oops".into() } else { body });
        }
        let generation = self.generation.lock().unwrap().clone();
        let omit = self.omit.lock().unwrap().clone();
        let stats = |terms: Vec<String>| {
            let df: Map<String, Value> = terms
                .iter()
                .filter(|t| omit.as_ref() != Some(t))
                .map(|t| (t.clone(), json!(self.df.get(t).copied().unwrap_or(0))))
                .collect();
            json!({
                "generation": generation,
                "num_docs": self.num_docs,
                "total_len": self.total_len,
                "df": df,
            })
            .to_string()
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
                let hits: Vec<Value> = self
                    .hits
                    .iter()
                    .map(|(id, score)| {
                        json!({"doc_id": id, "score": score, "title": format!("T {id}"),
                               "snippet": format!("S {id}"), "extra": 1})
                    })
                    .collect();
                (200, json!({"hits": hits, "took_ms": 1.5}).to_string())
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
                        let (status, body) = shard.answer(req.uri().path(), &params);
                        if status == 0 {
                            // hang up without an answer: the client sees an error
                            return Err(std::io::Error::other("forced hang-up"));
                        }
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

/// An address nothing listens on.
async fn dead() -> String {
    let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
    format!("http://{}", l.local_addr().unwrap())
}

fn coordinator(groups: Vec<Vec<String>>, one_trip: bool, cache_terms: usize) -> Coordinator {
    let config = Config {
        cooldown: Duration::from_secs(60),
        timeout: Duration::from_secs(5),
        cache_terms,
        one_trip,
    };
    Coordinator::new(groups, config)
}

/// Shard A and shard B of the tests below, one replica each.
async fn two_shards() -> (Arc<Shard>, Arc<Shard>, Vec<Vec<String>>) {
    let a = Shard::new(
        10,
        100,
        &[("search", 3), ("engin", 2), ("index", 1)],
        &[("a2", 3.0), ("a1", 1.0)],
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
    assert_eq!(ids(&out), ["a2", "b1", "b3"]);
    assert_eq!(
        out["hits"][0],
        json!({"doc_id": "a2", "score": 3.0, "title": "T a2",
                                      "snippet": "S a2", "shard": 0})
    );
    assert_eq!(out["hits"][1]["shard"], 1);
    assert_eq!(out["query"], "Search engines, searching");
    assert_eq!(
        (&out["k"], &out["shards"], &out["corpus_docs"]),
        (&json!(3), &json!(2), &json!(30))
    );
    assert_eq!(
        (&out["round_trips"], &out["shard_took_ms_max"]),
        (&json!(2), &json!(1.5))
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
    assert_eq!(ids(&again), ["a2", "b1", "b3", "a1"]);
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
        json!({"one_trip": 3, "two_phase": 0, "stale": 0, "stats_fetches": 4})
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
    assert_eq!(ids(&out), ["a2", "b1", "b3", "a1"]);
    assert_eq!(
        c.counts(),
        json!({"one_trip": 1, "two_phase": 1, "stale": 1, "stats_fetches": 2})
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
        json!({"one_trip": 2, "two_phase": 0, "stale": 0, "stats_fetches": 5})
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
    let (gone, live) = (dead().await, start(&a).await);
    let c = coordinator(vec![vec![gone.clone(), live.clone()]], true, 1_000_000);
    let out = c.search("search", 10).await.unwrap();
    assert_eq!(ids(&out), ["a1"]);
    assert_eq!(
        c.counts(),
        json!({"one_trip": 0, "two_phase": 1, "stale": 0, "stats_fetches": 0})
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
    let gone = dead().await;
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
    for path in ["/stats", "/search"] {
        for status in [400u16, 404, 422, 500, 503, 200, 0] {
            let (a, _b, groups) = two_shards().await;
            let c = coordinator(groups, true, 1_000_000);
            let replica = c.groups[0].replicas[0].clone();
            c.search("search", 10).await.unwrap();
            a.fail(path, status, 1);
            // "/stats" is only asked for a term not cached yet
            let q = if path == "/stats" {
                "search index"
            } else {
                "search"
            };
            assert!(c.search_one_trip(q, 10).await.is_err(), "{path} {status}");
            // its cache is dropped, and only a 5xx or no answer marks it down
            assert!(
                !c.cache.lock().unwrap().contains_key(&replica),
                "{path} {status}"
            );
            let cooling = c.groups[0].cooling(&replica, Instant::now());
            assert_eq!(cooling, status >= 500 || status == 0, "{path} {status}");
            assert_eq!(count(&c, "stale"), 0);
            // the forced answer is used up: the whole search now answers
            a.fail(path, status, 1);
            let out = c.search(q, 10).await.unwrap();
            assert_eq!(out["round_trips"], 2, "{path} {status}");
            assert_eq!(ids(&out), ["a2", "b1", "b3", "a1"]);
            assert_eq!((count(&c, "one_trip"), count(&c, "two_phase")), (1, 1));
        }
    }
}

#[tokio::test]
async fn a_one_trip_answer_clears_a_replicas_down_mark() {
    let a = Shard::new(10, 100, &[("search", 3)], &[("a1", 1.0)]);
    let c = coordinator(vec![vec![start(&a).await]], true, 1_000_000);
    let replica = c.groups[0].replicas[0].clone();
    // the one trip and then the two phases both get a 500: no answer at all
    a.fail("/stats", 500, 2);
    assert_eq!(c.search("search", 10).await.unwrap_err().status, 503);
    assert!(c.groups[0].cooling(&replica, Instant::now()));
    // it is still the group's only candidate, and its answer clears the mark
    let out = c.search("search", 10).await.unwrap();
    assert_eq!((ids(&out), &out["round_trips"]), (vec!["a1"], &json!(2)));
    assert!(!c.groups[0].cooling(&replica, Instant::now()));
    assert_eq!(
        c.counts(),
        json!({"one_trip": 1, "two_phase": 0, "stale": 0, "stats_fetches": 1})
    );
}

#[tokio::test]
async fn a_shard_that_leaves_out_a_term_is_not_scored_with_a_guess() {
    let (a, _b, groups) = two_shards().await;
    let c = coordinator(groups, true, 1_000_000);
    *a.omit.lock().unwrap() = Some("index".to_string());
    assert!(c.search_one_trip("search index", 10).await.is_err());
    assert!(
        !c.cache
            .lock()
            .unwrap()
            .contains_key(&c.groups[0].replicas[0])
    );
    assert_eq!(a.seen("/search").len(), 0);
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
    a.fail("/stats", 400, 1);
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
    a2.fail("/stats", 500, 1);
    let out = c.search("search", 10).await.unwrap();
    assert_eq!(ids(&out), ["a1"]);
    let now = Instant::now();
    assert!(c.groups[0].cooling(&c.groups[0].replicas[1], now));
    assert!(!c.groups[0].cooling(&c.groups[0].replicas[0], now));
    // an answer from a cooling replica clears its mark
    a.fail("/stats", 500, 1);
    c.search("search", 10).await.unwrap();
    assert!(!c.groups[0].cooling(&c.groups[0].replicas[1], Instant::now()));
    // a 2xx that is not JSON is a bad gateway, and both replicas down is a 503
    a.fail("/search", 200, 1);
    a2.fail("/search", 200, 1);
    assert_eq!(c.search("search", 10).await.unwrap_err().status, 502);
    a.fail("/stats", 503, 1);
    a2.fail("/stats", 502, 1);
    let e = c.search("search", 10).await.unwrap_err();
    assert_eq!(e.status, 503);
    assert!(e.detail.contains("no replica answered for") && e.detail.contains(" from http://"));
    assert_eq!(
        c.counts(),
        json!({"one_trip": 0, "two_phase": 2, "stale": 0, "stats_fetches": 0})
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
            (vec!["a2", "b1", "b3", "a1"], &json!(2))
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
        json!({"one_trip": 0, "two_phase": 2, "stale": 0, "stats_fetches": 0})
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
    assert_eq!(ids(&out), ["a2", "b1", "b3", "a1"]);
    assert_eq!(cached(&c), ["alpha", "search"]);
    assert_eq!(a.term_fetches().pop().unwrap(), ["alpha"]);
    // the term cut loose is fetched again, not guessed
    c.search("engines", 10).await.unwrap();
    assert_eq!(a.term_fetches().pop().unwrap(), ["engin"]);
    assert_eq!(cached(&c), ["alpha", "engin", "search"]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn searches_at_once_across_a_generation_change_all_answer() {
    let (a, b, groups) = two_shards().await;
    let c = Arc::new(coordinator(groups, true, 4));
    let queries = [
        "search",
        "search engines",
        "index",
        "engines index",
        "alpha search",
        "beta",
    ];
    let mut tasks = Vec::new();
    for i in 0..200usize {
        let (c, a, b) = (c.clone(), a.clone(), b.clone());
        tasks.push(tokio::spawn(async move {
            if i % 40 == 20 {
                a.set_generation(&format!("g{i}"));
                b.set_generation(&format!("h{i}"));
            }
            c.search(queries[i % queries.len()], 10).await
        }));
    }
    for t in tasks {
        let out = t.await.unwrap().unwrap();
        assert_eq!(ids(&out), ["a2", "b1", "b3", "a1"]);
    }
    assert_eq!(count(&c, "one_trip") + count(&c, "two_phase"), 200);
    // every one-trip search a shard answered named the generation it had then
    // (the shard refuses any other), and the cache never passed its bound
    assert!(c.cache.lock().unwrap().values().all(|s| s.df.len() <= 4));
}

#[tokio::test]
async fn the_http_layer_answers_as_the_python_app_does() {
    let (a, _b, mut groups) = two_shards().await;
    let gone = dead().await;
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
    assert_eq!((status, ids(&out)), (200, vec!["a2", "b1"]));
    assert_eq!(a.seen("/search")[0]["q"], q);
    let (status, out) = get("/search", &[("q", "search")]).await;
    assert_eq!((status, &out["k"]), (200, &json!(10)));
    for (k, status, detail) in [
        ("0", 400, "k must be in 1..1000"),
        ("1001", 400, "k must be in 1..1000"),
        ("ten", 422, "k must be an integer"),
    ] {
        assert_eq!(
            get("/search", &[("q", "x"), ("k", k)]).await,
            (status, json!({"detail": detail}))
        );
    }
    assert_eq!(get("/search", &[("k", "1000")]).await.0, 422);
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
        json!({"one_trip": 3, "two_phase": 0, "stale": 0, "stats_fetches": 2})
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

async fn get_from(
    probe: &Coordinator,
    url: &str,
    path: &str,
    params: &[(&str, &str)],
) -> (u16, Value) {
    let (status, body) = probe.get(url, path, params).await.unwrap();
    (status, serde_json::from_slice(&body).unwrap())
}
