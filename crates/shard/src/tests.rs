//! The shard server's parsing, statuses and JSON, against a small index and
//! against the answers serve.py gave for the same requests (recorded from a
//! uvicorn process; `tests/test_shard_bin.py` compares the two live).

use super::*;
use searchcore::inverted_index::IndexBuilder;
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

const DOCS: [(&str, &str); 6] = [
    ("d0", "search engine with an inverted index"),
    ("d1", "a shard holds part of the index"),
    ("d2", "the coordinator merges shard answers"),
    ("d3", "search search search engines rank documents"),
    ("d4", "nothing to see here"),
    ("d5", "engine engine"),
];

static NEXT: AtomicUsize = AtomicUsize::new(0);

/// The small index, saved and loaded back mapped, as the binary loads one.
fn index() -> InvertedIndex {
    let mut b = IndexBuilder::new();
    for (id, text) in DOCS {
        b.add(id, text);
    }
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("se-shard-test-{}-{n}.idx", std::process::id()));
    b.build().save(&path).expect("save");
    let idx = InvertedIndex::load(&path).expect("load");
    let _ = std::fs::remove_file(&path);
    idx
}

fn shard() -> Arc<Shard> {
    Arc::new(Shard::new(index(), false, 0, 1))
}

fn rt() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .max_blocking_threads(1)
        .enable_all()
        .build()
        .expect("runtime")
}

/// `handle` for a GET of `target` (path and query).
fn get(s: &Arc<Shard>, target: &str) -> Reply {
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    rt().block_on(handle(s, &Method::GET, path, query, Some("h:1")))
}

fn json_of(r: &Reply) -> Value {
    serde_json::from_str(&r.body).expect("a JSON body")
}

#[test]
fn floats_are_written_as_python_repr_writes_them() {
    let cases: [(f64, &str); 22] = [
        (0.0, "0.0"),
        (-0.0, "-0.0"),
        (1.0, "1.0"),
        (2.5, "2.5"),
        (100.0, "100.0"),
        (0.1, "0.1"),
        (1e-05, "1e-05"),
        (0.0001, "0.0001"),
        (0.00012345, "0.00012345"),
        (1e16, "1e+16"),
        (1e15, "1000000000000000.0"),
        (1.5e16, "1.5e+16"),
        (123456789012345680.0, "1.2345678901234568e+17"),
        (1.5e-7, "1.5e-07"),
        (1e22, "1e+22"),
        (1e-300, "1e-300"),
        (5e-324, "5e-324"),
        (f64::MAX, "1.7976931348623157e+308"),
        (0.038375030271708965, "0.038375030271708965"),
        (f64::from(0.035_008_49_f32), "0.03500849008560181"),
        (f64::from(-3.2772226_f32), "-3.2772226333618164"),
        (f64::from(7.3e-06_f32), "7.300000106624793e-06"),
    ];
    for (x, want) in cases {
        assert_eq!(py_float(x), want, "{x:e}");
    }
    assert_eq!(py_float(f64::from(1.636_656_2_f32)), "1.6366561651229858");
    // an exact tie at the 17th digit rounds to even, as Python's repr does
    let tie = f64::from_bits(0x3ff7_ae08_0000_0000); // 1.47998809814453125 exactly
    assert_eq!(py_float(tie), "1.4799880981445312");
    for (x, want) in [
        (1e23, "1e+23"),
        (9007199254740992.0, "9007199254740992.0"),
        (1.5e-323, "1.5e-323"),
        (1.0000000000000002, "1.0000000000000002"),
        (0.30000000000000004, "0.30000000000000004"),
        (0.125, "0.125"),
        // beside a power of two the nearest 16 digits do not round-trip
        (7.120236347223045e-307, "7.120236347223045e-307"),
    ] {
        assert_eq!(py_float(x), want);
    }
    assert_eq!(py_float(f64::from(12345678.0_f32)), "12345678.0");
    assert_eq!(
        (py_float(f64::NAN), py_float(f64::INFINITY)),
        ("nan".into(), "inf".into())
    );
}

#[test]
fn strings_are_quoted_as_python_repr_quotes_them() {
    assert_eq!(py_repr("abc"), "'abc'");
    assert_eq!(py_repr("it's"), "\"it's\"");
    assert_eq!(py_repr("a\"b'c"), "'a\"b\\'c'");
    assert_eq!(py_repr("a\\b\nc\x01\x7f"), "'a\\\\b\\nc\\x01\\x7f'");
    assert_eq!(py_repr("say \"hi\""), "'say \"hi\"'");
    assert_eq!(py_repr("\t\r"), "'\\t\\r'");
}

#[test]
fn query_strings_decode_as_starlette_decodes_them() {
    let p = parse_query("q=a+b%20c&k=3&k=4&flag&=v&x=%zz&y=%E2%82%AC&z=%FF");
    assert_eq!(p["q"], "a b c");
    assert_eq!(p["k"], "4", "a later key wins");
    assert_eq!(p["flag"], "");
    assert_eq!(p[""], "v");
    assert_eq!(p["x"], "%zz");
    assert_eq!(p["y"], "€");
    assert_eq!(p["z"], "\u{fffd}");
    assert!(parse_query("").is_empty() && parse_query("&&").is_empty());
}

#[test]
fn k_and_booleans_parse_as_pydantic_parses_them() {
    for (t, want) in [
        ("5", Some(5)),
        (" 5 ", Some(5)),
        ("+5", Some(5)),
        ("-1", Some(-1)),
        ("1_0", Some(10)),
        ("5.0", Some(5)),
        ("5.00", Some(5)),
        ("99999999999999999999", Some(i64::MAX)),
        ("1.5", None),
        ("5.", None),
        ("1__0", None),
        ("_1", None),
        ("1_", None),
        ("", None),
        ("abc", None),
        ("1e3", None),
        ("\u{663}", None),
    ] {
        assert_eq!(parse_k(t), want, "{t:?}");
    }
    for t in ["true", "True", "TRUE", "yes", "on", "1", "t", "Y"] {
        assert_eq!(parse_bool(t), Some(true), "{t}");
    }
    for t in ["false", "No", "off", "0", "f", "n"] {
        assert_eq!(parse_bool(t), Some(false), "{t}");
    }
    for t in ["", " true", "2", "maybe"] {
        assert_eq!(parse_bool(t), None, "{t:?}");
    }
}

#[test]
fn python_int_of_a_string() {
    assert_eq!(py_int(" 1_0 "), Ok(PyInt::Fits(10)));
    assert_eq!(py_int("-7"), Ok(PyInt::Fits(-7)));
    assert_eq!(py_int("0012"), Ok(PyInt::Fits(12)));
    assert_eq!(py_int(&"9".repeat(40)), Ok(PyInt::Huge));
    assert_eq!(
        py_int("abc").unwrap_err(),
        "invalid literal for int() with base 10: 'abc'"
    );
    assert_eq!(
        py_int("").unwrap_err(),
        "invalid literal for int() with base 10: ''"
    );
    for t in ["1__0", "_1", "1_", "1.0", "+", "0x10", "1 0"] {
        assert!(py_int(t).is_err(), "{t:?}");
    }
    assert!(
        py_int(&"1".repeat(4301))
            .unwrap_err()
            .starts_with("Exceeds the limit (4300 digits)")
    );
    assert_eq!(py_int(&"1".repeat(4300)), Ok(PyInt::Huge));
}

#[test]
fn the_environment_serve_reads_and_this_server_refuses() {
    let none = |_: &str| None::<String>;
    assert_eq!(refused_env(none), None);
    for k in REFUSED_ENV {
        let v = if k == "SE_PUBLIC" { "1" } else { "/some/path" };
        assert_eq!(
            refused_env(|n: &str| (n == k).then(|| v.to_string())),
            Some(k)
        );
        // empty is unset, as serve.py's `if p := os.environ.get(...)` reads it
        assert_eq!(refused_env(|n: &str| (n == k).then(String::new)), None);
    }
    assert_eq!(
        refused_env(|n: &str| (n == "SE_PUBLIC").then(|| "0".into())),
        None
    );
    assert_eq!(
        refused_env(|n: &str| (n == "SE_DENSE_IDS").then(|| "x".into())),
        None
    );
    assert_eq!(parse_prefetch(None), Ok(0));
    assert_eq!(parse_prefetch(Some("")), Ok(0));
    assert_eq!(parse_prefetch(Some(" 8 ")), Ok(8));
    assert_eq!(parse_prefetch(Some("255")), Ok(255));
    for bad in ["256", "-1", "x", "8.0"] {
        assert!(parse_prefetch(Some(bad)).is_err(), "{bad}");
    }
}

#[test]
fn epochs_are_sixteen_hex_and_differ() {
    let (a, b) = (new_epoch(), new_epoch());
    assert_eq!(a.len(), 16);
    assert!(
        a.bytes()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
    );
    assert_ne!(a, b);
    assert_ne!(shard().epoch(), shard().epoch());
    assert_eq!(Shard::new(index(), false, 0, 0).threads(), 1);
    assert_eq!(Shard::new(index(), false, 0, 4).threads(), 4);
}

/// What serve.py answered for each `stats` value (recorded from uvicorn).
#[test]
fn stats_parse_with_serve_statuses_and_messages() {
    let bad = |s: &str| match parse_stats(s) {
        Err(StatsError::Bad(m)) => m.strip_prefix("bad stats: ").expect("prefixed").to_string(),
        other => panic!("{s}: {other:?}"),
    };
    assert_eq!(
        bad("[]"),
        "list indices must be integers or slices, not str"
    );
    assert_eq!(bad("\"s\""), "string indices must be integers, not 'str'");
    assert_eq!(bad("5"), "'int' object is not subscriptable");
    assert_eq!(bad("5.5"), "'float' object is not subscriptable");
    assert_eq!(bad("null"), "'NoneType' object is not subscriptable");
    assert_eq!(bad("true"), "'bool' object is not subscriptable");
    assert_eq!(bad("{}"), "'num_docs'");
    assert_eq!(bad(r#"{"num_docs":3}"#), "'total_len'");
    assert_eq!(bad(r#"{"num_docs":3,"total_len":4}"#), "'df'");
    let int_arg = "int() argument must be a string, a bytes-like object or a real number, not";
    assert_eq!(
        bad(r#"{"num_docs":null,"total_len":1,"df":{}}"#),
        format!("{int_arg} 'NoneType'")
    );
    assert_eq!(
        bad(r#"{"num_docs":[1],"total_len":1,"df":{}}"#),
        format!("{int_arg} 'list'")
    );
    assert_eq!(
        bad(r#"{"num_docs":1,"total_len":{},"df":{}}"#),
        format!("{int_arg} 'dict'")
    );
    assert_eq!(
        bad(r#"{"num_docs":"abc","total_len":1,"df":{}}"#),
        "invalid literal for int() with base 10: 'abc'"
    );
    assert_eq!(
        bad(r#"{"num_docs":"it's","total_len":1,"df":{}}"#),
        "invalid literal for int() with base 10: \"it's\""
    );
    let df = |d: &str| format!(r#"{{"num_docs":10,"total_len":100,"df":{d}}}"#);
    assert_eq!(bad(&df("5")), "'int' object is not iterable");
    assert_eq!(bad(&df("null")), "'NoneType' object is not iterable");
    assert_eq!(
        bad(&df("\"ab\"")),
        "dictionary update sequence element #0 has length 1; 2 is required"
    );
    assert_eq!(
        bad(&df(r#"[["search",2,3]]"#)),
        "dictionary update sequence element #0 has length 3; 2 is required"
    );
    assert_eq!(
        bad(&df(r#"[["a",1],"abc"]"#)),
        "dictionary update sequence element #1 has length 3; 2 is required"
    );
    assert_eq!(
        bad(&df(r#"[["a",1],["b",2,3]]"#)),
        "dictionary update sequence element #1 has length 3; 2 is required"
    );
    assert_eq!(
        bad(&df("[5]")),
        "cannot convert dictionary update sequence element #0 to a sequence"
    );
    assert_eq!(bad(&df("[[[1],2]]")), "unhashable type: 'list'");
    assert!(matches!(parse_stats("x"), Err(StatsError::Bad(m)) if m.starts_with("bad stats: ")));
    // what pyo3 refuses during the search: a 500
    for s in [
        r#"{"num_docs":-1,"total_len":100,"df":{}}"#,
        r#"{"num_docs":18446744073709551616,"total_len":1,"df":{}}"#,
        r#"{"num_docs":1,"total_len":"-5","df":{}}"#,
        &df(r#"{"search":1.5}"#),
        &df(r#"{"search":-1}"#),
        &df(r#"{"search":"2"}"#),
        &df(r#"[[1,2]]"#),
        &df(r#"["ab"]"#),
    ] {
        assert_eq!(parse_stats(s).unwrap_err(), StatsError::Internal, "{s}");
    }
    // what Python converts
    let ok = |s: &str| parse_stats(s).expect(s);
    let st = ok(r#"{"num_docs":" 1_0 ","total_len":100.9,"df":{"search":true,"a":3}}"#);
    assert_eq!((st.num_docs, st.total_len), (10, 100));
    assert_eq!((st.df["search"], st.df["a"], st.df.len()), (1, 3, 2));
    assert_eq!(ok(r#"{"num_docs":true,"total_len":0,"df":""}"#).num_docs, 1);
    assert!(ok(r#"{"num_docs":1,"total_len":0,"df":[]}"#).df.is_empty());
    let pairs = ok(r#"{"num_docs":1,"total_len":2,"df":[["search",2],["search",5]]}"#);
    assert_eq!(pairs.df["search"], 5, "a later pair wins");
    let max = ok(r#"{"num_docs":18446744073709551615,"total_len":0,"df":{}}"#);
    assert_eq!(max.num_docs, u64::MAX);
}

#[test]
fn terms_parse_as_serve_reads_them() {
    assert_eq!(
        parse_terms(r#"["a","b"]"#),
        Ok(vec!["a".into(), "b".into()])
    );
    assert_eq!(parse_terms("[]"), Ok(vec![]));
    let not_list = "bad terms: terms must be a JSON list of strings";
    for t in ["[1]", "{}", "\"a\"", "null", r#"["a",null]"#] {
        assert_eq!(parse_terms(t).unwrap_err(), not_list, "{t}");
    }
    assert!(parse_terms("x").unwrap_err().starts_with("bad terms: "));
}

#[test]
fn health_reports_what_the_coordinators_and_harness_read() {
    let s = Arc::new(Shard::new(index(), true, 8, 3));
    let r = get(&s, "/health");
    assert_eq!((r.status, r.content_type), (200, Some("application/json")));
    assert_eq!(
        r.body,
        concat!(
            r#"{"status":"ok","modes":["bm25"],"answers":true,"lexical_docs":6,"#,
            r#""evaluator":{"norm_table":true,"prefetch":8},"dense_vectors":0,"#,
            r#""crawler":null,"interleave":null,"server":"se-shard","search_threads":3}"#
        )
    );
    let plain = get(&shard(), "/health");
    assert!(
        plain
            .body
            .contains(r#""evaluator":{"norm_table":false,"prefetch":0}"#)
    );
    assert!(plain.body.contains(r#""search_threads":1"#));
}

#[test]
fn stats_in_both_forms_with_serve_errors() {
    let s = shard();
    let e = s.epoch().to_string();
    let r = get(&s, "/stats?q=Searching+engines%27+the+zzz+search");
    assert_eq!(r.status, 200);
    let total: u64 = DOCS
        .iter()
        .map(|(_, t)| s.index.term_stats(t).len() as u64)
        .sum::<u64>();
    assert!(total > 0);
    assert_eq!(
        r.body,
        format!(
            r#"{{"generation":"{e}","num_docs":6,"total_len":{},"df":{{"search":2,"engin":3,"zzz":0}}}}"#,
            s.index.total_len()
        )
    );
    // terms already analyzed, each where it first appears, with its last count
    let r = get(
        &s,
        "/stats?terms=%5B%22shard%22%2C%22zzz%22%2C%22shard%22%2C%22search%22%5D",
    );
    assert_eq!(r.status, 200);
    assert_eq!(
        json_of(&r)["df"],
        serde_json::json!({"shard": 2, "zzz": 0, "search": 2})
    );
    assert!(
        r.body.contains(r#""df":{"shard":2,"zzz":0,"search":2}}"#),
        "{}",
        r.body
    );
    assert_eq!(json_of(&r)["generation"], e.as_str());
    let empty = get(&s, "/stats?q=");
    assert_eq!(
        (empty.status, json_of(&empty)["df"].clone()),
        (200, serde_json::json!({}))
    );
    let both = r#"{"detail":"give exactly one of q and terms"}"#;
    for t in ["/stats", "/stats?q=a&terms=[]", "/stats?other=1"] {
        let r = get(&s, t);
        assert_eq!((r.status, r.body.as_str()), (400, both), "{t}");
    }
    let r = get(&s, "/stats?terms=[1]");
    assert_eq!(
        (r.status, r.body.as_str()),
        (
            400,
            r#"{"detail":"bad terms: terms must be a JSON list of strings"}"#
        )
    );
    let r = get(&s, "/stats?terms=x");
    assert_eq!(r.status, 400);
    assert!(
        json_of(&r)["detail"]
            .as_str()
            .unwrap()
            .starts_with("bad terms: ")
    );
}

/// The search JSON: FastAPI's keys in order, each score digit for digit.
fn expected_search(s: &Shard, q: &str, k: usize, stats: Option<&CollectionStats>) -> String {
    let hits: Vec<String> = s
        .search(q, k, stats, f32::NEG_INFINITY)
        .iter()
        .map(|(d, sc)| {
            format!(
                r#"{{"doc_id":"{d}","score":{},"title":"","snippet":"","team":null}}"#,
                py_float(f64::from(*sc))
            )
        })
        .collect();
    format!(
        r#"{{"query":{},"mode":"bm25","hits":[{}],"took_ms":"#,
        js(q),
        hits.join(",")
    )
}

fn without_took(body: &str) -> String {
    let at = body.find(r#""took_ms":"#).expect("took_ms") + r#""took_ms":"#.len();
    let rest = &body[at..];
    let end = rest.find(',').expect("a key after took_ms");
    assert!(rest[..end].parse::<f64>().is_ok_and(|t| t >= 0.0), "{rest}");
    assert_eq!(&rest[end..], r#","query_id":null,"interleave":null}"#);
    body[..at].to_string()
}

#[test]
fn search_answers_as_serve_does() {
    let s = shard();
    let r = get(&s, "/search?q=search+engine&k=3");
    assert_eq!((r.status, r.content_type), (200, Some("application/json")));
    assert_eq!(
        without_took(&r.body),
        expected_search(&s, "search engine", 3, None)
    );
    assert_eq!(json_of(&r)["hits"].as_array().unwrap().len(), 3);
    // the scores are the index's own, and k defaults to 10
    let direct = s
        .index
        .search_with("engine", 10, Bm25Params::default(), None, None);
    let r = get(&s, "/search?q=engine");
    let hits = json_of(&r)["hits"].as_array().unwrap().clone();
    assert_eq!(hits.len(), direct.len());
    for (h, d) in hits.iter().zip(&direct) {
        assert_eq!(h["doc_id"], s.index.ext_id(d.doc));
        assert_eq!(h["score"].as_f64().unwrap(), f64::from(d.score));
    }
    // k defaults to 10: all six documents of a query that matches each
    let r = get(&s, "/search?q=search+shard+coordinator+engine+nothing");
    assert_eq!(json_of(&r)["hits"].as_array().unwrap().len(), 6);
    // took_ms is milliseconds, within the time the whole request took
    let t0 = Instant::now();
    let r = get(&s, "/search?q=search+engine");
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
    let took = json_of(&r)["took_ms"].as_f64().unwrap();
    assert!(took > 0.0 && took <= wall_ms, "{took} of {wall_ms}");
    // a query with no hits, an empty one, and k of 1000 and 1
    for t in ["/search?q=zzz", "/search?q=", "/search?q=a+the&k=1000"] {
        let r = get(&s, t);
        assert_eq!(r.status, 200, "{t}");
        assert_eq!(json_of(&r)["hits"], serde_json::json!([]), "{t}");
    }
    let one = get(&s, "/search?q=search&k=1");
    assert_eq!(json_of(&one)["hits"].as_array().unwrap().len(), 1);
    // `correct` with no speller and an empty `interleave` change nothing
    let base = without_took(&get(&s, "/search?q=shard+index").body);
    for extra in [
        "&correct=true",
        "&correct=0",
        "&interleave=",
        "&stats=",
        "&k=10",
    ] {
        let r = get(&s, &format!("/search?q=shard+index{extra}"));
        assert_eq!(
            (r.status, without_took(&r.body)),
            (200, base.clone()),
            "{extra}"
        );
    }
    // non-ASCII and quotes in the query come back as JSON strings
    let r = get(&s, "/search?q=na%C3%AFve+%22x%22%5C");
    assert_eq!(json_of(&r)["query"], "naïve \"x\"\\");
}

#[test]
fn global_statistics_change_the_scores_and_gen_is_checked_after() {
    let s = shard();
    let st = r#"{"num_docs":100,"total_len":900,"df":{"search":7,"engin":1}}"#;
    let enc = st
        .replace('{', "%7B")
        .replace('}', "%7D")
        .replace('"', "%22");
    let want = CollectionStats {
        num_docs: 100,
        total_len: 900,
        df: [("search".to_string(), 7), ("engin".to_string(), 1)].into(),
    };
    let r = get(&s, &format!("/search?q=search+engine&k=4&stats={enc}"));
    assert_eq!(r.status, 200);
    assert_eq!(
        without_took(&r.body),
        expected_search(&s, "search engine", 4, Some(&want))
    );
    assert_ne!(
        without_took(&r.body),
        expected_search(&s, "search engine", 4, None)
    );
    // the right generation is served, any other is a 409 naming both
    let e = s.epoch().to_string();
    let r = get(
        &s,
        &format!("/search?q=search+engine&k=4&stats={enc}&gen={e}"),
    );
    assert_eq!(
        without_took(&r.body),
        expected_search(&s, "search engine", 4, Some(&want))
    );
    for g in ["abc", "", "ABC%20d"] {
        let r = get(&s, &format!("/search?q=search&stats={enc}&gen={g}"));
        let shown = decode(g);
        assert_eq!(r.status, 409, "{g}");
        assert_eq!(
            r.body,
            format!(r#"{{"detail":"stale statistics: generation {shown}, now {e}"}}"#)
        );
    }
    // a bad stats value is refused before the generation is looked at
    let r = get(&s, "/search?q=search&stats=%5B%5D&gen=abc");
    assert_eq!(r.status, 400);
    let r = get(
        &s,
        "/search?q=search&stats=%7B%22num_docs%22%3A-1%2C%22total_len%22%3A1%2C%22df%22%3A%7B%7D%7D&gen=abc",
    );
    assert_eq!(r, Reply::internal());
    assert_eq!(r.body, "Internal Server Error");
    assert_eq!(r.content_type, Some("text/plain; charset=utf-8"));
}

#[test]
fn refusals_come_in_serve_order_with_fastapi_bodies() {
    let s = shard();
    let k_msg = "Input should be a valid integer, unable to parse string as an integer";
    let cases: Vec<(&str, u16, String)> = vec![
        (
            "/search?k=3",
            422,
            r#"{"detail":[{"type":"missing","loc":["query","q"],"msg":"Field required","input":null}]}"#.into(),
        ),
        (
            "/search?q=x&k=abc",
            422,
            format!(r#"{{"detail":[{{"type":"int_parsing","loc":["query","k"],"msg":"{k_msg}","input":"abc"}}]}}"#),
        ),
        (
            "/search?q=x&k=",
            422,
            format!(r#"{{"detail":[{{"type":"int_parsing","loc":["query","k"],"msg":"{k_msg}","input":""}}]}}"#),
        ),
        (
            "/search?q=x&mode=BM25",
            422,
            r#"{"detail":[{"type":"literal_error","loc":["query","mode"],"msg":"Input should be 'bm25', 'dense' or 'hybrid'","input":"BM25","ctx":{"expected":"'bm25', 'dense' or 'hybrid'"}}]}"#.into(),
        ),
        (
            "/search?q=x&correct=%20true",
            422,
            r#"{"detail":[{"type":"bool_parsing","loc":["query","correct"],"msg":"Input should be a valid boolean, unable to interpret input","input":" true"}]}"#.into(),
        ),
        (
            "/search?mode=foo&k=x&correct=maybe",
            422,
            format!(
                r#"{{"detail":[{},{},{},{}]}}"#,
                r#"{"type":"missing","loc":["query","q"],"msg":"Field required","input":null}"#,
                r#"{"type":"literal_error","loc":["query","mode"],"msg":"Input should be 'bm25', 'dense' or 'hybrid'","input":"foo","ctx":{"expected":"'bm25', 'dense' or 'hybrid'"}}"#,
                format_args!(r#"{{"type":"int_parsing","loc":["query","k"],"msg":"{k_msg}","input":"x"}}"#),
                r#"{"type":"bool_parsing","loc":["query","correct"],"msg":"Input should be a valid boolean, unable to interpret input","input":"maybe"}"#,
            ),
        ),
        (
            "/search?q=x&mode=dense&k=0",
            400,
            r#"{"detail":"mode 'dense' not available; have ['bm25']"}"#.into(),
        ),
        (
            "/search?q=x&mode=hybrid",
            400,
            r#"{"detail":"mode 'hybrid' not available; have ['bm25']"}"#.into(),
        ),
        ("/search?q=x&k=0&interleave=a", 400, r#"{"detail":"k must be in 1..1000"}"#.into()),
        ("/search?q=x&k=1001", 400, r#"{"detail":"k must be in 1..1000"}"#.into()),
        ("/search?q=x&k=-1", 400, r#"{"detail":"k must be in 1..1000"}"#.into()),
        (
            "/search?q=x&k=99999999999999999999",
            400,
            r#"{"detail":"k must be in 1..1000"}"#.into(),
        ),
        (
            "/search?q=x&interleave=bm25,bm25&stats=x",
            400,
            r#"{"detail":"interleaving needs click logging (SE_CLICK_LOG)"}"#.into(),
        ),
        (
            "/search?q=x&stats=%7B%7D&gen=zz",
            400,
            r#"{"detail":"bad stats: 'num_docs'"}"#.into(),
        ),
        ("/nope", 404, r#"{"detail":"Not Found"}"#.into()),
        ("/", 404, r#"{"detail":"Not Found"}"#.into()),
        ("//", 404, r#"{"detail":"Not Found"}"#.into()),
        ("/searc/", 404, r#"{"detail":"Not Found"}"#.into()),
    ];
    for (target, status, body) in cases {
        let r = get(&s, target);
        assert_eq!(
            (r.status, r.body.as_str()),
            (status, body.as_str()),
            "{target}"
        );
        assert_eq!(r.content_type, Some("application/json"));
        assert!(!r.allow && r.location.is_none());
    }
}

#[test]
fn methods_and_trailing_slashes_as_starlette_answers_them() {
    let s = shard();
    let r = rt();
    for m in [
        Method::POST,
        Method::HEAD,
        Method::PUT,
        Method::OPTIONS,
        Method::DELETE,
    ] {
        for p in ROUTES {
            let a = r.block_on(handle(&s, &m, p, "q=x", None));
            assert_eq!((a.status, a.allow), (405, true), "{m} {p}");
            assert_eq!(a.body, r#"{"detail":"Method Not Allowed"}"#);
        }
        let a = r.block_on(handle(&s, &m, "/nope", "", None));
        assert_eq!((a.status, a.allow), (404, false));
    }
    let a = r.block_on(handle(
        &s,
        &Method::GET,
        "/search/",
        "q=a+b&k=2",
        Some("127.0.0.1:9"),
    ));
    assert_eq!((a.status, a.content_type, a.body.as_str()), (307, None, ""));
    assert_eq!(
        a.location.as_deref(),
        Some("http://127.0.0.1:9/search?q=a+b&k=2")
    );
    let a = r.block_on(handle(&s, &Method::POST, "/health/", "", Some("h")));
    assert_eq!(
        (a.status, a.location.as_deref()),
        (307, Some("http://h/health"))
    );
    let a = r.block_on(handle(&s, &Method::GET, "/stats///", "q=a", Some("h")));
    assert_eq!(
        (a.status, a.location.as_deref()),
        (307, Some("http://h/stats?q=a"))
    );
}

// ---- over a socket ----

/// Start `shard` on a free port with `keep_alive`; the runtime serves
/// connections on one thread and searches on one blocking thread.
fn start(shard: Arc<Shard>, keep_alive: Duration) -> (tokio::runtime::Runtime, String) {
    let rt = rt();
    let listener = rt.block_on(TcpListener::bind("127.0.0.1:0")).expect("bind");
    let addr = listener.local_addr().expect("addr").to_string();
    rt.spawn(serve(listener, shard, keep_alive));
    (rt, addr)
}

/// One response from `stream`: status, lower-cased headers, body.
async fn read_response(stream: &mut TcpStream) -> Option<(u16, Vec<(String, String)>, String)> {
    read_answer(stream, false).await
}

/// One response; to a HEAD request it has no body, whatever its length says.
async fn read_answer(
    stream: &mut TcpStream,
    is_head: bool,
) -> Option<(u16, Vec<(String, String)>, String)> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    let head_end = loop {
        if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break p;
        }
        let n = stream.read(&mut chunk).await.ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&chunk[..n]);
    };
    let head = String::from_utf8_lossy(&buf[..head_end]).to_string();
    let mut lines = head.split("\r\n");
    let status: u16 = lines.next()?.split(' ').nth(1)?.parse().ok()?;
    let headers: Vec<(String, String)> = lines
        .filter_map(|l| l.split_once(": "))
        .map(|(k, v)| (k.to_ascii_lowercase(), v.to_string()))
        .collect();
    let len: usize = headers
        .iter()
        .find(|(k, _)| k == "content-length")
        .map_or(0, |(_, v)| {
            if is_head {
                0
            } else {
                v.parse::<usize>().unwrap()
            }
        });
    let mut body = buf[head_end + 4..].to_vec();
    while body.len() < len {
        let n = stream.read(&mut chunk).await.ok()?;
        if n == 0 {
            return None;
        }
        body.extend_from_slice(&chunk[..n]);
    }
    Some((status, headers, String::from_utf8_lossy(&body).to_string()))
}

async fn send(stream: &mut TcpStream, method: &str, target: &str) {
    let req = format!("{method} {target} HTTP/1.1\r\nhost: t\r\n\r\n");
    stream.write_all(req.as_bytes()).await.expect("write");
}

#[test]
fn a_client_that_half_closes_still_gets_its_answer() {
    let s = shard();
    let (rt, addr) = start(s.clone(), KEEP_ALIVE);
    rt.block_on(async {
        let mut c = TcpStream::connect(&addr).await.unwrap();
        c.write_all(b"GET /search?q=shard&k=2 HTTP/1.1\r\nhost: t\r\nconnection: close\r\n\r\n")
            .await
            .unwrap();
        c.shutdown().await.unwrap();
        let mut all = String::new();
        c.read_to_string(&mut all).await.unwrap();
        assert!(all.starts_with("HTTP/1.1 200 OK\r\n"), "{all}");
        let body = &all[all.find("\r\n\r\n").unwrap() + 4..];
        assert_eq!(without_took(body), expected_search(&s, "shard", 2, None));
    });
}

#[test]
fn over_a_socket_the_headers_match_uvicorns() {
    let (rt, addr) = start(shard(), KEEP_ALIVE);
    rt.block_on(async {
        let mut c = TcpStream::connect(&addr).await.unwrap();
        // one connection, several requests, as a coordinator's pool keeps one
        send(&mut c, "POST", "/search?q=x").await;
        let (st, h, body) = read_response(&mut c).await.unwrap();
        assert_eq!(
            (st, body.as_str()),
            (405, r#"{"detail":"Method Not Allowed"}"#)
        );
        assert!(h.contains(&("allow".into(), "GET".into())), "{h:?}");
        assert!(h.contains(&("content-type".into(), "application/json".into())));
        send(&mut c, "HEAD", "/health").await;
        let (st, h, body) = read_answer(&mut c, true).await.unwrap();
        // a HEAD answer has no body, whatever its length says
        assert_eq!((st, body.as_str()), (405, ""));
        assert!(h.contains(&("allow".into(), "GET".into())));
        send(&mut c, "GET", "/search/?q=a").await;
        let (st, h, body) = read_response(&mut c).await.unwrap();
        assert_eq!((st, body.as_str()), (307, ""));
        assert!(
            h.contains(&("location".into(), "http://t/search?q=a".into())),
            "{h:?}"
        );
        send(&mut c, "GET", "/health").await;
        let (st, _, body) = read_response(&mut c).await.unwrap();
        assert_eq!(st, 200);
        assert!(body.contains(r#""server":"se-shard""#));
    });
}

#[test]
fn an_idle_connection_lasts_past_uvicorns_five_seconds_then_closes() {
    // the default: still open after 5.2 s idle
    let (rt, addr) = start(shard(), KEEP_ALIVE);
    rt.block_on(async {
        let mut c = TcpStream::connect(&addr).await.unwrap();
        send(&mut c, "GET", "/health").await;
        assert_eq!(read_response(&mut c).await.unwrap().0, 200);
        tokio::time::sleep(Duration::from_millis(5200)).await;
        send(&mut c, "GET", "/health").await;
        assert_eq!(read_response(&mut c).await.map(|r| r.0), Some(200));
    });
    assert!(KEEP_ALIVE >= Duration::from_secs(5));
    // a short timeout closes an idle connection quietly (no answer, EOF)
    let (rt, addr) = start(shard(), Duration::from_millis(300));
    rt.block_on(async {
        let mut c = TcpStream::connect(&addr).await.unwrap();
        send(&mut c, "GET", "/health").await;
        assert_eq!(read_response(&mut c).await.unwrap().0, 200);
        tokio::time::sleep(Duration::from_millis(800)).await;
        let mut rest = Vec::new();
        let n = tokio::time::timeout(Duration::from_secs(5), c.read_to_end(&mut rest))
            .await
            .expect("closed, not hanging")
            .unwrap_or(0);
        assert_eq!(n, 0, "{}", String::from_utf8_lossy(&rest));
    });
}

#[test]
fn a_busy_search_thread_holds_up_neither_accepting_nor_health_nor_stats() {
    let s = shard();
    let (rt, addr) = start(s.clone(), KEEP_ALIVE);
    rt.block_on(async {
        // occupy the one search thread
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let blocker = tokio::task::spawn_blocking(move || {
            let _ = rx.recv_timeout(Duration::from_secs(20));
        });
        let mut searcher = TcpStream::connect(&addr).await.unwrap();
        send(&mut searcher, "GET", "/search?q=shard").await;
        let pending = tokio::spawn(async move { read_response(&mut searcher).await });
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(!pending.is_finished(), "the search waits for the pool");
        // a new connection is accepted and answered meanwhile
        let t0 = Instant::now();
        for target in ["/health", "/stats?q=shard"] {
            let mut c = TcpStream::connect(&addr).await.unwrap();
            send(&mut c, "GET", target).await;
            assert_eq!(read_response(&mut c).await.unwrap().0, 200, "{target}");
        }
        assert!(t0.elapsed() < Duration::from_secs(2));
        assert!(!pending.is_finished());
        tx.send(()).unwrap();
        blocker.await.unwrap();
        let (st, _, body) = pending.await.unwrap().unwrap();
        assert_eq!(st, 200);
        assert_eq!(without_took(&body), expected_search(&s, "shard", 10, None));
    });
}

#[test]
fn many_searches_at_once_all_get_their_own_answer() {
    let s = Arc::new(Shard::new(index(), true, 8, 1));
    let (rt, addr) = start(s.clone(), KEEP_ALIVE);
    let queries = [
        "shard",
        "search engine",
        "index",
        "coordinator answers",
        "zzz",
        "engine",
    ];
    rt.block_on(async {
        let mut tasks = Vec::new();
        for i in 0..48 {
            let (addr, q) = (addr.clone(), queries[i % queries.len()]);
            tasks.push(tokio::spawn(async move {
                let mut c = TcpStream::connect(&addr).await.unwrap();
                let target = format!("/search?q={}&k={}", q.replace(' ', "+"), 1 + i % 4);
                send(&mut c, "GET", &target).await;
                (q, 1 + i % 4, read_response(&mut c).await.unwrap())
            }));
        }
        for t in tasks {
            let (q, k, (st, _, body)) = t.await.unwrap();
            assert_eq!(st, 200);
            assert_eq!(without_took(&body), expected_search(&s, q, k, None), "{q}");
        }
    });
}

/// `SE_FLOAT_CASES=FILE cargo test -p shard -- --ignored`: every line of FILE
/// is a float's bits and Python's `repr` of it.
#[test]
#[ignore]
fn floats_match_python_repr_from_a_file() {
    let path = std::env::var("SE_FLOAT_CASES").expect("SE_FLOAT_CASES");
    let text = std::fs::read_to_string(path).expect("read");
    let mut n = 0;
    for line in text.lines() {
        let (bits, want) = line.split_once(' ').expect("bits repr");
        let x = f64::from_bits(bits.parse().expect("bits"));
        assert_eq!(py_float(x), want, "{bits}");
        n += 1;
    }
    assert!(n > 0);
    eprintln!("{n} floats match");
}

#[test]
fn a_score_that_is_not_finite_is_written_null_as_pydantic_writes_it() {
    // serve's SearchResponse answers 200 with "score":null for NaN and both
    // infinities (checked against FastAPI's TestClient); finite scores are
    // Python's repr of the f32 widened to f64
    for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(crate::score_json(x), "null");
    }
    assert_eq!(crate::score_json(1.5), "1.5");
    assert_eq!(crate::score_json(0.0), "0.0");
    assert_eq!(crate::score_json(0.1), "0.10000000149011612");
}

#[test]
fn a_floor_is_rounded_down_to_an_f32() {
    // an f32 written in full comes back as itself, in either spelling
    for f in [0.0f32, -0.0, 1.5, 0.1, 3.4e-39, f32::MAX, -2.75, 1.0e-45] {
        assert_eq!(f32_at_most(f64::from(f)).to_bits(), f.to_bits(), "{f}");
        let x = f64::from(f);
        assert_eq!(
            parse_floor(&py_float(x)).unwrap().to_bits(),
            f.to_bits(),
            "{f}"
        );
        assert_eq!(
            parse_floor(&format!("{x}")).unwrap().to_bits(),
            f.to_bits(),
            "{f}"
        );
    }
    // between two f32s, the lower one, never the nearer one above
    for x in [0.1f64, 1.0 / 3.0, -0.1, 2.0f64.powi(-140) * 1.3, 1e30] {
        let f = f32_at_most(x);
        assert!(f64::from(f) <= x, "{x}");
        assert!(f64::from(f.next_up()) > x, "{x}");
    }
    let above = f64::from(1.5f32) + 1e-12;
    assert_eq!(f32_at_most(above), 1.5);
    let below = f64::from(1.5f32) - 1e-12;
    assert_eq!(f32_at_most(below), 1.5f32.next_down());
    assert_eq!(f32_at_most(1e300), f32::MAX);
    assert_eq!(f32_at_most(-1e300), f32::NEG_INFINITY);
    assert_eq!(parse_floor("-inf").unwrap(), f32::NEG_INFINITY);
    for bad in ["", "nan", "NaN", "inf", "+infinity", "abc", "1.5x", " 1"] {
        let e = parse_floor(bad).unwrap_err();
        assert_eq!(
            e,
            format!("floor must be a number or -inf, got {}", py_repr(bad))
        );
    }
}

#[test]
fn a_floor_keeps_every_hit_at_or_above_it_in_place() {
    let s = shard();
    let hits = |target: &str| -> Vec<(String, f64)> {
        let r = get(&s, target);
        assert_eq!(r.status, 200, "{target}: {}", r.body);
        json_of(&r)["hits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|h| {
                (
                    h["doc_id"].as_str().unwrap().to_string(),
                    h["score"].as_f64().unwrap(),
                )
            })
            .collect()
    };
    let queries = ["search engine", "index", "shard index engine", "engine"];
    let mut floored_fewer = 0;
    for q in queries {
        let enc = q.replace(' ', "+");
        for k in 1..=4 {
            let all = hits(&format!("/search?q={enc}&k={k}"));
            // no floor, an empty one and -inf are the same search
            for extra in ["&floor=", "&floor=-inf"] {
                assert_eq!(
                    hits(&format!("/search?q={enc}&k={k}{extra}")),
                    all,
                    "{q} {extra}"
                );
            }
            let mut floors: Vec<f64> = all.iter().map(|h| h.1).collect();
            floors.extend(all.iter().map(|h| h.1 * 1.0001));
            floors.push(all.first().map_or(1.0, |h| h.1 * 2.0));
            for f in floors {
                for text in [py_float(f), format!("{f}")] {
                    let got = hits(&format!("/search?q={enc}&k={k}&floor={text}"));
                    // a prefix of the unfloored hits, holding each at or above the floor
                    assert_eq!(got[..], all[..got.len()], "{q} k={k} floor={text}");
                    let must = all.iter().filter(|h| h.1 >= f).count();
                    assert!(got.len() >= must, "{q} k={k} floor={text}");
                    floored_fewer += usize::from(got.len() < all.len());
                }
            }
        }
    }
    // the floor did cut lists short, so the test exercises it
    assert!(floored_fewer > 0);
    // a stale generation is still refused after a floored search
    let r = get(&s, "/search?q=engine&floor=0.5&gen=nope");
    assert_eq!(r.status, 409);
    for bad in ["nan", "inf", "x"] {
        let r = get(&s, &format!("/search?q=engine&floor={bad}"));
        assert_eq!(r.status, 400, "{bad}");
        assert_eq!(
            json_of(&r)["detail"],
            format!("floor must be a number or -inf, got '{bad}'")
        );
    }
}
