//! The `se-shard` binary: what it refuses at start (exit status 2, a message
//! naming the problem) and that it serves an index it is given.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use searchcore::inverted_index::IndexBuilder;

const BIN: &str = env!("CARGO_BIN_EXE_se-shard");

fn index_file(name: &str) -> PathBuf {
    let mut b = IndexBuilder::new();
    b.add("a", "compiled shard server");
    b.add("b", "the shard answers searches");
    b.add("c", "nothing here");
    let path = std::env::temp_dir().join(format!("se-shard-cli-{}-{name}.idx", std::process::id()));
    b.build().save(&path).expect("save");
    path
}

/// Run the binary with only `env` set; (exit code, stderr).
fn run(args: &[&str], env: &[(&str, &str)]) -> (Option<i32>, String) {
    let out = Command::new(BIN)
        .args(args)
        .env_clear()
        .envs(env.iter().copied())
        .stdin(Stdio::null())
        .output()
        .expect("run se-shard");
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn usage_and_setup_errors_exit_2_naming_the_problem() {
    let idx = index_file("refuse");
    let path = idx.to_str().unwrap();
    let ok_env = [("SE_LEXICAL_INDEX", path)];
    for args in [
        &[][..],
        &["--port"],
        &["--port", "x"],
        &["--host"],
        &["--port", "1", "--nope"],
    ] {
        let (code, err) = run(args, &ok_env);
        assert_eq!(code, Some(2), "{args:?}");
        assert!(err.contains("usage:"), "{args:?}: {err}");
    }
    let (code, err) = run(&["--port", "1"], &[]);
    assert_eq!(code, Some(2));
    assert!(err.contains("SE_LEXICAL_INDEX is not set"), "{err}");
    let (code, err) = run(&["--port", "1"], &[("SE_LEXICAL_INDEX", "")]);
    assert_eq!(code, Some(2));
    assert!(err.contains("SE_LEXICAL_INDEX is not set"), "{err}");
    for name in [
        "SE_DOCS",
        "SE_LIVE_INDEX",
        "SE_DENSE_INDEX",
        "SE_CLICK_LOG",
        "SE_SPELLER",
        "SE_AUTOCOMPLETE",
    ] {
        let (code, err) = run(
            &["--port", "1"],
            &[("SE_LEXICAL_INDEX", path), (name, "/x")],
        );
        assert_eq!(code, Some(2), "{name}");
        assert!(err.contains(&format!("{name} is set")), "{name}: {err}");
    }
    let (code, err) = run(
        &["--port", "1"],
        &[("SE_LEXICAL_INDEX", path), ("SE_PUBLIC", "1")],
    );
    assert_eq!(code, Some(2));
    assert!(err.contains("SE_PUBLIC is set"), "{err}");
    for (k, v, said) in [
        ("SE_PREFETCH", "300", "SE_PREFETCH"),
        ("SE_PREFETCH", "x", "SE_PREFETCH"),
        ("SE_SHARD_THREADS", "0", "SE_SHARD_THREADS"),
        ("SE_SHARD_THREADS", "two", "SE_SHARD_THREADS"),
    ] {
        let (code, err) = run(&["--port", "1"], &[("SE_LEXICAL_INDEX", path), (k, v)]);
        assert_eq!(code, Some(2), "{k}={v}");
        assert!(err.contains(said), "{k}={v}: {err}");
    }
    let (code, err) = run(
        &["--port", "1"],
        &[("SE_LEXICAL_INDEX", "/no/such/file.idx")],
    );
    assert_eq!(code, Some(2));
    assert!(err.contains("cannot load /no/such/file.idx"), "{err}");
    let _ = std::fs::remove_file(idx);
}

fn get(port: u16, target: &str) -> Option<(u16, String)> {
    let mut c = TcpStream::connect(("127.0.0.1", port)).ok()?;
    c.set_read_timeout(Some(Duration::from_secs(10))).ok()?;
    write!(
        c,
        "GET {target} HTTP/1.1\r\nhost: t\r\nconnection: close\r\n\r\n"
    )
    .ok()?;
    let mut all = String::new();
    c.read_to_string(&mut all).ok()?;
    let status = all.split(' ').nth(1)?.parse().ok()?;
    Some((status, all[all.find("\r\n\r\n")? + 4..].to_string()))
}

#[test]
fn it_serves_the_index_it_is_given() {
    let idx = index_file("serve");
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut child = Command::new(BIN)
        .args(["--host", "127.0.0.1", "--port", &port.to_string()])
        .env_clear()
        .env("SE_LEXICAL_INDEX", &idx)
        .env("SE_SHARD_THREADS", "2")
        .env("SE_NORM_TABLE", "1")
        .env("SE_PREFETCH", "8")
        .stdin(Stdio::null())
        .spawn()
        .expect("spawn");
    let t0 = Instant::now();
    let health = loop {
        if let Some(h) = get(port, "/health") {
            break h;
        }
        assert!(t0.elapsed() < Duration::from_secs(20), "not up");
        std::thread::sleep(Duration::from_millis(50));
    };
    assert_eq!(health.0, 200);
    for part in [
        r#""lexical_docs":3"#,
        r#""evaluator":{"norm_table":true,"prefetch":8}"#,
        r#""server":"se-shard""#,
        r#""search_threads":2"#,
    ] {
        assert!(health.1.contains(part), "{}", health.1);
    }
    let (st, body) = get(port, "/search?q=shard&k=5").unwrap();
    assert_eq!(st, 200);
    assert!(
        body.contains(r#""doc_id":"a""#) && body.contains(r#""doc_id":"b""#),
        "{body}"
    );
    assert!(!body.contains(r#""doc_id":"c""#));
    let (st, body) = get(port, "/stats?q=shard").unwrap();
    assert_eq!(st, 200);
    assert!(
        body.contains(r#""num_docs":3"#) && body.contains(r#""df":{"shard":2}"#),
        "{body}"
    );
    let _ = child.kill();
    let _ = child.wait();
    let _ = std::fs::remove_file(idx);
}
