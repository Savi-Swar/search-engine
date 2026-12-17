//! `se-shard [--host H] --port P` serves `/health`, `/stats` and `/search`
//! over the lexical index at `SE_LEXICAL_INDEX`, with the rules of
//! `search_engine/serve.py`, so a coordinator gets the same answers from it as
//! from `uvicorn search_engine.serve:app` with that index.
//!
//! `SE_NORM_TABLE=1` and `SE_PREFETCH=N` are serve.py's evaluator switches.
//! `SE_SHARD_THREADS` (default 1) is the number of threads searches run on;
//! connections, `/health` and `/stats` are served on one more thread, so the
//! accept loop never waits for a search. A variable that would give serve.py
//! something this server does not have (`SE_DOCS`, `SE_LIVE_INDEX`,
//! `SE_DENSE_INDEX`, `SE_CLICK_LOG`, `SE_SPELLER`, `SE_AUTOCOMPLETE`,
//! `SE_PUBLIC=1`) stops it at start. Exit status 2 for a usage or setup error.

use std::path::Path;
use std::sync::Arc;

use searchcore::inverted_index::InvertedIndex;
use shard::{KEEP_ALIVE, Shard, parse_prefetch, refused_env, serve};

fn usage() -> ! {
    eprintln!("usage: SE_LEXICAL_INDEX=PATH se-shard [--host H] --port P");
    std::process::exit(2)
}

fn fail(msg: &str) -> ! {
    eprintln!("se-shard: {msg}");
    std::process::exit(2)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (mut host, mut port) = ("127.0.0.1".to_string(), None::<u16>);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--host" => host = it.next().cloned().unwrap_or_else(|| usage()),
            "--port" => {
                port = Some(
                    it.next()
                        .and_then(|p| p.parse().ok())
                        .unwrap_or_else(|| usage()),
                )
            }
            _ => usage(),
        }
    }
    let port = port.unwrap_or_else(|| usage());
    let env = |k: &str| std::env::var(k).ok();
    if let Some(name) = refused_env(env) {
        fail(&format!(
            "{name} is set, and se-shard serves a lexical index only"
        ));
    }
    let Some(path) = env("SE_LEXICAL_INDEX").filter(|p| !p.is_empty()) else {
        fail("SE_LEXICAL_INDEX is not set")
    };
    let prefetch = parse_prefetch(env("SE_PREFETCH").as_deref()).unwrap_or_else(|e| fail(&e));
    let norm_table = env("SE_NORM_TABLE").as_deref() == Some("1");
    let threads = match env("SE_SHARD_THREADS").filter(|v| !v.is_empty()) {
        None => 1,
        Some(v) => match v.trim().parse::<usize>() {
            Ok(n) if n >= 1 => n,
            _ => fail(&format!(
                "SE_SHARD_THREADS must be a positive integer, not {v:?}"
            )),
        },
    };
    let index = InvertedIndex::load(Path::new(&path))
        .unwrap_or_else(|e| fail(&format!("cannot load {path}: {e}")));
    let shard = Arc::new(Shard::new(index, norm_table, prefetch, threads));
    // one thread for connections; searches on `threads` blocking threads
    let rt = tokio::runtime::Builder::new_current_thread()
        .max_blocking_threads(threads)
        .enable_all()
        .build()
        .expect("runtime");
    rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind((host.as_str(), port))
            .await
            .unwrap_or_else(|e| fail(&format!("cannot bind {host}:{port}: {e}")));
        serve(listener, shard, KEEP_ALIVE).await
    });
}
