//! `se-coordinator [--host H] --port P` serves `/search` and `/health` over the
//! shard groups in `SE_SHARDS` (`;` between groups, `,` between replicas), with
//! the rules of `search_engine/coordinator.py`.
//!
//! `SE_COORD_ONE_TRIP=0` always takes the two phases, `SE_COORD_LEAD=1`
//! searches the one-trip path in two rounds (shard 0 first, its k-th score
//! the other shards' `floor`), `SE_SHARD_COOLDOWN_S`
//! (default 5) is how long a failed replica is skipped, and `SE_COORD_THREADS`
//! (default 1) is the runtime's worker threads: with 1 the process serves on
//! one core, as one Python coordinator does.

use std::sync::Arc;

use coordinator::{Config, Coordinator, check_replicas, parse_cooldown, parse_shards, serve};

fn usage() -> ! {
    eprintln!("usage: SE_SHARDS=... se-coordinator [--host H] --port P");
    std::process::exit(2)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (mut host, mut port) = ("127.0.0.1".to_string(), None::<u16>);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--host" => host = it.next().cloned().unwrap_or_else(|| usage()),
            "--port" => port = it.next().and_then(|p| p.parse().ok()),
            _ => usage(),
        }
    }
    let port = port.unwrap_or_else(|| usage());
    let env = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let groups = parse_shards(&env("SE_SHARDS").unwrap_or_default());
    if groups.is_empty() {
        eprintln!("SE_SHARDS is not set");
        std::process::exit(2);
    }
    let checked = check_replicas(&groups)
        .and_then(|()| parse_cooldown(env("SE_SHARD_COOLDOWN_S").as_deref()));
    let cooldown = checked.unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(2)
    });
    let config = Config {
        cooldown,
        one_trip: env("SE_COORD_ONE_TRIP").as_deref() != Some("0"),
        lead: env("SE_COORD_LEAD").as_deref() == Some("1"),
        ..Config::default()
    };
    let threads = env("SE_COORD_THREADS")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1);
    let rt = if threads <= 1 {
        tokio::runtime::Builder::new_current_thread()
    } else {
        let mut b = tokio::runtime::Builder::new_multi_thread();
        b.worker_threads(threads);
        b
    }
    .enable_all()
    .build()
    .expect("runtime");
    rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind((host.as_str(), port))
            .await
            .expect("bind");
        serve(listener, Arc::new(Coordinator::new(groups, config))).await
    });
}
