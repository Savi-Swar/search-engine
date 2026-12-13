//! `se-loadgen [--threads N] run SPEC.json` prints the raw samples of one load
//! run as JSON on stdout (see the library docs for the spec).
//! `se-loadgen [--threads N] null-server PORT [DELAY_MS]` serves `{"took_ms": 0.0}`.
//!
//! The runtime is single-threaded unless `--threads` asks for more, so pinning
//! the process to one core (taskset) gives the generator exactly that core.

use std::time::Duration;

fn usage() -> ! {
    eprintln!("usage: se-loadgen [--threads N] run SPEC.json | null-server PORT [DELAY_MS]");
    std::process::exit(2)
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut threads = 1usize;
    if args.first().map(String::as_str) == Some("--threads") {
        threads = args
            .get(1)
            .and_then(|t| t.parse().ok())
            .unwrap_or_else(|| usage());
        args.drain(..2);
    }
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
    match args.first().map(String::as_str) {
        Some("run") => {
            let path = args.get(1).unwrap_or_else(|| usage());
            let text = std::fs::read_to_string(path).expect("read the spec");
            let spec: loadgen::Spec = serde_json::from_str(&text).expect("parse the spec");
            let out = rt.block_on(loadgen::run(spec));
            println!("{out}");
        }
        Some("null-server") => {
            let port: u16 = args
                .get(1)
                .and_then(|p| p.parse().ok())
                .unwrap_or_else(|| usage());
            let delay = args.get(2).and_then(|d| d.parse().ok()).unwrap_or(0u64);
            rt.block_on(async move {
                let l = tokio::net::TcpListener::bind(("127.0.0.1", port))
                    .await
                    .expect("bind");
                loadgen::null_server(l, Duration::from_millis(delay)).await
            });
        }
        _ => usage(),
    }
}
