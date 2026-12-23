//! **WP-7:** Benchmark harness & real chart plotting for LocusDB.
//!
//! Usage:
//! ```bash
//! cargo run --release -- \
//!   --output bench_results.json \
//!   --vectors 10000 \
//!   --queries 200 \
//!   --dim 128 \
//!   --data-dir /path/to/data \
//!   --quick
//! ```

use std::path::PathBuf;
use std::process;

use clap::Parser;

use crate::runner::{print_markdown_results, run_all_benchmarks, write_results, CliArgs};

mod datasets;
mod metrics;
mod runner;

#[derive(Parser, Debug)]
#[command(name = "locusdb-bench")]
#[command(about = "LocusDB benchmark harness: SIMD, quantization, filtered, hybrid, durability", long_about = None)]
struct Args {
    /// Output JSON file path
    #[arg(long, default_value = "bench_results.json")]
    output: String,

    /// Number of vectors to benchmark
    #[arg(long, default_value = "10000")]
    vectors: usize,

    /// Number of queries to benchmark
    #[arg(long, default_value = "200")]
    queries: usize,

    /// Vector dimensionality
    #[arg(long, default_value = "128")]
    dim: usize,

    /// Data directory for real datasets (SIFT fvecs/ivecs)
    #[arg(long)]
    data_dir: Option<String>,

    /// Quick mode: 2000 vectors, 50 queries
    #[arg(long, default_value = "false")]
    quick: bool,
}

fn main() {
    let args = Args::parse();
    let cli_args = CliArgs {
        output: args.output,
        vectors: args.vectors,
        queries: args.queries,
        dim: args.dim,
        data_dir: args.data_dir,
        quick: args.quick,
    };

    if let Err(e) = run_benchmarks(&cli_args) {
        eprintln!("Benchmark failed: {}", e);
        process::exit(1);
    }
}

fn run_benchmarks(args: &CliArgs) -> Result<(), Box<dyn std::error::Error>> {
    println!("LocusDB Benchmark Harness (WP-7)");
    println!("================================");
    println!();
    println!("Configuration:");
    println!("  Output: {}", args.output);
    println!("  Vectors: {}", args.vectors);
    println!("  Queries: {}", args.queries);
    println!("  Dim: {}", args.dim);
    println!("  Data dir: {:?}", args.data_dir);
    println!("  Quick: {}", args.quick);
    println!();

    // Run all benchmarks
    let results = run_all_benchmarks(args)?;

    // Write JSON output
    let output_path = PathBuf::from(&args.output);
    write_results(&results, &output_path)?;
    println!("\nResults written to {}", output_path.display());

    // Print markdown summary to stdout
    print_markdown_results(&results);

    println!("\n================================");
    println!("Benchmark completed successfully!");
    println!("================================");

    Ok(())
}
