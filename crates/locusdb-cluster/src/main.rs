//! CLI binary for running LocusDB cluster shard nodes and the query coordinator.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use clap::{Parser, Subcommand, ValueEnum};
use locusdb_cluster::{
    coordinator_router, ClusterCoordinator, ReadPreference, ShardEndpoint, ShardNode,
    ShardNodeConfig,
};
use tokio::net::TcpListener;
use tracing_subscriber::EnvFilter;

#[derive(Debug, Parser)]
#[command(
    name = "locusdb-cluster",
    version,
    about = "LocusDB distributed shard node and scatter-gather coordinator"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Start a writable primary or WAL-streaming replica shard node.
    Node {
        /// Node role (`primary` or `replica`).
        #[arg(long, value_enum, default_value_t = CliRole::Primary)]
        role: CliRole,

        /// Logical shard identifier owned by this node.
        #[arg(long, default_value_t = 0)]
        shard_id: u32,

        /// Optional explicit node identifier.
        #[arg(long)]
        node_id: Option<String>,

        /// Primary node URL (required when `--role replica`).
        #[arg(long)]
        primary_url: Option<String>,

        /// Host IP address to bind.
        #[arg(long, default_value = "0.0.0.0")]
        host: String,

        /// TCP port to listen on.
        #[arg(long, default_value_t = 8081)]
        port: u16,

        /// Directory for local LocusDB storage and replication state.
        #[arg(long, default_value = "./cluster-data")]
        data_dir: PathBuf,

        /// Replica WAL poll interval in milliseconds.
        #[arg(long, default_value_t = 50)]
        poll_interval_ms: u64,
    },

    /// Start a stateless scatter-gather cluster coordinator.
    Coordinator {
        /// Host IP address to bind.
        #[arg(long, default_value = "0.0.0.0")]
        host: String,

        /// TCP port to listen on.
        #[arg(long, default_value_t = 8080)]
        port: u16,

        /// Shard specs (`primary_url` or `primary_url+replica1_url+replica2_url`).
        #[arg(long, value_delimiter = ',', required = true)]
        shards: Vec<String>,

        /// Read routing preference.
        #[arg(long, value_enum, default_value_t = CliReadPreference::PreferReplica)]
        read_preference: CliReadPreference,
    },
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum CliRole {
    Primary,
    Replica,
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum CliReadPreference {
    PrimaryOnly,
    PreferReplica,
    RoundRobin,
}

impl From<CliReadPreference> for ReadPreference {
    fn from(value: CliReadPreference) -> Self {
        match value {
            CliReadPreference::PrimaryOnly => Self::PrimaryOnly,
            CliReadPreference::PreferReplica => Self::PreferReplica,
            CliReadPreference::RoundRobin => Self::RoundRobin,
        }
    }
}

fn parse_shard_specs(specs: &[String]) -> Result<Vec<ShardEndpoint>, String> {
    let mut endpoints = Vec::with_capacity(specs.len());
    for (idx, raw) in specs.iter().enumerate() {
        let mut parts = raw
            .split('+')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
        let primary_url = parts
            .next()
            .ok_or_else(|| format!("empty shard specification at index {idx}"))?;
        let replica_urls: Vec<String> = parts.collect();
        endpoints.push(ShardEndpoint::new(idx as u32, primary_url, replica_urls));
    }
    Ok(endpoints)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    match cli.command {
        Commands::Node {
            role,
            shard_id,
            node_id,
            primary_url,
            host,
            port,
            data_dir,
            poll_interval_ms,
        } => {
            let addr: SocketAddr = format!("{host}:{port}").parse()?;
            let role_name = match role {
                CliRole::Primary => "primary",
                CliRole::Replica => "replica",
            };
            let id = node_id.unwrap_or_else(|| format!("{role_name}-shard-{shard_id}-{port}"));

            let mut cfg = match role {
                CliRole::Primary => ShardNodeConfig::primary(id, shard_id, data_dir),
                CliRole::Replica => {
                    let url = primary_url
                        .ok_or("--primary-url is required when starting a replica node")?;
                    ShardNodeConfig::replica(id, shard_id, url, data_dir)
                }
            };
            cfg.poll_interval = Duration::from_millis(poll_interval_ms);

            let node = ShardNode::open(cfg)?;
            let running = node.spawn(addr).await?;
            tracing::info!(
                node_id = %running.node.node_id(),
                shard_id = running.node.shard_id(),
                role = running.node.role().as_str(),
                url = %running.url(),
                "shard node started"
            );

            let _ = tokio::signal::ctrl_c().await;
            tracing::info!("shutting down shard node");
            running.shutdown().await;
        }
        Commands::Coordinator {
            host,
            port,
            shards,
            read_preference,
        } => {
            let addr: SocketAddr = format!("{host}:{port}").parse()?;
            let endpoints = parse_shard_specs(&shards)?;
            let coordinator = Arc::new(ClusterCoordinator::new(endpoints, read_preference.into())?);
            let listener = TcpListener::bind(addr).await?;
            let bound = listener.local_addr()?;
            tracing::info!(
                url = %format!("http://{bound}"),
                shard_count = coordinator.shards().len(),
                "cluster coordinator started"
            );

            axum::serve(listener, coordinator_router(coordinator))
                .with_graceful_shutdown(async {
                    let _ = tokio::signal::ctrl_c().await;
                })
                .await?;
            tracing::info!("cluster coordinator stopped");
        }
    }

    Ok(())
}
