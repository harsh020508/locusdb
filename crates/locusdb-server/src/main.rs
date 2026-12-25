//! LocusDB server binary serving Axum REST HTTP and Tonic gRPC concurrently.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use clap::Parser;
use locusdb_core::collection::LocusDb;
use locusdb_server::grpc::LocusDbGrpcService;
use locusdb_server::http::build_router;
use locusdb_server::AppState;
use tokio::net::TcpListener;
use tokio::sync::watch;
use tokio_stream::wrappers::TcpListenerStream;
use tracing_subscriber::EnvFilter;

/// Command-line configuration for `locusdb-server`.
#[derive(Debug, Parser)]
#[command(name = "locusdb-server", version, about = "LocusDB REST & gRPC server")]
struct Cli {
    /// Directory where collections, WAL files, and snapshots are persisted.
    #[arg(long, env = "LOCUSDB_DATA_DIR", default_value = "./data")]
    data_dir: PathBuf,

    /// Host IP address to bind both HTTP and gRPC listeners on.
    #[arg(long, env = "LOCUSDB_HOST", default_value = "0.0.0.0")]
    host: String,

    /// TCP port for the Axum REST HTTP server.
    #[arg(long, env = "LOCUSDB_HTTP_PORT", default_value_t = 8080)]
    http_port: u16,

    /// TCP port for the Tonic gRPC server.
    #[arg(long, env = "LOCUSDB_GRPC_PORT", default_value_t = 50051)]
    grpc_port: u16,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    let http_addr: SocketAddr = format!("{}:{}", cli.host, cli.http_port).parse()?;
    let grpc_addr: SocketAddr = format!("{}:{}", cli.host, cli.grpc_port).parse()?;

    let data_dir = cli.data_dir.clone();
    let db = tokio::task::spawn_blocking(move || LocusDb::open(&data_dir)).await??;
    let state = AppState::new(Arc::new(db));

    let http_listener = TcpListener::bind(http_addr).await?;
    let grpc_listener = TcpListener::bind(grpc_addr).await?;
    let router = build_router(state.clone());
    let grpc_service = LocusDbGrpcService::new(state.clone());

    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let mut http_shutdown = shutdown_rx.clone();
    let mut grpc_shutdown = shutdown_rx;

    let signal_task = tokio::spawn(async move {
        wait_for_shutdown_signal().await;
        tracing::info!("shutdown signal received, stopping servers...");
        let _ = shutdown_tx.send(true);
    });

    tracing::info!(
        data_dir = %cli.data_dir.display(),
        %http_addr,
        %grpc_addr,
        "starting locusdb-server"
    );

    let http_server = async move {
        axum::serve(http_listener, router)
            .with_graceful_shutdown(async move {
                let _ = http_shutdown.changed().await;
            })
            .await
            .map_err(|e| -> Box<dyn std::error::Error + Send + Sync> { Box::new(e) })
    };

    let grpc_server = async move {
        tonic::transport::Server::builder()
            .add_service(grpc_service)
            .serve_with_incoming_shutdown(TcpListenerStream::new(grpc_listener), async move {
                let _ = grpc_shutdown.changed().await;
            })
            .await
            .map_err(|e| -> Box<dyn std::error::Error + Send + Sync> { Box::new(e) })
    };

    let serve_result = tokio::try_join!(http_server, grpc_server);
    signal_task.abort();

    tracing::info!("flushing WAL buffers for all collections");
    let flush_state = state.clone();
    let _ = tokio::task::spawn_blocking(move || flush_state.flush_all()).await;

    serve_result?;

    tracing::info!("locusdb-server stopped cleanly");
    Ok(())
}

async fn wait_for_shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
}
