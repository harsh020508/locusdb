# Multi-stage Dockerfile for LocusDB high-performance vector database
# Stage 1: Rust builder
FROM rust:1.83-slim AS builder

WORKDIR /build

# Install build dependencies
RUN apt-get update && apt-get install -y \
    pkg-config \
    libssl-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy manifests
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates

# Build release binary
RUN cargo build --release --bin locusdb-server

# Stage 2: Minimal runtime
FROM debian:bookworm-slim

WORKDIR /app

# Install runtime dependencies
RUN apt-get update && apt-get install -y \
    ca-certificates \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy binary from builder
COPY --from=builder /build/target/release/locusdb-server /usr/local/bin/locusdb-server

# Create data directory
RUN mkdir -p /data && chmod 777 /data

# Expose ports
EXPOSE 8080 50051

# Volume for persistent data
VOLUME ["/data"]

# Healthcheck
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
  CMD curl -f http://localhost:8080/health || exit 1

# Run server
CMD ["locusdb-server", "--data-dir", "/data", "--http-port", "8080", "--grpc-port", "50051"]
