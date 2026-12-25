.PHONY: build test lint bench py-dev docker-build docker-up docker-down clean help

# Default target
help:
	@echo "LocusDB Makefile"
	@echo ""
	@echo "Available targets:"
	@echo "  build        - Build all workspace crates in release mode"
	@echo "  test         - Run all tests"
	@echo "  lint         - Run clippy linter with strict warnings"
	@echo "  bench        - Run benchmarks and generate plots"
	@echo "  py-dev       - Build Python bindings in development mode"
	@echo "  docker-build - Build Docker image"
	@echo "  docker-up    - Start LocusDB server in Docker"
	@echo "  docker-down  - Stop LocusDB Docker containers"
	@echo "  clean        - Clean build artifacts"

# Build release binaries
build:
	cargo build --release --workspace

# Run all tests
test:
	cargo test --workspace --all-features

# Lint with clippy (strict mode)
lint:
	cargo clippy --workspace --all-targets -- -D warnings

# Run benchmarks and generate plots
bench:
	@echo "==> Downloading/generating benchmark datasets..."
	python scripts/download_datasets.py
	@echo ""
	@echo "==> Running Criterion benchmarks..."
	cargo bench --workspace
	@echo ""
	@echo "==> Running locusdb-bench binary..."
	cargo run --release --bin locusdb-bench -- --output bench_results.json
	@echo ""
	@echo "==> Generating plots..."
	python scripts/plot_benchmarks.py
	@echo ""
	@echo "✓ Benchmark complete! Charts saved to docs/charts/"

# Build Python bindings for development
py-dev:
	cd crates/locusdb-py && maturin develop --release

# Build Docker image
docker-build:
	docker build -t locusdb:latest .

# Start Docker Compose stack
docker-up:
	docker-compose up -d

# Stop Docker Compose stack
docker-down:
	docker-compose down

# Clean build artifacts
clean:
	cargo clean
	rm -rf target/
	rm -f bench_results.json
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
