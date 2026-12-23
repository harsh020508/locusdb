//! # locusdb-cluster
//!
//! Distributed sharding, parallel scatter-gather search, global score fusion, and
//! LSN-ordered WAL primary-replica replication for LocusDB.
//!
//! Modules:
//! - [`router`] — Jump Consistent Hash (Lamping & Veach 2014) and virtual-node hash ring
//! - [`replication`] — LSN-ordered WAL replication log, replica state, and async HTTP puller
//! - [`node`] — Axum HTTP shard node server (`Primary` / `Replica`)
//! - [`coordinator`] — Cluster coordinator with scatter-gather search, global merge, and failover
//! - [`error`] — Unified [`ClusterError`] and HTTP status mapping

pub mod coordinator;
pub mod error;
pub mod node;
pub mod replication;
pub mod router;

pub use coordinator::{
    coordinator_router, ClusterCoordinator, ClusterStatus, CoordinatorSearchRequest, DeleteResult,
    ReadPreference, ShardEndpoint, UpsertBatchResult,
};
pub use error::{ClusterError, Result};
pub use node::{NodeRole, RunningNode, ShardNode, ShardNodeConfig, ShardSearchRequest};
pub use replication::{
    ReplicaState, ReplicatedOp, ReplicationLog, ReplicationPuller, ReplicationPullerConfig,
    WalReplicationEntry, WalStreamResponse, WalWatermarkResponse,
};
pub use router::{
    jump_consistent_hash, jump_shard_for_id, ConsistentHashRing, RouterStrategy, ShardRouter,
    DEFAULT_VNODES_PER_SHARD,
};
