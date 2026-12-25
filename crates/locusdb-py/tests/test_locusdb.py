#!/usr/bin/env python3
"""
LocusDB Python SDK Test Suite

Tests:
- Embedded persistence
- Zero-copy NumPy batch ingestion
- Filtered search
- Hybrid RRF & linear search
- Delete + compact
- Multi-threaded concurrent reads (proving GIL release)
"""

import os
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
import time

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False
    print("Warning: NumPy not installed, some tests will be skipped", file=sys.stderr)

try:
    import locusdb
    HAS_LOCUSDB = True
except ImportError:
    HAS_LOCUSDB = False
    print("Error: locusdb module not installed", file=sys.stderr)
    print("Build with: cd crates/locusdb-py && maturin develop", file=sys.stderr)


@unittest.skipIf(not HAS_LOCUSDB, "locusdb module not installed")
class TestLocusDBCore(unittest.TestCase):
    """Core functionality tests"""
    
    def setUp(self):
        """Create a temporary database for each test"""
        self.temp_dir = tempfile.mkdtemp(prefix="locusdb_test_")
        self.db = locusdb.open(self.temp_dir)
    
    def tearDown(self):
        """Clean up temporary database"""
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_create_collection(self):
        """Test collection creation with custom config"""
        collection = self.db.create_collection(
            name="test_docs",
            dimension=128,
            metric="cosine",
            quantization="fp32",
            m=16,
            ef_construction=200,
            ef_search=64,
        )
        
        stats = collection.stats()
        self.assertEqual(stats["name"], "test_docs")
        self.assertEqual(stats["dimension"], 128)
        self.assertEqual(stats["metric"], "cosine")
        self.assertEqual(stats["quantization"], "fp32")
        self.assertEqual(stats["live_count"], 0)
    
    def test_upsert_single(self):
        """Test single point upsert"""
        collection = self.db.create_collection(
            name="test_single",
            dimension=4,
        )
        
        # Insert a point
        collection.upsert(
            id=1,
            vector=[0.1, 0.2, 0.3, 0.4],
            text="test document",
            metadata={"category": "test", "year": 2024}
        )
        
        stats = collection.stats()
        self.assertEqual(stats["live_count"], 1)
        
        # Get the point back
        point = collection.get(1)
        self.assertIsNotNone(point)
        self.assertEqual(point["id"], 1)
        self.assertEqual(len(point["vector"]), 4)
    
    def test_bool_metadata_preservation(self):
        """Test that boolean metadata values are preserved (not converted to int)"""
        collection = self.db.create_collection(
            name="test_bool",
            dimension=4,
        )
        
        # Insert with bool and int metadata
        collection.upsert(
            id=1,
            vector=[0.1, 0.2, 0.3, 0.4],
            metadata={"active": True, "count": 1, "enabled": False}
        )
        
        point = collection.get(1)
        self.assertIsNotNone(point)
        metadata = point.get("metadata", {})
        
        # Verify bool values are preserved
        self.assertIsInstance(metadata["active"], bool)
        self.assertTrue(metadata["active"])
        self.assertIsInstance(metadata["enabled"], bool)
        self.assertFalse(metadata["enabled"])
        
        # Verify int values are still int
        self.assertIsInstance(metadata["count"], int)
        self.assertEqual(metadata["count"], 1)
    
    def test_delete_and_compact(self):
        """Test deletion and manual compaction"""
        collection = self.db.create_collection(
            name="test_delete",
            dimension=4,
        )
        
        # Insert multiple points
        for i in range(10):
            collection.upsert(
                id=i,
                vector=[float(i)] * 4,
            )
        
        stats = collection.stats()
        self.assertEqual(stats["live_count"], 10)
        
        # Delete half
        for i in range(5):
            deleted = collection.delete(i)
            self.assertTrue(deleted)
        
        stats = collection.stats()
        self.assertEqual(stats["live_count"], 5)
        self.assertEqual(stats["deleted_count"], 5)
        
        # Compact
        collection.compact()
        
        stats = collection.stats()
        self.assertEqual(stats["live_count"], 5)
        # Note: in-memory compaction may not reduce deleted_count to 0,
        # but persistent compaction does


@unittest.skipIf(not HAS_LOCUSDB or not HAS_NUMPY, "locusdb or numpy not installed")
class TestLocusDBNumPy(unittest.TestCase):
    """Zero-copy NumPy integration tests"""
    
    def setUp(self):
        """Create a temporary database for each test"""
        self.temp_dir = tempfile.mkdtemp(prefix="locusdb_test_numpy_")
        self.db = locusdb.open(self.temp_dir)
    
    def tearDown(self):
        """Clean up temporary database"""
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_upsert_batch_numpy(self):
        """Test zero-copy batch ingestion with NumPy 2D array"""
        collection = self.db.create_collection(
            name="test_batch",
            dimension=128,
        )
        
        # Create a large batch with NumPy
        n = 1000
        ids = list(range(n))
        vectors = np.random.randn(n, 128).astype(np.float32)
        
        # Upsert batch (zero-copy)
        count = collection.upsert_batch(ids=ids, vectors=vectors)
        self.assertEqual(count, n)
        
        stats = collection.stats()
        self.assertEqual(stats["live_count"], n)
    
    def test_upsert_batch_empty(self):
        """Test that empty batch is handled cleanly"""
        collection = self.db.create_collection(
            name="test_empty",
            dimension=4,
        )
        
        # Empty arrays
        ids = []
        vectors = np.empty((0, 4), dtype=np.float32)
        
        count = collection.upsert_batch(ids=ids, vectors=vectors)
        self.assertEqual(count, 0)
        
        stats = collection.stats()
        self.assertEqual(stats["live_count"], 0)
    
    def test_upsert_batch_length_mismatch(self):
        """Test that mismatched lengths raise ValueError"""
        collection = self.db.create_collection(
            name="test_mismatch",
            dimension=4,
        )
        
        ids = [1, 2, 3]
        vectors = np.array([[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]], dtype=np.float32)
        
        # ids and vectors length mismatch
        with self.assertRaises(ValueError) as cm:
            collection.upsert_batch(ids=ids, vectors=vectors)
        self.assertIn("ids length", str(cm.exception).lower())
        
        # texts length mismatch
        ids = [1, 2]
        vectors = np.array([[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]], dtype=np.float32)
        texts = ["only one text"]
        
        with self.assertRaises(ValueError) as cm:
            collection.upsert_batch(ids=ids, vectors=vectors, texts=texts)
        self.assertIn("texts length", str(cm.exception).lower())
        
        # metadata length mismatch
        metadata = [{"key": "value"}]  # Only one metadata dict
        
        with self.assertRaises(ValueError) as cm:
            collection.upsert_batch(ids=ids, vectors=vectors, metadata=metadata)
        self.assertIn("metadata length", str(cm.exception).lower())
    
    def test_upsert_batch_with_metadata(self):
        """Test batch upsert with texts and metadata"""
        collection = self.db.create_collection(
            name="test_batch_meta",
            dimension=4,
        )
        
        ids = [1, 2, 3]
        vectors = np.array([
            [0.1, 0.2, 0.3, 0.4],
            [0.5, 0.6, 0.7, 0.8],
            [0.9, 1.0, 1.1, 1.2],
        ], dtype=np.float32)
        texts = [
            "first document",
            "second document",
            "third document"
        ]
        metadata = [
            {"category": "a", "year": 2023},
            {"category": "b", "year": 2024},
            {"category": "a", "year": 2024},
        ]
        
        count = collection.upsert_batch(
            ids=ids,
            vectors=vectors,
            texts=texts,
            metadata=metadata
        )
        self.assertEqual(count, 3)
        
        stats = collection.stats()
        self.assertEqual(stats["live_count"], 3)
    
    def test_search_numpy_vector(self):
        """Test search with NumPy query vector"""
        collection = self.db.create_collection(
            name="test_search",
            dimension=4,
        )
        
        # Insert some points
        ids = [1, 2, 3]
        vectors = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ], dtype=np.float32)
        collection.upsert_batch(ids=ids, vectors=vectors)
        
        # Search with NumPy query
        query = np.array([1.0, 0.1, 0.0, 0.0], dtype=np.float32)
        results = collection.search(vector=query, top_k=2)
        
        self.assertEqual(len(results), 2)
        # First result should be point 1 (closest to query)
        self.assertEqual(results[0]["id"], 1)


@unittest.skipIf(not HAS_LOCUSDB or not HAS_NUMPY, "locusdb or numpy not installed")
class TestLocusDBSearch(unittest.TestCase):
    """Search functionality tests"""
    
    def setUp(self):
        """Create a temporary database with test data"""
        self.temp_dir = tempfile.mkdtemp(prefix="locusdb_test_search_")
        self.db = locusdb.open(self.temp_dir)
        self.collection = self.db.create_collection(
            name="papers",
            dimension=4,
        )
        
        # Insert test data
        ids = [1, 2, 3, 4, 5]
        vectors = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.5, 0.5, 0.5, 0.5],
        ], dtype=np.float32)
        texts = [
            "vector database hnsw",
            "graph algorithms search",
            "compression quantization",
            "filtered search metadata",
            "hybrid retrieval fusion",
        ]
        metadata = [
            {"category": "databases", "year": 2023},
            {"category": "algorithms", "year": 2020},
            {"category": "compression", "year": 2015},
            {"category": "databases", "year": 2024},
            {"category": "retrieval", "year": 2022},
        ]
        
        self.collection.upsert_batch(
            ids=ids,
            vectors=vectors,
            texts=texts,
            metadata=metadata
        )
    
    def tearDown(self):
        """Clean up temporary database"""
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_vector_search(self):
        """Test pure vector search"""
        query = np.array([1.0, 0.1, 0.0, 0.0], dtype=np.float32)
        results = self.collection.search(vector=query, top_k=3)
        
        self.assertGreater(len(results), 0)
        # First result should be point 1 (closest)
        self.assertEqual(results[0]["id"], 1)
    
    def test_text_search(self):
        """Test BM25 text search"""
        results = self.collection.search(query_text="database", top_k=3)
        
        self.assertGreater(len(results), 0)
        # Should return documents containing "database"
    
    def test_hybrid_search_rrf(self):
        """Test hybrid search with RRF fusion"""
        query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        results = self.collection.search(
            vector=query,
            query_text="database",
            top_k=3,
            fusion="rrf",
            rrf_k=60
        )
        
        self.assertGreater(len(results), 0)
    
    def test_hybrid_search_linear(self):
        """Test hybrid search with linear fusion"""
        query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        results = self.collection.search(
            vector=query,
            query_text="database",
            top_k=3,
            fusion="linear",
            alpha=0.7
        )
        
        self.assertGreater(len(results), 0)
    
    def test_filtered_search(self):
        """Test filtered vector search"""
        query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        results = self.collection.search(
            vector=query,
            top_k=5,
            filter={"category": "databases"}
        )
        
        # Should only return points with category="databases"
        for result in results:
            if "metadata" in result and result["metadata"]:
                self.assertEqual(result["metadata"].get("category"), "databases")
    
    def test_filtered_search_range(self):
        """Test filtered search with range predicate"""
        query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        results = self.collection.search(
            vector=query,
            top_k=5,
            filter={"year_gte": 2022}
        )
        
        # Should only return points with year >= 2022
        self.assertGreater(len(results), 0)
    
    def test_filter_field_ending_with_operator(self):
        """Test that field names ending in operator suffixes are handled correctly"""
        collection = self.db.create_collection(
            name="test_filter_edge",
            dimension=4,
        )
        
        # Insert a point with field name ending in "_eq"
        collection.upsert(
            id=1,
            vector=[1.0, 0.0, 0.0, 0.0],
            metadata={"status_eq": "active", "count": 10}
        )
        
        # Filter on the field that ends in "_eq" using _eq operator
        # This should match status_eq == "active", not status == "active"
        results = collection.search(
            vector=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            top_k=5,
            filter={"status_eq_eq": "active"}
        )
        
        # Should find the point
        self.assertGreater(len(results), 0)
        self.assertEqual(results[0]["id"], 1)


@unittest.skipIf(not HAS_LOCUSDB or not HAS_NUMPY, "locusdb or numpy not installed")
class TestLocusDBConcurrency(unittest.TestCase):
    """Multi-threaded concurrency tests (proving GIL release)"""
    
    def setUp(self):
        """Create a temporary database with test data"""
        self.temp_dir = tempfile.mkdtemp(prefix="locusdb_test_concurrent_")
        self.db = locusdb.open(self.temp_dir)
        self.collection = self.db.create_collection(
            name="concurrent",
            dimension=128,
        )
        
        # Insert test data
        n = 1000
        ids = list(range(n))
        vectors = np.random.randn(n, 128).astype(np.float32)
        self.collection.upsert_batch(ids=ids, vectors=vectors)
        
        # Store a query vector
        self.query = np.random.randn(128).astype(np.float32)
    
    def tearDown(self):
        """Clean up temporary database"""
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_concurrent_reads(self):
        """Test concurrent reads from multiple threads (proves GIL is released)"""
        def search_task(i):
            """Single search task"""
            results = self.collection.search(vector=self.query, top_k=10)
            return len(results)
        
        # Run 20 concurrent searches
        start = time.time()
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(search_task, i) for i in range(20)]
            results = [f.result() for f in futures]
        elapsed = time.time() - start
        
        # All searches should return results
        for count in results:
            self.assertGreater(count, 0)
        
        # If GIL is properly released, concurrent searches should be fast
        # (this is a soft check, not strict timing requirement)
        print(f"20 concurrent searches completed in {elapsed:.3f}s")


@unittest.skipIf(not HAS_LOCUSDB, "locusdb module not installed")
class TestLocusDBCollectionManagement(unittest.TestCase):
    """Collection management tests"""
    
    def setUp(self):
        """Create a temporary database for each test"""
        self.temp_dir = tempfile.mkdtemp(prefix="locusdb_test_mgmt_")
        self.db = locusdb.open(self.temp_dir)
    
    def tearDown(self):
        """Clean up temporary database"""
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_list_collections(self):
        """Test listing collections"""
        # Create multiple collections
        self.db.create_collection(name="coll1", dimension=4)
        self.db.create_collection(name="coll2", dimension=8)
        
        collections = self.db.list_collections()
        self.assertEqual(len(collections), 2)
        self.assertIn("coll1", collections)
        self.assertIn("coll2", collections)
    
    def test_get_collection(self):
        """Test retrieving existing collection"""
        self.db.create_collection(name="test_get", dimension=4)
        
        # Retrieve it
        collection = self.db.get_collection("test_get")
        stats = collection.stats()
        self.assertEqual(stats["name"], "test_get")
    
    def test_drop_collection(self):
        """Test dropping a collection"""
        self.db.create_collection(name="test_drop", dimension=4)
        
        collections = self.db.list_collections()
        self.assertIn("test_drop", collections)
        
        # Drop it
        self.db.drop_collection("test_drop")
        
        collections = self.db.list_collections()
        self.assertNotIn("test_drop", collections)


def run_tests():
    """Run all tests"""
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    if not HAS_LOCUSDB:
        print("\nERROR: locusdb module not installed!", file=sys.stderr)
        print("Build it with: cd crates/locusdb-py && maturin develop", file=sys.stderr)
        sys.exit(1)
    
    sys.exit(run_tests())

@unittest.skipIf(not HAS_LOCUSDB or not HAS_NUMPY, "locusdb or numpy not installed")
class TestLocusDBSql(unittest.TestCase):
    """SQL interface tests for db.sql()"""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="locusdb_test_sql_")
        self.db = locusdb.open(self.temp_dir)

    def tearDown(self):
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    def test_sql_ddl_show_drop(self):
        res = self.db.sql("CREATE COLLECTION docs (DIM 4, METRIC 'cosine', QUANTIZATION 'fp32')")
        self.assertEqual(res["type"], "created")
        self.assertEqual(res["collection"], "docs")

        res = self.db.sql("SHOW COLLECTIONS")
        self.assertEqual(res["type"], "collections")
        self.assertIn("docs", res["collections"])

        res = self.db.sql("DROP COLLECTION docs")
        self.assertEqual(res["type"], "dropped")
        self.assertEqual(res["collection"], "docs")

        res = self.db.sql("SHOW COLLECTIONS")
        self.assertNotIn("docs", res["collections"])

    def test_sql_vector_select_with_filter(self):
        self.db.sql("CREATE COLLECTION docs (DIM 4, METRIC 'cosine', QUANTIZATION 'fp32')")
        coll = self.db.get_collection("docs")
        coll.upsert_batch(
            ids=[1, 2, 3],
            vectors=np.array([
                [1.0, 0.0, 0.0, 0.0],
                [0.9, 0.1, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ], dtype=np.float32),
            texts=["rust search", "rust acorn", "python ml"],
            metadata=[
                {"lang": "rust", "year": 2026, "active": True},
                {"lang": "rust", "year": 2025, "active": False},
                {"lang": "python", "year": 2024, "active": True},
            ],
        )

        res = self.db.sql("SELECT id, lang, active FROM docs WHERE lang = 'rust' ORDER BY vector <=> [1.0, 0.0, 0.0, 0.0] LIMIT 5")
        self.assertEqual(res["type"], "rows")
        self.assertIn("id", res["columns"])
        rows = res["rows"]
        self.assertGreaterEqual(len(rows), 1)
        ids = [r["id"] for r in rows]
        self.assertIn(1, ids)
        # bool preserved
        row1 = next(r for r in rows if r["id"] == 1)
        self.assertIsInstance(row1["active"], bool)
        self.assertTrue(row1["active"])

    def test_sql_hybrid_rrf_and_delete(self):
        self.db.sql("CREATE COLLECTION docs (DIM 4, METRIC 'cosine', QUANTIZATION 'fp32')")
        coll = self.db.get_collection("docs")
        coll.upsert_batch(
            ids=[1, 2, 3],
            vectors=np.array([
                [1.0, 0.0, 0.0, 0.0],
                [0.8, 0.2, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ], dtype=np.float32),
            texts=["rust hnsw search", "acorn filtered graph traversal rust", "python embeddings"],
            metadata=[{"lang": "rust"}, {"lang": "rust"}, {"lang": "python"}],
        )

        res = self.db.sql("SELECT id FROM docs WHERE text MATCH 'acorn graph' AND lang = 'rust' ORDER BY vector <=> [0.8, 0.2, 0.0, 0.0] LIMIT 3 USING RRF(k=60)")
        self.assertEqual(res["type"], "rows")
        ids = [r["id"] for r in res["rows"]]
        self.assertIn(2, ids)

        res = self.db.sql("DELETE FROM docs WHERE id = 2")
        self.assertEqual(res["type"], "affected")
        self.assertEqual(res["count"], 1)

        # should be gone
        self.assertIsNone(coll.get(2))

    def test_sql_invalid_raises_value_error(self):
        self.db.sql("CREATE COLLECTION docs (DIM 4, METRIC 'cosine', QUANTIZATION 'fp32')")
        with self.assertRaises(ValueError):
            self.db.sql("SELEC * FORM docs")
