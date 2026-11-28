-- ============================================================================
-- HNSW bulk (in-memory) build tests
-- ============================================================================
-- Covers the CREATE INDEX / REINDEX path that builds the graph in memory and
-- writes each page once:
--   1. empty table, then inserts into the empty index
--   2. a table larger than maintenance_work_mem (build spills to on-disk inserts)
--   3. inserts after a bulk build
--   4. REINDEX
-- Concurrent inserts after a build are driven by the CI workflow (parallel psql
-- sessions) and checked with hnsw_bulk_self_recall('hb_conc', ...).
--
-- Run with: psql -v ON_ERROR_STOP=1 -f hnsw_bulk_build_tests.sql

\set ON_ERROR_STOP on
CREATE EXTENSION IF NOT EXISTS ruvector;
DROP TABLE IF EXISTS hb_empty, hb_big, hb_after, hb_par, hb_conc CASCADE;

-- Deterministic test vector for row i (dims d).
CREATE OR REPLACE FUNCTION hnsw_bulk_vec(i int, d int) RETURNS ruvector LANGUAGE sql IMMUTABLE AS $$
  SELECT ('[' || string_agg(((hashint4(i * (d + 3) + k) & 1023)::float4 / 1024)::text, ',') || ']')::ruvector
  FROM generate_series(1, d) k
$$;

-- Fraction of sampled rows whose own vector returns that row first via the index.
CREATE OR REPLACE FUNCTION hnsw_bulk_self_recall(tbl text, every int) RETURNS float8 LANGUAGE plpgsql AS $$
DECLARE r record; top int; hits int := 0; total int := 0;
BEGIN
  SET LOCAL enable_seqscan = off;
  FOR r IN EXECUTE format('SELECT id, v::text AS t FROM %I WHERE id %% %s = 0', tbl, every) LOOP
    EXECUTE format('SELECT id FROM %I ORDER BY v <-> %L::ruvector LIMIT 1', tbl, r.t) INTO top;
    total := total + 1;
    IF top = r.id THEN hits := hits + 1; END IF;
  END LOOP;
  RETURN hits::float8 / greatest(total, 1);
END $$;

-- One node per page plus the meta page.
CREATE OR REPLACE FUNCTION hnsw_bulk_pages_ok(idx text, tbl text) RETURNS bool LANGUAGE plpgsql AS $$
DECLARE pages bigint; rows bigint;
BEGIN
  pages := pg_relation_size(idx::regclass) / current_setting('block_size')::int;
  EXECUTE format('SELECT count(*) FROM %I', tbl) INTO rows;
  RETURN pages = rows + 1;
END $$;

\echo '=== 1. empty table ==='
CREATE TABLE hb_empty (id int PRIMARY KEY, v ruvector(4));
CREATE INDEX hb_empty_idx ON hb_empty USING hnsw (v ruvector_l2_ops);
SET enable_seqscan = off;
DO $$ BEGIN
  IF (SELECT count(*) FROM (SELECT id FROM hb_empty ORDER BY v <-> '[1,1,1,1]'::ruvector LIMIT 5) s) <> 0 THEN
    RAISE EXCEPTION 'empty index returned rows';
  END IF;
END $$;
INSERT INTO hb_empty VALUES (1, '[1,0,0,0]'), (2, '[0,1,0,0]'), (3, '[0,0,1,0]');
DO $$ BEGIN
  IF (SELECT id FROM hb_empty ORDER BY v <-> '[0,0.9,0,0]'::ruvector LIMIT 1) <> 2 THEN
    RAISE EXCEPTION 'insert into an empty bulk-built index is not searchable';
  END IF;
END $$;
RESET enable_seqscan;

\echo '=== 2. larger than maintenance_work_mem (expect a NOTICE about maintenance_work_mem) ==='
CREATE TABLE hb_big (id int PRIMARY KEY, v ruvector(32));
INSERT INTO hb_big SELECT i, hnsw_bulk_vec(i, 32) FROM generate_series(1, 4000) i;
SET maintenance_work_mem = '1MB';
CREATE INDEX hb_big_idx ON hb_big USING hnsw (v ruvector_l2_ops);
RESET maintenance_work_mem;
DO $$ BEGIN
  IF NOT hnsw_bulk_pages_ok('hb_big_idx', 'hb_big') THEN RAISE EXCEPTION 'spilled build: page count mismatch'; END IF;
  IF hnsw_bulk_self_recall('hb_big', 20) < 0.95 THEN RAISE EXCEPTION 'spilled build: self recall too low'; END IF;
END $$;

\echo '=== 3. inserts after a bulk build ==='
CREATE TABLE hb_after (id int PRIMARY KEY, v ruvector(32));
INSERT INTO hb_after SELECT i, hnsw_bulk_vec(i, 32) FROM generate_series(1, 3000) i;
CREATE INDEX hb_after_idx ON hb_after USING hnsw (v ruvector_l2_ops);
INSERT INTO hb_after SELECT i, hnsw_bulk_vec(i, 32) FROM generate_series(3001, 3500) i;
DO $$ BEGIN
  IF NOT hnsw_bulk_pages_ok('hb_after_idx', 'hb_after') THEN RAISE EXCEPTION 'insert after build: page count mismatch'; END IF;
  IF hnsw_bulk_self_recall('hb_after', 10) < 0.95 THEN RAISE EXCEPTION 'insert after build: self recall too low'; END IF;
END $$;

\echo '=== 4. REINDEX ==='
REINDEX INDEX hb_after_idx;
REINDEX INDEX hb_big_idx;
DO $$ BEGIN
  IF NOT hnsw_bulk_pages_ok('hb_after_idx', 'hb_after') THEN RAISE EXCEPTION 'reindex: page count mismatch'; END IF;
  IF hnsw_bulk_self_recall('hb_after', 10) < 0.95 THEN RAISE EXCEPTION 'reindex: self recall too low'; END IF;
  IF hnsw_bulk_self_recall('hb_big', 20) < 0.95 THEN RAISE EXCEPTION 'reindex after spill: self recall too low'; END IF;
END $$;

\echo '=== 5. multi-threaded build (parallel_workers forces threads > 1 on a small table) ==='
DROP TABLE IF EXISTS hb_par;
CREATE TABLE hb_par (id int PRIMARY KEY, v ruvector(32)) WITH (parallel_workers = 2);
INSERT INTO hb_par SELECT i, hnsw_bulk_vec(i, 32) FROM generate_series(1, 6000) i;
SET maintenance_work_mem = '256MB';
SET max_parallel_maintenance_workers = 2;
CREATE INDEX hb_par_idx ON hb_par USING hnsw (v ruvector_l2_ops);
RESET maintenance_work_mem;
RESET max_parallel_maintenance_workers;
DO $$ BEGIN
  IF NOT hnsw_bulk_pages_ok('hb_par_idx', 'hb_par') THEN RAISE EXCEPTION 'parallel build: page count mismatch'; END IF;
  IF hnsw_bulk_self_recall('hb_par', 10) < 0.95 THEN RAISE EXCEPTION 'parallel build: self recall too low'; END IF;
END $$;

\echo '=== 6. table for the concurrent-insert check ==='
DROP TABLE IF EXISTS hb_conc;
CREATE TABLE hb_conc (id int PRIMARY KEY, v ruvector(32));
INSERT INTO hb_conc SELECT i, hnsw_bulk_vec(i, 32) FROM generate_series(1, 2000) i;
CREATE INDEX hb_conc_idx ON hb_conc USING hnsw (v ruvector_l2_ops);

\echo 'hnsw bulk build tests: OK'
