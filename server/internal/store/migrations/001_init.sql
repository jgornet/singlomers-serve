-- Unified PostgreSQL 17 schema for singlomers-web (11 domain tables + OAuth 2.1 + cpu_jobs + artifact_readers).
CREATE TABLE IF NOT EXISTS users (
  id BIGSERIAL PRIMARY KEY,
  provider TEXT NOT NULL,
  subject TEXT NOT NULL,
  login TEXT NOT NULL,
  email TEXT,
  name TEXT NOT NULL,
  avatar_url TEXT,
  is_admin BOOLEAN NOT NULL DEFAULT FALSE,
  revoked BOOLEAN NOT NULL DEFAULT FALSE,
  revoked_reason TEXT,
  revoked_at TIMESTAMPTZ,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  last_seen_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  UNIQUE (provider, subject)
);
CREATE INDEX IF NOT EXISTS users_by_email ON users (email);

CREATE TABLE IF NOT EXISTS sessions (
  id TEXT PRIMARY KEY,
  user_id BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  expires_at TIMESTAMPTZ NOT NULL,
  last_seen_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS sessions_by_user ON sessions (user_id);

CREATE TABLE IF NOT EXISTS audit_events (
  id BIGSERIAL PRIMARY KEY,
  user_id BIGINT REFERENCES users(id) ON DELETE SET NULL,
  action TEXT NOT NULL,
  target TEXT NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS audit_events_by_user ON audit_events (user_id, id DESC);

CREATE TABLE IF NOT EXISTS samples (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  source TEXT NOT NULL,
  conversion TEXT,
  bytes BIGINT NOT NULL,
  cells INT NOT NULL,
  genes INT NOT NULL,
  summary JSONB NOT NULL,
  preview JSONB,
  artifact_generation TEXT NOT NULL DEFAULT '',
  storage_bytes BIGINT NOT NULL DEFAULT 0,
  parent_sample_id TEXT REFERENCES samples(id) ON DELETE SET NULL,
  preprocessing JSONB,
  created_by_user_id BIGINT REFERENCES users(id) ON DELETE SET NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS datasets (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  s3_uri TEXT NOT NULL,
  nfs_path TEXT NOT NULL,
  has_manifest BOOLEAN NOT NULL DEFAULT FALSE,
  has_weights BOOLEAN NOT NULL DEFAULT FALSE,
  state TEXT NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS classifiers (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  source TEXT NOT NULL,
  job_id BIGINT,
  base_model TEXT,
  hidden_size INT NOT NULL,
  classes JSONB NOT NULL,
  s3_uri TEXT NOT NULL,
  sha256 TEXT NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS training_jobs (
  id BIGSERIAL PRIMARY KEY,
  name TEXT NOT NULL,
  recipe TEXT NOT NULL,
  base_model TEXT NOT NULL,
  base_image TEXT NOT NULL,
  dataset_id TEXT REFERENCES datasets(id) ON DELETE SET NULL,
  sample_ids JSONB NOT NULL,
  hyperparams JSONB NOT NULL,
  state TEXT NOT NULL,
  scavenger_name TEXT,
  s3_prefix TEXT NOT NULL,
  model_uri TEXT,
  model_sha256 TEXT,
  deployed_model TEXT,
  preemptions INT NOT NULL DEFAULT 0,
  recoveries INT NOT NULL DEFAULT 0,
  inputs_prepared_at TIMESTAMPTZ,
  progress JSONB,
  metrics JSONB,
  error TEXT,
  created_by_user_id BIGINT REFERENCES users(id) ON DELETE SET NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  started_at TIMESTAMPTZ,
  finished_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS batches (
  id BIGSERIAL PRIMARY KEY,
  name TEXT NOT NULL,
  model TEXT NOT NULL,
  task TEXT NOT NULL,
  classifier_id TEXT REFERENCES classifiers(id) ON DELETE SET NULL,
  arguments JSONB NOT NULL,
  input_policy JSONB NOT NULL,
  state TEXT NOT NULL,
  total_runs INT NOT NULL,
  turn BIGINT NOT NULL,
  derive_attempts INT NOT NULL DEFAULT 0,
  cancel_requested BOOLEAN NOT NULL DEFAULT FALSE,
  artifact_generation TEXT NOT NULL DEFAULT '',
  storage_bytes BIGINT NOT NULL DEFAULT 0,
  error TEXT,
  derive_seconds DOUBLE PRECISION,
  created_by_user_id BIGINT REFERENCES users(id) ON DELETE SET NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  finished_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS runs (
  id BIGSERIAL PRIMARY KEY,
  sample_id TEXT NOT NULL REFERENCES samples(id) ON DELETE CASCADE,
  batch_id BIGINT REFERENCES batches(id) ON DELETE CASCADE,
  batch_order INT,
  turn BIGINT,
  model TEXT NOT NULL,
  task TEXT NOT NULL,
  arguments JSONB NOT NULL,
  input JSONB NOT NULL,
  form JSONB,
  state TEXT NOT NULL,
  attempts INT NOT NULL DEFAULT 0,
  derive_attempts INT NOT NULL DEFAULT 0,
  dispatch_epoch BIGINT NOT NULL DEFAULT 0,
  lease_until TIMESTAMPTZ,
  cancel_requested BOOLEAN NOT NULL DEFAULT FALSE,
  artifact_generation TEXT NOT NULL DEFAULT '',
  storage_bytes BIGINT NOT NULL DEFAULT 0,
  status INT,
  error TEXT,
  cells INT,
  request_bytes BIGINT,
  output_bytes BIGINT,
  object_prefix TEXT,
  output_key TEXT,
  classifier_id TEXT REFERENCES classifiers(id) ON DELETE SET NULL,
  sanity_report JSONB,
  created_by_user_id BIGINT REFERENCES users(id) ON DELETE SET NULL,
  wait_seconds DOUBLE PRECISION NOT NULL DEFAULT 0,
  request_seconds DOUBLE PRECISION,
  derive_seconds DOUBLE PRECISION,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  finished_at TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS runs_by_model ON runs (model, state, id);
CREATE INDEX IF NOT EXISTS runs_by_batch ON runs (batch_id, batch_order);

CREATE TABLE IF NOT EXISTS queue_users (
  user_key BIGINT NOT NULL,
  model TEXT NOT NULL,
  turn BIGINT NOT NULL,
  PRIMARY KEY (user_key, model)
);

CREATE TABLE IF NOT EXISTS counters (
  name TEXT PRIMARY KEY,
  value BIGINT NOT NULL
);
INSERT INTO counters (name, value) VALUES ('turn', 0) ON CONFLICT (name) DO NOTHING;

-- OAuth 2.1 and transfer tables (migrated from oauth.db).
CREATE TABLE IF NOT EXISTS oauth_clients (
  client_id TEXT PRIMARY KEY,
  kind TEXT NOT NULL CHECK (kind IN ('dcr', 'cimd')),
  name TEXT NOT NULL,
  redirect_uris TEXT NOT NULL,
  secret_hash BYTEA,
  created_at BIGINT NOT NULL,
  fetched_at BIGINT NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS grants (
  id TEXT PRIMARY KEY,
  client_id TEXT NOT NULL REFERENCES oauth_clients(client_id) ON DELETE CASCADE,
  scope TEXT NOT NULL,
  user_id BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  user_label TEXT NOT NULL,
  created_at BIGINT NOT NULL,
  last_used_at BIGINT NOT NULL,
  revoked_at BIGINT
);
CREATE INDEX IF NOT EXISTS grants_user ON grants (user_id);

CREATE TABLE IF NOT EXISTS oauth_requests (
  id TEXT PRIMARY KEY,
  client_id TEXT NOT NULL REFERENCES oauth_clients(client_id) ON DELETE CASCADE,
  redirect_uri TEXT NOT NULL,
  client_state TEXT NOT NULL,
  code_challenge TEXT NOT NULL,
  scope TEXT NOT NULL,
  resource TEXT NOT NULL,
  browser_hash BYTEA NOT NULL,
  user_id BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  code_hash BYTEA UNIQUE,
  grant_id TEXT REFERENCES grants(id) ON DELETE CASCADE,
  code_used_at BIGINT,
  expires_at BIGINT NOT NULL
);

CREATE TABLE IF NOT EXISTS grant_tokens (
  token_hash BYTEA PRIMARY KEY,
  grant_id TEXT NOT NULL REFERENCES grants(id) ON DELETE CASCADE,
  kind TEXT NOT NULL CHECK (kind IN ('access', 'refresh')),
  expires_at BIGINT NOT NULL,
  used_at BIGINT
);
CREATE INDEX IF NOT EXISTS grant_tokens_grant ON grant_tokens (grant_id);

CREATE TABLE IF NOT EXISTS transfer_tickets (
  ticket_hash BYTEA PRIMARY KEY,
  id TEXT NOT NULL UNIQUE,
  user_id BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  direction TEXT NOT NULL CHECK (direction IN ('up', 'down')),
  target_kind TEXT NOT NULL,
  format TEXT NOT NULL,
  upstream_path TEXT NOT NULL,
  params_json TEXT NOT NULL,
  max_bytes BIGINT NOT NULL,
  consumed_at BIGINT,
  result_id TEXT,
  job_id UUID,
  created_at BIGINT NOT NULL,
  expires_at BIGINT NOT NULL
);

-- Ephemeral Kubernetes Job coordination and reader leases.
CREATE TABLE IF NOT EXISTS cpu_jobs (
  id UUID PRIMARY KEY,
  kind TEXT NOT NULL,
  lane TEXT NOT NULL CHECK (lane IN ('interactive', 'run', 'bulk')),
  ref_type TEXT NOT NULL,
  ref_id TEXT NOT NULL,
  dedupe_key TEXT,
  state TEXT NOT NULL CHECK (state IN ('queued', 'launching', 'running', 'done', 'failed', 'cancelled')),
  cancel_requested BOOLEAN NOT NULL DEFAULT FALSE,
  k8s_job_name TEXT,
  sign_token_hash TEXT,
  attempt INT NOT NULL DEFAULT 0,
  stockout_requeues INT NOT NULL DEFAULT 0,
  spec JSONB NOT NULL,
  result JSONB,
  http_code INT CHECK (http_code IS NULL OR http_code IN (200, 400, 413, 422, 507)),
  error TEXT,
  peak_rss_bytes BIGINT,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  launched_at TIMESTAMPTZ,
  container_started_at TIMESTAMPTZ,
  finished_at TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS cpu_jobs_by_state_lane ON cpu_jobs (state, lane, created_at);
CREATE INDEX IF NOT EXISTS cpu_jobs_by_ref ON cpu_jobs (ref_type, ref_id) WHERE state IN ('queued', 'launching', 'running');
CREATE UNIQUE INDEX IF NOT EXISTS cpu_jobs_active_ref
  ON cpu_jobs (kind, ref_type, ref_id)
  WHERE state IN ('queued', 'launching', 'running') AND dedupe_key IS NULL;
CREATE UNIQUE INDEX IF NOT EXISTS cpu_jobs_active_dedupe
  ON cpu_jobs (kind, dedupe_key)
  WHERE state IN ('queued', 'launching', 'running') AND dedupe_key IS NOT NULL;

CREATE TABLE IF NOT EXISTS annotated_exports (
  dedupe_key TEXT PRIMARY KEY,
  ref_type TEXT NOT NULL,
  ref_id TEXT NOT NULL,
  artifact_generation TEXT NOT NULL,
  object_key TEXT NOT NULL,
  storage_bytes BIGINT NOT NULL DEFAULT 0,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS artifact_readers (
  id UUID PRIMARY KEY,
  ref_type TEXT NOT NULL,
  ref_id TEXT NOT NULL,
  artifact_generation TEXT NOT NULL DEFAULT '',
  expires_at TIMESTAMPTZ NOT NULL
);
CREATE INDEX IF NOT EXISTS artifact_readers_by_ref ON artifact_readers (ref_type, ref_id, expires_at);
