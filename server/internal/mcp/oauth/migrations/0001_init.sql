-- OAuth 2.1 clients, authorization requests, grants, tokens and transfer tickets of singlomers-mcp
-- (designs/agent-mcp.org, Architecture, Schema and messages). Times are Unix seconds. A hash is HMAC-SHA256.
-- user_id is users.id of singlomers-web: the sidecar keeps no other identity.
CREATE TABLE oauth_clients (
    client_id     TEXT PRIMARY KEY,
    kind          TEXT NOT NULL CHECK (kind IN ('dcr', 'cimd')),
    name          TEXT NOT NULL,
    redirect_uris TEXT NOT NULL,
    secret_hash   BLOB,
    created_at    INTEGER NOT NULL,
    fetched_at    INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE grants (
    id           TEXT PRIMARY KEY,
    client_id    TEXT NOT NULL REFERENCES oauth_clients (client_id) ON DELETE CASCADE,
    scope        TEXT NOT NULL,
    user_id      INTEGER NOT NULL,
    user_label   TEXT NOT NULL,
    created_at   INTEGER NOT NULL,
    last_used_at INTEGER NOT NULL,
    revoked_at   INTEGER
);

CREATE INDEX grants_user ON grants (user_id);

-- A row exists only for a browser that singlomers-web knows.
CREATE TABLE oauth_requests (
    id             TEXT PRIMARY KEY,
    client_id      TEXT NOT NULL REFERENCES oauth_clients (client_id) ON DELETE CASCADE,
    redirect_uri   TEXT NOT NULL,
    client_state   TEXT NOT NULL,
    code_challenge TEXT NOT NULL,
    scope          TEXT NOT NULL,
    resource       TEXT NOT NULL,
    browser_hash   BLOB NOT NULL,
    user_id        INTEGER NOT NULL,
    code_hash      BLOB UNIQUE,
    grant_id       TEXT REFERENCES grants (id) ON DELETE CASCADE,
    code_used_at   INTEGER,
    expires_at     INTEGER NOT NULL
);

CREATE TABLE grant_tokens (
    token_hash BLOB PRIMARY KEY,
    grant_id   TEXT NOT NULL REFERENCES grants (id) ON DELETE CASCADE,
    kind       TEXT NOT NULL CHECK (kind IN ('access', 'refresh')),
    expires_at INTEGER NOT NULL,
    used_at    INTEGER
);

CREATE INDEX grant_tokens_grant ON grant_tokens (grant_id);

CREATE TABLE transfer_tickets (
    ticket_hash   BLOB PRIMARY KEY,
    id            TEXT NOT NULL UNIQUE,
    user_id       INTEGER NOT NULL,
    direction     TEXT NOT NULL CHECK (direction IN ('up', 'down')),
    target_kind   TEXT NOT NULL,
    format        TEXT NOT NULL,
    upstream_path TEXT NOT NULL,
    params_json   TEXT NOT NULL,
    max_bytes     INTEGER NOT NULL,
    consumed_at   INTEGER,
    result_id     TEXT,
    created_at    INTEGER NOT NULL,
    expires_at    INTEGER NOT NULL
);
