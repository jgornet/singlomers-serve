package store

import (
	"context"
	"crypto/sha256"
	"embed"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"sort"
	"strings"
	"time"

	"github.com/google/uuid"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
)

//go:embed migrations/*.sql
var migrationFS embed.FS

const migrateLockKey int64 = 0x53494e474d494752 // "SINGMIGR"

var (
	ErrNotFound    = errors.New("not found")
	ErrConflict    = errors.New("conflict")
	ErrUserRevoked = errors.New("user account is revoked")
	ErrInvalidAuth = errors.New("invalid or inactive job signer token")
	ErrInvalid     = errors.New("invalid request")
	ErrStorageFull = errors.New("the storage budget is reached")
)

type Store struct {
	pool         *pgxpool.Pool
	revokedUsers map[string]struct{}
	buckets      Buckets
}

func New(pool *pgxpool.Pool, revokedCSV string) *Store {
	rev := make(map[string]struct{})
	for _, raw := range strings.Split(revokedCSV, ",") {
		if s := strings.ToLower(strings.TrimSpace(raw)); s != "" {
			rev[s] = struct{}{}
		}
	}
	return &Store{pool: pool, revokedUsers: rev}
}

func (s *Store) Pool() *pgxpool.Pool { return s.pool }

func (s *Store) Ping(ctx context.Context) error {
	var one int
	return s.pool.QueryRow(ctx, `SELECT 1`).Scan(&one)
}

func (s *Store) Migrate(ctx context.Context) error {
	conn, err := s.pool.Acquire(ctx)
	if err != nil {
		return err
	}
	defer conn.Release()

	if _, err := conn.Exec(ctx, `SELECT pg_advisory_lock($1)`, migrateLockKey); err != nil {
		return fmt.Errorf("acquire migration lock: %w", err)
	}
	defer func() {
		uCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_, _ = conn.Exec(uCtx, `SELECT pg_advisory_unlock($1)`, migrateLockKey)
	}()

	if _, err := conn.Exec(ctx, `
		CREATE TABLE IF NOT EXISTS schema_migrations (
			name TEXT PRIMARY KEY,
			applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
		)`); err != nil {
		return err
	}

	entries, err := fs.ReadDir(migrationFS, "migrations")
	if err != nil {
		return err
	}
	sort.Slice(entries, func(i, j int) bool { return entries[i].Name() < entries[j].Name() })
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".sql") {
			continue
		}
		var exists bool
		if err := conn.QueryRow(ctx, `SELECT EXISTS(SELECT 1 FROM schema_migrations WHERE name=$1)`, entry.Name()).Scan(&exists); err != nil {
			return err
		}
		if exists {
			continue
		}
		raw, err := migrationFS.ReadFile("migrations/" + entry.Name())
		if err != nil {
			return err
		}
		tx, err := conn.Begin(ctx)
		if err != nil {
			return err
		}
		if _, err := tx.Exec(ctx, string(raw)); err != nil {
			_ = tx.Rollback(ctx)
			return fmt.Errorf("apply migration %s: %w", entry.Name(), err)
		}
		if _, err := tx.Exec(ctx, `INSERT INTO schema_migrations (name) VALUES ($1)`, entry.Name()); err != nil {
			_ = tx.Rollback(ctx)
			return err
		}
		if err := tx.Commit(ctx); err != nil {
			return err
		}
	}
	return nil
}

type User struct {
	ID            int64
	Provider      string
	Subject       string
	Login         string
	Email         string
	Name          string
	AvatarURL     string
	IsAdmin       bool
	Revoked       bool
	RevokedReason string
	CreatedAt     time.Time
	LastSeenAt    time.Time
}

type Sample struct {
	ID                 string
	Name               string
	Source             string
	Conversion         string
	Bytes              int64
	Cells              int
	Genes              int
	Summary            json.RawMessage
	Preview            json.RawMessage
	ArtifactGeneration string
	StorageBytes       int64
	ParentSampleID     *string
	Preprocessing      json.RawMessage
	CreatedByUserID    *int64
	CreatedAt          time.Time
	RunCount           int
}

type Run struct {
	ID                 int64
	SampleID           string
	BatchID            *int64
	BatchOrder         *int
	Turn               *int64
	Model              string
	Task               string
	Arguments          map[string]any
	Input              map[string]any
	Form               json.RawMessage
	State              string
	Attempts           int
	DeriveAttempts     int
	DispatchEpoch      int64
	LeaseUntil         *time.Time
	CancelRequested    bool
	ArtifactGeneration string
	StorageBytes       int64
	Status             *int
	Error              string
	Cells              *int
	RequestBytes       *int64
	OutputBytes        *int64
	ObjectPrefix       string
	OutputKey          string
	ClassifierID       *string
	SanityReport       json.RawMessage
	CreatedByUserID    *int64
	WaitSeconds        float64
	RequestSeconds     *float64
	DeriveSeconds      *float64
	CreatedAt          time.Time
	FinishedAt         *time.Time
}

func (r Run) InputString(key string) string {
	if r.Input == nil {
		return ""
	}
	v, ok := r.Input[key]
	if !ok || v == nil {
		return ""
	}
	s, ok := v.(string)
	if !ok {
		return fmt.Sprint(v)
	}
	return s
}

type Batch struct {
	ID                 int64
	Name               string
	Model              string
	Task               string
	ClassifierID       *string
	Arguments          json.RawMessage
	InputPolicy        json.RawMessage
	State              string
	TotalRuns          int
	Turn               int64
	DeriveAttempts     int
	CancelRequested    bool
	ArtifactGeneration string
	StorageBytes       int64
	Error              string
	DeriveSeconds      *float64
	CreatedByUserID    *int64
	CreatedAt          time.Time
	FinishedAt         *time.Time
}

type TrainingJob struct {
	ID               int64
	Name             string
	Recipe           string
	BaseModel        string
	BaseImage        string
	DatasetID        *string
	SampleIDs        []string
	Hyperparams      json.RawMessage
	State            string
	ScavengerName    string
	S3Prefix         string
	ModelURI         string
	ModelSHA256      string
	DeployedModel    string
	Preemptions      int
	Recoveries       int
	InputsPreparedAt *time.Time
	Progress         json.RawMessage
	Metrics          json.RawMessage
	Error            string
	CreatedByUserID  *int64
	CreatedAt        time.Time
	StartedAt        *time.Time
	FinishedAt       *time.Time
}

type CPUJob struct {
	ID                 uuid.UUID
	Kind               string
	Lane               string
	RefType            string
	RefID              string
	DedupeKey          *string
	State              string
	CancelRequested    bool
	K8sJobName         string
	SignTokenHash      string
	Attempt            int
	StockoutRequeues   int
	Spec               json.RawMessage
	Result             json.RawMessage
	HTTPCode           *int
	Error              string
	PeakRSSBytes       *int64
	CreatedAt          time.Time
	LaunchedAt         *time.Time
	ContainerStartedAt *time.Time
	FinishedAt         *time.Time
}

type AllowedRead struct {
	Bucket string `json:"bucket"`
	Key    string `json:"key"`
	Prefix bool   `json:"prefix,omitempty"`
}

type JobSpecEnvelope struct {
	AllowedReads      []AllowedRead `json:"allowed_reads,omitempty"`
	PinnedGenerations []string      `json:"pinned_generations,omitempty"`
}

func (j CPUJob) AllowsReadKey(bucket, key string) bool {
	var env JobSpecEnvelope
	if err := json.Unmarshal(j.Spec, &env); err != nil {
		return false
	}
	for _, r := range env.AllowedReads {
		if r.Bucket != bucket {
			continue
		}
		if r.Prefix && strings.HasPrefix(key, r.Key) {
			return true
		}
		if !r.Prefix && key == r.Key {
			return true
		}
	}
	// Always allow reading own attempt spec/outputs.
	jobPrefix := fmt.Sprintf("cpu-jobs/%s/a%d/", j.ID.String(), j.Attempt)
	genPrefix := fmt.Sprintf("gen/j%s-a%d/", j.ID.String(), j.Attempt)
	return strings.HasPrefix(key, jobPrefix) || strings.HasPrefix(key, genPrefix)
}

func (j CPUJob) PinnedInputGenerations() []string {
	var env JobSpecEnvelope
	if err := json.Unmarshal(j.Spec, &env); err != nil {
		return nil
	}
	return env.PinnedGenerations
}

type PromotionSpec struct {
	Bucket     string `json:"bucket"`
	StagingKey string `json:"staging_key"`
	TargetKey  string `json:"target_key"`
	SHA256     string `json:"sha256,omitempty"`
	Bytes      int64  `json:"bytes"`
}

type JobResultFile struct {
	JobID        string          `json:"job_id"`
	Attempt      int             `json:"attempt"`
	Status       string          `json:"status"`
	HTTPCode     int             `json:"http_code"`
	Retryable    bool            `json:"retryable"`
	Result       json.RawMessage `json:"result"`
	Promotions   []PromotionSpec `json:"promotions,omitempty"`
	Error        string          `json:"error"`
	PeakRSSBytes int64           `json:"peak_rss_bytes"`
}

func (r JobResultFile) TargetState() string {
	if r.Status == "ok" {
		return "done"
	}
	return "failed"
}

func truncate500(s string) string {
	if len(s) <= 500 {
		return s
	}
	return s[:500]
}

func HashJobToken(token string) string {
	sum := sha256.Sum256([]byte(token))
	return hex.EncodeToString(sum[:])
}

func (s *Store) isEnvRevoked(u User) bool {
	if len(s.revokedUsers) == 0 {
		return false
	}
	candidates := []string{
		strings.ToLower(u.Email),
		strings.ToLower(u.Login),
		strings.ToLower(u.Provider + ":" + u.Login),
		strings.ToLower(u.Provider + ":" + u.Subject),
	}
	for _, c := range candidates {
		if c != "" {
			if _, ok := s.revokedUsers[c]; ok {
				return true
			}
		}
	}
	return false
}

func (s *Store) ResolveActiveUser(ctx context.Context, userID int64, sessionID string) (User, error) {
	var u User
	var email, avatar, reason *string
	err := s.pool.QueryRow(ctx, `
		SELECT id, provider, subject, login, email, name, avatar_url, is_admin, revoked, revoked_reason, created_at, last_seen_at
		FROM users WHERE id = $1`, userID).Scan(
		&u.ID, &u.Provider, &u.Subject, &u.Login, &email, &u.Name, &avatar,
		&u.IsAdmin, &u.Revoked, &reason, &u.CreatedAt, &u.LastSeenAt,
	)
	if errors.Is(err, pgx.ErrNoRows) {
		return User{}, ErrNotFound
	}
	if err != nil {
		return User{}, err
	}
	if email != nil {
		u.Email = *email
	}
	if avatar != nil {
		u.AvatarURL = *avatar
	}
	if reason != nil {
		u.RevokedReason = *reason
	}
	if u.Revoked || s.isEnvRevoked(u) {
		return User{}, ErrUserRevoked
	}
	s.touchLastSeenMinute(ctx, u.ID, sessionID, u.LastSeenAt)
	return u, nil
}

func (s *Store) touchLastSeenMinute(ctx context.Context, userID int64, sessionID string, prev time.Time) {
	now := time.Now().UTC()
	if prev.UTC().Truncate(time.Minute).Equal(now.Truncate(time.Minute)) {
		return
	}
	_, _ = s.pool.Exec(ctx, `UPDATE users SET last_seen_at = $1 WHERE id = $2 AND date_trunc('minute', last_seen_at) <> date_trunc('minute', $1::timestamptz)`, now, userID)
	if sessionID != "" {
		_, _ = s.pool.Exec(ctx, `UPDATE sessions SET last_seen_at = $1 WHERE id = $2 AND date_trunc('minute', last_seen_at) <> date_trunc('minute', $1::timestamptz)`, now, sessionID)
	}
}

// RevokeUserTx marks a user revoked and invalidates all browser sessions, OAuth grants,
// tokens, and unconsumed transfer tickets in 1 transaction.
func (s *Store) RevokeUserTx(ctx context.Context, userID int64, reason string) error {
	tx, err := s.pool.Begin(ctx)
	if err != nil {
		return err
	}
	defer tx.Rollback(ctx)
	now := time.Now().UTC()
	nowUnix := now.Unix()
	tag, err := tx.Exec(ctx, `UPDATE users SET revoked = TRUE, revoked_reason = $1, revoked_at = $2 WHERE id = $3`, reason, now, userID)
	if err != nil {
		return err
	}
	if tag.RowsAffected() == 0 {
		return ErrNotFound
	}
	if _, err := tx.Exec(ctx, `DELETE FROM sessions WHERE user_id = $1`, userID); err != nil {
		return err
	}
	if _, err := tx.Exec(ctx, `UPDATE grants SET revoked_at = COALESCE(revoked_at, $1) WHERE user_id = $2`, nowUnix, userID); err != nil {
		return err
	}
	if _, err := tx.Exec(ctx, `DELETE FROM grant_tokens WHERE grant_id IN (SELECT id FROM grants WHERE user_id = $1)`, userID); err != nil {
		return err
	}
	if _, err := tx.Exec(ctx, `UPDATE transfer_tickets SET consumed_at = COALESCE(consumed_at, $1) WHERE user_id = $2 AND consumed_at IS NULL`, nowUnix, userID); err != nil {
		return err
	}
	return tx.Commit(ctx)
}

// ApplyJobResultCAS records the result of a job attempt, and calls applyDomain in the same transaction. The transaction
// locks the batch of the job before the job itself, in the lock order of a cancel.
func (s *Store) ApplyJobResultCAS(
	ctx context.Context, jobID uuid.UUID, attempt int, res JobResultFile,
	applyDomain func(tx pgx.Tx) error,
) (bool, error) {
	if res.Attempt != attempt {
		return false, fmt.Errorf("attempt mismatch: got %d want %d", res.Attempt, attempt)
	}
	var httpCode *int
	if res.HTTPCode != 0 {
		hc := res.HTTPCode
		httpCode = &hc
	}
	var errText *string
	if res.Error != "" {
		e := truncate500(res.Error)
		errText = &e
	}
	var resBytes []byte
	if len(res.Result) > 0 {
		resBytes = res.Result
	}
	applied := false
	err := s.inTx(ctx, func(tx pgx.Tx) error {
		applied = false
		if _, err := tx.Exec(ctx, `
			SELECT 1 FROM batches WHERE id = (
				SELECT CASE j.ref_type WHEN 'batch' THEN j.ref_id::bigint
				       WHEN 'run' THEN (SELECT r.batch_id FROM runs r WHERE r.id = j.ref_id::bigint) END
				FROM cpu_jobs j WHERE j.id = $1)
			FOR UPDATE`, jobID); err != nil {
			return err
		}
		tag, err := tx.Exec(ctx, `
			UPDATE cpu_jobs
			SET state = $1, result = $2, http_code = $3, error = $4,
			    peak_rss_bytes = $5, finished_at = now()
			WHERE id = $6 AND state IN ('launching', 'running')
			  AND attempt = $7 AND cancel_requested = FALSE`,
			res.TargetState(), resBytes, httpCode, errText, res.PeakRSSBytes, jobID, attempt,
		)
		if err != nil || tag.RowsAffected() == 0 {
			return err
		}
		applied = true
		if applyDomain != nil {
			return applyDomain(tx)
		}
		return nil
	})
	return applied && err == nil, err
}

func (s *Store) AuthenticateActiveJobToken(ctx context.Context, jobID uuid.UUID, token string) (CPUJob, error) {
	if token == "" {
		return CPUJob{}, ErrInvalidAuth
	}
	wantHash := HashJobToken(token)
	var j CPUJob
	err := s.pool.QueryRow(ctx, `
		SELECT id, kind, lane, ref_type, ref_id, dedupe_key, state, cancel_requested,
		       COALESCE(k8s_job_name, ''), COALESCE(sign_token_hash, ''), attempt, stockout_requeues,
		       spec, result, http_code, COALESCE(error, ''), peak_rss_bytes,
		       created_at, launched_at, container_started_at, finished_at
		FROM cpu_jobs
		WHERE id = $1 AND state IN ('launching', 'running') AND cancel_requested = FALSE AND sign_token_hash = $2`,
		jobID, wantHash,
	).Scan(
		&j.ID, &j.Kind, &j.Lane, &j.RefType, &j.RefID, &j.DedupeKey, &j.State, &j.CancelRequested,
		&j.K8sJobName, &j.SignTokenHash, &j.Attempt, &j.StockoutRequeues,
		&j.Spec, &j.Result, &j.HTTPCode, &j.Error, &j.PeakRSSBytes,
		&j.CreatedAt, &j.LaunchedAt, &j.ContainerStartedAt, &j.FinishedAt,
	)
	if errors.Is(err, pgx.ErrNoRows) {
		return CPUJob{}, ErrInvalidAuth
	}
	return j, err
}

func (s *Store) TotalStorageBytes(ctx context.Context) (int64, error) {
	return totalStorageBytes(ctx, s.pool)
}

func totalStorageBytes(ctx context.Context, q Querier) (int64, error) {
	var total int64
	err := q.QueryRow(ctx, `
		SELECT COALESCE((SELECT SUM(storage_bytes) FROM samples), 0)
		     + COALESCE((SELECT SUM(storage_bytes) FROM runs), 0)
		     + COALESCE((SELECT SUM(storage_bytes) FROM batches), 0)
		     + COALESCE((SELECT SUM(storage_bytes) FROM annotated_exports), 0)`).Scan(&total)
	return total, err
}

func (s *Store) ListLiveAndLeasedGenerations(ctx context.Context) ([]string, error) {
	rows, err := s.pool.Query(ctx, `
		SELECT DISTINCT gen FROM (
			SELECT artifact_generation AS gen FROM samples WHERE artifact_generation <> ''
			UNION ALL
			SELECT artifact_generation AS gen FROM runs WHERE artifact_generation <> ''
			UNION ALL
			SELECT artifact_generation AS gen FROM batches WHERE artifact_generation <> ''
			UNION ALL
			SELECT artifact_generation AS gen FROM annotated_exports WHERE artifact_generation <> ''
			UNION ALL
			SELECT artifact_generation AS gen FROM artifact_readers WHERE expires_at > now() AND artifact_generation <> ''
		) t`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []string
	for rows.Next() {
		var g string
		if err := rows.Scan(&g); err != nil {
			return nil, err
		}
		out = append(out, g)
	}
	return out, rows.Err()
}

func (s *Store) RecordAudit(ctx context.Context, userID *int64, action, target string) error {
	_, err := s.pool.Exec(ctx, `INSERT INTO audit_events (user_id, action, target) VALUES ($1, $2, $3)`, userID, action, target)
	return err
}
