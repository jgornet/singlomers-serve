package oauth

import (
	"context"
	"database/sql"
	"embed"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"sort"
	"strconv"
	"strings"
	"time"

	_ "modernc.org/sqlite"
)

// Errors of the Store.
var (
	ErrNotFound       = errors.New("not found")
	ErrCodeReused     = errors.New("authorization code used before")
	ErrTokenReused    = errors.New("refresh token used before")
	ErrTooManyTickets = errors.New("32 transfer tickets are active: use one of them, or wait until one expires")
	ErrTicketGone     = errors.New("transfer ticket is invalid, expired, or already used")
)

// MaxActiveTickets is the cap of active transfer tickets (open question 27).
const MaxActiveTickets = 32

// Client is a registered OAuth client.
type Client struct {
	ID           string
	Kind         string // "dcr" or "cimd"
	Name         string
	RedirectURIs []string
	SecretHash   []byte // nil for a public client
	CreatedAt    time.Time
	FetchedAt    time.Time // cimd only
}

// Request is an authorization in progress, from the consent page to the token exchange.
type Request struct {
	ID            string
	ClientID      string
	RedirectURI   string
	ClientState   string
	CodeChallenge string
	Scope         string
	Resource      string
	BrowserHash   []byte
	UserID        int64
	CodeHash      []byte
	GrantID       string
	CodeUsedAt    *time.Time
	ExpiresAt     time.Time
}

// Grant is what a user of singlomers-web approved for a client.
type Grant struct {
	ID         string
	ClientID   string
	Scope      string
	UserID     int64  // users.id of singlomers-web
	UserLabel  string // provider:login, for the log only
	CreatedAt  time.Time
	LastUsedAt time.Time
	RevokedAt  *time.Time
}

// Active reports whether the grant is not revoked.
func (g Grant) Active() bool { return g.RevokedAt == nil }

// Token is an access or a refresh token, by the HMAC of its value.
type Token struct {
	Hash      []byte
	GrantID   string
	Kind      string // "access" or "refresh"
	ExpiresAt time.Time
	UsedAt    *time.Time
}

// Ticket is 1 transfer. UserID is the users.id of singlomers-web: the transfer runs as that user.
type Ticket struct {
	ID, Direction, TargetKind, Format, UpstreamPath, ParamsJSON string
	UserID, MaxBytes                                            int64
	ExpiresAt                                                   time.Time
}

//go:embed migrations/*.sql
var migrations embed.FS

// Store keeps the OAuth data and the transfer tickets in SQLite (tests) or PostgreSQL (production).
type Store struct {
	db *sql.DB
	pg bool
}

// OpenPostgres wraps an existing PostgreSQL *sql.DB whose schema was migrated by server/internal/store.
func OpenPostgres(db *sql.DB) *Store {
	return &Store{db: db, pg: true}
}

func (s *Store) q(query string) string {
	if !s.pg {
		return query
	}
	var b strings.Builder
	b.Grow(len(query) + 16)
	n := 1
	for i := 0; i < len(query); i++ {
		if query[i] == '?' {
			b.WriteByte('$')
			b.WriteString(strconv.Itoa(n))
			n++
		} else {
			b.WriteByte(query[i])
		}
	}
	return b.String()
}

// Open opens or creates the file and runs the migrations.
func Open(ctx context.Context, path string) (*Store, error) {
	dsn := "file:" + path + "?_pragma=journal_mode(WAL)&_pragma=busy_timeout(5000)&_pragma=foreign_keys(1)&_txlock=immediate"
	db, err := sql.Open("sqlite", dsn)
	if err != nil {
		return nil, err
	}
	db.SetMaxOpenConns(4)
	s := &Store{db: db}
	if err := s.migrate(ctx); err != nil {
		db.Close()
		return nil, fmt.Errorf("migrate %s: %w", path, err)
	}
	return s, nil
}

func (s *Store) migrate(ctx context.Context) error {
	names, err := fs.Glob(migrations, "migrations/*.sql")
	if err != nil {
		return err
	}
	sort.Strings(names)
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer tx.Rollback()
	var version int
	if err := tx.QueryRowContext(ctx, "PRAGMA user_version").Scan(&version); err != nil {
		return err
	}
	for i := version; i < len(names); i++ {
		body, err := migrations.ReadFile(names[i])
		if err != nil {
			return err
		}
		if _, err := tx.ExecContext(ctx, string(body)); err != nil {
			return fmt.Errorf("%s: %w", names[i], err)
		}
	}
	if _, err := tx.ExecContext(ctx, fmt.Sprintf("PRAGMA user_version = %d", len(names))); err != nil {
		return err
	}
	return tx.Commit()
}

// Close closes the database.
func (s *Store) Close() error { return s.db.Close() }

// Ping checks that the file answers.
func (s *Store) Ping(ctx context.Context) error {
	var one int
	return s.db.QueryRowContext(ctx, "SELECT 1").Scan(&one)
}

func unix(t time.Time) int64 { return t.Unix() }

func fromUnix(v int64) time.Time { return time.Unix(v, 0).UTC() }

func nullTime(v sql.NullInt64) *time.Time {
	if !v.Valid {
		return nil
	}
	t := fromUnix(v.Int64)
	return &t
}

func notFound(err error) error {
	if errors.Is(err, sql.ErrNoRows) {
		return ErrNotFound
	}
	return err
}

type execer interface {
	ExecContext(context.Context, string, ...any) (sql.Result, error)
}

// PutClient stores or updates a client.
func (s *Store) PutClient(ctx context.Context, c Client) error {
	uris, err := json.Marshal(c.RedirectURIs)
	if err != nil {
		return err
	}
	_, err = s.db.ExecContext(ctx, s.q(`INSERT INTO oauth_clients (client_id, kind, name, redirect_uris, secret_hash, created_at, fetched_at)
		VALUES (?, ?, ?, ?, ?, ?, ?)
		ON CONFLICT (client_id) DO UPDATE SET name = excluded.name, redirect_uris = excluded.redirect_uris, fetched_at = excluded.fetched_at`),
		c.ID, c.Kind, c.Name, string(uris), c.SecretHash, unix(c.CreatedAt), unix(c.FetchedAt))
	return err
}

// Client returns a client.
func (s *Store) Client(ctx context.Context, id string) (Client, error) {
	var c Client
	var uris string
	var created, fetched int64
	err := s.db.QueryRowContext(ctx, s.q(`SELECT client_id, kind, name, redirect_uris, secret_hash, created_at, fetched_at FROM oauth_clients WHERE client_id = ?`), id).
		Scan(&c.ID, &c.Kind, &c.Name, &uris, &c.SecretHash, &created, &fetched)
	if err != nil {
		return c, notFound(err)
	}
	c.CreatedAt, c.FetchedAt = fromUnix(created), fromUnix(fetched)
	return c, json.Unmarshal([]byte(uris), &c.RedirectURIs)
}

// PutRequest stores the request of a consent page.
func (s *Store) PutRequest(ctx context.Context, r Request) error {
	_, err := s.db.ExecContext(ctx, s.q(`INSERT INTO oauth_requests (id, client_id, redirect_uri, client_state, code_challenge, scope, resource, browser_hash, user_id, expires_at)
		VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`),
		r.ID, r.ClientID, r.RedirectURI, r.ClientState, r.CodeChallenge, r.Scope, r.Resource, r.BrowserHash, r.UserID, unix(r.ExpiresAt))
	return err
}

const requestColumns = `id, client_id, redirect_uri, client_state, code_challenge, scope, resource, browser_hash, user_id, code_hash, COALESCE(grant_id, ''), code_used_at, expires_at`

func scanRequest(row interface{ Scan(...any) error }) (Request, error) {
	var r Request
	var used sql.NullInt64
	var exp int64
	err := row.Scan(&r.ID, &r.ClientID, &r.RedirectURI, &r.ClientState, &r.CodeChallenge, &r.Scope, &r.Resource, &r.BrowserHash,
		&r.UserID, &r.CodeHash, &r.GrantID, &used, &exp)
	if err != nil {
		return r, notFound(err)
	}
	r.CodeUsedAt, r.ExpiresAt = nullTime(used), fromUnix(exp)
	return r, nil
}

// Request returns a request.
func (s *Store) Request(ctx context.Context, id string) (Request, error) {
	return scanRequest(s.db.QueryRowContext(ctx, s.q(`SELECT `+requestColumns+` FROM oauth_requests WHERE id = ?`), id))
}

// TakeCode marks a code used and returns its request. A code used before returns ErrCodeReused with
// the request, so the caller revokes its grant.
func (s *Store) TakeCode(ctx context.Context, codeHash []byte, now time.Time) (Request, error) {
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return Request{}, err
	}
	defer tx.Rollback()
	r, err := scanRequest(tx.QueryRowContext(ctx, s.q(`SELECT `+requestColumns+` FROM oauth_requests WHERE code_hash = ?`), codeHash))
	if err != nil {
		return r, err
	}
	if r.CodeUsedAt != nil {
		return r, ErrCodeReused
	}
	if _, err := tx.ExecContext(ctx, s.q(`UPDATE oauth_requests SET code_used_at = ? WHERE id = ?`), unix(now), r.ID); err != nil {
		return r, err
	}
	t := now
	r.CodeUsedAt = &t
	return r, tx.Commit()
}

const grantColumns = `g.id, g.client_id, g.scope, g.user_id, g.user_label, g.created_at, g.last_used_at, g.revoked_at`

func scanGrant(row interface{ Scan(...any) error }) (Grant, error) {
	var g Grant
	var created, used int64
	var revoked sql.NullInt64
	if err := row.Scan(&g.ID, &g.ClientID, &g.Scope, &g.UserID, &g.UserLabel, &created, &used, &revoked); err != nil {
		return g, notFound(err)
	}
	g.CreatedAt, g.LastUsedAt, g.RevokedAt = fromUnix(created), fromUnix(used), nullTime(revoked)
	return g, nil
}

// Grant returns a grant.
func (s *Store) Grant(ctx context.Context, id string) (Grant, error) {
	return scanGrant(s.db.QueryRowContext(ctx, s.q(`SELECT `+grantColumns+` FROM grants g WHERE g.id = ?`), id))
}

// CreateGrant makes the grant and sets the code of the request, in 1 transaction.
func (s *Store) CreateGrant(ctx context.Context, requestID string, g Grant, codeHash []byte, codeExpires time.Time) error {
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer tx.Rollback()
	if _, err := tx.ExecContext(ctx, s.q(`INSERT INTO grants (id, client_id, scope, user_id, user_label, created_at, last_used_at) VALUES (?, ?, ?, ?, ?, ?, ?)`),
		g.ID, g.ClientID, g.Scope, g.UserID, g.UserLabel, unix(g.CreatedAt), unix(g.CreatedAt)); err != nil {
		return err
	}
	res, err := tx.ExecContext(ctx, s.q(`UPDATE oauth_requests SET code_hash = ?, grant_id = ?, expires_at = ? WHERE id = ? AND code_hash IS NULL`),
		codeHash, g.ID, unix(codeExpires), requestID)
	if err != nil {
		return err
	}
	if n, _ := res.RowsAffected(); n != 1 {
		return ErrNotFound
	}
	return tx.Commit()
}

func (s *Store) addTokens(ctx context.Context, ex execer, ts []Token) error {
	for _, t := range ts {
		if _, err := ex.ExecContext(ctx, s.q(`INSERT INTO grant_tokens (token_hash, grant_id, kind, expires_at) VALUES (?, ?, ?, ?)`),
			t.Hash, t.GrantID, t.Kind, unix(t.ExpiresAt)); err != nil {
			return err
		}
	}
	return nil
}

// AddTokens stores tokens.
func (s *Store) AddTokens(ctx context.Context, ts ...Token) error {
	return s.addTokens(ctx, s.db, ts)
}

// Token returns a token and its grant.
func (s *Store) Token(ctx context.Context, hash []byte) (Token, Grant, error) {
	var t Token
	var exp int64
	var used sql.NullInt64
	var g Grant
	var created, last int64
	var revoked sql.NullInt64
	err := s.db.QueryRowContext(ctx, s.q(`SELECT t.token_hash, t.grant_id, t.kind, t.expires_at, t.used_at, `+grantColumns+`
		FROM grant_tokens t JOIN grants g ON g.id = t.grant_id WHERE t.token_hash = ?`), hash).
		Scan(&t.Hash, &t.GrantID, &t.Kind, &exp, &used, &g.ID, &g.ClientID, &g.Scope, &g.UserID, &g.UserLabel, &created, &last, &revoked)
	if err != nil {
		return t, g, notFound(err)
	}
	t.ExpiresAt, t.UsedAt = fromUnix(exp), nullTime(used)
	g.CreatedAt, g.LastUsedAt, g.RevokedAt = fromUnix(created), fromUnix(last), nullTime(revoked)
	return t, g, nil
}

// Rotate marks a refresh token used and adds the new tokens. A refresh token used before revokes its
// grant and returns ErrTokenReused.
func (s *Store) Rotate(ctx context.Context, refreshHash []byte, now time.Time, next ...Token) (Grant, error) {
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return Grant{}, err
	}
	defer tx.Rollback()
	var grantID, kind string
	var exp int64
	var used sql.NullInt64
	err = tx.QueryRowContext(ctx, s.q(`SELECT grant_id, kind, expires_at, used_at FROM grant_tokens WHERE token_hash = ?`), refreshHash).Scan(&grantID, &kind, &exp, &used)
	if err != nil {
		return Grant{}, notFound(err)
	}
	if kind != "refresh" {
		return Grant{}, ErrNotFound
	}
	g, err := scanGrant(tx.QueryRowContext(ctx, s.q(`SELECT `+grantColumns+` FROM grants g WHERE g.id = ?`), grantID))
	if err != nil {
		return g, err
	}
	if used.Valid {
		// A refresh token that comes again: someone holds a copy. Revoke.
		if _, err := tx.ExecContext(ctx, s.q(`UPDATE grants SET revoked_at = COALESCE(revoked_at, ?) WHERE id = ?`), unix(now), grantID); err != nil {
			return g, err
		}
		if err := tx.Commit(); err != nil {
			return g, err
		}
		return g, ErrTokenReused
	}
	if !g.Active() || fromUnix(exp).Before(now) {
		return g, ErrNotFound
	}
	if _, err := tx.ExecContext(ctx, s.q(`UPDATE grant_tokens SET used_at = ? WHERE token_hash = ?`), unix(now), refreshHash); err != nil {
		return g, err
	}
	for i := range next {
		next[i].GrantID = grantID
	}
	if err := s.addTokens(ctx, tx, next); err != nil {
		return g, err
	}
	if _, err := tx.ExecContext(ctx, s.q(`UPDATE grants SET last_used_at = ? WHERE id = ?`), unix(now), grantID); err != nil {
		return g, err
	}
	return g, tx.Commit()
}

// Revoke revokes a grant and deletes its tokens.
func (s *Store) Revoke(ctx context.Context, grantID string, now time.Time) error {
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer tx.Rollback()
	if _, err := tx.ExecContext(ctx, s.q(`UPDATE grants SET revoked_at = COALESCE(revoked_at, ?) WHERE id = ?`), unix(now), grantID); err != nil {
		return err
	}
	if _, err := tx.ExecContext(ctx, s.q(`DELETE FROM grant_tokens WHERE grant_id = ?`), grantID); err != nil {
		return err
	}
	return tx.Commit()
}

// RevokeUser deletes each token, code, ticket and grant of a user that singlomers-web reported as revoked
// (open question 42). The user authorizes the client again after an administrator sets the account back.
func (s *Store) RevokeUser(ctx context.Context, userID int64) error {
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer tx.Rollback()
	for _, q := range []string{
		`DELETE FROM grant_tokens WHERE grant_id IN (SELECT id FROM grants WHERE user_id = ?)`,
		`DELETE FROM transfer_tickets WHERE user_id = ?`,
		`DELETE FROM oauth_requests WHERE user_id = ?`, // the codes are in these rows
		`DELETE FROM grants WHERE user_id = ?`,
	} {
		if _, err := tx.ExecContext(ctx, s.q(q), userID); err != nil {
			return err
		}
	}
	return tx.Commit()
}

// Touch records the use of a grant, at most once a minute.
func (s *Store) Touch(ctx context.Context, grantID string, now time.Time) error {
	_, err := s.db.ExecContext(ctx, s.q(`UPDATE grants SET last_used_at = ? WHERE id = ? AND last_used_at < ?`), unix(now), grantID, unix(now.Add(-time.Minute)))
	return err
}

// Cleanup revokes grants unused for 90 days, deletes expired requests, tokens and tickets, grants revoked
// more than 30 days ago, and DCR clients with no grant after 30 days.
func (s *Store) Cleanup(ctx context.Context, now time.Time) (int64, error) {
	month := unix(now.Add(-30 * 24 * time.Hour))
	unused := unix(now.Add(-90 * 24 * time.Hour))
	var total int64
	for _, q := range []struct {
		sql  string
		args []any
	}{
		{`UPDATE grants SET revoked_at = ? WHERE revoked_at IS NULL AND last_used_at < ?`, []any{unix(now), unused}},
		{`DELETE FROM grant_tokens WHERE grant_id IN (SELECT id FROM grants WHERE revoked_at IS NOT NULL)`, nil},
		{`DELETE FROM oauth_requests WHERE expires_at < ?`, []any{unix(now)}},
		{`DELETE FROM grant_tokens WHERE expires_at < ?`, []any{unix(now)}},
		{`DELETE FROM transfer_tickets WHERE expires_at < ?`, []any{unix(now)}},
		{`DELETE FROM grants WHERE revoked_at IS NOT NULL AND revoked_at < ?`, []any{month}},
		{`DELETE FROM oauth_clients WHERE kind = 'dcr' AND created_at < ? AND NOT EXISTS (SELECT 1 FROM grants g WHERE g.client_id = oauth_clients.client_id)`, []any{month}},
	} {
		res, err := s.db.ExecContext(ctx, s.q(q.sql), q.args...)
		if err != nil {
			return total, err
		}
		n, _ := res.RowsAffected()
		total += n
	}
	return total, nil
}

const ticketColumns = `id, user_id, direction, target_kind, format, upstream_path, params_json, max_bytes, expires_at`

// CreateTicket stores a ticket by its hash. It deletes the expired rows first, then refuses active ticket 33.
func (s *Store) CreateTicket(ctx context.Context, hash []byte, t Ticket, now time.Time) error {
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer func() { _ = tx.Rollback() }()
	if _, err := tx.ExecContext(ctx, s.q(`DELETE FROM transfer_tickets WHERE expires_at <= ?`), now.Unix()); err != nil {
		return err
	}
	var active int
	if err := tx.QueryRowContext(ctx, `SELECT COUNT(*) FROM transfer_tickets WHERE consumed_at IS NULL`).Scan(&active); err != nil {
		return err
	}
	if active >= MaxActiveTickets {
		return ErrTooManyTickets
	}
	_, err = tx.ExecContext(ctx, s.q(`INSERT INTO transfer_tickets (ticket_hash, `+ticketColumns+`, created_at)
		VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`), hash, t.ID, t.UserID, t.Direction, t.TargetKind, t.Format,
		t.UpstreamPath, t.ParamsJSON, t.MaxBytes, t.ExpiresAt.Unix(), now.Unix())
	if err != nil {
		return err
	}
	return tx.Commit()
}

func scanTicket(row *sql.Row) (Ticket, error) {
	var t Ticket
	var exp int64
	err := row.Scan(&t.ID, &t.UserID, &t.Direction, &t.TargetKind, &t.Format, &t.UpstreamPath, &t.ParamsJSON, &t.MaxBytes, &exp)
	if errors.Is(err, sql.ErrNoRows) {
		return Ticket{}, ErrTicketGone
	}
	t.ExpiresAt = time.Unix(exp, 0)
	return t, err
}

// ConsumeTicket marks a ticket as used in 1 statement, so 2 requests cannot use the same ticket.
func (s *Store) ConsumeTicket(ctx context.Context, hash []byte, direction string, now time.Time) (Ticket, error) {
	return scanTicket(s.db.QueryRowContext(ctx, s.q(`UPDATE transfer_tickets SET consumed_at = ?
		WHERE ticket_hash = ? AND direction = ? AND consumed_at IS NULL AND expires_at > ?
		RETURNING `+ticketColumns), now.Unix(), hash, direction, now.Unix()))
}

// PeekTicket reads an active ticket and does not use it. The upload page calls it.
func (s *Store) PeekTicket(ctx context.Context, hash []byte, direction string, now time.Time) (Ticket, error) {
	return scanTicket(s.db.QueryRowContext(ctx, s.q(`SELECT `+ticketColumns+` FROM transfer_tickets
		WHERE ticket_hash = ? AND direction = ? AND consumed_at IS NULL AND expires_at > ?`), hash, direction, now.Unix()))
}

// TicketByID reads a ticket that the user of the ticket made, active or used, with its result.
func (s *Store) TicketByID(ctx context.Context, id string, userID int64) (Ticket, string, error) {
	var t Ticket
	var exp int64
	var result sql.NullString
	err := s.db.QueryRowContext(ctx, s.q(`SELECT `+ticketColumns+`, result_id FROM transfer_tickets WHERE id = ? AND user_id = ?`), id, userID).
		Scan(&t.ID, &t.UserID, &t.Direction, &t.TargetKind, &t.Format, &t.UpstreamPath, &t.ParamsJSON, &t.MaxBytes, &exp, &result)
	if errors.Is(err, sql.ErrNoRows) {
		return Ticket{}, "", ErrTicketGone
	}
	t.ExpiresAt = time.Unix(exp, 0)
	return t, result.String, err
}

// ReleaseTicket makes a used upload ticket active again. The upload handler calls it when singlomers-web
// did not answer. A ticket with a result stays used, and the expiry of the ticket does not change.
func (s *Store) ReleaseTicket(ctx context.Context, id string) error {
	_, err := s.db.ExecContext(ctx, s.q(`UPDATE transfer_tickets SET consumed_at = NULL
		WHERE id = ? AND direction = 'up' AND result_id IS NULL`), id)
	return err
}

// RecordTicketResultID keeps the ID that singlomers-web gave for the upload of a ticket.
func (s *Store) RecordTicketResultID(ctx context.Context, id, result string) error {
	_, err := s.db.ExecContext(ctx, s.q(`UPDATE transfer_tickets SET result_id = ? WHERE id = ?`), result, id)
	return err
}
