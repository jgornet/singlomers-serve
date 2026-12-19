package migrate

import (
	"context"
	"database/sql"
	"encoding/json"
	"fmt"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
	_ "modernc.org/sqlite"

	"github.com/jgornet/singlomers-serve/server/internal/storage"
)

type Options struct {
	WebDBPath       string
	OAuthDBPath     string
	VerifyManifests bool
}

type Summary struct {
	Tables map[string]int64
}

func parseTS(raw sql.NullString) any {
	if !raw.Valid || raw.String == "" {
		return nil
	}
	for _, layout := range []string{time.RFC3339Nano, time.RFC3339, "2006-01-02 15:04:05"} {
		if t, err := time.Parse(layout, raw.String); err == nil {
			return t.UTC()
		}
	}
	return time.Now().UTC()
}

func jsonOrEmpty(raw sql.NullString, fallback string) []byte {
	if !raw.Valid || raw.String == "" {
		return []byte(fallback)
	}
	return []byte(raw.String)
}

func SQLiteToPG(ctx context.Context, opts Options, pool *pgxpool.Pool, obj *storage.ObjectStore) (Summary, error) {
	webDB, err := sql.Open("sqlite", opts.WebDBPath)
	if err != nil {
		return Summary{}, fmt.Errorf("open web.db: %w", err)
	}
	defer webDB.Close()

	tx, err := pool.Begin(ctx)
	if err != nil {
		return Summary{}, err
	}
	defer tx.Rollback(ctx)

	counts := make(map[string]int64)

	// 1. users
	if n, err := copyUsers(ctx, webDB, tx); err != nil {
		return Summary{}, err
	} else {
		counts["users"] = n
	}
	// 2. sessions
	if n, err := copySessions(ctx, webDB, tx); err != nil {
		return Summary{}, err
	} else {
		counts["sessions"] = n
	}
	// 3. audit_events
	if n, err := copyAuditEvents(ctx, webDB, tx); err != nil {
		return Summary{}, err
	} else {
		counts["audit_events"] = n
	}
	// 4. samples (extract summary.preview into samples.preview and set backfill generation)
	if n, err := copySamples(ctx, webDB, tx); err != nil {
		return Summary{}, err
	} else {
		counts["samples"] = n
	}
	// 5. datasets
	if n, err := copyDatasets(ctx, webDB, tx); err != nil {
		return Summary{}, err
	} else {
		counts["datasets"] = n
	}
	// 6. classifiers
	if n, err := copyClassifiers(ctx, webDB, tx); err != nil {
		return Summary{}, err
	} else {
		counts["classifiers"] = n
	}
	// 7. training_jobs
	if n, err := copyTrainingJobs(ctx, webDB, tx); err != nil {
		return Summary{}, err
	} else {
		counts["training_jobs"] = n
	}
	// 8. batches
	if n, err := copyBatches(ctx, webDB, tx); err != nil {
		return Summary{}, err
	} else {
		counts["batches"] = n
	}
	// 9. runs
	if n, err := copyRuns(ctx, webDB, tx); err != nil {
		return Summary{}, err
	} else {
		counts["runs"] = n
	}
	// 10. queue_users & 11. counters
	if n, err := copyQueueUsersAndCounters(ctx, webDB, tx); err != nil {
		return Summary{}, err
	} else {
		counts["queue_users"] = n
	}

	// Optional oauth.db tables.
	if opts.OAuthDBPath != "" {
		oauthDB, err := sql.Open("sqlite", opts.OAuthDBPath)
		if err != nil {
			return Summary{}, fmt.Errorf("open oauth.db: %w", err)
		}
		defer oauthDB.Close()
		if err := copyOAuthTables(ctx, oauthDB, tx, counts); err != nil {
			return Summary{}, err
		}
	}

	// Reset BIGSERIAL sequences to MAX(id).
	for _, tbl := range []string{"users", "audit_events", "training_jobs", "batches", "runs"} {
		q := fmt.Sprintf("SELECT setval(pg_get_serial_sequence('%s','id'), COALESCE((SELECT MAX(id) FROM %s), 1), COALESCE((SELECT MAX(id) FROM %s), 0) > 0)", tbl, tbl, tbl)
		if _, err := tx.Exec(ctx, q); err != nil {
			return Summary{}, fmt.Errorf("reset sequence %s: %w", tbl, err)
		}
	}

	// Verify 100% row-count parity inside the transaction.
	for tbl, want := range counts {
		var got int64
		if err := tx.QueryRow(ctx, "SELECT COUNT(*) FROM "+tbl).Scan(&got); err != nil {
			return Summary{}, fmt.Errorf("count %s: %w", tbl, err)
		}
		if got < want {
			return Summary{}, fmt.Errorf("row count mismatch on %s: got %d want >= %d", tbl, got, want)
		}
	}

	// Verify backfilled GCS object manifests for all samples, done runs, and done batches.
	if opts.VerifyManifests && obj != nil {
		if err := verifyManifests(ctx, tx, obj); err != nil {
			return Summary{}, err
		}
	}

	if err := tx.Commit(ctx); err != nil {
		return Summary{}, err
	}
	return Summary{Tables: counts}, nil
}

func tableExists(db *sql.DB, name string) bool {
	var n int
	_ = db.QueryRow(`SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name=?`, name).Scan(&n)
	return n > 0
}

func copyUsers(ctx context.Context, db *sql.DB, tx pgx.Tx) (int64, error) {
	if !tableExists(db, "users") {
		return 0, nil
	}
	rows, err := db.QueryContext(ctx, `SELECT id, provider, subject, login, email, name, avatar_url, is_admin, revoked, revoked_reason, revoked_at, created_at, last_seen_at FROM users`)
	if err != nil {
		return 0, err
	}
	defer rows.Close()
	var n int64
	for rows.Next() {
		var id int64
		var prov, subj, login, name string
		var email, avatar, revReason, revAt, ca, lsa sql.NullString
		var admin, rev int
		if err := rows.Scan(&id, &prov, &subj, &login, &email, &name, &avatar, &admin, &rev, &revReason, &revAt, &ca, &lsa); err != nil {
			return n, err
		}
		if _, err := tx.Exec(ctx, `
			INSERT INTO users (id, provider, subject, login, email, name, avatar_url, is_admin, revoked, revoked_reason, revoked_at, created_at, last_seen_at)
			VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13)
			ON CONFLICT (id) DO NOTHING`,
			id, prov, subj, login, email.String, name, avatar.String, admin != 0, rev != 0, revReason.String, parseTS(revAt), parseTS(ca), parseTS(lsa)); err != nil {
			return n, err
		}
		n++
	}
	return n, rows.Err()
}

func copySessions(ctx context.Context, db *sql.DB, tx pgx.Tx) (int64, error) {
	if !tableExists(db, "sessions") {
		return 0, nil
	}
	rows, err := db.QueryContext(ctx, `SELECT id, user_id, created_at, expires_at, last_seen_at FROM sessions`)
	if err != nil {
		return 0, err
	}
	defer rows.Close()
	var n int64
	for rows.Next() {
		var id string
		var uid int64
		var ca, ea, lsa sql.NullString
		if err := rows.Scan(&id, &uid, &ca, &ea, &lsa); err != nil {
			return n, err
		}
		if _, err := tx.Exec(ctx, `
			INSERT INTO sessions (id, user_id, created_at, expires_at, last_seen_at)
			VALUES ($1,$2,$3,$4,$5) ON CONFLICT (id) DO NOTHING`,
			id, uid, parseTS(ca), parseTS(ea), parseTS(lsa)); err != nil {
			return n, err
		}
		n++
	}
	return n, rows.Err()
}

func copyAuditEvents(ctx context.Context, db *sql.DB, tx pgx.Tx) (int64, error) {
	if !tableExists(db, "audit_events") {
		return 0, nil
	}
	rows, err := db.QueryContext(ctx, `SELECT id, user_id, action, target, created_at FROM audit_events`)
	if err != nil {
		return 0, err
	}
	defer rows.Close()
	var n int64
	for rows.Next() {
		var id int64
		var uid sql.NullInt64
		var act, tgt string
		var ca sql.NullString
		if err := rows.Scan(&id, &uid, &act, &tgt, &ca); err != nil {
			return n, err
		}
		var uPtr *int64
		if uid.Valid {
			uPtr = &uid.Int64
		}
		if _, err := tx.Exec(ctx, `INSERT INTO audit_events (id, user_id, action, target, created_at) VALUES ($1,$2,$3,$4,$5) ON CONFLICT (id) DO NOTHING`,
			id, uPtr, act, tgt, parseTS(ca)); err != nil {
			return n, err
		}
		n++
	}
	return n, rows.Err()
}

func copySamples(ctx context.Context, db *sql.DB, tx pgx.Tx) (int64, error) {
	if !tableExists(db, "samples") {
		return 0, nil
	}
	rows, err := db.QueryContext(ctx, `SELECT id, name, source, conversion, bytes, cells, genes, summary, created_at FROM samples`)
	if err != nil {
		return 0, err
	}
	defer rows.Close()
	var n int64
	for rows.Next() {
		var id, name, src string
		var conv, sumRaw, ca sql.NullString
		var bytesSz int64
		var cells, genes int
		if err := rows.Scan(&id, &name, &src, &conv, &bytesSz, &cells, &genes, &sumRaw, &ca); err != nil {
			return n, err
		}
		sumMap := map[string]any{}
		_ = json.Unmarshal(jsonOrEmpty(sumRaw, "{}"), &sumMap)
		var prevBytes []byte
		if pv, ok := sumMap["preview"]; ok {
			prevBytes, _ = json.Marshal(pv)
			delete(sumMap, "preview")
		}
		cleanSum, _ := json.Marshal(sumMap)
		gen := "backfill-sample-" + id
		if _, err := tx.Exec(ctx, `
			INSERT INTO samples (id, name, source, conversion, bytes, cells, genes, summary, preview, artifact_generation, storage_bytes, created_at)
			VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12)
			ON CONFLICT (id) DO UPDATE SET artifact_generation = EXCLUDED.artifact_generation, storage_bytes = EXCLUDED.storage_bytes`,
			id, name, src, conv.String, bytesSz, cells, genes, cleanSum, prevBytes, gen, bytesSz, parseTS(ca)); err != nil {
			return n, err
		}
		n++
	}
	return n, rows.Err()
}

func copyDatasets(ctx context.Context, db *sql.DB, tx pgx.Tx) (int64, error) {
	if !tableExists(db, "datasets") {
		return 0, nil
	}
	rows, err := db.QueryContext(ctx, `SELECT id, name, s3_uri, nfs_path, has_manifest, has_weights, state, created_at FROM datasets`)
	if err != nil {
		return 0, err
	}
	defer rows.Close()
	var n int64
	for rows.Next() {
		var id, name, s3u, nfs, st string
		var hm, hw int
		var ca sql.NullString
		if err := rows.Scan(&id, &name, &s3u, &nfs, &hm, &hw, &st, &ca); err != nil {
			return n, err
		}
		if _, err := tx.Exec(ctx, `INSERT INTO datasets (id, name, s3_uri, nfs_path, has_manifest, has_weights, state, created_at) VALUES ($1,$2,$3,$4,$5,$6,$7,$8) ON CONFLICT (id) DO NOTHING`,
			id, name, s3u, nfs, hm != 0, hw != 0, st, parseTS(ca)); err != nil {
			return n, err
		}
		n++
	}
	return n, rows.Err()
}

func copyClassifiers(ctx context.Context, db *sql.DB, tx pgx.Tx) (int64, error) {
	if !tableExists(db, "classifiers") {
		return 0, nil
	}
	rows, err := db.QueryContext(ctx, `SELECT id, name, source, job_id, base_model, hidden_size, classes, s3_uri, sha256, created_at FROM classifiers`)
	if err != nil {
		return 0, err
	}
	defer rows.Close()
	var n int64
	for rows.Next() {
		var id, name, src, s3u, sha string
		var jid sql.NullInt64
		var bm, cls, ca sql.NullString
		var hs int
		if err := rows.Scan(&id, &name, &src, &jid, &bm, &hs, &cls, &s3u, &sha, &ca); err != nil {
			return n, err
		}
		var jPtr *int64
		if jid.Valid {
			jPtr = &jid.Int64
		}
		if _, err := tx.Exec(ctx, `INSERT INTO classifiers (id, name, source, job_id, base_model, hidden_size, classes, s3_uri, sha256, created_at) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10) ON CONFLICT (id) DO NOTHING`,
			id, name, src, jPtr, bm.String, hs, jsonOrEmpty(cls, "[]"), s3u, sha, parseTS(ca)); err != nil {
			return n, err
		}
		n++
	}
	return n, rows.Err()
}

func copyTrainingJobs(ctx context.Context, db *sql.DB, tx pgx.Tx) (int64, error) {
	if !tableExists(db, "training_jobs") {
		return 0, nil
	}
	rows, err := db.QueryContext(ctx, `SELECT id, name, recipe, base_model, base_image, dataset_id, sample_ids, hyperparams, state, scavenger_name, s3_prefix, created_at FROM training_jobs`)
	if err != nil {
		return 0, err
	}
	defer rows.Close()
	var n int64
	for rows.Next() {
		var id int64
		var name, rec, bm, bi, st, pref string
		var did, sids, hp, scav, ca sql.NullString
		if err := rows.Scan(&id, &name, &rec, &bm, &bi, &did, &sids, &hp, &st, &scav, &pref, &ca); err != nil {
			return n, err
		}
		var dPtr *string
		if did.Valid && did.String != "" {
			dPtr = &did.String
		}
		if _, err := tx.Exec(ctx, `INSERT INTO training_jobs (id, name, recipe, base_model, base_image, dataset_id, sample_ids, hyperparams, state, scavenger_name, s3_prefix, created_at) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12) ON CONFLICT (id) DO NOTHING`,
			id, name, rec, bm, bi, dPtr, jsonOrEmpty(sids, "[]"), jsonOrEmpty(hp, "{}"), st, scav.String, pref, parseTS(ca)); err != nil {
			return n, err
		}
		n++
	}
	return n, rows.Err()
}

func copyBatches(ctx context.Context, db *sql.DB, tx pgx.Tx) (int64, error) {
	if !tableExists(db, "batches") {
		return 0, nil
	}
	rows, err := db.QueryContext(ctx, `SELECT id, name, model, task, arguments, input_policy, state, total_runs, turn, error, created_at, finished_at FROM batches`)
	if err != nil {
		return 0, err
	}
	defer rows.Close()
	var n int64
	for rows.Next() {
		var id, turn int64
		var total int
		var name, model, task, st string
		var args, pol, errStr, ca, fa sql.NullString
		if err := rows.Scan(&id, &name, &model, &task, &args, &pol, &st, &total, &turn, &errStr, &ca, &fa); err != nil {
			return n, err
		}
		gen := ""
		if st == "done" {
			gen = fmt.Sprintf("backfill-batch-%d", id)
		}
		if _, err := tx.Exec(ctx, `
			INSERT INTO batches (id, name, model, task, arguments, input_policy, state, total_runs, turn, artifact_generation, error, created_at, finished_at)
			VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13) ON CONFLICT (id) DO NOTHING`,
			id, name, model, task, jsonOrEmpty(args, "{}"), jsonOrEmpty(pol, "{}"), st, total, turn, gen, errStr.String, parseTS(ca), parseTS(fa)); err != nil {
			return n, err
		}
		n++
	}
	return n, rows.Err()
}

func colExists(db *sql.DB, table, col string) bool {
	rows, err := db.Query("PRAGMA table_info(" + table + ")")
	if err != nil {
		return false
	}
	defer rows.Close()
	for rows.Next() {
		var cid int
		var name, typ string
		var notnull, pk int
		var dflt any
		if rows.Scan(&cid, &name, &typ, &notnull, &dflt, &pk) == nil && name == col {
			return true
		}
	}
	return false
}

func copyRuns(ctx context.Context, db *sql.DB, tx pgx.Tx) (int64, error) {
	if !tableExists(db, "runs") {
		return 0, nil
	}
	sel := func(col, fallback string) string {
		if colExists(db, "runs", col) {
			return col
		}
		return fallback
	}
	q := fmt.Sprintf(`SELECT id, sample_id, batch_id, batch_order, model, task, arguments, input, state, attempts,
		%s, %s, %s, output_bytes, %s, %s, %s, error, created_at, finished_at FROM runs`,
		sel("status", "NULL"), sel("cells", "NULL"), sel("request_bytes", "NULL"),
		sel("wait_seconds", "0"), sel("request_seconds", "NULL"), sel("derive_seconds", "NULL"))
	rows, err := db.QueryContext(ctx, q)
	if err != nil {
		return 0, err
	}
	defer rows.Close()
	var n int64
	for rows.Next() {
		var id int64
		var bid, reqBytes, outBytes sql.NullInt64
		var border, status, cells sql.NullInt64
		var waitSec sql.NullFloat64
		var reqSec, derSec sql.NullFloat64
		var sid, model, task, st string
		var args, inp, errStr, ca, fa sql.NullString
		var attempts int
		if err := rows.Scan(&id, &sid, &bid, &border, &model, &task, &args, &inp, &st, &attempts, &status, &cells, &reqBytes, &outBytes, &waitSec, &reqSec, &derSec, &errStr, &ca, &fa); err != nil {
			return n, err
		}
		var bPtr, rbPtr, obPtr *int64
		if bid.Valid {
			bPtr = &bid.Int64
		}
		if reqBytes.Valid {
			rbPtr = &reqBytes.Int64
		}
		if outBytes.Valid {
			obPtr = &outBytes.Int64
		}
		var boPtr, stPtr, cPtr *int
		if border.Valid {
			v := int(border.Int64)
			boPtr = &v
		}
		if status.Valid {
			v := int(status.Int64)
			stPtr = &v
		}
		if cells.Valid {
			v := int(cells.Int64)
			cPtr = &v
		}
		var rsPtr, dsPtr *float64
		if reqSec.Valid {
			rsPtr = &reqSec.Float64
		}
		if derSec.Valid {
			dsPtr = &derSec.Float64
		}
		gen := ""
		var outKey string
		if st == "done" {
			gen = fmt.Sprintf("backfill-run-%d", id)
			switch task {
			case "embedding":
				outKey = fmt.Sprintf("runs/%d/output.npy", id)
			case "classification":
				outKey = fmt.Sprintf("runs/%d/output.npz", id)
			default:
				outKey = fmt.Sprintf("runs/%d/output.h5ad", id)
			}
		}
		var sb int64
		if outBytes.Valid {
			sb = outBytes.Int64
		}
		if _, err := tx.Exec(ctx, `
			INSERT INTO runs (id, sample_id, batch_id, batch_order, model, task, arguments, input, state, attempts, status, cells, request_bytes, output_bytes, wait_seconds, request_seconds, derive_seconds, artifact_generation, output_key, storage_bytes, error, created_at, finished_at)
			VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19,$20,$21,$22,$23)
			ON CONFLICT (id) DO UPDATE SET
				cells = EXCLUDED.cells, output_bytes = EXCLUDED.output_bytes,
				request_seconds = EXCLUDED.request_seconds, derive_seconds = EXCLUDED.derive_seconds,
				artifact_generation = EXCLUDED.artifact_generation, output_key = EXCLUDED.output_key`,
			id, sid, bPtr, boPtr, model, task, jsonOrEmpty(args, "{}"), jsonOrEmpty(inp, "{}"), st, attempts,
			stPtr, cPtr, rbPtr, obPtr, waitSec.Float64, rsPtr, dsPtr, gen, outKey, sb, errStr.String, parseTS(ca), parseTS(fa)); err != nil {
			return n, err
		}
		n++
	}
	return n, rows.Err()
}

func copyQueueUsersAndCounters(ctx context.Context, db *sql.DB, tx pgx.Tx) (int64, error) {
	var n int64
	if tableExists(db, "queue_users") {
		rows, err := db.QueryContext(ctx, `SELECT user_key, model, turn FROM queue_users`)
		if err != nil {
			return 0, err
		}
		for rows.Next() {
			var uk, turn int64
			var model string
			if err := rows.Scan(&uk, &model, &turn); err != nil {
				rows.Close()
				return n, err
			}
			if _, err := tx.Exec(ctx, `INSERT INTO queue_users (user_key, model, turn) VALUES ($1,$2,$3) ON CONFLICT (user_key, model) DO UPDATE SET turn = EXCLUDED.turn`, uk, model, turn); err != nil {
				rows.Close()
				return n, err
			}
			n++
		}
		rows.Close()
	}
	if tableExists(db, "counters") {
		rows, err := db.QueryContext(ctx, `SELECT name, value FROM counters`)
		if err == nil {
			for rows.Next() {
				var name string
				var val int64
				if rows.Scan(&name, &val) == nil {
					_, _ = tx.Exec(ctx, `INSERT INTO counters (name, value) VALUES ($1,$2) ON CONFLICT (name) DO UPDATE SET value = GREATEST(counters.value, EXCLUDED.value)`, name, val)
				}
			}
			rows.Close()
		}
	}
	return n, nil
}

func copyOAuthTables(ctx context.Context, db *sql.DB, tx pgx.Tx, counts map[string]int64) error {
	if tableExists(db, "oauth_clients") {
		rows, err := db.QueryContext(ctx, `SELECT client_id, kind, name, redirect_uris, secret_hash, created_at, fetched_at FROM oauth_clients`)
		if err != nil {
			return err
		}
		var n int64
		for rows.Next() {
			var cid, kind, name, uris string
			var sh []byte
			var ca, fa int64
			if err := rows.Scan(&cid, &kind, &name, &uris, &sh, &ca, &fa); err != nil {
				rows.Close()
				return err
			}
			if _, err := tx.Exec(ctx, `INSERT INTO oauth_clients (client_id, kind, name, redirect_uris, secret_hash, created_at, fetched_at) VALUES ($1,$2,$3,$4,$5,$6,$7) ON CONFLICT (client_id) DO NOTHING`,
				cid, kind, name, uris, sh, ca, fa); err != nil {
				rows.Close()
				return err
			}
			n++
		}
		rows.Close()
		counts["oauth_clients"] = n
	}
	if tableExists(db, "grants") {
		rows, err := db.QueryContext(ctx, `SELECT id, client_id, scope, user_id, user_label, created_at, last_used_at, revoked_at FROM grants`)
		if err != nil {
			return err
		}
		var n int64
		for rows.Next() {
			var id, cid, scope, ulabel string
			var uid, ca, lua int64
			var ra sql.NullInt64
			if err := rows.Scan(&id, &cid, &scope, &uid, &ulabel, &ca, &lua, &ra); err != nil {
				rows.Close()
				return err
			}
			var rPtr *int64
			if ra.Valid {
				rPtr = &ra.Int64
			}
			if _, err := tx.Exec(ctx, `INSERT INTO grants (id, client_id, scope, user_id, user_label, created_at, last_used_at, revoked_at) VALUES ($1,$2,$3,$4,$5,$6,$7,$8) ON CONFLICT (id) DO NOTHING`,
				id, cid, scope, uid, ulabel, ca, lua, rPtr); err != nil {
				rows.Close()
				return err
			}
			n++
		}
		rows.Close()
		counts["grants"] = n
	}
	if tableExists(db, "grant_tokens") {
		rows, err := db.QueryContext(ctx, `SELECT token_hash, grant_id, kind, expires_at, used_at FROM grant_tokens`)
		if err != nil {
			return err
		}
		var n int64
		for rows.Next() {
			var th []byte
			var gid, kind string
			var exp int64
			var used sql.NullInt64
			if err := rows.Scan(&th, &gid, &kind, &exp, &used); err != nil {
				rows.Close()
				return err
			}
			var uPtr *int64
			if used.Valid {
				uPtr = &used.Int64
			}
			if _, err := tx.Exec(ctx, `INSERT INTO grant_tokens (token_hash, grant_id, kind, expires_at, used_at) VALUES ($1,$2,$3,$4,$5) ON CONFLICT (token_hash) DO NOTHING`,
				th, gid, kind, exp, uPtr); err != nil {
				rows.Close()
				return err
			}
			n++
		}
		rows.Close()
		counts["grant_tokens"] = n
	}
	return nil
}

func verifyManifests(ctx context.Context, tx pgx.Tx, obj *storage.ObjectStore) error {
	// Verify every sample has columns/manifest.json and every done run/batch has manifest.json in GCS.
	sRows, err := tx.Query(ctx, `SELECT artifact_generation FROM samples WHERE artifact_generation <> ''`)
	if err != nil {
		return err
	}
	var sGens []string
	for sRows.Next() {
		var g string
		if err := sRows.Scan(&g); err == nil {
			sGens = append(sGens, g)
		}
	}
	sRows.Close()
	for _, g := range sGens {
		if _, err := obj.ReadSampleManifest(ctx, g); err != nil {
			return fmt.Errorf("missing sample manifest for %s: %w", g, err)
		}
	}

	gRows, err := tx.Query(ctx, `
		SELECT artifact_generation FROM runs WHERE state = 'done' AND artifact_generation <> ''
		UNION ALL
		SELECT artifact_generation FROM batches WHERE state = 'done' AND artifact_generation <> ''`)
	if err != nil {
		return err
	}
	var gens []string
	for gRows.Next() {
		var g string
		if err := gRows.Scan(&g); err == nil {
			gens = append(gens, g)
		}
	}
	gRows.Close()
	for _, g := range gens {
		if _, err := obj.ReadGenerationManifest(ctx, g); err != nil {
			return fmt.Errorf("missing generation manifest for %s: %w", g, err)
		}
	}
	return nil
}
