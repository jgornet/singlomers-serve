package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"strconv"

	"github.com/jackc/pgx/v5/pgxpool"

	"github.com/jgornet/singlomers-serve/server/internal/store"
)

// runUsersCLI implements `singlomers-web users list|revoke|unrevoke|admin` against CloudNativePG.
func runUsersCLI(args []string, getenv func(string) string, stdout, stderr io.Writer) error {
	if len(args) == 0 {
		return fmt.Errorf("usage: singlomers-web users <list|revoke|unrevoke|admin> [flags]")
	}
	sub := args[0]
	fs := flag.NewFlagSet("users "+sub, flag.ContinueOnError)
	fs.SetOutput(stderr)
	dbURL := fs.String("database-url", getenv("DATABASE_URL"), "PostgreSQL connection string")
	reason := fs.String("reason", "", "revocation reason")
	off := fs.Bool("off", false, "remove admin privilege")
	if err := fs.Parse(args[1:]); err != nil {
		return err
	}
	ctx := context.Background()
	pool, err := pgxpool.New(ctx, *dbURL)
	if err != nil {
		return err
	}
	defer pool.Close()
	st := store.New(pool, "")
	if err := st.Migrate(ctx); err != nil {
		return err
	}

	switch sub {
	case "list":
		rows, err := pool.Query(ctx, `SELECT id, provider, login, COALESCE(email,''), is_admin, revoked FROM users ORDER BY id ASC`)
		if err != nil {
			return err
		}
		defer rows.Close()
		for rows.Next() {
			var id int64
			var prov, login, email string
			var admin, rev bool
			if err := rows.Scan(&id, &prov, &login, &email, &admin, &rev); err != nil {
				return err
			}
			fmt.Fprintf(stdout, "%d\t%s\t%s\t%s\tadmin=%v\trevoked=%v\n", id, prov, login, email, admin, rev)
		}
		return rows.Err()

	case "revoke":
		if fs.NArg() < 1 {
			return fmt.Errorf("revoke requires <user-id>")
		}
		id, err := strconv.ParseInt(fs.Arg(0), 10, 64)
		if err != nil {
			return err
		}
		if err := st.RevokeUserTx(ctx, id, *reason); err != nil {
			return err
		}
		fmt.Fprintf(stdout, "revoked user %d\n", id)
		return nil

	case "unrevoke":
		if fs.NArg() < 1 {
			return fmt.Errorf("unrevoke requires <user-id>")
		}
		id, err := strconv.ParseInt(fs.Arg(0), 10, 64)
		if err != nil {
			return err
		}
		tag, err := pool.Exec(ctx, `UPDATE users SET revoked = FALSE, revoked_reason = NULL, revoked_at = NULL WHERE id = $1`, id)
		if err != nil {
			return err
		}
		if tag.RowsAffected() == 0 {
			return store.ErrNotFound
		}
		fmt.Fprintf(stdout, "unrevoked user %d\n", id)
		return nil

	case "admin":
		if fs.NArg() < 1 {
			return fmt.Errorf("admin requires <user-id>")
		}
		id, err := strconv.ParseInt(fs.Arg(0), 10, 64)
		if err != nil {
			return err
		}
		tag, err := pool.Exec(ctx, `UPDATE users SET is_admin = $2 WHERE id = $1`, id, !*off)
		if err != nil {
			return err
		}
		if tag.RowsAffected() == 0 {
			return store.ErrNotFound
		}
		fmt.Fprintf(stdout, "updated admin=%v for user %d\n", !*off, id)
		return nil

	default:
		return fmt.Errorf("unknown users subcommand %q", sub)
	}
}
