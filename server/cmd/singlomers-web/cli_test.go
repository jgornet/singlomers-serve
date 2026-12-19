package main

import (
	"bytes"
	"context"
	"strings"
	"testing"

	"github.com/jgornet/singlomers-serve/server/internal/pgtest"
	"github.com/jgornet/singlomers-serve/server/internal/store"
)

func TestT18UsersAndDatasetRegisterCLI(t *testing.T) {
	pool, dsn := pgtest.StartPool(t)
	st := store.New(pool, "")
	if err := st.Migrate(context.Background()); err != nil {
		t.Fatal(err)
	}
	var uid int64
	if err := pool.QueryRow(context.Background(), `INSERT INTO users (provider, subject, login, email, name) VALUES ('github','99','jdoe','j@example.com','Jane') RETURNING id`).Scan(&uid); err != nil {
		t.Fatal(err)
	}
	getenv := func(k string) string {
		if k == "DATABASE_URL" {
			return dsn
		}
		return ""
	}

	var out, errBuf bytes.Buffer
	if err := run([]string{"users", "list"}, getenv, &out, &errBuf); err != nil {
		t.Fatalf("users list: %v (%s)", err, errBuf.String())
	}
	if !strings.Contains(out.String(), "jdoe") {
		t.Fatalf("users list missing jdoe: %s", out.String())
	}
	if err := run([]string{"users", "revoke", "--reason", "test", "1"}, getenv, &out, &errBuf); err != nil {
		t.Fatalf("users revoke: %v", err)
	}
	if err := run([]string{"users", "unrevoke", "1"}, getenv, &out, &errBuf); err != nil {
		t.Fatalf("users unrevoke: %v", err)
	}
	if err := run([]string{"users", "admin", "1"}, getenv, &out, &errBuf); err != nil {
		t.Fatalf("users admin: %v", err)
	}
	if err := run([]string{"dataset", "register", "--id", "ds1", "--name", "Atlas", "--s3-uri", "s3://b/ds1", "--nfs-path", "/mnt/cedana-csx/datasets/ds1"}, getenv, &out, &errBuf); err != nil {
		t.Fatalf("dataset register: %v", err)
	}
	var dsName string
	if err := pool.QueryRow(context.Background(), `SELECT name FROM datasets WHERE id = 'ds1'`).Scan(&dsName); err != nil || dsName != "Atlas" {
		t.Fatalf("dataset not persisted: %q err=%v", dsName, err)
	}
}
