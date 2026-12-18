package pgtest

import (
	"context"
	"fmt"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"

	"github.com/jackc/pgx/v5/pgxpool"
)

func findPGBin(name string) (string, error) {
	if p, err := exec.LookPath(name); err == nil {
		return p, nil
	}
	matches, _ := filepath.Glob("/usr/lib/postgresql/*/bin/" + name)
	if len(matches) > 0 {
		return matches[len(matches)-1], nil
	}
	return "", fmt.Errorf("%s not found in PATH or /usr/lib/postgresql", name)
}

func freePort(t *testing.T) int {
	t.Helper()
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("find free port: %v", err)
	}
	defer l.Close()
	return l.Addr().(*net.TCPAddr).Port
}

// StartPool launches an ephemeral local PostgreSQL instance (or connects to TEST_DATABASE_URL)
// and returns a ready pgxpool.Pool cleaned up automatically when t finishes.
func StartPool(t *testing.T) (*pgxpool.Pool, string) {
	t.Helper()
	if dsn := os.Getenv("TEST_DATABASE_URL"); dsn != "" {
		pool, err := pgxpool.New(context.Background(), dsn)
		if err != nil {
			t.Fatalf("connect TEST_DATABASE_URL: %v", err)
		}
		t.Cleanup(pool.Close)
		return pool, dsn
	}

	initdbBin, err := findPGBin("initdb")
	if err != nil {
		t.Fatalf("postgres initdb missing: %v", err)
	}
	pgctlBin, err := findPGBin("pg_ctl")
	if err != nil {
		t.Fatalf("postgres pg_ctl missing: %v", err)
	}

	dir := t.TempDir()
	dataDir := filepath.Join(dir, "data")
	sockDir := filepath.Join(dir, "sock")
	if err := os.MkdirAll(sockDir, 0o700); err != nil {
		t.Fatal(err)
	}
	logFile := filepath.Join(dir, "pg.log")

	cmd := exec.Command(initdbBin, "-D", dataDir, "-U", "postgres", "-A", "trust", "--no-locale", "-E", "UTF8")
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("initdb failed: %v\n%s", err, string(out))
	}

	port := freePort(t)
	opts := fmt.Sprintf("-h 127.0.0.1 -p %d -k %s -c fsync=off -c synchronous_commit=off -c full_page_writes=off", port, sockDir)
	startCmd := exec.Command(pgctlBin, "-D", dataDir, "-l", logFile, "-o", opts, "start")
	if out, err := startCmd.CombinedOutput(); err != nil {
		logBytes, _ := os.ReadFile(logFile)
		t.Fatalf("pg_ctl start failed: %v\n%s\n%s", err, string(out), string(logBytes))
	}

	t.Cleanup(func() {
		stopCmd := exec.Command(pgctlBin, "-D", dataDir, "-m", "immediate", "stop")
		_ = stopCmd.Run()
	})

	dsn := fmt.Sprintf("postgres://postgres@127.0.0.1:%d/postgres?sslmode=disable", port)
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	pool, err := pgxpool.New(ctx, dsn)
	if err != nil {
		t.Fatalf("pgxpool.New: %v", err)
	}
	t.Cleanup(pool.Close)

	deadline := time.Now().Add(8 * time.Second)
	for {
		if err := pool.Ping(ctx); err == nil {
			return pool, dsn
		}
		if time.Now().After(deadline) {
			logBytes, _ := os.ReadFile(logFile)
			t.Fatalf("postgres never became ready: %s", string(logBytes))
		}
		time.Sleep(50 * time.Millisecond)
	}
}
