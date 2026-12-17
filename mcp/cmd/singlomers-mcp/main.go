// Command singlomers-mcp is the OAuth 2.1 and MCP sidecar of singlomers-web (designs/agent-mcp.org).
package main

import (
	"context"
	"crypto/hmac"
	"crypto/sha256"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"syscall"
	"time"

	"github.com/jgornet/singlomers-serve/mcp/internal/config"
	"github.com/jgornet/singlomers-serve/mcp/internal/httpserver"
	"github.com/jgornet/singlomers-serve/mcp/internal/oauth"
	"github.com/jgornet/singlomers-serve/mcp/internal/server"
	"github.com/jgornet/singlomers-serve/mcp/internal/tools"
	"github.com/jgornet/singlomers-serve/mcp/internal/transfer"
	"github.com/jgornet/singlomers-serve/mcp/internal/webclient"
)

var version = "dev"

func main() {
	if err := run(os.Args[1:], os.Getenv, os.Stderr); err != nil {
		fmt.Fprintln(os.Stderr, "singlomers-mcp:", err)
		os.Exit(1)
	}
}

func run(args []string, getenv func(string) string, stderr io.Writer) error {
	fs := flag.NewFlagSet("singlomers-mcp", flag.ContinueOnError)
	fs.SetOutput(stderr)
	addr := fs.String("addr", ":8081", "listen address")
	logLevel := fs.String("log-level", "info", "debug, info, warn or error")
	showVersion := fs.Bool("version", false, "print the version")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *showVersion {
		fmt.Fprintln(stderr, version)
		return nil
	}
	var level slog.Level
	if err := level.UnmarshalText([]byte(*logLevel)); err != nil {
		return fmt.Errorf("--log-level: %w", err)
	}
	log := slog.New(slog.NewTextHandler(stderr, &slog.HandlerOptions{Level: level}))
	cfg, err := config.Load(getenv)
	if err != nil {
		return err
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	l, err := net.Listen("tcp", *addr)
	if err != nil {
		return err
	}
	return serve(ctx, cfg, l, log)
}

// handler builds the whole sidecar on a store. A test calls it with a temporary directory.
func handler(ctx context.Context, cfg config.Config, log *slog.Logger) (http.Handler, func() error, error) {
	if err := os.MkdirAll(cfg.DataDir, 0o700); err != nil {
		return nil, nil, err
	}
	st, err := oauth.Open(ctx, filepath.Join(cfg.DataDir, "oauth.db"))
	if err != nil {
		return nil, nil, err
	}
	// No proxy and no X-Forwarded-For: require_user needs a loopback peer (consideration 29).
	loopback := &http.Transport{Proxy: nil, MaxIdleConnsPerHost: 8, IdleConnTimeout: 90 * time.Second}
	web := &webclient.Client{BaseURL: cfg.UpstreamURL, PublicHost: cfg.PublicHost, MCPKey: cfg.MCPKey,
		HTTP: &http.Client{Transport: loopback, Timeout: 30 * time.Second}, OnRevoked: st.RevokeUser}
	ticketKey := oauth.Derive(cfg.ServerKey, "ticket")
	hash := func(raw string) []byte {
		m := hmac.New(sha256.New, ticketKey)
		m.Write([]byte(raw))
		return m.Sum(nil)
	}
	tickets := &transfer.Tickets{Store: st, Hash: hash, PublicURL: cfg.PublicURL}
	d := &server.Deps{Web: web, Tickets: tickets, Log: log}
	readServer, err := server.New(server.Options{Name: "singlomers-mcp", Version: version, ReadOnly: true}, d, tools.All())
	if err != nil {
		return nil, nil, err
	}
	fullServer, err := server.New(server.Options{Name: "singlomers-mcp", Version: version}, d, tools.All())
	if err != nil {
		return nil, nil, err
	}
	authSrv, err := oauth.New(oauth.Config{Issuer: cfg.PublicURL, ServerKey: cfg.ServerKey, Store: st, Web: web,
		AccessTTL: cfg.AccessTTL, RefreshTTL: cfg.RefreshTTL, Log: log})
	if err != nil {
		return nil, nil, err
	}
	th := &transfer.Handler{Store: st, Web: web, StreamHTTP: &http.Client{Transport: loopback, Timeout: 3600 * time.Second},
		UploadSem: make(chan struct{}, 2), Hash: hash}
	h := httpserver.Handler(httpserver.Options{ReadServer: readServer, FullServer: fullServer, Auth: authSrv, Transfer: th, PingStore: st.Ping, Log: log})
	go cleanup(ctx, st, log)
	return h, st.Close, nil
}

func serve(ctx context.Context, cfg config.Config, l net.Listener, log *slog.Logger) error {
	h, closeStore, err := handler(ctx, cfg, log)
	if err != nil {
		return err
	}
	defer closeStore()
	log.Info("singlomers-mcp listening", "addr", l.Addr().String(), "public", cfg.PublicURL, "upstream", cfg.UpstreamURL, "version", version)
	return httpserver.Serve(ctx, l, h)
}

// cleanup deletes expired requests, tokens and tickets once a day.
func cleanup(ctx context.Context, st *oauth.Store, log *slog.Logger) {
	tick := time.NewTicker(24 * time.Hour)
	defer tick.Stop()
	for {
		if n, err := st.Cleanup(ctx, time.Now()); err != nil {
			log.Warn("cleanup", "err", err)
		} else if n > 0 {
			log.Info("cleanup", "rows", n)
		}
		select {
		case <-ctx.Done():
			return
		case <-tick.C:
		}
	}
}
