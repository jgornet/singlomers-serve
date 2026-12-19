// Package httpserver serves singlomers-mcp: /healthz, the OAuth 2.1 routes, /mcp behind a bearer token, and
// the transfer routes (designs/agent-mcp.org, C21). Each other path is not a path of the sidecar: the
// HTTPRoute sends it to singlomers-web (open question 36).
package httpserver

import (
	"context"
	"errors"
	"log/slog"
	"net"
	"net/http"
	"slices"
	"strings"
	"time"

	"github.com/modelcontextprotocol/go-sdk/auth"
	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/jgornet/singlomers-serve/server/internal/mcp/oauth"
	"github.com/jgornet/singlomers-serve/server/internal/mcp/transfer"
)

// MaxMCPBody is the largest request body of /mcp.
const MaxMCPBody = 1 << 20

// Options configures Handler.
type Options struct {
	ReadServer, FullServer *mcp.Server
	Auth                   *oauth.Server
	Transfer               *transfer.Handler
	PingStore              func(context.Context) error
	Log                    *slog.Logger
}

// Handler returns the routes.
func Handler(o Options) http.Handler {
	if o.Log == nil {
		o.Log = slog.New(slog.DiscardHandler)
	}
	mux := http.NewServeMux()
	// The liveness probe and the GKE health check. It does not call singlomers-web (consideration 30).
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, r *http.Request) {
		ctx, cancel := context.WithTimeout(r.Context(), 2*time.Second)
		defer cancel()
		if err := o.PingStore(ctx); err != nil {
			http.Error(w, "unhealthy", http.StatusServiceUnavailable)
			return
		}
		_, _ = w.Write([]byte("ok\n"))
	})
	o.Auth.Register(mux)
	mcpStream := mcp.NewStreamableHTTPHandler(func(r *http.Request) *mcp.Server {
		if ti := auth.TokenInfoFromContext(r.Context()); ti != nil && slices.Contains(ti.Scopes, oauth.ScopeWrite) {
			return o.FullServer
		}
		return o.ReadServer
	}, &mcp.StreamableHTTPOptions{Stateless: true, JSONResponse: true, Logger: o.Log})
	timedMCP := http.TimeoutHandler(mcpStream, 65*time.Second, `{"error":"mcp request exceeded 65 s"}`)
	bearerOpts := &auth.RequireBearerTokenOptions{ResourceMetadataURL: o.Auth.ResourceMetadataURL()}
	protectedMCP := auth.RequireBearerToken(o.Auth.Verify, bearerOpts)(timedMCP)
	mux.Handle("POST /mcp", http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.ContentLength > MaxMCPBody {
			http.Error(w, "request body larger than 1 MiB", http.StatusRequestEntityTooLarge)
			return
		}
		r.Body = http.MaxBytesReader(w, r.Body, MaxMCPBody)
		protectedMCP.ServeHTTP(w, r)
	}))
	notAllowed := func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Allow", "POST")
		http.Error(w, "stateless MCP endpoint: use POST", http.StatusMethodNotAllowed)
	}
	mux.HandleFunc("GET /mcp", notAllowed)
	mux.HandleFunc("DELETE /mcp", notAllowed)
	mux.HandleFunc("GET /transfer/up/{ticket}", o.Transfer.ServeUploadGet)
	mux.HandleFunc("PUT /transfer/up/{ticket}", o.Transfer.ServeUploadPut)
	mux.HandleFunc("GET /transfer/down/{ticket}", o.Transfer.ServeDownloadGet)
	mux.HandleFunc("/", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusNotFound)
		_, _ = w.Write([]byte(`{"error":"not a path of singlomers-mcp"}`))
	})
	return logRequests(o.Log, mux)
}

// logPath hides the ticket of a transfer URL: a ticket is a capability, and a log is not a store for secrets.
func logPath(p string) string {
	for _, prefix := range []string{"/transfer/up/", "/transfer/down/"} {
		if strings.HasPrefix(p, prefix) {
			return prefix + "<ticket>"
		}
	}
	return p
}

type recorder struct {
	http.ResponseWriter
	status int
}

func (r *recorder) WriteHeader(s int) { r.status = s; r.ResponseWriter.WriteHeader(s) }

// Unwrap lets http.ResponseController flush through the recorder.
func (r *recorder) Unwrap() http.ResponseWriter { return r.ResponseWriter }

// Flush passes a flush to the response, for a long download.
func (r *recorder) Flush() {
	if f, ok := r.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

// logRequests logs each request without its query, which can hold a code, and without a ticket.
// It logs no header, so MCP_KEY and a bearer token are in no log line.
func logRequests(log *slog.Logger, next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		rec := &recorder{ResponseWriter: w, status: http.StatusOK}
		start := time.Now()
		next.ServeHTTP(rec, r)
		if r.URL.Path == "/healthz" && rec.status == http.StatusOK {
			return
		}
		log.Info("request", "method", r.Method, "path", logPath(r.URL.Path), "status", rec.status,
			"ms", time.Since(start).Milliseconds())
	})
}

// Serve runs the server on l until ctx ends, then waits up to 10 s for open requests.
func Serve(ctx context.Context, l net.Listener, h http.Handler) error {
	srv := &http.Server{Handler: h, ReadHeaderTimeout: 10 * time.Second, IdleTimeout: 60 * time.Second}
	done := make(chan error, 1)
	go func() { done <- srv.Serve(l) }()
	select {
	case err := <-done:
		return err
	case <-ctx.Done():
		sctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		if err := srv.Shutdown(sctx); err != nil {
			return err
		}
		if err := <-done; err != nil && !errors.Is(err, http.ErrServerClosed) {
			return err
		}
		return nil
	}
}
