package transfer

import (
	"context"
	"crypto/rand"
	_ "embed"
	"encoding/json"
	"errors"
	"html/template"
	"io"
	"net/http"
	"time"

	"github.com/jgornet/singlomers-serve/server/internal/mcp/oauth"
	"github.com/jgornet/singlomers-serve/server/internal/mcp/webclient"
)

//go:embed upload.html
var uploadHTML string

var uploadPage = template.Must(template.New("upload").Parse(uploadHTML))

type uploadView struct {
	Ticket      oauth.Ticket
	Params      map[string]any
	Nonce       string
	ContentType string
	MaxGiB      string
	Minutes     int
}

// Handler serves the transfer routes. Each request to singlomers-web runs as the user of the ticket.
type Handler struct {
	Store      *oauth.Store
	Web        *webclient.Client       // Sign() sets the Host, the key and the user ID of the ticket
	StreamHTTP *http.Client            // 3600 s timeout, no buffering
	UploadSem  chan struct{}           // capacity 2
	Hash       func(raw string) []byte // HMAC-SHA256 with the ticket subkey
}

func writeJSONError(w http.ResponseWriter, status int, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]string{"error": msg})
}

// extractID reads the ID of a sample or a classifier from the answer of singlomers-web.
func extractID(raw []byte) string {
	var body struct {
		ID string `json:"id"`
	}
	_ = json.Unmarshal(raw, &body)
	return body.ID
}

// ServeUploadPut streams the body of a PUT to the upstream path of an upload ticket.
func (h *Handler) ServeUploadPut(w http.ResponseWriter, r *http.Request) {
	select {
	case h.UploadSem <- struct{}{}:
		defer func() { <-h.UploadSem }()
	default:
		w.Header().Set("Retry-After", "10")
		writeJSONError(w, http.StatusTooManyRequests, "2 uploads are already in progress; retry in 10 seconds")
		return
	}
	tkt, err := h.Store.ConsumeTicket(r.Context(), h.Hash(r.PathValue("ticket")), "up", time.Now())
	if err != nil {
		writeJSONError(w, http.StatusGone, "transfer ticket is invalid, expired, or already used")
		return
	}
	if r.ContentLength > tkt.MaxBytes {
		_ = h.Store.ReleaseTicket(context.WithoutCancel(r.Context()), tkt.ID)
		writeJSONError(w, http.StatusRequestEntityTooLarge, "the file is larger than the limit of this ticket")
		return
	}
	body := http.MaxBytesReader(w, r.Body, tkt.MaxBytes)
	req, err := http.NewRequestWithContext(r.Context(), http.MethodPut, h.Web.BaseURL+tkt.UpstreamPath, body)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	req.ContentLength = r.ContentLength
	h.Web.Sign(req, tkt.UserID)
	req.Header.Set("Content-Type", formatContentTypes[tkt.Format])
	req.Header.Set("X-Singlomers-Web", "1")
	resp, err := h.StreamHTTP.Do(req)
	if err != nil {
		// singlomers-web did not answer: the caller stopped, or the transport failed. The ticket is free again.
		_ = h.Store.ReleaseTicket(context.WithoutCancel(r.Context()), tkt.ID)
		var tooLarge *http.MaxBytesError
		if errors.As(err, &tooLarge) {
			writeJSONError(w, http.StatusRequestEntityTooLarge, "the file is larger than the limit of this ticket")
			return
		}
		writeJSONError(w, http.StatusBadGateway, "the upload stopped before singlomers.com answered: send the file again to the same URL")
		return
	}
	defer resp.Body.Close()
	if h.Web.Revoked(r.Context(), resp, tkt.UserID) {
		writeJSONError(w, http.StatusForbidden, webclient.ErrRevoked.Error())
		return
	}
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if resp.StatusCode == http.StatusAccepted {
		var accepted struct {
			JobID string `json:"job_id"`
		}
		if json.Unmarshal(raw, &accepted) == nil && accepted.JobID != "" {
			_ = h.Store.RecordTicketResultID(r.Context(), tkt.ID, "job:"+accepted.JobID)
		}
	} else if resp.StatusCode < 300 {
		_ = h.Store.RecordTicketResultID(r.Context(), tkt.ID, extractID(raw))
	}
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(resp.StatusCode)
	_, _ = w.Write(raw)
}

// ServeUploadGet shows the upload page of an active ticket. The page does not use the ticket: its PUT does.
func (h *Handler) ServeUploadGet(w http.ResponseWriter, r *http.Request) {
	tkt, err := h.Store.PeekTicket(r.Context(), h.Hash(r.PathValue("ticket")), "up", time.Now())
	if err != nil {
		writeJSONError(w, http.StatusGone, "transfer ticket is invalid, expired, or already used")
		return
	}
	var params map[string]any
	_ = json.Unmarshal([]byte(tkt.ParamsJSON), &params)
	nonce := rand.Text()
	hd := w.Header()
	hd.Set("Content-Type", "text/html; charset=utf-8")
	hd.Set("Cache-Control", "no-store")
	hd.Set("Referrer-Policy", "no-referrer")
	hd.Set("X-Frame-Options", "DENY")
	hd.Set("Content-Security-Policy",
		"default-src 'none'; style-src 'unsafe-inline'; connect-src 'self'; script-src 'nonce-"+nonce+"'; frame-ancestors 'none'")
	_ = uploadPage.Execute(w, uploadView{
		Ticket: tkt, Params: params, Nonce: nonce, ContentType: formatContentTypes[tkt.Format],
		MaxGiB:  formatSize(tkt.MaxBytes),
		Minutes: max(0, int(time.Until(tkt.ExpiresAt).Minutes())),
	})
}

func formatSize(n int64) string {
	if n >= 1<<30 {
		return template.HTMLEscapeString(trimFloat(float64(n)/(1<<30))) + " GiB"
	}
	return template.HTMLEscapeString(trimFloat(float64(n)/(1<<20))) + " MiB"
}

func trimFloat(v float64) string {
	b, _ := json.Marshal(float64(int(v*10)) / 10)
	return string(b)
}

// ServeDownloadGet uses a download ticket and streams the file of its upstream path as the user of the ticket.
func (h *Handler) ServeDownloadGet(w http.ResponseWriter, r *http.Request) {
	tkt, err := h.Store.ConsumeTicket(r.Context(), h.Hash(r.PathValue("ticket")), "down", time.Now())
	if err != nil {
		writeJSONError(w, http.StatusGone, "transfer ticket is invalid, expired, or already used")
		return
	}
	req, err := http.NewRequestWithContext(r.Context(), http.MethodGet, h.Web.BaseURL+tkt.UpstreamPath, nil)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	h.Web.Sign(req, tkt.UserID)
	resp, err := h.StreamHTTP.Do(req)
	if err != nil {
		writeJSONError(w, http.StatusBadGateway, "upstream download stream failed")
		return
	}
	defer resp.Body.Close()
	if h.Web.Revoked(r.Context(), resp, tkt.UserID) {
		writeJSONError(w, http.StatusForbidden, webclient.ErrRevoked.Error())
		return
	}
	for _, name := range []string{"Content-Type", "Content-Length"} {
		if v := resp.Header.Get(name); v != "" {
			w.Header().Set(name, v)
		}
	}
	disposition := resp.Header.Get("Content-Disposition") // singlomers-web names the file of a download
	if disposition == "" {
		disposition = "attachment"
	}
	w.Header().Set("Content-Disposition", disposition)
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(resp.StatusCode)
	_, _ = io.Copy(w, resp.Body) // a caller that stops gets a short file: the ticket is used, and a new one is needed
}
