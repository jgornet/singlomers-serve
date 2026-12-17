package httpserver

import (
	"net/http"
	"net/http/httptest"
	"testing"
)

// T24: the log hides a ticket, and the recorder passes Flush to the response.
func TestLogPathAndFlush(t *testing.T) {
	if got := logPath("/transfer/up/tkt_secret"); got != "/transfer/up/<ticket>" {
		t.Errorf("logPath: %s", got)
	}
	if got := logPath("/oauth/token"); got != "/oauth/token" {
		t.Errorf("logPath: %s", got)
	}
	rec := httptest.NewRecorder()
	r := &recorder{ResponseWriter: rec, status: http.StatusOK}
	if err := http.NewResponseController(r).Flush(); err != nil || !rec.Flushed {
		t.Errorf("flush: %v %v", err, rec.Flushed)
	}
}
