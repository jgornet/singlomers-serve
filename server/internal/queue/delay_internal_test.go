package queue

import (
	"errors"
	"testing"
	"time"

	"github.com/jgornet/singlomers-serve/server/internal/upstream"
)

func TestWakeDelay(t *testing.T) {
	for name, tc := range map[string]struct {
		err       error
		low, high time.Duration
		wait      bool
	}{
		"Retry-After":           {&upstream.UpstreamError{StatusCode: 503, RetryAfter: 30 * time.Second}, 30 * time.Second, 30 * time.Second, true},
		"429 with Retry-After":  {&upstream.UpstreamError{StatusCode: 429, RetryAfter: 5 * time.Second}, 5 * time.Second, 5 * time.Second, true},
		"below 1 s":             {&upstream.UpstreamError{StatusCode: 503, RetryAfter: time.Millisecond}, time.Second, time.Second, true},
		"above 60 s":            {&upstream.UpstreamError{StatusCode: 503, RetryAfter: time.Hour}, time.Minute, time.Minute, true},
		"capacity, no header":   {&upstream.UpstreamError{StatusCode: 503, Code: "capacity_unavailable"}, 12 * time.Second, 18 * time.Second, true},
		"503 of another reason": {&upstream.UpstreamError{StatusCode: 503}, 0, 0, false},
		"500 with Retry-After":  {&upstream.UpstreamError{StatusCode: 500, RetryAfter: time.Second}, 0, 0, false},
		"transport":             {errors.New("connection refused"), 0, 0, false},
	} {
		delay, wait := wakeDelay(tc.err)
		if wait != tc.wait || delay < tc.low || delay > tc.high {
			t.Errorf("%s: %s %v", name, delay, wait)
		}
	}
}
