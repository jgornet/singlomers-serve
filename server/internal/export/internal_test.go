package export

import (
	"math"
	"testing"
	"time"
)

// SetLeaseTTL makes the reader lease short for 1 test.
func SetLeaseTTL(t *testing.T, ttl time.Duration) {
	old := leaseTTL
	leaseTTL = ttl
	t.Cleanup(func() { leaseTTL = old })
}

// FloatText gives the 3 text forms of a float32.
func FloatText(word uint32) [3]string {
	value := math.Float32frombits(word)
	return [3]string{string(appendFloat32(nil, value)), string(appendFixed(nil, value, 4)), string(appendFixed(nil, value, 6))}
}
