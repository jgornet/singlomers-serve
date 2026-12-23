package export

import (
	"encoding/json"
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

// LeaderboardStats gives the 4 statistics of a gene whose members all have the same baseline.
func LeaderboardStats(t *testing.T, model []json.RawMessage, baseline string) [4]string {
	row := leaderRow{model: model}
	for range model {
		row.baseline = append(row.baseline, json.RawMessage(baseline))
	}
	if err := row.score(); err != nil {
		t.Fatal(err)
	}
	return row.text
}

// ManyLabels reports a tally with 1 cell for each label.
func ManyLabels(labels []string) (Comparison, error) {
	t := tally{}
	for _, label := range labels {
		t[[2]string{label, label}] = 1
	}
	return t.report("names")
}
