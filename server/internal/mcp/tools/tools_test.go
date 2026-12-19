package tools

import "testing"

// T24: the page rules and the shell quoting.
func TestPageOfAndShellQuote(t *testing.T) {
	items := []int{1, 2, 3, 4, 5}
	zero, over, two := 0, 101, 2
	if _, err := pageOf(items, &zero, nil); err == nil {
		t.Error("limit 0 was accepted")
	}
	if _, err := pageOf(items, &over, nil); err == nil {
		t.Error("limit 101 was accepted")
	}
	if got, _ := pageOf(items, &two, &two); len(got) != 2 || got[0] != 3 {
		t.Errorf("page: %v", got)
	}
	if got, _ := pageOf(items, nil, &over); len(got) != 0 {
		t.Errorf("offset past the end: %v", got)
	}
	if got := shellQuote("a b'c$d"); got != `'a b'\''c$d'` {
		t.Errorf("quote: %s", got)
	}
}
