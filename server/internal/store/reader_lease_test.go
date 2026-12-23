package store_test

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/jgornet/singlomers-serve/server/internal/pgtest"
	"github.com/jgornet/singlomers-serve/server/internal/store"
)

// T7: the renewal of a lease that a sweep removed is an error.
func TestReaderLeaseRenewal(t *testing.T) {
	pool, _ := pgtest.StartPool(t)
	st, ctx := store.New(pool, ""), context.Background()
	if err := st.Migrate(ctx); err != nil {
		t.Fatal(err)
	}
	lease, err := st.AcquireReaderLease(ctx, "run", "1", "g", time.Millisecond)
	if err != nil {
		t.Fatal(err)
	}
	if err := st.RenewReaderLease(ctx, lease.ID, time.Millisecond); err != nil {
		t.Errorf("a lease that is in the table: %v", err)
	}
	time.Sleep(20 * time.Millisecond)
	if n, err := st.PruneExpiredReaderLeases(ctx); err != nil || n != 1 {
		t.Fatalf("%d leases pruned, %v", n, err)
	}
	if err := st.RenewReaderLease(ctx, lease.ID, time.Minute); !errors.Is(err, store.ErrLeaseLost) {
		t.Errorf("a lease that is gone: %v", err)
	}
}
