package leader_test

import (
	"context"
	"sync/atomic"
	"testing"
	"time"

	"github.com/jgornet/singlomers-serve/server/internal/leader"
	"github.com/jgornet/singlomers-serve/server/internal/pgtest"
)

func TestLeaderElectionAndHandover(t *testing.T) {
	pool, _ := pgtest.StartPool(t)
	e1 := leader.NewElector(pool)
	e2 := leader.NewElector(pool)

	ctx1, cancel1 := context.WithCancel(context.Background())
	ctx2, cancel2 := context.WithCancel(context.Background())
	defer cancel2()

	var leader1Started, leader2Started atomic.Bool
	var concurrentLeaders atomic.Int32
	var maxConcurrent atomic.Int32

	runLoop := func(flag *atomic.Bool) func(context.Context) {
		return func(ctx context.Context) {
			cur := concurrentLeaders.Add(1)
			for {
				prev := maxConcurrent.Load()
				if cur <= prev || maxConcurrent.CompareAndSwap(prev, cur) {
					break
				}
			}
			flag.Store(true)
			<-ctx.Done()
			concurrentLeaders.Add(-1)
		}
	}

	done1 := make(chan error, 1)
	go func() { done1 <- e1.RunAsLeader(ctx1, runLoop(&leader1Started)) }()

	deadline := time.Now().Add(3 * time.Second)
	for !leader1Started.Load() && time.Now().Before(deadline) {
		time.Sleep(20 * time.Millisecond)
	}
	if !leader1Started.Load() || !e1.IsLeader() {
		t.Fatal("e1 did not acquire leadership")
	}

	done2 := make(chan error, 1)
	go func() { done2 <- e2.RunAsLeader(ctx2, runLoop(&leader2Started)) }()
	time.Sleep(400 * time.Millisecond)
	if leader2Started.Load() || e2.IsLeader() {
		t.Fatal("e2 acquired leadership while e1 still held lock")
	}

	// Planned handover: cancel e1, verify e2 takes leadership cleanly within 1 s.
	cancel1()
	<-done1

	deadline = time.Now().Add(3 * time.Second)
	for !leader2Started.Load() && time.Now().Before(deadline) {
		time.Sleep(20 * time.Millisecond)
	}
	if !leader2Started.Load() || !e2.IsLeader() {
		t.Fatal("e2 did not take over leadership after e1 released")
	}
	if maxConcurrent.Load() != 1 {
		t.Fatalf("max concurrent leaders = %d, want 1", maxConcurrent.Load())
	}

	cancel2()
	<-done2
}
