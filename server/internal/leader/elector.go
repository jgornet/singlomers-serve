package leader

import (
	"context"
	"sync/atomic"
	"time"

	"github.com/jackc/pgx/v5/pgxpool"
)

const DefaultLockKey int64 = 0x53494e474c4f4d45 // "SINGLOME"

type Elector struct {
	pool         *pgxpool.Pool
	lockKey      int64
	pollInterval time.Duration
	drainTimeout time.Duration
	isLeader     atomic.Bool
}

func NewElector(pool *pgxpool.Pool) *Elector {
	return &Elector{
		pool:         pool,
		lockKey:      DefaultLockKey,
		pollInterval: 250 * time.Millisecond,
		drainTimeout: 5 * time.Second,
	}
}

func (e *Elector) WithLockKey(key int64) *Elector {
	e.lockKey = key
	return e
}

func (e *Elector) IsLeader() bool {
	return e.isLeader.Load()
}

func (e *Elector) RunAsLeader(ctx context.Context, onLeader func(context.Context)) error {
	for ctx.Err() == nil {
		conn, err := e.pool.Acquire(ctx)
		if err != nil {
			if !sleepCtx(ctx, e.pollInterval) {
				return ctx.Err()
			}
			continue
		}

		var acquired bool
		err = conn.QueryRow(ctx, `SELECT pg_try_advisory_lock($1)`, e.lockKey).Scan(&acquired)
		if err != nil || !acquired {
			conn.Release()
			if !sleepCtx(ctx, e.pollInterval) {
				return ctx.Err()
			}
			continue
		}

		e.isLeader.Store(true)
		leaderCtx, cancel := context.WithCancel(ctx)
		done := make(chan struct{})
		go func() {
			defer close(done)
			onLeader(leaderCtx)
		}()

		<-ctx.Done()
		cancel()
		select {
		case <-done:
		case <-time.After(e.drainTimeout):
		}

		unlockCtx, uCancel := context.WithTimeout(context.Background(), 2*time.Second)
		_, _ = conn.Exec(unlockCtx, `SELECT pg_advisory_unlock($1)`, e.lockKey)
		uCancel()
		e.isLeader.Store(false)
		conn.Release()
		return ctx.Err()
	}
	return ctx.Err()
}

func sleepCtx(ctx context.Context, d time.Duration) bool {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return false
	case <-t.C:
		return true
	}
}
