package jobs

import (
	"context"
	"time"

	"github.com/google/uuid"

	"github.com/jgornet/singlomers-serve/server/internal/store"
)

type EventType string

const (
	EventStarted   EventType = "started"
	EventSucceeded EventType = "succeeded"
	EventFailed    EventType = "failed"
)

type JobEvent struct {
	JobID      uuid.UUID
	Attempt    int
	K8sJobName string
	Type       EventType
	StartedAt  time.Time
	Reason     string
}

type PendingAction int

const (
	PendingWait PendingAction = iota
	PendingStockoutRequeue
	PendingFailPermanent
)

type JobInspect struct {
	Exists           bool
	ContainerStarted *time.Time
	Succeeded        bool
	Failed           bool
	FailReason       string
	PendingAction    PendingAction
	PendingReason    string
}

type JobDispatcher interface {
	Launch(ctx context.Context, job store.CPUJob, specURL, signURL, signToken string) (string, error)
	Cancel(ctx context.Context, k8sName string) error
	Inspect(ctx context.Context, k8sName string, launchedAt, now time.Time) (JobInspect, error)
	Watch(ctx context.Context, onEvent func(JobEvent)) error
}

type KindPolicy struct {
	Lane            string
	MaxCrashAttempt int
	Deadline        time.Duration
	CPURequest      string
	CPULimit        string
	MemRequest      string
	MemLimit        string
	OwnsDomainState bool // false for recluster, batch_recluster, annotated, batch_annotated, dry_run, ingest, preprocess, validate_skops
}

var Policies = map[string]KindPolicy{
	"ingest":             {Lane: "bulk", MaxCrashAttempt: 2, Deadline: 1800 * time.Second, CPURequest: "3000m", CPULimit: "4000m", MemRequest: "12Gi", MemLimit: "16Gi"},
	"preprocess":         {Lane: "bulk", MaxCrashAttempt: 2, Deadline: 3600 * time.Second, CPURequest: "3000m", CPULimit: "4000m", MemRequest: "12Gi", MemLimit: "16Gi"},
	"preprocess_dry_run": {Lane: "interactive", MaxCrashAttempt: 1, Deadline: 600 * time.Second, CPURequest: "1500m", CPULimit: "4000m", MemRequest: "8Gi", MemLimit: "16Gi"},
	"derive_run":         {Lane: "run", MaxCrashAttempt: 2, Deadline: 1800 * time.Second, CPURequest: "1500m", CPULimit: "4000m", MemRequest: "4Gi", MemLimit: "8Gi", OwnsDomainState: true},
	"derive_batch":       {Lane: "bulk", MaxCrashAttempt: 2, Deadline: 3600 * time.Second, CPURequest: "3000m", CPULimit: "4000m", MemRequest: "12Gi", MemLimit: "16Gi", OwnsDomainState: true},
	"cpu_fit":            {Lane: "bulk", MaxCrashAttempt: 2, Deadline: 3600 * time.Second, CPURequest: "3000m", CPULimit: "4000m", MemRequest: "12Gi", MemLimit: "16Gi", OwnsDomainState: true},
	"build_request":      {Lane: "run", MaxCrashAttempt: 2, Deadline: 900 * time.Second, CPURequest: "1500m", CPULimit: "4000m", MemRequest: "4Gi", MemLimit: "8Gi", OwnsDomainState: true},
	"recluster":          {Lane: "interactive", MaxCrashAttempt: 2, Deadline: 600 * time.Second, CPURequest: "1500m", CPULimit: "4000m", MemRequest: "2Gi", MemLimit: "4Gi"},
	"batch_recluster":    {Lane: "interactive", MaxCrashAttempt: 2, Deadline: 900 * time.Second, CPURequest: "1500m", CPULimit: "4000m", MemRequest: "8Gi", MemLimit: "16Gi"},
	"annotated":          {Lane: "interactive", MaxCrashAttempt: 2, Deadline: 900 * time.Second, CPURequest: "1500m", CPULimit: "4000m", MemRequest: "2Gi", MemLimit: "4Gi"},
	"batch_annotated":    {Lane: "bulk", MaxCrashAttempt: 2, Deadline: 1800 * time.Second, CPURequest: "3000m", CPULimit: "4000m", MemRequest: "12Gi", MemLimit: "16Gi"},
	"validate_skops":     {Lane: "interactive", MaxCrashAttempt: 1, Deadline: 300 * time.Second, CPURequest: "1500m", CPULimit: "4000m", MemRequest: "2Gi", MemLimit: "4Gi"},
}

func PolicyFor(kind string) KindPolicy {
	if p, ok := Policies[kind]; ok {
		return p
	}
	return KindPolicy{Lane: "run", MaxCrashAttempt: 2, Deadline: 1800 * time.Second, CPURequest: "1500m", CPULimit: "4000m", MemRequest: "4Gi", MemLimit: "8Gi"}
}
