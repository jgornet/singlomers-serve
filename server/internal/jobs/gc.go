package jobs

import (
	"context"
	"encoding/json"
	"fmt"
	"time"
)

// RunGenerationGC computes object-key reachability across every live generation's manifest.json
// (retaining inherited umap_1.bin/pca_1.bin/graph.npz keys across reclusters), active artifact_readers
// leases, cached annotated exports, and non-terminal cpu_jobs attempt prefixes + pinned inputs,
// deleting only unreachable objects older than 24 hours. Fails closed if any live manifest cannot be read.
func (c *JobController) RunGenerationGC(ctx context.Context, now time.Time) (int, error) {
	keepKeys := make(map[string]struct{})
	keepPrefixes := make(map[string]struct{})

	liveGens, err := c.store.ListLiveAndLeasedGenerations(ctx)
	if err != nil {
		return 0, err
	}
	for _, gen := range liveGens {
		keepPrefixes["gen/"+gen+"/"] = struct{}{}
		refs, err := c.obj.ReadAnyManifestReferencedKeys(ctx, gen)
		if err != nil {
			return 0, fmt.Errorf("gc fail-closed reading manifest for %s: %w", gen, err)
		}
		for _, k := range refs {
			keepKeys[k] = struct{}{}
		}
	}

	// Keep all attempt prefixes and pinned input generations of non-terminal cpu_jobs.
	rows, err := c.store.Pool().Query(ctx, `
		SELECT id, attempt, spec FROM cpu_jobs WHERE state IN ('queued', 'launching', 'running')`)
	if err != nil {
		return 0, err
	}
	pinned := make(map[string]struct{})
	for rows.Next() {
		var jid string
		var attempt int
		var specRaw []byte
		if err := rows.Scan(&jid, &attempt, &specRaw); err != nil {
			rows.Close()
			return 0, err
		}
		if attempt > 0 {
			keepPrefixes[fmt.Sprintf("gen/j%s-a%d/", jid, attempt)] = struct{}{}
			keepPrefixes[fmt.Sprintf("cpu-jobs/%s/a%d/", jid, attempt)] = struct{}{}
		}
		// Keep pinned generations referenced in spec.
		var env struct {
			PinnedGenerations []string `json:"pinned_generations"`
		}
		_ = json.Unmarshal(specRaw, &env)
		for _, p := range env.PinnedGenerations {
			if p != "" {
				pinned[p] = struct{}{}
			}
		}
	}
	rows.Close()
	if err := rows.Err(); err != nil {
		return 0, err
	}
	// A pinned generation can inherit files from an older one. A recluster of the run can replace it while the job runs.
	for gen := range pinned {
		keepPrefixes["gen/"+gen+"/"] = struct{}{}
		refs, err := c.obj.ReadAnyManifestReferencedKeys(ctx, gen)
		if err != nil {
			return 0, fmt.Errorf("gc fail-closed reading pinned manifest for %s: %w", gen, err)
		}
		for _, k := range refs {
			keepKeys[k] = struct{}{}
		}
	}

	return c.obj.DeleteUnreachableOlderThan(ctx, now.Add(-24*time.Hour), keepKeys, keepPrefixes)
}
