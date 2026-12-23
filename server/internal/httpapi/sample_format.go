package httpapi

import (
	"encoding/json"
	"slices"
	"time"
)

// sampleColumns are the columns that sampleRow reads, from `samples s`. They have no preview.
const sampleColumns = `s.id, s.name, s.source, COALESCE(s.conversion, ''), s.bytes, s.cells, s.genes, s.summary,
	s.storage_bytes, s.parent_sample_id, s.preprocessing, s.artifact_generation, s.created_at,
	(SELECT COUNT(*) FROM runs r WHERE r.sample_id = s.id)`

type sampleRow struct {
	id, name, source, conversion, generation string
	bytes, storageBytes                      int64
	cells, genes, runs                       int
	summary, preprocessing                   []byte
	parentID                                 *string
	createdAt                                time.Time
}

// scan reads sampleColumns, and then `more` columns of the caller.
func (row *sampleRow) scan(from interface{ Scan(...any) error }, more ...any) error {
	return from.Scan(append([]any{&row.id, &row.name, &row.source, &row.conversion, &row.bytes, &row.cells, &row.genes,
		&row.summary, &row.storageBytes, &row.parentID, &row.preprocessing, &row.generation, &row.createdAt, &row.runs},
		more...)...)
}

// cp10kStates are the scales that a model takes, as CP10K_STATES of singlomers.data.scale.
var cp10kStates = []string{"log1p_cp10k", "log1p_cp10k_subset"}

// formatSampleRow is the Sample object of the UI and of the agent tools, as format_sample() of samples.py. It has no
// summary.preview: the caller adds it as JSON text.
func formatSampleRow(row sampleRow) map[string]any {
	summary := map[string]any{}
	_ = json.Unmarshal(row.summary, &summary)
	delete(summary, "preview")
	hasError := false
	checks, _ := summary["checks"].([]any)
	for _, item := range checks {
		check, ok := item.(map[string]any)
		if !ok {
			continue
		}
		if _, ok := check["code"]; !ok { // a row of before the sanity checks uses the key "check"
			check["code"] = check["check"]
		}
		hasError = hasError || check["level"] == "error"
	}
	scale, _ := summary["detected_scale"].(string)
	ready := slices.Contains(cp10kStates, scale) && !hasError
	return map[string]any{
		"id": row.id, "name": row.name, "source": row.source, "conversion": jsonOrNil([]byte(row.conversion)),
		"bytes": row.bytes, "cells": row.cells, "genes": row.genes,
		"ready_for_inference": ready, "needs_preprocess": !ready && !hasError,
		"summary": summary, "created_at": row.createdAt, "runs": row.runs,
		"parent_sample_id": row.parentID, "preprocessing": jsonOrNil(row.preprocessing),
		"storage_bytes": row.storageBytes, "artifact_generation": row.generation,
		"run_count": row.runs, // the old name of runs, for 1 release
	}
}

func jsonOrNil(raw []byte) any {
	if !json.Valid(raw) {
		return nil
	}
	return json.RawMessage(raw)
}
