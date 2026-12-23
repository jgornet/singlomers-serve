package httpapi

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strconv"
	"time"

	"github.com/google/uuid"

	"github.com/jgornet/singlomers-serve/server/internal/store"
)

const maxPreviewPoints = 4000

// handleListSamples executes 1 PostgreSQL LEFT JOIN query, caps compact=0 previews at 4,000 points,
// and omits preview on compact=1.
func (s *HTTPServer) handleListSamples(w http.ResponseWriter, r *http.Request) {
	compact := r.URL.Query().Get("compact") == "1"
	rows, err := s.store.Pool().Query(r.Context(), `
		SELECT s.id, s.name, s.source, COALESCE(s.conversion, ''), s.bytes, s.cells, s.genes,
		       s.summary, CASE WHEN $1 THEN NULL ELSE s.preview END, s.artifact_generation,
		       s.storage_bytes, s.parent_sample_id, s.preprocessing, s.created_at,
		       COUNT(r.id) AS run_count
		FROM samples s
		LEFT JOIN runs r ON r.sample_id = s.id
		GROUP BY s.id
		ORDER BY s.created_at DESC`, compact)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	defer rows.Close()

	out := []map[string]any{}
	for rows.Next() {
		var id, name, source, conv, gen string
		var bytesSz, storageBytes int64
		var cells, genes, runCount int
		var summaryRaw, previewRaw, preprocRaw []byte
		var parentID *string
		var createdAt time.Time
		if err := rows.Scan(&id, &name, &source, &conv, &bytesSz, &cells, &genes,
			&summaryRaw, &previewRaw, &gen, &storageBytes, &parentID, &preprocRaw, &createdAt, &runCount); err != nil {
			writeJSONError(w, http.StatusInternalServerError, err.Error())
			return
		}
		summary := map[string]any{}
		_ = json.Unmarshal(summaryRaw, &summary)
		if !compact && len(previewRaw) > 0 {
			var pts []any
			if json.Unmarshal(previewRaw, &pts) == nil {
				if len(pts) > maxPreviewPoints {
					pts = pts[:maxPreviewPoints]
				}
				summary["preview"] = pts
			}
		} else {
			delete(summary, "preview")
		}
		item := map[string]any{
			"id": id, "name": name, "source": source, "bytes": bytesSz, "cells": cells, "genes": genes,
			"summary": summary, "storage_bytes": storageBytes, "run_count": runCount, "created_at": createdAt,
		}
		if conv != "" {
			item["conversion"] = conv
		}
		if parentID != nil {
			item["parent_sample_id"] = *parentID
		}
		out = append(out, item)
	}
	writeJSON(w, http.StatusOK, out)
}

// handleUploadSample streams upload bytes directly into Wasabi staging and returns 202 Accepted with job_id.
func (s *HTTPServer) handleUploadSample(w http.ResponseWriter, r *http.Request) {
	used, err := s.store.TotalStorageBytes(r.Context())
	if err == nil && used >= s.cfg.MaxDataBytes {
		writeJSONError(w, http.StatusInsufficientStorage, fmt.Sprintf("storage budget %d bytes reached", s.cfg.MaxDataBytes))
		return
	}
	name := r.URL.Query().Get("name")
	if name == "" {
		name = "sample.h5ad"
	}
	uploadID := uuid.New().String()
	stagingKey := "uri-staging/upload-" + uploadID
	if s.obj != nil {
		if err := s.obj.PutStream(r.Context(), s.obj.WasabiBucket(), stagingKey, r.Body, r.ContentLength, r.Header.Get("Content-Type")); err != nil {
			writeJSONError(w, http.StatusBadGateway, "failed to stream upload to Wasabi: "+err.Error())
			return
		}
	}
	specMap := map[string]any{
		"name":         name,
		"content_type": r.Header.Get("Content-Type"),
		"min_counts":   r.URL.Query().Get("min_counts"),
		"staging_key":  stagingKey,
		"allowed_reads": []store.AllowedRead{
			{Bucket: s.wasabiBucketName(), Key: stagingKey},
		},
	}
	specBytes, _ := json.Marshal(specMap)
	job, _, err := s.store.EnqueueCPUJob(r.Context(), store.EnqueueCPUJobParams{
		Kind: "ingest", Lane: "bulk", RefType: "sample", RefID: uploadID, Spec: specBytes,
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	s.wake()
	writeJSON(w, http.StatusAccepted, map[string]any{"job_id": job.ID.String(), "state": job.State})
}

func (s *HTTPServer) wasabiBucketName() string {
	if s.obj == nil {
		return "singlomers-gke"
	}
	return s.obj.WasabiBucket()
}

func (s *HTTPServer) gcsBucketName() string {
	if s.obj == nil {
		return "singlomers-gke-hot"
	}
	return s.obj.GCSBucket()
}

func (s *HTTPServer) handleGetSample(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	compact := r.URL.Query().Get("compact") == "1"
	var name, source, gen string
	var bytesSz, storageBytes int64
	var cells, genes int
	var summaryRaw, previewRaw []byte
	var createdAt time.Time
	err := s.store.Pool().QueryRow(r.Context(), `
		SELECT name, source, bytes, cells, genes, summary, CASE WHEN $2 THEN NULL ELSE preview END,
		       artifact_generation, storage_bytes, created_at
		FROM samples WHERE id = $1`, id, compact).Scan(
		&name, &source, &bytesSz, &cells, &genes, &summaryRaw, &previewRaw, &gen, &storageBytes, &createdAt)
	if err != nil {
		writeJSONError(w, http.StatusNotFound, "unknown sample")
		return
	}
	summary := map[string]any{}
	_ = json.Unmarshal(summaryRaw, &summary)
	if !compact && len(previewRaw) > 0 {
		var pts []any
		if json.Unmarshal(previewRaw, &pts) == nil {
			if len(pts) > maxPreviewPoints {
				pts = pts[:maxPreviewPoints]
			}
			summary["preview"] = pts
		}
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"id": id, "name": name, "source": source, "bytes": bytesSz, "cells": cells, "genes": genes,
		"summary": summary, "artifact_generation": gen, "storage_bytes": storageBytes, "created_at": createdAt,
	})
}

func (s *HTTPServer) handleDeleteSample(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	var gen string
	_ = s.store.Pool().QueryRow(r.Context(), `SELECT artifact_generation FROM samples WHERE id = $1`, id).Scan(&gen)

	k8sNames, err := s.store.DeleteSampleTx(r.Context(), id)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	// Delete Wasabi/GCS prefixes asynchronously so /live and HTTP stay under 5 ms.
	if s.obj != nil {
		go func(sampleID, sampleGen string) {
			ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
			defer cancel()
			_, _ = s.obj.DeletePrefix(ctx, s.obj.WasabiBucket(), "samples/"+sampleID+"/")
			if sampleGen != "" {
				_, _ = s.obj.DeletePrefix(ctx, s.obj.GCSBucket(), "gen/"+sampleGen+"/")
			}
		}(id, gen)
	}
	writeJSON(w, http.StatusOK, map[string]any{"deleted": id, "cancelled_jobs": k8sNames})
}

func (s *HTTPServer) handleDownloadSampleFile(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	if s.obj == nil {
		writeJSONError(w, http.StatusServiceUnavailable, "object store unavailable")
		return
	}
	u, err := s.obj.PresignDownload(r.Context(), "samples/"+id+"/sample.h5ad", 15*time.Minute)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	http.Redirect(w, r, u, http.StatusFound)
}

func (s *HTTPServer) handleSampleColumn(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	col := r.PathValue("name")
	var gen string
	if err := s.store.Pool().QueryRow(r.Context(), `SELECT artifact_generation FROM samples WHERE id = $1`, id).Scan(&gen); err != nil {
		writeJSONError(w, http.StatusNotFound, "unknown sample")
		return
	}
	man, err := s.obj.ReadSampleManifest(r.Context(), gen)
	if err != nil {
		writeJSONError(w, http.StatusNotFound, "manifest unavailable")
		return
	}
	if entry, ok := man.Obs[col]; ok {
		raw, err := s.obj.GetBytes(r.Context(), s.obj.GCSBucket(), entry.Key)
		if err != nil {
			writeJSONError(w, http.StatusNotFound, err.Error())
			return
		}
		w.Header().Set("Content-Type", "application/octet-stream")
		_, _ = w.Write(raw)
		return
	}
	if geneIdx, err := strconv.Atoi(col); err == nil {
		vals, err := s.obj.ReadGeneColumn(r.Context(), gen, geneIdx)
		if err != nil {
			writeJSONError(w, http.StatusNotFound, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, vals)
		return
	}
	writeJSONError(w, http.StatusNotFound, "unknown column")
}

func (s *HTTPServer) handleSampleGenes(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	geneKey := r.URL.Query().Get("gene_key")
	if geneKey == "" {
		geneKey = "index"
	}
	var gen string
	if err := s.store.Pool().QueryRow(r.Context(), `SELECT artifact_generation FROM samples WHERE id = $1`, id).Scan(&gen); err != nil {
		writeJSONError(w, http.StatusNotFound, "unknown sample")
		return
	}
	man, err := s.obj.ReadSampleManifest(r.Context(), gen)
	if err != nil {
		writeJSONError(w, http.StatusNotFound, "manifest unavailable")
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"gene_key": geneKey, "genes": man.Var[geneKey]})
}

func (s *HTTPServer) handlePreprocessSample(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	var body map[string]any
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid json")
		return
	}
	dryRun, _ := body["dry_run"].(bool)
	kind, lane := "preprocess", "bulk"
	if dryRun {
		kind, lane = "preprocess_dry_run", "interactive"
	}
	body["sample_id"] = id
	body["allowed_reads"] = []store.AllowedRead{{Bucket: s.wasabiBucketName(), Key: "samples/" + id + "/sample.h5ad"}}
	specBytes, _ := json.Marshal(body)
	job, _, err := s.store.EnqueueCPUJob(r.Context(), store.EnqueueCPUJobParams{
		Kind: kind, Lane: lane, RefType: "sample", RefID: id, Spec: specBytes,
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	s.wake()
	writeJSON(w, http.StatusAccepted, map[string]any{"job_id": job.ID.String(), "state": job.State})
}
