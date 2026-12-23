package httpapi

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strconv"
	"time"

	"github.com/google/uuid"

	"github.com/jgornet/singlomers-serve/server/internal/export"
	"github.com/jgornet/singlomers-serve/server/internal/store"
)

const maxPreviewPoints = 4000

// previewPage is the number of samples whose previews are in memory at the same time. 422 samples of production have
// 41 MB of previews, and a server pod has 512 MiB.
const previewPage = 32

// handleListSamples reads the rows of all samples, then writes them with the previews of 1 page at a time. A preview
// stays the JSON text of PostgreSQL, cut to 4,000 points. compact=1 has no preview. No connection is held while the
// client reads.
func (s *HTTPServer) handleListSamples(w http.ResponseWriter, r *http.Request) {
	compact := r.URL.Query().Get("compact") == "1"
	rows, err := s.store.Pool().Query(r.Context(), `
		SELECT s.id, s.name, s.source, COALESCE(s.conversion, ''), s.bytes, s.cells, s.genes,
		       s.summary, s.storage_bytes, s.parent_sample_id, s.created_at, COUNT(r.id) AS run_count
		FROM samples s
		LEFT JOIN runs r ON r.sample_id = s.id
		GROUP BY s.id
		ORDER BY s.created_at DESC`)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	defer rows.Close()

	ids, out := []string{}, []map[string]any{}
	for rows.Next() {
		var id, name, source, conv string
		var bytesSz, storageBytes int64
		var cells, genes, runCount int
		var summaryRaw []byte
		var parentID *string
		var createdAt time.Time
		if err := rows.Scan(&id, &name, &source, &conv, &bytesSz, &cells, &genes,
			&summaryRaw, &storageBytes, &parentID, &createdAt, &runCount); err != nil {
			writeJSONError(w, http.StatusInternalServerError, err.Error())
			return
		}
		summary := map[string]any{}
		_ = json.Unmarshal(summaryRaw, &summary)
		delete(summary, "preview")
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
		ids, out = append(ids, id), append(out, item)
	}
	if err := rows.Err(); err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	if compact || len(out) == 0 {
		writeJSON(w, http.StatusOK, out)
		return
	}

	for from := 0; from < len(out); from += previewPage {
		to := min(from+previewPage, len(out))
		previews, err := s.samplePreviews(r.Context(), ids[from:to])
		if err != nil {
			if from == 0 {
				writeJSONError(w, http.StatusInternalServerError, err.Error())
				return
			}
			panic(http.ErrAbortHandler) // the status is sent: a broken connection is the only error that a client sees
		}
		if from == 0 {
			w.Header().Set("Content-Type", "application/json")
			w.Header().Set("Cache-Control", "no-store")
		}
		for i := from; i < to; i++ {
			if preview, ok := previews[ids[i]]; ok {
				out[i]["summary"].(map[string]any)["preview"] = preview
			}
			raw, err := json.Marshal(out[i])
			if err != nil {
				panic(http.ErrAbortHandler)
			}
			out[i] = nil
			lead := ","
			if i == 0 {
				lead = "["
			}
			if _, err := w.Write(append([]byte(lead), raw...)); err != nil {
				return
			}
		}
	}
	_, _ = w.Write([]byte("]\n"))
}

// samplePreviews returns the preview of each sample as JSON text, with no entry for a sample that has none.
func (s *HTTPServer) samplePreviews(ctx context.Context, ids []string) (map[string]json.RawMessage, error) {
	rows, err := s.store.Pool().Query(ctx, `
		SELECT id, CASE WHEN jsonb_array_length(preview) > $2
		                THEN jsonb_path_query_array(preview, '$[0 to $last]', jsonb_build_object('last', $2::int - 1))
		                ELSE preview END
		FROM samples WHERE id = ANY($1) AND jsonb_typeof(preview) = 'array'`, ids, maxPreviewPoints)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := make(map[string]json.RawMessage, len(ids))
	for rows.Next() {
		var id string
		var raw []byte
		if err := rows.Scan(&id, &raw); err != nil {
			return nil, err
		}
		out[id] = raw
	}
	return out, rows.Err()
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
	var gen, geneKey string
	if err := s.store.Pool().QueryRow(r.Context(), `
		SELECT artifact_generation, COALESCE(NULLIF($2, ''), NULLIF(summary->>'gene_key', ''), 'index')
		FROM samples WHERE id = $1`, r.PathValue("id"), r.URL.Query().Get("gene_key")).Scan(&gen, &geneKey); err != nil {
		writeJSONError(w, http.StatusNotFound, "unknown sample")
		return
	}
	man, err := s.obj.ReadSampleManifest(r.Context(), gen)
	if err != nil {
		writeJSONError(w, http.StatusNotFound, "manifest unavailable")
		return
	}
	genes, err := export.SampleGenes(man, geneKey)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("var has no column %q", geneKey))
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"gene_key": geneKey, "genes": genes})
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
