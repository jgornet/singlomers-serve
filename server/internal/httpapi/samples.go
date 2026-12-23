package httpapi

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"sync/atomic"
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
	rows, err := s.store.Pool().Query(r.Context(), `SELECT `+sampleColumns+` FROM samples s ORDER BY s.created_at DESC`)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	defer rows.Close()

	ids, out := []string{}, []map[string]any{}
	for rows.Next() {
		var row sampleRow
		if err := row.scan(rows); err != nil {
			writeJSONError(w, http.StatusInternalServerError, err.Error())
			return
		}
		ids, out = append(ids, row.id), append(out, formatSampleRow(row))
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

// The content types of an upload: 1 .h5ad file, or a Xenium archive.
var uploadTypes = map[string]bool{
	"application/x-hdf5": true, "application/zip": true, "application/x-tar": true, "application/gzip": true,
}

const (
	defaultMinCounts = 20
	maxMinCounts     = 1_000_000
)

// limitedUpload remembers that the client sent more than the limit. The S3 client replaces the error of a read.
type limitedUpload struct {
	io.ReadCloser
	exceeded atomic.Bool
}

func (u *limitedUpload) Read(p []byte) (int, error) {
	n, err := u.ReadCloser.Read(p)
	if limit := new(http.MaxBytesError); errors.As(err, &limit) {
		u.exceeded.Store(true)
	}
	return n, err
}

// storageFull answers 507 and gives true when the stored bytes are at the budget.
func (s *HTTPServer) storageFull(w http.ResponseWriter, r *http.Request) bool {
	used, err := s.store.TotalStorageBytes(r.Context())
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return true
	}
	if used >= s.cfg.MaxDataBytes {
		writeJSONError(w, http.StatusInsufficientStorage, fmt.Sprintf("storage budget %d bytes reached", s.cfg.MaxDataBytes))
		return true
	}
	return false
}

// handleUploadSample streams upload bytes directly into Wasabi staging and returns 202 Accepted with job_id.
func (s *HTTPServer) handleUploadSample(w http.ResponseWriter, r *http.Request) {
	contentType, _, _ := strings.Cut(r.Header.Get("Content-Type"), ";")
	contentType = strings.ToLower(strings.TrimSpace(contentType))
	if !uploadTypes[contentType] {
		writeJSONError(w, http.StatusUnsupportedMediaType,
			"the upload is an h5ad file (application/x-hdf5) or a Xenium archive (zip, tar, tar.gz)")
		return
	}
	minCounts := defaultMinCounts
	if text := r.URL.Query().Get("min_counts"); text != "" {
		n, err := strconv.Atoi(text)
		if err != nil || n < 0 || n > maxMinCounts {
			writeJSONError(w, http.StatusBadRequest, "min_counts is a whole number from 0 to 1,000,000")
			return
		}
		minCounts = n
	}
	tooLarge := fmt.Sprintf("the upload has more than %d bytes", s.cfg.MaxUploadBytes)
	if r.ContentLength > s.cfg.MaxUploadBytes {
		writeJSONError(w, http.StatusRequestEntityTooLarge, tooLarge)
		return
	}
	if s.storageFull(w, r) {
		return
	}
	name := r.URL.Query().Get("name")
	if name == "" {
		name = "sample.h5ad"
	}
	uploadID := uuid.New().String()
	stagingKey := "uri-staging/upload-" + uploadID
	if s.obj != nil {
		body := &limitedUpload{ReadCloser: http.MaxBytesReader(w, r.Body, s.cfg.MaxUploadBytes)}
		if err := s.obj.PutStream(r.Context(), s.obj.WasabiBucket(), stagingKey, body, r.ContentLength, contentType); err != nil {
			if body.exceeded.Load() {
				writeJSONError(w, http.StatusRequestEntityTooLarge, tooLarge)
				return
			}
			writeJSONError(w, http.StatusBadGateway, "failed to stream upload to Wasabi: "+err.Error())
			return
		}
	}
	spec, err := s.store.IngestSpec(store.IngestUpload{
		Name: name, StagingKey: stagingKey, ContentType: contentType, MinCounts: minCounts,
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	job, _, err := s.store.EnqueueCPUJob(r.Context(), store.EnqueueCPUJobParams{
		Kind: "ingest", Lane: "bulk", RefType: "sample", RefID: uploadID, Spec: spec,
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
	sample, err := s.readSample(r.Context(), r.PathValue("id"), r.URL.Query().Get("compact") != "1")
	if err != nil {
		writeJSONError(w, http.StatusNotFound, "unknown sample")
		return
	}
	writeJSON(w, http.StatusOK, sample)
}

// readSample is the Sample object of 1 row, with its preview if the caller wants it.
func (s *HTTPServer) readSample(ctx context.Context, id string, preview bool) (map[string]any, error) {
	var row sampleRow
	if err := row.scan(s.store.Pool().QueryRow(ctx, `SELECT `+sampleColumns+` FROM samples s WHERE s.id = $1`, id)); err != nil {
		return nil, err
	}
	out := formatSampleRow(row)
	if !preview {
		return out, nil
	}
	previews, err := s.samplePreviews(ctx, []string{id})
	if points, ok := previews[id]; ok {
		out["summary"].(map[string]any)["preview"] = points
	}
	return out, err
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

// handleSampleColumn serves `x`, `y`, `obs:<name>` and `gene:<id>` as bytes. For 1 release it also serves the older
// names: a bare obs name gives the stored bytes, and a gene position gives JSON.
func (s *HTTPServer) handleSampleColumn(w http.ResponseWriter, r *http.Request) {
	name := r.PathValue("name")
	var gen string
	var summary []byte
	if err := s.store.Pool().QueryRow(r.Context(), `
		SELECT artifact_generation, jsonb_build_object('obs', summary->'obs', 'coordinates', summary->'coordinates')
		FROM samples WHERE id = $1`, r.PathValue("id")).Scan(&gen, &summary); err != nil {
		writeJSONError(w, http.StatusNotFound, "unknown sample")
		return
	}
	man, err := s.obj.ReadSampleManifest(r.Context(), gen)
	if err != nil {
		writeJSONError(w, http.StatusNotFound, "manifest unavailable")
		return
	}
	raw, err := export.SampleColumn(r.Context(), s.obj, gen, man, summary, name, r.URL.Query().Get("coordinates_key"))
	if !errors.Is(err, export.ErrNoColumn) {
		writeColumn(w, raw, err)
		return
	}
	if entry, ok := man.Obs[name]; ok && name != "x" && name != "y" {
		raw, err := s.obj.GetBytes(r.Context(), s.obj.GCSBucket(), entry.Key)
		writeColumn(w, raw, err)
		return
	}
	if position, err := strconv.Atoi(name); err == nil {
		values, err := s.obj.ReadGeneColumn(r.Context(), gen, position)
		if err != nil {
			writeJSONError(w, http.StatusNotFound, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, values)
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
