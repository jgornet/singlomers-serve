package httpapi

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/google/uuid"
	"github.com/jackc/pgx/v5"

	"github.com/jgornet/singlomers-serve/server/internal/sanity"
	"github.com/jgornet/singlomers-serve/server/internal/store"
)

func (s *HTTPServer) handleListDatasets(w http.ResponseWriter, r *http.Request) {
	rows, err := s.store.Pool().Query(r.Context(), `
		SELECT id, name, s3_uri, nfs_path, has_manifest, has_weights, state, created_at
		FROM datasets ORDER BY created_at DESC`)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	defer rows.Close()
	out := []map[string]any{}
	for rows.Next() {
		var id, name, s3URI, nfsPath, state string
		var hm, hw bool
		var ca time.Time
		if err := rows.Scan(&id, &name, &s3URI, &nfsPath, &hm, &hw, &state, &ca); err != nil {
			writeJSONError(w, http.StatusInternalServerError, err.Error())
			return
		}
		out = append(out, map[string]any{
			"id": id, "name": name, "s3_uri": s3URI, "nfs_path": nfsPath,
			"has_manifest": hm, "has_weights": hw, "state": state, "ready": state == "ready", "created_at": ca,
		})
	}
	writeJSON(w, http.StatusOK, map[string]any{"datasets": out})
}

func (s *HTTPServer) handleRegisterDataset(w http.ResponseWriter, r *http.Request) {
	var body struct {
		ID      string `json:"id"`
		Name    string `json:"name"`
		S3URI   string `json:"s3_uri"`
		NFSPath string `json:"nfs_path"`
	}
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid json")
		return
	}
	if s.cfg.DatasetsPrefix != "" && body.NFSPath != "" {
		if err := sanity.CheckLMDBDataset(s.cfg.DatasetsPrefix, body.NFSPath); err != nil {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
	}
	_, err := s.store.Pool().Exec(r.Context(), `
		INSERT INTO datasets (id, name, s3_uri, nfs_path, state)
		VALUES ($1, $2, $3, $4, 'ready')
		ON CONFLICT (id) DO UPDATE SET name = EXCLUDED.name, s3_uri = EXCLUDED.s3_uri, nfs_path = EXCLUDED.nfs_path, state = 'ready'`,
		body.ID, body.Name, body.S3URI, body.NFSPath)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusCreated, map[string]any{"id": body.ID, "state": "ready"})
}

func (s *HTTPServer) handleListClassifiers(w http.ResponseWriter, r *http.Request) {
	rows, err := s.store.Pool().Query(r.Context(), `
		SELECT id, name, source, base_model, hidden_size, classes, s3_uri, sha256, created_at
		FROM classifiers ORDER BY created_at DESC`)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	defer rows.Close()
	out := []map[string]any{}
	for rows.Next() {
		var id, name, source, s3URI, sha string
		var baseModel *string
		var hidden int
		var classesRaw []byte
		var ca time.Time
		if err := rows.Scan(&id, &name, &source, &baseModel, &hidden, &classesRaw, &s3URI, &sha, &ca); err != nil {
			writeJSONError(w, http.StatusInternalServerError, err.Error())
			return
		}
		var classes []string
		_ = json.Unmarshal(classesRaw, &classes)
		out = append(out, map[string]any{
			"id": id, "name": name, "source": source, "base_model": baseModel,
			"hidden_size": hidden, "classes": classes, "s3_uri": s3URI, "sha256": sha, "created_at": ca,
		})
	}
	writeJSON(w, http.StatusOK, map[string]any{"classifiers": out})
}

func (s *HTTPServer) handleUploadClassifier(w http.ResponseWriter, r *http.Request) {
	name := r.URL.Query().Get("name")
	if name == "" {
		name = "classifier.skops"
	}
	uploadID := uuid.New().String()
	stagingKey := "uri-staging/skops-" + uploadID
	if s.obj != nil {
		if err := s.obj.PutStream(r.Context(), s.obj.WasabiBucket(), stagingKey, r.Body, r.ContentLength, "application/octet-stream"); err != nil {
			writeJSONError(w, http.StatusBadGateway, err.Error())
			return
		}
	}
	specBytes, _ := json.Marshal(map[string]any{
		"name": name, "base_model": r.URL.Query().Get("base_model"), "staging_key": stagingKey,
		"allowed_reads": []store.AllowedRead{{Bucket: s.wasabiBucketName(), Key: stagingKey}},
	})
	job, _, err := s.store.EnqueueCPUJob(r.Context(), store.EnqueueCPUJobParams{
		Kind: "validate_skops", Lane: "interactive", RefType: "classifier", RefID: uploadID, Spec: specBytes,
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	s.wake()
	writeJSON(w, http.StatusAccepted, map[string]any{"job_id": job.ID.String(), "state": job.State})
}

func (s *HTTPServer) handleDeleteClassifier(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	tag, err := s.store.Pool().Exec(r.Context(), `DELETE FROM classifiers WHERE id = $1`, id)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	if tag.RowsAffected() == 0 {
		writeJSONError(w, http.StatusNotFound, "unknown classifier")
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"deleted": id})
}

// trainingJobSQL gives a training job as 1 JSON object: each column, and the ID of the classifier that the job made.
const trainingJobSQL = `
	SELECT to_jsonb(t) || jsonb_build_object('classifier_id',
	       (SELECT c.id FROM classifiers c WHERE c.job_id = t.id ORDER BY c.created_at DESC LIMIT 1))
	FROM training_jobs t `

func (s *HTTPServer) trainingJob(ctx context.Context, id int64) (json.RawMessage, error) {
	var raw json.RawMessage
	err := s.store.Pool().QueryRow(ctx, trainingJobSQL+`WHERE t.id = $1`, id).Scan(&raw)
	if errors.Is(err, pgx.ErrNoRows) {
		return nil, fmt.Errorf("%w: training job %d", store.ErrNotFound, id)
	}
	return raw, err
}

func (s *HTTPServer) handleListTraining(w http.ResponseWriter, r *http.Request) {
	rows, err := s.store.Pool().Query(r.Context(), trainingJobSQL+`ORDER BY t.id DESC`)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	out, err := pgx.CollectRows(rows, pgx.RowTo[json.RawMessage])
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"jobs": out})
}

var trainingRecipes = []string{"fine-tune", "als-finetune", "als-pretrain", "classifier-fit"}

func (s *HTTPServer) handleCreateTraining(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Name        string         `json:"name"`
		Recipe      string         `json:"recipe"`
		BaseModel   string         `json:"base_model"`
		BaseImage   string         `json:"base_image"`
		DatasetID   *string        `json:"dataset_id"`
		SampleIDs   []string       `json:"sample_ids"`
		Hyperparams map[string]any `json:"hyperparams"`
	}
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid json")
		return
	}
	body.Name = strings.TrimSpace(body.Name)
	switch {
	case !slices.Contains(trainingRecipes, body.Recipe):
		writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("unknown recipe %q. Allowed: %s", body.Recipe, strings.Join(trainingRecipes, ", ")))
		return
	case body.Name == "" || len([]rune(body.Name)) > 80:
		writeJSONError(w, http.StatusBadRequest, "name must be 1 to 80 characters")
		return
	}
	if body.SampleIDs == nil {
		body.SampleIDs = []string{}
	}
	if body.Hyperparams == nil {
		body.Hyperparams = map[string]any{}
	}
	if body.DatasetID != nil && *body.DatasetID == "" {
		body.DatasetID = nil
	}
	hpJSON, _ := json.Marshal(body.Hyperparams)
	if source := store.EmbeddingSourceOf(hpJSON); body.Recipe == "classifier-fit" && source != (store.EmbeddingSource{}) {
		if label, _ := body.Hyperparams["label_key"].(string); label == "" {
			writeJSONError(w, http.StatusBadRequest, "classifier-fit requires hyperparams.label_key")
			return
		}
		model, samples, err := s.store.CheckCPUFitSource(r.Context(), source)
		if err != nil {
			writeStoreError(w, err)
			return
		}
		body.SampleIDs, body.DatasetID = samples, nil
		if body.BaseModel == "" {
			body.BaseModel = model
		}
	}
	sidsJSON, _ := json.Marshal(body.SampleIDs)
	var actorID *int64
	if u := userFromCtx(r.Context()); u != nil {
		actorID = &u.ID
	}
	var id int64
	err := s.store.Pool().QueryRow(r.Context(), `
		INSERT INTO training_jobs (id, name, recipe, base_model, base_image, dataset_id, sample_ids, hyperparams, state, s3_prefix, created_by_user_id)
		SELECT n, $1, $2, $3, $4, $5, $6, $7, 'queued', 'training/' || n, $8
		FROM nextval(pg_get_serial_sequence('training_jobs', 'id')) AS n RETURNING id`,
		body.Name, body.Recipe, body.BaseModel, body.BaseImage, body.DatasetID, sidsJSON, hpJSON, actorID).Scan(&id)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	s.wake()
	job, err := s.trainingJob(r.Context(), id)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusCreated, job)
}

func (s *HTTPServer) handleCheckTraining(w http.ResponseWriter, r *http.Request) {
	var body struct {
		DatasetID string `json:"dataset_id"`
	}
	_ = json.NewDecoder(r.Body).Decode(&body)
	if body.DatasetID != "" && s.cfg.DatasetsPrefix != "" {
		var nfsPath string
		if err := s.store.Pool().QueryRow(r.Context(), `SELECT nfs_path FROM datasets WHERE id = $1`, body.DatasetID).Scan(&nfsPath); err != nil {
			writeJSONError(w, http.StatusNotFound, "unknown dataset")
			return
		}
		if err := sanity.CheckLMDBDataset(s.cfg.DatasetsPrefix, nfsPath); err != nil {
			writeJSON(w, http.StatusOK, map[string]any{"passed": false, "error": err.Error()})
			return
		}
	}
	writeJSON(w, http.StatusOK, map[string]any{"passed": true})
}

func (s *HTTPServer) handleGetTraining(w http.ResponseWriter, r *http.Request) {
	if job, ok := s.trainingJobOfPath(w, r); ok {
		writeJSON(w, http.StatusOK, job)
	}
}

func (s *HTTPServer) trainingJobOfPath(w http.ResponseWriter, r *http.Request) (json.RawMessage, bool) {
	id, err := strconv.ParseInt(r.PathValue("id"), 10, 64)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid training job id")
		return nil, false
	}
	job, err := s.trainingJob(r.Context(), id)
	if err != nil {
		writeStoreError(w, err)
		return nil, false
	}
	return job, true
}

func (s *HTTPServer) handleTrainingAgent(w http.ResponseWriter, r *http.Request) {
	raw, ok := s.trainingJobOfPath(w, r)
	if !ok {
		return
	}
	var job map[string]any
	if err := json.Unmarshal(raw, &job); err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, trainingDigest(job))
}

func (s *HTTPServer) handleCancelTraining(w http.ResponseWriter, r *http.Request) {
	id, err := strconv.ParseInt(r.PathValue("id"), 10, 64)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid training job id")
		return
	}
	tag, err := s.store.Pool().Exec(r.Context(), `
		UPDATE training_jobs SET state = 'cancelled', finished_at = now()
		WHERE id = $1 AND state NOT IN ('done', 'failed', 'cancelled')`, id)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	if tag.RowsAffected() == 1 {
		_, _ = s.store.Pool().Exec(r.Context(), `
			UPDATE cpu_jobs SET cancel_requested = TRUE, state = CASE WHEN state = 'queued' THEN 'cancelled' ELSE state END
			WHERE state IN ('queued','launching','running') AND ref_type = 'training_job' AND ref_id = $1`, strconv.FormatInt(id, 10))
		s.wake()
	}
	job, err := s.trainingJob(r.Context(), id)
	switch {
	case err != nil:
		writeStoreError(w, err)
	case tag.RowsAffected() == 0:
		writeJSONError(w, http.StatusConflict, fmt.Sprintf("training job %d is already at its end", id))
	default:
		writeJSON(w, http.StatusOK, job)
	}
}
