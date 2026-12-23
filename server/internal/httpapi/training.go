package httpapi

import (
	"encoding/json"
	"net/http"
	"strconv"
	"time"

	"github.com/google/uuid"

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
			"has_manifest": hm, "has_weights": hw, "state": state, "created_at": ca,
		})
	}
	writeJSON(w, http.StatusOK, out)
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
	writeJSON(w, http.StatusOK, out)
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

func (s *HTTPServer) handleListTraining(w http.ResponseWriter, r *http.Request) {
	rows, err := s.store.Pool().Query(r.Context(), `
		SELECT id, name, recipe, base_model, state, created_at, finished_at
		FROM training_jobs ORDER BY id DESC`)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	defer rows.Close()
	out := []map[string]any{}
	for rows.Next() {
		var id int64
		var name, recipe, bm, state string
		var ca time.Time
		var fa *time.Time
		if err := rows.Scan(&id, &name, &recipe, &bm, &state, &ca, &fa); err != nil {
			writeJSONError(w, http.StatusInternalServerError, err.Error())
			return
		}
		out = append(out, map[string]any{
			"id": id, "name": name, "recipe": recipe, "base_model": bm, "state": state, "created_at": ca, "finished_at": fa,
		})
	}
	writeJSON(w, http.StatusOK, out)
}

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
	sidsJSON, _ := json.Marshal(body.SampleIDs)
	hpJSON, _ := json.Marshal(body.Hyperparams)
	var actorID *int64
	if u := userFromCtx(r.Context()); u != nil {
		actorID = &u.ID
	}
	var id int64
	err := s.store.Pool().QueryRow(r.Context(), `
		INSERT INTO training_jobs (name, recipe, base_model, base_image, dataset_id, sample_ids, hyperparams, state, s3_prefix, created_by_user_id)
		VALUES ($1, $2, $3, $4, $5, $6, $7, 'queued', '', $8) RETURNING id`,
		body.Name, body.Recipe, body.BaseModel, body.BaseImage, body.DatasetID, sidsJSON, hpJSON, actorID).Scan(&id)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	s.wake()
	writeJSON(w, http.StatusCreated, map[string]any{"id": id, "state": "queued"})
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
	id, err := strconv.ParseInt(r.PathValue("id"), 10, 64)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid training job id")
		return
	}
	var name, recipe, bm, state, errMsg string
	if err := s.store.Pool().QueryRow(r.Context(), `
		SELECT name, recipe, base_model, state, COALESCE(error,'') FROM training_jobs WHERE id = $1`, id).Scan(
		&name, &recipe, &bm, &state, &errMsg); err != nil {
		writeJSONError(w, http.StatusNotFound, "unknown training job")
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"id": id, "name": name, "recipe": recipe, "base_model": bm, "state": state, "error": errMsg,
	})
}

func (s *HTTPServer) handleCancelTraining(w http.ResponseWriter, r *http.Request) {
	id, err := strconv.ParseInt(r.PathValue("id"), 10, 64)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid training job id")
		return
	}
	_, _ = s.store.Pool().Exec(r.Context(), `UPDATE training_jobs SET state = 'cancelled', finished_at = now() WHERE id = $1`, id)
	_, _ = s.store.Pool().Exec(r.Context(), `
		UPDATE cpu_jobs SET cancel_requested = TRUE, state = CASE WHEN state = 'queued' THEN 'cancelled' ELSE state END
		WHERE state IN ('queued','launching','running') AND ref_type = 'training_job' AND ref_id = $1`, strconv.FormatInt(id, 10))
	s.wake()
	writeJSON(w, http.StatusOK, map[string]any{"id": id, "state": "cancelled"})
}
