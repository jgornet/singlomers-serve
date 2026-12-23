package store

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strconv"
	"strings"

	"github.com/jackc/pgx/v5"
)

// JobSpecVersion marks the specs that carry the database rows of a job. A worker has no access to the database.
const JobSpecVersion = 1

// Buckets are the 2 buckets that a job can read: Wasabi for samples and outputs, GCS for the gen/ prefixes.
type Buckets struct {
	GCS    string
	Wasabi string
}

// UseBuckets sets the buckets of the job specs. Call it 1 time, before the store is shared.
func (s *Store) UseBuckets(b Buckets) { s.buckets = b }

// Querier is a pool or a transaction.
type Querier interface {
	Query(ctx context.Context, sql string, args ...any) (pgx.Rows, error)
	QueryRow(ctx context.Context, sql string, args ...any) pgx.Row
}

// JobRun is the part of a runs row that the worker needs.
type JobRun struct {
	ID                 int64           `json:"id"`
	SampleID           string          `json:"sample_id"`
	BatchID            *int64          `json:"batch_id"`
	BatchOrder         *int            `json:"batch_order"`
	Model              string          `json:"model"`
	Task               string          `json:"task"`
	Arguments          json.RawMessage `json:"arguments"`
	Input              json.RawMessage `json:"input"`
	Form               json.RawMessage `json:"form"`
	State              string          `json:"state"`
	Attempts           int             `json:"attempts"`
	Status             *int            `json:"status"`
	Cells              *int            `json:"cells"`
	RequestBytes       *int64          `json:"request_bytes"`
	OutputBytes        *int64          `json:"output_bytes"`
	OutputKey          *string         `json:"output_key"`
	ArtifactGeneration string          `json:"artifact_generation"`
	ClassifierID       *string         `json:"classifier_id"`
	SanityReport       json.RawMessage `json:"sanity_report"`
	WaitSeconds        float64         `json:"wait_seconds"`
	RequestSeconds     *float64        `json:"request_seconds"`
	DeriveSeconds      *float64        `json:"derive_seconds"`
	CreatedAt          string          `json:"created_at"`
	FinishedAt         *string         `json:"finished_at"`
}

// JobSample is the part of a samples row that the worker needs.
type JobSample struct {
	ID                 string          `json:"id"`
	Name               string          `json:"name"`
	Source             string          `json:"source"`
	Conversion         *string         `json:"conversion"`
	Bytes              int64           `json:"bytes"`
	Cells              int             `json:"cells"`
	Genes              int             `json:"genes"`
	Summary            json.RawMessage `json:"summary"`
	ArtifactGeneration string          `json:"artifact_generation"`
	ParentSampleID     *string         `json:"parent_sample_id"`
	Preprocessing      json.RawMessage `json:"preprocessing"`
	CreatedAt          string          `json:"created_at"`
}

// JobClassifier is a classifiers row.
type JobClassifier struct {
	ID         string          `json:"id"`
	Name       string          `json:"name"`
	Source     string          `json:"source"`
	JobID      *int64          `json:"job_id"`
	BaseModel  *string         `json:"base_model"`
	HiddenSize int             `json:"hidden_size"`
	Classes    json.RawMessage `json:"classes"`
	S3URI      string          `json:"s3_uri"`
	SHA256     string          `json:"sha256"`
}

// JobBatch is the part of a batches row that the worker needs.
type JobBatch struct {
	ID                 int64           `json:"id"`
	Name               string          `json:"name"`
	Model              string          `json:"model"`
	Task               string          `json:"task"`
	ClassifierID       *string         `json:"classifier_id"`
	Arguments          json.RawMessage `json:"arguments"`
	State              string          `json:"state"`
	ArtifactGeneration string          `json:"artifact_generation"`
	CreatedAt          string          `json:"created_at"`
}

// JobMember is 1 run of a job with its sample and its classifier.
type JobMember struct {
	Run        JobRun         `json:"run"`
	Sample     JobSample      `json:"sample"`
	Classifier *JobClassifier `json:"classifier"`
}

// JobTraining is the part of a training_jobs row that the worker needs.
type JobTraining struct {
	ID          int64           `json:"id"`
	Name        string          `json:"name"`
	Recipe      string          `json:"recipe"`
	BaseModel   string          `json:"base_model"`
	Hyperparams json.RawMessage `json:"hyperparams"`
	S3Prefix    string          `json:"s3_prefix"`
}

type jobSpec struct {
	SpecVersion int `json:"spec_version"`
	JobSpecEnvelope

	RunID            int64          `json:"run_id,omitempty"`
	BatchID          int64          `json:"batch_id,omitempty"`
	TrainingJobID    int64          `json:"training_job_id,omitempty"`
	Run              *JobRun        `json:"run,omitempty"`
	Sample           *JobSample     `json:"sample,omitempty"`
	Classifier       *JobClassifier `json:"classifier,omitempty"`
	Batch            *JobBatch      `json:"batch,omitempty"`
	Members          []JobMember    `json:"members,omitempty"`
	Training         *JobTraining   `json:"training,omitempty"`
	OutputKey        string         `json:"output_key,omitempty"`
	Resolution       float64        `json:"resolution,omitempty"`
	PriorGeneration  string         `json:"prior_generation,omitempty"`
	RunGeneration    string         `json:"run_generation,omitempty"`
	BatchGeneration  string         `json:"batch_generation,omitempty"`
	DownloadDedupKey string         `json:"dedupe_key,omitempty"`

	Name          string     `json:"name,omitempty"`
	StagingKey    string     `json:"staging_key,omitempty"`
	ContentType   string     `json:"content_type,omitempty"`
	MinCounts     *int       `json:"min_counts,omitempty"`
	Parent        *JobSample `json:"parent,omitempty"`
	Payload       any        `json:"payload,omitempty"`
	VocabularyKey string     `json:"vocabulary_key,omitempty"`
	MaxNnz        int64      `json:"max_nnz,omitempty"`

	Samples   []JobSample `json:"samples,omitempty"`
	SampleIDs []string    `json:"sample_ids,omitempty"` // checkSampleDeleteConflicts reads it
}

func (b Buckets) read(s *jobSpec, key string) {
	s.AllowedReads = append(s.AllowedReads, AllowedRead{Bucket: b.Wasabi, Key: key})
}

// pin allows the reads below a generation and holds the generation against the garbage collector.
func (b Buckets) pin(s *jobSpec, generation string) {
	if generation == "" {
		return
	}
	s.AllowedReads = append(s.AllowedReads, AllowedRead{Bucket: b.GCS, Key: "gen/" + generation + "/", Prefix: true})
	s.PinnedGenerations = append(s.PinnedGenerations, generation)
}

func (b Buckets) finish(s jobSpec) (json.RawMessage, error) {
	if b.GCS == "" || b.Wasabi == "" {
		return nil, errors.New("job spec: the store has no bucket names")
	}
	s.SpecVersion = JobSpecVersion
	return json.Marshal(s)
}

// SampleObjectKey is the canonical upload of a sample on Wasabi.
func SampleObjectKey(sampleID string) string { return fmt.Sprintf("samples/%s/sample.h5ad", sampleID) }

// OutputObjectKey is the GPU output of a run on Wasabi. A run from before the Go server has no output_key.
func OutputObjectKey(runID int64, task string, outputKey *string) string {
	if outputKey != nil && *outputKey != "" {
		return *outputKey
	}
	ext := map[string]string{"embedding": "npy", "classification": "npz"}[task]
	if ext == "" {
		ext = "h5ad"
	}
	return fmt.Sprintf("runs/%d/output.%s", runID, ext)
}

func (r JobRun) outputObject() string { return OutputObjectKey(r.ID, r.Task, r.OutputKey) }

func (b Buckets) runSpec(m JobMember) jobSpec {
	s := jobSpec{RunID: m.Run.ID, Run: &m.Run, Sample: &m.Sample, Classifier: m.Classifier, OutputKey: m.Run.outputObject()}
	b.read(&s, SampleObjectKey(m.Run.SampleID))
	b.read(&s, s.OutputKey)
	return s
}

// BuildDeriveRunSpec reads the sample and the GPU output of 1 run.
func BuildDeriveRunSpec(b Buckets, m JobMember) (json.RawMessage, error) {
	return b.finish(b.runSpec(m))
}

// BuildReclusterSpec reads the generation of a done embedding run.
func BuildReclusterSpec(b Buckets, m JobMember, resolution float64) (json.RawMessage, error) {
	s := b.runSpec(m)
	s.Resolution, s.PriorGeneration = resolution, m.Run.ArtifactGeneration
	b.pin(&s, m.Run.ArtifactGeneration)
	return b.finish(s)
}

// BuildAnnotatedSpec reads the generation of a done run, and the generation of its batch when it has one.
func BuildAnnotatedSpec(b Buckets, m JobMember, batchGeneration, dedupeKey string) (json.RawMessage, error) {
	s := b.runSpec(m)
	s.RunGeneration, s.BatchGeneration, s.DownloadDedupKey = m.Run.ArtifactGeneration, batchGeneration, dedupeKey
	b.pin(&s, m.Run.ArtifactGeneration)
	b.pin(&s, batchGeneration)
	return b.finish(s)
}

func (b Buckets) batchSpec(batch JobBatch, members []JobMember) jobSpec {
	s := jobSpec{BatchID: batch.ID, Batch: &batch, Members: members}
	for _, m := range members {
		b.read(&s, SampleObjectKey(m.Run.SampleID))
		b.read(&s, m.Run.outputObject())
		b.pin(&s, m.Run.ArtifactGeneration)
	}
	return s
}

// BuildDeriveBatchSpec reads the samples, the outputs and the generations of the done members in batch order.
func BuildDeriveBatchSpec(b Buckets, batch JobBatch, members []JobMember) (json.RawMessage, error) {
	return b.finish(b.batchSpec(batch, members))
}

// BuildBatchReclusterSpec reads the generation of a done embedding batch.
func BuildBatchReclusterSpec(b Buckets, batch JobBatch, resolution float64) (json.RawMessage, error) {
	s := jobSpec{BatchID: batch.ID, Batch: &batch, Resolution: resolution, PriorGeneration: batch.ArtifactGeneration}
	b.pin(&s, batch.ArtifactGeneration)
	return b.finish(s)
}

// BuildBatchAnnotatedSpec reads the generation of a done batch and all that BuildDeriveBatchSpec reads.
func BuildBatchAnnotatedSpec(b Buckets, batch JobBatch, members []JobMember, dedupeKey string) (json.RawMessage, error) {
	s := b.batchSpec(batch, members)
	s.BatchGeneration, s.DownloadDedupKey = batch.ArtifactGeneration, dedupeKey
	b.pin(&s, batch.ArtifactGeneration)
	return b.finish(s)
}

// BuildCPUFitSpec reads the samples and the embedding outputs of the source run, or of the source batch in its order.
func BuildCPUFitSpec(b Buckets, job JobTraining, members []JobMember) (json.RawMessage, error) {
	s := jobSpec{TrainingJobID: job.ID, Training: &job, Members: members}
	for _, m := range members {
		b.read(&s, SampleObjectKey(m.Run.SampleID))
		b.read(&s, m.Run.outputObject())
	}
	return b.finish(s)
}

// IngestUpload is an upload in the staging prefix. MinCounts applies to a Xenium archive only.
type IngestUpload struct {
	Name        string
	StagingKey  string
	ContentType string
	MinCounts   int
}

// BuildIngestSpec reads the staged upload.
func BuildIngestSpec(b Buckets, u IngestUpload) (json.RawMessage, error) {
	s := jobSpec{Name: u.Name, StagingKey: u.StagingKey, ContentType: u.ContentType, MinCounts: &u.MinCounts}
	b.read(&s, u.StagingKey)
	return b.finish(s)
}

// BuildPreprocessSpec reads the file of a raw sample. vocabularyKey is the config.json of a trained target model, or
// "". payload has the checked fields of the request and nothing else of the client. maxNnz is the limit of the matrix.
func BuildPreprocessSpec(b Buckets, parent JobSample, payload any, vocabularyKey string, maxNnz int64) (json.RawMessage, error) {
	s := jobSpec{Parent: &parent, Payload: payload, VocabularyKey: vocabularyKey, MaxNnz: maxNnz}
	b.read(&s, SampleObjectKey(parent.ID))
	if vocabularyKey != "" {
		b.read(&s, vocabularyKey)
	}
	return b.finish(s)
}

// BuildTrainingInputsSpec reads the file of each sample of a GPU training job.
func BuildTrainingInputsSpec(b Buckets, job JobTraining, samples []JobSample) (json.RawMessage, error) {
	s := jobSpec{TrainingJobID: job.ID, Training: &job, Samples: samples}
	for _, sample := range samples {
		s.SampleIDs = append(s.SampleIDs, sample.ID)
		b.read(&s, SampleObjectKey(sample.ID))
	}
	return b.finish(s)
}

const jobMemberSQL = `
	SELECT to_jsonb(r), to_jsonb(s), to_jsonb(c)
	FROM runs r JOIN samples s ON s.id = r.sample_id LEFT JOIN classifiers c ON c.id = r.classifier_id `

func scanJobMember(row pgx.Row) (JobMember, error) {
	var m JobMember
	var run, sample, classifier []byte
	if err := row.Scan(&run, &sample, &classifier); err != nil {
		return m, err
	}
	if classifier != nil {
		m.Classifier = new(JobClassifier)
		if err := json.Unmarshal(classifier, m.Classifier); err != nil {
			return m, err
		}
	}
	return m, errors.Join(json.Unmarshal(run, &m.Run), json.Unmarshal(sample, &m.Sample))
}

// LoadJobMember reads 1 run with its sample and its classifier. ErrNotFound for an unknown run.
func LoadJobMember(ctx context.Context, q Querier, runID int64) (JobMember, error) {
	m, err := scanJobMember(q.QueryRow(ctx, jobMemberSQL+`WHERE r.id = $1`, runID))
	if errors.Is(err, pgx.ErrNoRows) {
		return m, fmt.Errorf("%w: run %d", ErrNotFound, runID)
	}
	return m, err
}

// lockJobSamples reads samples with no preview, each 1 time in the order of ids. It locks the rows to the end of the
// transaction, so a delete waits. ErrNotFound for an unknown sample.
func lockJobSamples(ctx context.Context, tx pgx.Tx, ids ...string) ([]JobSample, error) {
	rows, err := tx.Query(ctx, `
		SELECT to_jsonb(s) - 'preview' FROM samples s WHERE id = ANY($1) ORDER BY id FOR NO KEY UPDATE`, ids)
	if err != nil {
		return nil, err
	}
	found, err := pgx.CollectRows(rows, func(row pgx.CollectableRow) (JobSample, error) {
		var raw []byte
		var sample JobSample
		return sample, errors.Join(row.Scan(&raw), json.Unmarshal(raw, &sample))
	})
	if err != nil {
		return nil, err
	}
	byID := make(map[string]JobSample, len(found))
	for _, sample := range found {
		byID[sample.ID] = sample
	}
	out := make([]JobSample, 0, len(ids))
	seen := make(map[string]bool, len(ids))
	for _, id := range ids {
		sample, ok := byID[id]
		if !ok {
			return nil, fmt.Errorf("%w: sample %s", ErrNotFound, id)
		}
		if !seen[id] {
			seen[id] = true
			out = append(out, sample)
		}
	}
	return out, nil
}

// LoadDoneMembers reads the done runs of a batch in batch order.
func LoadDoneMembers(ctx context.Context, q Querier, batchID int64) ([]JobMember, error) {
	rows, err := q.Query(ctx, jobMemberSQL+`WHERE r.batch_id = $1 AND r.state = 'done' ORDER BY r.batch_order, r.id`, batchID)
	if err != nil {
		return nil, err
	}
	return pgx.CollectRows(rows, func(row pgx.CollectableRow) (JobMember, error) { return scanJobMember(row) })
}

// LoadJobBatch reads 1 batch. ErrNotFound for an unknown batch.
func LoadJobBatch(ctx context.Context, q Querier, batchID int64) (JobBatch, error) {
	var b JobBatch
	var raw []byte
	err := q.QueryRow(ctx, `SELECT to_jsonb(b) FROM batches b WHERE id = $1`, batchID).Scan(&raw)
	if errors.Is(err, pgx.ErrNoRows) {
		return b, fmt.Errorf("%w: batch %d", ErrNotFound, batchID)
	}
	if err != nil {
		return b, err
	}
	return b, json.Unmarshal(raw, &b)
}

// checkResolution gives ErrInvalid for a Leiden resolution that the worker refuses.
func checkResolution(resolution float64) error {
	if !(resolution >= 0.1 && resolution <= 5) {
		return fmt.Errorf("%w: the resolution is a number from 0.1 to 5", ErrInvalid)
	}
	return nil
}

func doneEmbedding(kind string, id int64, task, state, generation string) error {
	if task != "embedding" || state != "done" || generation == "" {
		return fmt.Errorf("%w: %s %d is not a done embedding %s", ErrConflict, kind, id, kind)
	}
	return nil
}

// ReclusterSpec builds the spec of a recluster job of a done embedding run.
func (s *Store) ReclusterSpec(ctx context.Context, runID int64, resolution float64) (json.RawMessage, error) {
	if err := checkResolution(resolution); err != nil {
		return nil, err
	}
	m, err := LoadJobMember(ctx, s.pool, runID)
	if err != nil {
		return nil, err
	}
	if err := doneEmbedding("run", runID, m.Run.Task, m.Run.State, m.Run.ArtifactGeneration); err != nil {
		return nil, err
	}
	return BuildReclusterSpec(s.buckets, m, resolution)
}

// AnnotatedSpec builds the spec of an annotated download of a done run.
func (s *Store) AnnotatedSpec(ctx context.Context, runID int64, batchGeneration, dedupeKey string) (json.RawMessage, error) {
	m, err := LoadJobMember(ctx, s.pool, runID)
	if err != nil {
		return nil, err
	}
	if m.Run.State != "done" || m.Run.ArtifactGeneration == "" {
		return nil, fmt.Errorf("%w: run %d is %s, not done", ErrConflict, runID, m.Run.State)
	}
	return BuildAnnotatedSpec(s.buckets, m, batchGeneration, dedupeKey)
}

func (s *Store) deriveRunSpec(ctx context.Context, q Querier, runID int64) (json.RawMessage, error) {
	m, err := LoadJobMember(ctx, q, runID)
	if err != nil {
		return nil, err
	}
	return BuildDeriveRunSpec(s.buckets, m)
}

// DeriveBatchSpec builds the spec of the cohort derivation from the done members of a batch.
func (s *Store) DeriveBatchSpec(ctx context.Context, q Querier, batchID int64) (json.RawMessage, error) {
	batch, err := LoadJobBatch(ctx, q, batchID)
	if err != nil {
		return nil, err
	}
	members, err := LoadDoneMembers(ctx, q, batchID)
	if err != nil {
		return nil, err
	}
	if len(members) == 0 {
		return nil, fmt.Errorf("%w: batch %d has no done run", ErrConflict, batchID)
	}
	return BuildDeriveBatchSpec(s.buckets, batch, members)
}

// BatchReclusterSpec builds the spec of a recluster job of a done embedding batch.
func (s *Store) BatchReclusterSpec(ctx context.Context, batchID int64, resolution float64) (json.RawMessage, error) {
	if err := checkResolution(resolution); err != nil {
		return nil, err
	}
	batch, err := LoadJobBatch(ctx, s.pool, batchID)
	if err != nil {
		return nil, err
	}
	if err := doneEmbedding("batch", batchID, batch.Task, batch.State, batch.ArtifactGeneration); err != nil {
		return nil, err
	}
	return BuildBatchReclusterSpec(s.buckets, batch, resolution)
}

// BatchAnnotatedSpec builds the spec of the annotated archive of a done batch.
func (s *Store) BatchAnnotatedSpec(ctx context.Context, batchID int64, dedupeKey string) (json.RawMessage, error) {
	batch, err := LoadJobBatch(ctx, s.pool, batchID)
	if err != nil {
		return nil, err
	}
	if batch.State != "done" || batch.ArtifactGeneration == "" {
		return nil, fmt.Errorf("%w: batch %d is %s, not done", ErrConflict, batchID, batch.State)
	}
	members, err := LoadDoneMembers(ctx, s.pool, batchID)
	if err != nil {
		return nil, err
	}
	return BuildBatchAnnotatedSpec(s.buckets, batch, members, dedupeKey)
}

func loadJobTraining(ctx context.Context, q Querier, id int64) (JobTraining, error) {
	var job JobTraining
	var raw []byte
	err := q.QueryRow(ctx, `SELECT to_jsonb(t) FROM training_jobs t WHERE id = $1`, id).Scan(&raw)
	if errors.Is(err, pgx.ErrNoRows) {
		return job, fmt.Errorf("%w: training job %d", ErrNotFound, id)
	}
	if err != nil {
		return job, err
	}
	return job, json.Unmarshal(raw, &job)
}

// EnqueueTrainingInputs starts the build_request job of a GPU training job. It locks the samples and inserts the job in
// 1 transaction, so a delete of a sample gives ErrConflict, or this call gives ErrNotFound for the sample.
func (s *Store) EnqueueTrainingInputs(ctx context.Context, trainingID int64, sampleIDs []string) error {
	tx, err := s.pool.Begin(ctx)
	if err != nil {
		return err
	}
	defer tx.Rollback(ctx)
	job, err := loadJobTraining(ctx, tx, trainingID)
	if err != nil {
		return err
	}
	samples, err := lockJobSamples(ctx, tx, sampleIDs...)
	if err != nil {
		return err
	}
	spec, err := BuildTrainingInputsSpec(s.buckets, job, samples)
	if err != nil {
		return err
	}
	if _, _, err := s.EnqueueCPUJobTx(ctx, tx, EnqueueCPUJobParams{
		Kind: "build_request", Lane: "run", RefType: "training_job", RefID: strconv.FormatInt(trainingID, 10), Spec: spec,
	}); err != nil {
		return err
	}
	return tx.Commit(ctx)
}

// CPUFitSpec builds the spec of a CPU classifier fit from the source in the hyperparameters of the training job:
// embedding_batch_id for a batch, or embedding_run_id for a run.
func (s *Store) CPUFitSpec(ctx context.Context, trainingID int64) (json.RawMessage, error) {
	job, err := loadJobTraining(ctx, s.pool, trainingID)
	if err != nil {
		return nil, err
	}
	source := EmbeddingSourceOf(job.Hyperparams)
	var members []JobMember
	switch {
	case source.BatchID != 0:
		members, err = LoadDoneMembers(ctx, s.pool, source.BatchID)
	case source.RunID != 0:
		var m JobMember
		m, err = LoadJobMember(ctx, s.pool, source.RunID)
		members = []JobMember{m}
	}
	if err != nil {
		return nil, err
	}
	for _, m := range members {
		if m.Run.Task != "embedding" || m.Run.State != "done" {
			return nil, fmt.Errorf("%w: run %d is not a done embedding run", ErrConflict, m.Run.ID)
		}
	}
	if len(members) == 0 {
		return nil, fmt.Errorf("%w: training job %d has no done embedding run as its source", ErrConflict, trainingID)
	}
	return BuildCPUFitSpec(s.buckets, job, members)
}

// EmbeddingSource names the embeddings that a CPU classifier fit reuses. The zero value means a GPU fit.
type EmbeddingSource struct {
	RunID   int64 `json:"embedding_run_id"`
	BatchID int64 `json:"embedding_batch_id"`
}

// EmbeddingSourceOf reads the source from the hyperparameters of a training job. A value can be a number or a string
// of digits, as the web form and the MCP tool send it.
func EmbeddingSourceOf(hyperparams json.RawMessage) EmbeddingSource {
	var raw map[string]json.RawMessage
	_ = json.Unmarshal(hyperparams, &raw)
	id := func(key string) int64 {
		var number int64
		if json.Unmarshal(raw[key], &number) == nil {
			return number
		}
		var text json.Number
		_ = json.Unmarshal(raw[key], &text)
		number, _ = text.Int64()
		return number
	}
	return EmbeddingSource{RunID: id("embedding_run_id"), BatchID: id("embedding_batch_id")}
}

// MaxCPUFitCells is the most cells of a classifier fit on CPU, as Settings.max_cpu_fit_cells of the worker.
const MaxCPUFitCells = 500_000

// CheckCPUFitSource gives the model and the samples of the embeddings that a CPU fit reads. ErrInvalid tells why the
// source does not fit: it is not done, not an embedding, has its centre cells, or has too many cells.
func (s *Store) CheckCPUFitSource(ctx context.Context, source EmbeddingSource) (string, []string, error) {
	kind, id, table := "run", source.RunID, "runs"
	members := `SELECT r.sample_id, s.cells FROM runs r JOIN samples s ON s.id = r.sample_id WHERE r.id = $1`
	if source.BatchID != 0 {
		kind, id, table = "batch", source.BatchID, "batches"
		members = `SELECT r.sample_id, s.cells FROM runs r JOIN samples s ON s.id = r.sample_id
			WHERE r.batch_id = $1 AND r.state = 'done' ORDER BY r.batch_order, r.id`
	}
	var model, task, state, centre string
	err := s.pool.QueryRow(ctx, `SELECT model, task, state, COALESCE(arguments->>'with_centre_cells', '') FROM `+table+` WHERE id = $1`, id).
		Scan(&model, &task, &state, &centre)
	if err != nil && !errors.Is(err, pgx.ErrNoRows) {
		return "", nil, err
	}
	if err != nil || task != "embedding" || state != "done" {
		return "", nil, fmt.Errorf("%w: embedding_%s_id %d is not a done embedding %s", ErrInvalid, kind, id, kind)
	}
	if centre != "false" {
		return "", nil, fmt.Errorf("%w: a classifier-fit on CPU needs an embedding %s with with_centre_cells=false", ErrInvalid, kind)
	}
	rows, err := s.pool.Query(ctx, members, id)
	if err != nil {
		return "", nil, err
	}
	var samples []string
	var sample string
	var cells, total int64
	if _, err := pgx.ForEachRow(rows, []any{&sample, &cells}, func() error {
		samples, total = append(samples, sample), total+cells
		return nil
	}); err != nil {
		return "", nil, err
	}
	if total > MaxCPUFitCells {
		return "", nil, fmt.Errorf("%w: the source has %d cells, and the CPU fit takes at most %d; use the GPU classifier-fit",
			ErrInvalid, total, MaxCPUFitCells)
	}
	return model, samples, nil
}

// SetJobSpec replaces the spec of a job that the caller launches now. It does nothing for another attempt.
func (s *Store) SetJobSpec(ctx context.Context, j CPUJob, spec json.RawMessage) error {
	_, err := s.pool.Exec(ctx, `UPDATE cpu_jobs SET spec = $3 WHERE id = $1 AND attempt = $2 AND state = 'launching'`,
		j.ID, j.Attempt, spec)
	return err
}

// IngestSpec builds the spec of the ingest job of a staged upload.
func (s *Store) IngestSpec(u IngestUpload) (json.RawMessage, error) {
	return BuildIngestSpec(s.buckets, u)
}

// VocabularyKey is the config.json of the newest training job that deployed the model, or "" when no job did. The
// worker then looks for the name in the singlomers package. ErrInvalid when the job has no model in the bucket.
func (s *Store) VocabularyKey(ctx context.Context, q Querier, model string) (string, error) {
	if model == "" {
		return "", nil
	}
	var uri string
	err := q.QueryRow(ctx, `
		SELECT COALESCE(model_uri, '') FROM training_jobs WHERE deployed_model = $1 AND recipe <> 'classifier-fit'
		ORDER BY model_uri IS NULL, id DESC LIMIT 1`, model).Scan(&uri)
	if errors.Is(err, pgx.ErrNoRows) {
		return "", nil
	}
	if err != nil {
		return "", err
	}
	key, ok := strings.CutPrefix(uri, "s3://"+s.buckets.Wasabi+"/")
	if !ok || strings.Trim(key, "/") == "" {
		return "", fmt.Errorf("%w: the gene vocabulary of %q is not known; select a base model or no model", ErrInvalid, model)
	}
	return strings.TrimRight(key, "/") + "/config.json", nil
}

// PreprocessParams is a Preprocess & QC request after the checks that need no database.
type PreprocessParams struct {
	SampleID    string
	TargetModel string
	Payload     any
	MaxNnz      int64
	DryRun      bool
	DedupeKey   string
	// MaxDataBytes is the storage budget. A dry run stores nothing, so it does not check the budget.
	MaxDataBytes int64
	// Check refuses the parent row. It runs while the row is locked.
	Check func(parent JobSample) error
}

// EnqueuePreprocess locks the parent, checks it and inserts the job in 1 transaction, so a delete of the parent and a
// request never both succeed. An equal active request gives its job.
func (s *Store) EnqueuePreprocess(ctx context.Context, p PreprocessParams) (CPUJob, error) {
	tx, err := s.pool.Begin(ctx)
	if err != nil {
		return CPUJob{}, err
	}
	defer tx.Rollback(ctx)
	samples, err := lockJobSamples(ctx, tx, p.SampleID)
	if err != nil {
		return CPUJob{}, err
	}
	parent := samples[0]
	if err := p.Check(parent); err != nil {
		return CPUJob{}, err
	}
	if !p.DryRun {
		used, err := totalStorageBytes(ctx, tx)
		if err != nil {
			return CPUJob{}, err
		}
		if used >= p.MaxDataBytes {
			return CPUJob{}, fmt.Errorf("%w: %d of %d bytes", ErrStorageFull, used, p.MaxDataBytes)
		}
	}
	vocabularyKey, err := s.VocabularyKey(ctx, tx, p.TargetModel)
	if err != nil {
		return CPUJob{}, err
	}
	spec, err := BuildPreprocessSpec(s.buckets, parent, p.Payload, vocabularyKey, p.MaxNnz)
	if err != nil {
		return CPUJob{}, err
	}
	params := EnqueueCPUJobParams{
		Kind: "preprocess", Lane: "bulk", RefType: "sample", RefID: p.SampleID, DedupeKey: &p.DedupeKey, Spec: spec,
	}
	if p.DryRun {
		params.Kind, params.Lane = "preprocess_dry_run", "interactive"
	}
	job, _, err := s.EnqueueCPUJobTx(ctx, tx, params)
	if err != nil {
		return CPUJob{}, err
	}
	return job, tx.Commit(ctx)
}
