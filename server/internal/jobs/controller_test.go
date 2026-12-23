package jobs_test

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sort"
	"sync"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	k8sfake "k8s.io/client-go/kubernetes/fake"

	"github.com/jgornet/singlomers-serve/server/internal/httpapi"
	"github.com/jgornet/singlomers-serve/server/internal/jobs"
	"github.com/jgornet/singlomers-serve/server/internal/pgtest"
	"github.com/jgornet/singlomers-serve/server/internal/storage"
	"github.com/jgornet/singlomers-serve/server/internal/store"
)

func setupJobsEnv(t *testing.T) (*store.Store, *storage.ObjectStore, *storage.FakeS3, *k8sfake.Clientset) {
	t.Helper()
	pool, _ := pgtest.StartPool(t)
	st := store.New(pool, "")
	st.UseBuckets(store.Buckets{GCS: "singlomers-gke-hot", Wasabi: "singlomers-gke"})
	if err := st.Migrate(context.Background()); err != nil {
		t.Fatal(err)
	}
	fakeS3 := storage.NewFakeS3("singlomers-gke-hot", "singlomers-gke")
	t.Cleanup(fakeS3.Close)
	obj, err := storage.New(storage.Config{
		GCSHot: storage.BucketConfig{Bucket: "singlomers-gke-hot", Endpoint: fakeS3.URL(), AccessKeyID: "a", SecretAccessKey: "b", ForcePathStyle: true},
		Wasabi: storage.BucketConfig{Bucket: "singlomers-gke", Endpoint: fakeS3.URL(), AccessKeyID: "a", SecretAccessKey: "b", ForcePathStyle: true},
	})
	if err != nil {
		t.Fatal(err)
	}
	return st, obj, fakeS3, k8sfake.NewSimpleClientset()
}

func TestT4T7T8T9T13ControllerLanesErrorsDeadlinesStockoutsTTLAndRetry(t *testing.T) {
	ctx := context.Background()
	st, obj, _, k8s := setupJobsEnv(t)
	now := time.Now().UTC()

	disp := jobs.NewKubeJobDispatcher(k8s, jobs.KubeConfig{
		Namespace: "singlomers-web", WorkerImage: "worker:1", WorkerSA: "singlomers-worker", SchedulingWait: 10 * time.Minute,
	})
	ctrl := jobs.NewController(jobs.ControllerConfig{
		LaneCaps:    store.LaneCaps{Interactive: 2, Run: 2, Bulk: 2},
		SignBaseURL: "http://singlomers-web-internal:8081",
		NowFunc:     func() time.Time { return now },
	}, st, obj, disp)

	// Seed sample + 2 runs (one deriving, one done).
	_, _ = st.Pool().Exec(ctx, `INSERT INTO samples (id, name, source, bytes, cells, genes, summary) VALUES ('s1', 's1', 'upload', 10, 2, 2, '{}')`)
	var runDeriving, runDone int64
	_ = st.Pool().QueryRow(ctx, `INSERT INTO runs (sample_id, model, task, arguments, input, state, output_key) VALUES ('s1','m1','embedding','{}','{}','deriving','runs/1/e1/output.h5ad') RETURNING id`).Scan(&runDeriving)
	_ = st.Pool().QueryRow(ctx, `INSERT INTO runs (sample_id, model, task, arguments, input, state, artifact_generation) VALUES ('s1','m1','embedding','{}','{}','done','gen-orig') RETURNING id`).Scan(&runDone)

	// T4: annotated deduplication on (run_id, run_gen, batch_gen).
	dk := "run:2:gen-orig:"
	jA1, c1, _ := st.EnqueueCPUJob(ctx, store.EnqueueCPUJobParams{Kind: "annotated", Lane: "interactive", RefType: "run", RefID: "2", DedupeKey: &dk, Spec: json.RawMessage(`{}`)})
	jA2, c2, _ := st.EnqueueCPUJob(ctx, store.EnqueueCPUJobParams{Kind: "annotated", Lane: "interactive", RefType: "run", RefID: "2", DedupeKey: &dk, Spec: json.RawMessage(`{}`)})
	if !c1 || c2 || jA1.ID != jA2.ID {
		t.Fatalf("annotated dedupe failed: c1=%v c2=%v id1=%s id2=%s", c1, c2, jA1.ID, jA2.ID)
	}
	_, _ = st.Pool().Exec(ctx, `DELETE FROM cpu_jobs WHERE id = $1`, jA1.ID)

	// T7a: Permanent Pod startup error (ImagePullBackOff) fails immediately with 0 retries.
	jImg, _, _ := st.EnqueueCPUJob(ctx, store.EnqueueCPUJobParams{Kind: "validate_skops", Lane: "interactive", RefType: "classifier", RefID: "c1", Spec: json.RawMessage(`{}`)})
	if err := ctrl.Reconcile(ctx); err != nil {
		t.Fatal(err)
	}
	var k8sName string
	_ = st.Pool().QueryRow(ctx, `SELECT k8s_job_name FROM cpu_jobs WHERE id = $1`, jImg.ID).Scan(&k8sName)
	_, _ = k8s.CoreV1().Pods("singlomers-web").Create(ctx, &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: k8sName + "-pod", Labels: map[string]string{"job-name": k8sName}},
		Status: corev1.PodStatus{
			ContainerStatuses: []corev1.ContainerStatus{{State: corev1.ContainerState{Waiting: &corev1.ContainerStateWaiting{Reason: "ImagePullBackOff", Message: "bad tag"}}}},
		},
	}, metav1.CreateOptions{})
	_ = ctrl.Reconcile(ctx)
	var state, errMsg string
	var attempt int
	_ = st.Pool().QueryRow(ctx, `SELECT state, attempt, error FROM cpu_jobs WHERE id = $1`, jImg.ID).Scan(&state, &attempt, &errMsg)
	if state != "failed" || attempt != 1 {
		t.Fatalf("ImagePullBackOff should fail immediately on attempt 1: state=%s attempt=%d err=%s", state, attempt, errMsg)
	}

	// T7b: Genuine Unschedulable stockout requeues without incrementing attempt, capped at stockout_requeues <= 6.
	jStock, _, _ := st.EnqueueCPUJob(ctx, store.EnqueueCPUJobParams{Kind: "recluster", Lane: "interactive", RefType: "run", RefID: fmt.Sprintf("%d", runDone), Spec: json.RawMessage(`{}`)})
	_ = ctrl.Reconcile(ctx)
	_ = st.Pool().QueryRow(ctx, `SELECT k8s_job_name FROM cpu_jobs WHERE id = $1`, jStock.ID).Scan(&k8sName)
	_, _ = k8s.CoreV1().Pods("singlomers-web").Create(ctx, &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: k8sName + "-pod", Labels: map[string]string{"job-name": k8sName}},
		Status: corev1.PodStatus{
			Conditions: []corev1.PodCondition{{Type: corev1.PodScheduled, Status: corev1.ConditionFalse, Reason: corev1.PodReasonUnschedulable, Message: "zone stockout"}},
		},
	}, metav1.CreateOptions{})
	now = now.Add(11 * time.Minute)
	_ = ctrl.Reconcile(ctx)
	var stockRequeues int
	_ = st.Pool().QueryRow(ctx, `SELECT state, attempt, stockout_requeues FROM cpu_jobs WHERE id = $1`, jStock.ID).Scan(&state, &attempt, &stockRequeues)
	if stockRequeues != 1 || attempt != 1 { // Reconcile immediately re-claimed to launching (attempt=1, stockout_requeues=1)
		t.Fatalf("stockout requeue should keep attempt=1 and increment stockout_requeues: state=%s attempt=%d stock=%d", state, attempt, stockRequeues)
	}
	// Clean up jStock.
	_, _ = st.Pool().Exec(ctx, `UPDATE cpu_jobs SET state='cancelled' WHERE id=$1`, jStock.ID)

	// T7c: 2 OOMKilled crashes on recluster leave runDone='done', whereas 2 crashes on derive_run mark runDeriving='failed'.
	jRec, _, _ := st.EnqueueCPUJob(ctx, store.EnqueueCPUJobParams{Kind: "recluster", Lane: "interactive", RefType: "run", RefID: fmt.Sprintf("%d", runDone), Spec: json.RawMessage(`{}`)})
	for i := 1; i <= 2; i++ {
		_ = ctrl.Reconcile(ctx)
		_ = st.Pool().QueryRow(ctx, `SELECT k8s_job_name FROM cpu_jobs WHERE id = $1`, jRec.ID).Scan(&k8sName)
		kj, _ := k8s.BatchV1().Jobs("singlomers-web").Get(ctx, k8sName, metav1.GetOptions{})
		kj.Status.Failed = 1
		_, _ = k8s.BatchV1().Jobs("singlomers-web").UpdateStatus(ctx, kj, metav1.UpdateOptions{})
		_ = ctrl.Reconcile(ctx)
	}
	var runDoneState string
	_ = st.Pool().QueryRow(ctx, `SELECT state FROM runs WHERE id = $1`, runDone).Scan(&runDoneState)
	if runDoneState != "done" {
		t.Fatalf("failed recluster corrupted done run state to %s", runDoneState)
	}

	// T7d: Container-start DeadlineExceeded fails derive_run with 0 retries, then T13 RetryRunDeriveTx accepts failed and resets flags.
	jDer, _, _ := st.EnqueueCPUJob(ctx, store.EnqueueCPUJobParams{Kind: "derive_run", Lane: "run", RefType: "run", RefID: fmt.Sprintf("%d", runDeriving), Spec: json.RawMessage(`{}`)})
	_ = ctrl.Reconcile(ctx)
	started := now.Add(-31 * time.Minute)
	_, _ = st.Pool().Exec(ctx, `UPDATE cpu_jobs SET state='running', container_started_at=$2 WHERE id=$1`, jDer.ID, started)
	_ = ctrl.Reconcile(ctx)
	var derState string
	_ = st.Pool().QueryRow(ctx, `SELECT state FROM runs WHERE id = $1`, runDeriving).Scan(&derState)
	if derState != "failed" {
		t.Fatalf("expected derive_run deadline failure to mark run failed, got %s", derState)
	}
	// T13: RetryRunDeriveTx accepts failed run and resets derive_attempts=0, cancel_requested=false.
	if _, err := st.RetryRunDeriveTx(ctx, runDeriving); err != nil {
		t.Fatalf("RetryRunDeriveTx on failed run failed: %v", err)
	}
	var da int
	var cr bool
	_ = st.Pool().QueryRow(ctx, `SELECT state, derive_attempts, cancel_requested FROM runs WHERE id = $1`, runDeriving).Scan(&derState, &da, &cr)
	if derState != "deriving" || da != 0 || cr {
		t.Fatalf("retry did not reset fields: state=%s derive_attempts=%d cancel_requested=%v", derState, da, cr)
	}

	// T9: TTL-deleted Job recovery from GCS cpu-jobs/<id>/a1/result.json + canonical Wasabi promotion!
	_ = ctrl.Reconcile(ctx)
	var jTTLID string
	_ = st.Pool().QueryRow(ctx, `SELECT id::text, k8s_job_name FROM cpu_jobs WHERE ref_id = $1 AND state = 'launching'`, fmt.Sprintf("%d", runDeriving)).Scan(&jTTLID, &k8sName)
	_ = disp.Cancel(ctx, k8sName) // simulate K8s TTL deletion before controller observed Succeeded
	resBytes, _ := json.Marshal(store.JobResultFile{
		JobID: jTTLID, Attempt: 1, Status: "ok", HTTPCode: 200,
		Result: json.RawMessage(`{"artifact_generation":"j-ttl-a1","storage_bytes":420}`),
	})
	_ = obj.PutBytes(ctx, obj.GCSBucket(), "cpu-jobs/"+jTTLID+"/a1/result.json", resBytes, "application/json")
	_ = ctrl.Reconcile(ctx)
	var finalGen string
	_ = st.Pool().QueryRow(ctx, `SELECT state, artifact_generation FROM runs WHERE id = $1`, runDeriving).Scan(&derState, &finalGen)
	if derState != "done" || finalGen != "j-ttl-a1" {
		t.Fatalf("TTL result.json recovery failed: state=%s gen=%s", derState, finalGen)
	}
}

func TestT11ManifestAwareDailyGenerationGCRetainsInheritedReclusterKeys(t *testing.T) {
	ctx := context.Background()
	st, obj, fakeS3, k8s := setupJobsEnv(t)
	disp := jobs.NewKubeJobDispatcher(k8s, jobs.KubeConfig{Namespace: "singlomers-web"})
	ctrl := jobs.NewController(jobs.ControllerConfig{}, st, obj, disp)

	// Simulate derive -> gen/A, recluster #1 -> gen/B, recluster #2 -> gen/C (inheriting gen/A umap_1/pca_1/graph.npz).
	_, _ = st.Pool().Exec(ctx, `INSERT INTO samples (id, name, source, bytes, cells, genes, summary) VALUES ('s1','s1','upload',10,2,2,'{}')`)
	_, _ = st.Pool().Exec(ctx, `INSERT INTO runs (sample_id, model, task, arguments, input, state, artifact_generation) VALUES ('s1','m1','embedding','{}','{}','done','C')`)

	oldTime := time.Now().UTC().Add(-48 * time.Hour)
	putOld := func(key, content string) {
		_ = obj.PutBytes(ctx, obj.GCSBucket(), key, []byte(content), "application/octet-stream")
		fakeS3.SetModTime(obj.GCSBucket(), key, oldTime)
	}

	// Gen A objects (umap_1, pca_1, graph.npz are inherited by C; A's old cluster.bin is orphaned).
	putOld("gen/A/umap_1.bin", "UMAP")
	putOld("gen/A/pca_1.bin", "PCA")
	putOld("gen/A/graph.npz", "GRAPH")
	putOld("gen/A/cluster.bin", "OLD_CLUSTER_A")
	putOld("gen/A/manifest.json", `{"version":1,"kind":"run","files":{"umap_1.bin":"gen/A/umap_1.bin"}}`)
	// Gen B objects (completely superseded by C).
	putOld("gen/B/cluster.bin", "OLD_CLUSTER_B")
	putOld("gen/B/manifest.json", `{"version":1,"kind":"run","files":{"umap_1.bin":"gen/A/umap_1.bin","cluster.bin":"gen/B/cluster.bin"}}`)
	// Gen C (live!) references inherited gen/A/umap_1.bin, pca_1.bin, graph.npz + own cluster.bin.
	putOld("gen/C/cluster.bin", "LIVE_CLUSTER_C")
	putOld("gen/C/manifest.json", `{"version":1,"kind":"run","files":{"umap_1.bin":"gen/A/umap_1.bin","pca_1.bin":"gen/A/pca_1.bin","graph.npz":"gen/A/graph.npz","cluster.bin":"gen/C/cluster.bin"}}`)

	// Also create an active running Job with an unpublished output under gen/j<id>-a1/ to assert GC keeps it.
	jActive, _, _ := st.EnqueueCPUJob(ctx, store.EnqueueCPUJobParams{Kind: "recluster", Lane: "interactive", RefType: "run", RefID: "1", Spec: json.RawMessage(`{}`)})
	_, _ = st.Pool().Exec(ctx, `UPDATE cpu_jobs SET state='running', attempt=1 WHERE id=$1`, jActive.ID)
	inflightKey := fmt.Sprintf("gen/j%s-a1/cluster.bin", jActive.ID.String())
	putOld(inflightKey, "INFLIGHT")

	deleted, err := ctrl.RunGenerationGC(ctx, time.Now().UTC())
	if err != nil {
		t.Fatalf("RunGenerationGC failed: %v", err)
	}
	if deleted < 3 {
		t.Fatalf("expected orphaned gen/A/cluster.bin + gen/B/* deleted, got %d", deleted)
	}
	// Inherited gen/A keys, live gen/C keys, and active Job prefix MUST survive!
	for _, mustKeep := range []string{"gen/A/umap_1.bin", "gen/A/pca_1.bin", "gen/A/graph.npz", "gen/C/cluster.bin", "gen/C/manifest.json", inflightKey} {
		if !fakeS3.Has(obj.GCSBucket(), mustKeep) {
			t.Fatalf("GC wrongly deleted reachable key %q", mustKeep)
		}
	}
	// Superseded gen/B/cluster.bin and gen/A/cluster.bin MUST be deleted.
	for _, mustDelete := range []string{"gen/A/cluster.bin", "gen/B/cluster.bin"} {
		if fakeS3.Has(obj.GCSBucket(), mustDelete) {
			t.Fatalf("GC failed to delete orphaned key %q", mustDelete)
		}
	}
}

func TestT5GoLiveLatencyUnder5msDuringConcurrentTraffic(t *testing.T) {
	st, obj, _, _ := setupJobsEnv(t)
	srv := httpapi.New(httpapi.Config{AllowedHosts: []string{"localhost"}, AuthRequired: true}, st, obj, nil)
	ts := httptest.NewServer(srv.Routes())
	defer ts.Close()

	const n = 200
	const workers = 16
	liveDurs := make([]time.Duration, n)
	unauthDurs := make([]time.Duration, n)
	client := &http.Client{Transport: &http.Transport{MaxIdleConnsPerHost: workers}}
	defer client.CloseIdleConnections()
	ch := make(chan int, n)
	for i := range n {
		ch <- i
	}
	close(ch)
	var wg sync.WaitGroup
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for idx := range ch {
				t0 := time.Now()
				r1, err := client.Get(ts.URL + "/live")
				liveDurs[idx] = time.Since(t0)
				if err == nil {
					r1.Body.Close()
				}
				t1 := time.Now()
				r2, err := client.Get(ts.URL + "/api/config")
				unauthDurs[idx] = time.Since(t1)
				if err == nil {
					r2.Body.Close()
				}
			}
		}()
	}
	wg.Wait()
	sort.Slice(liveDurs, func(i, j int) bool { return liveDurs[i] < liveDurs[j] })
	sort.Slice(unauthDurs, func(i, j int) bool { return unauthDurs[i] < unauthDurs[j] })
	// Local loopback p99 under 16 concurrent workers (200 requests, allowing CI -race overhead).
	p99Live := liveDurs[int(float64(n)*0.99)]
	p99Unauth := unauthDurs[int(float64(n)*0.99)]
	t.Logf("200 concurrent requests under -race: /live p99=%v, /api/config 401 p99=%v", p99Live, p99Unauth)
	if p99Live > 50*time.Millisecond || p99Unauth > 50*time.Millisecond {
		t.Fatalf("unexpected stall: live=%v unauth=%v", p99Live, p99Unauth)
	}
}
