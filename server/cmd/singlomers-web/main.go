package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/jackc/pgx/v5/pgxpool"
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/rest"

	"github.com/jgornet/singlomers-serve/server/internal/httpapi"
	"github.com/jgornet/singlomers-serve/server/internal/jobs"
	"github.com/jgornet/singlomers-serve/server/internal/leader"
	"github.com/jgornet/singlomers-serve/server/internal/queue"
	"github.com/jgornet/singlomers-serve/server/internal/storage"
	"github.com/jgornet/singlomers-serve/server/internal/store"
	"github.com/jgornet/singlomers-serve/server/internal/training"
	"github.com/jgornet/singlomers-serve/server/internal/upstream"
)

func main() {
	if err := run(os.Args[1:], os.Getenv, os.Stdout, os.Stderr); err != nil {
		fmt.Fprintln(os.Stderr, "singlomers-web:", err)
		os.Exit(1)
	}
}

func run(args []string, getenv func(string) string, stdout, stderr io.Writer) error {
	if len(args) > 0 {
		switch args[0] {
		case "users":
			return runUsersCLI(args[1:], getenv, stdout, stderr)
		case "dataset":
			return runDatasetCLI(args[1:], getenv, stdout, stderr)
		case "migrate-sqlite":
			return runMigrateSQLiteCLI(args[1:], getenv, stdout, stderr)
		}
	}
	return runServe(args, getenv, stderr)
}

func runServe(args []string, getenv func(string) string, stderr io.Writer) error {
	fs := flag.NewFlagSet("singlomers-web", flag.ContinueOnError)
	fs.SetOutput(stderr)
	addr := fs.String("addr", ":8080", "public HTTP listen address")
	internalAddr := fs.String("internal-addr", ":8081", "internal cluster-only signer listen address")
	dbURL := fs.String("database-url", getenv("DATABASE_URL"), "PostgreSQL connection string")
	publicURL := fs.String("public-url", getenv("PUBLIC_URL"), "public base URL")
	allowedHosts := fs.String("allowed-hosts", getenv("ALLOWED_HOSTS"), "comma-separated allowed Host headers")
	switchyardURL := fs.String("switchyard-url", getenv("SWITCHYARD_URL"), "Switchyard base URL")
	spokeURL := fs.String("spoke-url", getenv("SPOKE_URL"), "Token Factory spoke URL")
	spokeTokenFile := fs.String("spoke-token-file", getenv("SPOKE_TOKEN_FILE"), "path to spoke bearer token")
	datasetsPrefix := fs.String("datasets-prefix", getenv("DATASETS_PREFIX"), "read-only Filestore LMDB datasets prefix")
	maxDataBytes := fs.Int64("max-data-bytes", 50<<30, "storage quota in bytes")
	authRequired := fs.Bool("auth-required", getenv("AUTH_REQUIRED") == "true", "require authentication on /api/*")
	smokeAdminOnly := fs.Bool("smoke-admin-only", false, "reject non-admin writes and hold migrated background queues")
	jobDispatcherMode := fs.String("job-dispatcher", envDefault(getenv, "JOB_DISPATCHER", "exec"), "kubernetes or exec")
	workerBin := fs.String("worker-bin", envDefault(getenv, "WORKER_BIN", "singlomers-worker"), "local worker binary for exec mode")
	workerImage := fs.String("worker-image", getenv("WORKER_IMAGE"), "worker container image for kubernetes mode")
	jobNamespace := fs.String("job-namespace", envDefault(getenv, "POD_NAMESPACE", "singlomers-web"), "Kubernetes namespace for Jobs")
	signBaseURL := fs.String("sign-base-url", envDefault(getenv, "SIGN_BASE_URL", "http://127.0.0.1:8081"), "internal signer base URL")
	if err := fs.Parse(args); err != nil {
		return err
	}

	log := slog.New(slog.NewTextHandler(stderr, nil))
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	pool, err := pgxpool.New(ctx, *dbURL)
	if err != nil {
		return fmt.Errorf("connect database: %w", err)
	}
	defer pool.Close()

	st := store.New(pool, getenv("REVOKED_USERS"))
	if err := st.Migrate(ctx); err != nil {
		return fmt.Errorf("migrate database: %w", err)
	}

	obj, err := storage.New(storage.Config{
		GCSHot: storage.BucketConfig{
			Bucket:          envDefault(getenv, "GCS_HOT_BUCKET", "singlomers-gke-hot"),
			Endpoint:        envDefault(getenv, "GCS_ENDPOINT", "https://storage.googleapis.com"),
			Region:          envDefault(getenv, "GCS_REGION", "us-central1"),
			AccessKeyID:     getenv("GCS_HMAC_ACCESS_KEY_ID"),
			SecretAccessKey: getenv("GCS_HMAC_SECRET_ACCESS_KEY"),
			ForcePathStyle:  getenv("S3_FORCE_PATH_STYLE") == "true",
		},
		Wasabi: storage.BucketConfig{
			Bucket:          envDefault(getenv, "WASABI_BUCKET", "singlomers-gke"),
			Endpoint:        envDefault(getenv, "WASABI_ENDPOINT", "https://s3.wasabisys.com"),
			Region:          envDefault(getenv, "WASABI_REGION", "us-east-1"),
			AccessKeyID:     getenv("WASABI_ACCESS_KEY_ID"),
			SecretAccessKey: getenv("WASABI_SECRET_ACCESS_KEY"),
			ForcePathStyle:  getenv("S3_FORCE_PATH_STYLE") == "true",
		},
		CacheDir: envDefault(getenv, "CACHE_DIR", "/tmp/singlomers-lru"),
		MaxCache: 2 << 30,
	})
	if err != nil {
		return fmt.Errorf("init object store: %w", err)
	}

	up := upstream.New(upstream.Config{
		SwitchyardURL:  *switchyardURL,
		InferenceKey:   getenv("INFERENCE_KEY"),
		SpokeURL:       *spokeURL,
		SpokeTokenFile: *spokeTokenFile,
	})

	var hosts []string
	for _, h := range strings.Split(*allowedHosts, ",") {
		if s := strings.TrimSpace(h); s != "" {
			hosts = append(hosts, s)
		}
	}
	srv := httpapi.New(httpapi.Config{
		AllowedHosts:   hosts,
		PublicURL:      *publicURL,
		AuthRequired:   *authRequired,
		SessionSecret:  getenv("SESSION_SECRET"),
		MaxDataBytes:   *maxDataBytes,
		DatasetsPrefix: *datasetsPrefix,
		SmokeAdminOnly: *smokeAdminOnly,
	}, st, obj, up)

	var smokeCutoff *time.Time
	if *smokeAdminOnly {
		now := time.Now().UTC()
		smokeCutoff = &now
	}
	runQueue := queue.New(queue.Config{SmokeCutoff: smokeCutoff}, st, obj, up)
	trainMgr := training.New(training.Config{SmokeCutoff: smokeCutoff}, st, up)

	var disp jobs.JobDispatcher
	if *jobDispatcherMode == "kubernetes" {
		rcfg, err := rest.InClusterConfig()
		if err != nil {
			return fmt.Errorf("in-cluster kube config: %w", err)
		}
		kc, err := kubernetes.NewForConfig(rcfg)
		if err != nil {
			return fmt.Errorf("kube client: %w", err)
		}
		disp = jobs.NewKubeJobDispatcher(kc, jobs.KubeConfig{
			Namespace: *jobNamespace, WorkerImage: *workerImage, WorkerSA: "singlomers-worker",
		})
	} else {
		disp = jobs.NewExecDispatcher(*workerBin)
	}
	jobCtrl := jobs.NewController(jobs.ControllerConfig{
		SignBaseURL: *signBaseURL,
		SmokeCutoff: smokeCutoff,
	}, st, obj, disp)
	srv.SetWakeHook(func() {
		runQueue.Wake()
		jobCtrl.Wake()
	})

	elector := leader.NewElector(pool)
	leaderDone := make(chan struct{})
	go func() {
		defer close(leaderDone)
		_ = elector.RunAsLeader(ctx, func(leaderCtx context.Context) {
			log.Info("acquired background leader lease")
			var wg sync.WaitGroup
			wg.Add(4)
			go func() { defer wg.Done(); runQueue.Run(leaderCtx) }()
			go func() { defer wg.Done(); trainMgr.Run(leaderCtx) }()
			go func() { defer wg.Done(); _ = jobCtrl.Run(leaderCtx) }()
			go func() {
				defer wg.Done()
				gcTick := time.NewTicker(24 * time.Hour)
				defer gcTick.Stop()
				for {
					select {
					case <-leaderCtx.Done():
						return
					case now := <-gcTick.C:
						_, _ = jobCtrl.RunGenerationGC(leaderCtx, now.UTC())
					}
				}
			}()
			wg.Wait()
		})
	}()

	pubLn, err := net.Listen("tcp", *addr)
	if err != nil {
		return err
	}
	intLn, err := net.Listen("tcp", *internalAddr)
	if err != nil {
		_ = pubLn.Close()
		return err
	}

	pubHTTP := &http.Server{Handler: srv.Routes(), ReadHeaderTimeout: 15 * time.Second}
	intHTTP := &http.Server{Handler: srv.InternalRoutes(), ReadHeaderTimeout: 15 * time.Second}

	errCh := make(chan error, 2)
	go func() {
		log.Info("listening public", "addr", pubLn.Addr().String())
		if err := pubHTTP.Serve(pubLn); err != nil && err != http.ErrServerClosed {
			errCh <- err
		}
	}()
	go func() {
		log.Info("listening internal signer", "addr", intLn.Addr().String())
		if err := intHTTP.Serve(intLn); err != nil && err != http.ErrServerClosed {
			errCh <- err
		}
	}()

	select {
	case err := <-errCh:
		stop()
		<-leaderDone
		return err
	case <-ctx.Done():
	}

	<-leaderDone // waits for planned-handover GPU CAS requeues and advisory lock release
	drainCtx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	_ = intHTTP.Shutdown(drainCtx)
	return pubHTTP.Shutdown(drainCtx)
}

func envDefault(getenv func(string) string, key, fallback string) string {
	if v := strings.TrimSpace(getenv(key)); v != "" {
		return v
	}
	return fallback
}
