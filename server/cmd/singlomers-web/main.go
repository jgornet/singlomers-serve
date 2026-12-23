package main

import (
	"context"
	"crypto/hmac"
	"crypto/sha256"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/jackc/pgx/v5/pgxpool"
	"github.com/jackc/pgx/v5/stdlib"
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/rest"

	"github.com/jgornet/singlomers-serve/server/internal/httpapi"
	"github.com/jgornet/singlomers-serve/server/internal/jobs"
	"github.com/jgornet/singlomers-serve/server/internal/leader"
	"github.com/jgornet/singlomers-serve/server/internal/mcp/httpserver"
	"github.com/jgornet/singlomers-serve/server/internal/mcp/oauth"
	mcpserver "github.com/jgornet/singlomers-serve/server/internal/mcp/server"
	"github.com/jgornet/singlomers-serve/server/internal/mcp/tools"
	"github.com/jgornet/singlomers-serve/server/internal/mcp/transfer"
	"github.com/jgornet/singlomers-serve/server/internal/mcp/webclient"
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
	maxPreprocessNnz := fs.Int64("max-preprocess-nnz", httpapi.DefaultMaxPreprocessNnz, "the most stored values of a matrix that Preprocess & QC reads")
	authRequired := fs.Bool("auth-required", getenv("AUTH_REQUIRED") == "true", "require authentication on /api/*")
	smokeAdminOnly := fs.Bool("smoke-admin-only", false, "reject non-admin writes and hold migrated background queues")
	jobDispatcherMode := fs.String("job-dispatcher", envDefault(getenv, "JOB_DISPATCHER", "exec"), "kubernetes or exec")
	workerBin := fs.String("worker-bin", envDefault(getenv, "WORKER_BIN", "singlomers-worker"), "local worker binary for exec mode")
	workerImage := fs.String("worker-image", getenv("WORKER_IMAGE"), "worker container image for kubernetes mode")
	jobNamespace := fs.String("job-namespace", envDefault(getenv, "POD_NAMESPACE", "singlomers-web"), "Kubernetes namespace for Jobs")
	signBaseURL := fs.String("sign-base-url", envDefault(getenv, "SIGN_BASE_URL", "http://127.0.0.1:8081"), "internal signer base URL")
	maxGPUAttempts := fs.Int("max-gpu-attempts", 2, "the most GPU calls of a run that fails with a 5xx answer or a transport fault")
	gpuWakeBudget := fs.Duration("gpu-wake-budget", 30*time.Minute, "the most time that a run waits for GPU capacity")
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

	wasabiAK := getenv("WASABI_ACCESS_KEY_ID")
	wasabiSK := getenv("WASABI_SECRET_ACCESS_KEY")
	if wasabiAK == "" || wasabiSK == "" {
		credPath := envDefault(getenv, "WASABI_CREDENTIALS_FILE", getenv("AWS_SHARED_CREDENTIALS_FILE"))
		if credPath == "" {
			if _, err := os.Stat("/var/run/s3/credentials"); err == nil {
				credPath = "/var/run/s3/credentials"
			}
		}
		if credPath != "" {
			if ak, sk := parseAWSCredentialsINI(credPath); ak != "" && sk != "" {
				wasabiAK, wasabiSK = ak, sk
			}
		}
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
			AccessKeyID:     wasabiAK,
			SecretAccessKey: wasabiSK,
			ForcePathStyle:  getenv("S3_FORCE_PATH_STYLE") == "true",
		},
		CacheDir: envDefault(getenv, "CACHE_DIR", "/tmp/singlomers-lru"),
		MaxCache: 2 << 30,
	})
	if err != nil {
		return fmt.Errorf("init object store: %w", err)
	}
	st.UseBuckets(store.Buckets{GCS: obj.GCSBucket(), Wasabi: obj.WasabiBucket()})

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

	var mcpHandler http.Handler
	serverKeyRaw := strings.TrimSpace(getenv("SERVER_KEY"))
	mcpKeyRaw := strings.TrimSpace(getenv("MCP_KEY"))
	if len(serverKeyRaw) >= 32 && mcpKeyRaw != "" && *publicURL != "" {
		sqlDB := stdlib.OpenDBFromPool(pool)
		defer sqlDB.Close()
		oauthStore := oauth.OpenPostgres(sqlDB)
		pubHost := ""
		if u, err := url.Parse(*publicURL); err == nil {
			pubHost = u.Host
		}
		loopbackBase := "http://127.0.0.1" + *addr
		if !strings.HasPrefix(*addr, ":") {
			loopbackBase = "http://" + *addr
		}
		wc := &webclient.Client{
			BaseURL:    loopbackBase,
			PublicHost: pubHost,
			MCPKey:     mcpKeyRaw,
			HTTP:       &http.Client{Timeout: 60 * time.Second},
			OnRevoked:  oauthStore.RevokeUser,
		}
		oa, err := oauth.New(oauth.Config{
			Issuer:    strings.TrimRight(*publicURL, "/"),
			ServerKey: []byte(serverKeyRaw),
			Store:     oauthStore,
			Web:       wc,
			Log:       log,
		})
		if err != nil {
			return fmt.Errorf("init mcp oauth: %w", err)
		}
		ticketHash := func(raw string) []byte {
			h := hmac.New(sha256.New, []byte(serverKeyRaw))
			h.Write([]byte("ticket|" + raw))
			return h.Sum(nil)
		}
		tkt := &transfer.Tickets{
			Store:     oauthStore,
			Hash:      ticketHash,
			PublicURL: strings.TrimRight(*publicURL, "/"),
		}
		deps := &mcpserver.Deps{Web: wc, Tickets: tkt, Log: log}
		readSrv, err := mcpserver.New(mcpserver.Options{Name: "singlomers", Version: "1.0.0", ReadOnly: true}, deps, tools.All())
		if err != nil {
			return fmt.Errorf("init mcp read server: %w", err)
		}
		fullSrv, err := mcpserver.New(mcpserver.Options{Name: "singlomers", Version: "1.0.0", ReadOnly: false}, deps, tools.All())
		if err != nil {
			return fmt.Errorf("init mcp full server: %w", err)
		}
		trHandler := &transfer.Handler{
			Store:      oauthStore,
			Web:        wc,
			StreamHTTP: &http.Client{Timeout: time.Hour},
			UploadSem:  make(chan struct{}, 2),
			Hash:       ticketHash,
		}
		mcpHandler = httpserver.Handler(httpserver.Options{
			ReadServer: readSrv,
			FullServer: fullSrv,
			Auth:       oa,
			Transfer:   trHandler,
			PingStore:  st.Ping,
			Log:        log,
		})
	}

	srv := httpapi.New(httpapi.Config{
		AllowedHosts:       hosts,
		PublicURL:          *publicURL,
		AuthRequired:       *authRequired,
		SessionSecret:      getenv("SESSION_SECRET"),
		MaxDataBytes:       *maxDataBytes,
		MaxPreprocessNnz:   *maxPreprocessNnz,
		DatasetsPrefix:     *datasetsPrefix,
		SmokeAdminOnly:     *smokeAdminOnly,
		GoogleClientID:     getenv("GOOGLE_CLIENT_ID"),
		GoogleClientSecret: getenv("GOOGLE_CLIENT_SECRET"),
		GitHubClientID:     getenv("GITHUB_CLIENT_ID"),
		GitHubClientSecret: getenv("GITHUB_CLIENT_SECRET"),
		AdminEmails:        splitCSV(getenv("ADMIN_EMAILS")),
		AdminGitHubLogins:  splitCSV(getenv("ADMIN_GITHUB_LOGINS")),
		MCPKey:             mcpKeyRaw,
		MCPHandler:         mcpHandler,
	}, st, obj, up)

	var smokeCutoff *time.Time
	if *smokeAdminOnly {
		now := time.Now().UTC()
		smokeCutoff = &now
	}
	runQueue := queue.New(queue.Config{
		MaxGPUAttempts: *maxGPUAttempts, GPUWakeBudget: *gpuWakeBudget, SmokeCutoff: smokeCutoff,
	}, st, obj, up)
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
			Namespace:     *jobNamespace,
			WorkerImage:   *workerImage,
			WorkerSA:      "singlomers-worker",
			NodePoolLabel: "workload",
			NodePoolValue: "singlomers-cpu-jobs",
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

func splitCSV(raw string) []string {
	var out []string
	for _, s := range strings.Split(raw, ",") {
		if t := strings.TrimSpace(s); t != "" {
			out = append(out, t)
		}
	}
	return out
}

func parseAWSCredentialsINI(path string) (string, string) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return "", ""
	}
	var ak, sk string
	for _, line := range strings.Split(string(raw), "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") || strings.HasPrefix(line, "[") {
			continue
		}
		k, v, ok := strings.Cut(line, "=")
		if !ok {
			continue
		}
		k = strings.ToLower(strings.TrimSpace(k))
		v = strings.TrimSpace(v)
		switch k {
		case "aws_access_key_id":
			ak = v
		case "aws_secret_access_key":
			sk = v
		}
	}
	return ak, sk
}
