package main

import (
	"context"
	"flag"
	"fmt"
	"io"

	"github.com/jackc/pgx/v5/pgxpool"

	"github.com/jgornet/singlomers-serve/server/internal/migrate"
	"github.com/jgornet/singlomers-serve/server/internal/storage"
	"github.com/jgornet/singlomers-serve/server/internal/store"
)

func runMigrateSQLiteCLI(args []string, getenv func(string) string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("migrate-sqlite", flag.ContinueOnError)
	fs.SetOutput(stderr)
	dbURL := fs.String("database-url", getenv("DATABASE_URL"), "PostgreSQL connection string")
	webDB := fs.String("web-db", "", "path to SQLite web.db")
	oauthDB := fs.String("oauth-db", "", "optional path to SQLite oauth.db")
	verify := fs.Bool("verify-manifests", false, "verify backfilled GCS manifests for all samples, done runs, and done batches")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *webDB == "" {
		return fmt.Errorf("--web-db is required")
	}
	ctx := context.Background()
	pool, err := pgxpool.New(ctx, *dbURL)
	if err != nil {
		return err
	}
	defer pool.Close()

	st := store.New(pool, "")
	if err := st.Migrate(ctx); err != nil {
		return err
	}
	var obj *storage.ObjectStore
	if *verify {
		obj, err = storage.New(storage.Config{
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
		})
		if err != nil {
			return err
		}
	}

	sum, err := migrate.SQLiteToPG(ctx, migrate.Options{
		WebDBPath:       *webDB,
		OAuthDBPath:     *oauthDB,
		VerifyManifests: *verify,
	}, pool, obj)
	if err != nil {
		return err
	}
	fmt.Fprintf(stdout, "migrated tables: %v\n", sum.Tables)
	return nil
}
