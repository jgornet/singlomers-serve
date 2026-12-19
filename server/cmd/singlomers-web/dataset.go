package main

import (
	"context"
	"flag"
	"fmt"
	"io"

	"github.com/jackc/pgx/v5/pgxpool"

	"github.com/jgornet/singlomers-serve/server/internal/store"
)

// runDatasetCLI implements `singlomers-web dataset register` matching deploy/gke/web.sh:296-298.
func runDatasetCLI(args []string, getenv func(string) string, stdout, stderr io.Writer) error {
	if len(args) == 0 || args[0] != "register" {
		return fmt.Errorf("usage: singlomers-web dataset register --id <id> --name <name> --s3-uri <uri> --nfs-path <path>")
	}
	fs := flag.NewFlagSet("dataset register", flag.ContinueOnError)
	fs.SetOutput(stderr)
	dbURL := fs.String("database-url", getenv("DATABASE_URL"), "PostgreSQL connection string")
	id := fs.String("id", "", "dataset id")
	name := fs.String("name", "", "dataset display name")
	s3URI := fs.String("s3-uri", "", "dataset s3 URI")
	nfsPath := fs.String("nfs-path", "", "dataset LMDB NFS path")
	hasManifest := fs.Bool("has-manifest", false, "dataset includes manifest")
	hasWeights := fs.Bool("has-weights", false, "dataset includes weights")
	if err := fs.Parse(args[1:]); err != nil {
		return err
	}
	if *id == "" || *name == "" {
		return fmt.Errorf("--id and --name are required")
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
	_, err = pool.Exec(ctx, `
		INSERT INTO datasets (id, name, s3_uri, nfs_path, has_manifest, has_weights, state)
		VALUES ($1, $2, $3, $4, $5, $6, 'ready')
		ON CONFLICT (id) DO UPDATE SET
			name = EXCLUDED.name, s3_uri = EXCLUDED.s3_uri, nfs_path = EXCLUDED.nfs_path,
			has_manifest = EXCLUDED.has_manifest, has_weights = EXCLUDED.has_weights, state = 'ready'`,
		*id, *name, *s3URI, *nfsPath, *hasManifest, *hasWeights)
	if err != nil {
		return err
	}
	fmt.Fprintf(stdout, "registered dataset %s\n", *id)
	return nil
}
