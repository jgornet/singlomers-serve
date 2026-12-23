package storage_test

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"math"
	"net/http"
	"testing"

	"github.com/google/uuid"

	"github.com/jgornet/singlomers-serve/server/internal/storage"
	"github.com/jgornet/singlomers-serve/server/internal/store"
)

func makeNpyFloat32(vals []float32) ([]byte, int64) {
	hdr := "{'descr': '<f4', 'fortran_order': False, 'shape': (" + string(rune('0'+len(vals))) + ",), }"
	// Pad header to 64-byte alignment per .npy v1.0 spec.
	for (10+len(hdr)+1)%16 != 0 {
		hdr += " "
	}
	hdr += "\n"
	var buf bytes.Buffer
	buf.WriteString("\x93NUMPY\x01\x00")
	_ = binary.Write(&buf, binary.LittleEndian, uint16(len(hdr)))
	buf.WriteString(hdr)
	offset := int64(buf.Len())
	for _, v := range vals {
		_ = binary.Write(&buf, binary.LittleEndian, math.Float32bits(v))
	}
	return buf.Bytes(), offset
}

func makeNpyInt32(vals []int32) ([]byte, int64) {
	hdr := "{'descr': '<i4', 'fortran_order': False, 'shape': (" + string(rune('0'+len(vals))) + ",), }"
	for (10+len(hdr)+1)%16 != 0 {
		hdr += " "
	}
	hdr += "\n"
	var buf bytes.Buffer
	buf.WriteString("\x93NUMPY\x01\x00")
	_ = binary.Write(&buf, binary.LittleEndian, uint16(len(hdr)))
	buf.WriteString(hdr)
	offset := int64(buf.Len())
	for _, v := range vals {
		_ = binary.Write(&buf, binary.LittleEndian, uint32(v))
	}
	return buf.Bytes(), offset
}

func TestT15ObjectStoreRoutingSignerMultipartPromoteAndRangeNpy(t *testing.T) {
	ctx := context.Background()
	fake := storage.NewFakeS3("singlomers-gke-hot", "singlomers-gke")
	defer fake.Close()

	obj, err := storage.New(storage.Config{
		GCSHot: storage.BucketConfig{
			Bucket: "singlomers-gke-hot", Endpoint: fake.URL(), Region: "us-central1",
			AccessKeyID: "gcs-key", SecretAccessKey: "gcs-secret", ForcePathStyle: true,
		},
		Wasabi: storage.BucketConfig{
			Bucket: "singlomers-gke", Endpoint: fake.URL(), Region: "us-east-1",
			AccessKeyID: "was-key", SecretAccessKey: "was-secret", ForcePathStyle: true,
		},
		CacheDir: t.TempDir(),
		MaxCache: 1 << 20,
	})
	if err != nil {
		t.Fatal(err)
	}

	// 1. SignJobKey attempt-prefix fencing & multipart upload.
	jobID := uuid.New()
	specBytes, _ := json.Marshal(store.JobSpecEnvelope{
		AllowedReads: []store.AllowedRead{
			{Bucket: "singlomers-gke", Key: "samples/abc/sample.h5ad"},
		},
	})
	job := store.CPUJob{ID: jobID, Attempt: 1, Spec: specBytes}

	// Allowed read passes; disallowed read fails with ErrKeyOutOfScope.
	if _, err := obj.SignJobKey(ctx, job, "singlomers-gke", "GET", "samples/abc/sample.h5ad", 0, ""); err != nil {
		t.Fatalf("allowed GET sign failed: %v", err)
	}
	if _, err := obj.SignJobKey(ctx, job, "singlomers-gke", "GET", "samples/other/sample.h5ad", 0, ""); !errors.Is(err, storage.ErrKeyOutOfScope) {
		t.Fatalf("disallowed GET got %v, want ErrKeyOutOfScope", err)
	}
	// Disallowed direct write to canonical key fails with ErrKeyOutOfScope.
	if _, err := obj.SignJobKey(ctx, job, "singlomers-gke", "PUT", "samples/abc/sample.h5ad", 0, ""); !errors.Is(err, storage.ErrKeyOutOfScope) {
		t.Fatalf("direct canonical PUT got %v, want ErrKeyOutOfScope", err)
	}

	// Multipart upload inside cpu-jobs/<id>/a1/out/sample.h5ad + server-side PromoteObject to canonical key.
	stagingKey := "cpu-jobs/" + jobID.String() + "/a1/out/sample.h5ad"
	mpInit, err := obj.SignJobKey(ctx, job, "singlomers-gke", "MP_INIT", stagingKey, 0, "")
	if err != nil || mpInit.UploadID == "" {
		t.Fatalf("MP_INIT failed: %+v err=%v", mpInit, err)
	}
	part1URL, err := obj.SignJobKey(ctx, job, "singlomers-gke", "MP_PART", stagingKey, 1, mpInit.UploadID)
	if err != nil {
		t.Fatal(err)
	}
	part2URL, err := obj.SignJobKey(ctx, job, "singlomers-gke", "MP_PART", stagingKey, 2, mpInit.UploadID)
	if err != nil {
		t.Fatal(err)
	}
	uploadPart := func(u string, body []byte) string {
		req, _ := http.NewRequestWithContext(ctx, http.MethodPut, u, bytes.NewReader(body))
		resp, err := http.DefaultClient.Do(req)
		if err != nil || resp.StatusCode != 200 {
			t.Fatalf("upload part failed: err=%v resp=%v", err, resp)
		}
		defer resp.Body.Close()
		_, _ = io.ReadAll(resp.Body)
		return resp.Header.Get("ETag")
	}
	etag1 := uploadPart(part1URL.URL, []byte("hello-"))
	etag2 := uploadPart(part2URL.URL, []byte("h5ad"))
	if err := obj.CompleteMultipart(ctx, job, "singlomers-gke", stagingKey, mpInit.UploadID, []storage.CompletedPart{
		{PartNumber: 1, ETag: etag1}, {PartNumber: 2, ETag: etag2},
	}); err != nil {
		t.Fatalf("CompleteMultipart failed: %v", err)
	}

	// AbortMultipart drops an open upload of the attempt, twice with no fault, and no upload of another prefix (T23).
	open, err := obj.SignJobKey(ctx, job, "singlomers-gke", "MP_INIT", stagingKey, 0, "")
	if err != nil || fake.OpenUploads() != 1 {
		t.Fatalf("MP_INIT: %v, %d open uploads", err, fake.OpenUploads())
	}
	if err := obj.AbortMultipart(ctx, job, "singlomers-gke", "cpu-jobs/"+jobID.String()+"/a2/out/x", open.UploadID); !errors.Is(err, storage.ErrKeyOutOfScope) {
		t.Fatalf("abort in the prefix of another attempt got %v, want ErrKeyOutOfScope", err)
	}
	for range 2 {
		if err := obj.AbortMultipart(ctx, job, "singlomers-gke", stagingKey, open.UploadID); err != nil {
			t.Fatalf("AbortMultipart: %v", err)
		}
	}
	if fake.OpenUploads() != 0 {
		t.Fatalf("%d uploads stay open", fake.OpenUploads())
	}

	// Promote staged object to canonical key; reject invalid target.
	if err := obj.PromoteObject(ctx, "singlomers-gke", stagingKey, "evil/path.h5ad", 10); !errors.Is(err, storage.ErrInvalidTarget) {
		t.Fatalf("invalid target got %v, want ErrInvalidTarget", err)
	}
	if err := obj.PromoteObject(ctx, "singlomers-gke", stagingKey, "samples/abc123/sample.h5ad", 10); err != nil {
		t.Fatalf("PromoteObject failed: %v", err)
	}
	got, err := obj.GetBytes(ctx, "singlomers-gke", "samples/abc123/sample.h5ad")
	if err != nil || string(got) != "hello-h5ad" {
		t.Fatalf("promoted bytes = %q err=%v", string(got), err)
	}

	// 2. HTTP Range .npy CSC gene slice read + ParseNpyHeader.
	dataNpy, dataOff := makeNpyFloat32([]float32{1.5, 2.5, 4.0})
	idxNpy, idxOff := makeNpyInt32([]int32{0, 3, 2})
	hdr, err := storage.ParseNpyHeader(dataNpy)
	if err != nil || hdr.HeaderBytes != dataOff || hdr.ItemSize != 4 {
		t.Fatalf("ParseNpyHeader: %+v err=%v", hdr, err)
	}
	if err := obj.PutBytes(ctx, "singlomers-gke-hot", "gen/g1/X.csc/data.npy", dataNpy, "application/octet-stream"); err != nil {
		t.Fatal(err)
	}
	if err := obj.PutBytes(ctx, "singlomers-gke-hot", "gen/g1/X.csc/indices.npy", idxNpy, "application/octet-stream"); err != nil {
		t.Fatal(err)
	}
	man := storage.SampleManifest{
		Version: 1, Cells: 4, Genes: 2,
		CSC: storage.CSCMeta{
			DataKey: "gen/g1/X.csc/data.npy", DataHeaderBytes: dataOff, DataItemSize: 4,
			IndicesKey: "gen/g1/X.csc/indices.npy", IndicesHeaderBytes: idxOff, IndicesItemSize: 4,
			Indptr: []int64{0, 2, 3},
		},
	}
	manBytes, _ := json.Marshal(man)
	if err := obj.PutBytes(ctx, "singlomers-gke-hot", "gen/g1/columns/manifest.json", manBytes, "application/json"); err != nil {
		t.Fatal(err)
	}
	g0, err := obj.ReadGeneColumn(ctx, "g1", 0)
	if err != nil || len(g0) != 4 || g0[0] != 1.5 || g0[1] != 0 || g0[3] != 2.5 {
		t.Fatalf("gene 0 slice unexpected: %v err=%v", g0, err)
	}
	g1, err := obj.ReadGeneColumn(ctx, "g1", 1)
	if err != nil || g1[2] != 4.0 {
		t.Fatalf("gene 1 slice unexpected: %v err=%v", g1, err)
	}
}

func TestStatAndStreams(t *testing.T) {
	ctx := context.Background()
	fake := storage.NewFakeS3("hot", "cold")
	defer fake.Close()
	bucket := func(name string) storage.BucketConfig {
		return storage.BucketConfig{Bucket: name, Endpoint: fake.URL(), AccessKeyID: "a", SecretAccessKey: "b", ForcePathStyle: true}
	}
	cache := t.TempDir()
	obj, err := storage.New(storage.Config{GCSHot: bucket("hot"), Wasabi: bucket("cold"), CacheDir: cache, MaxCache: 1 << 20})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := obj.StatObject(ctx, "hot", "none"); !errors.Is(err, storage.ErrObjectNotFound) {
		t.Fatalf("stat of a missing object: %v", err)
	}
	if _, err := obj.GetStream(ctx, "hot", "none"); !errors.Is(err, storage.ErrObjectNotFound) {
		t.Fatalf("stream of a missing object: %v", err)
	}
	fake.Put("hot", "request", []byte("REQUEST"))
	if info, err := obj.StatObject(ctx, "hot", "request"); err != nil || info.Size != 7 {
		t.Fatalf("stat: %+v %v", info, err)
	}
	body, err := obj.GetStream(ctx, "hot", "request")
	if err != nil {
		t.Fatal(err)
	}
	raw, _ := io.ReadAll(body)
	body.Close()
	if string(raw) != "REQUEST" {
		t.Fatalf("stream: %q", raw)
	}
	fake.Put("hot", "request", []byte("NEW")) // a stream does not fill the disk cache
	if raw, err := obj.GetBytes(ctx, "hot", "request"); err != nil || string(raw) != "NEW" {
		t.Fatalf("after the stream, GetBytes gives %q %v", raw, err)
	}

	// io.MultiReader hides the length and the seek, as an HTTP body does.
	stream := func(text string) io.Reader { return io.MultiReader(bytes.NewReader([]byte(text))) }
	if err := obj.PutStream(ctx, "cold", "out", stream("OUTPUT"), 6, "application/x-npy"); err != nil {
		t.Fatal(err)
	}
	if data, ct, _ := fake.Get("cold", "out"); string(data) != "OUTPUT" || ct != "application/x-npy" {
		t.Fatalf("stored %q %s", data, ct)
	}
	if err := obj.PutStream(ctx, "cold", "short", stream("OUT"), 6, ""); err == nil || fake.Has("cold", "short") {
		t.Fatalf("a short stream stored an object: %v", err)
	}
}
