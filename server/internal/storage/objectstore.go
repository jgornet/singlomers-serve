package storage

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/url"
	"regexp"
	"strings"
	"time"

	"github.com/aws/aws-sdk-go-v2/aws"
	v4 "github.com/aws/aws-sdk-go-v2/aws/signer/v4"
	"github.com/aws/aws-sdk-go-v2/credentials"
	"github.com/aws/aws-sdk-go-v2/service/s3"
	"github.com/aws/aws-sdk-go-v2/service/s3/types"
	"github.com/aws/smithy-go"
	"github.com/aws/smithy-go/middleware"
	smithyhttp "github.com/aws/smithy-go/transport/http"

	"github.com/jgornet/singlomers-serve/server/internal/store"
)

var (
	ErrKeyOutOfScope  = errors.New("object key outside job scope")
	ErrInvalidSignOp  = errors.New("unsupported signing operation")
	ErrInvalidTarget  = errors.New("promotion target key outside canonical allowlist")
	ErrUnknownBucket  = errors.New("unknown storage bucket")
	ErrObjectNotFound = errors.New("object not found")
)

const MultipartCopyThreshold int64 = 5 << 30 // 5 GiB S3 single-copy / single-PUT bound

type BucketConfig struct {
	Bucket          string
	Endpoint        string
	Region          string
	AccessKeyID     string
	SecretAccessKey string
	ForcePathStyle  bool
}

type Config struct {
	GCSHot   BucketConfig
	Wasabi   BucketConfig
	CacheDir string
	MaxCache int64
}

type SignedURL struct {
	URL      string            `json:"url"`
	Method   string            `json:"method"`
	Headers  map[string]string `json:"headers,omitempty"`
	UploadID string            `json:"upload_id,omitempty"`
	Expires  time.Time         `json:"expires_at"`
}

type CompletedPart struct {
	PartNumber int32  `json:"part_number"`
	ETag       string `json:"etag"`
}

type ObjectInfo struct {
	Key          string
	Size         int64
	LastModified time.Time
}

type ObjectStore struct {
	gcsBucket    string
	wasabiBucket string
	gcsClient    *s3.Client
	gcsPresign   *s3.PresignClient
	wasabiClient *s3.Client
	wasabiSign   *s3.PresignClient
	lru          *DiskLRU
}

func newS3Client(cfg BucketConfig) (*s3.Client, *s3.PresignClient) {
	region := cfg.Region
	if region == "" {
		region = "us-east-1"
	}
	awsCfg := aws.Config{
		Region:                     region,
		Credentials:                credentials.NewStaticCredentialsProvider(cfg.AccessKeyID, cfg.SecretAccessKey, ""),
		RequestChecksumCalculation: aws.RequestChecksumCalculationWhenRequired,
		ResponseChecksumValidation: aws.ResponseChecksumValidationWhenRequired,
	}
	baseOpts := func(o *s3.Options) {
		if cfg.Endpoint != "" {
			o.BaseEndpoint = aws.String(cfg.Endpoint)
		}
		o.UsePathStyle = cfg.ForcePathStyle ||
			strings.Contains(cfg.Endpoint, "storage.googleapis.com") ||
			strings.Contains(cfg.Endpoint, "wasabisys.com")
	}
	cliOpts := []func(*s3.Options){baseOpts}
	if strings.Contains(cfg.Endpoint, "storage.googleapis.com") {
		// GCS XML API rejects SigV4 signatures covering Accept-Encoding: identity added by aws-sdk-go-v2.
		// Insert right before "Signing" on the normal client; keep presign on a separate clean client.
		cliOpts = append(cliOpts, func(o *s3.Options) {
			o.APIOptions = append(o.APIOptions, func(stack *middleware.Stack) error {
				return stack.Finalize.Insert(middleware.FinalizeMiddlewareFunc("StripAcceptEncodingForGCS", func(
					ctx context.Context, in middleware.FinalizeInput, next middleware.FinalizeHandler,
				) (middleware.FinalizeOutput, middleware.Metadata, error) {
					if req, ok := in.Request.(*smithyhttp.Request); ok {
						req.Header.Del("Accept-Encoding")
					}
					return next.HandleFinalize(ctx, in)
				}), "Signing", middleware.Before)
			})
		})
	}
	cli := s3.NewFromConfig(awsCfg, cliOpts...)
	presignCli := s3.NewPresignClient(s3.NewFromConfig(awsCfg, baseOpts))
	return cli, presignCli
}

func New(cfg Config) (*ObjectStore, error) {
	var lru *DiskLRU
	if cfg.CacheDir != "" {
		var err error
		lru, err = NewDiskLRU(cfg.CacheDir, cfg.MaxCache)
		if err != nil {
			return nil, err
		}
	}
	gcsCli, gcsPre := newS3Client(cfg.GCSHot)
	wasCli, wasPre := newS3Client(cfg.Wasabi)
	return &ObjectStore{
		gcsBucket:    cfg.GCSHot.Bucket,
		wasabiBucket: cfg.Wasabi.Bucket,
		gcsClient:    gcsCli,
		gcsPresign:   gcsPre,
		wasabiClient: wasCli,
		wasabiSign:   wasPre,
		lru:          lru,
	}, nil
}

func (o *ObjectStore) GCSBucket() string    { return o.gcsBucket }
func (o *ObjectStore) WasabiBucket() string { return o.wasabiBucket }

func (o *ObjectStore) clientFor(bucket string) (*s3.Client, *s3.PresignClient, error) {
	switch bucket {
	case o.gcsBucket:
		return o.gcsClient, o.gcsPresign, nil
	case o.wasabiBucket:
		return o.wasabiClient, o.wasabiSign, nil
	default:
		return nil, nil, fmt.Errorf("%w: %q", ErrUnknownBucket, bucket)
	}
}

func isNotFoundErr(err error) bool {
	if err == nil {
		return false
	}
	var noKey *types.NoSuchKey
	if errors.As(err, &noKey) {
		return true
	}
	var apiErr smithy.APIError
	if errors.As(err, &apiErr) {
		code := apiErr.ErrorCode()
		return code == "NoSuchKey" || code == "NotFound" || code == "404"
	}
	return false
}

func (o *ObjectStore) PutBytes(ctx context.Context, bucket, key string, data []byte, contentType string) error {
	cli, _, err := o.clientFor(bucket)
	if err != nil {
		return err
	}
	in := &s3.PutObjectInput{
		Bucket: aws.String(bucket),
		Key:    aws.String(key),
		Body:   bytes.NewReader(data),
	}
	if contentType != "" {
		in.ContentType = aws.String(contentType)
	}
	_, err = cli.PutObject(ctx, in)
	if err == nil && bucket == o.gcsBucket && o.lru != nil {
		o.lru.Put(bucket+"/"+key, data)
	}
	return err
}

// PutStream writes an object with 1 PutObject call, so a failed stream leaves no partial object. size is the length of
// the body, or -1 when it is not known. S3 services can refuse a stream with no length.
func (o *ObjectStore) PutStream(ctx context.Context, bucket, key string, body io.Reader, size int64, contentType string) error {
	cli, _, err := o.clientFor(bucket)
	if err != nil {
		return err
	}
	in := &s3.PutObjectInput{
		Bucket: aws.String(bucket),
		Key:    aws.String(key),
		Body:   body,
	}
	if size >= 0 {
		in.ContentLength = aws.Int64(size)
	}
	if contentType != "" {
		in.ContentType = aws.String(contentType)
	}
	_, err = cli.PutObject(ctx, in, s3.WithAPIOptions(v4.SwapComputePayloadSHA256ForUnsignedPayloadMiddleware))
	return err
}

func (o *ObjectStore) GetBytes(ctx context.Context, bucket, key string) ([]byte, error) {
	if bucket == o.gcsBucket && o.lru != nil {
		if hit, ok := o.lru.Get(bucket + "/" + key); ok {
			return hit, nil
		}
	}
	cli, _, err := o.clientFor(bucket)
	if err != nil {
		return nil, err
	}
	resp, err := cli.GetObject(ctx, &s3.GetObjectInput{
		Bucket: aws.String(bucket),
		Key:    aws.String(key),
	})
	if err != nil {
		if isNotFoundErr(err) {
			return nil, ErrObjectNotFound
		}
		return nil, err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}
	if bucket == o.gcsBucket && o.lru != nil {
		o.lru.Put(bucket+"/"+key, raw)
	}
	return raw, nil
}

// StatObject reads the size of an object with a HEAD request. ErrObjectNotFound for an object that is not there.
func (o *ObjectStore) StatObject(ctx context.Context, bucket, key string) (ObjectInfo, error) {
	cli, _, err := o.clientFor(bucket)
	if err != nil {
		return ObjectInfo{}, err
	}
	resp, err := cli.HeadObject(ctx, &s3.HeadObjectInput{Bucket: aws.String(bucket), Key: aws.String(key)})
	if err != nil {
		if isNotFoundErr(err) {
			return ObjectInfo{}, ErrObjectNotFound
		}
		return ObjectInfo{}, err
	}
	return ObjectInfo{Key: key, Size: aws.ToInt64(resp.ContentLength), LastModified: aws.ToTime(resp.LastModified)}, nil
}

// GetStream opens an object. It does not read or fill the disk cache: a request object has up to 256 MiB.
func (o *ObjectStore) GetStream(ctx context.Context, bucket, key string) (io.ReadCloser, error) {
	cli, _, err := o.clientFor(bucket)
	if err != nil {
		return nil, err
	}
	resp, err := cli.GetObject(ctx, &s3.GetObjectInput{Bucket: aws.String(bucket), Key: aws.String(key)})
	if err != nil {
		if isNotFoundErr(err) {
			return nil, ErrObjectNotFound
		}
		return nil, err
	}
	return resp.Body, nil
}

func (o *ObjectStore) ReadRangeGCS(ctx context.Context, key string, startByte, endByte int64) ([]byte, error) {
	rangeHeader := fmt.Sprintf("bytes=%d-%d", startByte, endByte)
	resp, err := o.gcsClient.GetObject(ctx, &s3.GetObjectInput{
		Bucket: aws.String(o.gcsBucket),
		Key:    aws.String(key),
		Range:  aws.String(rangeHeader),
	})
	if err != nil {
		if isNotFoundErr(err) {
			return nil, ErrObjectNotFound
		}
		return nil, err
	}
	defer resp.Body.Close()
	return io.ReadAll(resp.Body)
}

func (o *ObjectStore) PresignDownload(ctx context.Context, key string, ttl time.Duration) (string, error) {
	if ttl <= 0 {
		ttl = 15 * time.Minute
	}
	req, err := o.wasabiSign.PresignGetObject(ctx, &s3.GetObjectInput{
		Bucket: aws.String(o.wasabiBucket),
		Key:    aws.String(key),
	}, s3.WithPresignExpires(ttl))
	if err != nil {
		return "", err
	}
	return req.URL, nil
}

func (o *ObjectStore) SignJobKey(
	ctx context.Context, job store.CPUJob, bucket, op, key string, partNumber int32, uploadID string,
) (SignedURL, error) {
	cli, presign, err := o.clientFor(bucket)
	if err != nil {
		return SignedURL{}, err
	}
	cleanKey := strings.TrimPrefix(key, "/")
	if strings.Contains(cleanKey, "..") {
		return SignedURL{}, ErrKeyOutOfScope
	}
	genPrefix := fmt.Sprintf("gen/j%s-a%d/", job.ID.String(), job.Attempt)
	jobPrefix := fmt.Sprintf("cpu-jobs/%s/a%d/", job.ID.String(), job.Attempt)

	ttl := 15 * time.Minute
	exp := time.Now().UTC().Add(ttl)

	switch op {
	case "GET":
		if !job.AllowsReadKey(bucket, cleanKey) {
			return SignedURL{}, ErrKeyOutOfScope
		}
		req, err := presign.PresignGetObject(ctx, &s3.GetObjectInput{
			Bucket: aws.String(bucket), Key: aws.String(cleanKey),
		}, s3.WithPresignExpires(ttl))
		if err != nil {
			return SignedURL{}, err
		}
		return SignedURL{URL: req.URL, Method: req.Method, Expires: exp}, nil

	case "PUT":
		if !strings.HasPrefix(cleanKey, genPrefix) && !strings.HasPrefix(cleanKey, jobPrefix) {
			return SignedURL{}, ErrKeyOutOfScope
		}
		req, err := presign.PresignPutObject(ctx, &s3.PutObjectInput{
			Bucket: aws.String(bucket), Key: aws.String(cleanKey),
		}, s3.WithPresignExpires(ttl))
		if err != nil {
			return SignedURL{}, err
		}
		return SignedURL{URL: req.URL, Method: req.Method, Expires: exp}, nil

	case "MP_INIT":
		if !strings.HasPrefix(cleanKey, genPrefix) && !strings.HasPrefix(cleanKey, jobPrefix) {
			return SignedURL{}, ErrKeyOutOfScope
		}
		out, err := cli.CreateMultipartUpload(ctx, &s3.CreateMultipartUploadInput{
			Bucket: aws.String(bucket), Key: aws.String(cleanKey),
		})
		if err != nil {
			return SignedURL{}, err
		}
		return SignedURL{UploadID: aws.ToString(out.UploadId), Expires: exp}, nil

	case "MP_PART":
		if !strings.HasPrefix(cleanKey, genPrefix) && !strings.HasPrefix(cleanKey, jobPrefix) {
			return SignedURL{}, ErrKeyOutOfScope
		}
		if uploadID == "" || partNumber < 1 {
			return SignedURL{}, fmt.Errorf("MP_PART requires upload_id and part_number >= 1")
		}
		req, err := presign.PresignUploadPart(ctx, &s3.UploadPartInput{
			Bucket:     aws.String(bucket),
			Key:        aws.String(cleanKey),
			UploadId:   aws.String(uploadID),
			PartNumber: aws.Int32(partNumber),
		}, s3.WithPresignExpires(ttl))
		if err != nil {
			return SignedURL{}, err
		}
		return SignedURL{URL: req.URL, Method: req.Method, UploadID: uploadID, Expires: exp}, nil

	default:
		return SignedURL{}, fmt.Errorf("%w: %q", ErrInvalidSignOp, op)
	}
}

func (o *ObjectStore) CompleteMultipart(
	ctx context.Context, job store.CPUJob, bucket, key, uploadID string, parts []CompletedPart,
) error {
	cli, _, err := o.clientFor(bucket)
	if err != nil {
		return err
	}
	if !inAttemptPrefixes(job, key) {
		return ErrKeyOutOfScope
	}
	s3Parts := make([]types.CompletedPart, len(parts))
	for i, p := range parts {
		s3Parts[i] = types.CompletedPart{
			PartNumber: aws.Int32(p.PartNumber),
			ETag:       aws.String(p.ETag),
		}
	}
	_, err = cli.CompleteMultipartUpload(ctx, &s3.CompleteMultipartUploadInput{
		Bucket:   aws.String(bucket),
		Key:      aws.String(key),
		UploadId: aws.String(uploadID),
		MultipartUpload: &types.CompletedMultipartUpload{
			Parts: s3Parts,
		},
	})
	return err
}

// AbortMultipart drops the parts of an upload that a worker did not complete. An upload that is gone is not a fault.
func (o *ObjectStore) AbortMultipart(ctx context.Context, job store.CPUJob, bucket, key, uploadID string) error {
	cli, _, err := o.clientFor(bucket)
	if err != nil {
		return err
	}
	if !inAttemptPrefixes(job, key) {
		return ErrKeyOutOfScope
	}
	if uploadID == "" {
		return errors.New("upload_id is required")
	}
	_, err = cli.AbortMultipartUpload(ctx, &s3.AbortMultipartUploadInput{
		Bucket: aws.String(bucket), Key: aws.String(key), UploadId: aws.String(uploadID),
	})
	var gone *types.NoSuchUpload
	if errors.As(err, &gone) {
		return nil
	}
	return err
}

// inAttemptPrefixes says if a key is below 1 of the 2 prefixes that this attempt of the job can write.
func inAttemptPrefixes(job store.CPUJob, key string) bool {
	return strings.HasPrefix(key, fmt.Sprintf("gen/j%s-a%d/", job.ID, job.Attempt)) ||
		strings.HasPrefix(key, fmt.Sprintf("cpu-jobs/%s/a%d/", job.ID, job.Attempt))
}

var canonicalTargetPatterns = []*regexp.Regexp{
	regexp.MustCompile(`^samples/[a-zA-Z0-9_-]+/sample\.h5ad$`),
	regexp.MustCompile(`^classifiers/[a-zA-Z0-9_-]+/classifier\.skops$`),
	regexp.MustCompile(`^training/[0-9]+/inputs/[a-zA-Z0-9_-]+\.h5ad$`),
	regexp.MustCompile(`^training/[0-9]+/classifier/(classifier\.skops|metrics\.json)$`),
}

func ValidateCanonicalTarget(dstKey string) error {
	if strings.Contains(dstKey, "..") {
		return ErrInvalidTarget
	}
	for _, re := range canonicalTargetPatterns {
		if re.MatchString(dstKey) {
			return nil
		}
	}
	return fmt.Errorf("%w: %q", ErrInvalidTarget, dstKey)
}

func (o *ObjectStore) PromoteObject(ctx context.Context, bucket, srcKey, dstKey string, sizeBytes int64) error {
	if err := ValidateCanonicalTarget(dstKey); err != nil {
		return err
	}
	cli, _, err := o.clientFor(bucket)
	if err != nil {
		return err
	}
	copySource := url.PathEscape(bucket + "/" + srcKey)
	if sizeBytes <= MultipartCopyThreshold {
		_, err := cli.CopyObject(ctx, &s3.CopyObjectInput{
			Bucket:     aws.String(bucket),
			Key:        aws.String(dstKey),
			CopySource: aws.String(copySource),
		})
		return err
	}
	return o.multipartCopyObject(ctx, cli, bucket, copySource, dstKey, sizeBytes)
}

func (o *ObjectStore) multipartCopyObject(ctx context.Context, cli *s3.Client, bucket, copySource, dstKey string, sizeBytes int64) error {
	initOut, err := cli.CreateMultipartUpload(ctx, &s3.CreateMultipartUploadInput{
		Bucket: aws.String(bucket), Key: aws.String(dstKey),
	})
	if err != nil {
		return err
	}
	uploadID := aws.ToString(initOut.UploadId)
	const partSize int64 = 512 << 20 // 512 MiB parts
	var parts []types.CompletedPart
	var partNum int32 = 1
	for offset := int64(0); offset < sizeBytes; offset += partSize {
		end := offset + partSize - 1
		if end >= sizeBytes {
			end = sizeBytes - 1
		}
		cp, err := cli.UploadPartCopy(ctx, &s3.UploadPartCopyInput{
			Bucket:          aws.String(bucket),
			Key:             aws.String(dstKey),
			UploadId:        aws.String(uploadID),
			PartNumber:      aws.Int32(partNum),
			CopySource:      aws.String(copySource),
			CopySourceRange: aws.String(fmt.Sprintf("bytes=%d-%d", offset, end)),
		})
		if err != nil {
			_, _ = cli.AbortMultipartUpload(context.Background(), &s3.AbortMultipartUploadInput{
				Bucket: aws.String(bucket), Key: aws.String(dstKey), UploadId: aws.String(uploadID),
			})
			return err
		}
		parts = append(parts, types.CompletedPart{
			PartNumber: aws.Int32(partNum),
			ETag:       cp.CopyPartResult.ETag,
		})
		partNum++
	}
	_, err = cli.CompleteMultipartUpload(ctx, &s3.CompleteMultipartUploadInput{
		Bucket:          aws.String(bucket),
		Key:             aws.String(dstKey),
		UploadId:        aws.String(uploadID),
		MultipartUpload: &types.CompletedMultipartUpload{Parts: parts},
	})
	return err
}

func (o *ObjectStore) ReadJobResultIfExists(ctx context.Context, key string) (store.JobResultFile, bool, error) {
	raw, err := o.GetBytes(ctx, o.gcsBucket, key)
	if errors.Is(err, ErrObjectNotFound) {
		return store.JobResultFile{}, false, nil
	}
	if err != nil {
		return store.JobResultFile{}, false, err
	}
	var res store.JobResultFile
	if err := json.Unmarshal(raw, &res); err != nil {
		return store.JobResultFile{}, false, err
	}
	return res, true, nil
}

func (o *ObjectStore) ListObjects(ctx context.Context, bucket, prefix string) ([]ObjectInfo, error) {
	cli, _, err := o.clientFor(bucket)
	if err != nil {
		return nil, err
	}
	var out []ObjectInfo
	var token *string
	for {
		resp, err := cli.ListObjectsV2(ctx, &s3.ListObjectsV2Input{
			Bucket:            aws.String(bucket),
			Prefix:            aws.String(prefix),
			ContinuationToken: token,
		})
		if err != nil {
			return nil, err
		}
		for _, obj := range resp.Contents {
			var lm time.Time
			if obj.LastModified != nil {
				lm = *obj.LastModified
			}
			out = append(out, ObjectInfo{
				Key:          aws.ToString(obj.Key),
				Size:         aws.ToInt64(obj.Size),
				LastModified: lm,
			})
		}
		if !aws.ToBool(resp.IsTruncated) {
			break
		}
		token = resp.NextContinuationToken
	}
	return out, nil
}

func (o *ObjectStore) DeleteObject(ctx context.Context, bucket, key string) error {
	cli, _, err := o.clientFor(bucket)
	if err != nil {
		return err
	}
	_, err = cli.DeleteObject(ctx, &s3.DeleteObjectInput{
		Bucket: aws.String(bucket),
		Key:    aws.String(key),
	})
	return err
}

func (o *ObjectStore) DeletePrefix(ctx context.Context, bucket, prefix string) (int, error) {
	objs, err := o.ListObjects(ctx, bucket, prefix)
	if err != nil {
		return 0, err
	}
	deleted := 0
	for _, obj := range objs {
		if err := o.DeleteObject(ctx, bucket, obj.Key); err != nil {
			return deleted, err
		}
		deleted++
	}
	return deleted, nil
}

func (o *ObjectStore) DeleteUnreachableOlderThan(
	ctx context.Context, cutoff time.Time, keepKeys map[string]struct{}, keepPrefixes map[string]struct{},
) (int, error) {
	deleted := 0
	for _, bucket := range []string{o.gcsBucket, o.wasabiBucket} {
		for _, rootPrefix := range []string{"gen/", "cpu-jobs/"} {
			objs, err := o.ListObjects(ctx, bucket, rootPrefix)
			if err != nil {
				return deleted, err
			}
			for _, obj := range objs {
				if !obj.LastModified.IsZero() && obj.LastModified.After(cutoff) {
					continue
				}
				if _, ok := keepKeys[obj.Key]; ok {
					continue
				}
				protected := false
				for p := range keepPrefixes {
					if strings.HasPrefix(obj.Key, p) {
						protected = true
						break
					}
				}
				if protected {
					continue
				}
				if err := o.DeleteObject(ctx, bucket, obj.Key); err != nil {
					return deleted, err
				}
				deleted++
			}
		}
	}
	return deleted, nil
}
