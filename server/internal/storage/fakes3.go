package storage

import (
	"bytes"
	"crypto/md5"
	"encoding/hex"
	"encoding/xml"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

type fakeObj struct {
	Data        []byte
	ContentType string
	ETag        string
	LastMod     time.Time
}

type fakeMP struct {
	Bucket string
	Key    string
	Parts  map[int][]byte
}

// FakeS3 is an in-memory path-style S3-compatible HTTP server for unit, integration, and E2E tests.
type FakeS3 struct {
	mu      sync.Mutex
	buckets map[string]map[string]*fakeObj
	uploads map[string]*fakeMP
	nextID  int
	Server  *httptest.Server

	failPuts atomic.Bool
}

// FailPuts makes each PutObject call fail until it is called with false.
func (f *FakeS3) FailPuts(fail bool) { f.failPuts.Store(fail) }

func NewFakeS3(buckets ...string) *FakeS3 {
	f := &FakeS3{
		buckets: make(map[string]map[string]*fakeObj),
		uploads: make(map[string]*fakeMP),
	}
	for _, b := range buckets {
		f.buckets[b] = make(map[string]*fakeObj)
	}
	f.Server = httptest.NewServer(f)
	return f
}

func (f *FakeS3) Close() { f.Server.Close() }

func (f *FakeS3) URL() string { return f.Server.URL }

func (f *FakeS3) SetModTime(bucket, key string, t time.Time) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if b, ok := f.buckets[bucket]; ok {
		if o, ok := b[key]; ok {
			o.LastMod = t
		}
	}
}

func (f *FakeS3) Has(bucket, key string) bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	_, ok := f.buckets[bucket][key]
	return ok
}

// OpenUploads returns the number of multipart uploads with no complete and no abort.
func (f *FakeS3) OpenUploads() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.uploads)
}

// Put stores an object, for the setup of a test.
func (f *FakeS3) Put(bucket, key string, data []byte) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.putLocked(bucket, key, data, "application/octet-stream")
}

// Get returns the bytes and the content type of an object, for the checks of a test.
func (f *FakeS3) Get(bucket, key string) ([]byte, string, bool) {
	f.mu.Lock()
	defer f.mu.Unlock()
	obj, ok := f.buckets[bucket][key]
	if !ok {
		return nil, "", false
	}
	return obj.Data, obj.ContentType, true
}

func (f *FakeS3) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	path := strings.TrimPrefix(r.URL.Path, "/")
	parts := strings.SplitN(path, "/", 2)
	bucket := parts[0]
	key := ""
	if len(parts) == 2 {
		key = parts[1]
	}

	q := r.URL.Query()
	switch {
	case r.Method == http.MethodGet && key == "" && q.Get("list-type") == "2":
		f.handleListV2(w, bucket, q.Get("prefix"))
	case r.Method == http.MethodPost && q.Has("uploads"):
		f.handleCreateMP(w, bucket, key)
	case r.Method == http.MethodPost && q.Get("uploadId") != "":
		f.handleCompleteMP(w, bucket, key, q.Get("uploadId"), r)
	case r.Method == http.MethodDelete && q.Get("uploadId") != "":
		f.mu.Lock()
		_, open := f.uploads[q.Get("uploadId")]
		delete(f.uploads, q.Get("uploadId"))
		f.mu.Unlock()
		if !open {
			w.Header().Set("Content-Type", "application/xml")
			w.WriteHeader(http.StatusNotFound)
			_, _ = fmt.Fprint(w, `<Error><Code>NoSuchUpload</Code><Message>gone</Message></Error>`)
			return
		}
		w.WriteHeader(http.StatusNoContent)
	case r.Method == http.MethodPut && q.Get("uploadId") != "" && q.Get("partNumber") != "":
		f.handleUploadPart(w, r, q.Get("uploadId"), q.Get("partNumber"))
	case r.Method == http.MethodPut && r.Header.Get("X-Amz-Copy-Source") != "":
		f.handleCopy(w, bucket, key, r.Header.Get("X-Amz-Copy-Source"))
	case r.Method == http.MethodPut:
		f.handlePut(w, bucket, key, r)
	case r.Method == http.MethodHead:
		f.handleHead(w, bucket, key)
	case r.Method == http.MethodGet:
		f.handleGet(w, bucket, key, r.Header.Get("Range"))
	case r.Method == http.MethodDelete:
		f.mu.Lock()
		if b, ok := f.buckets[bucket]; ok {
			delete(b, key)
		}
		f.mu.Unlock()
		w.WriteHeader(http.StatusNoContent)
	default:
		w.WriteHeader(http.StatusNotImplemented)
	}
}

func md5ETag(data []byte) string {
	sum := md5.Sum(data)
	return `"` + hex.EncodeToString(sum[:]) + `"`
}

func (f *FakeS3) putLocked(bucket, key string, data []byte, ct string) string {
	if _, ok := f.buckets[bucket]; !ok {
		f.buckets[bucket] = make(map[string]*fakeObj)
	}
	cp := append([]byte(nil), data...)
	etag := md5ETag(cp)
	f.buckets[bucket][key] = &fakeObj{Data: cp, ContentType: ct, ETag: etag, LastMod: time.Now().UTC()}
	return etag
}

func (f *FakeS3) handlePut(w http.ResponseWriter, bucket, key string, r *http.Request) {
	body, err := io.ReadAll(r.Body)
	if err != nil || f.failPuts.Load() { // a short stream stores no object
		w.WriteHeader(http.StatusBadRequest)
		return
	}
	f.mu.Lock()
	etag := f.putLocked(bucket, key, body, r.Header.Get("Content-Type"))
	f.mu.Unlock()
	w.Header().Set("ETag", etag)
	w.WriteHeader(http.StatusOK)
}

func (f *FakeS3) handleCopy(w http.ResponseWriter, dstBucket, dstKey, copySource string) {
	decoded, err := url.PathUnescape(copySource)
	if err != nil {
		decoded = copySource
	}
	decoded = strings.TrimPrefix(decoded, "/")
	sp := strings.SplitN(decoded, "/", 2)
	if len(sp) != 2 {
		w.WriteHeader(http.StatusBadRequest)
		return
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	src, ok := f.buckets[sp[0]][sp[1]]
	if !ok {
		writeS3NoSuchKey(w)
		return
	}
	etag := f.putLocked(dstBucket, dstKey, src.Data, src.ContentType)
	w.Header().Set("Content-Type", "application/xml")
	_, _ = fmt.Fprintf(w, `<CopyObjectResult><ETag>%s</ETag></CopyObjectResult>`, etag)
}

func (f *FakeS3) handleHead(w http.ResponseWriter, bucket, key string) {
	f.mu.Lock()
	defer f.mu.Unlock()
	obj, ok := f.buckets[bucket][key]
	if !ok {
		w.WriteHeader(http.StatusNotFound) // a HEAD answer has no body
		return
	}
	w.Header().Set("Content-Type", obj.ContentType)
	w.Header().Set("ETag", obj.ETag)
	w.Header().Set("Last-Modified", obj.LastMod.UTC().Format(http.TimeFormat))
	w.Header().Set("Content-Length", strconv.Itoa(len(obj.Data)))
}

func (f *FakeS3) handleGet(w http.ResponseWriter, bucket, key, rangeHdr string) {
	f.mu.Lock()
	obj, ok := f.buckets[bucket][key]
	if !ok {
		f.mu.Unlock()
		writeS3NoSuchKey(w)
		return
	}
	data := obj.Data
	ct := obj.ContentType
	etag := obj.ETag
	f.mu.Unlock()

	if ct != "" {
		w.Header().Set("Content-Type", ct)
	}
	w.Header().Set("ETag", etag)

	if strings.HasPrefix(rangeHdr, "bytes=") {
		spec := strings.TrimPrefix(rangeHdr, "bytes=")
		bounds := strings.SplitN(spec, "-", 2)
		start, _ := strconv.Atoi(bounds[0])
		end := len(data) - 1
		if len(bounds) == 2 && bounds[1] != "" {
			end, _ = strconv.Atoi(bounds[1])
		}
		if start < 0 || start >= len(data) || end < start {
			w.WriteHeader(http.StatusRequestedRangeNotSatisfiable)
			return
		}
		if end >= len(data) {
			end = len(data) - 1
		}
		slice := data[start : end+1]
		w.Header().Set("Content-Length", strconv.Itoa(len(slice)))
		w.Header().Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", start, end, len(data)))
		w.WriteHeader(http.StatusPartialContent)
		_, _ = w.Write(slice)
		return
	}
	w.Header().Set("Content-Length", strconv.Itoa(len(data)))
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(data)
}

func (f *FakeS3) handleCreateMP(w http.ResponseWriter, bucket, key string) {
	f.mu.Lock()
	f.nextID++
	uid := fmt.Sprintf("mp-%d", f.nextID)
	f.uploads[uid] = &fakeMP{Bucket: bucket, Key: key, Parts: make(map[int][]byte)}
	f.mu.Unlock()
	w.Header().Set("Content-Type", "application/xml")
	_, _ = fmt.Fprintf(w, `<InitiateMultipartUploadResult><Bucket>%s</Bucket><Key>%s</Key><UploadId>%s</UploadId></InitiateMultipartUploadResult>`, bucket, key, uid)
}

func (f *FakeS3) handleUploadPart(w http.ResponseWriter, r *http.Request, uploadID, partStr string) {
	partNum, _ := strconv.Atoi(partStr)
	var data []byte
	if src := r.Header.Get("X-Amz-Copy-Source"); src != "" {
		decoded, _ := url.PathUnescape(src)
		sp := strings.SplitN(strings.TrimPrefix(decoded, "/"), "/", 2)
		f.mu.Lock()
		obj, ok := f.buckets[sp[0]][sp[1]]
		if !ok {
			f.mu.Unlock()
			writeS3NoSuchKey(w)
			return
		}
		raw := obj.Data
		f.mu.Unlock()
		if cr := strings.TrimPrefix(r.Header.Get("X-Amz-Copy-Source-Range"), "bytes="); cr != "" {
			b := strings.SplitN(cr, "-", 2)
			s, _ := strconv.Atoi(b[0])
			e, _ := strconv.Atoi(b[1])
			data = append([]byte(nil), raw[s:e+1]...)
		} else {
			data = append([]byte(nil), raw...)
		}
		etag := md5ETag(data)
		f.mu.Lock()
		f.uploads[uploadID].Parts[partNum] = data
		f.mu.Unlock()
		w.Header().Set("Content-Type", "application/xml")
		_, _ = fmt.Fprintf(w, `<CopyPartResult><ETag>%s</ETag></CopyPartResult>`, etag)
		return
	}
	data, _ = io.ReadAll(r.Body)
	etag := md5ETag(data)
	f.mu.Lock()
	mp, ok := f.uploads[uploadID]
	if !ok {
		f.mu.Unlock()
		w.WriteHeader(http.StatusNotFound)
		return
	}
	mp.Parts[partNum] = data
	f.mu.Unlock()
	w.Header().Set("ETag", etag)
	w.WriteHeader(http.StatusOK)
}

func (f *FakeS3) handleCompleteMP(w http.ResponseWriter, bucket, key, uploadID string, r *http.Request) {
	type partXML struct {
		PartNumber int    `xml:"PartNumber"`
		ETag       string `xml:"ETag"`
	}
	var req struct {
		Parts []partXML `xml:"Part"`
	}
	_ = xml.NewDecoder(r.Body).Decode(&req)
	sort.Slice(req.Parts, func(i, j int) bool { return req.Parts[i].PartNumber < req.Parts[j].PartNumber })

	f.mu.Lock()
	defer f.mu.Unlock()
	mp, ok := f.uploads[uploadID]
	if !ok {
		w.WriteHeader(http.StatusNotFound)
		return
	}
	var buf bytes.Buffer
	for _, p := range req.Parts {
		buf.Write(mp.Parts[p.PartNumber])
	}
	etag := f.putLocked(bucket, key, buf.Bytes(), "application/octet-stream")
	delete(f.uploads, uploadID)
	w.Header().Set("Content-Type", "application/xml")
	_, _ = fmt.Fprintf(w, `<CompleteMultipartUploadResult><Bucket>%s</Bucket><Key>%s</Key><ETag>%s</ETag></CompleteMultipartUploadResult>`, bucket, key, etag)
}

func (f *FakeS3) handleListV2(w http.ResponseWriter, bucket, prefix string) {
	f.mu.Lock()
	var keys []string
	objs := f.buckets[bucket]
	for k := range objs {
		if strings.HasPrefix(k, prefix) {
			keys = append(keys, k)
		}
	}
	sort.Strings(keys)
	var buf bytes.Buffer
	buf.WriteString(`<ListBucketResult><IsTruncated>false</IsTruncated>`)
	for _, k := range keys {
		o := objs[k]
		_, _ = fmt.Fprintf(&buf, `<Contents><Key>%s</Key><Size>%d</Size><LastModified>%s</LastModified></Contents>`,
			escapeXML(k), len(o.Data), o.LastMod.UTC().Format(time.RFC3339))
	}
	buf.WriteString(`</ListBucketResult>`)
	f.mu.Unlock()
	w.Header().Set("Content-Type", "application/xml")
	_, _ = w.Write(buf.Bytes())
}

func writeS3NoSuchKey(w http.ResponseWriter) {
	w.Header().Set("Content-Type", "application/xml")
	w.WriteHeader(http.StatusNotFound)
	_, _ = w.Write([]byte(`<Error><Code>NoSuchKey</Code><Message>not found</Message></Error>`))
}

func escapeXML(s string) string {
	var buf bytes.Buffer
	_ = xml.EscapeText(&buf, []byte(s))
	return buf.String()
}
