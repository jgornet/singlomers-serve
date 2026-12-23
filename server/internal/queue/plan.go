package queue

import (
	"encoding/json"
	"fmt"
	"net/http"

	"github.com/jgornet/singlomers-serve/server/internal/sanity"
	"github.com/jgornet/singlomers-serve/server/internal/store"
)

const (
	formBody = "body"
	formURI  = "uri"
)

// planError stops a run before its GPU call. A status of 0 is a fault that a new attempt can repair.
type planError struct {
	status  int
	message string
}

func (e *planError) Error() string { return e.message }

func (e *planError) retryable() bool { return e.status == 0 }

// classifierFile is the file of a classifiers row.
type classifierFile struct {
	S3URI  string
	SHA256 string
}

// planInput is what the planner knows of a run: its row, the cell count of its sample, the sizes of the 2 objects that
// can be the request, and its classifier.
type planInput struct {
	Run          store.Run
	SampleCells  int
	RequestKey   string // the stripped request object on GCS
	RequestBytes int64
	SampleBytes  int64 // the canonical sample.h5ad on Wasabi
	WasabiBucket string
	Classifier   *classifierFile
}

// DispatchPlan is how 1 run goes to the model and where its output goes.
type DispatchPlan struct {
	Form               string // "body" or "uri"
	RequestKey         string // body form: the GCS object that streams to the model
	RequestBytes       int64
	RequestContentType string
	Payload            []byte // URI form: the JSON body
	OutputKey          string // on Wasabi
	OutputURI          string // URI form: the output_uri that the receipt must have
	OutputContentType  string // body form: the content type of the stored output
}

func sampleKey(sampleID string) string { return "samples/" + sampleID + "/sample.h5ad" }

// planDispatch is a pure function of its input. Each URI of a payload comes from the server, never from a caller.
func planDispatch(in planInput) (DispatchPlan, error) {
	if item := sanity.CheckCells(in.Run.Task, in.SampleCells); item.Status == sanity.StatusFail {
		return DispatchPlan{}, &planError{http.StatusBadRequest, item.Message}
	}
	name, contentType := "", ""
	switch in.Run.Task {
	case "embedding":
		name, contentType = "output.npy", "application/x-npy"
	case "simulation":
		name, contentType = "output.h5ad", "application/x-hdf5"
	case "classification":
		name, contentType = "output.npz", "application/octet-stream"
	default:
		return DispatchPlan{}, &planError{http.StatusBadRequest, fmt.Sprintf("unknown task %q", in.Run.Task)}
	}
	plan := DispatchPlan{
		Form:              sanity.RequestForm(in.Run.Task, in.RequestBytes),
		OutputKey:         fmt.Sprintf("runs/%d/e%d/%s", in.Run.ID, in.Run.DispatchEpoch, name),
		OutputContentType: contentType,
	}
	size := in.RequestBytes
	if plan.Form == formURI {
		size = in.SampleBytes // the model reads the canonical file
	}
	if plan.Form == "" || size > sanity.MaxURIBytes {
		return DispatchPlan{}, &planError{http.StatusRequestEntityTooLarge,
			fmt.Sprintf("the request has %d bytes, and the limit is %d", max(size, in.RequestBytes), int64(sanity.MaxURIBytes))}
	}
	if size <= 0 {
		return DispatchPlan{}, &planError{0, "the request object is empty"}
	}
	plan.RequestBytes = size
	if plan.Form == formBody {
		plan.RequestKey, plan.RequestContentType = in.RequestKey, "application/x-hdf5"
		return plan, nil
	}
	plan.OutputURI = "s3://" + in.WasabiBucket + "/" + plan.OutputKey
	payload := map[string]string{
		"input_uri":  "s3://" + in.WasabiBucket + "/" + sampleKey(in.Run.SampleID),
		"output_uri": plan.OutputURI,
	}
	if in.Run.Task == "classification" && in.Classifier != nil {
		if in.Classifier.S3URI == "" || in.Classifier.SHA256 == "" {
			return DispatchPlan{}, &planError{http.StatusBadRequest, "the classifier of the run has no uploaded file"}
		}
		payload["classifier_uri"], payload["classifier_sha256"] = in.Classifier.S3URI, in.Classifier.SHA256
	}
	plan.Payload, _ = json.Marshal(payload)
	plan.RequestContentType = "application/json"
	return plan, nil
}

// checkReceipt refuses the receipt of another output.
func (p DispatchPlan) checkReceipt(outputURI string) error {
	if outputURI != p.OutputURI {
		return fmt.Errorf("the model wrote %q, and the run planned %q", outputURI, p.OutputURI)
	}
	return nil
}
