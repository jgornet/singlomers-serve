package httpapi

import (
	"errors"
	"io"
	"net/http"
	"strconv"

	"github.com/jgornet/singlomers-serve/server/internal/export"
	"github.com/jgornet/singlomers-serve/server/internal/storage"
)

// lateHeader sends the headers of a download with its first byte, so an earlier error can still have its own answer.
type lateHeader struct {
	http.ResponseWriter
	contentType, filename string
	started               bool
}

func (w *lateHeader) Write(p []byte) (int, error) {
	if !w.started {
		w.started = true
		w.Header().Set("Content-Type", w.contentType)
		if w.filename != "" {
			w.Header().Set("Content-Disposition", `attachment; filename="`+w.filename+`"`)
		}
	}
	return w.ResponseWriter.Write(p)
}

// streamExport sends what `write` writes. An error before the first byte is a JSON answer. A later error stops the
// connection, so the client sees an incomplete transfer and not a short file.
func streamExport(w http.ResponseWriter, contentType, filename string, write func(io.Writer) error) {
	out := &lateHeader{ResponseWriter: w, contentType: contentType, filename: filename}
	err := write(out)
	switch {
	case err == nil:
	case out.started:
		panic(http.ErrAbortHandler)
	default:
		writeExportError(w, err)
	}
}

func writeExportError(w http.ResponseWriter, err error) {
	switch {
	case errors.Is(err, export.ErrBadStep), errors.Is(err, export.ErrBadQuery):
		writeJSONError(w, http.StatusBadRequest, err.Error())
	case errors.Is(err, export.ErrNoGeneStats):
		writeJSONError(w, http.StatusConflict, err.Error())
	case errors.Is(err, export.ErrNoColumn), errors.Is(err, storage.ErrObjectNotFound):
		writeJSONError(w, http.StatusNotFound, "a stored file of the result is missing: "+err.Error())
	default:
		writeJSONError(w, http.StatusBadGateway, "the result cannot be read: "+err.Error())
	}
}

// writeComparison sends the comparison of a run or a batch with the obs column `obs`.
func writeComparison(w http.ResponseWriter, obs string, out any, err error) {
	switch {
	case errors.Is(err, export.ErrNoColumn):
		writeJSONError(w, http.StatusNotFound, "unknown obs column "+strconv.Quote(obs))
	case errors.Is(err, export.ErrBadTruth):
		writeJSONError(w, http.StatusBadRequest, err.Error())
	case err != nil:
		writeExportError(w, err)
	default:
		writeJSON(w, http.StatusOK, out)
	}
}

// readStep reads ?step=. 0 is no step. A bad value has its answer already.
func readStep(w http.ResponseWriter, r *http.Request) (int, bool) {
	raw := r.URL.Query().Get("step")
	if raw == "" {
		return 0, true
	}
	step, err := strconv.Atoi(raw)
	if err != nil || step < 1 {
		writeJSONError(w, http.StatusBadRequest, "step must be a whole number from 1")
		return 0, false
	}
	return step, true
}
