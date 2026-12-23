package export

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"strconv"
	"strings"
	"time"

	"golang.org/x/sync/errgroup"

	"github.com/jgornet/singlomers-serve/server/internal/storage"
	"github.com/jgornet/singlomers-serve/server/internal/store"
)

// ErrBadStep is the answer for a simulation step that the run or the batch does not have.
var ErrBadStep = errors.New("bad step")

// blockCells is the number of cells of 1 range read. A table keeps 1 block of each column in memory.
const blockCells = 65_536

// leaseTTL is the time that a reader lease protects a generation after the last renewal.
var leaseTTL = 60 * time.Second

// withLease runs `read` while a reader lease protects the generation. The context of `read` ends when a renewal finds
// no lease, or when the renewals fail until the lease is near its end.
func withLease(
	ctx context.Context, st *store.Store, refType string, refID int64, gen string, read func(context.Context) error,
) error {
	if st == nil {
		return read(ctx)
	}
	lease, err := st.AcquireReaderLease(ctx, refType, strconv.FormatInt(refID, 10), gen, leaseTTL)
	if err != nil {
		return err
	}
	ctx, cancel := context.WithCancelCause(ctx)
	done := make(chan struct{})
	go func() {
		defer close(done)
		end, every := time.Now().Add(leaseTTL), leaseTTL/3
		ticker := time.NewTicker(every)
		defer ticker.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case <-ticker.C:
			}
			now := time.Now()
			renewal, stop := context.WithTimeout(ctx, every)
			err := st.RenewReaderLease(renewal, lease.ID, leaseTTL)
			stop()
			switch {
			case err == nil:
				end = now.Add(leaseTTL)
			case errors.Is(err, store.ErrLeaseLost) || time.Until(end) < every+every/2:
				cancel(fmt.Errorf("the reader lease of %s: %w", gen, err))
				return
			}
		}
	}()
	err = read(ctx)
	if cause := context.Cause(ctx); err != nil && cause != nil {
		err = cause
	}
	cancel(nil)
	<-done
	_ = st.ReleaseReaderLease(context.WithoutCancel(ctx), lease.ID)
	return err
}

// csvWriter writes rows as csv.writer of Python: CRLF, and quotes only around a field that needs them.
type csvWriter struct {
	w   io.Writer
	buf []byte
}

func (c *csvWriter) text(values ...string) {
	for _, value := range values {
		c.buf = appendCSV(c.buf, value)
		c.buf = append(c.buf, ',')
	}
}

func appendCSV(dst []byte, value string) []byte {
	if !strings.ContainsAny(value, ",\"\r\n") {
		return append(dst, value...)
	}
	dst = append(dst, '"')
	dst = append(dst, strings.ReplaceAll(value, `"`, `""`)...)
	return append(dst, '"')
}

// end closes the row: it replaces the last comma, and sends the text when there is enough of it.
func (c *csvWriter) end() error {
	c.buf = append(c.buf[:len(c.buf)-1], '\r', '\n')
	if len(c.buf) < 64<<10 {
		return nil
	}
	return c.flush()
}

func (c *csvWriter) flush() error {
	_, err := c.w.Write(c.buf)
	c.buf = c.buf[:0]
	return err
}

// appendFloat32 appends str() of a numpy float32: the shortest digits, with an exponent below 1e-4 and from 1e6
// (numpy 2.5; an older numpy starts at 1e16).
func appendFloat32(dst []byte, value float32) []byte {
	wide := float64(value)
	if math.IsNaN(wide) || math.IsInf(wide, 0) {
		return appendFixed(dst, value, 0)
	}
	if size := math.Abs(wide); size != 0 && (size < 1e-4 || size >= 1e6) {
		return strconv.AppendFloat(dst, wide, 'e', -1, 32)
	}
	from := len(dst)
	dst = strconv.AppendFloat(dst, wide, 'f', -1, 32)
	if bytes.IndexByte(dst[from:], '.') < 0 {
		dst = append(dst, ".0"...)
	}
	return dst
}

// appendFixed appends a value with a fixed number of decimals, as an f-string of Python.
func appendFixed(dst []byte, value float32, decimals int) []byte {
	switch wide := float64(value); {
	case math.IsNaN(wide):
		return append(dst, "nan"...)
	case math.IsInf(wide, 1):
		return append(dst, "inf"...)
	case math.IsInf(wide, -1):
		return append(dst, "-inf"...)
	default:
		return strconv.AppendFloat(dst, wide, 'f', decimals, 64)
	}
}

// tableColumn is a stored column of a table and the text of its values.
type tableColumn struct {
	name  string
	key   string
	width int // the bytes of 1 value
	text  func(dst []byte, word uint32) ([]byte, error)
}

func fixed(decimals int) func([]byte, uint32) ([]byte, error) {
	return func(dst []byte, word uint32) ([]byte, error) {
		return appendFixed(dst, math.Float32frombits(word), decimals), nil
	}
}

func shortest(dst []byte, word uint32) ([]byte, error) {
	return appendFloat32(dst, math.Float32frombits(word)), nil
}

func code(dst []byte, word uint32) ([]byte, error) {
	return strconv.AppendUint(dst, uint64(word), 10), nil
}

func label(labels []string) func([]byte, uint32) ([]byte, error) {
	return func(dst []byte, word uint32) ([]byte, error) {
		if int(word) >= len(labels) {
			return nil, fmt.Errorf("the code %d has no label", word)
		}
		return appendCSV(dst, labels[word]), nil
	}
}

// openColumns finds the size of each column. A column has 4 bytes for each cell, and a code can have 2.
func openColumns(ctx context.Context, obj *storage.ObjectStore, columns []tableColumn, cells int) error {
	group, ctx := errgroup.WithContext(ctx)
	for i := range columns {
		c := &columns[i]
		if c.key == "" {
			return fmt.Errorf("%w: %s", ErrNoColumn, c.name)
		}
		group.Go(func() error {
			info, err := obj.StatObject(ctx, obj.GCSBucket(), c.key)
			if err != nil {
				return fmt.Errorf("%s: %w", c.name, err)
			}
			switch info.Size {
			case int64(cells) * 4:
				c.width = 4
			case int64(cells) * 2:
				c.width = 2
			default:
				return fmt.Errorf("%s has %d bytes for %d cells", c.key, info.Size, cells)
			}
			return nil
		})
	}
	return group.Wait()
}

func (c tableColumn) word(block []byte, i int) uint32 {
	if c.width == 2 {
		return uint32(binary.LittleEndian.Uint16(block[i*2:]))
	}
	return binary.LittleEndian.Uint32(block[i*4:])
}

// readBlocks reads the cells [from, to) of each column at the same time.
func readBlocks(ctx context.Context, obj *storage.ObjectStore, columns []tableColumn, from, to int) ([][]byte, error) {
	group, ctx := errgroup.WithContext(ctx)
	blocks := make([][]byte, len(columns))
	for i, c := range columns {
		group.Go(func() error {
			width := int64(c.width)
			raw, err := obj.ReadRangeGCS(ctx, c.key, int64(from)*width, int64(to)*width-1)
			if err == nil && len(raw) != (to-from)*c.width {
				err = fmt.Errorf("short range read of %s", c.key)
			}
			blocks[i] = raw
			return err
		})
	}
	return blocks, group.Wait()
}

// cellIDs reads cell_ids.json 1 name at a time.
type cellIDs struct {
	body io.ReadCloser
	dec  *json.Decoder
}

func openCellIDs(ctx context.Context, obj *storage.ObjectStore, key string) (*cellIDs, error) {
	body, err := obj.GetStream(ctx, obj.GCSBucket(), key)
	if err != nil {
		return nil, err
	}
	ids := &cellIDs{body: body, dec: json.NewDecoder(body)}
	if _, err := ids.dec.Token(); err != nil { // [
		body.Close()
		return nil, err
	}
	return ids, nil
}

func (c *cellIDs) next() (id string, err error) {
	if !c.dec.More() {
		return "", errors.New("cell_ids.json has fewer names than the sample has cells")
	}
	return id, c.dec.Decode(&id)
}

// writeCells writes 1 row for each of `cells` cells: `lead`, the cell ID, and the columns from the position `offset`.
func writeCells(
	ctx context.Context, obj *storage.ObjectStore, out *csvWriter, idKey string, lead []string, columns []tableColumn,
	offset, cells int,
) error {
	ids, err := openCellIDs(ctx, obj, idKey)
	if err != nil {
		return err
	}
	defer ids.body.Close()
	for from := 0; from < cells; from += blockCells {
		to := min(from+blockCells, cells)
		blocks, err := readBlocks(ctx, obj, columns, offset+from, offset+to)
		if err != nil {
			return err
		}
		for i := range to - from {
			id, err := ids.next()
			if err != nil {
				return err
			}
			out.text(lead...)
			out.text(id)
			for k, c := range columns {
				if out.buf, err = c.text(out.buf, c.word(blocks[k], i)); err != nil {
					return fmt.Errorf("%s: %w", c.name, err)
				}
				out.buf = append(out.buf, ',')
			}
			if err := out.end(); err != nil {
				return err
			}
		}
		if err := ctx.Err(); err != nil { // the lease can end while the client reads slowly
			return err
		}
	}
	return nil
}

// names writes the first row.
func names(out *csvWriter, lead []string, columns []tableColumn) error {
	out.text(lead...)
	for _, c := range columns {
		out.text(c.name)
	}
	return out.end()
}

// geneScores are the correlations of a simulation in view.json. A number keeps its text, and null is "".
type geneScores struct {
	Model    []json.RawMessage `json:"model"`
	Baseline []json.RawMessage `json:"baseline"`
	Mean     []json.RawMessage `json:"mean"`
}

// tableView is the part of view.json that a table reads.
type tableView struct {
	Cells    int        `json:"cells"`
	NumSteps int        `json:"num_steps"`
	Genes    []Gene     `json:"genes"`
	GeneR    geneScores `json:"gene_r"`
	Steps    []struct {
		GeneR geneScores `json:"gene_r"`
	} `json:"steps"`
	Classification struct {
		Labels []string `json:"labels"`
	} `json:"classification"`
	Clusters struct {
		Count int `json:"count"`
	} `json:"clusters"`
}

// modelScores are the scores of a step, or of the last step for 0.
func (v tableView) modelScores(step int) ([]json.RawMessage, error) {
	scores := v.GeneR.Model
	if step != 0 {
		if step < 0 || step > max(v.NumSteps, 1) {
			return nil, fmt.Errorf("%w: step must be from 1 to %d", ErrBadStep, max(v.NumSteps, 1))
		}
		if len(v.Steps) >= step { // a view with 1 step can have no list of steps
			scores = v.Steps[step-1].GeneR.Model
		}
	}
	if len(scores) != len(v.Genes) || len(v.GeneR.Baseline) != len(v.Genes) {
		return nil, errors.New("view.json does not have 1 score for each gene")
	}
	return scores, nil
}

func jsonText(values []json.RawMessage, i int) string {
	if i >= len(values) || string(values[i]) == "null" {
		return ""
	}
	return string(values[i])
}

func readJSON(ctx context.Context, obj *storage.ObjectStore, key string, out any) error {
	if key == "" {
		return storage.ErrObjectNotFound
	}
	raw, err := obj.GetBytes(ctx, obj.GCSBucket(), key)
	if err != nil {
		return err
	}
	return json.Unmarshal(raw, out)
}

// StreamRunTableCSV writes the table of a run as _iter_table_csv() of app.py: 1 row for each cell, or for each gene of
// a simulation. `step` is a step of a simulation, and 0 is the last one. An error before the first byte is possible.
func StreamRunTableCSV(
	ctx context.Context, w io.Writer, st *store.Store, obj *storage.ObjectStore, run RunExportInput, step int,
) error {
	return withLease(ctx, st, "run", run.RunID, run.ArtifactGeneration, func(ctx context.Context) error {
		man, err := obj.ReadGenerationManifest(ctx, run.ArtifactGeneration)
		if err != nil {
			return err
		}
		var v tableView
		if err := readJSON(ctx, obj, man.Files["view.json"], &v); err != nil {
			return fmt.Errorf("view.json: %w", err)
		}
		out := &csvWriter{w: w}
		if run.Task == "simulation" {
			err = writeGenes(out, v, step)
		} else {
			err = writeRunCells(ctx, obj, out, run, man.Files, v)
		}
		if err != nil {
			return err
		}
		return out.flush()
	})
}

func writeGenes(out *csvWriter, v tableView, step int) error {
	model, err := v.modelScores(step)
	if err != nil {
		return err
	}
	out.text("gene_id", "symbol", "r_model", "r_baseline", "mean")
	if err := out.end(); err != nil {
		return err
	}
	for i, gene := range v.Genes {
		symbol := ""
		if gene.Symbol != nil {
			symbol = *gene.Symbol
		}
		out.text(gene.ID, symbol, jsonText(model, i), jsonText(v.GeneR.Baseline, i), jsonText(v.GeneR.Mean, i))
		if err := out.end(); err != nil {
			return err
		}
	}
	return nil
}

func writeRunCells(
	ctx context.Context, obj *storage.ObjectStore, out *csvWriter, run RunExportInput, files map[string]string, v tableView,
) error {
	sample, err := obj.ReadSampleManifest(ctx, run.SampleArtifactGeneration)
	if err != nil {
		return err
	}
	pair, err := coordinatePair(sample, run.CoordinatesKey)
	if err != nil {
		return err
	}
	columns := []tableColumn{{name: "x", key: pair.XKey, text: fixed(4)}, {name: "y", key: pair.YKey, text: fixed(4)}}
	stored := func(name, file string, text func([]byte, uint32) ([]byte, error)) {
		columns = append(columns, tableColumn{name: name, key: storedColumn(files, file), text: text})
	}
	if run.Task == "embedding" {
		stored("cluster", "cluster", code)
		for _, name := range []string{"umap_1", "umap_2", "pca_1", "pca_2"} {
			stored(name, name, shortest)
		}
	} else {
		stored("pred_class", "pred_class", label(v.Classification.Labels))
		stored("confidence", "confidence", fixed(6))
		stored("margin", "margin", fixed(6))
		for i, name := range v.Classification.Labels {
			stored("prob:"+name, fmt.Sprintf("prob_%d", i), fixed(6))
		}
	}
	if err := openColumns(ctx, obj, columns, sample.Cells); err != nil {
		return err
	}
	if err := names(out, []string{"cell_id"}, columns); err != nil {
		return err
	}
	return writeCells(ctx, obj, out, sample.CellIDKey, nil, columns, 0, sample.Cells)
}
