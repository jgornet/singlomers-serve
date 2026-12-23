package export

import (
	"cmp"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/url"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"golang.org/x/sync/errgroup"

	"github.com/jgornet/singlomers-serve/server/internal/storage"
	"github.com/jgornet/singlomers-serve/server/internal/store"
)

var (
	// ErrBadQuery is the answer for a record query that is not valid for the run.
	ErrBadQuery = errors.New("bad query")
	// ErrNoGeneStats is the answer for the genes of a run that an older worker derived.
	ErrNoGeneStats = errors.New("the stored views of this run have no gene statistics; compute its clusters again or run it again")
)

// maxRecordGenes is the number of genes that a query of cells can add.
const maxRecordGenes = 8

// ColumnValue is a column of obs and a value of it.
type ColumnValue struct{ Column, Value string }

// RecordQuery is RecordQuery of agent_format.py. nil and "" are no filter.
type RecordQuery struct {
	Scope                                   string
	Genes                                   []string
	Cluster                                 *int
	PredClass                               string
	ObsFilter                               *ColumnValue
	Section                                 string
	MinConfidence, MaxConfidence, MaxMargin *float64
	MinCellR, MaxCellR                      *float64
	BBox                                    []float64 // min_x, min_y, max_x, max_y
	MinMean, MinRModel, MinDeltaR           *float64
	Sort                                    string
	Limit, Offset                           int
}

func badQuery(format string, args ...any) error {
	return fmt.Errorf("%w: %s", ErrBadQuery, fmt.Sprintf(format, args...))
}

// parseNumber is float() of Python: a number that is too large is infinite.
func parseNumber(raw string) (float64, bool) {
	value, err := strconv.ParseFloat(strings.TrimSpace(raw), 64)
	return value, err == nil || errors.Is(err, strconv.ErrRange)
}

// ParseRecordQuery is parse_record_query() of agent_format.py: the 18 parameters of records.jsonl.
func ParseRecordQuery(params url.Values) (RecordQuery, error) {
	var bad error
	number := func(name string) *float64 {
		raw := params.Get(name)
		if raw == "" {
			return nil
		}
		value, ok := parseNumber(raw)
		if !ok && bad == nil {
			bad = badQuery("%s is not a number", name)
		}
		return &value
	}
	whole := func(name string) *int {
		raw := params.Get(name)
		if raw == "" {
			return nil
		}
		value, err := strconv.Atoi(strings.TrimSpace(raw))
		if err != nil && bad == nil {
			bad = badQuery("%s is not a number", name)
		}
		return &value
	}
	q := RecordQuery{
		Scope: params.Get("scope"), Cluster: whole("cluster"), PredClass: params.Get("pred_class"),
		Section: params.Get("section"), Sort: params.Get("sort"), Limit: 50,
		MinConfidence: number("min_confidence"), MaxConfidence: number("max_confidence"), MaxMargin: number("max_margin"),
		MinCellR: number("min_cell_r"), MaxCellR: number("max_cell_r"),
		MinMean: number("min_mean"), MinRModel: number("min_r_model"), MinDeltaR: number("min_delta_r"),
	}
	for gene := range strings.SplitSeq(params.Get("genes"), ",") {
		if gene = strings.TrimSpace(gene); gene != "" {
			q.Genes = append(q.Genes, gene)
		}
	}
	if raw := params.Get("obs_filter"); raw != "" {
		column, value, ok := strings.Cut(raw, ":")
		if !ok || column == "" {
			return q, badQuery("obs_filter is <column>:<value>")
		}
		q.ObsFilter = &ColumnValue{column, value}
	}
	if raw := params.Get("bbox"); raw != "" {
		for part := range strings.SplitSeq(raw, ",") {
			value, ok := parseNumber(part)
			if !ok {
				q.BBox = nil
				break
			}
			q.BBox = append(q.BBox, value)
		}
		if len(q.BBox) != 4 {
			return q, badQuery("bbox is min_x,min_y,max_x,max_y")
		}
	}
	if limit := whole("limit"); limit != nil {
		q.Limit = *limit
	}
	if offset := whole("offset"); offset != nil {
		q.Offset = *offset
	}
	if bad == nil && (q.Limit < 1 || q.Limit > 500 || q.Offset < 0) {
		bad = badQuery("limit must be 1..500 and offset >= 0")
	}
	return q, bad
}

// field is 1 field of the records: numbers, or text where false is null.
type field struct {
	name   string
	number func(i int) float64
	text   func(i int) (string, bool)
}

// fields keeps the order of the records. A name that comes again replaces the earlier field.
type fields []field

func (f *fields) set(one field) {
	if i := f.index(one.name); i >= 0 {
		(*f)[i] = one
		return
	}
	*f = append(*f, one)
}

func (f fields) index(name string) int {
	return slices.IndexFunc(f, func(one field) bool { return one.name == name })
}

func (f fields) find(name, of string) (field, error) {
	if i := f.index(name); i >= 0 {
		return f[i], nil
	}
	return field{}, badQuery("%s is not a field of the %s of this run", name, of)
}

// StreamRunRecordsJSONL writes 1 page of the records of a run, as iter_run_records_jsonl() of agent_format.py: the line
// `_meta`, then 1 line for each row. An error comes before the first byte.
func StreamRunRecordsJSONL(
	ctx context.Context, w io.Writer, st *store.Store, obj *storage.ObjectStore, run RunExportInput, q RecordQuery,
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
		scope := q.Scope
		if scope == "" {
			scope = "cells"
			if run.Task == "simulation" {
				scope = "genes"
			}
		}
		var cols fields
		var rows []int32
		order := "index:asc"
		switch scope {
		case "cells":
			cols, rows, err = cellRecords(ctx, obj, run, man.Files, v, q)
		case "genes":
			cols, rows, order, err = geneRecords(ctx, obj, run, man.Files, v, q)
		default:
			err = badQuery("scope must be 'genes' or 'cells'")
		}
		if err != nil {
			return err
		}
		total := len(rows)
		if rows, err = cols.page(rows, q, order); err != nil {
			return err
		}
		meta := map[string]any{
			"run_id": run.RunID, "task": run.Task, "scope": scope, "total_matching": total, "returned": len(rows),
			"offset": q.Offset, "sort": nil,
		}
		if q.Sort != "" {
			meta["sort"] = q.Sort
		}
		line, err := json.Marshal(map[string]any{"_meta": meta})
		if err != nil {
			return err
		}
		line = append(line, '\n')
		for _, i := range rows { // 500 rows or fewer
			if line, err = cols.appendJSON(line, int(i)); err != nil {
				return err
			}
		}
		_, err = w.Write(line)
		return err
	})
}

// page sorts the rows and returns those of 1 page. A value that is not finite is last.
func (f fields) page(rows []int32, q RecordQuery, order string) ([]int32, error) {
	if q.Sort != "" {
		order = q.Sort
	}
	name, down := order, false
	if at := strings.LastIndexByte(order, ':'); at >= 0 { // a field can have a colon: gene:<id>
		if tail := order[at+1:]; tail == "asc" || tail == "desc" {
			name, down = order[:at], tail == "desc"
		}
	}
	i := f.index(name)
	if i < 0 {
		names := make([]string, len(f))
		for i, one := range f {
			names[i] = one.name
		}
		return nil, badQuery("sort is <field>:asc|desc, and the fields are %s", strings.Join(names, ", "))
	}
	compare := func(a, b int32) int {
		x, _ := f[i].text(int(a))
		y, _ := f[i].text(int(b))
		return cmp.Compare(x, y)
	}
	if read := f[i].number; read != nil {
		last := math.Inf(1)
		if down {
			last = math.Inf(-1)
		}
		key := func(row int32) float64 {
			if value := read(int(row)); !math.IsNaN(value) && !math.IsInf(value, 0) {
				return value
			}
			return last
		}
		compare = func(a, b int32) int { return cmp.Compare(key(a), key(b)) }
	}
	slices.SortStableFunc(rows, compare)
	if down { // as numpy: the order of equal values is also reversed
		slices.Reverse(rows)
	}
	from := min(q.Offset, len(rows))
	return rows[from:min(from+q.Limit, len(rows))], nil
}

func (f fields) appendJSON(dst []byte, i int) ([]byte, error) {
	dst = append(dst, '{')
	for _, one := range f {
		var value any
		if one.number != nil {
			if number := one.number(i); !math.IsNaN(number) && !math.IsInf(number, 0) {
				value = round4(number)
			}
		} else if text, ok := one.text(i); ok {
			value = sanitizeLabel(text, 120)
		}
		name, err := json.Marshal(one.name)
		if err != nil {
			return nil, err
		}
		raw, err := json.Marshal(value)
		if err != nil {
			return nil, err
		}
		dst = append(append(append(append(dst, name...), ':'), raw...), ',')
	}
	dst[len(dst)-1] = '}'
	return append(dst, '\n'), nil
}

var controlCharacters = regexp.MustCompile(`[\x00-\x1f\x7f]+`)

// sanitizeLabel is sanitize_label() of agent_format.py: no control character, and `limit` characters or fewer.
func sanitizeLabel(text string, limit int) string {
	text = strings.TrimSpace(controlCharacters.ReplaceAllString(text, " "))
	if len(text) <= limit {
		return text
	}
	if runes := []rune(text); len(runes) > limit {
		return string(runes[:limit])
	}
	return text
}

// floatField reads the little-endian float32 values of a column.
func floatField(name string, raw []byte) field {
	return field{name: name, number: func(i int) float64 {
		return float64(math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:])))
	}}
}

// codeAt reads the codes of a column: uint16, or int32 of an older release and of the sample manifest.
func codeAt(raw []byte, cells int) (func(i int) int, error) {
	switch len(raw) {
	case cells * 2:
		return func(i int) int { return int(binary.LittleEndian.Uint16(raw[i*2:])) }, nil
	case cells * 4:
		return func(i int) int { return int(binary.LittleEndian.Uint32(raw[i*4:])) }, nil
	}
	return nil, fmt.Errorf("%d bytes of codes for %d cells", len(raw), cells)
}

// recordColumns are the columns of each task, as TASK_COLUMNS of agent_format.py.
var recordColumns = map[string][]string{
	"embedding":      {"cluster", "umap_1", "umap_2"},
	"simulation":     {"cell_r", "neighbours"},
	"classification": {"pred_class", "confidence", "margin"},
}

// cellRecords makes the fields of the cells, and lists the cells that pass the filters.
func cellRecords(
	ctx context.Context, obj *storage.ObjectStore, run RunExportInput, files map[string]string, v tableView, q RecordQuery,
) (fields, []int32, error) {
	if len(q.Genes) > maxRecordGenes {
		return nil, nil, badQuery("scope=cells takes %d genes or fewer", maxRecordGenes)
	}
	genes, err := v.lookup(q.Genes)
	if err != nil {
		return nil, nil, err
	}
	sample, err := obj.ReadSampleManifest(ctx, run.SampleArtifactGeneration)
	if err != nil {
		return nil, nil, err
	}
	cells := sample.Cells
	pair, err := coordinatePair(sample, run.CoordinatesKey)
	if err != nil {
		return nil, nil, err
	}
	cols := fields{{name: "index", number: func(i int) float64 { return float64(i) }}}
	keys := []string{pair.XKey, pair.YKey}
	names := append([]string{"x", "y"}, recordColumns[run.Task]...)
	for _, name := range names[2:] {
		key := storedColumn(files, name)
		if key == "" {
			return nil, nil, fmt.Errorf("%w: %s", storage.ErrObjectNotFound, name)
		}
		keys = append(keys, key)
	}
	columns, values := make([][]byte, len(keys)), make([][]float32, len(genes))
	group, reading := errgroup.WithContext(ctx)
	group.SetLimit(8)
	for i, key := range keys {
		group.Go(func() (err error) {
			columns[i], err = obj.GetBytes(reading, obj.GCSBucket(), key)
			return err
		})
	}
	for i, gene := range genes {
		group.Go(func() (err error) {
			if files["columns/X.csc/indptr.npy"] != "" { // an older run has its own normalized copy
				values[i], err = cscColumn(reading, obj, files, "columns/X.csc", gene, cells)
			} else {
				values[i], err = obj.ReadGeneColumn(reading, run.SampleArtifactGeneration, gene)
			}
			return err
		})
	}
	if err := group.Wait(); err != nil {
		return nil, nil, err
	}
	for i, name := range names {
		switch name {
		case "cluster", "neighbours", "pred_class":
			code, err := codeAt(columns[i], cells)
			if err != nil {
				return nil, nil, fmt.Errorf("%s: %w", name, err)
			}
			if name != "pred_class" {
				cols.set(field{name: name, number: func(i int) float64 { return float64(code(i)) }})
				continue
			}
			labels := v.Classification.Labels
			cols.set(field{name: name, text: func(i int) (string, bool) {
				if k := code(i); k < len(labels) {
					return labels[k], true
				}
				return "", false
			}})
		default:
			if len(columns[i]) != cells*4 {
				return nil, nil, fmt.Errorf("%s has %d bytes for %d cells", name, len(columns[i]), cells)
			}
			cols.set(floatField(name, columns[i]))
		}
	}
	if _, ok := sample.Obs[run.SampleKey]; ok {
		section, err := obsText(ctx, obj, sample, run.SampleKey, "")
		if err != nil {
			return nil, nil, err
		}
		section.name = "section"
		cols.set(section)
	}
	if q.ObsFilter != nil {
		if _, ok := sample.Obs[q.ObsFilter.Column]; !ok {
			return nil, nil, badQuery("unknown obs column %q", q.ObsFilter.Column)
		}
		column, err := obsText(ctx, obj, sample, q.ObsFilter.Column, q.ObsFilter.Value)
		if err != nil {
			return nil, nil, err
		}
		cols.set(column)
	}
	for i, gene := range genes {
		cols.set(field{name: "gene:" + v.Genes[gene].ID, number: func(row int) float64 { return float64(values[i][row]) }})
	}
	rows, err := matchCells(cols, cells, q)
	return cols, rows, err
}

// lookup finds the genes by ID or symbol. The first gene with a name has it.
func (v tableView) lookup(names []string) ([]int, error) {
	if len(names) == 0 {
		return nil, nil
	}
	index := make(map[string]int, 2*len(v.Genes))
	add := func(name string, i int) {
		if _, ok := index[strings.ToLower(name)]; !ok {
			index[strings.ToLower(name)] = i
		}
	}
	for i, gene := range v.Genes {
		add(gene.ID, i)
		if gene.Symbol != nil && *gene.Symbol != "" {
			add(*gene.Symbol, i)
		}
	}
	out := make([]int, len(names))
	for i, name := range names {
		at, ok := index[strings.ToLower(name)]
		if !ok {
			return nil, badQuery("unknown gene %q", name)
		}
		out[i] = at
	}
	return out, nil
}

// obsText gives an obs column as text, where a missing value is "nan". The manifest has the numbers of a column as
// float32, which do not keep the text of the source: a number that equals `wanted` has the text `wanted`.
func obsText(
	ctx context.Context, obj *storage.ObjectStore, sample storage.SampleManifest, name, wanted string,
) (field, error) {
	entry := sample.Obs[name]
	raw, err := obj.GetBytes(ctx, obj.GCSBucket(), entry.Key)
	if err != nil {
		return field{}, err
	}
	if len(raw) != sample.Cells*4 {
		return field{}, fmt.Errorf("obs %s has %d bytes for %d cells", name, len(raw), sample.Cells)
	}
	out := field{name: "obs:" + name}
	if entry.Dtype != "float32" {
		out.text = func(i int) (string, bool) {
			code := int(binary.LittleEndian.Uint32(raw[i*4:]))
			if code >= len(entry.Categories) {
				return "", false
			}
			return entry.Categories[code], true
		}
		return out, nil
	}
	target, isNumber := parseNumber(wanted)
	if wanted == "True" || wanted == "False" { // a bool column of an older ingest has the numbers 0 and 1
		target, isNumber = 0, true
		if wanted == "True" {
			target = 1
		}
	}
	out.text = func(i int) (string, bool) {
		value := math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
		switch {
		case wanted != "" && isNumber && value == float32(target):
			return wanted, true
		case float64(value) == math.Trunc(float64(value)) && math.Abs(float64(value)) < 1<<24:
			return strconv.FormatInt(int64(value), 10), true // most often a number of a slide or a batch
		}
		return string(appendFloat32(nil, value)), true
	}
	return out, nil
}

// matchCells is cell_mask() of agent_format.py.
func matchCells(cols fields, cells int, q RecordQuery) ([]int32, error) {
	var tests []func(i int) bool
	// The stored values are float32, and numpy compares them with the float32 value of the bound.
	between := func(name string, low, high *float64) error {
		if low == nil && high == nil {
			return nil
		}
		one, err := cols.find(name, "cells")
		if err != nil {
			return err
		}
		from, to := math.Inf(-1), math.Inf(1)
		if low != nil {
			from = float64(float32(*low))
		}
		if high != nil {
			to = float64(float32(*high))
		}
		tests = append(tests, func(i int) bool { value := one.number(i); return value >= from && value <= to })
		return nil
	}
	equal := func(name, wanted string) error {
		one, err := cols.find(name, "cells")
		if err != nil {
			return err
		}
		tests = append(tests, func(i int) bool { text, ok := one.text(i); return ok && text == wanted })
		return nil
	}
	if q.Cluster != nil {
		one, err := cols.find("cluster", "cells")
		if err != nil {
			return nil, err
		}
		wanted := float64(*q.Cluster)
		tests = append(tests, func(i int) bool { return one.number(i) == wanted })
	}
	if err := cmp.Or(
		between("confidence", q.MinConfidence, q.MaxConfidence), between("margin", nil, q.MaxMargin),
		between("cell_r", q.MinCellR, q.MaxCellR),
	); err != nil {
		return nil, err
	}
	if q.PredClass != "" {
		if err := equal("pred_class", q.PredClass); err != nil {
			return nil, err
		}
	}
	if q.Section != "" {
		if err := equal("section", q.Section); err != nil {
			return nil, err
		}
	}
	if q.ObsFilter != nil {
		if err := equal("obs:"+q.ObsFilter.Column, q.ObsFilter.Value); err != nil {
			return nil, err
		}
	}
	if len(q.BBox) == 4 {
		if err := cmp.Or(between("x", &q.BBox[0], &q.BBox[2]), between("y", &q.BBox[1], &q.BBox[3])); err != nil {
			return nil, err
		}
	}
	return match(cells, tests), nil
}

func match(count int, tests []func(i int) bool) []int32 {
	rows := make([]int32, 0, count)
next:
	for i := range count {
		for _, test := range tests {
			if !test(i) {
				continue next
			}
		}
		rows = append(rows, int32(i))
	}
	return rows
}

// geneRecords makes the fields of the genes, lists the genes that pass the filters, and gives the default sort.
func geneRecords(
	ctx context.Context, obj *storage.ObjectStore, run RunExportInput, files map[string]string, v tableView, q RecordQuery,
) (fields, []int32, string, error) {
	symbol := func(i int) (string, bool) {
		if v.Genes[i].Symbol == nil {
			return "", false
		}
		return *v.Genes[i].Symbol, true
	}
	cols := fields{
		{name: "gene_id", text: func(i int) (string, bool) { return v.Genes[i].ID, true }}, {name: "symbol", text: symbol},
	}
	order, scores := "r_model:desc", simulationScores
	if run.Task != "simulation" {
		order, scores = "mean:desc", storedStatistics
		if run.Task != "embedding" {
			q.Cluster = nil
		} else if q.Cluster != nil {
			order = "log2_fc:desc"
		}
	}
	if err := scores(ctx, obj, files, v, q.Cluster, &cols); err != nil {
		return nil, nil, "", err
	}
	var tests []func(i int) bool
	if len(q.Genes) > 0 {
		wanted := map[string]bool{}
		for _, gene := range q.Genes {
			wanted[strings.ToLower(gene)] = true
		}
		tests = append(tests, func(i int) bool {
			name, _ := symbol(i)
			return wanted[strings.ToLower(v.Genes[i].ID)] || wanted[strings.ToLower(name)]
		})
	}
	for _, bound := range []struct {
		name string
		low  *float64
	}{{"mean", q.MinMean}, {"r_model", q.MinRModel}, {"delta_r", q.MinDeltaR}} {
		if bound.low == nil {
			continue
		}
		one, err := cols.find(bound.name, "genes")
		if err != nil {
			return nil, nil, "", err
		}
		low := *bound.low
		if run.Task != "simulation" { // the statistics are float32, and the scores of a simulation are not
			low = float64(float32(low))
		}
		tests = append(tests, func(i int) bool { return one.number(i) >= low })
	}
	return cols, match(len(v.Genes), tests), order, nil
}

// storedStatistics adds the fields of gene_stats.npy, which has blocks of 1 value for each gene: mean and pct, then 4
// blocks for each cluster. write_gene_stats() of derive.py writes them.
func storedStatistics(
	ctx context.Context, obj *storage.ObjectStore, files map[string]string, v tableView, cluster *int, cols *fields,
) error {
	key, genes := files["gene_stats.npy"], int64(len(v.Genes))
	if key == "" {
		return ErrNoGeneStats
	}
	read := func(block int, names ...string) error {
		raw, size, err := obj.ReadNpySlice(ctx, key, int64(block)*genes, int64(block+len(names))*genes)
		if err != nil {
			return err
		}
		if size != 4 {
			return fmt.Errorf("%w: %s", storage.ErrInvalidNpy, key)
		}
		for i, name := range names {
			cols.set(floatField(name, raw[int64(i)*genes*4:]))
		}
		return nil
	}
	if err := read(0, "mean", "pct"); err != nil || cluster == nil {
		return err
	}
	if *cluster < 0 || *cluster >= v.Clusters.Count {
		return badQuery("cluster %d has no cell", *cluster)
	}
	if err := read(2+4**cluster, "log2_fc", "pct_in", "pct_out", "mean_log1p_in"); err != nil {
		return err
	}
	if inside, _ := cols.find("pct_in", "genes"); math.IsNaN(inside.number(0)) {
		return badQuery("cluster %d has no cell", *cluster)
	}
	return nil
}

// simulationScores adds the mean of view.json and the correlations of gene_r.npy, which has 2 rows of genes.
func simulationScores(
	ctx context.Context, obj *storage.ObjectStore, files map[string]string, v tableView, _ *int, cols *fields,
) error {
	if files["gene_r.npy"] == "" {
		return fmt.Errorf("%w: gene_r.npy", storage.ErrObjectNotFound)
	}
	raw, err := obj.GetBytes(ctx, obj.GCSBucket(), files["gene_r.npy"])
	if err != nil {
		return err
	}
	head, err := storage.ParseNpyHeader(raw)
	if err != nil {
		return err
	}
	genes := len(v.Genes)
	if raw = raw[head.HeaderBytes:]; head.ItemSize != 4 || len(raw) != 8*genes {
		return fmt.Errorf("gene_r.npy has %d bytes for %d genes", len(raw), genes)
	}
	means := make([]float64, genes) // a run of an older release has no mean
	for i := range means {
		var ok bool
		if means[i], ok = parseNumber(jsonText(v.GeneR.Mean, i)); !ok {
			means[i] = math.NaN()
		}
	}
	model, baseline := floatField("r_model", raw), floatField("r_baseline", raw[4*genes:])
	cols.set(field{name: "mean", number: func(i int) float64 { return means[i] }})
	cols.set(model)
	cols.set(baseline)
	cols.set(field{name: "delta_r", number: func(i int) float64 { return model.number(i) - baseline.number(i) }})
	return nil
}
