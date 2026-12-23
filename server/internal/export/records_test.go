package export_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/url"
	"reflect"
	"testing"

	"github.com/jgornet/singlomers-serve/server/internal/export"
	"github.com/jgornet/singlomers-serve/server/internal/storage"
)

func queryRecords(obj *storage.ObjectStore, run export.RunExportInput, query string) ([]byte, error) {
	params, err := url.ParseQuery(query)
	if err != nil {
		return nil, err
	}
	q, err := export.ParseRecordQuery(params)
	if err != nil {
		return nil, err
	}
	var out bytes.Buffer
	err = export.StreamRunRecordsJSONL(context.Background(), &out, nil, obj, run, q)
	return out.Bytes(), err
}

// T13: the records equal the ones of Python for each filter, sort and scope, in the same order.
func TestRecordGoldens(t *testing.T) {
	obj, _ := goldenStore(t)
	runs := goldenRuns(t)
	var cases []struct {
		Run   int64
		Query string
		Lines []json.RawMessage
	}
	if err := json.Unmarshal(expected(t, "records.json"), &cases); err != nil || len(cases) < 40 {
		t.Fatal(len(cases), err)
	}
	for _, c := range cases {
		name := fmt.Sprintf("run %d, %q", c.Run, c.Query)
		got, err := queryRecords(obj, runs[c.Run], c.Query)
		if err != nil {
			t.Errorf("%s: %v", name, err)
			continue
		}
		lines := bytes.Split(bytes.TrimSuffix(got, []byte("\n")), []byte("\n"))
		if len(lines) != len(c.Lines) {
			t.Errorf("%s: %d lines, want %d", name, len(lines), len(c.Lines))
			continue
		}
		for i, line := range lines {
			var a, b any
			if err := errors.Join(json.Unmarshal(line, &a), json.Unmarshal(c.Lines[i], &b)); err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(a, b) {
				t.Errorf("%s, line %d:\ngot  %s\nwant %s", name, i, line, c.Lines[i])
				break
			}
		}
	}
}

// T13: a query that Python refuses is refused before the first byte.
func TestRecordBadQueries(t *testing.T) {
	obj, _ := goldenStore(t)
	runs := goldenRuns(t)
	var cases []struct {
		Run          int64
		Query, Error string
	}
	if err := json.Unmarshal(expected(t, "records_bad.json"), &cases); err != nil || len(cases) < 20 {
		t.Fatal(len(cases), err)
	}
	for _, c := range cases {
		if got, err := queryRecords(obj, runs[c.Run], c.Query); !errors.Is(err, export.ErrBadQuery) || len(got) != 0 {
			t.Errorf("run %d, %q: %v with %d bytes; Python says %s", c.Run, c.Query, err, len(got), c.Error)
		}
	}
	if _, err := queryRecords(obj, runs[3], "scope=genes"); !errors.Is(err, export.ErrNoGeneStats) {
		t.Errorf("the genes of an embedding with no statistics: %v", err)
	}
}

// T13: report.md equals the one of Python for each task, a digest that is cut, and names that are too long.
func TestReportGoldens(t *testing.T) {
	obj, fake := goldenStore(t)
	runs := goldenRuns(t)
	check := func(name string, run export.RunExportInput) {
		t.Helper()
		var out bytes.Buffer
		if err := export.WriteRunReportMD(context.Background(), &out, nil, obj, run); err != nil {
			t.Errorf("%s: %v", name, err)
		}
		sameText(t, name, out.Bytes(), expected(t, "report_"+name+".md"))
	}
	for id, run := range runs {
		check(fmt.Sprint(id), run)
	}
	for _, name := range []string{"cut", "long"} {
		fake.Put("hot", "gen/run-1/agent.json", expected(t, "report_"+name+".json"))
		check(name, runs[1])
	}
}
