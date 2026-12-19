package storage

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
)

type CSCMeta struct {
	DataKey            string  `json:"data_key"`
	DataHeaderBytes    int64   `json:"data_header_bytes"`
	DataItemSize       int     `json:"data_item_size"`
	IndicesKey         string  `json:"indices_key"`
	IndicesHeaderBytes int64   `json:"indices_header_bytes"`
	IndicesItemSize    int     `json:"indices_item_size"`
	Indptr             []int64 `json:"indptr"`
}

type ColumnEntry struct {
	Key        string   `json:"key"`
	Dtype      string   `json:"dtype"`
	Categories []string `json:"categories,omitempty"`
}

type ObsmMeta struct {
	Dims   int    `json:"dims"`
	XKey   string `json:"x_key"`
	YKey   string `json:"y_key"`
	ZKey   string `json:"z_key,omitempty"`
	Finite bool   `json:"finite"`
}

// SampleManifest is stored at gen/<sample_gen>/columns/manifest.json on GCS.
type SampleManifest struct {
	Version    int                    `json:"version"`
	Cells      int                    `json:"cells"`
	Genes      int                    `json:"genes"`
	CellIDKey  string                 `json:"cell_id_key"`
	RequestKey string                 `json:"request_key"`
	Obsm       map[string]ObsmMeta    `json:"obsm"`
	Obs        map[string]ColumnEntry `json:"obs"`
	Var        map[string][]string    `json:"var"`
	SymbolCol  string                 `json:"symbol_col,omitempty"`
	CSC        CSCMeta                `json:"csc"`
}

func (m SampleManifest) ReferencedKeys() []string {
	var out []string
	add := func(k string) {
		if k != "" {
			out = append(out, k)
		}
	}
	add(m.CellIDKey)
	add(m.RequestKey)
	add(m.CSC.DataKey)
	add(m.CSC.IndicesKey)
	for _, ob := range m.Obsm {
		add(ob.XKey)
		add(ob.YKey)
		add(ob.ZKey)
	}
	for _, col := range m.Obs {
		add(col.Key)
	}
	return out
}

// GenerationManifest is stored at gen/<run_or_batch_gen>/manifest.json on GCS.
type GenerationManifest struct {
	Version int               `json:"version"`
	Kind    string            `json:"kind"` // "run" or "batch"
	Files   map[string]string `json:"files"`
}

func (m GenerationManifest) ReferencedKeys() []string {
	out := make([]string, 0, len(m.Files))
	for _, k := range m.Files {
		if k != "" {
			out = append(out, k)
		}
	}
	return out
}

func (o *ObjectStore) ReadSampleManifest(ctx context.Context, sampleGen string) (SampleManifest, error) {
	key := fmt.Sprintf("gen/%s/columns/manifest.json", sampleGen)
	raw, err := o.GetBytes(ctx, o.gcsBucket, key)
	if err != nil {
		return SampleManifest{}, err
	}
	var m SampleManifest
	if err := json.Unmarshal(raw, &m); err != nil {
		return SampleManifest{}, err
	}
	return m, nil
}

func (o *ObjectStore) ReadGenerationManifest(ctx context.Context, gen string) (GenerationManifest, error) {
	key := fmt.Sprintf("gen/%s/manifest.json", gen)
	raw, err := o.GetBytes(ctx, o.gcsBucket, key)
	if err != nil {
		return GenerationManifest{}, err
	}
	var m GenerationManifest
	if err := json.Unmarshal(raw, &m); err != nil {
		return GenerationManifest{}, err
	}
	return m, nil
}

// ReadAnyManifestReferencedKeys reads either a run/batch manifest.json or sample columns/manifest.json
// and returns every object key referenced (failing closed on unexpected storage errors).
func (o *ObjectStore) ReadAnyManifestReferencedKeys(ctx context.Context, gen string) ([]string, error) {
	var keys []string
	gm, err := o.ReadGenerationManifest(ctx, gen)
	if err == nil {
		keys = append(keys, fmt.Sprintf("gen/%s/manifest.json", gen))
		keys = append(keys, gm.ReferencedKeys()...)
	} else if !errors.Is(err, ErrObjectNotFound) {
		return nil, err
	}

	sm, err := o.ReadSampleManifest(ctx, gen)
	if err == nil {
		keys = append(keys, fmt.Sprintf("gen/%s/columns/manifest.json", gen))
		keys = append(keys, sm.ReferencedKeys()...)
	} else if !errors.Is(err, ErrObjectNotFound) {
		return nil, err
	}
	return keys, nil
}
