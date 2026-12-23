package storage

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"regexp"
	"strconv"
)

var (
	ErrUnknownGene = errors.New("unknown gene index")
	ErrInvalidNpy  = errors.New("invalid npy header")
)

type NpyHeader struct {
	HeaderBytes int64
	Descr       string
	ItemSize    int
	Shape       []int64
}

var (
	descrRe = regexp.MustCompile(`'descr'\s*:\s*'([^']+)'`)
	shapeRe = regexp.MustCompile(`'shape'\s*:\s*\(([^)]*)\)`)
)

// ParseNpyHeader parses a NumPy .npy v1/v2/v3 header and returns payload offset and dtype info.
func ParseNpyHeader(raw []byte) (NpyHeader, error) {
	if len(raw) < 10 || string(raw[:6]) != "\x93NUMPY" {
		return NpyHeader{}, ErrInvalidNpy
	}
	major := raw[6]
	var headerLen int
	var hdrStart int
	switch major {
	case 1:
		headerLen = int(binary.LittleEndian.Uint16(raw[8:10]))
		hdrStart = 10
	case 2, 3:
		if len(raw) < 12 {
			return NpyHeader{}, ErrInvalidNpy
		}
		headerLen = int(binary.LittleEndian.Uint32(raw[8:12]))
		hdrStart = 12
	default:
		return NpyHeader{}, fmt.Errorf("%w: unsupported version %d", ErrInvalidNpy, major)
	}
	totalHeader := hdrStart + headerLen
	if len(raw) < totalHeader {
		return NpyHeader{}, ErrInvalidNpy
	}
	dict := string(raw[hdrStart:totalHeader])
	dm := descrRe.FindStringSubmatch(dict)
	if dm == nil {
		return NpyHeader{}, ErrInvalidNpy
	}
	descr := dm[1]
	itemSize := 0
	if len(descr) >= 2 {
		if n, err := strconv.Atoi(descr[2:]); err == nil {
			itemSize = n
		}
	}
	var shape []int64
	if sm := shapeRe.FindStringSubmatch(dict); sm != nil {
		for _, tok := range regexp.MustCompile(`[0-9]+`).FindAllString(sm[1], -1) {
			v, _ := strconv.ParseInt(tok, 10, 64)
			shape = append(shape, v)
		}
	}
	return NpyHeader{
		HeaderBytes: int64(totalHeader),
		Descr:       descr,
		ItemSize:    itemSize,
		Shape:       shape,
	}, nil
}

// ReadNpySlice reads the elements [from, to) of a 1-dimensional .npy file on GCS with range reads. It returns their
// bytes and the size of 1 element.
func (o *ObjectStore) ReadNpySlice(ctx context.Context, key string, from, to int64) ([]byte, int, error) {
	head, err := o.ReadRangeGCS(ctx, key, 0, 255) // numpy pads the header of a 1-dimensional array to 128 bytes
	if err != nil {
		return nil, 0, err
	}
	hdr, err := ParseNpyHeader(head)
	if err != nil {
		return nil, 0, err
	}
	if hdr.ItemSize == 0 || len(hdr.Shape) != 1 || from < 0 || to <= from || to > hdr.Shape[0] {
		return nil, 0, fmt.Errorf("%w: elements %d to %d of %s", ErrInvalidNpy, from, to, key)
	}
	size := int64(hdr.ItemSize)
	raw, err := o.ReadRangeGCS(ctx, key, hdr.HeaderBytes+from*size, hdr.HeaderBytes+to*size-1)
	if err == nil && int64(len(raw)) != (to-from)*size {
		err = fmt.Errorf("short range read of %s", key)
	}
	return raw, hdr.ItemSize, err
}

// ReadGeneColumn reads a single sparse gene column using HTTP Range GETs on GCS X.csc/*.npy.
func (o *ObjectStore) ReadGeneColumn(ctx context.Context, sampleGen string, geneIdx int) ([]float32, error) {
	man, err := o.ReadSampleManifest(ctx, sampleGen)
	if err != nil {
		return nil, err
	}
	if geneIdx < 0 || geneIdx >= len(man.CSC.Indptr)-1 {
		return nil, ErrUnknownGene
	}
	start, end := man.CSC.Indptr[geneIdx], man.CSC.Indptr[geneIdx+1]
	out := make([]float32, man.Cells)
	if start == end {
		return out, nil
	}
	idxItem := man.CSC.IndicesItemSize
	if idxItem == 0 {
		idxItem = 4
	}
	dataItem := man.CSC.DataItemSize
	if dataItem == 0 {
		dataItem = 4
	}
	idxRaw, err := o.ReadRangeGCS(ctx, man.CSC.IndicesKey,
		man.CSC.IndicesHeaderBytes+start*int64(idxItem),
		man.CSC.IndicesHeaderBytes+end*int64(idxItem)-1)
	if err != nil {
		return nil, err
	}
	valRaw, err := o.ReadRangeGCS(ctx, man.CSC.DataKey,
		man.CSC.DataHeaderBytes+start*int64(dataItem),
		man.CSC.DataHeaderBytes+end*int64(dataItem)-1)
	if err != nil {
		return nil, err
	}
	return ScatterFloat32(out, idxRaw, idxItem, valRaw, dataItem)
}

// ScatterFloat32 puts the values of 1 sparse column at their rows in `out`.
func ScatterFloat32(out []float32, idxRaw []byte, idxItem int, valRaw []byte, dataItem int) ([]float32, error) {
	nnz := len(idxRaw) / idxItem
	if len(valRaw)/dataItem < nnz {
		return nil, fmt.Errorf("short range read: idx=%d val=%d", nnz, len(valRaw)/dataItem)
	}
	for i := 0; i < nnz; i++ {
		var row int
		switch idxItem {
		case 4:
			row = int(int32(binary.LittleEndian.Uint32(idxRaw[i*4 : i*4+4])))
		case 8:
			row = int(int64(binary.LittleEndian.Uint64(idxRaw[i*8 : i*8+8])))
		default:
			return nil, fmt.Errorf("unsupported index width %d", idxItem)
		}
		var val float32
		switch dataItem {
		case 4:
			val = math.Float32frombits(binary.LittleEndian.Uint32(valRaw[i*4 : i*4+4]))
		case 8:
			val = float32(math.Float64frombits(binary.LittleEndian.Uint64(valRaw[i*8 : i*8+8])))
		default:
			return nil, fmt.Errorf("unsupported value width %d", dataItem)
		}
		if row >= 0 && row < len(out) {
			out[row] = val
		}
	}
	return out, nil
}
