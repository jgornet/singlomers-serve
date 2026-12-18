package storage

import (
	"container/list"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"sync"
)

type DiskLRU struct {
	dir      string
	maxBytes int64
	mu       sync.Mutex
	curBytes int64
	ll       *list.List
	entries  map[string]*list.Element
}

type lruEntry struct {
	key  string
	path string
	size int64
}

func NewDiskLRU(dir string, maxBytes int64) (*DiskLRU, error) {
	if maxBytes <= 0 {
		maxBytes = 2 << 30
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, err
	}
	return &DiskLRU{
		dir:      dir,
		maxBytes: maxBytes,
		ll:       list.New(),
		entries:  make(map[string]*list.Element),
	}, nil
}

func (c *DiskLRU) filePath(key string) string {
	h := sha256.Sum256([]byte(key))
	return filepath.Join(c.dir, hex.EncodeToString(h[:]))
}

func (c *DiskLRU) Get(key string) ([]byte, bool) {
	c.mu.Lock()
	el, ok := c.entries[key]
	if !ok {
		c.mu.Unlock()
		return nil, false
	}
	c.ll.MoveToFront(el)
	p := el.Value.(*lruEntry).path
	c.mu.Unlock()

	raw, err := os.ReadFile(p)
	if err != nil {
		c.mu.Lock()
		if cur, still := c.entries[key]; still && cur == el {
			c.removeElementLocked(cur)
		}
		c.mu.Unlock()
		return nil, false
	}
	return raw, true
}

func (c *DiskLRU) Put(key string, data []byte) {
	if int64(len(data)) > c.maxBytes {
		return
	}
	p := c.filePath(key)
	tmp := p + ".tmp"
	if err := os.WriteFile(tmp, data, 0o600); err != nil {
		return
	}
	if err := os.Rename(tmp, p); err != nil {
		_ = os.Remove(tmp)
		return
	}

	c.mu.Lock()
	defer c.mu.Unlock()
	if el, ok := c.entries[key]; ok {
		ent := el.Value.(*lruEntry)
		c.curBytes -= ent.size
		ent.size = int64(len(data))
		c.curBytes += ent.size
		c.ll.MoveToFront(el)
	} else {
		ent := &lruEntry{key: key, path: p, size: int64(len(data))}
		el := c.ll.PushFront(ent)
		c.entries[key] = el
		c.curBytes += ent.size
	}
	for c.curBytes > c.maxBytes && c.ll.Len() > 0 {
		back := c.ll.Back()
		if back == nil {
			break
		}
		c.removeElementLocked(back)
	}
}

func (c *DiskLRU) removeElementLocked(el *list.Element) {
	ent := el.Value.(*lruEntry)
	c.ll.Remove(el)
	delete(c.entries, ent.key)
	c.curBytes -= ent.size
	_ = os.Remove(ent.path)
}
