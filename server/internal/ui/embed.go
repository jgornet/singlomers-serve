package ui

import (
	"embed"
	"io/fs"
)

//go:embed all:assets
var rawAssets embed.FS

// DistFS returns the embedded Svelte 5 UI static filesystem rooted at assets/.
func DistFS() fs.FS {
	sub, err := fs.Sub(rawAssets, "assets")
	if err != nil {
		panic(err)
	}
	return sub
}
