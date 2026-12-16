const BLOCK = 512
export const XENIUM_FILES = ['cell_feature_matrix.h5', 'cells.csv.gz']

// 1 ustar header block. `name` is 1 of the 2 fixed ASCII names, so it needs no prefix field.
export function tarHeader(name: string, size: number, seconds: number): Uint8Array {
  const block = new Uint8Array(BLOCK)
  const encoder = new TextEncoder()
  const put = (text: string, offset: number) => block.set(encoder.encode(text), offset)
  const octal = (value: number, digits: number) => value.toString(8).padStart(digits, '0') + '\0'
  put(name, 0)
  put(octal(0o644, 7), 100) // mode
  put(octal(0, 7), 108) // uid
  put(octal(0, 7), 116) // gid
  put(octal(size, 11), 124) // 11 octal digits: a size below 8 GiB
  put(octal(seconds, 11), 136) // mtime
  put('        ', 148) // the checksum is computed with 8 spaces in its field
  put('0', 156) // a regular file
  put('ustar\0' + '00', 257)
  let sum = 0
  for (const byte of block) sum += byte
  put(sum.toString(8).padStart(6, '0') + '\0 ', 148)
  return block
}

// A Blob of Blob parts keeps a reference to each File. The browser reads the bytes when it sends them.
export function xeniumTar(files: File[], seconds = Math.floor(Date.now() / 1000)): Blob {
  const parts: BlobPart[] = []
  for (const name of XENIUM_FILES) {
    const found = files.filter((file) => file.name === name)
    if (found.length === 0) throw new Error(`The directory has no ${name}`)
    if (found.length > 1) {
      throw new Error(`The directory has ${found.length} files with the name ${name}. Choose the directory of 1 section`)
    }
    const file = found[0]
    if (file.size >= 8 * 2 ** 30) throw new Error(`${name} is too large for a tar header`)
    parts.push(
      tarHeader(name, file.size, seconds) as Uint8Array<ArrayBuffer>,
      file,
      new Uint8Array((BLOCK - (file.size % BLOCK)) % BLOCK),
    )
  }
  parts.push(new Uint8Array(2 * BLOCK)) // the end of a tar archive: 2 blocks of zeros
  return new Blob(parts, { type: 'application/x-tar' })
}
