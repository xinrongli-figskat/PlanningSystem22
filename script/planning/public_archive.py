"""List or extract named Zenodo ZIP members with verified HTTP byte ranges and ZIP CRC."""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tempfile
import zipfile

ARCHIVES = {
    "LumASe": ("7181338", "L1-L5FineSegMix-663case.zip", 2939692238, "baf6374a927e9591dbae3314570bdb1e"),
    "LumVBCanSeg": ("8181250", "LumVBCanSeg.zip", 10075438693, "529041a9d9215898101c7d2c9d735965"),
}


class RangeFile(io.RawIOBase):
    def __init__(self, url, length):
        self.url, self.length, self.position = url, length, 0
        self.start, self.block = 0, b""

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        pos = (0, self.position, self.length)[whence] + offset
        if pos < 0:
            raise ValueError("negative offset")
        self.position = pos
        return pos

    def read(self, size=-1):
        end = self.length if size < 0 else min(self.length, self.position + size)
        if end <= self.position:
            return b""
        if not (self.start <= self.position and end <= self.start + len(self.block)):
            self.start = self.position
            # Read ahead for the ZIP directory and streaming decompression.
            last = min(self.length, max(end, self.start + 1024**2)) - 1
            with tempfile.TemporaryDirectory() as tmp:
                header, body = (Path(tmp)/n for n in ("headers", "bytes"))
                subprocess.run(["curl.exe", "-fsSL", "--retry", "5", "--retry-all-errors", "--max-time", "90",
                                "--range", f"{self.start}-{last}", "--max-filesize", str(last-self.start+1),
                                "-D", str(header), "-o", str(body), self.url], check=True)
                ranges = re.findall(r"(?im)^content-range:\s*bytes (\d+)-(\d+)/(\d+)", header.read_text())
                expected = self.start, last, self.length
                if not ranges or tuple(map(int, ranges[-1])) != expected:
                    raise ValueError("unverified Content-Range " + repr(ranges))
                self.block = body.read_bytes()
                if len(self.block) != last-self.start+1:
                    raise ValueError("incomplete range")
        part = self.block[self.position-self.start:end-self.start]
        self.position = end
        return part


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=ARCHIVES)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("members", nargs="*")
    args = parser.parse_intermixed_args()
    record, filename, size, checksum = ARCHIVES[args.dataset]
    args.cache.mkdir(parents=True, exist_ok=True)
    local = args.cache / filename
    if local.exists():
        h = hashlib.md5()
        with local.open("rb") as stream:
            for block in iter(lambda: stream.read(8*1024**2), b""):
                h.update(block)
        if h.hexdigest() != checksum:
            raise ValueError("full ZIP MD5 mismatch")
        source = local
    else:
        source = RangeFile(f"https://zenodo.org/records/{record}/files/{filename}", size)
    with zipfile.ZipFile(source) as archive:
        inventory = [{"path": i.filename, "bytes": i.file_size, "crc32": f"{i.CRC:08x}"} for i in archive.infolist()]
        (args.cache / (args.dataset + "_members.json")).write_text(json.dumps(inventory, indent=2))
        print(len(inventory), "members", inventory[:3], flush=True)
        for name in args.members:
            rel = PurePosixPath(name)
            if rel.is_absolute() or ".." in rel.parts or "\\" in name or ":" in name:
                raise ValueError("invalid archive path")
            dest = args.cache / args.dataset / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            info = archive.getinfo(name)
            import zlib
            if dest.exists() and dest.stat().st_size == info.file_size and zlib.crc32(dest.read_bytes()) == info.CRC:
                continue
            import os
            tmp = dest.with_suffix(dest.suffix+f".{os.getpid()}.part")
            with archive.open(info) as inp, tmp.open("wb") as out:
                shutil.copyfileobj(inp, out, length=512*1024)
            tmp.replace(dest)
            print("verified ZIP member", name, flush=True)


if __name__ == "__main__":
    main()

