"""Download individual SoccerNet GSR clips without fetching a whole split.

Each split is a 9-11 GB zip on Hugging Face. A zip keeps its file list at the
end, so we can read that list with HTTP range requests and then download only
the bytes belonging to the clips we want.

Examples:
    uv run python scripts/download_gsr_clips.py --split valid --list
    uv run python scripts/download_gsr_clips.py --split valid --clips SNGS-043
"""

import argparse
import io
import shutil
import ssl
import urllib.request
import zipfile
from pathlib import Path

import certifi

BASE_URL = "https://huggingface.co/datasets/SoccerNet/SN-GSR-2025/resolve/main"
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "data" / "gsr"
SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())


class HttpRangeFile(io.RawIOBase):
    """A read-only, seekable file backed by HTTP range requests."""

    def __init__(self, url: str):
        self.url = url
        self.pos = 0
        with self._get(0, 0) as response:
            self.size = int(response.headers["Content-Range"].split("/")[1])

    def _get(self, start: int, end: int):
        request = urllib.request.Request(
            self.url, headers={"Range": f"bytes={start}-{end}"}
        )
        response = urllib.request.urlopen(request, context=SSL_CONTEXT, timeout=60)
        if response.status != 206:
            response.close()
            raise OSError("Server ignored the range request; stopping the download")
        return response

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        start = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = start + offset
        return self.pos

    def readinto(self, buffer) -> int:
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(buffer), self.size) - 1
        with self._get(self.pos, end) as response:
            data = response.read()
        buffer[: len(data)] = data
        self.pos += len(data)
        return len(data)


def clip_name(member: str) -> str | None:
    """Return the SNGS-xxx folder a zip member belongs to, if any."""
    return next((p for p in member.split("/") if p.startswith("SNGS-")), None)


def download_clip(archive: zipfile.ZipFile, clip: str, split_dir: Path) -> None:
    members = [
        m for m in archive.infolist() if clip_name(m.filename) == clip and not m.is_dir()
    ]
    root = split_dir.resolve()
    print(f"{clip}: {len(members)} files, {sum(m.compress_size for m in members) / 1e6:.0f} MB")

    # Reading in the order files are stored keeps the range requests sequential.
    for i, member in enumerate(sorted(members, key=lambda m: m.header_offset), 1):
        relative = member.filename[member.filename.index(clip) :]
        target = (root / relative).resolve()
        if not target.is_relative_to(root):
            raise ValueError(f"Unsafe path in archive: {member.filename}")
        if target.exists() and target.stat().st_size == member.file_size:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        with archive.open(member) as src, open(partial, "wb") as dst:
            shutil.copyfileobj(src, dst)
        partial.replace(target)
        if i % 100 == 0:
            print(f"  {i}/{len(members)}")
    print(f"  saved to {root / clip}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download individual SoccerNet GSR clips")
    parser.add_argument("--split", choices=["train", "valid", "test"], default="valid")
    parser.add_argument("--clips", nargs="+", default=[], help="for example SNGS-043")
    parser.add_argument("--list", action="store_true", help="list clips and exit")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if not args.list and not args.clips:
        parser.error("pass --clips or --list")

    remote = io.BufferedReader(HttpRangeFile(f"{BASE_URL}/{args.split}.zip"), 8 << 20)
    with zipfile.ZipFile(remote) as archive:
        available = sorted({c for n in archive.namelist() if (c := clip_name(n))})
        if args.list:
            print("\n".join(available))
            return
        if missing := set(args.clips) - set(available):
            parser.error(f"not in {args.split}: {', '.join(sorted(missing))}")
        for clip in args.clips:
            download_clip(archive, clip, args.out / args.split)


if __name__ == "__main__":
    main()
