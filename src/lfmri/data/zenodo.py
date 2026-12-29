"""Access to the M4Raw archives on Zenodo.

Whole archives are downloaded with resume and an MD5 check. Single files can be
read out of a remote archive with HTTP range requests, so a few training
subjects do not cost a 12.7 GB download.
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import struct
import threading
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

RECORD_ID = "8056074"
_URL = "https://zenodo.org/api/records/{record}/files/{name}/content"
_AGENT = {"User-Agent": "python-urllib"}
_RETRY_STATUS = {429, 500, 502, 503, 504}
SLOW_AFTER_S = 20
SLOW_BYTES_PER_S = 200_000


@dataclass(frozen=True)
class Archive:
    name: str
    size: int
    md5: str

    @property
    def url(self) -> str:
        return _URL.format(record=RECORD_ID, name=self.name)


ARCHIVES = {
    "train": Archive(
        "M4RawV1.5_multicoil_train.zip", 12_692_032_951, "b26afbb2acca8c2dea91b94735b9a94a"
    ),
    "val": Archive(
        "M4RawV1.5_multicoil_val.zip", 2_980_446_721, "4768c897750b903c98b95dcd79284f7b"
    ),
    "test": Archive("M4Raw_multicoil_test.zip", 4_984_806_464, "fb2ff6b684493f122cad4a5f84cba82e"),
    "motion": Archive("M4RawV1.5_motion.zip", 2_478_156_686, "8c9335a05e0ad5e0c3030d327cb0110d"),
}


def _open(url: str, start: int, end: int | None, attempts: int = 6):
    """Open a byte range, retrying on rate limits and dropped connections."""
    span = f"bytes={start}-" + ("" if end is None else str(end))
    request = urllib.request.Request(url, headers={**_AGENT, "Range": span})
    for attempt in range(attempts):
        try:
            response = urllib.request.urlopen(request, timeout=60)
        except urllib.error.HTTPError as err:
            if err.code not in _RETRY_STATUS or attempt == attempts - 1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == attempts - 1:
                raise
        else:
            if response.status != 206:
                response.close()
                raise OSError(f"server ignored the range request (status {response.status})")
            return response
        time.sleep(min(60, 2**attempt * 2))
    raise AssertionError("unreachable")


class RangeFile(io.RawIOBase):
    """Read-only, seekable view of a remote file, or of a slice of it from `base`."""

    def __init__(self, url: str, size: int, base: int = 0):
        super().__init__()
        self._url, self._size, self._base, self._pos = url, size, base, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self._size}[whence]
        self._pos = max(0, base + offset)
        return self._pos

    def readinto(self, buffer) -> int:
        want = min(len(buffer), self._size - self._pos)
        if want <= 0:
            return 0
        first = self._base + self._pos
        with _open(self._url, first, first + want - 1) as response:
            data = response.read()
        buffer[: len(data)] = data
        self._pos += len(data)
        return len(data)


def open_remote_zip(archive: Archive, buffer_mb: int = 8) -> zipfile.ZipFile:
    raw = RangeFile(archive.url, archive.size)
    return zipfile.ZipFile(io.BufferedReader(raw, buffer_size=buffer_mb * 1024 * 1024))


def open_stored_member(
    archive: Archive, info: zipfile.ZipInfo, buffer_kb: int = 64
) -> io.BufferedReader:
    """Seekable view of one uncompressed member, so HDF5 can read only its metadata."""
    if info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"{info.filename} is compressed, so it cannot be read in place")
    with _open(archive.url, info.header_offset, info.header_offset + 29) as response:
        header = response.read()
    if header[:4] != b"PK\x03\x04":
        raise OSError(f"bad local header for {info.filename}")
    name_len, extra_len = struct.unpack("<HH", header[26:30])
    base = info.header_offset + 30 + name_len + extra_len
    raw = RangeFile(archive.url, info.file_size, base)
    return io.BufferedReader(raw, buffer_size=buffer_kb * 1024)


def safe_member_path(name: str, out_dir: Path) -> Path:
    """Flatten an archive member to its file name, rejecting anything odd."""
    base = Path(name.replace("\\", "/")).name
    if not base.endswith(".h5") or base.startswith("."):
        raise ValueError(f"unexpected archive member: {name!r}")
    return out_dir / base


def extract_members(zf: zipfile.ZipFile, names: list[str], out_dir: Path) -> list[Path]:
    """Extract members one by one. zipfile checks each CRC; partial files are never kept."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name in names:
        target = safe_member_path(name, out_dir)
        if not (target.exists() and target.stat().st_size == zf.getinfo(name).file_size):
            partial = target.with_suffix(".part")
            with zf.open(name) as src, open(partial, "wb") as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
            partial.replace(target)
        written.append(target)
    return written


def md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _fetch_segment(archive: Archive, partial: Path, start: int, end: int, attempts: int) -> None:
    """Fetch bytes [start, end) into place, continuing after dropped connections."""
    pos = start
    for attempt in range(attempts):
        try:
            with _open(archive.url, pos, end - 1) as response, open(partial, "r+b") as f:
                f.seek(pos)
                began, first = time.time(), pos
                while block := response.read(256 * 1024):
                    f.write(block)
                    pos += len(block)
                    waited = max(time.time() - began, 1e-6)
                    if waited > SLOW_AFTER_S and (pos - first) / waited < SLOW_BYTES_PER_S:
                        break  # some connections crawl; a new one is usually faster
        except OSError as err:
            print(f"{archive.name}: retry at {pos} after {type(err).__name__}", flush=True)
            time.sleep(min(30, 2 * (attempt + 1)))
        if pos >= end:
            return
    raise OSError(f"{archive.name}: bytes {pos}-{end} failed after {attempts} attempts")


def download(
    archive: Archive, out_dir: Path, streams: int = 6, segment_mb: int = 32, attempts: int = 20
) -> Path:
    """Download a whole archive in parallel segments with resume, then verify its MD5.

    Zenodo limits the speed of each connection, so several streams are much faster.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    target, partial = out_dir / archive.name, out_dir / (archive.name + ".part")
    state = out_dir / (archive.name + ".segments.json")
    if target.exists():
        if md5sum(target) != archive.md5:
            raise OSError(f"MD5 mismatch for existing {target}")
        return target

    size = segment_mb * 1024 * 1024
    done: set[int] = set()
    if partial.exists() and state.exists():
        saved = json.loads(state.read_text())
        if saved["segment_mb"] == segment_mb and partial.stat().st_size == archive.size:
            done = set(saved["done"])
    if not done:
        partial.unlink(missing_ok=True)
        free = shutil.disk_usage(out_dir).free
        if free < archive.size + 2 * 1024**3:
            raise OSError(f"not enough space for {archive.name}: {free / 1e9:.1f} GB free")
        with open(partial, "wb") as f:
            f.truncate(archive.size)

    starts = range(0, archive.size, size)
    lock, began, fetched = threading.Lock(), time.time(), 0

    def work(index: int) -> None:
        nonlocal fetched
        end = min(starts[index] + size, archive.size)
        _fetch_segment(archive, partial, starts[index], end, attempts)
        with lock:
            done.add(index)
            fetched += end - starts[index]
            state.write_text(json.dumps({"segment_mb": segment_mb, "done": sorted(done)}))
            if len(done) % 10 == 0:
                rate = fetched / 1e6 / (time.time() - began)
                print(f"{archive.name}: {len(done)}/{len(starts)}, {rate:.1f} MB/s", flush=True)

    with ThreadPoolExecutor(streams) as pool:
        list(pool.map(work, [i for i in range(len(starts)) if i not in done]))

    if md5sum(partial) != archive.md5:
        raise OSError(f"{archive.name}: MD5 mismatch, delete {partial} and retry")
    partial.replace(target)
    state.unlink(missing_ok=True)
    return target


def extract(archive: Path, folder: Path) -> tuple[int, int]:
    """Unpack the H5 files of an archive into one flat folder.

    Complete files are kept, so an interrupted run continues. Returns how many files were
    written and how many the archive holds. Unpacking opens no volume.
    """
    folder.mkdir(parents=True, exist_ok=True)
    written = 0
    with zipfile.ZipFile(archive) as z:
        members = [i for i in z.infolist() if i.filename.endswith(".h5")]
        for info in members:
            target = folder / Path(info.filename).name
            if target.is_file() and target.stat().st_size == info.file_size:
                continue
            part = target.with_suffix(".part")
            with z.open(info) as source, open(part, "wb") as f:  # checks the CRC
                shutil.copyfileobj(source, f, 1024 * 1024)
            part.replace(target)
            written += 1
    return written, len(members)
