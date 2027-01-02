"""
remote_cdf.py - A part of a CDF file on a web server

Daily files of TRACERS hold up to 500 MB. This module reads the records of a time range with HTTP range requests, a few
MB in all. cdflib reads the headers and decodes the values; the index of the data blocks is walked here, because cdflib
would fetch the beginning of every block in the file.
"""

import io
import zlib

import numpy as np

from errors import DamagedFile

CHUNK = 1 << 19                  # smallest piece asked for: waiting for a request costs more than half a megabyte
NEAR = 25_000_000                # data blocks closer than this come with one request
_VXR, _VVR, _CVVR = 6, 7, 13     # record types of the CDF format: index, data, compressed data


class _RangeFile(io.RawIOBase):
    """A file on a server, read in pieces that are kept in memory. get(first, last) returns (bytes, size of the file)."""

    def __init__(self, get):
        self._get, self._pos, self._kept = get, 0, {}
        first, self.size = get(0, CHUNK - 1)
        self._keep(0, first)

    def _keep(self, chunk: int, data: bytes):
        for i in range(0, len(data), CHUNK):
            self._kept[chunk + i // CHUNK] = data[i:i + CHUNK]

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self._pos = offset + (0, self._pos, self.size)[whence]
        return self._pos

    def read(self, n: int = -1) -> bytes:
        data = self.piece(self._pos, self.size - self._pos if n < 0 else n)
        self._pos += len(data)
        return data

    def piece(self, start: int, n: int) -> bytes:
        end = min(start + n, self.size)
        if end <= start:
            return b''
        a, b = start // CHUNK, (end - 1) // CHUNK
        missing = [k for k in range(a, b + 1) if k not in self._kept]
        if missing:
            last = min((missing[-1] + 1) * CHUNK, self.size) - 1
            self._keep(missing[0], self._get(missing[0] * CHUNK, last)[0])
        data = b''.join(self._kept[k] for k in range(a, b + 1))
        return data[start - a * CHUNK:end - a * CHUNK]


class RemoteCDF:
    """Variables of a CDF 3 file, whole or a range of records."""

    def __init__(self, get):
        from cdflib.cdfread import CDF
        self._file = _RangeFile(get)
        head = self._file.piece(0, 8)
        if head[:4] != b'\xcd\xf3\x00\x01' or head[4:] != b'\x00\x00\xff\xff':
            raise DamagedFile("the file on the server is not an uncompressed CDF 3 file")
        file = self._file

        class Remote(CDF):
            def _file_or_url_or_s3_handler(self, *_):
                return file
        self._cdf = Remote('https://remote.cdf')        # a name that cdflib does not look for on the disk

    def records(self, name: str) -> int:
        return self._cdf.vdr_info(name).max_rec + 1

    def _index(self, head: int, start: int, stop: int) -> list:
        """[(first record, last record, position in the file)] of the data blocks that hold records start to stop - 1. The
        index is a tree whose nodes say which records are below them: only those branches are read."""
        out, todo = [], [head]
        while todo:
            at = todo.pop()
            while at > 0:
                size = int.from_bytes(self._file.piece(at, 8), 'big')
                node = self._file.piece(at + 8, size - 8)
                following, room, used = (int.from_bytes(node[a:b], 'big', signed=True) for a, b in ((4, 12), (12, 16), (16, 20)))
                first, last = (np.frombuffer(node, '>i4', room, 20 + 4 * room * k)[:used] for k in (0, 1))
                places = np.frombuffer(node, '>i8', room, 20 + 8 * room)[:used]
                wanted = np.nonzero((last >= start) & (first < stop))[0]
                if len(wanted):
                    if int.from_bytes(self._file.piece(int(places[wanted[0]]) + 8, 4), 'big') == _VXR:
                        todo.extend(places[wanted].tolist())
                    else:
                        out.extend((int(first[k]), int(last[k]), int(places[k])) for k in wanted)
                at = following if used and last[-1] + 1 < stop else 0
        return sorted(out)

    def read(self, name: str, start: int = 0, stop: int = None) -> np.ndarray:
        """Records start to stop - 1 of a variable."""
        info = self._cdf.vdr_info(name)
        stop = info.max_rec + 1 if stop is None else min(stop, info.max_rec + 1)
        shape = [n for n, varies in zip(info.dim_sizes, info.dim_vary) if varies]
        width = self._cdf._type_size(info.data_type, info.num_elements) * int(np.prod(shape, dtype=np.int64))
        blocks, parts = self._index(info.head_vxr, start, stop), []
        if len(blocks) > 1 and blocks[-1][2] - blocks[0][2] < NEAR:          # one request for neighboring blocks
            self._file.piece(blocks[0][2], blocks[-1][2] - blocks[0][2] + 1)
        for first, last, at in blocks:
            a, b = max(start, first), min(stop, last + 1)
            size, kind = int.from_bytes(self._file.piece(at, 8), 'big'), int.from_bytes(self._file.piece(at + 8, 4), 'big')
            if kind == _VVR:             # not compressed: only the records asked for
                parts.append(self._file.piece(at + 12 + (a - first) * width, (b - a) * width))
            elif kind == _CVVR:
                packed = self._file.piece(at + 24, size - 24)
                parts.append(zlib.decompress(packed, wbits=47)[(a - first) * width:(b - first) * width])
            else:
                raise DamagedFile(f"{name} has a data block of unknown type {kind}")
        data = bytearray(b''.join(parts))
        if len(data) != (stop - start) * width:
            raise DamagedFile(f"{name} is not complete in the file on the server")
        return np.asarray(self._cdf._read_data(data, info.data_type, stop - start, info.num_elements, shape))

    def first_at(self, name: str, value: int) -> int:
        """Index of the first record of a rising time axis that is not below value."""
        low, high = 0, self.records(name)
        while low < high:
            middle = (low + high) // 2
            if int(np.ravel(self.read(name, middle, middle + 1))[0]) < value:
                low = middle + 1
            else:
                high = middle
        return low
