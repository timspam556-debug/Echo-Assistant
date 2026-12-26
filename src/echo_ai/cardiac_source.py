"""Read original CardiacUDC sources without changing or extracting archive parts."""
import gzip
from pathlib import Path
import struct
import zlib
import nibabel as nib
import numpy as np


class SplitZip:
    """Чтение ZIP64 по томам; исходные файлы не переименовываются."""

    def __init__(self, folder):
        self.parts = sorted(folder.glob("cardiacUDC_dataset.z[0-9][0-9]"))
        tail = folder / "cardiacUDC_dataset.change2zip"
        if not tail.exists():
            tail = folder / "cardiacUDC_dataset.zip"
        if not self.parts or not tail.exists():
            raise FileNotFoundError("Нужны все .z01, .z02, ... и .change2zip (или .zip)")
        for i, path in enumerate(self.parts, 1):
            if path.suffix != f".z{i:02d}":
                raise ValueError("Пропущен том архива")
        self.parts.append(tail)
        self.sizes = [p.stat().st_size for p in self.parts]
        # ZIP64 locator расположен непосредственно перед обычным EOCD.
        with tail.open("rb") as f:
            f.seek(max(0, self.sizes[-1] - 65557))
            end = f.read()
        eocd = end.rfind(b"PK\x05\x06")
        if eocd < 20 or end[eocd-20:eocd-16] != b"PK\x06\x07":
            raise ValueError("Ожидался многотомный ZIP64")
        _, disk, offset, total_disks = struct.unpack_from("<4sIQI", end, eocd-20)
        if total_disks != len(self.parts):
            raise ValueError("Число томов не соответствует ZIP64")
        header = struct.unpack("<4sQ2H2I4Q", self.read_at(disk, offset, 56))
        if header[0] != b"PK\x06\x06":
            raise ValueError("Повреждён заголовок ZIP64")
        central = self.read_at(header[5], header[9], header[8])
        self.entries = {}
        pos = 0
        for _ in range(header[7]):
            h = struct.unpack_from("<4s6H3I5H2I", central, pos)
            if h[0] != b"PK\x01\x02":
                raise ValueError("Повреждён каталог ZIP")
            name = central[pos+46:pos+46+h[10]].decode("utf-8" if h[3] & 2048 else "cp437")
            if name in self.entries:
                raise ValueError(f"Повтор имени в архиве: {name}")
            if 0xffffffff in (h[8], h[9], h[16]) or h[13] == 65535:
                raise ValueError("ZIP64 extra у отдельного файла пока не поддержан")
            self.entries[name] = h
            pos += 46 + h[10] + h[11] + h[12]
        if pos != len(central):
            raise ValueError("Неверный размер каталога ZIP")

    def read_at(self, disk, offset, size):
        result = bytearray()
        while size:
            if disk >= len(self.parts):
                raise EOFError("Не хватает частей ZIP")
            if offset >= self.sizes[disk]:
                offset -= self.sizes[disk]
                disk += 1
                continue
            with self.parts[disk].open("rb") as f:
                f.seek(offset)
                chunk = f.read(min(size, self.sizes[disk] - offset))
            if not chunk:
                raise EOFError("Неожиданный конец тома")
            result.extend(chunk)
            size -= len(chunk)
            disk += 1
            offset = 0
        return bytes(result)

    def read(self, name):
        h = self.entries[name]
        if h[3] & 1:
            raise ValueError("Зашифрованный ZIP не поддержан")
        local = self.read_at(h[13], h[16], 30)
        if local[:4] != b"PK\x03\x04":
            raise ValueError(f"Повреждён локальный заголовок: {name}")
        name_len, extra_len = struct.unpack_from("<HH", local, 26)
        data = self.read_at(h[13], h[16]+30+name_len+extra_len, h[8])
        if h[4] == 8:
            data = zlib.decompress(data, -15)
        elif h[4] != 0:
            raise ValueError(f"Неподдерживаемое сжатие: {h[4]}")
        if len(data) != h[9] or zlib.crc32(data) != h[7]:
            raise ValueError(f"Ошибка контрольной суммы: {name}")
        return data


class Source:
    def __init__(self, path):
        self.root = path
        self.archive = None
        if (path / "cardiacUDC_dataset").is_dir():
            self.root = path / "cardiacUDC_dataset"
        if any(self.root.glob("cardiacUDC_dataset.z[0-9][0-9]")):
            self.archive = SplitZip(self.root)
            self.names = sorted(n for n in self.archive.entries if n.endswith(".nii.gz"))
        else:
            self.names = sorted(p.relative_to(self.root).as_posix()
                                for p in self.root.rglob("*.nii.gz"))
        if not self.names:
            raise ValueError("Не найдены NIfTI-файлы или части архива")

    def load(self, name):
        if self.archive:
            return nib.Nifti1Image.from_bytes(gzip.decompress(self.archive.read(name)))
        return nib.load(self.root / name)
