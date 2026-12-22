"""PE64 binary loader, section mapper, `.pdata` parser, and `.map` symbol reader."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
import struct
from typing import Dict, List, Optional, Tuple
import pefile


@dataclass(frozen=True)
class SectionInfo:
    name: str
    rva: int
    virtual_size: int
    raw_offset: int
    raw_size: int
    characteristics: int
    entropy: float

    @property
    def is_executable(self) -> bool:
        return bool(self.characteristics & 0x20000000)

    @property
    def is_writable(self) -> bool:
        return bool(self.characteristics & 0x80000000)


@dataclass(frozen=True)
class PdataEntry:
    begin_rva: int
    end_rva: int
    unwind_rva: int


def shannon_entropy(data: bytes) -> float:
    if not data:
        return 0.0
    counts = [0] * 256
    for b in data:
        counts[b] += 1
    n = len(data)
    ent = 0.0
    for c in counts:
        if c:
            p = c / n
            ent -= p * math.log2(p)
    return ent


class PeImage:
    """Mapped x64 PE image supporting zero-hardcoded VA/RVA reads and metadata."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.raw_bytes = self.path.read_bytes()
        self.pe = pefile.PE(data=self.raw_bytes, fast_load=False)
        self.image_base: int = self.pe.OPTIONAL_HEADER.ImageBase
        self.size_of_image: int = self.pe.OPTIONAL_HEADER.SizeOfImage
        self.entry_rva: int = self.pe.OPTIONAL_HEADER.AddressOfEntryPoint
        self.is_64bit: bool = self.pe.PE_TYPE == pefile.OPTIONAL_HEADER_MAGIC_PE_PLUS

        # Build flat mapped virtual image for fast O(1) VA/RVA slicing
        self.mapped = bytearray(self.size_of_image)
        hdr_size = min(self.pe.OPTIONAL_HEADER.SizeOfHeaders, len(self.raw_bytes), self.size_of_image)
        self.mapped[:hdr_size] = self.raw_bytes[:hdr_size]

        self.sections: List[SectionInfo] = []
        for s in self.pe.sections:
            name = s.Name.rstrip(b"\x00").decode("ascii", errors="replace")
            raw = s.get_data()
            rva = s.VirtualAddress
            copy_len = min(len(raw), max(0, self.size_of_image - rva))
            if copy_len > 0:
                self.mapped[rva : rva + copy_len] = raw[:copy_len]
            self.sections.append(
                SectionInfo(
                    name=name,
                    rva=rva,
                    virtual_size=s.Misc_VirtualSize,
                    raw_offset=s.PointerToRawData,
                    raw_size=s.SizeOfRawData,
                    characteristics=s.Characteristics,
                    entropy=shannon_entropy(raw),
                )
            )

        self.pdata: List[PdataEntry] = self._parse_pdata()
        self.exports: Dict[str, int] = self._parse_exports()

    def _parse_pdata(self) -> List[PdataEntry]:
        entries: List[PdataEntry] = []
        exc_dir = self.pe.OPTIONAL_HEADER.DATA_DIRECTORY[
            pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_EXCEPTION"]
        ]
        if exc_dir.VirtualAddress == 0 or exc_dir.Size == 0:
            return entries
        raw = self.read_rva(exc_dir.VirtualAddress, exc_dir.Size)
        for off in range(0, len(raw) - 11, 12):
            b, e, u = struct.unpack_from("<III", raw, off)
            if b == 0 and e == 0 and u == 0:
                break
            entries.append(PdataEntry(begin_rva=b, end_rva=e, unwind_rva=u))
        return entries

    def _parse_exports(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        if hasattr(self.pe, "DIRECTORY_ENTRY_EXPORT"):
            for exp in self.pe.DIRECTORY_ENTRY_EXPORT.symbols:
                if exp.name:
                    out[exp.name.decode("ascii", errors="replace")] = exp.address
        return out

    def va_to_rva(self, va: int) -> int:
        return va - self.image_base

    def rva_to_va(self, rva: int) -> int:
        return self.image_base + rva

    def contains_va(self, va: int) -> bool:
        rva = va - self.image_base
        return 0 <= rva < self.size_of_image

    def read_rva(self, rva: int, size: int) -> bytes:
        if rva < 0 or rva + size > self.size_of_image:
            raise ValueError(
                f"RVA slice 0x{rva:x}+0x{size:x} out of image bounds 0x{self.size_of_image:x}"
            )
        return bytes(self.mapped[rva : rva + size])

    def read_va(self, va: int, size: int) -> bytes:
        return self.read_rva(va - self.image_base, size)

    def read_u8(self, va: int) -> int:
        return self.read_va(va, 1)[0]

    def read_u16(self, va: int) -> int:
        return struct.unpack("<H", self.read_va(va, 2))[0]

    def read_u32(self, va: int) -> int:
        return struct.unpack("<I", self.read_va(va, 4))[0]

    def read_u64(self, va: int) -> int:
        return struct.unpack("<Q", self.read_va(va, 8))[0]

    def section_for_rva(self, rva: int) -> Optional[SectionInfo]:
        for s in self.sections:
            span = max(s.virtual_size, s.raw_size)
            if s.rva <= rva < s.rva + span:
                return s
        return None

    def pdata_for_rva(self, rva: int) -> Optional[PdataEntry]:
        for p in self.pdata:
            if p.begin_rva <= rva < p.end_rva:
                return p
        return None

    def is_executable_va(self, va: int) -> bool:
        if not self.contains_va(va):
            return False
        sec = self.section_for_rva(va - self.image_base)
        return bool(sec and sec.is_executable)


def parse_map_symbols(map_path: str | Path, image_base: int) -> Dict[str, int]:
    """Parse GNU ld or MSVC `.map` file into `{symbol_name: rva}`."""
    text = Path(map_path).read_text(encoding="utf-8", errors="replace")
    syms: Dict[str, int] = {}
    # GNU ld format:  0x0000000140001540                fn_arith_mba
    gnu_re = re.compile(r"^\s+0x([0-9a-fA-F]{8,16})\s+([A-Za-z_][A-Za-z0-9_@$]*)\s*$")
    # MSVC format:    0001:00000540       fn_arith_mba               0000000140001540 f   case0.obj
    msvc_re = re.compile(
        r"^\s+[0-9a-fA-F]{4}:[0-9a-fA-F]{8}\s+([A-Za-z_?][A-Za-z0-9_@?$]*)\s+([0-9a-fA-F]{8,16})\s+"
    )
    for line in text.splitlines():
        m = gnu_re.match(line)
        if m:
            va = int(m.group(1), 16)
            name = m.group(2)
            if va >= image_base:
                syms[name] = va - image_base
            continue
        m = msvc_re.match(line)
        if m:
            name = m.group(1)
            va = int(m.group(2), 16)
            if va >= image_base:
                syms[name] = va - image_base
    return syms
