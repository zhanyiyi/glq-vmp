#!/usr/bin/env python3
"""Generate clean VMProtect 3.12 .vmp project files for Case 1, Case 2, and Case 3."""
from pathlib import Path

BASE = Path(r"F:\0-工具集\vmp研究\samples")

def write_vmp(path: Path, input_exe: str, output_exe: str, funcs: list, comp_type: int, options: int = 0):
    procs = "\n".join(
        f'            <Procedure MapAddress="{fn}" IncludedInCompilation="true" Options="0" CompilationType="{comp_type}"/>'
        for fn in funcs
    )
    xml = f'''<?xml version="1.0" encoding="UTF-8"?>
<Document>
    <Protection InputFileName="{input_exe}" Options="{options}" CheckKernelDebugger="false" CompressionMode="0" VMCodeSectionName=".vmp" VMExecutorCount="1" LicenseDataFileName="" OutputFileName="{output_exe}" WaterMarkName="" RunParameters="">
        <Folders/>
        <Procedures>
{procs}
        </Procedures>
    </Protection>
    <DLLBox/>
    <Script IncludedInCompilation="false"></Script>
</Document>
'''
    path.write_text(xml, encoding="utf-8")
    print(f"Wrote {path}")

# Case 1: sha256 (136 LOC)
c1_dir = BASE / "case1_100loc"
c1_all = ["sha256_transform", "sha256_init", "sha256_update", "sha256_final"]
write_vmp(c1_dir / "case1_virt_1fn.vmp", "case1_orig.exe", "case1_virt_1fn.exe", ["sha256_transform"], 0)
write_vmp(c1_dir / "case1_mut.vmp", "case1_orig.exe", "case1_mut.exe", c1_all, 1)
write_vmp(c1_dir / "case1_virt.vmp", "case1_orig.exe", "case1_virt.exe", c1_all, 0)
write_vmp(c1_dir / "case1_ultra.vmp", "case1_orig.exe", "case1_ultra.exe", c1_all, 2)

# Case 2: mjson (1,091 LOC)
c2_dir = BASE / "case2_1kloc"
c2_core6 = ["mjson", "mjson_find", "mjson_get_string", "mjson_base64_dec", "mjson_pretty", "mjson_merge"]
c2_all20 = [
    "mjson", "mjson_find", "mjson_get_number", "mjson_get_bool", "mjson_get_string",
    "mjson_get_hex", "mjson_next", "mjson_get_base64", "mjson_base64_dec",
    "mjson_printf", "mjson_vprintf", "mjson_print_str", "mjson_print_int",
    "mjson_print_long", "mjson_print_buf", "mjson_print_dbl", "mjson_snprintf",
    "mjson_pretty", "mjson_merge", "mjson_globmatch",
]
write_vmp(c2_dir / "case2_virt_1fn.vmp", "case2_orig.exe", "case2_virt_1fn.exe", ["mjson"], 0)
write_vmp(c2_dir / "case2_mut.vmp", "case2_orig.exe", "case2_mut.exe", c2_core6, 1)
write_vmp(c2_dir / "case2_virt.vmp", "case2_orig.exe", "case2_virt.exe", c2_core6, 0)
write_vmp(c2_dir / "case2_ultra.vmp", "case2_orig.exe", "case2_ultra.exe", c2_core6, 2)
write_vmp(c2_dir / "case2_virt_all20.vmp", "case2_orig.exe", "case2_virt_all20.exe", c2_all20, 0)

# Case 3: zlib (9,346 LOC)
c3_dir = BASE / "case3_10kloc"
c3_core6 = ["adler32_z", "crc32_z", "compress2", "uncompress", "deflate", "inflate"]
c3_all16 = [
    "adler32", "adler32_z", "crc32", "crc32_z", "compress2", "uncompress",
    "deflateInit_", "deflateInit2_", "deflate", "deflateEnd",
    "inflateInit_", "inflateInit2_", "inflate", "inflateEnd",
    "inflate_fast", "inflate_table",
]
write_vmp(c3_dir / "case3_virt_1fn.vmp", "case3_orig.exe", "case3_virt_1fn.exe", ["inflate"], 0)
write_vmp(c3_dir / "case3_mut.vmp", "case3_orig.exe", "case3_mut.exe", c3_core6, 1)
write_vmp(c3_dir / "case3_virt.vmp", "case3_orig.exe", "case3_virt.exe", c3_core6, 0)
write_vmp(c3_dir / "case3_ultra.vmp", "case3_orig.exe", "case3_ultra.exe", c3_core6, 2)
write_vmp(c3_dir / "case3_virt_core16.vmp", "case3_orig.exe", "case3_virt_core16.exe", c3_all16, 0)
