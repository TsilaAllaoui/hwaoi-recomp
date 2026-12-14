"""Independent checks of the virtual amiibo reader's dump parsing (runtime/ov_nfp.c)."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
from nvn2_compute_c0_test import function


class AmiiboDumpTests(unittest.TestCase):
    def test_service_layout_and_refusals(self):
        cc = Path(os.environ.get("HWAOI_TOOLS", "F:") + "/llvm-mingw/bin/clang.exe")
        if not cc.is_file():
            self.skipTest("existing native compiler unavailable")
        parse = function((ROOT / "runtime/ov_nfp.c").read_text(encoding="utf-8"), "static int amiibo_parse(")
        # NTAG215 page 0-1: UID 04 11 22 (check byte) 33 44 55 66; page 3: capability container; 0x54: amiibo ID.
        source = r'''
#include <assert.h>
#include <stdint.h>
#include <string.h>
''' + parse + r'''
int main(void) {
 uint8_t d[600] = {0x04, 0x11, 0x22, 0xbf, 0x33, 0x44, 0x55, 0x66}, tag[0x58], model[0x40];
 memcpy(d + 12, "\xf1\x10\xff\xee", 4);
 memcpy(d + 0x54, "\x01\x02\x03\x04\x05\x06\x07\x02", 8);
 static const size_t ok[] = {532, 540, 572}, bad[] = {0, 100, 531, 573};
 for (int i = 0; i < 3; i++) assert(amiibo_parse(d, ok[i], tag, model));
 for (int i = 0; i < 4; i++) assert(!amiibo_parse(d, bad[i], tag, model));
 memset(tag, 0xaa, sizeof tag); memset(model, 0xaa, sizeof model);
 assert(amiibo_parse(d, 540, tag, model));
 assert(!memcmp(tag, "\x04\x11\x22\x33\x44\x55\x66\0\0\0\x07", 11));     /* UID without check byte, length 7 */
 assert(tag[0x20] == 1 && tag[0x24] == 2);                               /* TypeA, Type2 */
 for (int i = 11; i < 0x58; i++) if (i != 0x20 && i != 0x24) assert(!tag[i]);
 assert(!memcmp(model, "\x01\x02\x03\x04\x06\x05\x07", 7));              /* model number 0x0506 little-endian */
 for (int i = 7; i < 0x40; i++) assert(!model[i]);
 d[0x5b] = 3; assert(!amiibo_parse(d, 540, tag, model)); d[0x5b] = 2;
 d[13] = 0x11; assert(!amiibo_parse(d, 540, tag, model));
 return 0;
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "amiibo.c"
            path.write_text(source)
            exe = path.with_suffix(".exe")
            subprocess.run([str(cc), "-O2", "-Wall", "-Werror", str(path), "-o", str(exe)], check=True)
            subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    unittest.main()
