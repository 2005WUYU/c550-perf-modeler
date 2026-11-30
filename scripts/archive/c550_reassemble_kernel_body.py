"""Compare the executable body through endk, independently of padding after a kernel."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from c550_match_device_asm import bundled_library, text_symbols


def verify(library, full_report):
    decoded = json.load(gzip.open(full_report))
    compiler = decoded["compiler_command"][0]
    blob = library.read_bytes()
    _, device = bundled_library(blob)
    code = text_symbols(device)
    results = {}
    with TemporaryDirectory(dir=Path.cwd()) as directory:
        source, obj = (Path(directory)/name for name in ("body.s","body.o"))
        for symbol,row in decoded["functions"].items():
            if row["matching_bytes"]:
                continue
            # The metadata is emitted after the final return, then alignment bytes
            # are appended in .text. Keep all branch labels in the executable body.
            match = re.search(r"^\s*endk\s*$",row["assembly"],re.MULTILINE)
            if not match:
                continue
            body = row["assembly"][:match.end()]
            source.write_text(f".text\n.globl {symbol}\n.type {symbol},@function\n{symbol}:\n"
                              +body+f"\n.size {symbol}, .-{symbol}\n")
            subprocess.run([compiler,"-cc1as","-triple","mxc-metax-macahca","-target-cpu",decoded["cpu"],
                            "-filetype","obj","-o",str(obj),str(source)],check=True)
            assembled = text_symbols(obj.read_bytes())[symbol]
            actual = code[symbol]
            differences = [i for i in range(0,len(assembled),8) if assembled[i:i+8]!=actual[i:i+8]]
            results[symbol] = dict(executable_symbol_bytes=len(actual),body_bytes_through_endk=len(assembled),
                                   matching_through_endk=not differences,differing_instruction_offsets=differences,
                                   actual_body_sha256=sha256(actual[:len(assembled)]).hexdigest(),
                                   assembled_body_sha256=sha256(assembled).hexdigest())
    return dict(library_sha256=sha256(blob).hexdigest(),functions=results)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library",type=Path)
    parser.add_argument("isa",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.write_text(json.dumps(verify(args.library,args.isa),indent=2)+"\n")
