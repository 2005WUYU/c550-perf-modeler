"""Find one profiled kernel in the ELF sections of the installed mcBLAS library."""
import argparse
import gzip
from hashlib import sha256
import json
import mmap
from pathlib import Path
import struct


def sections_for(data, base):
    if data[base:base+6] != b"\x7fELF\x02\x01" or base+64 > len(data):
        return []
    shoff = struct.unpack_from("<Q", data, base+40)[0]
    entsize, count, names = struct.unpack_from("<HHH", data, base+58)
    if not count or names >= count or entsize != 64 or base+shoff+count*entsize > len(data):
        return []
    headers = [struct.unpack_from("<IIQQQQIIQQ", data, base+shoff+i*64) for i in range(count)]
    names_start = base + headers[names][4]
    names_end = names_start + headers[names][5]
    result = []
    for name, kind, _, addr, offset, size, link, _, _, entry_size in headers:
        pos = names_start + name
        end = data.find(b"\0", pos, min(names_end, pos+256))
        if end < 0:
            return []
        result.append({"name":data[pos:end].decode(errors="replace"),"kind":kind,"address":addr,"offset":base+offset,
                       "size":size,"link":link,"entry_size":entry_size})
    return result


def inspect_file(library, target):
    with library.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        found_at = []
        start = 0
        while (pos := data.find(target, start)) >= 0:
            found_at.append(pos)
            start = pos + len(target)
        outer = sections_for(data, 0)
        results = []
        for pos in found_at:
            section = next((s["name"] for s in outer if s["offset"]<=pos<s["offset"]+s["size"]),"")
            results.append({"file_offset":pos,"outer_section":section})
        start = 0
        while (base := data.find(b"\x7fELF\x02\x01", start)) >= 0 and found_at:
            start = base+6
            sections = sections_for(data,base)
            for sym in (s for s in sections if s["kind"] in (2,11) and s["entry_size"] == 24):
                strings = sections[sym["link"]]
                positions = {pos-strings["offset"] for pos in found_at if strings["offset"] <= pos < strings["offset"]+strings["size"]}
                if not positions:
                    continue
                for ptr in range(sym["offset"],sym["offset"]+sym["size"],24):
                    name, info, _, idx, value, size = struct.unpack_from("<IBBHQQ",data,ptr)
                    if name not in positions or not size or idx >= len(sections):
                        continue
                    sec = sections[idx]
                    entry = {"elf_offset":base,"section":sec["name"],"symbol_size":size,"symbol_type":info&15,
                             "object_file_offset":sec["offset"]+value-sec["address"],"machine":struct.unpack_from("<H",data,base+18)[0]}
                    results.append(entry)
        return {"path":str(library),"library_bytes":len(data),"matches":results,
                "offload_sections":[s for s in outer if any(k in s["name"] for k in ("fat","offload","maca","mcgpu"))]}


def kernel_notes(data, section, symbol):
    from pip._vendor import msgpack
    end = section["offset"] + section["size"]
    pos = section["offset"]
    result = []
    while pos + 12 <= end:
        namesz, descsz, kind = struct.unpack_from("<III", data, pos)
        desc = pos + 12 + (namesz + 3) // 4 * 4
        pos = desc + (descsz + 3) // 4 * 4
        if data.find(symbol, desc, desc + descsz) < 0:
            continue
        try:
            document = msgpack.unpackb(data[desc:desc+descsz], raw=False, strict_map_key=False)
        except (ValueError, UnicodeError):
            continue
        for ns, items in document.items():
            if not isinstance(items, list):
                continue
            for item in items:
                if isinstance(item, dict) and any(v == symbol.decode() or v == symbol.decode()+".kd"
                                                  for v in item.values() if isinstance(v, str)):
                    result.append({"note_type": kind, "namespace": ns, "metadata": item})
    return result


def extract(library, symbol, path):
    index = inspect_file(library, symbol)
    records = {r["object_file_offset"]: r for r in index["matches"] if "object_file_offset" in r}
    # Definitions can occur in both .dynsym and .symtab.
    objects = []
    with library.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        notes = []
        for base in sorted({r["elf_offset"] for r in records.values()}):
            for sec in sections_for(data, base):
                if sec["kind"] == 7:
                    notes.extend(kernel_notes(data, sec, symbol))
        for offset, record in records.items():
            body = data[offset:offset+record["symbol_size"]]
            objects.append({**record, "sha256": sha256(body).hexdigest(), "hex": body.hex()})
    with gzip.open(path, "wt") as output:
        json.dump({"symbol":symbol.decode(),"library":str(library),"library_bytes":index["library_bytes"],
                   "objects":objects,"notes":notes},output,separators=(",",":"))
    print(path, [r["symbol_size"] for r in objects], len(notes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("symbol")
    parser.add_argument("library", type=Path)
    parser.add_argument("--extract", type=Path)
    args = parser.parse_args()
    if args.extract:
        extract(args.library, args.symbol.encode(), args.extract)
    else:
        print(json.dumps(inspect_file(args.library, args.symbol.encode())))
