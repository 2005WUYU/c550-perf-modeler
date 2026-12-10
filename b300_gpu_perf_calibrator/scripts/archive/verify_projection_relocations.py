"""Rebuild C550 text relocations against linked addresses and verify complete executed function bytes."""
import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import struct
import tarfile

from c550_match_device_asm import bundled_library


def elf(blob):
    start, = struct.unpack_from("<Q",blob,40)
    size,count,strings_index = struct.unpack_from("<HHH",blob,58)
    sections = [struct.unpack_from("<IIQQQQIIQQ",blob,start+i*size) for i in range(count)]
    def section(i):
        h = sections[i]
        return blob[h[4]:h[4]+h[5]]
    def name(strings, pos):
        return strings[pos:strings.index(0,pos)].decode()
    names = section(strings_index)
    sections_by_name = {name(names,h[0]):i for i,h in enumerate(sections)}
    symtabs = {}
    for index,h in enumerate(sections):
        if h[1] != 2:
            continue
        syms = []
        strings = section(h[6])
        for pos in range(0,len(section(index)),h[9]):
            nm,_,_,sh,addr,length = struct.unpack_from("<IBBHQQ",section(index),pos)
            syms.append((name(strings,nm),sh,addr,length))
        symtabs[index] = syms
    symbols = {s[0]:s for syms in symtabs.values() for s in syms if s[0]}
    return sections,sections_by_name,section,symtabs,symbols


def verify(library, obj, isa):
    linked = elf(bundled_library(library)[1]); reloc = elf(obj)
    linked_secs,_,linked_bytes,_,linked_symbols = linked
    src_secs,_,src_bytes,symtabs,src_symbols = reloc
    machine = {}
    references = []
    for name, entry in isa["functions"].items():
        _,ls,la,size = linked_symbols[name]; _,rs,ra,old_size = src_symbols[name]
        original = linked_bytes(ls)[la-linked_secs[ls][3]:la-linked_secs[ls][3]+size]
        fresh = src_bytes(rs)[ra:ra+old_size]
        if sha256(original).hexdigest() != entry["executable_sha256"]:
            raise ValueError(f"Function hash differs from executed program for {name}")
        # A separate compiler invocation can reorder instructions. Its relocation
        # sites cannot certify the previous assembly listing for this function.
        if sha256(fresh).hexdigest() != entry["reassembled_sha256"]:
            continue
        machine[name] = (original,bytearray(fresh))
        for h in src_secs:
            if h[1]!=4 or h[7]!=rs:
                continue
            for pos in range(h[4],h[4]+h[5],h[9]):
                offset,info,addend = struct.unpack_from("<QQq",obj,pos)
                if not ra <= offset < ra + old_size:
                    continue
                target,_,_,_ = symtabs[h[6]][info>>32]
                if target not in linked_symbols:
                    continue
                idx=offset-ra
                delta=linked_symbols[target][2]+addend-(la+idx)
                references.append((info & 0xffffffff,name,target,idx,delta))
    interpretations = defaultdict(lambda: {"lo","hi"})
    for kind,name,target,offset,delta in references:
        original = machine[name][0]
        actual, = struct.unpack_from("<I",original,offset)
        options = {"lo":delta & 0xffffffff,"hi":(delta >> 32) & 0xffffffff}
        interpretations[kind] &= {n for n,v in options.items() if v==actual}
    counts = defaultdict(int)
    for kind,name,target,offset,delta in references:
        known = interpretations[kind]
        if not known:
            continue
        shift = 0 if "lo" in known else 32
        struct.pack_into("<I",machine[name][1],offset,(delta >> shift) & 0xffffffff)
        counts[name]+=1
    return {"library_sha256":sha256(library).hexdigest(),"object_sha256":sha256(obj).hexdigest(),
            "alternate_rebuilds_without_original_assembly_hash":sorted(set(isa["functions"])-set(machine)),
            "method":"For each ELF relocation type, resolve a consistent low/high 32-bit half of S+A-P across all references. Compare every byte, including each resolved word.",
            "relocation_types":{k:sorted(v) for k,v in interpretations.items()},
            "relocation_symbols":sorted({x[2] for x in references}),
            "functions":{n:{"matches_after_linking":a==b,"function_bytes":len(a),"resolved_locations":counts[n],
                            "linked_function_sha256":sha256(a).hexdigest(),"computed_function_sha256":sha256(b).hexdigest()}
                         for n,(a,b) in machine.items()}}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("compiler","object","isa","out"):p.add_argument(k,type=Path)
    a=p.parse_args()
    with tarfile.open(a.compiler) as t:lib=t.extractfile("native-panel.so").read()
    with gzip.open(a.isa) as f:isa=json.load(f)
    obj=a.object.read_bytes()
    if obj.startswith(b"\x1f\x8b"):obj=gzip.decompress(obj)
    result=verify(lib,obj,isa)
    a.out.write_text(json.dumps(result,indent=2)+'\n')
    print(sum(f["matches_after_linking"] for f in result["functions"].values()),len(result["functions"]),result["relocation_types"])
