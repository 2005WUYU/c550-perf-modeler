"""Compare reassembled per-kernel instructions with the actual executable's device image."""
import hashlib,json,struct,subprocess,re,sys
from pathlib import Path
from tempfile import TemporaryDirectory

SHT_SYMTAB=2
def digest(b):return hashlib.sha256(b).hexdigest()

def symbols(blob):
    assert blob[:6]==b'\x7fELF\x02\x01'
    shoff=struct.unpack_from('<Q',blob,40)[0]
    stride,count,_=struct.unpack_from('<HHH',blob,58)
    sh=[struct.unpack_from('<IIQQQQIIQQ',blob,shoff+i*stride) for i in range(count)]
    found={}
    for typ in sh:
        if typ[1]!=SHT_SYMTAB:continue
        strings=sh[typ[6]]
        for idx in range(0,typ[5],typ[9]):
            name,info,_,sec,addr,size=struct.unpack_from('<IBBHQQ',blob,typ[4]+idx)
            if not size or sec>=len(sh):continue
            s0=strings[4]+name; name=blob[s0:blob.index(0,s0)].decode()
            if name.endswith('.kd'):continue  # kernel descriptor includes linker relocations, outside instruction stream
            if not any(op in name for op in ('residency','register_chains','bare_mma','atomic_bins','private_frame')):
                continue
            s=sh[sec]; off=s[4]+addr-s[3]
            found[name]=blob[off:off+size]
    return found

def compile_and_check(root, work):
    stem = "c550_gap_probes"
    source = str(root/"c550_supplement_probes"/(stem+".cu"))
    src = work/(stem+".s")
    exe = root/"build"/stem
    recipe = Path(__file__).with_name("mxcc-3.7-assembly.json")
    args = [s.format(source=source, assembly=str(src)) for s in json.loads(recipe.read_text())]
    (work/"asm-command.json").write_text(json.dumps(args,indent=2))
    subprocess.run(args,check=True)
    with TemporaryDirectory() as folder:
        fat = Path(folder)/"fat"
        obj = Path(folder)/"assembly.o"
        subprocess.run(["objcopy","--dump-section",".mc_fatbin="+str(fat),str(exe)],check=True)
        blob=fat.read_bytes()
        pos=len(b"__CLANG_OFFLOAD_BUNDLE__")
        n,=struct.unpack_from("<Q",blob,pos)
        pos+=8
        for _ in range(n):
            off,size,nlen=struct.unpack_from("<QQQ",blob,pos)
            pos+=24
            target=blob[pos:pos+nlen].decode();pos+=nlen
            if target.startswith("maca-") and blob[off:off+4]==b"\x7fELF":
                device=blob[off:off+size]
                break
        subprocess.run([args[0],"-cc1as","-triple","mxc-metax-macahca","-target-cpu","xcore1000",
                        "-filetype","obj","-o",str(obj),str(src)],check=True)
        executed=symbols(device)
        built=symbols(obj.read_bytes())
        rows={}
        for name in executed:
            if not any(k in name for k in ("bare_mma","private_frame","register_chains","atomic_bins","residency")):
                continue
            rows[name]={"matching_bytes":executed[name]==built.get(name),
                        "executable_bytes":len(executed[name]),
                        "sha256":digest(executed[name])}
        (work/"binary-isa.json").write_text(json.dumps({"target":target,"symbols":rows},indent=2))
        print("assembly symbols matching executable:",sum(r["matching_bytes"] for r in rows.values()),"/",len(rows))

if __name__ == "__main__":
    compile_and_check(Path("."),Path(sys.argv[1]))
