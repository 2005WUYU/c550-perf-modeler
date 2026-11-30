"""Move round artifacts or execute a command over the already authenticated local fleet session."""
import argparse
import base64
import hashlib
import io
from pathlib import Path
import re
import shlex
import tempfile
import sys
import tarfile


def download(host, source, destination):
    path = shlex.quote(source)
    length = int(host.command("stat -c %s " + path))
    # The shared bastion transports terminal text. Numbered, short base64 lines
    # survive PTY line wrapping; large reads amortize the two SSH hops per request.
    destination = Path(destination)
    digest = hashlib.sha256()
    block_bytes = 384 * 1024
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=destination.name + ".", delete=False) as out:
        part = Path(out.name)
        try:
            for offset in range(0, length, block_bytes):
                count = min(block_bytes, length - offset)
                program = (
                    f"import base64; f=open({source!r},'rb'); f.seek({offset}); data=f.read({count}); "
                    "print('\\n'.join('Q%05d='%i+base64.b64encode(data[i*45:i*45+45]).decode()+'=Z' "
                    "for i in range((len(data)+44)//45)))"
                )
                reply = host.command("python3 -c " + shlex.quote(program), timeout=120)
                lines = re.findall(r"Q(\d{5})=([A-Za-z0-9+/=]{4,60})=Z",reply)
                block = b"".join(base64.b64decode(line) for _,line in sorted(dict(lines).items()))
                if len(block) != count:
                    raise OSError(f"Fewer bytes than requested at offset {offset} in {source}")
                out.write(block)
                digest.update(block)
            expected = re.search(r"\b[0-9a-f]{64}\b",host.command("sha256sum " + path))[0]
            if digest.hexdigest() != expected:
                raise ValueError(f"Incomplete transfer from {source}")
            out.flush()
            part.replace(destination)
        finally:
            part.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fleet", type=Path, default=Path.home() / "Documents/ChatGPT/国产卡定时启动脚本")
    parser.add_argument("node", help="C550 node suffix")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("cmd").add_argument("command")
    put = commands.add_parser("put")
    put.add_argument("directory")
    put.add_argument("files", nargs="+")
    get = commands.add_parser("get")
    get.add_argument("source")
    get.add_argument("destination")
    run = commands.add_parser("run")
    run.add_argument("directory")
    run.add_argument("gpu")
    run.add_argument("container")
    run.add_argument("argv", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    sys.path.insert(0, str(args.fleet))
    from kernel_evolve.execution import Executor
    lab = Executor()
    try:
        node = next(n for n in lab.nodes if "550" in n and n.endswith("-" + args.node))
        host = lab._target(lab.node(node))
        if args.action == "cmd":
            print(host.command(args.command, timeout=120))
        elif args.action == "get":
            download(host, args.source, args.destination)
        elif args.action == "put":
            buffer = io.BytesIO()
            with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
                for local in args.files:
                    archive.add(local, arcname=local, recursive=False)
            host.upload(buffer.getvalue(), args.directory)
        else:
            directory = args.directory
            env = {"TMPDIR": directory + "/tmp", "XDG_CACHE_HOME": directory + "/cache",
                   "TRITON_HOME": directory + "/cache", "TRITON_CACHE_DIR": directory + "/cache/triton",
                   "TORCHINDUCTOR_CACHE_DIR": directory + "/cache/inductor",
                   "TORCH_EXTENSIONS_DIR": directory + "/cache/extensions", "PYTHONPATH": directory,
                   "PYTHONDONTWRITEBYTECODE": "1", "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
                   "CUDA_VISIBLE_DEVICES": args.gpu, "MACA_VISIBLE_DEVICES": args.gpu, "OMP_NUM_THREADS": "1"}
            call = ["docker", "exec", "-w", directory]
            for k, v in env.items():
                call.extend(["-e", k + "=" + v])
            print(host.command(shlex.join(call + [args.container] + args.argv), timeout=900))
    finally:
        lab.close()


if __name__ == "__main__":
    main()
