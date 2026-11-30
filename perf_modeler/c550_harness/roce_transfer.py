"""Host-posted cross-node RoCE to PyTorch GPU buffers, per transfer sender/receiver CQ."""
import ctypes as C
import os
from pathlib import Path
import socket
import torch
import torch.distributed as dist


class Endpoint(C.Structure):
    _fields_=[("out",C.c_uint32),("inc",C.c_uint32),("gid",C.c_ubyte*16)]


class RoCE:
    def __init__(self, group):
        self.group=group
        self.rank,self.world=dist.get_rank(),dist.get_world_size()
        self.local=int(os.environ.get("C550_LOCAL_RANK",os.environ.get("LOCAL_RANK",0)))
        per_node=int(os.environ.get("LOCAL_WORLD_SIZE",1))
        nodes=self.world//per_node
        ring=[n*per_node+i for i in range(per_node) for n in range(nodes)]
        if os.getenv("C550_ROCE_RING"):
            ring=[int(x) for x in os.environ["C550_ROCE_RING"].split(",")]
        pos=ring.index(self.rank)
        self.next,self.prev=ring[(pos+1)%self.world],ring[(pos-1)%self.world]
        host=os.environ.get("C550_HOST",socket.gethostname())
        self.hca=os.environ.get("C550_ROCE_HCA") or (("bnxt_re_bond" if host.endswith("110") else "bnxt_roce")+str(self.local//2))
        lib=C.CDLL(str(Path("build/distributed/libc550_roce.so").resolve()))
        self.lib=lib
        lib.roce_error.restype=C.c_char_p
        lib.roce_open.restype=lib.roce_register.restype=C.c_void_p
        own=Endpoint()
        self.handle=C.c_void_p(lib.roce_open(self.hca.encode(),C.byref(own)))
        self.coordinated(self.handle.value is not None)
        peers=self.gather(bytes(own))
        out=Endpoint.from_buffer_copy(peers[self.next])
        inc=Endpoint.from_buffer_copy(peers[self.prev])
        self.coordinated(lib.roce_connect(self.handle,out,inc)==0)
        self.regions=[]
        self.transport={"peer_next":self.next,"peer_previous":self.prev,"hca":self.hca,
                        "gid_hex":bytes(own.gid).hex(),"gid_index":3,"port":1,"mtu":1024,
                        "primitive":"IBV_WR_RDMA_WRITE_WITH_IMM","completion":"local TX and remote RX CQs"}
    def gather(self,value):
        result=[None]*self.world
        dist.all_gather_object(result,value,group=self.group)
        return result
    def coordinated(self,ok):
        local=None if ok else self.lib.roce_error().decode()
        errors=self.gather(local)
        if any(errors): raise RuntimeError(f"RoCE ranks {errors}")
    def prepare(self,src,dst,primitive):
        if primitive!="roce_write": raise ValueError(primitive)
        torch.cuda.current_stream(src.device).synchronize()
        size=src.numel()*src.element_size()
        post = self.prepare_raw(src.data_ptr(),dst.data_ptr(),size)
        def write():
            torch.cuda.current_stream(src.device).synchronize()
            post()
            return dst
        return write
    def prepare_raw(self,src_addr,dst_addr,size):
        key=C.c_uint32()
        region=C.c_void_p(self.lib.roce_register(self.handle,C.c_void_p(src_addr),C.c_void_p(dst_addr),C.c_size_t(size),C.byref(key)))
        self.coordinated(region.value is not None)
        self.regions.append(region)
        addr,rkey=self.gather((dst_addr,key.value))[self.next]
        def post():
            if self.lib.roce_write(self.handle,region,C.c_uint64(addr),C.c_uint32(rkey),C.c_uint32(size)):
                raise RuntimeError(self.lib.roce_error().decode())
        return post
    def release(self):
        for region in self.regions: self.lib.roce_deregister(region)
        self.regions.clear()
    def close(self):
        self.release()
        self.lib.roce_close(self.handle)
