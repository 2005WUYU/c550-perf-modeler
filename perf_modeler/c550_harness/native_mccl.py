"""MCCL C API on the PyTorch tensor's current stream (MACA include/mccl.h)."""
import ctypes as C
import torch
import torch.distributed as dist


class UniqueId(C.Structure):
    _fields_ = [("internal", C.c_ubyte * 128)]


class NativeMCCL:
    def __init__(self, group):
        self.lib = C.CDLL("libmccl.so")
        self.lib.mcclGetErrorString.restype = C.c_char_p
        self.rank, self.world = dist.get_rank(), dist.get_world_size()
        self.comm = C.c_void_p()
        uid = UniqueId()
        if self.rank == 0:
            self.call("mcclGetUniqueId", C.byref(uid))
        msg = [bytes(uid)]
        dist.broadcast_object_list(msg, src=0, group=group)
        self.call("mcclCommInitRank", C.byref(self.comm), self.world, UniqueId.from_buffer_copy(msg[0]), self.rank)
        self.dtype = {torch.uint8:1,torch.int32:2,torch.float16:6,torch.float32:7,torch.bfloat16:9}

    def call(self, name, *args):
        result = getattr(self.lib, name)(*args)
        if result:
            detail = self.lib.mcclGetErrorString(result).decode()
            raise RuntimeError(f"{name}: {detail} ({result})")

    def exchange(self, src, out, primitive):
        ptr = C.c_void_p
        send, recv = ptr(src.data_ptr()), ptr(out.data_ptr())
        tail = (self.comm, ptr(torch.cuda.current_stream(src.device).cuda_stream))
        dtype = self.dtype[src.dtype]
        if primitive == "allreduce":
            self.call("mcclAllReduce",send,recv,C.c_size_t(src.numel()),dtype,0,*tail)
        elif primitive == "reducescatter":
            self.call("mcclReduceScatter",send,recv,C.c_size_t(out.numel()),dtype,0,*tail)
        elif primitive == "alltoall":
            if src.numel() % self.world:
                raise ValueError("all-to-all tensor length must divide the world size")
            self.call("mcclAllToAll",send,recv,C.c_size_t(src.numel()//self.world),dtype,*tail)
        elif primitive in ("p2p_bidir","roce_write"):
            self.call("mcclGroupStart")
            self.call("mcclSend",send,C.c_size_t(src.numel()),dtype,(self.rank+1)%self.world,*tail)
            self.call("mcclRecv",recv,C.c_size_t(out.numel()),dtype,(self.rank-1)%self.world,*tail)
            self.call("mcclGroupEnd")
        else:
            raise ValueError(primitive)
        return out

    def prepare(self, src, dst, primitive):
        return lambda: self.exchange(src,dst,primitive)

    def release(self):
        pass

    def close(self):
        self.call("mcclCommDestroy",self.comm)
