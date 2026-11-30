"""Locate the first runtime call affecting an occupied C550. Uses the host MACA SDK."""
import ctypes as C
import os
r=C.CDLL("/opt/maca/lib/libmcruntime.so")
def call(name,*args):
    print("enter",name,flush=True)
    rc=getattr(r,name)(*args)
    print("exit",name,rc,flush=True)
    if rc: raise RuntimeError((name,rc))
n=C.c_int()
call("mcGetDeviceCount",C.byref(n))
call("mcSetDevice",0)
p=C.c_void_p()
call("mcMalloc",C.byref(p),C.c_size_t(65536))
call("mcMemset",p,7,C.c_size_t(65536))
call("mcDeviceSynchronize")
b=(C.c_ubyte*65536)()
call("mcMemcpy",b,p,C.c_size_t(65536),2)
print("checksum",sum(b),"expected",7*65536,flush=True)
call("mcFree",p)
