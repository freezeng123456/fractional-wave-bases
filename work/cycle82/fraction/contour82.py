"""Development implementation for a=17,b=2^29, N<=128, k<=512."""
import ctypes, subprocess, pathlib
import numpy as np
here=pathlib.Path(__file__).resolve().parent
ptr=ctypes.POINTER(ctypes.c_double)
def build():
    global cert
    subprocess.run(['cc','-O3','-ffp-contract=off','-fno-fast-math','-shared','-fPIC',str(here/'contour82.c'),'-o',str(here/'libcontour82.so')],check=True)
    cert=ctypes.CDLL(str(here/'libcontour82.so')).contour82
    cert.argtypes=[ptr,ctypes.c_int,ptr,ctypes.c_int,ctypes.c_double,ctypes.c_double,ptr]
    cert.restype=ctypes.c_double
def verify(h,p,a=17.,b=2.**29,details=False):
    if 'cert' not in globals(): build()
    h=np.require(h,dtype=np.float64,requirements=['C','A'])
    p=np.require(p,dtype=np.float64,requirements=['C','A'])
    if h.ndim!=1 or p.ndim!=1 or len(h)>128 or len(p)>512: return np.inf
    out=np.zeros(8)
    result=cert(h.ctypes.data_as(ptr),len(h),p.ctypes.data_as(ptr),len(p),a,b,out.ctypes.data_as(ptr))
    if details: return result,out
    return result
def demo():
    h=np.geomspace(.0006,.03,96)
    s=np.exp(1.+1.5*np.arange(14))
    p=np.repeat(np.sqrt((2.**29+s)/(17+s)),[3,2,5,3,15,27,20,27,18,18,16,15,9,19])
    return h,p
if __name__=='__main__':
    import time
    h,p=demo()
    print('k',len(p),'h',len(h),'p',[float(t).hex() for t in np.unique(p)[::-1]])
    val,out=verify(h,p,details=True)
    print(val,out, -0.5*np.log(out[1:4]))
    t=time.process_time()
    for _ in range(4): verify(h,p)
    print('s',(time.process_time()-t)/4)
