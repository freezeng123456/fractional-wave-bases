"""Lower triangular Taylor truncation. See TRANSFER.md for local errors."""
from rank79 import *
import ctypes as ct
import functools,subprocess,tempfile


@functools.lru_cache(None)
def prepare():
    with tempfile.TemporaryDirectory(prefix='tay79-') as tmp:
        target=tmp+'/tay.so'
        link='-dynamiclib' if sys.platform=='darwin' else '-shared'
        subprocess.run(['cc','-std=c11','-O3','-fno-fast-math','-ffp-contract=off','-fPIC',link,
                        str(ROOT/'taylor79.c'),'-lm','-o',target],check=True)
        f=ct.CDLL(target).taylor79
    f.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*4
    f.restype=ct.c_int
    return f


def energy_gain(steps,h):
    # Input norm is the physical norm of diag(2*steps) c.
    tail=np.cumsum(steps[::-1])[::-1]
    return float(np.sqrt(np.max((h/steps)*(tail/steps)))*1.0000001)


class Plan:
    def __init__(self,steps,h,M):
        t=tic()
        check_steps(steps)
        require(steps.min()<=h<=steps.max() and 2<=M<=512,'Taylor dimensions')
        self.f=prepare()
        self.h=steps.copy()
        self.b=(self.h-h)/(self.h+h)
        require(np.max(abs(self.b))<=.60001,'ratios')
        self.h.flags.writeable=self.b.flags.writeable=False
        self.M=M
        self.gain=energy_gain(steps,h)
        # Taylor projection of residuals / (1-beta z), followed by a causal allpass cascade.
        self.bound=self.serial_bound=float(128.*2.**-53*len(steps)*(self.gain+1.))
        self.stats=dict(retained_bytes=self.b.nbytes+self.h.nbytes,total_ns=tic()-t,
                        gain=self.gain,scheme='taylor')

    def evaluate(self,c,serial=False):
        t=tic()
        c=np.asarray(c)
        n=len(self.h)
        require(c.shape==(n,) and c.dtype==np.float64 and
                np.all((c==0.)|((abs(c)>=2.**-100)&(abs(c)<=2.**100))),'forcing')
        c=np.require(c,requirements=['C','A'])
        y=np.empty((self.M,n),order='F')
        start=tic()
        require(self.f(self.M,n,self.h.ctypes.data,self.b.ctypes.data,c.ctypes.data,
                       y.ctypes.data)==0,'rounding mode')
        return NS(coef=y,bound=self.bound,stats=dict(kernel_ns=tic()-start,work_bytes=4*c.nbytes,
                  output_bytes=y.nbytes,total_ns=tic()-t))

