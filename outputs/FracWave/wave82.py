"""Fractional powers of real SPD stiffness, nonuniform midpoint, two load columns."""
from sites82 import *
from block81 import synthesis,combine,lift,map_history,march79
from transfer82 import certify
import basis82,temporal82,contour82
from pair82 import pair
sys.path.insert(0,str(LAB/'bank'))
import bank82
import tempfile,ctypes,subprocess
from functools import lru_cache
from dataclasses import dataclass

@lru_cache(None)
def prepare():
    link='-dynamiclib' if sys.platform=='darwin' else '-shared'
    with tempfile.TemporaryDirectory(prefix='contour82-') as tmp:
        target=str(Path(tmp)/'libcontour82.so')
        subprocess.run(['cc','-std=c11','-O3','-ffp-contract=off','-fno-fast-math',
                        '-fPIC',link,str(LAB/'fraction'/'contour82.c'),'-lm','-o',target],check=True)
        f=ctypes.CDLL(target).contour82
        ptr=ctypes.POINTER(ctypes.c_double)
        f.argtypes=[ptr,ctypes.c_int,ptr,ctypes.c_int,ctypes.c_double,ctypes.c_double,ptr]
        f.restype=ctypes.c_double
        contour82.cert=f
    bank82.prepare()
    basis82.prepare()
    temporal82.prepare()


@dataclass(frozen=True)
class Plan:
    h:np.ndarray
    chart:tuple
    nodes:tuple
    table:np.ndarray
    width:int
    bound:float
    stats:dict

    def evaluate(self,alpha,C):
        require(0.<self.bound<=1.e-6,'uncertified plan')
        t=clock()
        c,scale=map_history(self.chart,C,len(self.h))
        a=clock()
        omega=frequencies(self.nodes,alpha)
        b=clock()
        r=temporal82.solve(self.h,omega,c)
        d=clock()
        def assemble(x):
            return combine([synthesis(self.table,pair.reshape(self.table.shape[1],-1),self.width)
                   for pair in np.split(x,len(x)//2)],scale)
        u,v=assemble(r.u),assemble(r.v)
        require(np.isfinite(u).all() and np.isfinite(v).all(),'field range')
        stats=dict(total_ns=clock()-t,chart_ns=a-t,frequency_ns=b-a,temporal_ns=d-b,
                   assembly_ns=clock()-d,temporal=r.stats,output_bytes=u.nbytes+v.nbytes)
        return NS(u=u,v=v,bound=self.bound,stats=stats)


def fit(A,B,h,upper,p=None,*,inspect=False,extra=True,bits=4):
    start=clock()
    prepare()
    require(type(h) is np.ndarray and h.ndim==1 and h.dtype==np.float64 and
            1<=len(h)<=128 and np.all((h>=2.**-14)&(h<=2.**-3)),'halfsteps')
    h=h.copy()
    if p is None:p=parameters()
    require(type(p) is np.ndarray and p.ndim==1 and 1<=len(p)<=512 and
            p.dtype==np.float64 and np.all((p>1.)&(p<=8192.)),'pole parameters')
    p=p.copy()
    A=march79._stiffness(A)
    require(type(B) is np.ndarray and B.shape==(A.shape[0],2) and
            type(upper) is int and 17<=upper<=2**28 and
            np.max(abs(A)@np.ones(len(B)))<=upper,'spatial contract')
    source=lift(A,B)
    ta=clock()
    err=contour82.verify(h,p,A0,B0)
    require(0.<err<1.e-6,('ideal interpolation bound',err))
    tb=clock()
    sites=bank82.prepare_sites(p)
    tc=clock()
    orbits,spatial=pair(A,source[0],p)
    fields=[make_table(orbit,sites) for orbit in orbits]
    del orbits
    td=clock()
    proof=certify(A,h,source,sites.nodes,fields,upper,err,extra=extra,bits=bits)
    if not inspect:require(0.<proof.bound<=1.e-6,('no certificate',proof.stats['trials'][-1]))
    table=np.asfortranarray(np.column_stack([y.F for y in fields]))
    table.flags.writeable=h.flags.writeable=False
    stats=dict(chart_ns=ta-start,contour_ns=tb-ta,sites_ns=tc-tb,
               spatial_ns=td-tc,sites=sites.stats,spatial=spatial,proof=proof.stats,
               transforms=[y.stats for y in fields],retained_bytes=table.nbytes+h.nbytes,
               total_ns=clock()-start)
    return Plan(h,source[1],sites.nodes,table,proof.width,proof.bound,stats)

