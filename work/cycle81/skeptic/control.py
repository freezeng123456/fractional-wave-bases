"""Check the controls' real/imaginary pair mapping and actual certificates."""
from full import *
import controls81 as c
from types import SimpleNamespace as NS

def main():
    c.init()
    print('controls81.py',sha256(Path(c.__file__).read_bytes()).hexdigest())
    b=2**51
    B=np.array([[b,b-1],[b+1,b]],np.int64)
    h=np.array([1/32,1/64,1/128,1/32,1/64,1/128])
    for a in [16,2**27-1]:
        A=np.array([[1+a,-a],[-a,1+a]],dtype=int)
        d=NS(A=csr_matrix(A.astype(float)),B=B,h=h,l=1,upper=2*a+1)
        for name in ['cached','stream','post','pd2','pd3']:
            p=c.build(d,name)
            accepted=0
            refused=0
            mx=0.
            for x in histories(b,len(h)):
                z=p.evaluate(x)
                assert z.stats['accepted']==(0<=z.bound<=1.e-6)
                assert z.stats['ncheck']>=(2 if np.iscomplexobj(x) else 1)
                if z.stats['accepted']:
                    mx=max(mx,check(A,B,h,x,z))
                    accepted+=len(h)
                else:
                    refused+=len(h)
            assert p.close()>=0
            print(a,name,'accepted prefixes',accepted,'refused prefixes',refused,'max_exact',mx)
if __name__=='__main__':main()
