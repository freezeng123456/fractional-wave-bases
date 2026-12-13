"""Regression for an unnecessary refusal near alpha=0."""
from pathlib import Path
import hashlib,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'outputs'/'FracWave'))
import sites82 as s
from flint import arb
print(hashlib.sha256(Path(s.__file__).read_bytes()).hexdigest())
S=s.prepare_sites(s.parameters())
for exponent in [145,162,200,1024]:
    try:
        pair=s.frequencies(S.nodes,s.Fraction(1,1<<exponent))
    except ArithmeticError as err:
        print('alpha=2^-%d refused'%exponent,err)
        continue
    with s.precision(460):
        for i,x in enumerate(S.nodes):
            wt=x**(arb(2)**(-exponent-1))
            assert abs(wt-float(pair[i,0])-float(pair[i,1]))<=wt*(arb(2)**-96)
    print('alpha=2^-%d accepted'%exponent,len(pair),'frequencies enclosed')
