from generate import *
b=1569
g=np.random.default_rng([9261,b]);u=g.integers(2,size=A);bits=encode(u)
pil=qpsk(g.integers(2,size=384)).reshape(2,96)
mask=nr.nrPRBS(12345,G).astype(int)
y=link(grid(bits,pil,mask),120,28e9,5,[6789,b],True)
rec=nr.nrRateRecoverLDPC(metric(y,pil,5,mask,False),A,R,0,'QPSK',1)
ref=scope['nrLDPCDecode'](rec,2,7,Algorithm='Normalized min-sum')[0][:1048,0].astype(int)
decoded,crc=nr.nrCRCDecode(ref,'16')
assert (decoded.ravel()!=u).sum()==252 and crc==0
assert np.array_equal(nr.nrCRCEncode(decoded.ravel(),'16').ravel(),ref)
print('Confirmed trial 1569, iteration 7: CRC passes with 252 errors')
assert bg[13,1]==113
assert not scope['_mul_sh'](np.ones(112),112-113).any()
assert scope['_mul_sh'](np.ones(112),(112-113)%112).all()
print('Confirmed the inverse rotation correction')
