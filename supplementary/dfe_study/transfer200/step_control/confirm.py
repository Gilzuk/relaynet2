import study as s
from study import np,mp,pd,json
if __name__=='__main__':
 s.stage='test';s.best=json.load(open('rates.json'));s.nets=dict(np.load('weights.npz'))
 s.test=[(120,20,.65,14)]
 with mp.get_context('fork').Pool(6) as pool:rows=[r for batch in pool.imap(s.one,range(40000,41000),chunksize=4) for r in batch]
 d=pd.DataFrame(rows,columns='trial length hz A snr method rate mean_step skipped relay dest'.split())
 d.to_csv('confirmation.csv',index=False)
