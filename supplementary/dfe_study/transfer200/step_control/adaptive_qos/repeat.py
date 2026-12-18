import run as r
if __name__=='__main__':
 r.names=[m for m in r.names if m[0] in ['Fixed','NN-Safe','NN-Balanced','Margin-Safe','Margin-Balanced','Skip-Safe','Skip-Balanced']]
 with r.mp.get_context('fork').Pool(6) as pool:
  rows=[v for batch in pool.imap(r.one,range(52000,54000),chunksize=4) for v in batch]
 r.pd.DataFrame(rows,columns='trial tag hz A snr method skipped gates alert zero relay dest post'.split()).to_csv('repeat.csv',index=False)
