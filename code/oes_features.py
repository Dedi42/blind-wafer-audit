"""Per-wafer OES features from the public BOSCH Day_*.nc files (inside a zip). Each file is extracted, summarised, deleted.
Features: 64 wavelength bands, mean and SD over the middle 80% of the run. usage: <zip> <tmp dir> <out csv>"""
import sys,os,zipfile,numpy as np,pandas as pd,h5py
zf,tmp,out=sys.argv[1:4]; z=zipfile.ZipFile(zf); rows={}
for i in z.infolist():
    b=i.filename.split('/')[-1]
    if not (b.startswith('Day_') and b.endswith('.nc')): continue
    i.filename=b; z.extract(i,tmp); p=os.path.join(tmp,b); day='-'.join(b[4:-3].split('_'))
    with h5py.File(p,'r') as F:
        for k in F:
            a=np.asarray(F[k]['data'][:],np.float32); a=a[len(a)//10:-len(a)//10]
            bands=np.array_split(np.arange(a.shape[1]),64); m=np.stack([a[:,c].mean(1) for c in bands],1)
            rows[day+'_'+k.split('_')[1]]=np.r_[m.mean(0),m.std(0)]
    os.remove(p); print(b,len(rows),flush=True)
pd.DataFrame(rows).T.to_csv(out)
