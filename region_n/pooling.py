"""Row-major nested P2 region features on mask-aligned 32×32 sensor patches."""
import numpy as np

def cells(values,rows,cols):
    return values.reshape(-1,rows,32//rows,cols,32//cols).transpose(0,1,3,2,4).reshape(-1,rows*cols,1024//(rows*cols))

def edges(rows,cols):
    return [(i*cols+j,i*cols+j+1) for i in range(rows) for j in range(cols-1)]+[(i*cols+j,(i+1)*cols+j) for i in range(rows-1) for j in range(cols)]

def proxies(sensors,valid,eps=1e-6):
    vv,vh,green,nir=(sensors[:,i] for i in (0,1,3,5))
    radar=valid[:,0]&valid[:,1]&np.isfinite(vv)&np.isfinite(vh)
    optical=valid[:,3]&valid[:,5]&np.isfinite(green)&np.isfinite(nir)
    with np.errstate(invalid='ignore',divide='ignore',over='ignore'):
        denom=green+nir
        ndwi=(green-nir)/np.where(np.abs(denom)<eps,eps,denom)
        sar=np.log(np.abs(vv)+eps)-np.log(np.abs(vh)+eps)
    return np.stack([np.where(optical,ndwi,np.nan),np.where(radar,sar,np.nan)],axis=1)

def extract(proxy,rows,cols):
    counts=[];means=[];variances=[]
    for x in proxy.transpose(1,0,2,3):
        z=cells(x,rows,cols);valid=~np.isnan(z);n=valid.sum(2)
        values=np.where(valid,z,0)
        sums=values.sum(2,dtype=np.float64)
        mean=np.divide(sums,n,where=n>0,out=np.full_like(sums,np.nan))
        squares=np.einsum('ijk,ijk->ij',values,values,dtype=np.float64)
        var=np.divide(squares,n,where=n>0,out=np.full_like(squares,np.nan))-mean**2
        counts.append(n.astype(np.uint8));means.append(mean);variances.append(np.maximum(var,0))
    return np.stack(counts,axis=1),np.stack(means,axis=1),np.stack(variances,axis=1)

def combine(means):
    return (means[:,0]+.25*means[:,1]).astype(np.float32)

def eligibility(counts,means):
    threshold=512//counts.shape[2]
    return (counts>=threshold).all(axis=(1,2))&np.isfinite(combine(means)).all(1)
