"""Exact E1 feature families and directly optimized sphere coordinates."""
import numpy as np
from scipy.special import expit
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"exp-012b.KjAdip"))
import run012b as r
import analytic_e1 as archived
p,e=r.p,r.e
L,R=p.L,p.R


def basis(x):
    u=(np.float32(.25)*x).astype(np.float32).astype(float)
    return np.stack((np.sin(u)*np.cos(u/2),np.sin(u)*np.sin(u/2),np.cos(u)),axis=-1)


def expanded(phi,space):
    raw=phi.reshape(len(phi),24)
    if space==1:return raw
    cross=(phi[:,L,:,None]*phi[:,R,None,:]).reshape(len(phi),90)
    return np.column_stack((raw,cross))


def to_angles(coeff):
    a,b,c=coeff.T
    radius=np.hypot(a,b)
    return np.stack((np.arctan2(radius,c),np.where(radius==0,0,np.arctan2(b,a))),axis=1)


def axes(theta):
    a,b=theta.T
    return np.stack((np.sin(a)*np.cos(b),np.sin(a)*np.sin(b),np.cos(a)),axis=1)


def obs(phi,coeff):
    z=np.einsum("nik,ik->ni",phi,coeff)
    return np.column_stack((z.mean(1),z,z[:,L]*z[:,R]))


def expand_head(coeff,head,space):
    weights=head.coef_[0]
    a=(weights[:8,None]*coeff).ravel()
    if space==1:return a
    b=(weights[8:,None,None]*coeff[L,:,None]*coeff[R,None,:]).ravel()
    return np.r_[a,b]


def objective(phi,y,theta,gradient=False):
    coeff=axes(theta)
    logit=.25*np.einsum("nik,ik->n",phi,coeff)
    loss=np.mean(np.logaddexp(0.,logit)-y*logit)
    if not gradient:return float(loss)
    a,b=theta.T
    da=np.stack((np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),-np.sin(a)),axis=1)
    db=np.stack((-np.sin(a)*np.sin(b),np.sin(a)*np.cos(b),np.zeros(8)),axis=1)
    raw=.25*np.einsum("n,nik->ik",(expit(logit)-y)/len(y),phi)
    return float(loss),np.column_stack(((raw*da).sum(1),(raw*db).sum(1)))


def step_adam(phi,y,theta,m,v,t):
    loss,g=objective(phi,y,theta,True)
    m=.9*m+.1*g;v=.999*v+.001*g*g
    theta=theta-.01*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
    return theta,m,v,loss,g
