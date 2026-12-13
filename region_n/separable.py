"""Exact E1 single-coordinate features, compatible with archived angle casting."""
import numpy as np


def coefficients(theta):
    """Collapse ordered Rx, Ry, Rz layers and return rows (a,b,c) of U† Z U."""
    result=[]
    for qubit in range(8):
        u=np.eye(2,dtype=complex)
        for x,y,z in theta[:,qubit].astype(float):
            hx,hy,hz=x/2,y/2,z/2
            rx=np.array([[np.cos(hx),-1j*np.sin(hx)],[-1j*np.sin(hx),np.cos(hx)]])
            ry=np.array([[np.cos(hy),-np.sin(hy)],[np.sin(hy),np.cos(hy)]])
            rz=np.diag(np.exp(np.array([-1j,1j])*hz))
            u=rz@ry@rx@u
        obs=u.conj().T@np.diag([1.,-1.])@u
        result.append([obs[0,1].real,-obs[0,1].imag,obs[0,0].real])
    return np.array(result)


def individual_z(x,abc):
    angle=(.25*x).astype(np.float32).astype(float)
    a,b,c=abc.T
    return np.sin(angle)*(a*np.cos(angle/2)+b*np.sin(angle/2))+c*np.cos(angle)


def observables(x,abc,left,right):
    z=individual_z(x,abc)
    return np.column_stack((z.mean(1),z,z[:,left]*z[:,right]))
