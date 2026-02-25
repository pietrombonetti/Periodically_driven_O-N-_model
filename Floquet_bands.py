import numpy as np
import cmath
import matplotlib.pyplot as plt
import scipy as sp
import time

def pvalue_tmp(array):
    array = np.asarray(array)
    result = np.zeros_like(array, dtype=complex)
    non_zero_mask = array != 0
    result[non_zero_mask] = 1.0 / array[non_zero_mask]
    return result

np.my_sqrt = np.vectorize(cmath.sqrt)

np.pvalue = pvalue_tmp

def mysort(arr,tol=1e-8):
    *prefix, n = arr.shape
    re = arr.real.reshape(-1, n)
    im = arr.imag.reshape(-1, n)
    re = np.round(re/tol)
    im = np.round(im/tol)
    
    # Sort by real (descending) then imag (ascending)
    idx = np.lexsort((im, re))
    
    # Gather sorted arrays
    sorted_arr = np.take_along_axis(arr.reshape(-1, n), idx, axis=-1)
    
    # Restore original leading dims
    sorted_arr = sorted_arr.reshape(*prefix, n)
    return idx

def r1c(Omega,gamma,r0):
    return np.sqrt((gamma*Omega/2)**2 + (r0-Omega**2/4)**2)

def LR_eigs(M,infos=True):
    *prefix, n, _ = M.shape
    A = M.reshape(-1,n,n)
    
    lR, vR = np.linalg.eig(A)
    lL, vL = np.linalg.eig(np.swapaxes(A,axis1=-1,axis2=-2))
    agsR=mysort(lR)
    agsL=mysort(lL)

    lR = np.take_along_axis(lR,agsR,axis=-1)
    lL = np.take_along_axis(lL,agsL,axis=-1)

    vR = np.take_along_axis(vR,agsR[:,None,:],axis=-1)
    vL = np.take_along_axis(vL,agsL[:,None,:],axis=-1)

    ORTH = np.swapaxes(vR,axis1=-1,axis2=-2)@vL
    i = np.arange(ORTH.shape[-1])
    norms = np.my_sqrt(ORTH[:,i,i])
    vR /= norms[:,None,:]
    vL /= norms[:,None,:]
    ORTH = np.swapaxes(vR,axis1=-1,axis2=-2)@vL

    info = dict()

    if (infos):
        info['right eigenvalues check'] = np.max( abs( A@vR - lR[:,None,:]*vR ))
        info['left eigenvalues check']  = np.max( abs( np.swapaxes(A,axis1=-1,axis2=-2)@vL - lL[:,None,:]*vL ))
        info['same eigenvalues check']  = np.max(abs(lR-lL)) 
        info['bi-orthogonality check']  = np.max(abs(ORTH - np.identity(ORTH.shape[-1])[None,:,:]))
        A_rec = vR@(lR[:,None,:]*vL).swapaxes(-1,-2)
        info['reconstructed matrix check'] = np.max(abs(A-A_rec))

    lR = lR.reshape(*prefix,n)
    vR = vR.reshape(*prefix,n,n)
    vL = vL.reshape(*prefix,n,n)

    return lR, vR, vL, info


class Floquet_Bands:

    def __init__(self,Nmax,pars,Nq=None,PDB=False,q_log=False):
        self.Nmax = Nmax #largest Harmonics we keep into account (-1 for period preserving solutions)
        self.ns = np.arange(-self.Nmax,self.Nmax+1) #array with {-(N-1),-(N-2),...,-1,0,1,...,N-2,N-1}
        if (PDB):
            self.ns = np.insert(self.ns,0,-self.Nmax-1)
        self.pars = pars
    
        Lambda_IR, Lambda_UV = self.pars['L_IR'], self.pars['L_UV']
    
        if (Nq is None):
            self.Nq = 10*int(1/Lambda_IR)
        else:
            self.Nq = Nq

        if (not(q_log)):
            self.qlin = np.linspace(Lambda_IR, Lambda_UV, self.Nq)
            self.q_weights = np.ones_like(self.qlin)
            self.q_weights[0] = 0.5  # Endpoint weight
            self.q_weights[-1] = 0.5  # Endpoint weight
            dq = self.qlin[1] - self.qlin[0]  # Assuming uniform grid
            self.q_weights *= dq
        
        else:
            self.qlin = np.logspace(np.log10(Lambda_IR), np.log10(Lambda_UV), self.Nq)
            dy = np.log(self.qlin[1])-np.log(self.qlin[0])
            self.q_weights = self.qlin * dy
            self.q_weights[0] *= 0.5
            self.q_weights[-1] *= 0.5
    
    #construct Gf kernel
    def Gf_kernel(self,R,PBC=False):
        gam = self.pars['gamma']
        Om  = self.pars['Omega']
        sh  = len(self.ns)

        #initialize Kernel
        KK = np.zeros((len(self.qlin),2*sh,2*sh),dtype=np.complex128)
        #convert type of R
        Rn = np.asarray(R,dtype=np.complex128)

        #construct Kq subblock
        Kq = np.zeros_like(KK[:,:sh,:sh])
        #off-diagonal (q-independent) part of Kq
        dKq = np.zeros_like(KK[0,:sh,:sh])

        #create diagonal of Kq
        Kq_d = self.qlin[:,None]**2 + Rn[0] - gam**2/4

        #fill diagonal
        i = np.arange(sh)
        Kq[:,i,i] = Kq_d

        #create off-diagonal terms
        if ( not( PBC ) ):
            for n in range(1,min(len(Rn),sh)):
                i = np.arange(sh-n) 
                dKq += np.diag(Rn[n]*np.ones(sh-n),-n)
                dKq += np.diag(np.conj(Rn[n])*np.ones(sh-n),+n)

        #off-diagonal terms with "periodic boundaries"
        else:
            for n in range(1,min(len(Rn),sh)):
                dKq += np.roll(np.identity(sh),-n,axis=1) * Rn[n]
                dKq += np.roll(np.identity(sh),+n,axis=1) * np.conj(Rn[n])

        #add to Kq
        Kq += dKq[None,:,:]

        #create Nhat subblock
        Nhat = np.diag(self.ns*Om)

        #fill-in subblocks
        KK[:,:sh,sh:] = Kq - (Nhat@Nhat)[None,:,:]
        KK[:,sh:,:sh] = np.identity(sh)[None,:,:]
        KK[:,sh:,sh:] = 2*Nhat

        return KK

    def get_bands(self,Kernel,vb=True):
        eps,X,Y,info = LR_eigs(Kernel)
        sh = X.shape[-1]//2
        if (vb):
            for key in info.keys():
                print(key,info[key])
        return eps


    def calc_band_cutoff(self,eps,tol=1e-5):
        Nbands = eps.shape[-1]
        cutoff = 0
        Om = self.pars['Omega']
        N  = eps.shape[-1]
        test = (eps - (np.arange(N)//2-N//4)[None,None,:]*Om)
        for C in range(1,Nbands//2):
            check=np.max(abs(test[:,:,C:-C]))
            if ( check <= Om/2 + tol ):
                cutoff = C
                break
        if (C==Nbands//2-1 and not(C==1)):
            cutoff = Nbands//2
        return cutoff