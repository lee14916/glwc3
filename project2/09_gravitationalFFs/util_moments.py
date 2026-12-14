"""Frozen project-local GFF kinematics; original numerical definitions unchanged.

Only mom2Q2 and the standalone gamma/ME2FF/symmetry block are needed here.
The original ensemble-configuration scanning and unrelated analysis blocks
are deliberately not imported. Origins and hashes: data_aux/utility_snapshots.json.
"""
import util as yu
from util import *
from pathlib import Path as _Path
if _Path(yu.__file__).resolve().parent != _Path(__file__).resolve().parent:
    raise ImportError("GFF kinematics requires the sibling project-local util.py")

def mom2Q2(mom,ens,mN=None):
        L=yu.ens2NL[ens]
        n1vec=np.array(mom[:3]); nqvec=np.array(mom[3:6])
        nvec=n1vec+nqvec
        pvec=nvec*(2*np.pi/L); p1vec=n1vec*(2*np.pi/L)
        qvec=nqvec*(2*np.pi/L)
        
        if mN is None:
            mN=yu.m_avgpn/yu.ens2aInv[ens]
        
        xE=np.sqrt(pvec.dot(pvec)+mN**2)
        xE1=np.sqrt(p1vec.dot(p1vec)+mN**2)
        Q2=(qvec.dot(qvec) - (xE-xE1)**2 )
        
        return Q2*yu.ens2aInv[ens]**2/(1000**2)

if True:
    import sympy as sp
    from sympy import sqrt
    from itertools import permutations
    
    projs=['P0', 'Px', 'Py', 'Pz']
    inserts=['tt', 'tx', 'ty', 'tz', 'xx', 'xy', 'xz', 'yy', 'yz', 'zz']
    
    funcs_ri=[np.real,np.imag]

    id=np.eye(4)
    g1=np.array([[0, 0, 0, 1j],
                [0, 0, 1j, 0],
                [0, -1j, 0, 0],
                [-1j, 0, 0, 0]])

    g2=np.array([[0, 0, 0, 1],
                [0, 0, -1, 0],
                [0, -1, 0, 0],
                [1, 0, 0, 0]])

    g3=np.array([[0, 0, 1j, 0],
                [0, 0, 0, -1j],
                [-1j, 0, 0, 0],
                [0, 1j, 0, 0]])

    g4=np.array([[1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, -1, 0],
                [0, 0, 0, -1]])

    g5 = g1@g2@g3@g4
    gm = np.array([g1, g2, g3, g4])
    sgm = np.array([[(gm[mu]@gm[nu] - gm[nu]@gm[mu])/2 for nu in range(4)] for mu in range(4)])

    G0 = (id + g4) / 4
    G1 = 1j * g5 @ g1 @ G0
    G2 = 1j * g5 @ g2 @ G0
    G3 = 1j * g5 @ g3 @ G0
    G = [G1, G2, G3, G0]

    insert2ind={'x':0,'y':1,'z':2,'t':3}
    def ME2FF(m,pvec,pvec1,proj,insert):
        Gn={'P0':G0,'Px':G1,'Py':G2,'Pz':G3}[proj]
        mu,nu=insert
        mu=insert2ind[mu]; nu=insert2ind[nu]
        
        px,py,pz=pvec
        p1x,p1y,p1z=pvec1
        
        if m==sp.symbols('m'):
            xE = m if px==py==pz==0 else sp.symbols('E')
            xE1 = m if p1x==p1y==p1z==0 else sp.symbols('E1')
            factorBase = 1/(2*xE*(xE+m)) if px==p1x and py==p1y and pz==p1z else sp.symbols('K')/(4*m**2)
            pt=1j*xE; p1t=1j*xE1

        else:
            xE=np.sqrt(px**2+py**2+pz**2+m**2)
            xE1=np.sqrt(p1x**2+p1y**2+p1z**2+m**2)
            pt=1j*xE
            p1t=1j*xE1
            factorBase=1/np.sqrt(2*xE1*(xE1+m)*2*xE*(xE+m))
            
        p=np.array([px,py,pz,pt])
        p1=np.array([p1x,p1y,p1z,p1t])

        pS=np.sum(gm*p[:,None,None],axis=0)
        p1S=np.sum(gm*p1[:,None,None],axis=0)
        Px, Py, Pz, Pt = p + p1
        qx, qy, qz, qt = p - p1
        P=np.array([Px,Py,Pz,Pt])
        q=np.array([qx,qy,qz,qt])
        Q2 = -2*m**2 - 2*p1.dot(p)
        
        #==============================
        factorA= 1j; factorB= -1j; factorC=1
        factorSgm=1
        
        la=(gm[mu]*P[nu]/2+gm[nu]*P[mu]/2)/2-(np.sum(gm*P[:,None,None]/2,axis=0))*id[mu,nu]/4
        lb=(1j/(2*m))*((np.einsum('rab,r->ab',sgm[mu],q)*P[nu]/2+np.einsum('rab,r->ab',sgm[nu],q)*P[mu]/2)/2-np.einsum('srab,r,s->ab',sgm,q,P/2)*id[mu,nu]/4)*factorSgm
        lc=(id/m)*(q[mu]*q[nu]-Q2/4*id[mu,nu])
        
        res=np.array([factorBase*factor*np.trace(Gn@(-1j*p1S+m*id)@Lambda@(-1j*pS+m*id)) for Lambda,factor in zip([la,lb,lc],[factorA,factorB,factorC])])
        
        return res

    def nonzeroQ(mom,proj,insert):
        n1vec=np.array(mom[:3]); nqvec=np.array(mom[3:6])
        nvec=n1vec+nqvec
        
        m=0.5; L=64
        pvec=nvec*(2*np.pi/L); p1vec=n1vec*(2*np.pi/L)
        
        res=ME2FF(m,pvec,p1vec,proj,insert)
        tr=np.sum(np.abs(np.real(res))); ti=np.sum(np.abs(np.imag(res)))
        threshold=1e-8
        return (tr>threshold,ti>threshold)

    def rotateMPI(rot,mom,proj,insert):
        sx,sy,sz,xyz=rot; signs=[sx,sy,sz,1]
        ix,iy,iz=xyz; iix,iiy,iiz=tuple([ix,iy,iz].index(i) for i in range(3))
        xyzt=['x','y','z','t']
        xyzt2={'x':xyzt[ix],'y':xyzt[iy],'z':xyzt[iz],'t':'t'}
        
        mom1=[sx*mom[iix],sy*mom[iiy],sz*mom[iiz],sx*mom[iix+3],sy*mom[iiy+3],sz*mom[iiz+3]]
        proj1='P0' if proj=='P0' else f'P{xyzt2[proj[1]]}'
        insert1=f'{xyzt2[insert[0]]}{xyzt2[insert[1]]}'
        insert1=insert1 if insert1 in inserts else insert1[1]+insert1[0]
        return [mom1,proj1,insert1]
    
    def mpi2standard_pi(mom,proj,insert):
        assert(np.all(list(mom)==yu.mom3pt2standard(mom)))
        mpis=[rotateMPI(e,mom,proj,insert) for e in yu.elements_rot48]
        pis=[(p,i) for m,p,i in mpis if np.all(m==mom)]
        pis.sort(key=lambda mpi:''.join(mpi))
        return pis[-1]

    def useQ(mom,proj,insert):
        r,i=nonzeroQ(mom,proj,insert)
        if (r,i)==(False,False):
            return (False,False)
        if insert == 'tt': # traceless makes tt=-xx-yy-zz
            return (False,False)
        if (proj,insert) != mpi2standard_pi(mom,proj,insert):
            return (False,False)
        return (r,i)
    def useQ_Kyriakos(mom,proj,insert):
        r,i=nonzeroQ(mom,proj,insert)
        if (r,i)==(False,False):
            return (False,False)
        if insert in ['xx','yy','zz']:
            return (False,False)
        if (proj,insert) != mpi2standard_pi(mom,proj,insert):
            return (False,False)
        return (r,i)

    def useQ_noAvg(mom,proj,insert):
        r,i=nonzeroQ(mom,proj,insert)
        if (r,i)==(False,False):
            return (False,False)
        if insert == 'tt': # traceless makes tt=-xx-yy-zz
            return (False,False)
        
        return (r,i)
