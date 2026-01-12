import numpy as np
import tenpy.linalg.np_conserved as npc
from tenpy.networks.site import Site

class MPDOSite(Site):
    def __init__(self, S=0.5, conserve='None'):
        self.S = S = float(S)
        d = int(2*S + 1)
        #Rho doubles Hibert space.
        leg = npc.LegCharge.from_trivial(d**2) 
        self.conserve = conserve
        #Save index of eigenstates in vectorized rho. Use for creating projectors.
        self.DiagIdx = {str(S):idx*(d+1) for idx,S in enumerate(np.arange(-S,S+1,1))}
        
        I = np.eye(d) #Local identity operator, not the same as Id from Site.
        Sz_diag = -S + np.arange(d)
        Sz = np.diag(Sz_diag)
        Sp = np.zeros([d, d])
        for n in np.arange(d - 1):
            # Sp |m> =sqrt( S(S+1)-m(m+1)) |m+1>
            m = n - S
            Sp[n + 1, n] = np.sqrt(S * (S + 1) - m * (m + 1))
        Sm = np.transpose(Sp)
        # Sp = Sx + i Sy, Sm = Sx - i Sy
        Sx = (Sp + Sm) * 0.5
        Sy = (Sm - Sp) * 0.5j

        self.Sp, self.Sm = Sp, Sm 
        self.Sx, self.Sy, self.Sz = Sx,Sy,Sz
        self.I = I

        ops = self.define_mpdo_op(I, Sx, Sy, Sz)
        Site.__init__(self, leg, **ops)
        self.state_labels = self.DiagIdx
        self.state_labels.update({'down':self.DiagIdx[str(-S)]})
        self.state_labels.update({'up':self.DiagIdx[str(S)]})

    def define_mpdo_op(self, I, Sx, Sy, Sz):
        """
        pre-define extended opeartors for MPDO
        """
        I_I = np.kron(I,I)

        Sx_Sx = np.kron(Sx,Sx.T)
        Sy_Sy = np.kron(Sy,Sy.T)
        Sz_Sz = np.kron(Sz,Sz.T)
        
        Sz_I = np.kron(Sz,I)
        I_Sz = np.kron(I,Sz.T)
        Sx_I = np.kron(Sx,I)
        I_Sx = np.kron(I,Sx.T)
        Sy_I = np.kron(Sy,I)
        I_Sy = np.kron(I,Sy.T)

        #For ZFS terms
        SxSx_I = np.kron(Sx@Sx,I)
        I_SxSx = np.kron(I,(Sx@Sx).T)
        SySy_I = np.kron(Sy@Sy,I)
        I_SySy = np.kron(I,(Sy@Sy).T)
        SzSz_I = np.kron(Sz@Sz,I)
        I_SzSz = np.kron(I,(Sz@Sz).T)

        ops = dict(I_I=I_I ,Sz_I=Sz_I, Sx_I=Sx_I, Sy_I=Sy_I,
                    I_Sz=I_Sz, I_Sx=I_Sx, I_Sy=I_Sy, 
                    Sx_Sx=Sx_Sx, Sy_Sy=Sy_Sy, Sz_Sz=Sz_Sz, 
                    SxSx_I=SxSx_I, SySy_I=SySy_I, SzSz_I=SzSz_I,
                    I_SxSx=I_SxSx, I_SySy=I_SySy,I_SzSz=I_SzSz)
        return ops
    
    def add_op_lind(self, name, lind):
        """Add supported dissipative operator to site.

        Parameters
        ----------
        name : str
            label of the operator used when calling it in 'Model'.
        lind : np.Array
            Array of matrix represeting the operator.
        """
        lind_dag = lind.conj().T
#For Row-major
#        a = np.kron(lind, lind.conj())
#        b = np.kron(lind_dag @ lind, self.I)
#        c = np.kron(self.I, (lind_dag@lind).T)
#For Column-major (why this is correct when NumPy is not Column-major?)
        a = np.kron(lind.conj(), lind)
        b = np.kron(lind.T @ lind.conj(), self.I)
        c = np.kron(self.I, lind_dag@lind)
        self.add_op(name, 1j*(a - 0.5*(b+c)))