import enum
from tenpy.models.model import CouplingModel, MPOModel
import numpy as np
from itertools import product, permutations
from DipoleRotateCoupling import rotated_dipole_v2, rotated_dipole_v1, rotated_dipole, effective_dipole
import constants as const

class Base_MPO(CouplingModel, MPOModel):
    """
    Compute MPO of Hamiltonian with long-range dipole-dipole interaction and local terms.
    """
    def __init__(self, lattice):
        self.lattice = lattice
        self.onsite_entry = {} #For print symbol in Onsite entry.
        self.onsite_value = None
        self.onsite_symbol = ''
        self.site = None
        CouplingModel.__init__(self, self.lattice)

    def MPOModel_init(self):
        MPOModel.__init__(self, self.lattice, self.calc_H_MPO())

    def CouplingList(self):
        """
        Print list of coupling terms.
        """
        return self.all_coupling_terms().to_TermList()
    def OnsiteList(self):
        """
        Print list of onsite terms.
        """
        return self.all_onsite_terms().to_TermList()
    def OnsiteTerms(self):
        """
        List of onsite operator names added to model. Used for generate get_symbol_mat() 
        """
        return list(self.onsite_terms.keys())
class Model_Dipole_MPS(Base_MPO):
    """
    Compute MPO of Hamiltonian with long-range dipole-dipole interaction and local terms.
    """
    def __init__(self, lattice):
        super().__init__(lattice)
        #self.lattice = lattice
        self.S = self.lattice.site(0).S
        self.L = self.lattice.N_sites                  #Number of defects.
        self.axis = None
        self.r_dict = None
        self.B_field = None
        self.Omega_MW = None
        self.Omega_Rabi = None
        self.mu_0, self.h = const.mu_0, const.h       #Vacuum permeability and Planck constants (in J/MHz).
        self.gamma = const.gamma                     #Gyromagnetic ratio constant (MHz/T)
        self.D, self.E = const.D, const.E                   #ZFS coeff for axial (MHz) and transient terms.
        self.C_dip = self.mu_0 * self.h * self.gamma**2 /4/np.pi #*1e-6     #Coefficient of dipole-dipole term (MHz).
        self.Op_list = const.Op_list
        self.hc = None
        if self.S == 1.0:
            self.ZFS_op = 'Sz Sz'
        else:
            self.ZFS_op = 'Sz' 

        #CouplingModel.__init__(self, self.lattice, explicit_plus_hc=False)

    def MPOModel_init(self):
        MPOModel.__init__(self, self.lattice, self.calc_H_MPO())

    def which_terms(self, approx_method:str, ii:int, jj:int):
        """        
        Function to process which coupling terms to be included.
        Also get called in MPDO class.

        Args:
            approx_method (str): string that refers to approximation method.
            ii (int): axis of NV_i. Only used in 'effective' method.
            jj (int): axis of NV_j. Only used in 'effective' method.
        """
        if approx_method == 'Secular':
            coupling_terms = [(Op_i, Op_i) for Op_i in self.Op_list] + [('Sx','Sy'),('Sy','Sx')]
        elif approx_method == 'Diag':
            coupling_terms = [(Op_i, Op_i) for Op_i in self.Op_list]
        elif approx_method == 'ZZ':
            coupling_terms = [("Sz","Sz")]
        elif  approx_method == 'Off-diag':
            coupling_terms = permutations(self.Op_list, 2)
        elif approx_method == 'False':
            coupling_terms = product(self.Op_list, repeat=2)
        elif approx_method == 'Effective':
            if self.axis[ii] == self.axis[jj]:
                coupling_terms = [(Op_i, Op_i) for Op_i in self.Op_list]
            else:
                coupling_terms = [("Sz","Sz")]  
        else:
            ValueError("Invalid approximation method.")
        return coupling_terms

    def add_DipoleCoupling(self, axis:list, r_dict:dict, approx_method:str):
        """
        Add a coupling between spin ii and spin jj.
        """
        self.axis = axis
        self.r_dict = r_dict
        for ii, jj in self.r_dict.keys():
            R_vec = self.r_dict[(ii,jj)] #in (x,y,z) coordinate, unnormalized.
            R_norm = np.linalg.norm(R_vec)
            R_vec = R_vec/R_norm #normalize to get unit vector r.
            coup = rotated_dipole_v2(self.axis[ii], self.axis[jj], R_vec)
            coup.set_dipole_coupling() # Note how polar&azi are stored. r_dict contains (r,theta,phi).
            if approx_method == 'Effective_v2':
                pass
                """
                self.add_coupling_term(self.C_dip/(R_norm**3) * coup.q, ii, jj, 'Sz','Sz', plus_hc=self.hc )
                if self.axis[ii] == self.axis[jj]:
                    self.add_coupling_term(self.C_dip/(R_norm**3) * coup.gplus, ii, jj, 'Sx','Sx', plus_hc=self.hc )
                    self.add_coupling_term(self.C_dip/(R_norm**3) * coup.gplus, ii, jj, 'Sy','Sy', plus_hc=self.hc )
                else:
                    continue
                    self.add_coupling_term(self.C_dip/(R_norm**3) * coup.gplus, ii, jj, 'Sx','Sx', plus_hc=self.hc )
                    self.add_coupling_term(self.C_dip/(R_norm**3) * coup.gplus, ii, jj, 'Sy','Sy', plus_hc=self.hc )
                    self.add_coupling_term(self.C_dip/(R_norm**3) * coup.hminus, ii, jj, 'Sx','Sy', plus_hc=self.hc )
                    self.add_coupling_term(-1*self.C_dip/(R_norm**3) * coup.hminus, ii, jj, 'Sy','Sx', plus_hc=self.hc )
                """
            else:
                coupling_terms = self.which_terms(approx_method,ii,jj) #Set coupling terms to be added.
                for Op_i, Op_j in coupling_terms:
                    coup_str = self.C_dip/(R_norm**3) * coup.get_coeff(Op_i, Op_j)
                    self.add_coupling_term(coup_str, ii, jj, Op_i, Op_j, plus_hc=self.hc)

    def add_DipoleExplicit(self, axis:list, coupling_coeff:list, approx_method:str):
        """Add coupling by explicitly specify coupling coefficient.

        Args:
            axis (list): [list of int] index of principal axis oricientations for each spins.
            coupling_coeff (list): list of (coeff, spin_i, spin_j).
            approx_method (str): approximation method.
        """
        self.axis = axis
        for (coeff, ii, jj) in coupling_coeff:
            coupling_terms = [('Sx','Sx'),('Sy','Sy'),('Sz','Sz')] if self.axis[ii]==self.axis[jj] else [('Sz','Sz')] #Set effective terms to be added.
            for (Op_i, Op_j) in coupling_terms:
                temp_coeff = -coeff if Op_i=='Sz' else coeff
                self.add_coupling_term(temp_coeff, ii, jj, Op_i, Op_j, plus_hc=self.hc)
                
    def add_ZFS(self):
        """
        Add ZFS.
        """
        self.add_onsite(self.D, 0, self.ZFS_op)

    def add_MagneticField(self, B_field:np.array):
        """
        Add External magnetic field to all spins
        Only Bz is applied. The effect of Bx, By terms is added as B_normal in 2nd-order energy shift. 
        """
        self.B_field = B_field
        self.add_onsite(self.B_field[:,2], 0, "Sz")

    def add_MW(self, Omega_MW:float):
        """
        Add MW's effect to energy levels of all spins.
        """
        self.add_onsite(Omega_MW, 0, self.ZFS_op) 

    def add_Rabi(self, Omega_Rabi:float):
        """
        Add Rabi frequencies to all spins.
        """
        self.add_onsite(Omega_Rabi, 0, 'Sx')
    
class Model_Dipole_MPDO(Model_Dipole_MPS):
    """Inheritance of Model_Dipole_MPS. Change only part of adding terms to work with MPDO operator space.

    Parameters
    ----------
    Model_Dipole_MPS : _type_
        _description_
    """
    def __init__(self, lattice):
        super().__init__(lattice)
        if self.S == 1.0:
            self.ZFS_op = 'SzSz'
        else:
            self.ZFS_op = 'Sz' 

    def add_DipoleCoupling(self, axis:list, r_dict:dict, approx_method:str):
        """
        Add a coupling between spin ii and spin jj.
        """
        self.axis = axis
        self.r_dict = r_dict
        for ii, jj in self.r_dict.keys():
            R_vec = self.r_dict[(ii,jj)] #in (x,y,z) coordinate, unnormalized.
            R_norm = np.linalg.norm(R_vec)
            R_vec = R_vec/R_norm #normalize to get unit vector r.
            coup = rotated_dipole_v2(self.axis[ii], self.axis[jj], R_vec)
            coup.set_dipole_coupling() # Note how polar&azi are stored. r_dict contains (r,theta,phi).
            coupling_terms = self.which_terms(approx_method,ii,jj) #Set coupling terms to be added.
            for Op_i, Op_j in coupling_terms:
                coup_str = self.C_dip/(R_norm**3) * coup.get_coeff(Op_i, Op_j)
                self.add_coupling_term(coup_str, ii, jj, Op_i+'_I', Op_j+'_I', plus_hc=self.hc)
                self.add_coupling_term(-coup_str, ii, jj, 'I_'+Op_i, 'I_'+Op_j, plus_hc=self.hc)

    def add_DipoleExplicit(self, axis:list, coupling_coeff:list, approx_method:str):
        """Add coupling by explicitly specify coupling coefficient.

        Args:
            axis (list): [list of int] index of principal axis orientations for each spins.
            coupling_coeff (list): list of (coeff, spin_i, spin_j).
            approx_method (str): approximation method.
        """
        self.axis = axis
        for (coeff, ii, jj) in coupling_coeff:
            coupling_terms = [('Sx','Sx'),('Sy','Sy'),('Sz','Sz')] if self.axis[ii]==self.axis[jj] else [('Sz','Sz')] #Set effective terms to be added.
            for (Op_i, Op_j) in coupling_terms:
                temp_coeff = -coeff if Op_i=='Sz' else coeff
                self.add_coupling_term(temp_coeff, ii, jj, Op_i+'_I', Op_j+'_I', plus_hc=self.hc)
                self.add_coupling_term(-temp_coeff, ii, jj, 'I_'+Op_i, 'I_'+Op_j, plus_hc=self.hc)

    def add_ZFS(self):
        """
        Add ZFS.
        """
        self.add_onsite(self.D, 0, self.ZFS_op+'_I')
        self.add_onsite(-self.D, 0, 'I_'+self.ZFS_op)

    def add_MagneticField(self, B_field:np.array, B_normal: np.array=None):
        """
        Add External magnetic field to all spins
        Only Bz is applied. The effect of Bx, By terms is added as B_normal in 2nd-order energy shift. 
        """
        self.B_field = B_field
        self.add_onsite(self.B_field[:,2], 0, 'Sz_I')
        self.add_onsite(-self.B_field[:,2], 0, 'I_Sz')      
        """
        self.add_onsite(self.B_field[:,0], 0, 'Sx_I')
        self.add_onsite(-self.B_field[:,0], 0, 'I_Sx')
        self.add_onsite(self.B_field[:,1], 0, 'Sy_I')
        self.add_onsite(-self.B_field[:,1], 0, 'I_Sy')
        """
        #self.add_onsite(B_normal, 0, self.ZFS_op+'_I')
        #self.add_onsite(-B_normal, 0, 'I_'+self.ZFS_op)

    def add_MW(self, Omega_MW:float):
        """
        Add MW's effect to energy levels of all spins.
        """
        self.add_onsite(Omega_MW, 0, self.ZFS_op+'_I')
        self.add_onsite(-Omega_MW, 0, 'I_'+self.ZFS_op) 

    def add_Rabi(self, Omega_Rabi:float):
        """
        Add Rabi frequencies to all spins.
        """
        self.add_onsite(Omega_Rabi, 0, 'Sx_I')
        self.add_onsite(-Omega_Rabi, 0, 'I_Sx')

"""
Separate file so it can be access from both main_evo and optimization files.
""" 
def get_model(lat, B_field=None, Omega_MW=None, axis_indices=None, r_dict=None, 
              Is_MPDO=False, c_dis=None, c_op=None, approx_method=None, plus_hc:bool=True):
    """
    Args:
        lat (_type_): _description_
        B_field (_type_, optional): _description_. Defaults to None.
        Omega_MW (_type_, optional): _description_. Defaults to None.
        axis_indices (_type_, optional): _description_. Defaults to None.
        r_dict (_type_, optional): _description_. Defaults to None.
        Is_MPDO (bool, optional): _description_. Defaults to False.
        c_dis (_type_, optional): _description_. Defaults to None.
        c_op (_type_, optional): _description_. Defaults to None.
        approx_method

    Raises:
        ValueError: _description_
        ValueError: _description_

    Returns:
        Model: _description_
    """
    if (axis_indices is not None and r_dict is None) or (axis_indices is None and r_dict is not None):
        raise ValueError("Both axis_indices and r_dict must have values or both should be None.")
    MPO_Dipole = Model_Dipole_MPDO if Is_MPDO else Model_Dipole_MPS
    Model = MPO_Dipole(lat)
    Model.hc = plus_hc
    Model.add_ZFS()
    if B_field is not None: Model.add_MagneticField(B_field=B_field)
    if Omega_MW is not None: Model.add_MW(Omega_MW=-Omega_MW) 
    if (axis_indices is not None) and (r_dict is not None):
        Model.add_DipoleCoupling(axis=axis_indices, 
                                 r_dict=r_dict, 
                                 approx_method=approx_method)
    if Is_MPDO and c_op is not None: Model.add_onsite(c_dis,  0,  c_op)
    return Model

def get_model_explicit(lat, B_field=None, Omega_MW=None, axis_indices=None, 
                       coupling_coeff=None, Is_MPDO=False, c_dis=None, c_op=None, 
                       approx_method=None, plus_hc=False):
    """
    Args:
        lat (_type_): _description_
        B_field (_type_, optional): _description_. Defaults to None.
        Omega_MW (_type_, optional): _description_. Defaults to None.
        axis_indices (_type_, optional): _description_. Defaults to None.
        r_dict (_type_, optional): _description_. Defaults to None.
        Is_MPDO (bool, optional): _description_. Defaults to False.
        c_dis (_type_, optional): _description_. Defaults to None.
        c_op (_type_, optional): _description_. Defaults to None.
        approx_method

    Raises:
        ValueError: _description_
        ValueError: _description_

    Returns:
        Model: _description_
    """
    if approx_method is not "Effective":
        raise ValueError("Only Effective method support explicit coefficient for now.")
    if (axis_indices is not None and coupling_coeff is None) or (axis_indices is None and coupling_coeff is not None):
        raise ValueError("Both axis_indices and coupling_coeff must have values or both should be None.")
    MPO_Dipole = Model_Dipole_MPDO if Is_MPDO else Model_Dipole_MPS
    Model = MPO_Dipole(lat)
    Model.plus_hc=plus_hc
    Model.add_ZFS()
    if B_field is not None: Model.add_MagneticField(B_field=B_field)
    if Omega_MW is not None: Model.add_MW(Omega_MW=-Omega_MW)
    if (axis_indices is not None) and (coupling_coeff is not None):
        Model.add_DipoleExplicit(axis=axis_indices, 
                                 coupling_coeff=coupling_coeff, 
                                 approx_method=approx_method)
    if Is_MPDO and c_op is not None: Model.add_onsite(c_dis,  0,  c_op)
    return Model