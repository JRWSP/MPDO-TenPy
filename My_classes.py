from tenpy.networks.mps import MPS
from tenpy.linalg import np_conserved as npc
from tenpy.algorithms.network_contractor import contract
import numpy as np
import warnings

class MyMPS(MPS):
  """
  As same as MPS class of TenPy + some self-defined methods.
  """
  def __init__(self, sites, Bs, SVs, bc='finite', form='B', norm=1):
    super().__init__(sites, Bs, SVs, bc, form, norm)
    self._PipeList = None #For consistency. not being used in MPS.
  def expectation_values(self, ops, sites=None, axes=None):
    """
    Note the 's' in values.
    
    Parameters
    ---------- 
    ops: list of:'str'
        List of keys (names) of operators to find expectation values.
    
    Returns
    -------
    E : :List of list of:`float`
        Expextation value of each operators in ops for each site in sites.
    """
    ops, sites, n, (op_ax_p, op_ax_pstar) = self._expectation_value_args(ops, sites, axes)

    #E = [ [] for _ in range(len(ops)) ]
    E = {}
    for i in sites:
      E[i] = {}
      for j,op_j in enumerate(ops):
        op = self.get_op([op_j], i)
        E[i][op_j] = super().expectation_value(op, i, axes)
    return E

class MyMPDO(MPS):
  """
  Wrapper class to create MPDO from MPS 
  """
  def __init__(self, sites, Bs, SVs, bc='finite', form='B', norm=1):
    super().__init__(sites, Bs, SVs, bc, form, norm)
    self._PipeList = None
    self.Id = npc.Array.from_ndarray_trivial(self.sites[0].get_op("I").flatten() )

    self.Renv = None
    self.Lenv = None

  @classmethod
  def mpdo_from_product_state(cls, sites, state, bc='finite'):
    psi = cls.from_product_state(sites, state, bc)
    return psi

  def expectation_values(self, ops, sites=None, axes=None):
    """
    Modified from build-in expectation_values() for suitability with MPDO.
    Compute <O> as Tr[O\rho], trace is implemented by split physical legs and contract them.
    Reuse environment for efficiency when len(ops)>1.
    ---
    """
    assert self._PipeList != type(None), "PipeList should not be None. Please use get_mpdo() to create state."

    ops, sites, n, (op_ax_p, op_ax_pstar) = self._expectation_value_args(ops, sites, axes)
    ax_p = ['p' + str(k) for k in range(n)]
    ax_pstar = ['p' + str(k) + '*' for k in range(n)]

    E = [ [] for _ in range(len(ops)) ]
    for i in sites:
      """
      Prepare environment tensors for computing <O> at site i.
      Split physical legs and perform trace.
      Unlike MPS, when finding observable, the complete network has to be contracted. 
      Therefore, for each site we compute Left and Right environment tensors and contract it to the corresponding site.
      """
      Renv, Lenv = None, None
      """
      Prepare L, R environment tensors.
      """
      if i==sites[0]:
        #site is most left.
        Renv = self.get_Renv(i)
      elif i==sites[-1]:
        #site is most right.
        Lenv = self.get_Lenv(i)
      else:
        #otherwise.
        Lenv = self.get_Lenv(i)
        Renv = self.get_Renv(i)

      for j,op_j in enumerate(ops):
        """
        Apply op_j to site i then split and trace the physical leg out.
        """
        op = self.get_op([op_j], i)
        op = op.replace_labels(op_ax_p + op_ax_pstar, ax_p + ax_pstar)
        theta = self.get_theta(i, n, formL=1.0, formR=1.0) # Get "Th" canonical form by default.
        theta = npc.tensordot(op, theta, axes=[ax_pstar, ax_p])  # C has same labels as theta
        theta.legs[theta.get_leg_index(ax_p[0])] = self._PipeList[i] #Resotre LegPipe.
        theta = theta.replace_label(ax_p[0], '(p.p*)') #Replace label to split.
        theta = theta.split_legs('(p.p*)')
        theta = npc.trace(theta, 'p','p*')
        """
        Contract L/R environment tensors.
        """
        if type(Lenv) != type(None):
          theta = npc.tensordot(Lenv, theta, axes=('vR','vL'))
        if type(Renv) != type(None):
          theta = npc.tensordot(theta, Renv, axes=('vR','vL'))
        E[j].append(npc.trace(theta, 'vL','vR'))
    
    E = [np.real_if_close(np.array(_)) for _ in E]
    return E

  def get_Renv(self, i:int, cutoff=1.e-16):
    """
    Get right environment tensor of site i.
    Using "B" (right) canonical form.
    Parameters
    ----------
    i : int
        site i to find right environment
    cutoff : float, optional
        cutoff of singular values, by default 1.e-16

    Returns
    -------
    tensor
        tensor of right environment of site i
    """
    if i < self.L-1:
      tensor = self.get_B(i+1, 'B', False, cutoff)
      tensor.legs[tensor.get_leg_index('p')] = self._PipeList[i]
      tensor = tensor.replace_label('p','(p.p*)')
      tensor = npc.trace(tensor.split_legs(), 'p','p*')
      for k in range(1,self.L-(i+1)):
        B = self.get_B(i+1+k, 'B', False, cutoff)
        B.legs[B.get_leg_index('p')] = self._PipeList[k]
        B = B.replace_label('p','(p.p*)')
        B = npc.trace(B.split_legs(), 'p','p*')
        tensor = npc.tensordot(tensor, B, axes=['vR','vL'])
      return tensor

  def get_Lenv(self, i:int, cutoff=1.e-16):
    """
    Get left environment tensor of site i.
    Using "A" (left) canonical form.
    Parameters
    ----------
    i : int
        site i to find left environment
    cutoff : float, optional
        cutoff of singular values, by default 1.e-16

    Returns
    -------
    tensor
        tensor of left environment of site i
    """
    if i > 0:
      tensor = self.get_B(0, 'A', False, cutoff)
      tensor.legs[tensor.get_leg_index('p')] = self._PipeList[i]
      tensor = tensor.replace_label('p','(p.p*)')
      tensor = npc.trace(tensor.split_legs(), 'p','p*')
      for k in range(1,i):
        B = self.get_B(k, 'A', False, cutoff)
        B.legs[B.get_leg_index('p')] = self._PipeList[k]
        B = B.replace_label('p','(p.p*)')
        B = npc.trace(B.split_legs(), 'p','p*')
        tensor = npc.tensordot(tensor, B, axes=['vR','vL'])
      return tensor

  def split_and_trace(self, tensor:npc.Array, legIdx, PipeList):
    """
    Split and trace physical legs with index 'legIdx' in 'tensor'.

    Parameters
    ---------- 
    tensor: class:'Array'
        Input tensor with physical indices.
    legIdx: iterable|list
        Indices of physical legs to be traced. Can be either 'list' or 'range' types.
    
    Returns
    -------
    tensor : :class:`Array`
        Resulting tensor.
    """
    for Idx in legIdx:
      #Restore LegPipe for leg splitting.
      tensor.legs[tensor.get_leg_index('p'+str(Idx))] = PipeList[Idx]
    legs_to_split = ['p'+str(Idx) for Idx in legIdx]
    legs_pipe = ['(p'+str(Idx)+'.p'+str(Idx)+'*)' for Idx in legIdx]
    tensor = tensor.replace_labels(legs_to_split, legs_pipe)
    tensor = tensor.split_legs(legs_pipe)
    for Idx in legIdx:
      #Parallel is possible.
      tensor = npc.trace(tensor, 'p'+str(Idx), 'p'+str(Idx)+'*')
    
    return tensor

  def split_all(self):
    assert self._PipeList != type(None), "PipeList should not be None. Please use get_mpdo() to create state."

    tensor = self.get_theta(0,self.L)
    for Idx, Pipe in enumerate(self._PipeList):
      #Restore LegPipe for leg splitting.
      tensor.legs[tensor.get_leg_index('p'+str(Idx))] = Pipe
    legs_to_split = ['p'+str(Idx) for Idx in range(len(self._PipeList))]
    legs_pipe = ['('+leg+'.'+leg+'*)' for leg in legs_to_split]
    tensor = tensor.replace_labels(legs_to_split, legs_pipe)
    tensor = tensor.split_legs(legs_pipe)
    return tensor
  
  def get_rho(self, segment, combine_legs=False):
    """
    Method to get reduced density oeprator, but for MPDO.
    Note that if segment is not consecutive, the site label will be sorted and re-labeled.
    Args:
        segment (iterable of int): (list of) index of site to compute reduced density operator.
        Combine_legs (bool): Return rho as a matrix by combine physcial legs. Default=False.
    """
    if len(segment) > 6:
      warnings.warn("{0:d} sites in the segment, that's much!".format(len(segment)),stacklevel=2)
    if len(segment) > 10:
      raise ValueError("too large segment; this is exponentially expensive!")
    
    segment = np.sort(segment)
    if np.all(segment[1:] == segment[:-1] + 1):  # consecutive
      rho = self.get_theta(segment[0], segment[-1] - segment[0] + 1)
      for idx_new,idx_old in enumerate(segment):
        rho.legs[rho.get_leg_index(f'p{idx_new}')] = self._PipeList[idx_old]
        rho = rho.replace_label(f'p{idx_new}',f'(p{idx_new}.p{idx_new}*)')
    else: # Not consecutive
      rho = self.get_theta(segment[0], 1)
      k = 1
      for i in range(segment[0] + 1, segment[-1]):
        B = self.get_B(i)
        if i == segment[k]:
          B = self._replace_p_label(B, str(k))
          k += 1
          rho = npc.tensordot(rho, B, axes=(['vR'], ['vL']))
        else:
          p_idx = B.get_leg_index('p')
          B.legs[p_idx] = self._PipeList[p_idx]
          B = B.replace_label('p','(p.p*)')
          B = npc.trace(B.split_legs(), 'p','p*')
          rho = npc.tensordot(rho, B, axes=(['vR'], ['vL']))
      B = self._replace_p_label(self.get_B(segment[-1]), str(k))
      rho = npc.tensordot(rho, B, axes=(['vR'], ['vL']))
      for idx_new, idx_old in enumerate(segment):
        rho.legs[rho.get_leg_index(f'p{idx_new}')] = self._PipeList[idx_old]
        rho = rho.replace_label(f'p{idx_new}',f'(p{idx_new}.p{idx_new}*)')

    rho = rho.split_legs()
    leg_idx = np.arange(1,2*len(segment),2)
    new_legs = ['vL'] + list(leg_idx) + list(leg_idx+1) + ['vR']
    rho = rho.transpose(axes=new_legs)      
    if combine_legs:
      phys_idx = np.arange(1, len(segment)+1)
      rho = rho.combine_legs((list(phys_idx), list(list(phys_idx+len(segment)))))
    #Contract Lenv & Renv
    Lidx, Ridx = segment[0],segment[-1]
    Lenv = self.get_Lenv(Lidx)
    if type(Lenv) != type(None):
      #Lenv = self.split_and_trace(Lenv, range(Lidx), PipeList=self._PipeList[0:Lidx])
      rho = npc.tensordot(Lenv, rho, axes=('vR','vL'))
    Renv = self.get_Renv(Ridx)
    if type(Renv) != type(None):
      #Renv = self.split_and_trace(Renv, range(self.L-(Ridx+1)), PipeList=self._PipeList[Ridx+1:self.L])
      rho = npc.tensordot(rho, Renv, axes=('vR','vL'))
    return rho.take_slice([0,0],['vL','vR'])