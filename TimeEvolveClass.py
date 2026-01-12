from tenpy.algorithms.mpo_evolution import ExpMPOEvolution
from tenpy.algorithms.tdvp import TwoSiteTDVPEngine
from utility_func import init_sites
from tqdm import tqdm
from My_classes import MyMPS, MyMPDO
import constants as const
import numpy as np
from MyFunc.TN_QFI import get_qfi, get_qfi_MPS
from multiprocessing.pool import Pool
import logging
import warnings
logger = logging.getLogger(__name__)
class TimeEvolve:
    def __init__(self,state, model, S:float, steps:int, options:dict, Is_TimeDependent:bool=False):
        assert isinstance(state, (MyMPS, MyMPDO)), "Use state from My_Classes!"
        self.Is_MPDO = True if isinstance(state, MyMPDO) else False
        self.Is_Prepare = False #For checking if prepare_evolution has called.
        self.Is_Init = False # For time-independent, check if MPO has already been initiated.
        self.state = state
        self.L = state.L
        self.model = model
        self.S = S
        self.steps = steps
        self.options = options
        self.Is_TimeDependent = Is_TimeDependent

        self.Is_save_entropy = False
        self.entropy_grid = []
        self.SV_grid = []
        self.chi_grid = []

        self.Op_proj = const.Op_proj[S]
        self.Probs = [[] for _ in range(len(self.Op_proj))] #List of populations
        self.T = self.steps*self.options['dt']
        self.t = 0 #Current step
        self.pulses = {}

        self.meas_op_dict = {}
        self.E = {}
        self.engine = None
        if self.Is_MPDO:
            self.norm_op = self.get_norm_op() #Used to normalize obserbavle when simulate open system/mixed state.

        #For compute qfi
        self.Is_findQFI = False
        self.QFI = []
        self.Bond_L = None
        self.theta = None
        self.lat = model.lat
        self.Reuse_SLD = False
        self.last_L = None
        self.tol_imag = 1e-8
        self.n_retry = 1 #number of different initial SLD (trajectories).
        self.n_reset = 5 #allow repeat qfi calculation when the final qfi is negative.
        self.estimateRAM = None
        self.faster_seq = True # Use faster contraction sequence. This is hueristic and still experimental.

    def get_norm_op(self):
        site = init_sites(S=self.S, MPDO=True)
        Eye_flat = np.eye(int(2*self.S + 1)).flatten()
        op_mpdo = [Eye_flat]*self.L
        return MyMPDO.from_product_state([site]*self.L, op_mpdo)

    def save_entropy(self):
        self.Is_save_entropy=True

    def add_measurement(self, op:str, op_name=None):
        if self.Is_MPDO:
            self.add_mpdo_measure(op=op, op_name=op_name)
        else:
            self.add_mps_measure(op=op, op_name=op_name)

    def add_mps_measure(self, op:'str|list', op_name=None):
        if isinstance(op, str):
            op_name=op
        self.meas_op_dict.update({op_name:op_name})

    def add_mpdo_measure(self, op:'str|np.array', op_name=None):
        """
        Add onsite measurement operator in MPDO form. 
        The mpdo will be used for finding expectation values.

        Parameters
        ----------
        op : str
            Name of operator defined in site. Or explicitly given as np.array, in this case op_name must be given.
        """
        """
        if isinstance(op, str):
            op_name=op
        self.meas_op_dict.update({op_name:op_name})
        """
        Eye_flat = np.eye(int(2*self.S + 1)).flatten()
        mpdo_list = []
        site = init_sites(S=self.S, MPDO=True)
        for i in range(self.L):
            if isinstance(op, str):
                op_name = op
                op = self.state.sites[i].get_op(op).to_ndarray()
                op = np.diag(op)
            else:
                assert op_name is not None, "Please give op_name in add_mpdo_measure."
            op_mpdo = [Eye_flat]*self.L
            op_mpdo[i] = op
            mpdo_list.append(MyMPDO.from_product_state([site]*self.L, op_mpdo))
        self.meas_op_dict.update({op_name:mpdo_list})
        
    def do_measurement(self, normalized=True):
        """
        Parameters
        ----------
        normalized : bool, optional
            Used in MyMPDO type, choose to normalize value, by default True
        """
        if self.Is_MPDO:
            if normalized:
                norm = self.state.expectation_values('Norm')[0]
            ops = list(self.meas_op_dict.keys())
            E = self.state.expectation_values(ops)
            #Edebug = self.state.expectation_value("P0")**(1/2)
            for i in range(self.L):
                #self.Edebug[i].append((Edebug[i]))
                for j, op in enumerate(ops):
                    if normalized:
                        self.E[i][op].append((E[j][i])/norm[i])
                    else:
                        self.E[i][op].append((E[j][i]))
        else:
            ops = list(self.meas_op_dict.keys())
            E = self.state.expectation_values(ops)
            for i in range(self.L):
                for op in ops:
                    self.E[i][op].extend((E[i][op]))

    def add_pulse_params(self, pulses:dict):
        """Add pulse strength of each timesteps for time-dependent simulaion.
        If run time-independent, strength list contains only one value.

        Parameters
        ----------
        pulses : dict
            {(site:int, Op:str): Strength:(list of float)}
        """
        if self.Is_TimeDependent==False:
            assert len(pulses.values())==1, "Please use only 1 value for pulese strength when use time-independent."
        self.pulses.update(pulses)

    def add_pulse(self, site:int, op:str, step:float):
        """
        Wrapper for add_onsite_term used in time-dependent.

        Parameters
        ----------
        site : int
            Site that `op` operator apply to.
        op : str
            Name of `op` operator.
        step : float
            timestep (dt).
        """
        if self.Is_MPDO:
            self.model.add_onsite_term(self.pulses[(site,op)][step], site, op+'_I')
            self.model.add_onsite_term(-self.pulses[(site,op)][step], site, 'I_'+op)
        else:
            self.model.add_onsite_term(self.pulses[(site,op)][step], site, op)

    def add_pulse_independent(self):
        if self.Is_MPDO:
            for site, op in self.pulses.keys():
                self.model.add_onsite_term(self.pulses[(site,op)][0],site,op+'_I')
                self.model.add_onsite_term(-self.pulses[(site,op)][0],site,'I_'+op)
        else:
            for site, op in self.pulses.keys():
                self.model.add_onsite_term(self.pulses[(site,op)][0],site,op)
        
    def remove_pulse(self, site:int, op:str, step:float):
        """Wrapper for add_onsite_term used in time-dependent.

        Parameters
        ----------
        site : int
            Site that `op` operator apply to.
        op : str
            Name of `op` operator.
        step : float
            timestep (dt).
        """
        if self.Is_MPDO:
            self.model.add_onsite_term(-self.pulses[(site,op)][step], site, op+'_I')
            self.model.add_onsite_term(self.pulses[(site,op)][step], site, 'I_'+op)
        else:
            self.model.add_onsite_term(-self.pulses[(site,op)][step], site, op)

    def findQFI(self, criteria='Real', check_tol=False):
        """
        Compute QFI of current MPDO.

        Args:
            criteria ('Real' or 'Imag' , optional): Criteria for choosing which QFI to be used from all trials. 
                                        If 'Real', choose a trial that has bigest real value.
                                        If 'Imag', choose a trial that has smalles imaginary value. 
                                        Defaults to 'Real'.
            check_tol (Bool, optional): Only use when criteria='Imag'. 
                                        Stop the trials before reach maximum retry number if Best QFI have imaginary part smaller than the tolerant.
                                        Defaults to False.
        """
        n_trying = 0
        reset_time = 0
        initial_SLD = self.last_L
        best_L, best_QFI = get_qfi(lat=self.lat, 
                                rho=self.state, 
                                theta=self.theta, 
                                Bond_L=self.Bond_L, 
                                H=None, 
                                closed_bc=False,
                                prior_SLD=initial_SLD, faster=self.faster_seq)
        n_trying += 1

        while n_trying < self.n_retry:
            if reset_time==self.n_reset:
                break
            initial_SLD = None
            last_L, QFI = get_qfi(lat=self.lat, 
                                    rho=self.state, 
                                    theta=self.theta, 
                                    Bond_L=self.Bond_L, 
                                    H=None, 
                                    closed_bc=False,
                                    prior_SLD=initial_SLD, faster=self.faster_seq)
            n_trying += 1
            if criteria=='Imag':
                if abs(QFI.imag) < abs(best_QFI.imag):
                    best_L, best_QFI = last_L,QFI
                if check_tol:
                    if abs(best_QFI.imag) < self.tol_imag:
                        break
            
            elif criteria=='Real':
                if abs(QFI.real) > abs(best_QFI.real):
                    best_L, best_QFI = last_L,QFI
                if n_trying==self.n_retry and best_QFI.real < 0:
                    n_trying = 1 #Before break, if best QFI is negative, reset the trials. Usually help when coupling is extremely strong.
                    reset_time += 1
                    logger.info("Best QFI is negative. Repeat calculations.")
            
            elif criteria=='Both':
                if abs(QFI.imag) < abs(best_QFI.imag) and abs(QFI.real) > abs(best_QFI.real):
                    best_L, best_QFI = last_L,QFI
                if n_trying==self.n_retry and best_QFI.real < 0:
                    n_trying = 1 #Before break, if best QFI is negative, reset the trials. Usually help when coupling is extremely strong.
                    reset_time += 1
                    logger.info("Best QFI is negative. Repeat calculations.")
        self.QFI.append(best_QFI)
        self.last_L = best_L if self.Reuse_SLD else None

    def call_get_qfi(self, args):
        return get_qfi(lat=self.lat, 
                            rho=self.state, 
                            theta=self.theta, 
                            Bond_L=self.Bond_L, 
                            H=None, 
                            closed_bc=False,
                            prior_SLD=None, faster=self.faster_seq)
    
    def parallel_qfi_calculations(self, criteria, check_tol): 
        #Slower than sequential version.
        raise DeprecationWarning("Parallel function for QFI is still under developing.") 
        n_trying = 0
        reset_time = 0
        initial_SLD = self.last_L
        best_L, best_QFI = get_qfi(lat=self.lat, 
                                rho=self.state, 
                                theta=self.theta, 
                                Bond_L=self.Bond_L, 
                                H=None, 
                                closed_bc=False,
                                prior_SLD=initial_SLD, faster=self.faster_seq)
        n_trying += 1
        while True:
            with Pool(4) as pool:  # Using ProcessPoolExecutor for CPU-bound tasks
                for result in pool.map(self.call_get_qfi, range(self.n_retry)):
                    last_L, QFI = result
                    if last_L is not None and QFI is not None:
                        if (criteria == 'Imag' and abs(QFI.imag) < abs(best_QFI.imag)) or \
                        (criteria == 'Real' and abs(QFI.real) > abs(best_QFI.real)) or \
                        (criteria == 'Both' and abs(QFI.imag) < abs(best_QFI.imag) and abs(QFI.real) > abs(best_QFI.real)):
                            best_L, best_QFI = last_L, QFI
                            #self.lat, self.state, self.theta, self.Bond_L, None, False, None, self.faster_seq
            break
        self.QFI.append(best_QFI)
        self.last_L = best_L if self.Reuse_SLD else None
        return None

    def evolve_dependent(self, n_step:int=None, normalized:bool=True, disable_progress:bool=False):
        """
        Run time-dependent simulation.
        """
        final_step = self.t+n_step if n_step is not None else self.steps
        for step in tqdm(range(self.t, final_step), disable=disable_progress):
            """
            At each time step, adding pulse with coeffcient c_{i} to rules, initialize MPO from rules then remove the added coefficient from rules.
            """
            for site, op in self.pulses.keys():
                assert len(self.pulses[(site,op)]) == self.steps, "Please specify pulse's stregth for each time step as a list. Now it is given as {self.pulses[(site,op)]}"
                self.add_pulse(site,op,step)
            self.model.MPOModel_init()
            for site, op in self.pulses.keys():
                self.remove_pulse(site,op,step)
            """
            Apply MPO to MPS/MPDO for 1 step.
            Getting probabilities, normalize and add them to list of results. Then update the current state.
            """
            self.engine = ExpMPOEvolution(self.state, self.model, self.options)
            if len(self.meas_op_dict)!=0:
                self.do_measurement(normalized=normalized)
            if self.Is_save_entropy:
                self.entropy_grid.append(self.state.entanglement_entropy())
                self.SV_grid.append(self.state._S[1:-1]) #Only of nontrivial bonds.
                self.chi_grid.append(self.state.chi)
            self.engine.run()
            self.state = self.engine.psi
            self.t += 1
            if self.Is_findQFI:
                self.findQFI(criteria='Real', check_tol=True)

    def evole_independent(self, n_step:int=None, normalized:bool=True, disable_progress:bool=False):
        """
        Run Time-independent simulation.
        """

        final_step = self.t+n_step if n_step is not None else self.steps
        if self.Is_Init==False:
            self.add_pulse_independent()
            self.model.MPOModel_init()
            self.engine = ExpMPOEvolution(self.state, self.model, self.options)
            self.Is_Init=True

        for step in tqdm(range(self.t, final_step), disable=disable_progress):
            """
            Getting probability, normalize and add to list of results.
            """
            if len(self.meas_op_dict)!=0:
                self.do_measurement(normalized=normalized)
            if self.Is_save_entropy:
                self.entropy_grid.append(self.state.entanglement_entropy())
                self.SV_grid.append(self.state._S[1:-1]) #Only of nontrivial bonds.
                self.chi_grid.append(self.state.chi)
            """
            Update state to a next timestep.
            """
            self.engine.run()
            self.state = self.engine.psi
            self.t += 1
            if self.Is_findQFI:
                self.findQFI(criteria='Real', check_tol=True)

    def prepare_E(self):
        """
        After adding desirable observables, prepare list to store measurement results before run evolution.
        """
        meas_ops = self.meas_op_dict.keys()
        for i in range(self.L):
            self.E[i] = {} 
            #self.Edebug[i] = []
            for meas_op in meas_ops:
                self.E[i][meas_op] = []
        self.Is_Prepare = True

    def evolve(self, n_step:int=None, normalized:bool=True, disable_progress:bool=False):
        """
        Run evolution, do measurement and update state.
        n_step : int 
            update only n_step times. If not givien, update to final steps. default=None.
        normalized : bool
            only MPDO, observable will be normalized with norm(state). default=True.
        """
        if self.Is_Prepare==False: 
            self.prepare_E()
        if self.Is_TimeDependent:
            self.evolve_dependent(n_step=n_step,normalized=normalized, disable_progress=disable_progress)
        else:
            self.evole_independent(n_step=n_step, normalized=normalized, disable_progress=disable_progress)

    def check_ram(self, limit=16.0):
        """Added in v0.11 estimate required RAM before running the simulation. Raise ValueError if exceeds `limit`

        Args:
            limit (float): Limit RAM used (in GB) Default=16GB
        """
        needRAM = self.engine.estimate_RAM(mem_saving_factor=1.0)*1e-3 #Convert MB to GB
        if needRAM >= limit:
            raise ValueError(f"Required RAM estimation exceeds {limit}GB, as it is {needRAM:.3f}GB")
        else:
            self.estimateRAM = needRAM
            print(f"Estimated RAM used = {self.estimateRAM:.3f} GB")


class TDVPevo(TimeEvolve):
    def __init__(self, state, model, S: float, steps: int, options: dict, Is_TimeDependent: bool = False):
        super().__init__(state, model, S, steps, options, Is_TimeDependent)

    def evolve_dependent(self, n_step:int=None, normalized:bool=True, disable_progress=False):
        """
        Run time-dependent simulation.
        """
        final_step = self.t+n_step if n_step is not None else self.steps
        for step in tqdm(range(self.t, final_step), disable=disable_progress, miniters=int(final_step*5/100)):
            """
            At each time step, adding pulse with coeffcient c_{i} to rules, initialize MPO from rules then remove the added coefficient from rules.
            """
            for site, op in self.pulses.keys():
                assert len(self.pulses[(site,op)]) == self.steps, "Please specify pulse's stregth for each time step as a list. Now it is given as {self.pulses[(site,op)]}"
                self.add_pulse(site,op,step)
            self.model.MPOModel_init()
            for site, op in self.pulses.keys():
                self.remove_pulse(site,op,step)
            """
            Apply MPO to MPS/MPDO for 1 step.
            Getting probabilities, normalize and add them to list of results. Then update the current state.
            """
            self.engine = TwoSiteTDVPEngine(self.state, self.model, self.options)
            if not self.Is_Init:
                self.check_ram()
                self.Is_Init=True
            if len(self.meas_op_dict)!=0:
                self.do_measurement(normalized=normalized)
            if self.Is_save_entropy:
                self.entropy_grid.append(self.state.entanglement_entropy())
                self.SV_grid.append(self.state._S[1:-1]) #Only of nontrivial bonds.
                self.chi_grid.append(self.state.chi)
            self.engine.run()
            self.state = self.engine.psi
            self.t += 1
            if self.Is_findQFI:
                if self.Is_MPDO:
                    self.findQFI(criteria='Both', check_tol=True)
                else:
                    self.QFI.append(get_qfi_MPS(self.lat,self.state))

    def evole_independent(self, n_step: int = None, normalized: bool = True, disable_progress=False):
        """
        Run Time-independent simulation.
        """
        final_step = self.t+n_step if n_step is not None else self.steps
        if self.Is_Init==False:
            self.add_pulse_independent()
            self.model.MPOModel_init()
            self.engine = TwoSiteTDVPEngine(self.state, self.model, self.options)
            self.check_ram()
            self.Is_Init=True

        for step in tqdm(range(self.t, final_step), disable=disable_progress, miniters=int(final_step*5/100)):
            """
            Getting probability, normalize and add to list of results.
            """
            if len(self.meas_op_dict)!=0:
                self.do_measurement(normalized=normalized)
            if self.Is_save_entropy:
                self.entropy_grid.append(self.state.entanglement_entropy())
                self.SV_grid.append(self.state._S[1:-1]) #Only of nontrivial bonds.
                self.chi_grid.append(self.state.chi)
            """
            Update state to a next timestep.
            """
            self.engine.run()
            self.state = self.engine.psi
            self.t += 1
            if self.Is_findQFI:
                if self.Is_MPDO:
                    self.findQFI(criteria='Both', check_tol=True)
                    #self.parallel_qfi_calculations(criteria='Real', check_tol=True)
                else:
                    self.QFI.append(get_qfi_MPS(self.lat,self.state))
    
