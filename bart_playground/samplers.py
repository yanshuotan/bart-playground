import numpy as np
from tqdm import tqdm
from abc import ABC, abstractmethod
from typing import Callable, Optional, Any, Union
from scipy.stats import truncnorm   

from .params import Tree, Parameters
from .moves import all_moves, Move, contrary_moves
from .util import Dataset
from .priors import  ComprehensivePrior, ProbitPrior, LogisticPrior


def _resample_init_tree_leaf_vals(sampler, init_state: Parameters) -> Parameters:
    """Jointly resample all seeded-tree leaves under the BART posterior."""
    tree_ids = list(range(init_state.n_trees))
    new_leaf_vals = sampler.tree_prior.resample_leaf_vals(
        init_state,
        data_y=sampler.data.y,
        tree_ids=tree_ids,
    )
    init_state.update_leaf_vals(tree_ids, new_leaf_vals)
    return init_state


class TemperatureSchedule:

    def __init__(self, temp_schedule: Callable[[int], int] = lambda x: 1):
        self.temp_schedule = temp_schedule
    
    def __call__(self, t):
        return self.temp_schedule(t)
    
class Sampler(ABC):
    """
    Base class for the BART sampler.
    """
    def __init__(self, prior, proposal_probs: dict,  
                 generator : np.random.Generator, temp_schedule: TemperatureSchedule = TemperatureSchedule(),
                 tol: int = 100):
        """
        Initialize the sampler with the given parameters.

        Parameters:
            prior: The prior distribution.
            proposal_probs (dict): A dictionary containing proposal probabilities.
            generator (np.random.Generator): A random number generator.
            temp_schedule (TemperatureSchedule): Temperature schedule for the sampler.

        Attributes:
            data: Placeholder for data, initially set to None.
            prior: The prior distribution.
            n_iter: Number of iterations, initially set to None.
            proposals (dict): A dictionary containing proposal probabilities.
            temp_schedule (TemperatureSchedule): Temperature schedule for the sampler.
            trace (list): A list to store the trace of the sampling process.
            generator (np.random.Generator): A random number generator.
        """
        self._data : Optional[Dataset] = None
        self.prior = prior

        self.tree_prior = prior.tree_prior
        self.likelihood = prior.likelihood
        self.tol = tol

        self.n_iter = None
        self.proposals = proposal_probs
        self.temp_schedule = temp_schedule
        self.trace = []
        self.generator = generator
        # create cache for moves
        self.moves_str_cache = None
        # current move cache iterator
        self.moves_cache_iterator = None

        # --- Add move statistics ---
        self.move_selected_counts = {k: 0 for k in self.proposals}
        self.move_success_counts = {k: 0 for k in self.proposals}
        self.move_accepted_counts = {k: 0 for k in self.proposals}

        self.accepted_moves_logmh = [] # log MH ratios of accepted moves

        # Stored trace states keep each tree's per-row outputs (`evals`) unless
        # a subclass turns this off; the forest-level `cache` is kept either way.
        self.trace_keeps_tree_outputs = True

    @property
    def data(self) -> Dataset:
        assert self._data, "Data has not been added yet."
        return self._data
    
    def add_data(self, data : Dataset):
        """
        Adds data to the sampler.

        Parameters:
        data (Dataset): The data to be added to the sampler.
        """
        self._data = data

    def add_thresholds(self, thresholds):
        self.possible_thresholds = thresholds
        
    def clear_last_cache(self):
        '''
        This method clears the cache of the last trace in the sampler.
        '''
        if len(self.trace) > 0:
            self.trace[-1].clear_cache()
        
    def run(self, n_iter: int, progress_bar: bool = True, quietly: bool = False, current: Parameters | list[Parameters] | None = None, n_skip: int = 0):
        """
        Run the sampler for a specified number of iterations from `current` or a fresh start.

        Parameters:
        n_iter (int): The number of iterations to run the sampler.
        """
        if quietly:
            progress_bar = False

        # Determine the actual starting state for this MCMC run
        if current is not None:
            current_state = current
        elif self.trace:
            current_state = self.trace[0]
        else:
            current_state = self.get_init_state()
        
        self.trace = []
        self.n_iter = n_iter

        if n_skip == 0:
            self.trace.append(current_state) # Add initial state to trace

        iterator = tqdm(range(n_iter), desc="Iterations") if progress_bar else range(n_iter)

        for iter in iterator:
            if not progress_bar and iter % 10 == 0 and not quietly:
                print(f"Running iteration {iter}/{n_iter}")
            
            temp = self.temp_schedule(iter)
            backup_current = None
            if iter >= n_skip:
                # backup_current is a cache-free copy of current_state (the input to this iteration), which equals the previous iteration's output. 
                # We keep it to replace the last trace without caches before appending the new state from this iteration.
                if isinstance(current_state, list):
                    # If current is a list (e.g., in LogisticSampler), copy each category
                    backup_current = [c.copy(copy_cache=False) for c in current_state]
                elif isinstance(current_state, Parameters):
                    backup_current = current_state.copy(copy_cache=False)
                    if not self.trace_keeps_tree_outputs:
                        for tree in backup_current.trees:
                            tree.evals = None
                else:
                    raise ValueError("Invalid current state type")

            current_state = self.one_iter(current_state, temp, return_trace=False)
            
            if iter >= n_skip:
                if len(self.trace) > 0:
                    # Replace last trace element with the cache-free copy of the previous iteration's output.
                    self.trace[-1] = backup_current
                self.trace.append(current_state)
        
        return self.trace
    
    def sample_move(self):
        """
        Samples a move based on the proposal probabilities.

        This method selects a move from the proposals dictionary, where the keys
        are the possible moves and the values are the corresponding probabilities.
        It uses the generator's choice method to randomly select a move according
        to these probabilities.

        Returns:
            A tuple of (move_str, move_cls) where move_str is the move name and
            move_cls is the corresponding class from all_moves.
        """
        if self.moves_str_cache is None or self.moves_cache_iterator is None:
            moves = list(self.proposals.keys())
            move_probs = list(self.proposals.values())
            # Cache a batch of move names (strings)
            self.moves_str_cache = [m for m in self.generator.choice(moves, size=100, p=move_probs)]
            self.moves_cache_iterator = 0
        move_str = self.moves_str_cache[self.moves_cache_iterator]
        self.moves_cache_iterator += 1
        if self.moves_cache_iterator >= len(self.moves_str_cache):
            self.moves_str_cache = None
        move_cls = all_moves[move_str]
        return move_str, move_cls
    
    def log_mh_ratio(self, move : Move, temp, move_key: str, data_y = None, marginalize : bool=False):
        """Calculate total log Metropolis-Hastings ratio with proposal-probability correction."""
        data_y = self.data.y if data_y is None else data_y
        return self.tree_prior.trees_log_prior_ratio(move) + \
            self.likelihood.trees_log_marginal_lkhd_ratio(move, data_y, marginalize, temp=temp) + \
            move.log_tran_ratio + \
            np.log(self.proposals[contrary_moves[move_key]]) - np.log(self.proposals[move_key])

    def total_log_full_lkhd(
        self,
        state: Parameters | None = None,
        data_y=None,
    ) -> float:
        """
        Return total (untempered) full likelihood for a regression BART state.

        This uses the current complete state (tree structures + leaf values + sigma2)
        and does not marginalize over leaf parameters.
        """
        if state is None:
            if not self.trace:
                raise ValueError("No available state in trace. Provide state explicitly.")
            state = self.trace[-1]

        if not isinstance(state, Parameters):
            raise TypeError("total_log_full_lkhd currently supports Parameters states only.")

        data_y = self.data.y if data_y is None else data_y
        return float(self.likelihood.total_log_full_lkhd(state, data_y))

    def pt_swap_log_accept_ratio(
        self,
        state_a: Parameters,
        temp_a: float,
        state_b: Parameters,
        temp_b: float,
        data_y=None,
        force_recompute: bool = False,
    ) -> float:
        """
        Compute PT swap log acceptance ratio between two regression-BART states.

        Acceptance uses likelihood tempering:
            log alpha = (1/temp_a - 1/temp_b) * (L_b - L_a)
        where L is the untempered full (uncollapsed) log likelihood.
        """
        data_y = self.data.y if data_y is None else data_y
        _ = force_recompute  # Reserved for API compatibility.
        log_lkhd_a = self.total_log_full_lkhd(
            state=state_a,
            data_y=data_y,
        )
        log_lkhd_b = self.total_log_full_lkhd(
            state=state_b,
            data_y=data_y,
        )
        return (1.0 / temp_a - 1.0 / temp_b) * (log_lkhd_b - log_lkhd_a)
    
    @abstractmethod
    def get_init_state(self) -> Any:
        """
        Retrieve the initial state for the sampler.

        This method should be overridden by subclasses to provide the specific
        initial state required for the sampling process.

        Returns:
            The initial state for the sampler.
        """
        pass

    @abstractmethod
    def one_iter(self, current, temp, return_trace=False) -> Any:
        """
        Perform one iteration of the sampler.
        """
        pass

    def continue_run(self, additional_iters, new_data=None, quietly=False, last_state=None):
            """
            Continue sampling with updated data from a previous state.

            Parameters:
                additional_iters: Number of additional iterations
                new_data: Updated dataset (if None, uses existing data)
                quietly: Whether to suppress output
                last_state: Last state from previous run (if None, uses last state in trace)

            Returns:
                New trace segment
            """
            # Get last state
            if last_state is None:
                if hasattr(self, 'trace') and self.trace:
                    last_state = self.trace[-1]
                else:
                    raise ValueError("No last_state provided and no trace available")

            # Update parameter state with any new data points if needed
            if new_data is not None:
                old_n = self.data.n
                new_n = new_data.n
                
                self.add_data(new_data)

                if new_n > old_n:
                    # new_X = new_data.X[old_n:]
                    if hasattr(new_data, 'Z'): # check if treatment assignments are available, e.g. for BCFDataset
                        raise NotImplementedError("Adding new data with treatment assignments (Z) has a changed interface and should be handled before using.")
                        new_z = new_data.Z[old_n:]
                        current_state = last_state.add_data_points(new_X, new_z)
                    elif isinstance(last_state, list):
                        # If last_state is a list (e.g., in LogisticSampler), handle each category
                        current_state = []
                        for i, state in enumerate(last_state):
                            current_state.append(state.update_data(new_data.X))
                    else: # Default case for Parameters
                        current_state = last_state.update_data(new_data.X)
                else: # No new data, just continue from last state
                    current_state = last_state
            else: # No new data, just continue from last state
                current_state = last_state

            # Run sampler for additional iterations
            return self.run(additional_iters, quietly=quietly, current=current_state)

class DefaultSampler(Sampler):
    """
    Default implementation of the BART sampler.
    """
    def __init__(
        self,
        prior: ComprehensivePrior,
        proposal_probs: dict,
        generator: np.random.Generator,
        temp_schedule=TemperatureSchedule(),
        tol: int = 100,
        init_trees: Optional[list[Tree]] = None  # NEW
    ):
        """
        Default implementation of the BART sampler.
        Accepts an optional list of pre-initialized trees without changing default behavior.
        """
        # preserve original default proposal behavior
        if proposal_probs is None:
            proposal_probs = {"grow": 0.5, "prune": 0.5}

        # original prior unpacking
        self.global_prior = prior.global_prior

        # initialize base sampler
        super().__init__(prior, proposal_probs, generator, temp_schedule, tol)

        # store seed forest for XGBoost init
        self.init_trees = init_trees

    def get_init_state(self) -> Parameters:
        """
        Retrieve the initial state for the sampler.
        If init_trees was provided, copy up to n_trees of them and
        pad the rest with fresh stumps; otherwise build all new stumps.
        """
        if self.data is None:
            raise AttributeError("Need data before running sampler.")
        N = self.tree_prior.n_trees

        if self.init_trees is not None:
            provided = len(self.init_trees)
            # Copy up to N of the provided trees
            trees = [t.copy() for t in self.init_trees[:N]]
            # Pad with fresh stumps if fewer than N
            if provided < N:
                trees += [Tree.new(self.data.X) for _ in range(N - provided)]
        else:
            trees = [Tree.new(self.data.X) for _ in range(N)]

        global_params = self.global_prior.init_global_params(self.data)
        init_state = Parameters(trees, global_params)
        if self.init_trees is not None:
            init_state = _resample_init_tree_leaf_vals(self, init_state)
        return init_state
    
    def one_iter(self, current, temp, return_trace=False):
        """
        Perform one iteration of the sampler.
        """
        iter_current = current#.copy() # First make a copy
        iter_trace = [(0, iter_current)]
        accepted_moves_this_iter = [] # To store accepted moves in this iteration
        for k in range(self.tree_prior.n_trees):
            move_key, move_cls = self.sample_move()
            self.move_selected_counts[move_key] += 1
            move = move_cls(
                iter_current, [k], possible_thresholds=self.possible_thresholds, tol=self.tol
              )
            if move.propose(self.generator): # Check if a valid move was proposed
                self.move_success_counts[move_key] += 1
                Z = self.generator.uniform(0, 1)
                marginalize = getattr(self, 'marginalize', False)
                log_mh = self.log_mh_ratio(move, temp, move_key=move_key, marginalize=marginalize)
                if np.log(Z) < log_mh:
                    self.move_accepted_counts[move_key] += 1
                    accepted_moves_this_iter.append((move_key, log_mh))
                    new_leaf_vals = self.tree_prior.resample_leaf_vals(
                        move.proposed,
                        data_y=self.data.y,
                        tree_ids=[k],
                        temp=temp,
                    )
                    move.proposed.update_leaf_vals([k], new_leaf_vals)
                    iter_current = move.proposed
                    if return_trace:
                        iter_trace.append((k+1, move.proposed))
        self.accepted_moves_logmh.append(accepted_moves_this_iter)
        iter_current.global_params = self.global_prior.resample_global_params(
            iter_current,
            data_y=self.data.y,
            temp=temp,
        )
        if return_trace:
            return iter_trace
        else:
            del iter_trace
            return iter_current
    
class ProbitSampler(Sampler):
    """
    Probit sampler for binary BART.
    """
    def __init__(self, prior : ProbitPrior, proposal_probs: dict,
                 generator : np.random.Generator, temp_schedule=TemperatureSchedule(), tol=100):
        if proposal_probs is None:
            proposal_probs = {"grow" : 0.5,
                              "prune" : 0.5}
        super().__init__(prior, proposal_probs, generator, temp_schedule, tol)

    def get_init_state(self) -> Parameters:
        """
        Retrieve the initial state for the sampler.

        Returns:
            The initial state for the sampler.
        """
        if self.data is None:
            raise AttributeError("Need data before running sampler.")
        trees = [Tree.new(self.data.X) for _ in range(self.tree_prior.n_trees)]
        init_state = Parameters(trees, {"eps_sigma2": 1})
        return init_state
    
    def __sample_Z(self, y, Gx):
        Z = np.empty_like(Gx)

        mask1 = (y == 1)
        mask0 = ~mask1

        # For Y_i = 1: Z_i ~ TruncNormal(Gx[i], 1, lower=0, upper=inf)
        if np.any(mask1):
            a1 = (0 - Gx[mask1]) / 1
            b1 = np.full_like(a1, np.inf)
            Z[mask1] = truncnorm.rvs(a1, b1, loc=Gx[mask1], scale=1, random_state=self.generator)

        # For Y_i = 0: Z_i ~ TruncNormal(Gx[i], 1, lower=-inf, upper=0)
        if np.any(mask0):
            a0 = np.full_like(Gx[mask0], -np.inf)
            b0 = (0 - Gx[mask0]) / 1
            Z[mask0] = truncnorm.rvs(a0, b0, loc=Gx[mask0], scale=1, random_state=self.generator)

        return Z

    def one_iter(self, current, temp, return_trace=False):
        """
        Perform one iteration of the sampler.
        """
        iter_current : Parameters = current.copy() # First make a copy
        iter_trace = [(0, iter_current)]
        
        # sample latents Z
        latents = self.__sample_Z(self.data.y, iter_current.evaluate())
        
        for k in range(self.tree_prior.n_trees):
            move_str, move_cls = self.sample_move()
            self.move_selected_counts[move_str] += 1
            move = move_cls(
                iter_current, [k], possible_thresholds=self.possible_thresholds, tol=self.tol
                )
            if move.propose(self.generator): # Check if a valid move was proposed
                self.move_success_counts[move_str] += 1
                Z = self.generator.uniform(0, 1)
                if np.log(Z) < self.log_mh_ratio(move, temp, move_key=move_str, data_y=latents):
                    self.move_accepted_counts[move_str] += 1
                    new_leaf_vals = self.tree_prior.resample_leaf_vals(move.proposed, data_y = latents, tree_ids = [k])
                    move.proposed.update_leaf_vals([k], new_leaf_vals)
                    iter_current = move.proposed
                    if return_trace:
                        iter_trace.append((k+1, move.proposed))
        
        if return_trace:
            return iter_trace
        else:
            del iter_trace
            return iter_current
        
class MultiSampler(Sampler):
    """
    Multiple-try Metropolis Hastings.
    """
    def __init__(self, prior : ComprehensivePrior, proposal_probs: dict,
                 generator : np.random.Generator, temp_schedule=TemperatureSchedule(), tol=1, 
                 multi_tries: Union[int, list[int]] = 10, init_trees: Optional[list[Tree]] = None):
        self.tol = tol
        self.init_trees = init_trees
        if proposal_probs is None:
            proposal_probs = {"grow" : 0.5,
                              "prune" : 0.5}
        self.tree_prior = prior.tree_prior
        self.global_prior = prior.global_prior
        self.likelihood = prior.likelihood
        self.multi_tries = multi_tries
        super().__init__(prior, proposal_probs, generator, temp_schedule, tol)

    def get_init_state(self) -> Parameters:
        """
        Retrieve the initial state for the sampler.

        Returns:
            The initial state for the sampler.
        """
        if self.data is None:
            raise AttributeError("Need data before running sampler.")
        N = self.tree_prior.n_trees

        if self.init_trees is not None:
            provided = len(self.init_trees)
            # Copy up to N of the provided trees
            trees = [t.copy() for t in self.init_trees[:N]]
            # Pad with fresh stumps if fewer than N
            if provided < N:
                trees += [Tree.new(self.data.X) for _ in range(N - provided)]
        else:
            trees = [Tree.new(self.data.X) for _ in range(N)]
        global_params = self.global_prior.init_global_params(self.data)
        init_state = Parameters(trees, global_params)
        if self.init_trees is not None:
            init_state = _resample_init_tree_leaf_vals(self, init_state)
        return init_state
    
    def log_mh_ratio(self, move : Move, temp, data_y = None, marginalize : bool=False):
        """Calculate total log Metropolis-Hastings ratio"""
        return move.log_tran_ratio # Already considers prior and likelihood in move.py

    def one_iter(self, current, temp, return_trace=False):
        """
        Perform one iteration of the sampler.
        """
        iter_current = current.copy() # First make a copy
        iter_trace = [(0, iter_current)]
        accepted_moves_this_iter = [] # To store accepted moves in this iteration
        for k in range(self.tree_prior.n_trees):
            move_key, move_cls = self.sample_move()
            self.move_selected_counts[move_key] += 1
            move = move_cls(
                iter_current, [k], possible_thresholds=self.possible_thresholds, tol=self.tol,
                likelihood=self.likelihood, tree_prior=self.tree_prior, data_y=self.data.y,
                n_samples_list=self.multi_tries, temp=temp
            )
            if move.propose(self.generator): # Check if a valid move was proposed
                self.move_success_counts[move_key] += 1
                Z = self.generator.uniform(0, 1)
                log_mh = self.log_mh_ratio(move, temp)
                if np.log(Z) < log_mh: # Already consider prior and likelihood in move
                    self.move_accepted_counts[move_key] += 1
                    accepted_moves_this_iter.append((move_key, log_mh))
                    new_leaf_vals = self.tree_prior.resample_leaf_vals(
                        move.proposed,
                        data_y=self.data.y,
                        tree_ids=[k],
                        temp=temp,
                    )
                    move.proposed.update_leaf_vals([k], new_leaf_vals)
                    iter_current = move.proposed
                    if return_trace:
                        iter_trace.append((k+1, move.proposed))
        self.accepted_moves_logmh.append(accepted_moves_this_iter)
        iter_current.global_params = self.global_prior.resample_global_params(
            iter_current,
            data_y=self.data.y,
            temp=temp,
        )
        if return_trace:
            return iter_trace
        else:
            del iter_trace
            return iter_current
    
    
class PGSampler(DefaultSampler):
    """
    Particle Gibbs sampler (Lakshminarayanan, Roy and Teh, 2015).

    Each tree is redrawn whole by a conditional SMC run with `n_particles`
    particles, one of which replays the current tree (see `pg_kernels`); its
    leaf values are then drawn from their conditional, and the sweep ends with
    the Default update of the global parameters. It targets the same posterior
    as `DefaultSampler`.

    `proposal` picks how a particle decides a node: "optimal" draws the
    decision from its conditional given the residual (the one-step optimal
    proposal of Lakshminarayanan, Roy and Teh, 2013), "prior" from the tree
    prior (the bootstrap proposal of the 2015 paper).
    """
    def __init__(
        self,
        prior: ComprehensivePrior,
        generator: np.random.Generator,
        temp_schedule=TemperatureSchedule(),
        n_particles: int = 10,
        max_stages: int = 5000,
        init_trees: Optional[list[Tree]] = None,
        proposal: str = "optimal",
    ):
        if n_particles < 1:
            raise ValueError("n_particles must be at least 1")
        if proposal not in ("optimal", "prior"):
            raise ValueError("proposal must be 'optimal' or 'prior'")
        # The single "pg" entry keeps the move statistics: selected counts
        # tree updates, accepted counts those that changed the tree.
        super().__init__(prior, {"pg": 1.0}, generator, temp_schedule, tol=1, init_trees=init_trees)
        self.n_particles = int(n_particles)
        self.max_stages = int(max_stages)
        self.proposal = proposal
        # Every sweep redraws the leaves of every tree, so every tree gets a new
        # `evals` array; keeping them in the trace costs n_trees * N floats per
        # stored state (15 GB for 10^4 draws of Superconduct).
        self.trace_keeps_tree_outputs = False
        self.reference_selected_count = 0
        self.stages_count = 0
        self.changed_per_iter = []

    def add_data(self, data: Dataset):
        super().add_data(data)
        self._XT = np.ascontiguousarray(data.X.T)

    def add_thresholds(self, thresholds):
        super().add_thresholds(thresholds)
        float_dtype = self.data.X.dtype
        grids = [np.asarray(thresholds[v], dtype=float_dtype) for v in range(len(thresholds))]
        self._thr_len = np.array([len(g) for g in grids], dtype=np.int64)
        self._thr_start = np.zeros(len(grids), dtype=np.int64)
        np.cumsum(self._thr_len[:-1], out=self._thr_start[1:])
        self._thr_vals = np.concatenate(grids)
        # XB[i, v]: first grid index j with X[i, v] <= grid_v[j], so row i
        # goes left of threshold j exactly when XB[i, v] <= j. Repeated
        # thresholds are allowed. Row-major, so one pass over a node's rows
        # bins every variable.
        if self.proposal == "optimal":
            for g in grids:
                if np.any(np.diff(g) < 0):
                    raise ValueError("threshold grids must be sorted")
            self._XB = np.ascontiguousarray(np.stack(
                [np.searchsorted(g, self._XT[v], side="left") for v, g in enumerate(grids)], axis=1
            ).astype(np.int32))
        else:
            self._XB = np.empty((0, 0), dtype=np.int32)

    def one_iter(self, current, temp, return_trace=False):
        """
        Perform one iteration of the sampler.
        """
        from .pg_kernels import pg_tree_csmc

        iter_current = current.copy()
        iter_trace = [(0, iter_current)]
        sigma2_t = float(temp * iter_current.global_params["eps_sigma2"][0])
        s_cumsum = iter_current.global_params.get("s_cumsum", None)
        var_cumsum = np.empty(0, dtype=np.float64) if s_cumsum is None else np.asarray(s_cumsum, dtype=np.float64)
        log_alpha = float(np.log(self.tree_prior.alpha))
        n_changed = 0
        for k in range(self.tree_prior.n_trees):
            old = iter_current.trees[k]
            resid = self.data.y - iter_current.evaluate(all_except=[k])
            vars_, thresholds, n, leaf_ids, selected, changed, n_stages = pg_tree_csmc(
                self._XT, resid, sigma2_t, float(self.tree_prior.f_sigma2),
                log_alpha, float(self.tree_prior.beta), bool(self.tree_prior.quick_decay),
                var_cumsum, self._thr_vals, self._thr_start, self._thr_len,
                old.vars.astype(np.int64), old.thresholds.astype(self._thr_vals.dtype),
                self.n_particles, self.max_stages, int(self.generator.integers(0, 2**31 - 1)),
                self.proposal == "optimal", self._XB,
            )
            # Keep the old tree's outputs as `evals`, so update_leaf_vals
            # moves the forest cache by the difference.
            new_tree = Tree(
                old.dataX, vars_.astype(old.vars.dtype), thresholds,
                np.full(len(vars_), np.nan, dtype=old.leaf_vals.dtype),
                n, leaf_ids, old.evals,
            )
            iter_current.trees[k] = new_tree
            new_leaf_vals = self.tree_prior.resample_leaf_vals(
                iter_current,
                data_y=self.data.y,
                tree_ids=[k],
                temp=temp,
            )
            iter_current.update_leaf_vals([k], new_leaf_vals)
            self.move_selected_counts["pg"] += 1
            self.move_success_counts["pg"] += 1
            self.reference_selected_count += int(selected == 0)
            self.stages_count += int(n_stages)
            if changed:
                self.move_accepted_counts["pg"] += 1
                n_changed += 1
            if return_trace:
                iter_trace.append((k+1, iter_current.copy()))
        self.changed_per_iter.append(n_changed)
        iter_current.global_params = self.global_prior.resample_global_params(
            iter_current,
            data_y=self.data.y,
            temp=temp,
        )
        if return_trace:
            return iter_trace
        else:
            del iter_trace
            return iter_current


class GPBlockPGSampler(PGSampler):
    """
    Block Particle Gibbs: each sweep splits a fresh random permutation of the
    trees into blocks of `block_size` and redraws every block jointly by one
    conditional SMC run (`gp_block_pg.BlockCSMC`), then draws the block's leaf
    values jointly from their conditional. With `guide=True` the trees of the
    block not yet built are stood in for by a Gaussian process approximation
    of their prior (GP-guided block PG); with `guide=False` they contribute
    nothing (plain block PG). `order="interleaved"` (no guide) builds the
    block's trees together, breadth-first across the forest, instead of one
    after another. Same posterior as `DefaultSampler`.
    """
    def __init__(
        self,
        prior: ComprehensivePrior,
        generator: np.random.Generator,
        temp_schedule=TemperatureSchedule(),
        block_size: int = 5,
        n_particles: int = 32,
        guide: bool = True,
        ess_frac: float = 0.5,
        guide_seed: int = 271828,
        init_trees: Optional[list[Tree]] = None,
        order: str = "treewise",
    ):
        super().__init__(prior, generator, temp_schedule, n_particles=n_particles,
                         init_trees=init_trees, proposal="optimal")
        if order == "interleaved" and guide:
            raise ValueError("interleaved order has no GP guide")
        self.order = order
        if prior.tree_prior.n_trees % block_size:
            raise ValueError("block_size must divide the number of trees")
        self.block_size = int(block_size)
        self.use_guide = bool(guide)
        self.ess_frac = float(ess_frac)
        self.guide_seed = int(guide_seed)
        self.guide = None
        self._csmc = None
        self.block_diagnostics = []

    def _setup(self, var_cumsum):
        from .gp_block_pg import BlockCSMC, build_guide
        p = self._XB.shape[1]
        log_s = np.full(p, -np.inf)
        prev = 0.0
        for v in range(p):
            if self._thr_len[v] == 0:
                continue
            if len(var_cumsum) == 0:
                log_s[v] = -np.log(p) - np.log(self._thr_len[v])
            else:
                mass = var_cumsum[v] - (var_cumsum[v - 1] if v else 0.0)
                if mass > 0:
                    log_s[v] = np.log(mass / var_cumsum[-1]) - np.log(self._thr_len[v])
        if self.use_guide and self.guide is None:
            self.guide = build_guide(self._XB, self._thr_len, var_cumsum, self.tree_prior.alpha,
                                     self.tree_prior.beta, self.tree_prior.quick_decay,
                                     seed=self.guide_seed)
        self._csmc = BlockCSMC(self._XB, self._thr_vals, self._thr_start, self._thr_len, log_s,
                               self.tree_prior.alpha, self.tree_prior.beta, self.tree_prior.quick_decay,
                               guide=self.guide, n_particles=self.n_particles, ess_frac=self.ess_frac,
                               order=self.order)

    def one_iter(self, current, temp, return_trace=False):
        from .gp_block_pg import joint_leaf_draw, tree_to_heap

        iter_current = current.copy()
        iter_trace = [(0, iter_current)]
        sigma2_t = float(temp * iter_current.global_params["eps_sigma2"][0])
        s_cumsum = iter_current.global_params.get("s_cumsum", None)
        var_cumsum = np.empty(0) if s_cumsum is None else np.asarray(s_cumsum, dtype=np.float64)
        if self._csmc is None or len(var_cumsum):
            self._setup(var_cumsum)
        tau = float(self.tree_prior.f_sigma2)
        m = self.tree_prior.n_trees
        perm = self.generator.permutation(m)
        n_changed = 0
        for start in range(0, m, self.block_size):
            labels = [int(k) for k in perm[start:start + self.block_size]]
            resid = self.data.y - iter_current.evaluate(all_except=labels)
            old = [iter_current.trees[k] for k in labels]
            ref = [(t.vars.astype(np.int64), t.thresholds) for t in old]
            state, diag = self._csmc.run(resid, sigma2_t, tau, ref, self.generator)
            leaf_vals = joint_leaf_draw(state, resid, sigma2_t, tau, self.generator)
            changed = root_changed = 0
            for tree, k, o in zip(state.trees, labels, old):
                vars_, thr, n, leaf_ids = tree_to_heap(tree, self.data.X.shape[0], self._thr_vals.dtype)
                same = (len(tree.split) == int(np.sum(o.vars >= 0))
                        and all(h < len(o.vars) and o.vars[h] == v and o.thresholds[h] == t
                                for h, (v, t) in tree.split.items()))
                changed += not same
                root_changed += not ((o.vars[0] == -1 and 0 not in tree.split)
                                     or (0 in tree.split and o.vars[0] == tree.split[0][0]
                                         and o.thresholds[0] == tree.split[0][1]))
                iter_current.trees[k] = Tree(
                    o.dataX, vars_.astype(o.vars.dtype), thr.astype(o.thresholds.dtype),
                    np.full(len(vars_), np.nan, dtype=o.leaf_vals.dtype), n, leaf_ids, o.evals)
            iter_current.update_leaf_vals(labels, leaf_vals.astype(old[0].leaf_vals.dtype))
            diag["changed"] = changed
            diag["root_changed"] = root_changed
            self.block_diagnostics.append(diag)
            n_changed += changed
            self.move_selected_counts["pg"] += len(labels)
            self.move_success_counts["pg"] += len(labels)
            self.move_accepted_counts["pg"] += changed
            self.reference_selected_count += int(diag["selected_ref"])
            self.stages_count += int(diag["stages"])
            if return_trace:
                iter_trace.append((start + 1, iter_current.copy()))
        self.changed_per_iter.append(n_changed)
        iter_current.global_params = self.global_prior.resample_global_params(
            iter_current,
            data_y=self.data.y,
            temp=temp,
        )
        if return_trace:
            return iter_trace
        del iter_trace
        return iter_current


class LogisticSampler(Sampler):
    """
    Logistic sampler for BART.
    """
    def __init__(self, prior : LogisticPrior, proposal_probs: dict,
                 generator : np.random.Generator, temp_schedule=TemperatureSchedule(), tol=100):
        if proposal_probs is None:
            proposal_probs = {"grow" : 0.5,
                              "prune" : 0.5}
        self.n_i = None
        super().__init__(prior, proposal_probs, generator, temp_schedule, tol)
    
    @property
    def n_categories(self) -> int:
        """
        Get the number of categories for the sampler.
        """
        if not hasattr(self, '_n_cat'):
            raise AttributeError("Number of categories has not been set.")
        return self._n_cat
    @n_categories.setter
    def n_categories(self, n_cat: int):
        """
        Set the number of categories for the sampler.
        """
        if n_cat < 2:
            raise ValueError("Number of categories must be at least 2.")
        self._n_cat = n_cat

    def add_data(self, data: Dataset):
        """
        Adds data to the sampler and initializes the number of observations per category.

        Parameters:
        data (Dataset): The data to be added to the sampler.
        """
        super().add_data(data)
        self.n_i = np.zeros(self.data.X.shape[0], dtype=int)
        for category in range(self.n_categories):
            self.n_i += (self.data.y == category)
        self.is_exp = np.all(self.n_i == 1)
        
    def get_init_state(self) -> list[Parameters]:
        """
        Retrieve the initial state for the sampler.

        Returns:
            The initial state for the sampler.
        """
        if self.data is None:
            raise AttributeError("Need data before running sampler.")
        init_state = []
        for category in range(self.n_categories):
            trees = [Tree.new(self.data.X) for _ in range(self.prior.tree_prior.n_trees)]
            init_state.append(
                Parameters(trees, {"eps_sigma2": 1})
            )
        return init_state
        
    def __sample_phi(self, sumFx):
        # for every i
        # phi | y ~ Gamma(n, sumFx)
        # sumFx = f^{(0)}(x_i) + f^{(1)}(x_i) is rate parameter
        # n_i is the number of observation for each x_i
        if np.any(sumFx <= 0):
            raise ValueError("All sumFx must be strictly positive.")
        # Exponential should be faster than gamma (marginal speed gain, ~1%)
        if self.is_exp:
            phis = self.generator.exponential(scale=1.0/sumFx)
        else:
            from scipy.stats import gamma
            phis = gamma.rvs(a=self.n_i,
                 scale=1.0/sumFx,
                 random_state=self.generator)
        return phis

    def clear_last_cache(self):
        """
        This method clears the cache of the last trace in the sampler.
        """
        if len(self.trace) > 0:
            for category in range(self.n_categories):
                # Clear cache for each category's parameters
                self.trace[-1][category].clear_cache()
    
    def one_iter(self, current, temp, return_trace=False):
        """
        Perform one iteration of the sampler.
        """
        # First make a copy
        iter_current : list[Parameters] = []
        for category in range(self.n_categories):
            iter_current.append(current[category].copy())
        
        iter_trace = []
        for j in range(self.n_categories):
            iter_trace.append([(0, iter_current[j])])
        
        # sample latents phi
        all_sumGx = np.stack([iter_current[j].evaluate() 
                      for j in range(self.n_categories)],
                     axis=0)  # (n_categories, n_samples)
        Fx = np.exp(all_sumGx)  
        sumFx = Fx.sum(axis=0)  
        latents = self.__sample_phi(sumFx)
        
        self.prior.set_latents(latents)
                    
        for category in range(self.n_categories):
            for h in range(self.tree_prior.n_trees):
                move_str, move_cls = self.sample_move()
                self.move_selected_counts[move_str] += 1
                move = move_cls(
                    iter_current[category], [h], possible_thresholds=self.possible_thresholds, tol=self.tol
                )
                if move.propose(self.generator):  # Check if a valid move was proposed
                    self.move_success_counts[move_str] += 1
                    yi_match = (self.data.y == category)
                    Z = self.generator.uniform(0, 1)
                    if np.log(Z) < self.log_mh_ratio(move, temp=temp, data_y=yi_match, move_key=move_str):
                        self.move_accepted_counts[move_str] += 1
                        new_leaf_vals = self.tree_prior.resample_leaf_vals(move.proposed, data_y=yi_match, tree_ids=[h])
                        move.proposed.update_leaf_vals([h], new_leaf_vals)
                        iter_current[category] = move.proposed
                        if return_trace:
                            iter_trace[category].append((h+1, move.proposed))

        if return_trace:
            return iter_trace
        else:
            del iter_trace
            return iter_current

all_samplers = {"default" : DefaultSampler, "multi": MultiSampler, "pg": PGSampler, "binary": ProbitSampler, "logistic": LogisticSampler}

default_proposal_probs = {"grow" : 0.25,
                          "prune" : 0.25,
                          "change" : 0.4,
                          "swap" : 0.1}

mtmh_proposal_probs = {"multi_grow" : 0.25,
                       "multi_prune" : 0.25,
                       "multi_change" : 0.4,
                       "multi_swap" : 0.1}
