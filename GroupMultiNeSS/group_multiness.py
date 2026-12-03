import numpy as np
from typing import List, Optional, Union
from collections import Counter
from functools import partial
from joblib import Parallel, delayed
from warnings import warn

from .multiness import BaseMultiNeSS, BaseMultiNeSSRefined, BaseMultiNeSSRefinedCV, BaseOracleMultiNeSS
from .base import BaseRefitting
from .utils import if_scalar_or_given_length_array, fill_diagonals, \
    soft_thresholding_operator, hard_thresholding_operator


class BaseGroupMultiNeSS(BaseMultiNeSS):
    """
    Base class for group-structured MultiNeSS models.

    Handles shared, group-specific, and individual latent spaces for network layers.

    Parameters
    ----------
    group_indices : List[int]
        List of group assignments for each network layer.
    edge_distrib : str, default='normal'
        Distribution of edges ('normal', 'bernoulli', or 'poisson').
    loops_allowed : bool, default=True
        Whether self-loops are allowed in the network.
    """

    def __init__(self, group_indices: List[int],
                 edge_distrib: str = "normal",
                 loops_allowed: bool = True):
        """Initialize BaseGroupMultiNeSS without fitting parameter matrices.

        Parameters
        ----------
        group_indices : list of int
            Zero-based group assignment for each input layer; labels must span 0..K-1.
        edge_distrib : str, optional
            Edge distribution: 'normal', 'bernoulli', or 'poisson'.
        loops_allowed : bool, optional
            Whether diagonal entries contribute to fitting and expected adjacency.
        """
        super().__init__(edge_distrib=edge_distrib, loops_allowed=loops_allowed)
        self.group_indices = np.asarray(group_indices, dtype=int)

    def compute_latent_spaces(self):
        """
        Compute the full latent space by summing shared, group-specific, and individual components.

        Returns
        -------
        np.ndarray
            The combined latent space matrix.
        """
        ls = self.get_shared_latent_space() + self.get_group_latent_spaces()[self.group_indices] + \
            self.get_individual_latent_spaces()
        if not self.loops_allowed:
            fill_diagonals(ls, val=0., inplace=True)
        return ls

    def get_shared_latent_space(self):
        """
        Get the shared latent space.

        Returns
        -------
        np.ndarray
            Shared component matrix.
        """
        return self.get_all_fitted_matrices()[0]

    def get_group_latent_spaces(self):
        """
        Get the group-specific latent spaces.

        Returns
        -------
        np.ndarray
            Group component matrices.
        """
        return self.get_all_fitted_matrices()[1: self.n_groups_ + 1]

    def get_individual_latent_spaces(self):
        """
        Get the individual latent spaces.

        Returns
        -------
        np.ndarray
            Individual component matrices.
        """
        return self.get_all_fitted_matrices()[self.n_groups_ + 1:]

    def get_all_fitted_matrices_by_type(self):
        """
        Return all fitted matrices separated by type: shared, group, individual.

        Returns
        -------
        list
            List of matrices by type.
        """
        return [self.get_shared_latent_space(), self.get_group_latent_spaces(), self.get_individual_latent_spaces()]

    @staticmethod
    def _get_all_fitted_parameter_names():
        """
        Names of the fitted parameter groups.

        Returns
        -------
        list
            List of strings representing component types.
        """
        return ["Shared component", "Group components", "Individual components"]

    def _validate_input(self, As: Union[List[np.ndarray], np.ndarray]):
        """
        Validate input data and group assignments.

        Parameters
        ----------
        As : List[np.ndarray]
            List of network adjacency matrices.

        Returns
        -------
        np.ndarray
            Validated adjacency matrices.
        """
        if np.any([group_size == 1 for group_size in Counter(self.group_indices).values()]):
            warn("Group latent space is unidentifiable for groups of size 1.")
        self.unique_groups_ = np.sort(np.unique(self.group_indices))
        self.group_sizes_ = np.array([(self.group_indices == group).sum() for group in self.unique_groups_])
        self.n_groups_ = len(self.unique_groups_)
        assert np.all(np.sort(self.unique_groups_) == np.arange(len(self.unique_groups_))), \
            "Groups should be named from 0 to K-1, where K is the number of unique groups."
        As = super()._validate_input(As)
        assert len(self.group_indices) == len(As), "Length of group_indices should be equal to the number of layers"
        return As


class BaseGroupMultiNeSSRefined(BaseGroupMultiNeSS, BaseMultiNeSSRefined):
    """
    Refined group-structured MultiNeSS model.

    Inherits from BaseGroupMultiNeSS and BaseMultiNeSSRefined.
    Handles optimization over shared, group-specific, and individual components.

    Parameters
    ----------
    group_indices : List[int]
        List of group assignments for each network layer.
    edge_distrib : str, default='normal'
        Edge distribution.
    max_rank : int, optional
        Maximum rank for low-rank components.
    init_rank : int, optional
        Initial rank for low-rank components.
    sigmas : float, list, or np.ndarray, optional
        Noise standard deviation(s).
    loops_allowed : bool, default=True
        Whether self-loops are allowed.
    n_jobs : int, optional
        Number of parallel jobs for optimization.
    """

    def __init__(self, group_indices: List[int],
                 edge_distrib: str = "normal",
                 max_rank: Optional[int] = None, init_rank: Optional[int] = None,
                 sigmas: Optional[Union[float, List, np.ndarray]] = None,
                 loops_allowed: bool = True,
                 n_jobs: Optional[int] = None):
        """Initialize BaseGroupMultiNeSSRefined without fitting parameter matrices.

        Parameters
        ----------
        group_indices : list of int
            Zero-based group assignment for each input layer; labels must span 0..K-1.
        edge_distrib : str, optional
            Edge distribution: 'normal', 'bernoulli', or 'poisson'.
        max_rank : int or None, optional
            Maximum fitted component rank; None uses floor(sqrt(n_nodes)).
        init_rank : int or None, optional
            Initialization rank; None leaves averages untruncated.
        sigmas : float or array-like or None, optional
            Positive Gaussian noise standard deviations, broadcastable over layers and edges.
        loops_allowed : bool, optional
            Whether diagonal entries contribute to fitting and expected adjacency.
        n_jobs : int or None, optional
            Number of joblib threads for independent group descents.
        """
        BaseMultiNeSSRefined.__init__(self, edge_distrib=edge_distrib, loops_allowed=loops_allowed,
                                      max_rank=max_rank, init_rank=init_rank, sigmas=sigmas)
        self.group_indices = np.asarray(group_indices, dtype=int)
        self.n_jobs = n_jobs

    @property
    def n_fitted_matrices(self) -> int:
        """
        Total number of fitted matrices (shared + group + individual).

        Returns
        -------
        int
            Number of fitted matrices.
        """
        return 1 + self.n_layers_ + self.n_groups_

    def _get_group_dependent_matrix_indices(self, group) -> List:
        """
        Get indices of matrices dependent on a specific group.

        Parameters
        ----------
        group : int
            Group index.

        Returns
        -------
        list
            List of matrix indices for the group.
        """
        individs_within_group_indices = 1 + self.n_groups_ + np.arange(self.n_layers_)[self.group_indices == group]
        return [*individs_within_group_indices, 1 + group]

    def _get_param_participance_masks(self):
        """
        Get boolean masks indicating parameter participation for each component.

        Returns
        -------
        np.ndarray
            Masks array of shape (n_params, n_layers).
        """
        group_masks = [self.group_indices == group for group in self.unique_groups_]
        return np.stack([np.ones(self.n_layers_, dtype=bool),
                         *group_masks,
                         *np.eye(self.n_layers_, dtype=bool)])

    def _make_key_2_history_key_dict(self):
        """Map optimization keys to shared and group history labels.
        """
        self._key_2_history_key = {0: 'Shared component', **{group + 1: f'GroupOptimize({group + 1})'
                                           for group in self.unique_groups_}}

    def _make_key_2_param_indices_dict(self):
        """Map each descent to its ordered matrix updates.
        """
        self._key_2_param_indices = {0: [0], **{group + 1: self._get_group_dependent_matrix_indices(group)
                                              for group in self.unique_groups_}}

    def _optimized_params_init(self, As, key=0):
        """Equation (13): truncate the group average before subtracting S.

        Parameters
        ----------
        As : np.ndarray
            Observed adjacency tensor with shape (n_layers, n_nodes, n_nodes);
            NaN entries are excluded from the likelihood.
        key : int
            Optimization key: 0 for S, or 1..K for a group descent.
        """
        As = self._initialization_data(As)
        shared = hard_thresholding_operator(np.nansum(As, axis=0) / self.n_layers_,
                                           max_rank=self.init_rank)
        self._set_matrix(shared, 0)
        group_rank = None if self.init_rank is None else min(2 * self.init_rank, self.n_nodes_)
        for group in self.unique_groups_:
            mask = self.group_indices == group
            group_average = hard_thresholding_operator(np.nansum(As[mask], axis=0) / mask.sum(),
                                                        max_rank=group_rank)
            self._set_matrix(group_average - shared, group + 1)
            for layer in np.flatnonzero(mask):
                residual = np.where(np.isnan(As[layer]), 0., As[layer] - group_average)
                self._set_matrix(hard_thresholding_operator(residual, max_rank=self.init_rank),
                                 self.n_groups_ + layer + 1)

    def _run_optimization(self, As, lr=None, n_outer_iter=20, **optim_kwargs):
        """Algorithm 1: independent group descents, then one shared update.

        Parameters
        ----------
        As : np.ndarray
            Observed adjacency tensor with shape (n_layers, n_nodes, n_nodes);
            NaN entries are excluded from the likelihood.
        lr : float or None, optional
            Common step multiplier, divided by each matrix's layer participation count.
            None uses 1 for Gaussian/Poisson and 3 for Bernoulli.
        n_outer_iter : int, optional
            Number of outer iterations to allocate or run; each contains group
            descents followed by one shared update in GroupMultiNeSS.
        **optim_kwargs : dict
            Learning rate, stopping, verbosity, and history options forwarded to optimization.
        """
        lr = self._learning_rate(lr)
        stable_iterations = 0
        for outer_iter in range(n_outer_iter):
            # Threads share parameter storage and histories; groups write disjoint
            # matrices and S stays fixed until all group descents have finished.
            Parallel(n_jobs=self.n_jobs, require='sharedmem')(
                delayed(self._optimize_params)(key=group + 1, As=As, lr=lr,
                                               outer_iter=outer_iter, **optim_kwargs)
                for group in self.unique_groups_)
            change = self._optimization_step([0], key=0, As=As, lr=lr, iteration=0,
                                    outer_iter=outer_iter, tol=optim_kwargs['tol'],
                                    verbose=optim_kwargs.get('verbose', False) and
                                    outer_iter % optim_kwargs.get('verbose_interval', 1) == 0,
                                    save_latent_history=optim_kwargs.get('save_latent_history', False),
                                    save_nll_history=optim_kwargs.get('save_nll_history', True),
                                    save_convergence_history=optim_kwargs.get('save_convergence_history', True))
            stable_iterations = stable_iterations + 1 if change <= optim_kwargs['tol'] else 0
            self.n_outer_iter_ = outer_iter + 1
            if stable_iterations >= optim_kwargs['patience']:
                break

    def _error_components(self, key, true_params, estimates):
        """Select the ground-truth and estimated components for one history panel.

        Parameters
        ----------
        key : int
            Optimization key: 0 for S, or 1..K for a group descent.
        true_params : tuple of np.ndarray
            Ground-truth matrices by component type: shared, optionally group, then individual.
        estimates : list of np.ndarray
            Estimated matrices grouped by component type.

        Returns
        -------
        iterable of tuple
            Plot label, reference matrix, and estimated matrix for each relevant component.
        """
        if key == 0:
            return [(r'$S$', true_params[0], estimates[0])]
        group = key - 1
        mask = self.group_indices == group
        return [(rf'$Q_{{{key}}}$', np.asarray(true_params[1])[group], estimates[1][group]),
                (rf'$R_{{{key}\ell}}$', np.asarray(true_params[2])[mask], estimates[2][mask])]


class GroupMultiNeSS(BaseGroupMultiNeSSRefined, BaseRefitting):
    """GroupMultiNeSS with direct nuclear-norm penalties.

    rho_0 penalizes S, rho_k penalizes each Q_k, and rho_kl penalizes each R_kl.
    None defaults are c_rho*sqrt(M*n), c_rho*sqrt(m_k*n), and c_rho*sqrt(n),
    respectively, with c_rho=3. Explicit penalties override their scaled defaults.
    rho_k and rho_kl accept scalars or sequences in group and input-layer order.
    Group labels remain 0..K-1; optimization/history keys are 0 for S and 1..K
    for group descents. init_rank=None leaves initialization untruncated.
    """

    def __init__(self, group_indices, rho_0=None, rho_k=None, rho_kl=None,
                 edge_distrib='normal', max_rank=None, init_rank=None, sigmas=None,
                 loops_allowed=True, n_jobs=None, refit_threshold=1e-8, c_rho=3.):
        """Initialize GroupMultiNeSS without fitting parameter matrices.

        Parameters
        ----------
        group_indices : list of int
            Zero-based group assignment for each input layer; labels must span 0..K-1.
        rho_0 : float or None, optional
            Shared penalty; None uses c_rho * sqrt(n_layers * n_nodes).
        rho_k : float or array-like or None, optional
            Group penalties in group order; None uses c_rho * sqrt(group_size * n_nodes).
        rho_kl : float or array-like or None, optional
            Individual penalties in input-layer order; None uses c_rho * sqrt(n_nodes).
        edge_distrib : str, optional
            Edge distribution: 'normal', 'bernoulli', or 'poisson'.
        max_rank : int or None, optional
            Maximum fitted component rank; None uses floor(sqrt(n_nodes)).
        init_rank : int or None, optional
            Initialization rank; None leaves averages untruncated.
        sigmas : float or array-like or None, optional
            Positive Gaussian noise standard deviations, broadcastable over layers and edges.
        loops_allowed : bool, optional
            Whether diagonal entries contribute to fitting and expected adjacency.
        n_jobs : int or None, optional
            Number of joblib threads for independent group descents.
        refit_threshold : float, optional
            Eigenvalue magnitude below which component directions are omitted from refitting.
        c_rho : float, default=3
            Finite nonnegative multiplier for penalties left as None.
        """
        BaseGroupMultiNeSSRefined.__init__(self, group_indices=group_indices, edge_distrib=edge_distrib,
                                           max_rank=max_rank, init_rank=init_rank, sigmas=sigmas,
                                           loops_allowed=loops_allowed, n_jobs=n_jobs)
        BaseRefitting.__init__(self, edge_distrib=edge_distrib, max_rank=max_rank,
                               loops_allowed=loops_allowed, refit_threshold=refit_threshold)
        self.rho_0 = rho_0
        self.rho_k = rho_k
        self.rho_kl = rho_kl
        self.c_rho = c_rho

    def _compute_projected_map(self, idx, lr, key):
        """Construct the proximal projection for one parameter update.

        Parameters
        ----------
        idx : int
            Index of the fitted parameter matrix.
        lr : float or None, optional
            Common step multiplier, divided by each matrix's layer participation count.
            None uses 1 for Gaussian/Poisson and 3 for Bernoulli.
        key : int
            Optimization key: 0 for S, or 1..K for a group descent.

        Returns
        -------
        callable
            Matrix projection with the selected threshold and rank limit.
        """
        mask = self._param_participance_masks[idx]
        penalty = self._compute_penalty_coef(idx=idx, key=key)
        return partial(soft_thresholding_operator, threshold=penalty * lr / mask.sum(), max_rank=self.max_rank)

    def _compute_penalty_coef(self, idx, key):
        """Look up the penalty for a shared, group, or individual parameter matrix.

        Parameters
        ----------
        idx : int
            Index of the fitted parameter matrix.
        key : int
            Optimization key: 0 for S, or 1..K for a group descent.

        Returns
        -------
        float
            Nuclear-norm penalty before participation and learning-rate scaling.
        """
        params = self._key_2_hyperparams_dict[key]
        if idx == 0:
            return params['rho_0']
        if idx == key:
            return params['rho_k']
        layer = idx - self.n_groups_ - 1
        idx_in_group = np.sum(self.group_indices[:layer] == key - 1)
        return params['rho_kl'][idx_in_group]

    def _make_key_2_hyperparams_dict(self):
        """Validate and resolve component penalties or oracle ranks for each descent.
        """
        if np.ndim(self.c_rho) != 0:
            raise ValueError('c_rho must be a scalar')
        self._validate_penalty(self.c_rho, 'c_rho')
        rho_0 = self.c_rho * np.sqrt(self.n_layers_ * self.n_nodes_) if self.rho_0 is None else self.rho_0
        if not np.isscalar(rho_0):
            raise ValueError('rho_0 must be a scalar')
        rho_k = if_scalar_or_given_length_array(
            self.c_rho * np.sqrt(self.group_sizes_ * self.n_nodes_) if self.rho_k is None else self.rho_k,
            length=self.n_groups_, name='rho_k')
        rho_kl = if_scalar_or_given_length_array(
            self.c_rho * np.sqrt(self.n_nodes_) if self.rho_kl is None else self.rho_kl,
            length=self.n_layers_, name='rho_kl')
        self._validate_penalty(rho_0, 'rho_0')
        self._validate_penalty(rho_k, 'rho_k')
        self._validate_penalty(rho_kl, 'rho_kl')
        self._key_2_hyperparams_dict = {0: {'rho_0': rho_0}, **{
            group + 1: {'rho_k': rho_k[group], 'rho_kl': rho_kl[self.group_indices == group]}
            for group in self.unique_groups_}}

    def fit(self, As, lr=None, max_iter=100, tol=1e-3, patience=1, refit=True,
            n_outer_iter=20, verbose=False, verbose_interval=1,
            save_latent_history=False, save_nll_history=True, save_convergence_history=True):
        """Fit Algorithm 1, then jointly refit every nonzero parameter matrix.

        max_iter limits each group descent; n_outer_iter defaults to 20 outer iterations.
        tol and patience control consecutive small RFE changes in Q_k and S.
        lr is a common scalar scale, divided once by each matrix's layer
        participation count. Defaults are 1 for Gaussian/Poisson and 3 for Bernoulli.
        All distributions use fixed steps without backtracking.
        Each fit initializes all parameter matrices from the supplied data.

        Parameters
        ----------
        As : np.ndarray
            Observed adjacency tensor with shape (n_layers, n_nodes, n_nodes);
            NaN entries are excluded from the likelihood.
        lr : float or None, optional
            Common step multiplier, divided by each matrix's layer participation count.
            None uses 1 for Gaussian/Poisson and 3 for Bernoulli.
        max_iter : int, default=100
            Maximum number of iterations per component descent.
        tol : float, default=1e-3
            Relative Frobenius change at or below which an iteration is stable.
        patience : int, default=1
            Number of consecutive stable component updates required to stop.
        refit : bool, default=True
            Jointly refit nonzero component directions after optimization.
        n_outer_iter : int, default=20
            Number of outer iterations to allocate or run; each contains group
            descents followed by one shared update in GroupMultiNeSS.
        verbose : bool, optional
            Print NLL and the current RFE of S or Q_k at the requested interval.
        verbose_interval : int, default=1
            Print every this many iterations, starting at the first update.
        save_latent_history : bool, default=False
            Store latent matrix snapshots for ground-truth error plots.
            Component convergence is saved independently.
        save_nll_history : bool, default=True
            Store NLL after each optimization step independently of latent history.
        save_convergence_history : bool, default=True
            Store one scalar RFE per component update for convergence plots,
            without retaining matrices. False keeps only last_convergence_.

        Returns
        -------
        self
            Fitted model.

        Notes
        -----
        Verbose output monitors Q_k inside each group descent and S after
        each shared update. Scalar convergence, latent matrix, and NLL
        histories are controlled independently.
        """
        self._validate_optim_params(max_iter, tol, patience, verbose_interval, n_outer_iter)
        lr = self._learning_rate(lr)
        As = self._validate_input(As)
        self._fit(As, lr=lr, n_outer_iter=n_outer_iter, max_iter=max_iter, tol=tol, patience=patience,
                  refit=refit, verbose=verbose, verbose_interval=verbose_interval,
                  save_latent_history=save_latent_history, save_nll_history=save_nll_history,
                  save_convergence_history=save_convergence_history)
        return self


class GroupMultiNeSSCV(GroupMultiNeSS, BaseMultiNeSSRefinedCV):
    """GroupMultiNeSS with edge CV over one common penalty multiplier.

    param_grid accepts c_rho (default: [0.03, 0.1, 0.3, 1, 3, 10]) or rho_0.
    Candidates set all penalties to their scaled values, replacing constructor
    penalties. Each candidate completes the outer loop and optional joint refit.
    """

    def __init__(self, group_indices, param_grid=None, edge_distrib='normal',
                 rho_0=None, rho_k=None, rho_kl=None, loops_allowed=True,
                 cv_folds=3, test_prop=0.1, max_rank=None, init_rank=None,
                 sigmas=None, n_jobs=None, refit_threshold=1e-8,
                 fix_layer_split=False, use_1se_rule=False, random_seed=None, c_rho=3.):
        """Initialize GroupMultiNeSSCV without fitting parameter matrices.

        Parameters
        ----------
        group_indices : list of int
            Zero-based group assignment for each input layer; labels must span 0..K-1.
        param_grid : dict or None, optional
            One candidate sequence under 'c_rho' or 'rho_0'. None searches
            c_rho in [0.03, 0.1, 0.3, 1, 3, 10]. Candidate penalties replace
            constructor rho values using the common square-root scaling.
        edge_distrib : str, optional
            Edge distribution: 'normal', 'bernoulli', or 'poisson'.
        rho_0 : float or None, optional
            Shared penalty; None uses c_rho * sqrt(n_layers * n_nodes).
        rho_k : float or array-like or None, optional
            Group penalties in group order; None uses c_rho * sqrt(group_size * n_nodes).
        rho_kl : float or array-like or None, optional
            Individual penalties in input-layer order; None uses c_rho * sqrt(n_nodes).
        loops_allowed : bool, optional
            Whether diagonal entries contribute to fitting and expected adjacency.
        cv_folds : int or None, optional
            Number of repeated edge holdouts; None uses a single holdout.
        test_prop : float, optional
            Fraction of observed edges held out in each split, strictly between zero and one.
        max_rank : int or None, optional
            Maximum fitted component rank; None uses floor(sqrt(n_nodes)).
        init_rank : int or None, optional
            Initialization rank; None leaves averages untruncated.
        sigmas : float or array-like or None, optional
            Positive Gaussian noise standard deviations, broadcastable over layers and edges.
        n_jobs : int or None, optional
            Number of joblib threads for independent group descents.
        refit_threshold : float, optional
            Eigenvalue magnitude below which component directions are omitted from refitting.
        fix_layer_split : bool, optional
            Whether all layers use the same held-out edge positions.
        use_1se_rule : bool, optional
            Choose the largest candidate within one standard error of the minimum mean NLL.
        random_seed : int or None, optional
            Seed for reproducible training and held-out edge splits.
        c_rho : float, default=3
            Finite nonnegative multiplier for penalties left as None.
        """
        BaseMultiNeSSRefinedCV.__init__(self, param_grid=param_grid, cv_folds=cv_folds,
                                        test_prop=test_prop, loops_allowed=loops_allowed,
                                        fix_layer_split=fix_layer_split, use_1se_rule=use_1se_rule,
                                        random_seed=random_seed)
        GroupMultiNeSS.__init__(self, group_indices=group_indices, rho_0=rho_0, rho_k=rho_k,
                                rho_kl=rho_kl, edge_distrib=edge_distrib, max_rank=max_rank,
                                init_rank=init_rank, sigmas=sigmas, loops_allowed=loops_allowed,
                                n_jobs=n_jobs, refit_threshold=refit_threshold, c_rho=c_rho)

    def _set_cv_penalties(self, params, key):
        """Apply a candidate's common scaling to every component penalty.

        Parameters
        ----------
        params : dict
            One selected c_rho or rho_0 value defining all linked penalties.
        key : int
            Optimization key: 0 for S, or 1..K for a group descent.
        """
        rho_0 = (params['c_rho'] * np.sqrt(self.n_layers_ * self.n_nodes_)
                 if 'c_rho' in params else params['rho_0'])
        self._set_hyperparams({'rho_0': rho_0}, key)
        for group in self.unique_groups_:
            self._key_2_hyperparams_dict[group + 1]['rho_k'] = (
                rho_0 * np.sqrt(self.group_sizes_[group] / self.n_layers_))
            self._key_2_hyperparams_dict[group + 1]['rho_kl'] = np.full(
                self.group_sizes_[group], rho_0 / np.sqrt(self.n_layers_))


class OracleGroupMultiNeSS(BaseGroupMultiNeSSRefined, BaseOracleMultiNeSS):
    def __init__(self, group_indices: List[int],
                 d_shared: int, d_groups: List[int], d_individs: List[int],
                 edge_distrib: str = "normal",
                 sigmas: Optional[Union[float, List[float], np.ndarray]] = None,
                 loops_allowed: bool = True,
                 n_jobs: Optional[int] = None):
        """Initialize OracleGroupMultiNeSS without fitting parameter matrices.

        Parameters
        ----------
        group_indices : list of int
            Zero-based group assignment for each input layer; labels must span 0..K-1.
        d_shared : int
            Fixed rank of the shared component.
        d_groups : array-like of int
            Fixed rank for each group component, in group order.
        d_individs : int or array-like of int
            Fixed individual ranks, supplied as a scalar or in input-layer order.
        edge_distrib : str, optional
            Edge distribution: 'normal', 'bernoulli', or 'poisson'.
        sigmas : float or array-like or None, optional
            Positive Gaussian noise standard deviations, broadcastable over layers and edges.
        loops_allowed : bool, optional
            Whether diagonal entries contribute to fitting and expected adjacency.
        n_jobs : int or None, optional
            Number of joblib threads for independent group descents.
        """

        BaseGroupMultiNeSSRefined.__init__(self, group_indices=group_indices,
                                           edge_distrib=edge_distrib, sigmas=sigmas,
                                           loops_allowed=loops_allowed, n_jobs=n_jobs)
        self.d_shared = d_shared
        self.d_groups = d_groups
        self.d_individs = d_individs

    def _make_key_2_hyperparams_dict(self):
        """Validate and resolve component penalties or oracle ranks for each descent.
        """
        d_shared = int(if_scalar_or_given_length_array(self.d_shared, length=1, name='d_shared')[0])
        d_groups = if_scalar_or_given_length_array(self.d_groups, length=self.n_groups_, name='d_groups')
        d_individs = if_scalar_or_given_length_array(self.d_individs, length=self.n_layers_, name='d_individs')
        self._key_2_hyperparams_dict = {0: {'d_shared': d_shared}, **{
            group + 1: {'d_group': int(d_groups[group]),
                        'd_individs': d_individs[self.group_indices == group]}
            for group in self.unique_groups_}}

    def _compute_threshold_rank(self, idx, key):
        """Look up the fixed rank for a shared, group, or individual component.

        Parameters
        ----------
        idx : int
            Index of the fitted parameter matrix.
        key : int
            Optimization key: 0 for S, or 1..K for a group descent.

        Returns
        -------
        int
            Rank used by the hard-thresholding projection.
        """
        params = self._key_2_hyperparams_dict[key]
        if idx == 0:
            return params['d_shared']
        if idx == key:
            return params['d_group']
        layer = idx - self.n_groups_ - 1
        idx_in_group = np.sum(self.group_indices[:layer] == key - 1)
        return int(params['d_individs'][idx_in_group])
