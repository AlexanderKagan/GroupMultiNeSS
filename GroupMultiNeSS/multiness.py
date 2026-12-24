from abc import abstractmethod

import numpy as np
from scipy.special import gammaln
from typing import List, Callable, Optional, Union
import matplotlib.pyplot as plt
from functools import partial
from threading import RLock
from copy import copy, deepcopy
from itertools import product
from contextlib import closing

from .utils import (
    soft_thresholding_operator, hard_thresholding_operator,
    frobenius_error, mean_frobenius_error, mark_intervals_on_xaxis,
    if_scalar_or_given_length_array, fill_diagonals, MultipleNetworkTrainTestSplitter,
)
from .base import BaseMultiplexNetworksModel, BaseRefitting, SharedMemoryMatrixFitter
from .MASE import ASE


class BaseMultiNeSS(BaseMultiplexNetworksModel, SharedMemoryMatrixFitter):
    """
    Base class for implementing the MultiNeSS and GroupMultiNeSS models.

    Inherits from
    ----------
    BaseMultiplexNetworksModel
        Provides core multiplex network modeling functionalities.
    SharedMemoryMatrixFitter
        Provides methods for fitting and managing shared memory matrices.
    """

    def get_all_fitted_matrices_by_type(self):
        """
        Retrieve all fitted matrices, separated by shared and individual components.

        Returns
        -------
        list of np.ndarray
            A list containing:
            - The shared latent space matrix.
            - A list of individual latent space matrices.
        """
        return [self.get_shared_latent_space(), self.get_individual_latent_spaces()]

    def get_all_matrix_latent_positions(self, ds: Optional[List[int]] = None, check_if_symmetric=True):
        """
        Compute latent positions for all fitted matrices using adjacency spectral embedding (ASE).

        Parameters
        ----------
        ds : list of int, optional
            Dimensions of embeddings for each matrix. If None, the matrix ranks are used.
        check_if_symmetric : bool, default=True
            Whether to check if matrices are symmetric before embedding.

        Returns
        -------
        list of np.ndarray
            List of latent position matrices for each fitted matrix, one per component.
        """
        matrices = self.get_all_fitted_matrices()
        if ds is None:
            ds = [np.linalg.matrix_rank(matrix) for matrix in matrices]
        return [ASE(matrix, d, check_if_symmetric=check_if_symmetric) if d != 0 else np.empty((self.n_nodes_, 0))
                for matrix, d in zip(matrices, ds, strict=True)]

    def get_node_latent_positions_across_layers(self):
        """
        Compute node latent positions across all layers, concatenating shared and relevant individual embeddings.

        Returns
        -------
        list of np.ndarray
            A list of latent position matrices, one for each layer. Each matrix has shape (n_nodes, total_dim).
        """
        matrix_positions = self.get_all_matrix_latent_positions()
        all_param_indices = np.arange(len(matrix_positions))
        latent_positions = []
        for idx in range(self.n_layers_):
            layer_depend_indices = all_param_indices[self._param_participance_masks[:, idx]]
            layer_pos = np.hstack([matrix_positions[param_idx] for param_idx in layer_depend_indices])
            latent_positions.append(layer_pos)
        return latent_positions

    def get_shared_latent_space(self):
        """
        Retrieve the shared latent space matrix.

        Returns
        -------
        np.ndarray
            The shared latent space matrix estimated across all layers.
        """
        return self.get_all_fitted_matrices()[0]

    def get_individual_latent_spaces(self):
        """
        Retrieve the individual latent space matrices.

        Returns
        -------
        list of np.ndarray
            List of latent space matrices specific to each network layer.
        """
        return self.get_all_fitted_matrices()[1:]

    def _get_param_participance_masks(self):
        """
        Construct boolean masks indicating which parameters (shared or individual)
        contribute to each network layer.

        Returns
        -------
        np.ndarray of bool, shape (n_parameters, n_layers)
            Participation mask where True indicates inclusion of a parameter in a layer.
        """
        return np.stack([np.ones(self.n_layers_, dtype=bool), *np.eye(self.n_layers_, dtype=bool)])

    @staticmethod
    def _get_all_fitted_parameter_names():
        """
        Get the names of all fitted parameter types.

        Returns
        -------
        list of str
            Names of the model components: shared and individual.
        """
        return ["Shared component", "Individual components"]

    def compute_expected_adjacency(self):
        """
        Compute the expected adjacency matrices from the fitted latent spaces.

        Returns
        -------
        list of np.ndarray
            Expected adjacency matrices obtained via the model link function.
        """
        expected = self.link_(self.compute_latent_spaces())
        if not self.loops_allowed:
            fill_diagonals(expected, val=0.)
        return expected

    def compute_latent_spaces(self):
        """
        Compute latent spaces combining shared and individual components,
        optionally zeroing diagonals if loops are not allowed.

        Returns
        -------
        list of np.ndarray
            Latent space matrices adjusted for model constraints.
        """
        ls = self.get_shared_latent_space() + self.get_individual_latent_spaces()
        if not self.loops_allowed:
            fill_diagonals(ls, val=0., inplace=True)
        return ls


class BaseMultiNeSSRefined(BaseMultiNeSS, BaseRefitting):
    """Coordinate descent, initialization, and history shared by both models."""

    def __init__(self, edge_distrib="normal", loops_allowed=True,
                 max_rank=None, init_rank=None, sigmas=None):
        """Initialize BaseMultiNeSSRefined without fitting parameter matrices.

        Parameters
        ----------
        edge_distrib : str, optional
            Edge distribution: 'normal', 'bernoulli', or 'poisson'.
        loops_allowed : bool, optional
            Whether diagonal entries contribute to fitting and expected adjacency.
        max_rank : int or None, optional
            Maximum fitted component rank; None uses floor(sqrt(n_nodes)).
        init_rank : int or None, optional
            Initialization rank; None leaves averages untruncated.
        sigmas : float or array-like or None, optional
            Positive Gaussian noise standard deviations, broadcastable over layers and edges.
        """
        super().__init__(edge_distrib=edge_distrib, loops_allowed=loops_allowed)
        self.max_rank = max_rank
        self.init_rank = init_rank
        self.sigmas = sigmas

    def _initialization_data(self, As):
        """Transform observations to natural-parameter space for initialization.

        Parameters
        ----------
        As : np.ndarray
            Observed adjacency tensor with shape (n_layers, n_nodes, n_nodes);
            NaN entries are excluded from the likelihood.

        Returns
        -------
        np.ndarray
            Adjacency data transformed for finite natural-parameter initialization.
        """
        # Work in the natural-parameter space for non-identity links.
        if self.edge_distrib == "bernoulli":
            probabilities = np.clip(As, 1e-3, 1. - 1e-3)
            As = np.log(probabilities / (1. - probabilities))
        elif self.edge_distrib == 'poisson':
            # A positive floor makes zero-count initializers finite. The fitted
            # log link and likelihood themselves are not clipped.
            As = np.log(np.maximum(As, .5))
        if not self.loops_allowed:
            As = As.copy()
            fill_diagonals(As, val=0.)
        return As

    def _optimized_params_init(self, As, key=0):
        """Initialize S from the average, then R from layer residuals.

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
        for layer, A in enumerate(As):
            residual = np.where(np.isnan(A), 0., A - shared)
            self._set_matrix(hard_thresholding_operator(residual, max_rank=self.init_rank), layer + 1)

    def _update_history(self, nll, key, outer_iter=0,
                        save_nll_history=True, save_latent_history=False):
        """Append requested likelihood values and independent matrix snapshots.

        Parameters
        ----------
        nll : float
            Unpenalized negative log-likelihood after the current update.
        key : int
            Optimization key: 0 for S, or 1..K for a group descent.
        outer_iter : int, optional
            Zero-based outer iteration used to index histories.
        save_nll_history : bool, default=True
            Store NLL after each optimization step independently of latent history.
        save_latent_history : bool, default=False
            Store latent matrix snapshots for ground-truth error plots.
            Component convergence is saved independently.
        """
        history_key = self._key_2_history_key[key]
        if save_nll_history:
            self.nll_history_[outer_iter][history_key].append(nll)
        if save_latent_history:
            self.latent_history_[outer_iter][history_key].append(
                [matrix.copy() for matrix in self.get_all_fitted_matrices_by_type()])

    def _make_key_2_history_key_dict(self):
        """Map optimization keys to shared and group history labels.
        """
        self._key_2_history_key = {0: "Shared component"}

    def _make_key_2_param_indices_dict(self):
        """Map each descent to its ordered matrix updates.
        """
        # Individual matrices first, shared matrix last.
        self._key_2_param_indices = {0: [*range(1, self.n_fitted_matrices), 0]}

    def _make_key_2_hyperparams_dict(self):
        """Validate and resolve component penalties or oracle ranks for each descent.
        """
        self._key_2_hyperparams_dict = {}

    def _init_keys(self):
        """Initialize update indices, history labels, and per-descent hyperparameters.
        """
        self._make_key_2_history_key_dict()
        self._make_key_2_param_indices_dict()
        self._make_key_2_hyperparams_dict()

    def _set_hyperparams(self, params_dict, key):
        """Replace scalar or array-valued penalties for one optimization key.

        Parameters
        ----------
        params_dict : dict
            Penalty names and replacement values for the selected optimization key.
        key : int
            Optimization key: 0 for S, or 1..K for a group descent.
        """
        for name, value in params_dict.items():
            old_value = self._key_2_hyperparams_dict[key][name]
            self._key_2_hyperparams_dict[key][name] = (
                float(value) if np.isscalar(old_value) else np.full_like(old_value, value))

    def _init_history(self, n_outer_iter=1):
        """Reset optimization counters, optional histories, and latest component RFEs.

        Parameters
        ----------
        n_outer_iter : int, optional
            Number of outer iterations to allocate or run; each contains group
            descents followed by one shared update in GroupMultiNeSS.
        """
        self._shm_lock = RLock()
        self.optim_info = {'n_svd_calls': 0}
        self.nll_history_ = [{name: [] for name in self._key_2_history_key.values()}
                             for _ in range(n_outer_iter)]
        self.latent_history_ = [{name: [] for name in self._key_2_history_key.values()}
                                for _ in range(n_outer_iter)]
        self.convergence_history_ = [{key: [] for key in self._key_2_history_key}
                                    for _ in range(n_outer_iter)]
        self.last_convergence_ = {}
        self.n_outer_iter_ = 0

    def _validate_hyperparams(self):
        """Validate initialization ranks, fitted rank limits, and Gaussian noise scales.
        """
        for name in ("init_rank", "max_rank"):
            rank = getattr(self, name)
            if rank is not None and (not isinstance(rank, (int, np.integer)) or
                                     not 0 <= rank <= self.n_nodes_):
                raise ValueError(f"{name} must be an integer between 0 and n_nodes, or None")
        if self.max_rank is None:
            self.max_rank = int(np.sqrt(self.n_nodes_))
        # init_rank only controls initialization; None leaves averages untruncated.
        if self.sigmas is None:
            self.sigmas_ = np.ones((self.n_layers_, self.n_nodes_, self.n_nodes_))
        else:
            sigmas = np.asarray(self.sigmas, dtype=float)
            if sigmas.ndim == 1:
                if sigmas.shape != (self.n_layers_,):
                    raise ValueError("sigmas must have one value per layer")
                sigmas = sigmas[:, None, None]
            self.sigmas_ = np.broadcast_to(sigmas, (self.n_layers_, self.n_nodes_, self.n_nodes_)).copy()
            if not np.all(np.isfinite(self.sigmas_)) or np.any(self.sigmas_ <= 0):
                raise ValueError("sigmas must be finite and positive")

    @staticmethod
    def _validate_penalty(value, name):
        """Require finite, nonnegative nuclear-norm penalties.

        Parameters
        ----------
        value : float or array-like
            Penalty value or values to check for finiteness and nonnegativity.
        name : str
            Parameter name used for grid lookup or validation messages.

        Returns
        -------
        float or array-like
            Validated value, unchanged.
        """
        if np.any(~np.isfinite(value)) or np.any(np.asarray(value) < 0):
            raise ValueError(f"{name} must be finite and nonnegative")
        return value

    @abstractmethod
    def _compute_projected_map(self, idx, lr, key) -> Callable:
        """Construct the proximal projection for one parameter update.

        Parameters
        ----------
        idx : int
            Index of the fitted parameter matrix.
        lr : float or None, optional
            Common step multiplier for participation-normalized updates.
            If None, it uses 1 for Gaussian/Poisson and 3 for Bernoulli.
        key : int
            Optimization key: 0 for S, or 1..K for a group descent.

        Returns
        -------
        callable
            Matrix projection with the selected threshold and rank limit.
        """
        raise NotImplementedError

    def _learning_rate(self, lr):
        """Common scale; matrix updates divide it by participation count once.

        Parameters
        ----------
        lr : float or None, optional
            Common step multiplier for participation-normalized updates.
            If None, it uses 1 for Gaussian/Poisson and 3 for Bernoulli.

        Returns
        -------
        float
            Positive finite common step multiplier.
        """
        lr = (3. if self.edge_distrib == 'bernoulli' else 1.) if lr is None else lr
        if np.ndim(lr) != 0:
            raise ValueError('lr must be a positive finite scalar')
        lr = float(lr)
        if not np.isfinite(lr) or lr <= 0:
            raise ValueError('lr must be a positive finite scalar')
        return lr

    def _update_matrix(self, idx, lr, sample_grads, key):
        """Apply a participation-normalized gradient and proximal matrix update.

        Each component update scales ``lr`` by its normalizing constant:
        ``1 / M`` for the shared component ``S``, ``1 / m_k`` for a group
        component ``Q_k``, and ``1`` for an individual component ``R_{k\\ell}``.

        Parameters
        ----------
        idx : int
            Index of the fitted parameter matrix.
        lr : float or None, optional
            Common step multiplier for participation-normalized updates.
            If None, it uses 1 for Gaussian/Poisson and 3 for Bernoulli.
        sample_grads : np.ndarray
            Per-layer likelihood gradients with the same shape as the input tensor.
        key : int
            Optimization key: 0 for S, or 1..K for a group descent.
        """
        # Both the gradient and proximal threshold use eta = lr / count.
        # Pass the unnormalized common scale to _compute_projected_map.
        mask = self._param_participance_masks[idx]
        matrix_grad = np.nansum(sample_grads[mask], axis=0)
        if not self.loops_allowed:
            np.fill_diagonal(matrix_grad, 0.)
        cur_matrix = self.get_all_fitted_matrices()[idx]
        projected_map = self._compute_projected_map(idx, lr=lr, key=key)
        updated = projected_map(cur_matrix - lr / mask.sum() * matrix_grad)
        self._set_matrix(updated, idx)

    @property
    def n_fitted_matrices(self):
        """Return the number of shared and individual parameter matrices.

        Returns
        -------
        int
            Number of stored parameter matrices.
        """
        return 1 + self.n_layers_

    def _pre_fit(self, n_outer_iter=1):
        """Allocate fresh parameter matrices and initialize hyperparameters and histories.

        Parameters
        ----------
        n_outer_iter : int, optional
            Number of outer iterations to allocate or run; each contains group
            descents followed by one shared update in GroupMultiNeSS.
        """
        shape = (self.n_fitted_matrices, self.n_nodes_, self.n_nodes_)
        self._init_param_matrices(np.zeros(shape))
        self._validate_hyperparams()
        self._init_keys()
        self._init_history(n_outer_iter=n_outer_iter)

    def _optimization_step(self, param_indices, key, As, lr, iteration, outer_iter,
                           verbose, tol, save_latent_history, save_nll_history,
                           save_convergence_history=True):
        """Update a component block and report its monitored matrix's relative change.

        Parameters
        ----------
        param_indices : list of int
            Matrix indices to update sequentially; the monitored S or Q_k is last.
        key : int
            Optimization key: 0 for S, or 1..K for a group descent.
        As : np.ndarray
            Observed adjacency tensor with shape (n_layers, n_nodes, n_nodes);
            NaN entries are excluded from the likelihood.
        lr : float or None, optional
            Common step multiplier for participation-normalized updates.
            If None, it uses 1 for Gaussian/Poisson and 3 for Bernoulli.
        iteration : int
            Zero-based iteration within the current component descent.
        outer_iter : int, optional
            Zero-based outer iteration used to index histories.
        verbose : bool, optional
            Print NLL and the current RFE of S or Q_k at the requested interval.
        tol : float, default=1e-3
            Relative Frobenius change at or below which an iteration is stable.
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
        float
            Successive relative Frobenius error of S (key 0) or Q_k (key k).
            The pre-update matrix supplies the denominator; zero-to-zero is 0,
            and zero-to-nonzero is infinity.
        """
        previous = self.get_all_fitted_matrices()[key].copy()
        for idx in param_indices:
            self._update_matrix(idx, lr=lr, sample_grads=self._nll_sample_grads(As), key=key)
        change = frobenius_error(previous, self.get_all_fitted_matrices()[key], relative=True)
        obs_mask = self._param_participance_masks[param_indices].any(0)
        nll = self._compute_nll(As, obs_mask=obs_mask)
        with self._shm_lock:
            self.optim_info['n_svd_calls'] += len(param_indices)
            self.last_convergence_[key] = change
            if save_convergence_history:
                self.convergence_history_[outer_iter][key].append(change)
            self._update_history(nll, key=key, outer_iter=outer_iter,
                                 save_latent_history=save_latent_history,
                                 save_nll_history=save_nll_history)
        if verbose:
            component = 'S' if key == 0 else f'Q_{key}'
            print(f"{self._key_2_history_key[key]}, outer_iter={outer_iter + 1}, "
                  f"iteration={iteration + 1}, NLL={nll:.6g}, RFE({component})={change:.6g}")
        return change

    def _optimize_params(self, key, As, lr, max_iter, tol, patience,
                         verbose=False, verbose_interval=1,
                         save_latent_history=False, save_nll_history=True, outer_iter=0,
                         save_convergence_history=True):
        """Stop after `patience` consecutive small changes in S or Q_k.

        Parameters
        ----------
        key : int
            Optimization key: 0 for S, or 1..K for a group descent.
        As : np.ndarray
            Observed adjacency tensor with shape (n_layers, n_nodes, n_nodes);
            NaN entries are excluded from the likelihood.
        lr : float or None, optional
            Common step multiplier for participation-normalized updates.
            If None, it uses 1 for Gaussian/Poisson and 3 for Bernoulli.
        max_iter : int, default=100
            Maximum number of iterations per component descent.
        tol : float, default=1e-3
            Relative Frobenius change at or below which an iteration is stable.
        patience : int, default=1
            Number of consecutive stable component updates required to stop.
        verbose : bool, optional
            Print NLL and the current RFE of S or Q_k at the requested interval.
        verbose_interval : int, default=1
            Print every this many iterations, starting at the first update.
        save_latent_history : bool, default=False
            Store latent matrix snapshots for ground-truth error plots.
            Component convergence is saved independently.
        save_nll_history : bool, default=True
            Store NLL after each optimization step independently of latent history.
        outer_iter : int, optional
            Zero-based outer iteration used to index histories.
        save_convergence_history : bool, default=True
            Store one scalar RFE per component update for convergence plots,
            without retaining matrices. False keeps only last_convergence_.

        Returns
        -------
        int
            Number of completed iterations in this descent.
        """
        stable_iterations = 0
        for iteration in range(max_iter):
            change = self._optimization_step(self._key_2_param_indices[key], key=key, As=As, lr=lr,
                                    iteration=iteration, outer_iter=outer_iter, tol=tol,
                                    verbose=verbose and iteration % verbose_interval == 0,
                                    save_latent_history=save_latent_history,
                                    save_nll_history=save_nll_history,
                                    save_convergence_history=save_convergence_history)
            stable_iterations = stable_iterations + 1 if change <= tol else 0
            if stable_iterations >= patience:
                break
        return iteration + 1

    def _run_optimization(self, As, n_outer_iter=1, **optim_kwargs):
        """Run the model's component updates and record the completed iteration count.

        Parameters
        ----------
        As : np.ndarray
            Observed adjacency tensor with shape (n_layers, n_nodes, n_nodes);
            NaN entries are excluded from the likelihood.
        n_outer_iter : int, optional
            Number of outer iterations to allocate or run; each contains group
            descents followed by one shared update in GroupMultiNeSS.
        **optim_kwargs : dict
            Learning rate, stopping, verbosity, and history options forwarded to optimization.
        """
        self.n_outer_iter_ = self._optimize_params(As=As, key=0, **optim_kwargs)

    def _fit(self, As, n_outer_iter=1, refit=True, **optim_kwargs):
        """Initialize from observations, optimize, and optionally refit all component directions.

        Parameters
        ----------
        As : np.ndarray
            Observed adjacency tensor with shape (n_layers, n_nodes, n_nodes);
            NaN entries are excluded from the likelihood.
        n_outer_iter : int, optional
            Number of outer iterations to allocate or run; each contains group
            descents followed by one shared update in GroupMultiNeSS.
        refit : bool, default=True
            Jointly refit nonzero component directions after optimization.
        **optim_kwargs : dict
            Learning rate, stopping, verbosity, and history options forwarded to optimization.
        """
        self._pre_fit(n_outer_iter=n_outer_iter)
        self._optimized_params_init(As, key=0)
        self._run_optimization(As, n_outer_iter=n_outer_iter, **optim_kwargs)
        if refit:
            self.refit(As)  # One joint refit of all nonzero parameter matrices.

    @staticmethod
    def _validate_optim_params(max_iter, tol, patience, verbose_interval, n_outer_iter=1):
        """Validate iteration counts, reporting interval, and stopping tolerance.

        Parameters
        ----------
        max_iter : int, default=100
            Maximum number of iterations per component descent.
        tol : float, default=1e-3
            Relative Frobenius change at or below which an iteration is stable.
        patience : int, default=1
            Number of consecutive stable component updates required to stop.
        verbose_interval : int, default=1
            Print every this many iterations, starting at the first update.
        n_outer_iter : int, optional
            Number of outer iterations to allocate or run; each contains group
            descents followed by one shared update in GroupMultiNeSS.
        """
        for name, value in (("max_iter", max_iter), ("patience", patience),
                            ("verbose_interval", verbose_interval), ("n_outer_iter", n_outer_iter)):
            if not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not np.isfinite(tol) or tol < 0:
            raise ValueError("tol must be finite and nonnegative")

    def _nll_sample_grads(self, As):
        """
        Compute sample gradients for the negative log-likelihood objective.

        Parameters
        ----------
        As : np.ndarray
            Observed adjacency matrices.

        Returns
        -------
        np.ndarray
            Gradient tensor for each layer.
        """
        resids = self.compute_expected_adjacency() - As
        if self.edge_distrib == "normal":
            resids /= self.sigmas_ ** 2
        return resids

    def _compute_nll(self, As, obs_mask=None, eps=1e-8):
        """
        Compute negative log-likelihood for observed data under the model.

        Parameters
        ----------
        As : np.ndarray
            Observed adjacency matrices.
        obs_mask : np.ndarray, optional
            Boolean mask for observed layers.
        eps : float, default=1e-8
            Small constant for numerical stability.

        Returns
        -------
        float
            Negative log-likelihood value.
        """
        if obs_mask is None:
            obs_mask = np.ones(self.n_layers_, dtype=bool)
        rows, cols = np.triu_indices(self.n_nodes_, k=0 if self.loops_allowed else 1)
        if self.edge_distrib == 'poisson':
            counts = As[obs_mask][:, rows, cols]
            observed = ~np.isnan(counts)
            theta = self.compute_latent_spaces()[obs_mask][:, rows, cols][observed]
            counts = counts[observed]
            with np.errstate(over='ignore'):
                return np.sum(np.exp(theta) - counts * theta + gammaln(counts + 1.))
        Ps = self.compute_expected_adjacency()
        if self.edge_distrib == "normal":
            full_nll = (As - Ps) ** 2 / (2. * self.sigmas_ ** 2)
        else:
            Ps = np.clip(Ps, eps, 1. - eps)
            full_nll = -As * np.log(Ps) - (1. - As) * np.log(1. - Ps)
        return np.nansum(full_nll[obs_mask][:, rows, cols])

    def make_final_error_report(self, *true_params, Ps=None, relative_errors=True, round_digits: int = 3):
        """
        Compute final error report comparing estimated and true parameters.

        Parameters
        ----------
        *true_params : np.ndarray
            Ground-truth parameter matrices (shared, individual, etc.).
        Ps : np.ndarray, optional
            True expected adjacency matrices.
        relative_errors : bool, default=True
            Whether to compute relative Frobenius errors.
        round_digits : int, default=3
            Number of digits to round results.

        Returns
        -------
        dict
            Mapping of parameter names to error metrics.
        """
        estimate_params = self.get_all_fitted_matrices_by_type()
        param_names = self._get_all_fitted_parameter_names()
        assert len(true_params) == len(estimate_params)
        assert all([param.shape == pred_param.shape for param, pred_param in zip(true_params, estimate_params)])
        if Ps is not None:
            true_params = [*true_params, Ps]
            estimate_params.append(self.compute_expected_adjacency())
            param_names.append("Ps")
        return {param_name: round(mean_frobenius_error(true_param, pred_param,
                                                       relative=relative_errors, include_offdiag=self.loops_allowed),
                                  round_digits)
                for param_name, true_param, pred_param in zip(param_names, true_params, estimate_params)}

    def get_error_history(self, *true_params, relative_errors=True):
        """Return error curves and inner-loop boundaries, indexed by integer keys.

        Parameters
        ----------
        *true_params : np.ndarray
            Ground-truth matrices by type: shared, optionally group, then individual.
        relative_errors : bool, default=True
            Normalize each error by the Frobenius norm of its reference matrix.

        Returns
        -------
        dict
            Per-key component curves and cumulative outer-iteration boundaries.
        """
        if not any(values for history in self.latent_history_ for values in history.values()):
            raise ValueError("Fit with save_latent_history=True to access latent history")
        if len(true_params) != len(self._get_all_fitted_parameter_names()):
            raise ValueError("Supply one true array per component type")
        result = {}
        for key, name in self._key_2_history_key.items():
            series, ends, count = {}, [], 0
            for history in self.latent_history_:
                snapshots = history[name]
                for estimates in snapshots:
                    for label, truth, estimate in self._error_components(key, true_params, estimates):
                        error = mean_frobenius_error(np.asarray(truth), np.asarray(estimate),
                                                    relative=relative_errors,
                                                    include_offdiag=self.loops_allowed)
                        series.setdefault(label, []).append(error)
                if snapshots:
                    count += len(snapshots)
                    ends.append(count)
            result[key] = {"series": {label: np.asarray(vals) for label, vals in series.items()},
                           "outer_iter_ends": ends}
        return result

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
        return zip((r"$S$", r"$R_\ell$"), true_params, estimates)

    def _plot_history(self, histories, ylabel, n_cols, fontsize, figsize, shared_title=None):
        """Plot component curves with titles and group outer-iteration underbraces.

        Parameters
        ----------
        histories : dict
            Curves indexed by optimization key, each with 'series' and 'outer_iter_ends'.
        ylabel : str
            Label for the vertical axis.
        n_cols : int, optional
            Maximum number of subplot columns.
        fontsize : int, optional
            Font size for plot labels, ticks, and titles.
        figsize : tuple of float, optional
            Figure width and height in inches.
        shared_title : str or None, optional
            Optional title override for the shared-component panel.

        Returns
        -------
        tuple
            Matplotlib figure and flattened array of subplot axes.
        """
        keys = sorted(histories)
        n_cols = min(n_cols, len(keys))
        fig, axs = plt.subplots(ncols=n_cols, nrows=int(np.ceil(len(keys) / n_cols)), figsize=figsize)
        axs = np.asarray(axs).reshape(-1)
        for ax, key in zip(axs, keys):
            history = histories[key]
            for label, values in history['series'].items():
                ax.plot(np.arange(1, len(values) + 1), values, label=label)
            if key == 0:
                ax.set_xlabel('outer_iter' if len(keys) > 1 else 'iteration', fontsize=fontsize)
            else:
                mark_intervals_on_xaxis(ax, history['outer_iter_ends'], fontsize=fontsize)
            title = shared_title if key == 0 and shared_title is not None else self._key_2_history_key[key]
            ax.set_title(title, fontsize=fontsize)
            ax.set_ylabel(ylabel, fontsize=fontsize)
            ax.tick_params(axis='both', labelsize=fontsize)
            if len(history['series']) > 1:
                ax.legend(fontsize=fontsize)
        for ax in axs[len(keys):]:
            fig.delaxes(ax)
        fig.tight_layout(h_pad=5)
        return fig, axs

    def plot_error_history(self, *true_params, relative_errors=True, n_cols=4,
                           fontsize=14, figsize=(12, 20), print_final_errors=True):
        """Plot errors against ground truth using the saved latent matrix history.

        Parameters
        ----------
        *true_params : np.ndarray
            Ground-truth matrices by type: shared, optionally group, then individual.
        relative_errors : bool, default=True
            Normalize each error by the Frobenius norm of its reference matrix.
        n_cols : int, optional
            Maximum number of subplot columns.
        fontsize : int, optional
            Font size for plot labels, ticks, and titles.
        figsize : tuple of float, optional
            Figure width and height in inches.
        print_final_errors : bool, default=True
            Print the final value of each component error curve.

        Returns
        -------
        tuple
            Matplotlib figure and flattened array of subplot axes.
        """
        histories = self.get_error_history(*true_params, relative_errors=relative_errors)
        fig, axs = self._plot_history(histories, 'Error', n_cols, fontsize, figsize)
        if print_final_errors:
            print('Final errors:', {self._key_2_history_key[key]:
                  {name: round(float(values[-1]), 3) for name, values in hist['series'].items()}
                  for key, hist in histories.items()})
        plt.show()
        return fig, axs

    def plot_nll_history(self, n_cols=4, fontsize=14, figsize=(12, 20)):
        """Plot unpenalized joint/group NLL over outer/inner iterations.

        Nuclear-norm shrinkage can increase NLL while reducing the penalized
        objective; these curves alone are not a monotonicity diagnostic.

        Parameters
        ----------
        n_cols : int, optional
            Maximum number of subplot columns.
        fontsize : int, optional
            Font size for plot labels, ticks, and titles.
        figsize : tuple of float, optional
            Figure width and height in inches.

        Returns
        -------
        tuple
            Matplotlib figure and flattened array of subplot axes.
        """
        histories = {}
        for key, name in self._key_2_history_key.items():
            values, ends = [], []
            for history in self.nll_history_:
                if history[name]:
                    values.extend(history[name])
                    ends.append(len(values))
            histories[key] = {'series': {'NLL': np.asarray(values)}, 'outer_iter_ends': ends}
        fig, axs = self._plot_history(histories, 'Negative log-likelihood', n_cols, fontsize, figsize)
        plt.show()
        return fig, axs

    def plot_component_convergence(self, n_cols=4, fontsize=14, figsize=(12, 20)):
        """Plot successive relative Frobenius changes in S and each Q_k.

        Parameters
        ----------
        n_cols : int, default=4
            Maximum number of subplot columns.
        fontsize : int, default=14
            Font size for labels and titles.
        figsize : tuple of float, default=(12, 20)
            Figure width and height in inches.

        Returns
        -------
        tuple
            Matplotlib figure and flattened array of axes. Group curves mark
            outer iterations with underbraces, as in ``plot_nll_history``.

        Notes
        -----
        Requires fitting with ``save_convergence_history=True`` (the default).
        Matrix snapshots are not required. Each value is
        ||X_new - X_old||_F / ||X_old||_F, including the first update from
        initialization. Two zero matrices have RFE 0; leaving zero gives inf.
        Refitting is excluded from these optimization curves.
        """
        if not any(values for history in self.convergence_history_ for values in history.values()):
            raise ValueError('Fit with save_convergence_history=True to plot component convergence')
        histories = {}
        for key in self._key_2_history_key:
            values, ends = [], []
            for history in self.convergence_history_:
                if history[key]:
                    values.extend(history[key])
                    ends.append(len(values))
            label = r'$S$' if key == 0 else rf'$Q_{{{key}}}$'
            histories[key] = {'series': {label: np.asarray(values)}, 'outer_iter_ends': ends}
        fig, axs = self._plot_history(histories, 'Relative Frobenius error', n_cols, fontsize, figsize)
        plt.show()
        return fig, axs


class BaseMultiNeSSRefinedCV(BaseMultiNeSSRefined):
    """Edge CV with independent training initialization and candidate state.

    Searches a common c_rho multiplier, or an equivalent rho_0 grid, and links
    all penalties by their square-root rates. Selected penalties are reused
    for the final fit from full-data initialization.
    cv_folds is the number of repeated edge holdouts of size test_prop; None uses
    one holdout. No held-out edge is used to initialize a training fit.
    """

    def __init__(self, param_grid=None, cv_folds=3, test_prop=0.1,
                 fix_layer_split=False, use_1se_rule=False, random_seed=None, **kwargs):
        """Initialize BaseMultiNeSSRefinedCV without fitting parameter matrices.

        Parameters
        ----------
        param_grid : dict or None, optional
            One candidate sequence under 'c_rho' or 'rho_0'. None searches
            c_rho in [0.03, 0.1, 0.3, 1, 3, 10]. Candidate penalties replace
            constructor rho values using the common square-root scaling.
        cv_folds : int or None, optional
            Number of repeated edge holdouts; None uses a single holdout.
        test_prop : float, optional
            Fraction of observed edges held out in each split, strictly between zero and one.
        fix_layer_split : bool, optional
            Whether all layers use the same held-out edge positions.
        use_1se_rule : bool, optional
            Choose the largest candidate within one standard error of the minimum mean NLL.
        random_seed : int or None, optional
            Seed for reproducible training and held-out edge splits.
        **kwargs : dict
            Model initialization options forwarded to the base class.
        """
        super().__init__(**kwargs)
        if cv_folds is not None and (not isinstance(cv_folds, (int, np.integer)) or cv_folds < 1):
            raise ValueError("cv_folds must be a positive integer or None")
        if not 0 < test_prop < 1:
            raise ValueError("test_prop must lie strictly between 0 and 1")
        self.param_grid = param_grid
        self.cv_folds = cv_folds
        self.test_prop = test_prop
        self.fix_layer_split = fix_layer_split
        self.use_1se_rule = use_1se_rule
        self.random_seed = random_seed

    def _init_keys(self):
        """Initialize update indices, history labels, and per-descent hyperparameters.
        """
        super()._init_keys()
        self._make_key_2_hyperparams_grid_dict()

    def _make_key_2_hyperparams_grid_dict(self):
        """Build one validated common-multiplier or shared-penalty candidate grid.
        """
        if self.param_grid is not None and (
                not isinstance(self.param_grid, dict) or
                set(self.param_grid) not in ({'c_rho'}, {'rho_0'})):
            raise ValueError('param_grid must contain exactly one of c_rho or rho_0')
        name = 'rho_0' if self.param_grid is not None and 'rho_0' in self.param_grid else 'c_rho'
        scale = np.sqrt(self.n_nodes_ * self.n_layers_) if name == 'rho_0' else 1.
        self._key_2_hyperparams_grid = {0: {name: self._penalty_grid(name, scale)}}

    def _penalty_grid(self, name, scale):
        """Resolve and validate a nonempty one-dimensional penalty grid.

        Parameters
        ----------
        name : str
            Parameter name used for grid lookup or validation messages.
        scale : float
            Scale for the default candidate grid: 1 for c_rho or sqrt(M*n) for rho_0.

        Returns
        -------
        np.ndarray
            Distinct finite, nonnegative candidate values.
        """
        grid = None if self.param_grid is None else self.param_grid.get(name)
        if isinstance(grid, dict):
            raise ValueError(f'{name} requires a single grid')
        if grid is None:
            grid = scale * np.array([0.03, 0.1, 0.3, 1., 3., 10.])
        grid = np.asarray(grid, dtype=float)
        if grid.ndim != 1 or not len(grid) or len(np.unique(grid)) != len(grid):
            raise ValueError(f"{name} grid must be a nonempty sequence of distinct scalars")
        self._validate_penalty(grid, name)
        return grid

    def _init_history(self, n_outer_iter=1):
        """Reset optimization counters, optional histories, and latest component RFEs.

        Parameters
        ----------
        n_outer_iter : int, optional
            Number of outer iterations to allocate or run; each contains group
            descents followed by one shared update in GroupMultiNeSS.
        """
        super()._init_history(n_outer_iter=n_outer_iter)
        self._cv_results = {key: {params: [] for params in product(*grid.values())}
                            for key, grid in self._key_2_hyperparams_grid.items()}
        self._best_params_dict = {}

    def _set_best_hyperparams(self, key):
        """Select the lowest mean held-out NLL, optionally using the one-SE rule.

        Parameters
        ----------
        key : int
            Optimization key: 0 for S, or 1..K for a group descent.
        """
        results = self._cv_results[key]
        params = list(results)
        scores = np.asarray(list(results.values()))
        means = scores.mean(axis=1)
        best_idx = int(np.argmin(means))
        if self.use_1se_rule and scores.shape[1] > 1:
            upper = means[best_idx] + scores[best_idx].std(ddof=1) / np.sqrt(scores.shape[1])
            best_idx = max((i for i, mean in enumerate(means) if mean <= upper), key=lambda i: params[i])
        selected = dict(zip(self._key_2_hyperparams_grid[key], params[best_idx]))
        self._best_params_dict[key] = selected
        self._set_cv_penalties(selected, key)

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
        self._key_2_hyperparams_dict[0]['rho_kl'] = np.full(
            self.n_layers_, rho_0 / np.sqrt(self.n_layers_))

    def _cv_splits(self, As):
        """Generate training and held-out adjacency tensors with symmetric masks.

        Parameters
        ----------
        As : np.ndarray
            Observed adjacency tensor with shape (n_layers, n_nodes, n_nodes);
            NaN entries are excluded from the likelihood.

        Yields
        ------
        tuple of np.ndarray
            Training and held-out adjacency tensors; neither split is empty.
        """
        rng = np.random.default_rng(self.random_seed)
        for _ in range(self.cv_folds or 1):
            splitter = MultipleNetworkTrainTestSplitter(
                loops_allowed=self.loops_allowed, fix_layer_split=self.fix_layer_split,
                random_seed=int(rng.integers(0, 2**32 - 1)))
            train, test = splitter.train_test_split(As, test_prop=self.test_prop)
            indices = np.triu_indices(self.n_nodes_, k=0 if self.loops_allowed else 1)
            for key, param_indices in self._key_2_param_indices.items():
                mask = self._param_participance_masks[param_indices].any(0)
                for subset in (train, test):
                    if not np.any(np.isfinite(subset[mask][:, indices[0], indices[1]])):
                        raise ValueError(f"Empty training or test edge set for key {key}; "
                                         "adjust test_prop or random_seed")
            yield train, test

    def _new_cv_model(self, train, n_outer_iter):
        """Create a candidate with independent matrix storage and training-only initialization.

        Parameters
        ----------
        train : np.ndarray
            Training adjacency tensor with held-out entries replaced by NaN.
        n_outer_iter : int, optional
            Number of outer iterations to allocate or run; each contains group
            descents followed by one shared update in GroupMultiNeSS.

        Returns
        -------
        BaseMultiNeSSRefinedCV
            Independent candidate; the caller must close its shared-memory allocation.
        """
        candidate = copy(self)
        # A shallow model copy must never reuse or close the parent's allocation.
        candidate._param_matrices_shm = None
        candidate.param_matrices = None
        candidate._pre_fit(n_outer_iter=n_outer_iter)
        candidate._optimized_params_init(train, key=0)
        return candidate

    def _cv_shared(self, As, n_outer_iter, refit, optim_kwargs):
        """Evaluate each candidate on repeated edge holdouts and select its penalties.

        Parameters
        ----------
        As : np.ndarray
            Observed adjacency tensor with shape (n_layers, n_nodes, n_nodes);
            NaN entries are excluded from the likelihood.
        n_outer_iter : int, optional
            Number of outer iterations to allocate or run; each contains group
            descents followed by one shared update in GroupMultiNeSS.
        refit : bool, default=True
            Jointly refit nonzero component directions after optimization.
        optim_kwargs : dict
            Learning rate, stopping, verbosity, and history options forwarded to optimization.
        """
        for train, test in self._cv_splits(As):
            with closing(self._new_cv_model(train, n_outer_iter)) as candidate:
                initial = candidate.get_all_fitted_matrices().copy()
                for params in self._cv_results[0]:
                    candidate._set_matrices(initial)
                    candidate._set_cv_penalties(dict(zip(self._key_2_hyperparams_grid[0], params)), 0)
                    candidate._run_optimization(train, n_outer_iter=n_outer_iter, **optim_kwargs)
                    if refit:
                        candidate.refit(train)
                    self._cv_results[0][params].append(candidate._compute_nll(test))
        self._set_best_hyperparams(0)

    def _fit(self, As, n_outer_iter=1, refit=True, **optim_kwargs):
        """Initialize from observations, optimize, and optionally refit all component directions.

        Parameters
        ----------
        As : np.ndarray
            Observed adjacency tensor with shape (n_layers, n_nodes, n_nodes);
            NaN entries are excluded from the likelihood.
        n_outer_iter : int, optional
            Number of outer iterations to allocate or run; each contains group
            descents followed by one shared update in GroupMultiNeSS.
        refit : bool, default=True
            Jointly refit nonzero component directions after optimization.
        **optim_kwargs : dict
            Learning rate, stopping, verbosity, and history options forwarded to optimization.
        """
        self._pre_fit(n_outer_iter=n_outer_iter)
        cv_kwargs = {**optim_kwargs, 'save_latent_history': False, 'save_nll_history': False,
                     'save_convergence_history': False, 'verbose': False}
        self._cv_shared(As, n_outer_iter, refit, cv_kwargs)
        self._optimized_params_init(As, key=0)
        self._run_optimization(As, n_outer_iter=n_outer_iter, **optim_kwargs)
        if refit:
            self.refit(As)

    def get_cv_results(self):
        """Return an independent copy of per-candidate held-out NLL values.

        Returns
        -------
        dict
            Mapping from key 0 to candidate tuples and their fold NLL values.
        """
        return deepcopy(self._cv_results)

    def get_best_params_dict(self):
        """Return an independent copy of the selected CV parameter dictionary.

        Returns
        -------
        dict
            Mapping from key 0 to the selected c_rho or rho_0 value.
        """
        return deepcopy(self._best_params_dict)

    def plot_cv_results(self, log_params=True, fontsize=12):
        """Plot held-out NLL against the searched c_rho or rho_0 (log10 by default).

        Parameters
        ----------
        log_params : bool, default=True
            Plot the base-10 logarithm of candidate values; requires positive values.
        fontsize : int, optional
            Font size for plot labels, ticks, and titles.

        Returns
        -------
        tuple
            Matplotlib figure and array of CV subplot axes.
        """
        results = self.get_cv_results()
        fig, axs = plt.subplots(1, len(results), figsize=(6 * len(results), 5), squeeze=False)
        for ax, (key, values) in zip(axs[0], sorted(results.items())):
            grid = np.asarray(list(values)).ravel()
            if log_params and np.any(grid <= 0):
                raise ValueError("Logarithmic CV plots require positive penalties; use log_params=False")
            grid = np.log10(grid) if log_params else grid
            scores = np.asarray(list(values.values()))
            for fold in range(scores.shape[1]):
                ax.plot(grid, scores[:, fold], marker='o', label=f'Fold={fold + 1}')
            parameter = next(iter(self._key_2_hyperparams_grid[key]))
            name = r'$c_\rho$' if parameter == 'c_rho' else r'$\rho_0$'
            ax.set_xlabel(r'$\log_{10}$' + f'({name})' if log_params else name, fontsize=fontsize)
            ax.set_ylabel('NLL', fontsize=fontsize)
            if key != 0:
                ax.set_title(self._key_2_history_key[key], fontsize=fontsize)
            ax.legend()
        fig.tight_layout()
        plt.show()
        return fig, axs[0]


class MultiNeSS(BaseMultiNeSSRefined, BaseRefitting):
    """MultiNeSS with direct nuclear-norm penalties rho_0 and rho_kl.

    None penalties become c_rho*sqrt(M*n) for S and c_rho*sqrt(n) for each R_l,
    with c_rho=3 by default. Explicit penalties override their scaled defaults.
    rho_kl may be a scalar or a sequence in input-layer order. init_rank=None
    leaves the averaging initializer untruncated; max_rank limits fitted ranks.
    """

    def __init__(self, rho_0=None, rho_kl=None, max_rank=None, init_rank=None,
                 edge_distrib='normal', sigmas=None, loops_allowed=True, refit_threshold=1e-8,
                 c_rho=3.):
        """Initialize MultiNeSS without fitting parameter matrices.

        Parameters
        ----------
        rho_0 : float or None, optional
            Shared penalty; None uses c_rho * sqrt(n_layers * n_nodes).
        rho_kl : float or array-like or None, optional
            Individual penalties in input-layer order; None uses c_rho * sqrt(n_nodes).
        max_rank : int or None, optional
            Maximum fitted component rank; None uses floor(sqrt(n_nodes)).
        init_rank : int or None, optional
            Initialization rank; None leaves averages untruncated.
        edge_distrib : str, optional
            Edge distribution: 'normal', 'bernoulli', or 'poisson'.
        sigmas : float or array-like or None, optional
            Positive Gaussian noise standard deviations, broadcastable over layers and edges.
        loops_allowed : bool, optional
            Whether diagonal entries contribute to fitting and expected adjacency.
        refit_threshold : float, optional
            Eigenvalue magnitude below which component directions are omitted from refitting.
        c_rho : float, default=3
            Finite nonnegative multiplier for penalties left as None.
        """
        BaseMultiNeSSRefined.__init__(self, edge_distrib=edge_distrib, max_rank=max_rank,
                                      init_rank=init_rank, sigmas=sigmas, loops_allowed=loops_allowed)
        BaseRefitting.__init__(self, edge_distrib=edge_distrib, max_rank=max_rank,
                               loops_allowed=loops_allowed, refit_threshold=refit_threshold)
        self.rho_0 = rho_0
        self.rho_kl = rho_kl
        self.c_rho = c_rho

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
        return params['rho_0'] if idx == 0 else params['rho_kl'][idx - 1]

    def _compute_projected_map(self, idx, lr, key):
        """Construct the proximal projection for one parameter update.

        Parameters
        ----------
        idx : int
            Index of the fitted parameter matrix.
        lr : float or None, optional
            Common step multiplier for participation-normalized updates.
            If None, it uses 1 for Gaussian/Poisson and 3 for Bernoulli.
        key : int
            Optimization key: 0 for S, or 1..K for a group descent.

        Returns
        -------
        callable
            Matrix projection with the selected threshold and rank limit.
        """
        penalty = self._compute_penalty_coef(idx, key)
        mask = self._param_participance_masks[idx]
        return partial(soft_thresholding_operator, threshold=penalty * lr / mask.sum(), max_rank=self.max_rank)

    def _make_key_2_hyperparams_dict(self):
        """Validate and resolve component penalties or oracle ranks for each descent.
        """
        if np.ndim(self.c_rho) != 0:
            raise ValueError('c_rho must be a scalar')
        self._validate_penalty(self.c_rho, 'c_rho')
        rho_0 = self.c_rho * np.sqrt(self.n_layers_ * self.n_nodes_) if self.rho_0 is None else self.rho_0
        if not np.isscalar(rho_0):
            raise ValueError('rho_0 must be a scalar')
        rho_kl = if_scalar_or_given_length_array(
            self.c_rho * np.sqrt(self.n_nodes_) if self.rho_kl is None else self.rho_kl,
            length=self.n_layers_, name='rho_kl')
        self._key_2_hyperparams_dict = {0: {
            'rho_0': self._validate_penalty(rho_0, 'rho_0'),
            'rho_kl': self._validate_penalty(rho_kl, 'rho_kl')}}

    def fit(self, As, lr=None, max_iter=100, tol=1e-3, patience=1, refit=True,
            verbose=True, verbose_interval=1, save_latent_history=False, save_nll_history=True,
            save_convergence_history=True):
        """Fit R then S until S's successive RFE stays below tol for patience steps.

        lr is a common step multiplier for participation-normalized updates.
        If None, it uses 1 for Gaussian/Poisson and 3 for Bernoulli. Steps are
        fixed, without backtracking. All matrices are jointly refitted at the end.
        Each component update scales lr by its normalizing constant: 1/M for S,
        1/m_k for Q_k, and 1 for R_{k\\ell}.

        Parameters
        ----------
        As : np.ndarray
            Observed adjacency tensor with shape (n_layers, n_nodes, n_nodes);
            NaN entries are excluded from the likelihood.
        lr : float or None, optional
            Common step multiplier for participation-normalized updates.
            If None, it uses 1 for Gaussian/Poisson and 3 for Bernoulli.
        max_iter : int, default=100
            Maximum number of iterations per component descent.
        tol : float, default=1e-3
            Relative Frobenius change at or below which an iteration is stable.
        patience : int, default=1
            Number of consecutive stable component updates required to stop.
        refit : bool, default=True
            Jointly refit nonzero component directions after optimization.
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
        Verbose output monitors S for MultiNeSS, Q_k inside each group descent,
        and S after each shared update. Scalar convergence, latent matrix,
        and NLL histories are controlled independently.
        """
        self._validate_optim_params(max_iter, tol, patience, verbose_interval)
        lr = self._learning_rate(lr)
        As = self._validate_input(As)
        self._fit(As, lr=lr, max_iter=max_iter, tol=tol, patience=patience, refit=refit,
                  verbose=verbose, verbose_interval=verbose_interval,
                  save_latent_history=save_latent_history, save_nll_history=save_nll_history,
                  save_convergence_history=save_convergence_history)
        return self


class MultiNeSSCV(MultiNeSS, BaseMultiNeSSRefinedCV):
    """CV for MultiNeSS using a common penalty multiplier.

    param_grid accepts c_rho (default: [0.03, 0.1, 0.3, 1, 3, 10]) or rho_0.
    Each candidate links rho_kl to rho_0/sqrt(M), replacing constructor penalties.
    """

    def __init__(self, param_grid=None, cv_folds=3, test_prop=0.1,
                 rho_0=None, rho_kl=None, edge_distrib='normal', max_rank=None,
                 init_rank=None, sigmas=None, loops_allowed=True, refit_threshold=1e-8,
                 fix_layer_split=False, use_1se_rule=False, random_seed=None, c_rho=3.):
        """Initialize MultiNeSSCV without fitting parameter matrices.

        Parameters
        ----------
        param_grid : dict or None, optional
            One candidate sequence under 'c_rho' or 'rho_0'. None searches
            c_rho in [0.03, 0.1, 0.3, 1, 3, 10]. Candidate penalties replace
            constructor rho values using the common square-root scaling.
        cv_folds : int or None, optional
            Number of repeated edge holdouts; None uses a single holdout.
        test_prop : float, optional
            Fraction of observed edges held out in each split, strictly between zero and one.
        rho_0 : float or None, optional
            Shared penalty; None uses c_rho * sqrt(n_layers * n_nodes).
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
                                        test_prop=test_prop, fix_layer_split=fix_layer_split,
                                        use_1se_rule=use_1se_rule, random_seed=random_seed,
                                        loops_allowed=loops_allowed)
        MultiNeSS.__init__(self, rho_0=rho_0, rho_kl=rho_kl, edge_distrib=edge_distrib,
                           max_rank=max_rank, init_rank=init_rank, sigmas=sigmas,
                           loops_allowed=loops_allowed, refit_threshold=refit_threshold, c_rho=c_rho)


class BaseOracleMultiNeSS(BaseMultiNeSSRefined):
    """
    Oracle MultiNeSS with rank thresholding.

    Parameters
    ----------
    Inherits all parameters from BaseMultiNeSSRefined.
    """

    @abstractmethod
    def _compute_threshold_rank(self, idx: int, key: int) -> int:
        """
        Compute the threshold rank for hard-thresholding operator.

        Parameters
        ----------
        idx : int
            Parameter matrix index.
        key : int
            Network-layer key.

        Returns
        -------
        int
            Threshold rank.
        """
        pass

    def _compute_projected_map(self, idx: int, lr: Optional[float], key: int):
        """
        Generate a projected update function (hard-thresholding) for a parameter.

        Parameters
        ----------
        idx : int
            Index of the parameter matrix.
        lr : float or None, optional
            Common step multiplier for participation-normalized updates.
            If None, it uses 1 for Gaussian/Poisson and 3 for Bernoulli.
        key : int
            Network-layer key.

        Returns
        -------
        callable
            Function applying hard-thresholding with computed max rank.
        """
        rank = self._compute_threshold_rank(idx=idx, key=key)
        return partial(hard_thresholding_operator, max_rank=rank)

    def fit(self, As: Union[List[np.ndarray], np.ndarray],
            lr: Optional[float] = None,
            max_iter: int = 100, tol=1e-3, patience=1,
            verbose=True, verbose_interval=1,
            save_latent_history=False, save_nll_history=True, n_outer_iter=20,
            save_convergence_history=True):
        """
        Fit the oracle MultiNeSS model.

        Parameters
        ----------
        As : list of np.ndarray
            Observed adjacency matrices.
        lr : float or None, optional
            Common step multiplier for participation-normalized updates.
            If None, it uses 1 for Gaussian/Poisson and 3 for Bernoulli.
        max_iter : int, default=100
            Maximum number of iterations.
        tol : float, default=1e-3
            Convergence tolerance.
        patience : int, default=1
            Patience for early stopping.
        verbose : bool, default=True
            Print progress messages.
        verbose_interval : int, default=1
            Verbose print interval.
        save_latent_history : bool, default=False
            Store latent matrix snapshots for ground-truth error plots.
        save_nll_history : bool, default=True
            Whether to store NLL at each iteration.
        n_outer_iter : int, default=20
            Maximum outer iterations for OracleGroupMultiNeSS. OracleMultiNeSS
            uses one descent, limited by max_iter.
        save_convergence_history : bool, default=True
            Store one scalar RFE per component update for convergence plots,
            without retaining matrices. False keeps only last_convergence_.

        Returns
        -------
        self
            Fitted oracle MultiNeSS model.
        """
        self._validate_optim_params(max_iter, tol, patience, verbose_interval, n_outer_iter)
        lr = self._learning_rate(lr)
        As = self._validate_input(As)
        self._fit(As, lr=lr, n_outer_iter=n_outer_iter,
                  max_iter=max_iter, tol=tol, patience=patience,
                  verbose=verbose, verbose_interval=verbose_interval,
                  refit=False,
                  save_latent_history=save_latent_history, save_nll_history=save_nll_history,
                  save_convergence_history=save_convergence_history)
        return self


class OracleMultiNeSS(BaseOracleMultiNeSS):
    """
    Oracle MultiNeSS model with fixed shared and individual ranks.

    Inherits from `BaseOracleMultiNeSS` and sets the threshold ranks based on
    user-specified shared and individual layer dimensions.

    Parameters
    ----------
    d_shared : int
        Rank of the shared component across all layers.
    d_individs : int or list of int
        Ranks of the individual components for each layer.
    edge_distrib : str, default='normal'
        Edge distribution ('normal', 'bernoulli', or 'poisson').
    loops_allowed : bool, default=True
        Whether self-loops are allowed in the network.
    """

    def __init__(self, d_shared: int, d_individs: Union[int, List[int]],
                 edge_distrib: str = "normal", loops_allowed: bool = True):
        """
        Initialize the OracleMultiNeSS model.

        Parameters
        ----------
        d_shared : int
            Rank of the shared component.
        d_individs : int or list of int
            Rank(s) of individual components for each layer.
        edge_distrib : str, default='normal'
            Edge distribution.
        loops_allowed : bool, default=True
            Whether self-loops are allowed.
        """
        BaseMultiNeSSRefined.__init__(self, edge_distrib=edge_distrib, loops_allowed=loops_allowed)
        self.d_shared = d_shared
        self.d_individs = d_individs

    def _make_key_2_hyperparams_dict(self):
        """Initialize the mapping from network-layer key to hyperparameters.
        """
        d_shared = int(if_scalar_or_given_length_array(self.d_shared, length=1, name="d_shared")[0])
        d_individs = if_scalar_or_given_length_array(self.d_individs, length=self.n_layers_, name="d_individs")
        self._key_2_hyperparams_dict = {0: {"d_shared": d_shared, "d_individs": d_individs}}

    def _compute_threshold_rank(self, idx: int, key: int) -> int:
        """
        Compute the threshold rank for the hard-thresholding operator.

        Parameters
        ----------
        idx : int
            Index of the parameter matrix (0 for shared component, >0 for individual layers).
        key : int
            Network-layer key.

        Returns
        -------
        int
            Rank threshold for hard-thresholding.
        """
        hyperparam_dict = self._key_2_hyperparams_dict[key]
        d_shared, d_individs = hyperparam_dict["d_shared"], hyperparam_dict["d_individs"]
        return int(d_shared if idx == 0 else d_individs[idx - 1])
