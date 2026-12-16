"""The fitting machinery: the shared loop helpers and ``FitMixin`` for the flow.

The joint likelihood is a sum of per-node terms with disjoint parameters, so
every node can fit on its own. [`Node.fit`][tramdag.nodes.Node.fit] and
[`Node.fit_classical`][tramdag.nodes.Node.fit_classical] fit one node with
the helpers here: ``train_loop`` is the minibatch loop, which
``FitMixin.fit_jointly`` shares, and ``polish_with_newton`` ends the classical
fit. ``FitMixin`` runs the node fits for every node of the flow, in
topological order or in processes. ``seeded`` holds the seeding of the
construction and of the fits.
"""

# %% imports ---------------------------------------------------------------------------
from __future__ import annotations

import contextlib
import math
import multiprocessing
import zlib
from collections.abc import Callable, Iterable, Iterator
from functools import partial
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from torch.utils.data import DataLoader

from .callbacks import Callback
from .modules import VaryingCoefficientModule
from .sources import load_source

if TYPE_CHECKING:
    from .flow import CausalFlowDAG
    from .nodes import Node
    from .sources import SourceNode


# %% global variables ------------------------------------------------------------------
__all__ = ["FitMixin", "seeded"]

DECREMENT_TOL = 1e-9

_FORK_JOB: tuple | None = None


# %% private functions -----------------------------------------------------------------
def _read_learning_rates(opt) -> dict[int, float]:
    """Give the optimizer's current rates, keyed by group index."""
    return {i: float(g["lr"]) for i, g in enumerate(opt.param_groups)}


def _log_epoch(
    label: str,
    train: float,
    val: float | None,
    epoch: int,
    epochs: int,
    verbose: int,
    stopped: bool,
):
    """Print one ``verbose`` progress line on the Nth and the final epoch.

    ``val`` is None when this fit does not validate, so the line never shows
    a stale validation value of an earlier fit.
    """
    last = stopped or epoch == epochs
    if not verbose or (epoch % verbose and not last):
        return
    line = f"{label}: epoch {epoch}/{epochs}  train {train:.4f}"
    if val is not None:
        line += f"  val {val:.4f}"
    print(line)


def _list_penalized_modules(nodes: list) -> list:
    """List the shift modules of the nodes that add a penalty to the loss."""
    return [
        m for nd in nodes for m in nd.shifts.values() if m.regularizer() is not None
    ]


def _load_batch(
    sources: dict[str, SourceNode], ids: dict[str, Tensor], rows: list[int]
) -> tuple[Tensor, dict[str, Tensor]]:
    """Give the row indices of a batch and the load of each source for them."""
    idx = torch.tensor(rows)
    loads = {k: load_source(k, s, ids[k][idx].view(-1, 1)) for k, s in sources.items()}
    return idx, loads


def _make_batch_loader(
    values: dict[str, Tensor],
    sources: dict[str, SourceNode],
    batch_size: int,
    seed: int | None,
    num_workers: int,
) -> DataLoader:
    """Give the ``DataLoader`` of a fit: each epoch, the shuffled batches and loads.

    One loader serves every epoch, so its ``num_workers`` processes start once.
    Its own generator, seeded by ``seed``, seeds the processes and keeps the
    loader from drawing from torch's global stream.
    """
    n = len(next(iter(values.values())))
    shuffle = None if seed is None else torch.Generator().manual_seed(seed)
    workers = torch.Generator()
    if seed is None:
        workers.seed()
    else:
        workers.manual_seed(seed)
    ids = {k: values[k].cpu() for k in sources}
    return DataLoader(
        range(n),
        batch_sampler=_ShuffledBatches(n, batch_size, shuffle),
        collate_fn=partial(_load_batch, sources, ids),
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        generator=workers,
    )


def _take_step(
    nodes: list,
    batch: dict[str, Tensor],
    reps: dict[str, Tensor],
    opt: torch.optim.Optimizer,
    penalized: list,
    n: int,
) -> dict[str, Tensor]:
    """Take one optimizer step on a batch; give the mean NLL of each node.

    The loss is the sum of the nodes' mean NLLs plus each penalty over ``n``.
    """
    nlls = {nd.name: -nd.row_log_prob(batch, reps).mean() for nd in nodes}
    loss = sum(nlls.values())
    for m in penalized:
        loss = loss + m.regularizer() / n
    opt.zero_grad()
    loss.backward()
    opt.step()
    return nlls


def _fit_epoch(
    nodes: list,
    values: dict[str, Tensor],
    readers: dict[str, Callable[[Tensor], Tensor]],
    loader: DataLoader,
    opt: torch.optim.Optimizer,
    penalized: list,
) -> dict[str, float]:
    """One shuffled pass over the rows; give the epoch-mean train NLL per node.

    The loss of a step is the sum of the nodes' mean NLLs, so one node is
    ``Node.fit`` and all nodes are ``fit_jointly``. Each batch takes its rows
    of every column, the representation of each reader's column and, from
    ``loader``, the load of each source, once for all nodes. The mean runs
    over the rows stepped on, not over ``n``: the loader leaves out a
    one-row batch. The penalty joins the loss but not the history.
    """
    column = values[nodes[0].name]
    n = len(column)
    acc = dict.fromkeys([nd.name for nd in nodes], 0.0)
    trained = 0
    for idx, loaded in loader:
        idx = idx.to(column.device)
        trained += len(idx)
        batch = {k: v[idx] for k, v in values.items()}
        reps = assemble_inputs(batch, readers, {})
        reps |= {k: v.to(column.device) for k, v in loaded.items()}
        nlls = _take_step(nodes, batch, reps, opt, penalized, n)
        for k, v in nlls.items():
            acc[k] += float(v.detach()) * len(idx)
    if trained == 0:
        raise ValueError(
            f"fit() trained on no row: {n} row(s) split at batch_size="
            f"{loader.batch_sampler.batch_size} leaves only single-row batches, "
            "and the loop skips those, because a one-row batch carries no "
            "gradient and batch_norm cannot normalize over it. Give at least "
            "two rows."
        )
    return {k: v / trained for k, v in acc.items()}


def _join_chunks(parts: list) -> Tensor | tuple | dict:
    """Join the results of the chunks in row order, at any depth."""
    first = parts[0]
    if isinstance(first, dict):
        return {k: _join_chunks([p[k] for p in parts]) for k in first}
    if isinstance(first, tuple):
        return tuple(_join_chunks(list(t)) for t in zip(*parts, strict=True))
    return torch.cat(parts)


def _record_history(nodes: list, train: dict, val: dict | None) -> None:
    """Append one epoch's train and validation NLL to each node's history.

    ``history["val_epoch"]`` holds the train epoch of each validation entry,
    because an unvalidated fit would otherwise shift the later entries.
    """
    for nd in nodes:
        nd.history["train"].append(train[nd.name])
        if val is not None:
            nd.history["val"].append(val[nd.name])
            nd.history["val_epoch"].append(len(nd.history["train"]))


def _pick_node_value(value, name: str):
    """Give a per-node argument: ``value[name]`` for a dict, else ``value``.

    A dict without the node gives None, so the node fit takes its default. A
    ``defaultdict`` gives its own fallback.
    """
    if not isinstance(value, dict):
        return value
    try:
        return value[name]
    except KeyError:
        return None


def _build_node_jobs(
    order: list, epochs, per_node: dict, shared: dict
) -> dict[str, dict]:
    """Give each node its ``Node.fit`` keyword arguments, checked.

    ``epochs`` and ``per_node`` hold the arguments that take a value or a
    dict, ``shared`` the others. The checks run before any node fits: a dict
    key that names no node raises, so a misspelt name never falls back to the
    default.
    """
    for arg, value in ({"epochs": epochs} | per_node).items():
        unknown = sorted(set(value) - set(order)) if isinstance(value, dict) else []
        if unknown:
            raise KeyError(f"{arg}= names no node of the flow: {unknown!r}")
    jobs = {}
    for name in order:
        kwargs = {k: _pick_node_value(v, name) for k, v in per_node.items()}
        kwargs["epochs"] = epochs[name] if isinstance(epochs, dict) else epochs
        check_learning_rate(kwargs["learning_rate"], kwargs["optimizer"])
        jobs[name] = {k: v for k, v in kwargs.items() if v is not None} | shared
    return jobs


def _fit_in_child(name: str):
    """Fit one node in a forked worker; give its state and history back.

    The worker reads the flow and the per-node fit arguments from
    ``_FORK_JOB``.

    The worker uses one thread, because a forked child that starts OpenMP
    threads can deadlock.
    """
    flow, train_df, jobs = _FORK_JOB
    torch.set_num_threads(1)
    nd = flow.nodes[name]
    nd.fit(train_df, **jobs[name])
    return nd.state_dict(), nd.history


def _pad_with_last(rows: dict[str, list]) -> list[dict]:
    """Align per-node lists by index; a shorter list repeats its last entry."""
    length = max(len(v) for v in rows.values())
    return [
        {k: v[min(i, len(v) - 1)] if v else math.nan for k, v in rows.items()}
        for i in range(length)
    ]


# %% public functions ------------------------------------------------------------------
@contextlib.contextmanager
def seeded(seed: int | None, name: str):
    """Draw the block's random numbers from a stream keyed on ``(seed, name)``.

    The block runs in ``torch.random.fork_rng``, so torch's global RNG state
    is the same after the block as before it. Without a seed the block draws
    from torch's global stream.
    """
    if seed is None:
        yield
        return
    with torch.random.fork_rng(devices=[]):
        key = [seed, zlib.crc32(name.encode())]
        state = np.random.SeedSequence(key).generate_state(1)[0]
        torch.default_generator.manual_seed(int(state))
        yield


def assemble_inputs(
    values: dict[str, Tensor],
    readers: dict[str, Callable[[Tensor], Tensor]],
    sources: dict[str, SourceNode],
) -> dict[str, Tensor]:
    """Give the network inputs of a batch, once per column.

    Each reader gives the representation of its column, for example
    [`Node.represent`][tramdag.nodes.Node.represent]; each source gives
    the ``load`` of its ID column.
    """
    out = {k: fn(values[k]) for k, fn in readers.items()}
    return out | {
        k: load_source(k, source, values[k].view(-1, 1))
        for k, source in sources.items()
    }


def map_chunks(
    fn: Callable[[dict[str, Tensor], int], object],
    values: dict[str, Tensor],
    n: int,
    batch_size: int | None,
) -> Tensor | tuple | dict:
    """Run ``fn(values, rows)`` on chunks of ``batch_size`` rows; join the results.

    ``batch_size=None`` is one chunk of all ``n`` rows. ``fn`` gets the
    columns of the chunk and its row count, and gives a tensor, or a tuple or
    dict of such results, each tensor with one row per row of the chunk. The
    result joins them in row order, so a row-wise ``fn`` gives the result of
    one chunk.
    """
    step = max(n, 1) if batch_size is None else batch_size
    parts = [
        fn({k: v[i : i + step] for k, v in values.items()}, min(step, n - i))
        for i in range(0, max(n, 1), step)
    ]
    return _join_chunks(parts)


def check_learning_rate(learning_rate, optimizer) -> None:
    """Refuse ``learning_rate=`` together with ``optimizer=``."""
    if learning_rate is not None and optimizer is not None:
        raise ValueError("pass learning_rate= or optimizer=, not both")


def make_optimizer(target, optimizer, learning_rate):
    """Give the fit's optimizer: the given one, the factory's, or Adam at 1e-2."""
    if callable(optimizer):
        return optimizer(target)
    if optimizer is not None:
        return optimizer
    lr = 1e-2 if learning_rate is None else learning_rate
    return torch.optim.Adam(target.parameters(), lr=lr)


def split_validation(
    train_df: pd.DataFrame,
    validation_data: pd.DataFrame | None,
    validation_split: float | None,
):
    """Resolve ``validation_split`` into the train and the validation frame.

    Side columns (a centered VC's propensities) are ordinary columns of the
    frame, so they split with it.
    """
    if validation_split is None:
        return train_df, validation_data
    if validation_data is not None:
        raise ValueError("pass validation_data OR validation_split, not both")
    if not 0.0 < validation_split < 1.0:
        raise ValueError(
            f"validation_split must be in (0, 1), got {validation_split!r}"
        )
    cut = round(len(train_df) * (1.0 - validation_split))
    if cut < 1 or cut >= len(train_df):
        raise ValueError(
            f"validation_split={validation_split} leaves no rows on one side "
            f"of the {len(train_df)}-row frame"
        )
    return train_df.iloc[:cut], train_df.iloc[cut:]


def train_loop(
    target,
    label: str,
    nodes: list,
    values: dict[str, Tensor],
    readers: dict[str, Callable[[Tensor], Tensor]],
    sources: dict[str, SourceNode],
    validate: Callable[[], dict[str, float] | None],
    opt: torch.optim.Optimizer,
    callbacks: Iterable[Callback],
    *,
    epochs: int,
    batch_size: int,
    verbose: int,
    seed: int | None,
    num_workers: int,
) -> None:
    """Run the epoch loop of ``Node.fit`` (one node) and ``fit_jointly`` (all).

    ``target`` is what the callbacks hook: the node or the flow; ``label``
    names it in the progress line. ``readers`` and ``sources`` give the
    network inputs of each batch ([`assemble_inputs`][]). The sources load in
    ``num_workers`` processes, through a
    ``DataLoader`` over the batches of the seeded shuffle. ``validate`` gives
    the validation NLL per node, or None without validation. Each node's
    history gets its own entries. ``seed`` seeds the minibatch shuffle and,
    through ``seeded``, torch's global stream for the loop, keyed
    ``fit/<label>``.
    """
    callbacks = list(callbacks)
    loader = _make_batch_loader(values, sources, batch_size, seed, num_workers)
    with seeded(seed, f"fit/{label}"):
        penalized = _list_penalized_modules(nodes)
        for nd in nodes:
            nd.history.pop("best_epoch", None)
        for cb in callbacks:
            cb.on_fit_begin(target, opt)
        for epoch in range(1, epochs + 1):
            target.train()
            train = _fit_epoch(nodes, values, readers, loader, opt, penalized)
            target.eval()
            val = validate()
            _record_history(nodes, train, val)
            stops = [bool(cb.on_epoch_end(target, epoch, opt)) for cb in callbacks]
            stop = any(stops)
            for nd in nodes:
                nd.history["lr"].append(_read_learning_rates(opt))
            _log_epoch(
                label,
                sum(train.values()),
                None if val is None else sum(val.values()),
                epoch,
                epochs,
                verbose,
                stopped=stop,
            )
            if stop:
                break
        for cb in callbacks:
            cb.on_fit_end(target, opt)
        for nd in nodes:
            nd._finalize_shifts(values)
        target.eval()


def run_lbfgs(
    node: Node, values: dict[str, Tensor], max_iter: int, history_size: int
) -> tuple[int, str]:
    """Minimize the node's mean NLL with L-BFGS and a strong-Wolfe line search.

    The run stops when one iteration lowers the NLL by less than 1e-9;
    ``tolerance_grad`` is 0, so the gradient never ends it. Give the
    iteration count and the stop reason: ``"max_iter"``, ``"max_eval"`` or
    ``"tolerance"``.
    """
    opt = torch.optim.LBFGS(
        node.parameters(),
        lr=1.0,
        max_iter=max_iter,
        history_size=history_size,
        tolerance_grad=0.0,
        tolerance_change=1e-9,
        line_search_fn="strong_wolfe",
    )

    def closure():
        opt.zero_grad()
        loss = -node.row_log_prob(values).mean()
        loss.backward()
        return loss

    opt.step(closure)
    state = next(iter(opt.state.values()))
    if state["n_iter"] >= max_iter:
        return state["n_iter"], "max_iter"
    if state["func_evals"] >= opt.param_groups[0]["max_eval"]:
        return state["n_iter"], "max_eval"
    return state["n_iter"], "tolerance"


def compute_newton_step(
    node: Node, values: dict[str, Tensor]
) -> tuple[float, float, Tensor]:
    """Give the mean NLL, the Newton decrement and the Newton step of a node.

    The step inverts the exact Hessian with the absolute values of its
    eigenvalues, so it always points downhill, and it skips the eigenvalues at
    float64 noise level, so it does not move along a direction the data do not
    identify. The decrement is half the gradient times the step: the NLL
    decrease that the quadratic model of the NLL still expects.
    """
    params = list(node.parameters())
    loss = -node.row_log_prob(values).mean()
    grad = torch.cat(
        [g.flatten() for g in torch.autograd.grad(loss, params, create_graph=True)]
    )
    rows = [torch.autograd.grad(g, params, retain_graph=True) for g in grad]
    hess = torch.stack([torch.cat([h.flatten() for h in row]) for row in rows])
    evals, evecs = torch.linalg.eigh(hess)
    floor = evals.abs().max() * len(evals) * torch.finfo(evals.dtype).eps
    inv = torch.where(evals.abs() > floor, 1 / evals.abs(), 0)
    grad = grad.detach()
    step = evecs @ (inv * (evecs.T @ grad))
    return float(loss.detach()), float(grad @ step) / 2, step


def polish_with_newton(
    node: Node, values: dict[str, Tensor], max_steps: int
) -> tuple[float, int, bool]:
    """Take Newton steps until the decrement is at most ``DECREMENT_TOL``.

    Each step halves its length up to 20 times until the NLL goes down. A step
    that cannot lower the NLL also ends the polish: the NLL is then at its
    float64 resolution, or at a kink of a piecewise smooth transform. Give the
    last decrement, the number of steps, and whether the polish ended on its
    own before ``max_steps``.
    """
    params = list(node.parameters())
    for steps in range(max_steps):
        nll, decrement, step = compute_newton_step(node, values)
        if decrement <= DECREMENT_TOL:
            return decrement, steps, True
        x = parameters_to_vector(params).detach()
        with torch.no_grad():
            for k in range(20):
                vector_to_parameters(x - 0.5**k * step, params)
                if float(-node.row_log_prob(values).mean()) < nll:
                    break
            else:
                vector_to_parameters(x, params)
                return decrement, steps, True
    return compute_newton_step(node, values)[1], max_steps, False


# %% private classes -------------------------------------------------------------------
class _ShuffledBatches:
    """The row batches of one shuffled pass, drawn anew at each iteration.

    A batch of one row is left out: it carries no gradient, and batch norm
    cannot normalize over it.
    """

    def __init__(self, n: int, batch_size: int, generator: torch.Generator | None):
        self.n = n
        self.batch_size = batch_size
        self.generator = generator

    def __iter__(self) -> Iterator[list[int]]:
        """Give the batches of a new permutation of the rows.

        The permutation is drawn at the first batch, not at ``iter``: a
        ``DataLoader`` with workers calls ``iter`` twice per epoch.
        """
        perm = torch.randperm(self.n, generator=self.generator)
        yield from (b.tolist() for b in perm.split(self.batch_size) if len(b) >= 2)


# %% public classes --------------------------------------------------------------------
class FitMixin:
    """The flow's fitting paths, mixed into [`CausalFlowDAG`][tramdag.CausalFlowDAG].

    `fit` and `fit_classical` loop over the nodes; `fit_jointly` trains them
    in one loop. Each node fits itself ([`Node.fit`][tramdag.nodes.Node.fit]).
    """

    @property
    def history(self) -> dict[str, list]:
        """The nodes' histories, one ``{node: value}`` dict per epoch per key.

        The keys are ``"train"``, and ``"val"``, ``"val_epoch"`` and ``"lr"``
        once a fit recorded them. Nodes stop at different epochs. A node that
        stopped earlier repeats its last entry, so a summed curve stays
        defined. A node without entries for a key shows NaN there.
        ``"val_epoch"`` is the longest node's, which is exact while every fit
        validates. Each node's best epoch is in ``node.history["best_epoch"]``.
        """
        out = {}
        for key in ("train", "val", "lr"):
            rows = {name: nd.history[key] for name, nd in self.nodes.items()}
            if key == "train" or any(rows.values()):
                out[key] = _pad_with_last(rows)
        if "val" in out:
            out["val_epoch"] = max(
                (nd.history["val_epoch"] for nd in self.nodes.values()),
                key=len,
            )
        return out

    def history_frame(self) -> pd.DataFrame:
        """Give the nodes' histories as one row per node and train epoch.

        Returns
        -------
        pd.DataFrame
            Columns ``node``, ``epoch`` (from 1), ``train``, ``val`` (NaN in an
            epoch without validation) and one ``lr[k]`` per optimizer group
            ``k`` (NaN in a node without that group), and the boolean
            ``best``, true in one epoch: the best epoch of ``EarlyStopping``
            (``node.history["best_epoch"]``), else the last epoch. The node
            holds the weights of that epoch unless ``restore_best`` is False.
            The minimum of ``val`` need not be the best epoch (``min_delta``,
            ``smoothing``, ``min_epochs``). A node that no ``fit`` trained has
            no rows, and a node that stopped early does not repeat its last
            entry.
        """
        frames = []
        for name, nd in self.nodes.items():
            h = nd.history
            epochs = range(1, len(h["train"]) + 1)
            best = h.get("best_epoch", len(epochs))
            val = dict(zip(h["val_epoch"], h["val"], strict=True))
            frame = pd.DataFrame(
                {
                    "node": name,
                    "epoch": epochs,
                    "train": h["train"],
                    "val": [val.get(e, math.nan) for e in epochs],
                    "best": [e == best for e in epochs],
                }
            )
            lr = pd.DataFrame(h["lr"]).rename(columns="lr[{}]".format)
            frames.append(pd.concat([frame, lr], axis=1))
        return pd.concat(frames, ignore_index=True)

    def warm_start(self, train_df: pd.DataFrame) -> dict[str, dict]:
        """Warm-start every node that has a ``VC`` term.

        Each such node runs [`Node.warm_start`][tramdag.nodes.Node.warm_start].
        Call it before ``fit``.

        Parameters
        ----------
        train_df : pd.DataFrame
            Training rows with every node's column.

        Returns
        -------
        dict[str, dict]
            The reports of the nodes with a ``VC`` term, keyed by node name.

        Raises
        ------
        ValueError
            If no node has a ``VC`` term.
        """
        names = [
            name
            for name, nd in self.nodes.items()
            if any(isinstance(m, VaryingCoefficientModule) for m in nd.shifts.values())
        ]
        if not names:
            raise ValueError("the flow has no VC term to warm-start")
        return {name: self.nodes[name].warm_start(train_df) for name in names}

    def fit(
        self,
        train_df: pd.DataFrame,
        *,
        epochs: int | dict[str, int],
        learning_rate: float | dict[str, float] | None = None,
        batch_size: int = 512,
        validation_data: pd.DataFrame | None = None,
        validation_split: float | None = None,
        verbose: int = 0,
        seed: int | None = None,
        marginal_init: bool = False,
        optimizer: Callable[[Node], torch.optim.Optimizer] | dict | None = None,
        callbacks: Iterable[Callback] | dict = (),
        n_jobs: int = 1,
        num_workers: int = 0,
    ) -> CausalFlowDAG:
        """Fit every node by maximum likelihood, node by node.

        The joint likelihood is a sum of per-node terms with disjoint
        parameters, so fitting the nodes one by one is exact. Each node runs
        [`Node.fit`][tramdag.nodes.Node.fit], whose docstring describes the
        loop, the history and the callback contract. The validation split
        happens once here, so all nodes see the same rows. The nodes fit in
        topological order; with validation data, the nodes with a centered
        ``VC`` fit last, so their validation NLL uses the fitted treatment
        node.

        ``epochs``, ``learning_rate``, ``optimizer`` and ``callbacks`` each
        take one value for every node or a dict keyed by node name. The node
        gets ``value[name]``. A missing key gives the default of ``Node.fit``,
        and a ``collections.defaultdict`` gives its own fallback.
        ``epochs`` has no default, so a missing key raises. A key that names
        no node raises too.

        Parameters
        ----------
        train_df : pd.DataFrame
            Training data, one column per node, plus the sources and side
            columns.
        epochs : int | dict
            Passes over the data, one value or one per node. Required; there
            is no default.
        learning_rate : float | dict, optional
            Adam step size of the default optimizer, one value or one per
            node. The default (None) is 1e-2. A node cannot get both a
            ``learning_rate`` and an ``optimizer``.
        batch_size : int, optional
            Rows per gradient step and per chunk of the validation, by
            default 512.
        validation_data : pd.DataFrame | None, optional
            Validation rows, with the same columns as ``train_df``, by
            default None.
        validation_split : float | None, optional
            As in [`Node.fit`][tramdag.nodes.Node.fit].
        verbose : int, optional
            0 (default) is silent; ``N >= 1`` prints every ``N`` epochs.
        seed : int | None, optional
            Seeds the minibatch shuffling and the random draws of the
            networks, by default None. Every node fits with this ``seed``,
            so a node shuffles and draws as
            [`Node.fit`][tramdag.nodes.Node.fit] with the same ``seed``. The
            result does not depend on the other nodes or on ``n_jobs``.
            Unseeded with ``n_jobs > 1``, one seed is drawn from torch's
            global RNG; see the Notes.
        marginal_init : bool, optional
            As in [`Node.fit`][tramdag.nodes.Node.fit], for every node.
        optimizer : callable | dict | None, optional
            A factory ``f(node) -> Optimizer``, called once per node fit, for
            example ``lambda node: torch.optim.AdamW(node.parameters())``, or
            a dict of factories or optimizer instances by node name. The
            default (None) is ``Adam(lr=1e-2)``. One optimizer instance
            cannot serve every node, so the dict holds the instances.
        callbacks : Iterable[Callback] | dict, optional
            The callbacks of every node, or a dict of callback lists by node
            name, by default none, as in [`Node.fit`][tramdag.nodes.Node.fit].
            A shared shipped callback resets at every node's fit begin, so its
            attributes describe the last node only; a dict gives each node its
            own instances.
        n_jobs : int, optional
            Number of processes, by default 1 (serial, topological order).
            ``n_jobs > 1`` forks ``n_jobs`` workers, one task per node (Linux
            only). A worker runs torch on one thread. With the same ``seed``,
            its result equals a serial fit on one thread; with more threads a
            network can differ in the last bits. Callback state stays in the workers;
            read ``node.history`` instead.
        num_workers : int, optional
            As in [`Node.fit`][tramdag.nodes.Node.fit]: processes that load
            the sources, by default 0. It needs ``n_jobs=1``, because a
            forked worker cannot start processes.

        Returns
        -------
        CausalFlowDAG
            ``self``, fitted, in eval mode.

        Notes
        -----
        Without a ``seed``, ``n_jobs > 1`` draws one from torch's RNG, because
        forked workers would otherwise replay one RNG state. Every worker
        gets this one seed.

        Raises
        ------
        TypeError
            If ``optimizer`` is one optimizer instance instead of a factory
            or a dict.
        KeyError
            If a frame lacks a node column, a dict ``epochs`` lacks a node, or
            a dict key names no node.
        ValueError
            See [`Node.fit`][tramdag.nodes.Node.fit]. Every frame is checked
            before the first node fits. Also if
            a node gets both a ``learning_rate`` and an ``optimizer``, or
            ``n_jobs > 1`` comes with ``num_workers > 0``.
        """
        if isinstance(optimizer, torch.optim.Optimizer):
            raise TypeError(
                "optimizer= of CausalFlowDAG.fit is a factory f(node) -> Optimizer "
                "or a dict of optimizers by node name; got one optimizer instance "
                "for every node"
            )
        train_df, validation_data = split_validation(
            train_df, validation_data, validation_split
        )
        self._check_frames(train_df, validation_data)
        if n_jobs > 1 and num_workers:
            raise ValueError(
                f"fit(n_jobs={n_jobs}) forks workers that cannot start the "
                f"num_workers={num_workers} loading processes; pass one of them"
            )
        if seed is None and n_jobs > 1:
            seed = int(torch.randint(2**62, ()))
        if not isinstance(callbacks, dict):
            callbacks = list(callbacks)
        jobs = _build_node_jobs(
            self.order,
            epochs,
            dict(
                learning_rate=learning_rate,
                optimizer=optimizer,
                callbacks=callbacks,
            ),
            dict(
                batch_size=batch_size,
                validation_data=validation_data,
                verbose=verbose,
                seed=seed,
                marginal_init=marginal_init,
                num_workers=num_workers,
            ),
        )
        self._calibrate(train_df, marginal_init=marginal_init, stacklevel=4)
        later = (
            []
            if validation_data is None
            else [n for n in self.order if self.nodes[n]._list_side_columns()]
        )
        self._fit_nodes(train_df, {n: jobs[n] for n in jobs if n not in later}, n_jobs)
        for name in later:
            jobs[name]["validation_data"] = self._replace_side_columns(
                name, validation_data, batch_size
            )
        self._fit_nodes(train_df, {n: jobs[n] for n in later}, n_jobs)
        return self.eval()

    def _check_frames(
        self, train_df: pd.DataFrame, validation_data: pd.DataFrame | None
    ) -> None:
        """Check every frame for every node, so a bad one fails before any fit."""
        self._tensorize(train_df)
        if validation_data is not None:
            self._tensorize(validation_data)
        for nd in self.nodes.values():
            nd._check_side_columns(train_df)

    def _fit_nodes(self, train_df: pd.DataFrame, jobs: dict, n_jobs: int) -> None:
        """Run ``Node.fit`` for each job, serially or in forked workers.

        The parent calibrates every node before the fork, so the shapes of the
        returned states match.
        """
        global _FORK_JOB
        if n_jobs == 1 or len(jobs) < 2:
            for name, kwargs in jobs.items():
                self.nodes[name].fit(train_df, **kwargs)
            return
        _FORK_JOB = (self, train_df, jobs)
        try:
            with multiprocessing.get_context("fork").Pool(n_jobs) as pool:
                results = pool.map(_fit_in_child, list(jobs))
        finally:
            _FORK_JOB = None
        for name, (state, history) in zip(jobs, results, strict=True):
            self.nodes[name].load_state_dict(state)
            self.nodes[name].history = history
            self.nodes[name].eval()

    def _replace_side_columns(
        self, name: str, df: pd.DataFrame, batch_size: int | None
    ) -> pd.DataFrame:
        """Give a copy of ``df`` with the node's side columns at their live values.

        The live values run in chunks of ``batch_size`` rows.
        """
        nd = self.nodes[name]
        cols = [*nd.parents, *self._list_query_columns(nd)]

        def rows(chunk: dict[str, Tensor], m: int) -> dict[str, Tensor]:
            reps = self._represent(chunk, cols)
            live = self._gather_side_columns(nd, chunk, reps, m)
            return {c: live[c] for c in nd._list_side_columns()}

        live = map_chunks(rows, self._tensorize(df, cols), len(df), batch_size)
        return df.assign(**{c: v.cpu().numpy() for c, v in live.items()})

    def fit_jointly(
        self,
        train_df: pd.DataFrame,
        *,
        epochs: int,
        learning_rate: float | None = None,
        batch_size: int = 512,
        validation_data: pd.DataFrame | None = None,
        validation_split: float | None = None,
        verbose: int = 0,
        seed: int | None = None,
        marginal_init: bool = False,
        optimizer: torch.optim.Optimizer
        | Callable[[CausalFlowDAG], torch.optim.Optimizer]
        | None = None,
        callbacks: Iterable[Callback] = (),
        num_workers: int = 0,
    ) -> CausalFlowDAG:
        """Fit all nodes together: one optimizer, one minibatch loop.

        Each step draws one batch of rows and minimizes the sum of the nodes'
        mean NLLs. The optimum is that of [`fit`][tramdag.flow.CausalFlowDAG.fit];
        the training dynamics differ. One learning-rate schedule and one stop
        rule act on the summed NLL, which is the protocol of the reference
        implementation. Each node's history gets its own train and validation
        NLL per epoch, so ``flow.history``, ``history_frame`` and
        ``plot_training`` read a joint fit as they read a per-node one.

        Parameters
        ----------
        train_df : pd.DataFrame
            Training data, one column per node, plus the sources and side
            columns.
        epochs : int
            Passes over the data. Required; there is no default.
        learning_rate : float, optional
            As in [`Node.fit`][tramdag.nodes.Node.fit].
        batch_size : int, optional
            Rows per gradient step and per chunk of the validation, by
            default 512.
        validation_data : pd.DataFrame | None, optional
            Validation rows, with the same columns as ``train_df``, by
            default None. A centered
            ``VC`` validates against the live propensity of its treatment
            node.
        validation_split : float | None, optional
            As in [`Node.fit`][tramdag.nodes.Node.fit].
        verbose : int, optional
            0 (default) is silent; ``N >= 1`` prints the summed NLLs every
            ``N`` epochs and on the final epoch.
        seed : int | None, optional
            Seeds the minibatch shuffling and the random draws of the
            networks, by default None. The row order of every epoch is that
            of ``fit`` with the same ``seed``; the network draws come from
            one stream for the whole flow.
        marginal_init : bool, optional
            As in [`Node.fit`][tramdag.nodes.Node.fit], for every node.
        optimizer : torch.optim.Optimizer | callable | None, optional
            A torch optimizer over ``flow.parameters()``, or a factory
            ``f(flow) -> Optimizer``. The default (None) is
            ``Adam(lr=1e-2)``.
        callbacks : Iterable[Callback], optional
            As in [`Node.fit`][tramdag.nodes.Node.fit], but every hook gets
            the flow instead of a node. ``EarlyStopping`` then tracks the
            summed validation NLL and restores the whole flow.
        num_workers : int, optional
            As in [`Node.fit`][tramdag.nodes.Node.fit]. A batch loads each
            source once for all the nodes that read it.

        Returns
        -------
        CausalFlowDAG
            ``self``, fitted, in eval mode.

        Raises
        ------
        ValueError
            See [`Node.fit`][tramdag.nodes.Node.fit].
        KeyError
            If a frame lacks a node column.
        """
        check_learning_rate(learning_rate, optimizer)
        train_df, validation_data = split_validation(
            train_df, validation_data, validation_split
        )
        self._check_frames(train_df, validation_data)
        self._calibrate(train_df, marginal_init=marginal_init, stacklevel=4)
        nodes = [self.nodes[name] for name in self.order]
        side = [c for nd in nodes for c in nd._list_side_columns()]
        values = self._tensorize(
            train_df, [*self.order, *self.sources, *dict.fromkeys(side)]
        )
        opt = make_optimizer(self, optimizer, learning_rate)
        train_loop(
            self,
            "joint",
            nodes,
            values,
            {name: self.nodes[name].represent for name in self._read_by_networks},
            self.sources,
            lambda: (
                None
                if validation_data is None
                else self.nll(validation_data, batch_size=batch_size)
            ),
            opt,
            callbacks,
            num_workers=num_workers,
            epochs=epochs,
            batch_size=batch_size,
            verbose=verbose,
            seed=seed,
        )
        return self

    def fit_classical(
        self,
        train_df: pd.DataFrame,
        *,
        max_iter: int = 5000,
        history_size: int = 50,
    ) -> dict:
        """Fit an all-``ls`` model the classical way, node by node.

        Each node runs [`Node.fit_classical`][tramdag.nodes.Node.fit_classical]:
        float64, full batch, L-BFGS and Newton. The joint objective is a sum of per-node
        terms with disjoint parameters, so the per-node optima are the joint
        one. Any term other than a simple intercept or ``LS`` raises before a
        node is fitted.

        Parameters
        ----------
        train_df : pd.DataFrame
            Training data, one column per node.
        max_iter : int, optional
            Upper limit on L-BFGS iterations and Newton steps per node, by
            default 5000.
        history_size : int, optional
            L-BFGS memory, by default 50.

        Returns
        -------
        dict
            ``converged`` (every node converged), ``final_nll`` (the sum of
            the per-node mean NLLs), ``seconds``, the fitted ``coefficients``
            as ``{node: {parent: array}}`` (a node without ``LS`` terms is
            absent), and ``nodes``, the per-node reports.

        Warns
        -----
        UserWarning
            For each node that did not converge.

        Raises
        ------
        ValueError
            If a term is not classical, an ordinal value is not a level index,
            or a node's calibration refuses the frame.
        KeyError
            If the frame lacks a node column.
        """
        for nd in self.nodes.values():
            nd._check_classical()
        self._tensorize(train_df)
        self._calibrate(train_df, stacklevel=4)
        reports = {
            name: self.nodes[name].fit_classical(
                train_df, max_iter=max_iter, history_size=history_size
            )
            for name in self.order
        }
        return {
            "converged": all(r["converged"] for r in reports.values()),
            "final_nll": sum(r["final_nll"] for r in reports.values()),
            "seconds": sum(r["seconds"] for r in reports.values()),
            "coefficients": {
                n: r["coefficients"] for n, r in reports.items() if r["coefficients"]
            },
            "nodes": reports,
        }
