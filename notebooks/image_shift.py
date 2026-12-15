# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # An image shift: an image source read by a CNN
#
# A source is a given input outside the DAG. Here each row has an image, and
# the column `img_id` holds its integer ID. The source `ImageSourceNode` maps
# the ID to the image, and the shipped `CNN` gives the shift of the outcome.
# [`docs/networks.md`](../docs/networks.md) holds the rules of sources and
# the contract of the network.
#
# The data are synthetic, so every fitted number has a known truth: the age
# coefficient, the shift of each image and a counterfactual.

# %%
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from tramdag import (
    CNN,
    CS,
    LS,
    CausalFlowDAG,
    ContinuousNode,
    ImageSourceNode,
    SourceNode,
    plot_dag,
    plot_marginals,
)

# %% [markdown]
# ## The data
#
# There are 30 images of 8 x 8 pixels, drawn independent of age. The shift of
# an image is $g(\text{img}) = 1.5\,\overline{\text{img}}$, 1.5 times its mean
# brightness. The outcome is
# $y = \varepsilon - \beta\,\text{age} - g(\text{img})$ with
# $\varepsilon \sim \mathrm{Logistic}(0, 1)$ and $\beta = 0.05$. A continuous
# node adds its shift on the latent scale, so the fitted shift of `age` is
# $\beta$ and the fitted shift of an image is $g$, up to a constant.

# %%
BETA = 0.05
N_IMAGES = 30
rng = np.random.default_rng(0)
levels = rng.uniform(-1.0, 1.0, N_IMAGES)
images = (levels[:, None, None] + 0.5 * rng.normal(size=(N_IMAGES, 8, 8))).astype(
    np.float32
)
g_true = 1.5 * images.mean(axis=(1, 2))


def simulate(n, seed):
    r = np.random.default_rng(seed)
    age = r.normal(60.0, 10.0, n)
    img_id = r.integers(N_IMAGES, size=n)
    eps = r.logistic(size=n)
    y = eps - BETA * age - g_true[img_id]
    return pd.DataFrame({"age": age, "img_id": img_id, "y": y, "eps": eps})


train = simulate(3000, seed=1)
val = simulate(1000, seed=2)
train.head()

# %% [markdown]
# ## The source and the network
#
# `ImageSourceNode` holds the path of a `.npy` file, not the images, so the
# spec pickles small. It reads the file at each call, memory-mapped, and
# gives the images in the dtype and on the device of the ID column.
#
# `CS("img_id", net=CNN)` names the source as a parent. The network gets the
# node parents `x` and the images, of shape `(n, 8, 8)`. The term has no node
# parent, so `x` has the width 0. The DAG draws the source as a dashed box:
# the spec does not model its causes.

# %%
folder = Path(tempfile.mkdtemp())
np.save(folder / "images.npy", images)

spec = {
    "img_id": ImageSourceNode(folder / "images.npy"),
    "age": ContinuousNode(),
    "y": ContinuousNode(LS("age") + CS("img_id", net=CNN)),
}
flow = CausalFlowDAG(spec, seed=0)
print(flow.sources)
plot_dag(flow.spec)
plt.show()

# %% [markdown]
# ## Fit
#
# The fit reads `img_id` from the training frame like any other column. The
# validation and every query run one batch over all rows
# ([`docs/fitting.md`](../docs/fitting.md)). With little memory, pass a
# smaller `validation_data`, as here.

# %%
flow.fit(
    train,
    epochs=300,
    batch_size=500,
    learning_rate=1e-2,
    validation_data=val.iloc[:500],
    seed=0,
)
beta_hat = float(flow.ls_coefficients()["y"]["age"][0])
print(f"age coefficient {beta_hat:.4f}, truth {BETA}")
assert abs(beta_hat - BETA) < 0.025

# %% [markdown]
# ## The shift of each image
#
# `shift_curve` reads a term of one parent only. The swap difference reads the
# image term ([`docs/interpretation.md`](../docs/interpretation.md)): the
# latent of a row with image $k$ minus the latent of the same row with the
# reference image 0. No other term reads `img_id`, so the difference is
# $g(k) - g(0)$.

# %%
rows = pd.DataFrame({"age": 60.0, "y": 0.0, "img_id": np.arange(N_IMAGES)})
reference = rows.assign(img_id=0)
g_hat = flow.abduct(rows)["y"].to_numpy() - flow.abduct(reference)["y"].to_numpy()
truth = g_true - g_true[0]
print(f"largest error of an image shift {np.abs(g_hat - truth).max():.3f}")
assert np.abs(g_hat - truth).max() < 0.7
assert np.corrcoef(g_hat, truth)[0, 1] > 0.95

fig, ax = plt.subplots(figsize=(4, 4))
ax.scatter(truth, g_hat)
ax.axline((0, 0), slope=1, color="grey", lw=0.8)
ax.set(xlabel=r"$g(k) - g(0)$", ylabel="swap difference", title="image shifts")
plt.show()

# %% [markdown]
# ## A source of your own
#
# A new source type subclasses `SourceNode` and defines `load`. This one reads
# the same file and scales each image. The options are the keyword arguments
# of `__init__`, assigned to `self`. Put the class in an importable module, so
# that a checkpoint can load it in another process.


# %%
class ScaledImageSourceNode(SourceNode):
    """Give the images of the IDs, times a scale."""

    def __init__(self, data_path, scale=2.0):
        self.data_path, self.scale = str(data_path), scale

    def load(self, x):
        """Read the images of the IDs in ``x`` from the file."""
        ids = x.view(-1).long().cpu().numpy()
        images = np.load(self.data_path, mmap_mode="r")[ids]
        return self.scale * torch.as_tensor(images, device=x.device, dtype=x.dtype)


ids = torch.arange(3.0).view(-1, 1)
scaled = ScaledImageSourceNode(folder / "images.npy")
assert torch.equal(scaled.load(ids), 2 * flow.sources["img_id"].load(ids))

# %% [markdown]
# ## Save and load
#
# The checkpoint holds the source with its absolute path and the class `CNN`
# by its import path, so it loads in any process that can read the file.

# %%
flow.save(folder / "flow.pt")
loaded = CausalFlowDAG.load(folder / "flow.pt")
assert np.array_equal(loaded.log_prob(val), flow.log_prob(val))

# %% [markdown]
# ## Queries split by rows
#
# `log_prob`, `pmf`, `density` and a continuous `abduct` give the same rows
# when split by rows, so a large query runs in chunks.

# %%
chunks = [flow.log_prob(val.iloc[i : i + 250]) for i in range(0, len(val), 250)]
assert np.allclose(np.concatenate(chunks), flow.log_prob(val))

# %% [markdown]
# ## Sampling and a counterfactual
#
# `sample(sources=val)` draws one row per row of `val`, with the image of
# that row held fixed. The counterfactual passes the factual rows twice: as
# the latents and as the sources. Under `do(age=70)` the data-generating
# counterfactual is $y + \beta\,(\text{age} - 70)$, because $\varepsilon$ and
# the image stay.

# %%
draw = flow.sample(seed=0, sources=val)
assert draw.index.equals(val.index)

factual = val.iloc[:200]
cf = flow.sample(u=flow.abduct(factual), do={"age": 70.0}, sources=factual)
cf_true = factual["y"] + BETA * (factual["age"] - 70.0)
print(f"mean counterfactual error {np.abs(cf['y'] - cf_true).mean():.3f}")
assert np.abs(cf["y"] - cf_true).mean() < 0.25

# %% [markdown]
# ## An image swap
#
# The swap changes the image of a row and keeps its latent $\varepsilon$:
# what would $y$ have been with another image? The latents come from the
# factual rows, and `sources` carries the swapped frame. The data-generating
# counterfactual is $y + g(k) - g(k')$ for the image $k$ replaced by $k'$.
#
# Abducting from the swapped frame gives the factual outcome back, because
# the swapped frame holds the factual `y` next to the new image.

# %%
swapped = factual.assign(img_id=(factual["img_id"] + 1) % N_IMAGES)
swap = flow.sample(u=flow.abduct(factual), sources=swapped)
swap_true = factual["y"] + g_true[factual["img_id"]] - g_true[swapped["img_id"]]
print(f"mean swap error {np.abs(swap['y'] - swap_true).mean():.3f}")
assert np.abs(swap["y"] - swap_true).mean() < 0.22

back = flow.sample(u=flow.abduct(swapped), sources=swapped)
assert np.allclose(back["y"], factual["y"], atol=1e-3)

# %% [markdown]
# ## Marginals
#
# Age and the images are independent here, so the drawn marginals match the
# data. With a dependence between nodes and sources they would not
# ([`plot_marginals`](../docs/api/plots.md)).

# %%
plot_marginals(flow, val, seed=0)
plt.show()
