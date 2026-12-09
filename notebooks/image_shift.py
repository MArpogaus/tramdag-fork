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
# # An image shift: a context column read by a user network
#
# A context column is a numeric column outside the DAG that a term network
# reads. Here each row has an image, and the column `img_id` holds its
# integer ID. An input transform maps the ID to the image, and a small CNN
# gives the shift of the outcome. [`docs/networks.md`](../docs/networks.md)
# holds the rules of context columns and the contract of the network.
#
# The data are synthetic, so every fitted number has a known truth: the age
# coefficient, the shift of each image and a counterfactual.

# %%
import tempfile
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

from tramdag import CS, LS, CausalFlowDAG, ContinuousNode, plot_marginals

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
# ## The lookup and the network
#
# The lookup is a frozen dataclass; the cell applies `dataclass(frozen=True)`
# after the class body. It holds the path of a `.npy` file, not the images,
# so the spec pickles small. It reads the file at each call with
# `mmap_mode="r"` and returns the images in the dtype and on the device of
# the ID column. A class at module level pickles, so the flow saves and
# loads.
#
# The network gets the joined parents `x` and one tensor per context column,
# here the images of shape `(n, 8, 8)`. The term has no parents, so `x` has
# the width 0.

# %%
folder = Path(tempfile.mkdtemp())
np.save(folder / "images.npy", images)


class ImageLookup:
    """Map a column of image IDs to the images of a `.npy` file."""

    path: str

    def __call__(self, x, train):
        """Give the images of the IDs in `x`, shape `(n, 8, 8)`."""
        stack = np.load(self.path, mmap_mode="r")
        ids = x[:, 0].long().cpu().numpy()
        return torch.as_tensor(np.asarray(stack[ids]), dtype=x.dtype, device=x.device)


ImageLookup = dataclass(frozen=True)(ImageLookup)


class ImageNet(nn.Module):
    """A small CNN: one convolution, global average pooling, a linear head."""

    def __init__(self, n_in, n_out):
        super().__init__()
        self.conv = nn.Conv2d(1, 4, 3, padding=1)
        self.head = nn.Linear(4, n_out, bias=False)

    def forward(self, x, img):
        """Give the shift of each image, shape `(n, 1)`; `x` has the width 0."""
        h = torch.relu(self.conv(img.unsqueeze(1))).mean(dim=(2, 3))
        return self.head(h)


spec = {
    "age": ContinuousNode(),
    "y": ContinuousNode(
        LS("age")
        + CS(
            context=["img_id"],
            net=ImageNet,
            input_transform={"img_id": ImageLookup(str(folder / "images.npy"))},
        )
    ),
}
flow = CausalFlowDAG(spec, seed=0)
print(flow.context)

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
assert abs(beta_hat - BETA) < 0.01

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
assert np.abs(g_hat - truth).max() < 0.5
assert np.corrcoef(g_hat, truth)[0, 1] > 0.95

fig, ax = plt.subplots(figsize=(4, 4))
ax.scatter(truth, g_hat)
ax.axline((0, 0), slope=1, color="grey", lw=0.8)
ax.set(xlabel=r"$g(k) - g(0)$", ylabel="swap difference", title="image shifts")
plt.show()

# %% [markdown]
# ## Save and load
#
# The checkpoint pickles the lookup with its path and the class `ImageNet`
# by name. A class that a notebook defines loads only in a process that
# defines it.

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
# `sample(context=val)` draws one row per row of `val`, with the image of
# that row held fixed. The counterfactual passes the factual rows twice: as
# the latents and as the context. Under `do(age=70)` the data-generating
# counterfactual is $y + \beta\,(\text{age} - 70)$, because $\varepsilon$ and
# the image stay.

# %%
draw = flow.sample(seed=0, context=val)
assert draw.index.equals(val.index)

factual = val.iloc[:200]
cf = flow.sample(u=flow.abduct(factual), do={"age": 70.0}, context=factual)
cf_true = factual["y"] + BETA * (factual["age"] - 70.0)
print(f"mean counterfactual error {np.abs(cf['y'] - cf_true).mean():.3f}")
assert np.abs(cf["y"] - cf_true).mean() < 0.15

# %% [markdown]
# ## Marginals
#
# Age and the images are independent here, so the drawn marginals match the
# data. With a dependence between nodes and context columns they would not
# ([`plot_marginals`](../docs/api/plots.md)).

# %%
plot_marginals(flow, val, seed=0)
plt.show()
