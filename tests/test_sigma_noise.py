"""The sigma noise model: dataset batches and flow fit on synthetic inputs, noise on the real model."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from hubersed.detect.utils import load_flow_checkpoint
from hubersed.mocks.noise import N_WAVE, SigmaNoise, fit_sigma_flow, logsigma_batches
from hubersed.paths import PATHS

# spender builds its z-score step with nflows AffineTransform, which nflows deprecates
nflows_affine = pytest.mark.filterwarnings("ignore:Use PointwiseAffineTransform:DeprecationWarning")


def test_logsigma_batches(tmp_path):
    """Each spectrum is log10(norm / sqrt(w)) on valid pixels and 0 elsewhere and at both ends."""
    (tmp_path / "data").mkdir()
    w = np.array([[4.0, 4.0, 0.0, 1.0, 4.0], [1.0, 0.25, 4.0, 4.0, 1.0]], dtype=np.float32)
    table = pa.table(
        {
            "w": pa.array(list(w)),
            "norm": np.array([2.0, 10.0], dtype=np.float32),
            "z": np.array([0.1, 0.2], dtype=np.float32),
            "zerr": np.zeros(2, dtype=np.float32),
            "target_id": np.array([7, 3]),
        }
    )
    pq.write_table(table, tmp_path / "data" / "train-00000-of-00001.parquet")
    (b,) = logsigma_batches(tmp_path, [3, 7])
    assert b["target_id"].tolist() == [7, 3]
    assert b["w"].tolist() == [[False, True, False, True, False], [False, True, True, True, False]]
    expected = [
        [0, np.log10(1.0), 0, np.log10(2.0), 0],
        [0, np.log10(20.0), np.log10(5.0), np.log10(5.0), 0],
    ]
    np.testing.assert_allclose(b["spec"], expected, atol=1e-12)
    assert (b["z"] == 0).all()
    np.testing.assert_allclose(b["z_true"], [0.1, 0.2])


@nflows_affine
def test_fit_sigma_flow(tmp_path):
    """The saved flow is the best validation epoch and reloads with its scalers and range."""
    rng = np.random.default_rng(0)
    log10_a = rng.uniform(-0.5, 1.5, 600)
    latents = {
        "split": np.repeat(["train", "validation", "test"], [400, 100, 100]),
        "log10_A": log10_a,
        "s": (rng.normal(size=(600, 3)) + log10_a[:, None]).astype(np.float32),
    }
    ck = fit_sigma_flow(latents, epochs=4, batch=100, hidden=8, transforms=2)
    tr = latents["split"] == "train"
    assert ck["log10_A_range"] == (log10_a[tr].min(), log10_a[tr].max())
    assert len(ck["history"]["train"]) == len(ck["history"]["validation"]) == 4
    torch.save(ck, tmp_path / "flow.pt")
    flow, _ = load_flow_checkpoint(tmp_path / "flow.pt")
    va = latents["split"] == "validation"
    c = (log10_a[va, None] - ck["log10_A_mean"]) / ck["log10_A_std"]
    with torch.no_grad():
        lp = flow.log_prob(
            torch.from_numpy(latents["s"][va]).float(), context=torch.from_numpy(c).float()
        )
    assert -lp.mean().item() == pytest.approx(min(ck["history"]["validation"]), rel=1e-6)


@pytest.mark.data
@nflows_affine
def test_sigma_noise_real_checkpoints():
    """Masked pixels get zero weight and noise at the interpolated sigma; elsewhere the drawn one."""
    ckpt = PATHS["DATA"] / "checkpoints"
    noise = SigmaNoise(
        ckpt / "desi_logsigma_flow_10x128.pt", ckpt / "spender_desi_logsigma_10latent.pt"
    )
    with pytest.raises(ValueError):
        noise.sigma([10 ** (noise.log10_a_range[0] - 0.1)])
    torch.manual_seed(0)
    flux = np.ones((200, N_WAVE))
    spec, w = noise.add(flux, np.full(200, 10.0), np.random.default_rng(0))
    covered = ~noise.sky
    covered[[0, -1]] = False  # the decoder excludes the first and last DESI pixels
    assert np.isfinite(w).all() and ((w > 0) == covered).all()
    torch.manual_seed(0)
    sigma = noise.sigma(np.full(200, 10.0))
    filled = np.stack([np.interp(noise.wave, noise.wave[s > 0], s[s > 0]) for s in sigma])
    gap = ((spec - flux) / filled)[w == 0]
    assert abs(gap.mean()) < 0.01 and abs(gap.std() - 1) < 0.01
    pull = ((spec - flux) * np.sqrt(w))[w > 0]
    assert abs(pull.mean()) < 0.01 and abs(pull.std() - 1) < 0.01
