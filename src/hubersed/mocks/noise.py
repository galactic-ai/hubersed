"""DESI-like noise for mock spectra from the sigma flow and the sigma spender.

A spender autoencoder is trained on DESI log10 sigma spectra (``logsigma_batches`` builds its
dataset). A flow, p(s | log10 A), is fitted to its latents (``encode_logsigma``,
``fit_sigma_flow``). Decoded at z = 0, a latent is log10 sigma on the DESI observed grid, in the
units of A (1e-17 erg/s/cm^2/A). ``SigmaNoise`` uses both to add noise to mocks, and
``write_noisy_mocks`` noises a mock h5 file into a spender dataset.
"""

import copy
import hashlib
import multiprocessing as mp

import astropy.units as u
import h5py
import numpy as np
import torch
from datasets import Value
from spender import load_model
from spender.data.dataset import get_features, write_dataset
from spender.data.desi import DESI
from spender.flow import NeuralDensityEstimator
from spender.instrument import get_skyline_mask
from tqdm import tqdm

from hubersed.conversion import to_flambda
from hubersed.detect.quantities import normalize_spectra
from hubersed.detect.utils import load_flow_checkpoint
from hubersed.io.parquet import iter_batches

N_WAVE = len(DESI._wave_obs)
SPLITS = ("train", "validation", "test")


def normalize_mock_fluxes(fluxes, wavelength, z):
    """Convert mock fluxes to DESI f_lambda units and divide each by its rest-frame median.

    The median is taken over rest-frame 5300-5850 A, as ``normalize_spectra`` does.

    Parameters
    ----------
    fluxes : np.ndarray
        Mock fluxes in maggies, shape ``(N, L)``, as the mock h5 files store them.
    wavelength : torch.Tensor
        Observed wavelength in Angstrom, shape ``(L,)``.
    z : np.ndarray
        Mock redshifts, shape ``(N,)``.

    Returns
    -------
    flux : torch.Tensor
        Normalized f_lambda, shape ``(N, L)``.
    norm : torch.Tensor
        The median, A, in 1e-17 erg/s/cm^2/A, shape ``(N,)``. Zero where it fails.
    good : torch.Tensor
        True where the median is finite and not zero, shape ``(N,)``.
    """
    flambda = to_flambda(wavelength.numpy() * u.AA, fluxes * u.mgy).value
    return normalize_spectra(torch.from_numpy(flambda), torch.tensor(z), wavelength, inplace=False)


def logsigma_batches(source, target_id):
    """Yield spender dataset batches of DESI log10 sigma spectra, sigma = norm / sqrt(w).

    w is 1 on pixels with DESI inverse variance and 0 elsewhere, and 0 at the first and last
    pixel, where the decoder returns 0 at z = 0. z is 0, so spender fits the observed frame; the
    redshift is kept as ``z_true``. Rows come in source order.

    Parameters
    ----------
    source : str or Path
        A DESI spender Parquet dataset with ``w``, ``norm``, ``z``, ``zerr`` and ``target_id``.
    target_id : array_like
        TARGETIDs to keep.

    Yields
    ------
    dict
        Columns ``spec``, ``w``, ``z``, ``zerr``, ``norm``, ``z_true`` and ``target_id``, for
        ``spender.data.dataset.write_dataset`` with ``logsigma_features()``.
    """
    for b in iter_batches(source, ["w", "norm", "z", "zerr", "target_id"], target_id=target_id):
        norm = b["norm"].astype(np.float64)

        valid = b["w"] > 0
        valid[:, [0, -1]] = False

        sigma = norm[:, None] / np.sqrt(np.where(valid, b["w"], 1.0))

        yield {
            "spec": np.where(valid, np.log10(sigma), 0.0),
            "w": valid,
            "z": np.zeros(norm.size),
            "zerr": b["zerr"],
            "norm": norm,
            "z_true": b["z"],
            "target_id": b["target_id"],
        }


def logsigma_features():
    """Return the dataset features of ``logsigma_batches``, on the full DESI grid."""
    features = get_features(len(DESI._wave_obs), ["target_id"])
    features["z_true"] = Value("float32")
    return features


def encode_logsigma(spender_file, dataset, device="cpu"):
    """Encode every spectrum of a log10 sigma dataset with the sigma spender.

    Parameters
    ----------
    spender_file : str or Path
        The log10 sigma spender autoencoder.
    dataset : str or Path
        A dataset written from ``logsigma_batches``.
    device : str or torch.device
        Where the encoder runs.

    Returns
    -------
    dict
        ``target_id``, ``split``, ``log10_A`` and the latents ``s``, split by split in
        ``SPLITS`` order and file order within a split.
    """
    model = load_model(str(spender_file), DESI(), map_location="cpu", weights_only=False)
    model = model.float().eval().to(device)

    cols = {k: [] for k in ("target_id", "split", "log10_A", "s")}

    with torch.no_grad():
        for split in SPLITS:
            batches = iter_batches(
                dataset, ["spec", "norm", "target_id"], split=split, batch_size=512
            )

            for b in tqdm(batches, desc=f"encode {split}"):
                cols["s"].append(model.encode(torch.from_numpy(b["spec"]).to(device)).cpu().numpy())
                cols["log10_A"].append(np.log10(b["norm"]))
                cols["target_id"].append(b["target_id"])
                cols["split"].append(np.full(b["norm"].size, split))

    return {k: np.concatenate(v) for k, v in cols.items()}


def fit_sigma_flow(latents, epochs=600, batch=10_000, hidden=128, transforms=10, seed=0):
    """Fit the flow p(s | log10 A) on the train split, keeping the best validation epoch.

    The flow is spender's NeuralDensityEstimator (MAF), with one context feature, log10 A
    standardized on the train split, and latents standardized through its ``initial_pos``.
    It trains on the CPU with Adam and a one-cycle learning rate stepped per batch.

    Parameters
    ----------
    latents : dict
        ``split``, ``log10_A`` and ``s``, as ``encode_logsigma`` returns them.
    epochs, batch : int
        Training epochs and batch size.
    hidden, transforms : int
        Hidden features per layer and number of autoregressive transforms.
    seed : int
        Seed of torch's global random state, set before the flow is built.

    Returns
    -------
    dict
        The checkpoint: ``state_dict`` of the best validation epoch, ``hidden_features``,
        ``num_transforms``, ``s_mean``, ``s_std``, ``log10_A_mean``, ``log10_A_std``,
        ``log10_A_range`` (train split min and max) and the loss ``history``.
    """
    torch.manual_seed(seed)

    tr, va = latents["split"] == "train", latents["split"] == "validation"
    s_mean, s_std = latents["s"][tr].mean(0), latents["s"][tr].std(0)
    a_mean, a_std = latents["log10_A"][tr].mean(), latents["log10_A"][tr].std()

    s = torch.from_numpy(latents["s"]).float()
    c = torch.from_numpy((latents["log10_A"][:, None] - a_mean) / a_std).float()

    flow = NeuralDensityEstimator(
        dim=s.shape[1],
        initial_pos={"bounds": [[m, m] for m in s_mean.tolist()], "std": s_std.tolist()},
        hidden_features=hidden,
        num_transforms=transforms,
        context_features=1,
    )
    opt = torch.optim.Adam(flow.parameters(), lr=1e-3)
    n_step = int(np.ceil(tr.sum() / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=2e-3, steps_per_epoch=n_step, epochs=epochs
    )

    s_tr, c_tr = s[tr], c[tr]
    history = {"train": [], "validation": []}

    bar = tqdm(range(epochs), desc="flow")

    for _ in bar:
        losses = []
        for idx in torch.split(torch.randperm(len(s_tr)), batch):
            opt.zero_grad()
            loss = -flow.log_prob(s_tr[idx], context=c_tr[idx]).mean()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())

        with torch.no_grad():
            history["validation"].append(-flow.log_prob(s[va], context=c[va]).mean().item())

        history["train"].append(float(np.mean(losses)))

        bar.set_postfix(train=history["train"][-1], validation=history["validation"][-1])

        if history["validation"][-1] == min(history["validation"]):
            best = copy.deepcopy(flow.state_dict())

    return {
        "state_dict": best,
        "hidden_features": hidden,
        "num_transforms": transforms,
        "s_mean": s_mean,
        "s_std": s_std,
        "log10_A_mean": a_mean,
        "log10_A_std": a_std,
        "log10_A_range": (latents["log10_A"][tr].min(), latents["log10_A"][tr].max()),
        "history": history,
    }


class SigmaNoise:
    """Draw per-pixel sigma for mocks and add Gaussian noise to them.

    Pixels on spender's sky-line mask, where spender gives DESI spectra zero weight and the
    decoder was never trained, and the pixels the decoder does not cover get no drawn sigma.
    ``add`` gives them noise at the sigma interpolated from their neighbours and weight 0.

    Parameters
    ----------
    flow_file : str or Path
        Flow checkpoint as ``fit_sigma_flow`` returns it, saved with ``torch.save``.
    spender_file : str or Path
        The log10 sigma spender autoencoder.
    device : str or torch.device
        Where the flow and the decoder run.
    """

    def __init__(self, flow_file, spender_file, device="cpu"):
        self.device = torch.device(device)

        self.flow, checkpoint = load_flow_checkpoint(flow_file, map_location="cpu")
        self.flow.to(self.device)

        self.log10_a_mean = float(checkpoint["log10_A_mean"])
        self.log10_a_std = float(checkpoint["log10_A_std"])
        self.log10_a_range = tuple(float(a) for a in checkpoint["log10_A_range"])

        model = load_model(str(spender_file), DESI(), map_location="cpu", weights_only=False)
        self.spender = model.float().eval().to(self.device)

        self.sky = get_skyline_mask(DESI._wave_obs)[:N_WAVE].numpy()
        self.wave = DESI._wave_obs[:N_WAVE].numpy()

    def in_range(self, norm):
        """Return True where log10 ``norm`` lies inside the range the flow was trained on."""
        log10_a = np.log10(norm)
        return (log10_a >= self.log10_a_range[0]) & (log10_a <= self.log10_a_range[1])

    def sigma(self, norm):
        """Draw one sigma spectrum per mock, in units of the mock's normalized flux.

        The flow draws use torch's global random state; seed it with ``torch.manual_seed``.

        Parameters
        ----------
        norm : array_like
            Each mock's normalization A, shape ``(N,)``. All must be inside the trained range.

        Returns
        -------
        sigma : numpy.ndarray
            Sigma divided by ``norm``, shape ``(N, N_WAVE)``, 0 on masked pixels.
        """
        norm = np.asarray(norm, dtype=np.float64)

        if not self.in_range(norm).all():
            raise ValueError(f"norm outside the trained log10 A range {self.log10_a_range}")

        context = (np.log10(norm)[:, None] - self.log10_a_mean) / self.log10_a_std

        with torch.no_grad():
            s = self.flow.sample(1, context=torch.from_numpy(context).float().to(self.device))
            z = torch.zeros(len(norm), device=self.device)

            # decode on the decoder's grid, then resample to the DESI grid at z = 0
            restframe = self.spender.decode(s[:, 0])
            log_sigma, valid = self.spender.decoder.transform(
                restframe, instrument=self.spender.encoder.instrument, z=z, return_valid=True
            )

        use = valid[:, :N_WAVE].cpu().numpy() & ~self.sky
        log_sigma = log_sigma[:, :N_WAVE].cpu().numpy()

        return np.where(use, 10.0**log_sigma / norm[:, None], 0.0)

    def add(self, flux, norm, rng):
        """Add noise to normalized noise-free mocks.

        Parameters
        ----------
        flux : numpy.ndarray
            Noise-free flux divided by ``norm``, shape ``(N, N_WAVE)``.
        norm : array_like
            Each mock's normalization A, shape ``(N,)``.
        rng : numpy.random.Generator
            Source of the Gaussian noise.

        Returns
        -------
        spec : numpy.ndarray
            Noisy normalized flux. Pixels with no drawn sigma get noise at the sigma
            interpolated linearly in wavelength from the pixels that have one.
        w : numpy.ndarray
            Inverse variance of ``spec`` from the drawn sigma, 0 where there is none, as
            spender gives DESI on its sky-line mask.
        """
        sigma = self.sigma(norm)
        w = np.divide(1.0, sigma**2, out=np.zeros_like(sigma), where=sigma > 0)
        filled = np.stack([np.interp(self.wave, self.wave[s > 0], s[s > 0]) for s in sigma])
        return flux + rng.normal(0.0, filled), w


BLOCK = 1024  # mocks per worker task; the seeds follow the block index
_W = {}  # per-worker state set by _init_noise_worker


def _init_noise_worker(input_file, flow_file, spender_file, device, seed, start=0, bank_file=None):
    """Load the noise model, the mock h5 and the bank's empty pixels in this worker, on one torch thread."""
    torch.set_num_threads(1)
    _W["noise"] = SigmaNoise(flow_file, spender_file, device=device)
    _W["h5"] = h5py.File(input_file, "r")
    _W["wavelength"] = torch.tensor(_W["h5"]["wavelength"][:])
    _W["seed"], _W["start"], _W["empty"] = seed, start, None
    # read here: a large argument makes spawn start the workers one at a time
    if bank_file is not None:
        with np.load(bank_file) as b:
            _W["empty"] = b["empty"]


def _noisy_block(block):
    """Return the size of mock block ``block`` and its kept noisy mocks as dataset columns.

    The columns are None when no mock of the block is kept.
    """
    h, noise, wavelength = _W["h5"], _W["noise"], _W["wavelength"]
    global_block = _W["start"] // BLOCK + block
    torch_seed, numpy_seed = np.random.SeedSequence([_W["seed"], global_block]).spawn(2)
    torch.manual_seed(int(torch_seed.generate_state(1)[0]))
    rng = np.random.default_rng(numpy_seed)

    i = block * BLOCK
    z = h["priors/redshifts"][i : i + BLOCK]
    flux, norm, good = normalize_mock_fluxes(h["fluxes"][i : i + BLOCK], wavelength, z)
    norm, keep = norm.numpy(), good.numpy().copy()
    keep[keep] = noise.in_range(norm[keep])
    if not keep.any():
        return len(z), None

    spec, w = noise.add(flux[keep, :N_WAVE].numpy(), norm[keep], rng)
    if _W["empty"] is not None:
        # flux 0 and weight 0 where the borrowed DR1 target has no data, as in its coadd
        empty = _W["empty"][h["priors/bank_row"][i : i + BLOCK][keep]]
        spec[empty], w[empty] = 0.0, 0.0
    return len(z), {
        "spec": spec.astype(np.float32),
        "w": w.astype(np.float32),
        "z": z[keep],
        "zerr": np.zeros(keep.sum()),
        "norm": norm[keep],
        "target_id": _W["start"] + np.arange(i, i + len(z))[keep],
    }


def write_noisy_mocks(
    input_file,
    outdir,
    flow_file,
    spender_file,
    workers=1,
    device="cpu",
    seed=42,
    start=0,
    bank_file=None,
):
    """Add sigma-flow noise to the mocks of an h5 file and write a spender Parquet dataset.

    Each mock gets one sigma spectrum drawn at its normalization A. Mocks whose normalization
    fails or whose log10 A lies outside the flow's train range are dropped. ``target_id`` is
    ``start`` plus the mock's row in the h5 file. Blocks of ``BLOCK`` mocks run in worker
    processes, each seeded from ``[seed, start // BLOCK + block]``, so the output does not
    depend on ``workers``, and a nonzero ``start`` gives target_ids and noise streams that do
    not repeat those of another file. UberSED mocks get flux 0 and weight 0 where the DR1 target
    of their bank row has no data.

    Parameters
    ----------
    input_file : str or pathlib.Path
        Mock h5 file with ``fluxes`` (maggies), ``wavelength`` (Angstrom) and
        ``priors/redshifts``.
    outdir : str or pathlib.Path
        Dataset folder to write.
    flow_file, spender_file : str or pathlib.Path
        Sigma flow and sigma spender checkpoints, as ``SigmaNoise`` takes them.
    workers : int, optional
        Worker processes. The default is 1.
    device : str, optional
        Torch device of the flow and the decoder. The default is ``"cpu"``.
    seed : int, optional
        Base seed. The default is 42.
    start : int, optional
        target_id of the first mock, a multiple of ``BLOCK``. The default is 0.
    bank_file : str or pathlib.Path, optional
        The R bank of UberSED mocks, whose md5 must match the h5's ``bank_md5``.

    Returns
    -------
    dict
        Number of mocks written per split.
    """
    if start % BLOCK:
        raise ValueError(f"start must be a multiple of {BLOCK}")
    with h5py.File(input_file, "r") as h:
        n_mocks = len(h["priors/redshifts"])
        bank_md5 = h.attrs.get("bank_md5")
    if bank_md5 is None:
        bank_file = None
    elif bank_file is None or hashlib.md5(open(bank_file, "rb").read()).hexdigest() != bank_md5:
        raise ValueError(f"{input_file} needs the R bank it was made with, md5 {bank_md5}")

    def batches(pool):
        """Yield the kept mocks of each block, in block order, and show the counts."""
        n_seen = n_kept = 0
        bar = tqdm(total=n_mocks, desc="noise")
        for size, cols in pool.imap(_noisy_block, range(-(-n_mocks // BLOCK))):
            n_seen += size
            n_kept += 0 if cols is None else len(cols["target_id"])
            bar.update(size)
            bar.set_postfix(kept=n_kept, dropped=n_seen - n_kept)
            if cols is not None:
                yield cols

    # spawn, not fork: torch in a forked child can hang
    initargs = (input_file, flow_file, spender_file, device, seed, start, bank_file)
    with mp.get_context("spawn").Pool(workers, _init_noise_worker, initargs) as pool:
        features = get_features(N_WAVE, ["target_id"])
        return write_dataset(str(outdir), batches(pool), features, ["target_id"])
