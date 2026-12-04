import warnings
from collections.abc import Iterable, Sequence

import pyro
import pyro.distributions as dist
import torch
import torch.nn.functional as F
from pyro.infer import SVI, Trace_ELBO
from pyro.optim import Adam
from torch import nn

from src.dHSIC import make_elbo_hsic
from src.vae.training import EpochMetrics, TrainingConfig, TrainingStatus, train_svi
from src.vae.utils.nn import build_mlp
from src.vae.utils.vae_plots import plot_llk

pyro.set_rng_seed(42)
torch.manual_seed(42)


class Encoder(nn.Module):
    """Encode observations and conditioning into latent parameters."""

    def __init__(
        self, x_dim: int, c_dim: int, z_dim: int, hidden_dim: Sequence[int] = (64, 64)
    ) -> None:
        super().__init__()
        self.x_dim = x_dim
        self.c_dim = c_dim
        self.net = build_mlp(x_dim + c_dim, hidden_dim)
        self.fc21 = nn.Linear(hidden_dim[-1], z_dim)
        self.fc22 = nn.Linear(hidden_dim[-1], z_dim)

    def forward(
        self, x: torch.Tensor, c: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the latent location and scale for a conditioned batch."""
        x = x.reshape(-1, self.x_dim)
        c = c.reshape(-1, self.c_dim)
        xc = torch.cat([x, c], dim=-1)

        hidden = self.net(xc)
        z_loc = self.fc21(hidden)
        z_scale = F.softplus(self.fc22(hidden)) + 1e-4
        return z_loc, z_scale


class EncoderNoCond(nn.Module):
    """Encode observations into latent parameters without conditioning."""

    def __init__(
        self, x_dim: int, z_dim: int, hidden_dim: Sequence[int] = (64, 64)
    ) -> None:
        super().__init__()
        self.x_dim = x_dim
        self.net = build_mlp(x_dim, hidden_dim)
        self.fc21 = nn.Linear(hidden_dim[-1], z_dim)
        self.fc22 = nn.Linear(hidden_dim[-1], z_dim)

    def forward(
        self, x: torch.Tensor, _: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the latent location and scale for an unconditioned batch."""
        x = x.reshape(-1, self.x_dim)

        hidden = self.net(x)
        z_loc = self.fc21(hidden)
        z_scale = F.softplus(self.fc22(hidden)) + 1e-4
        return z_loc, z_scale


class Decoder(nn.Module):
    """Decode latent draws and conditioning into Gaussian parameters."""

    def __init__(
        self, x_dim: int, z_dim: int, c_dim: int, hidden_dim: Sequence[int] = (64, 64)
    ) -> None:
        super().__init__()
        self.net = build_mlp(z_dim + c_dim, hidden_dim)
        self.fc21 = nn.Linear(hidden_dim[-1], x_dim)
        self.raw_x_scale = nn.Parameter(torch.zeros(x_dim))

    def forward(
        self, z: torch.Tensor, c: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the decoded observation mean and positive scale."""
        zc = torch.cat([z, c], dim=-1)
        hidden = self.net(zc)
        x_loc = self.fc21(hidden)
        x_scale = F.softplus(self.raw_x_scale) + 1e-4
        return x_loc, x_scale.expand_as(x_loc)


class DecoderVolScaling(nn.Module):
    """Decode latent draws with FiLM-style conditioning on the hidden state."""

    def __init__(
        self, x_dim: int, z_dim: int, c_dim: int, hidden_dim: Sequence[int] = (64, 64)
    ) -> None:
        super().__init__()
        net = build_mlp(z_dim + c_dim, hidden_dim)
        self.fc1 = net[0]
        self.elu = net[1]
        self.hidden_layers = net[2:]
        self.film_scale = nn.Linear(c_dim, hidden_dim[0])
        self.film_shift = nn.Linear(c_dim, hidden_dim[0])
        self.fc21 = nn.Linear(hidden_dim[-1], x_dim)
        self.fc22 = nn.Linear(hidden_dim[-1], x_dim)

    def forward(
        self, z: torch.Tensor, c: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the decoded observation mean and positive scale."""
        zc = torch.cat([z, c], dim=-1)
        hidden = self.fc1(zc)
        scale = self.film_scale(c)
        shift = self.film_shift(c)
        hidden = self.hidden_layers(self.elu(hidden * scale + shift))
        x_loc = self.fc21(hidden)
        x_scale = F.softplus(self.fc22(hidden)) + 1e-4
        return x_loc, x_scale


class PriorNetwork(nn.Module):
    """Map conditioning features to a diagonal-Gaussian latent prior."""

    def __init__(
        self, c_dim: int, z_dim: int, hidden_dim: Sequence[int] = (64, 64)
    ) -> None:
        super().__init__()
        self.c_dim = c_dim
        self.net = build_mlp(c_dim, hidden_dim)
        self.fc_loc = nn.Linear(hidden_dim[-1], z_dim)
        self.fc_scale = nn.Linear(hidden_dim[-1], z_dim)

    def forward(self, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the prior location and scale for a conditioned batch."""
        c = c.reshape(-1, self.c_dim)
        hidden = self.net(c)
        z_loc = self.fc_loc(hidden)
        z_scale = F.softplus(self.fc_scale(hidden)) + 1e-4
        return z_loc, z_scale


class LatentScale(nn.Module):
    """Map conditioning features to a positive latent scale."""

    def __init__(
        self, c_dim: int, z_dim: int, hidden_dim: Sequence[int] = (64, 64)
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            build_mlp(c_dim, hidden_dim),
            nn.Linear(hidden_dim[-1], z_dim),
        )

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        """Return a positive latent scale for a conditioned batch."""
        return F.softplus(self.net(c)) + 1e-4


class CVAE(nn.Module):
    """Fit a conditional VAE with a learned latent prior network.

    ``hidden_dim`` lists encoder and decoder widths, defaulting to ``[64, 64]``.
    """

    def __init__(
        self,
        x_dim: int,
        c_dim: int,
        z_dim: int = 50,
        hidden_dim: Sequence[int] = (64, 64),
        use_cuda: bool = False,
    ) -> None:
        super().__init__()
        self.x_dim = x_dim
        self.c_dim = c_dim
        self.encoder = Encoder(x_dim, c_dim, z_dim, hidden_dim)
        self.decoder = Decoder(x_dim, z_dim, c_dim, hidden_dim)
        self.prior_network = PriorNetwork(c_dim, z_dim, hidden_dim)

        if use_cuda:
            self.cuda()

        self.use_cuda = use_cuda
        self.z_dim = z_dim

    def fit(
        self,
        train_loader: Iterable[Sequence[torch.Tensor] | torch.Tensor],
        validation_loader: Iterable[Sequence[torch.Tensor] | torch.Tensor],
        *,
        config: TrainingConfig,
        device: str | torch.device | None = None,
    ) -> tuple[TrainingStatus, list[EpochMetrics]]:
        """Fit on ``(x, c)`` batches shaped ``(B, x_dim)``, ``(B, c_dim)``.

        Return the status and epoch metrics; HSIC is unsupported.
        """
        return train_svi(
            self,
            train_loader,
            validation_loader,
            config=config,
            device=device,
        )

    def model(
        self, x: torch.Tensor, c: torch.Tensor, annealing_factor: float = 1.0
    ) -> torch.Tensor:
        """Define the conditional generative model for a batch of observations."""
        pyro.module("decoder", self.decoder)
        pyro.module("prior_network", self.prior_network)
        with pyro.plate("data", x.shape[0]):
            z_loc, z_scale = self.prior_network(c)

            with pyro.poutine.scale(scale=annealing_factor):
                z = pyro.sample("latent", dist.Normal(z_loc, z_scale).to_event(1))

            x_loc, x_scale = self.decoder(z, c)

            pyro.sample(
                "obs",
                dist.Normal(x_loc, x_scale, validate_args=False).to_event(1),
                obs=x.reshape(-1, self.x_dim),
            )
            return x_loc

    def guide(
        self, x: torch.Tensor, c: torch.Tensor, annealing_factor: float = 1.0
    ) -> None:
        """Define the conditional variational posterior for a batch."""
        pyro.module("encoder", self.encoder)
        with pyro.plate("data", x.shape[0]):
            z_loc, z_scale = self.encoder(x, c)
            with pyro.poutine.scale(scale=annealing_factor):
                pyro.sample("latent", dist.Normal(z_loc, z_scale).to_event(1))

    def reconstruct(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """Return a stochastic reconstruction for a conditioned batch."""
        z_loc, z_scale = self.encoder(x, c)
        z = dist.Normal(z_loc, z_scale).sample()
        x_loc, _ = self.decoder(z, c)
        return x_loc

    def reconstruct_map(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """Return the deterministic reconstruction for a conditioned batch."""
        z_loc, _ = self.encoder(x, c)
        x_loc, _ = self.decoder(z_loc, c)
        return x_loc

    def counterfactual_prediction(
        self, x: torch.Tensor, c1: torch.Tensor, c2: torch.Tensor
    ) -> torch.Tensor:
        """Decode the posterior latent from one condition under a new condition."""
        z_loc, _ = self.encoder(x, c1)
        x_loc, _ = self.decoder(z_loc, c2)
        return x_loc

    @torch.no_grad()
    def sample(
        self,
        conditions: torch.Tensor,
        n_samples: int = 1,
        *,
        seed: int | None = None,
    ) -> torch.Tensor:
        """Draw prior-predictive observations shaped ``(batch, samples, x_dim)``.

        The sampler draws both the conditional latent and decoder observation
        noise. A seed uses a local generator and therefore leaves global random
        state unchanged.
        """
        if (
            isinstance(n_samples, bool)
            or not isinstance(n_samples, int)
            or n_samples < 1
        ):
            raise ValueError("n_samples must be a positive integer")
        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, int) or seed < 0
        ):
            raise ValueError("seed must be a nonnegative integer or None")
        parameter = next(self.parameters())
        if (
            conditions.ndim != 2
            or conditions.shape[0] == 0
            or conditions.shape[1] != self.c_dim
        ):
            raise ValueError("conditions must have shape (batch, c_dim)")
        if conditions.dtype != parameter.dtype or conditions.device != parameter.device:
            raise ValueError("conditions must match the model dtype and device")
        if not torch.isfinite(conditions).all():
            raise ValueError("conditions must contain only finite values")

        batch = conditions.shape[0]
        expanded = (
            conditions[:, None, :]
            .expand(batch, n_samples, self.c_dim)
            .reshape(batch * n_samples, self.c_dim)
        )
        generator = None
        if seed is not None:
            generator = torch.Generator(device=conditions.device).manual_seed(seed)

        z_loc, z_scale = self.prior_network(expanded)
        z_noise = torch.randn(
            z_loc.shape,
            generator=generator,
            device=z_loc.device,
            dtype=z_loc.dtype,
        )
        x_loc, x_scale = self.decoder(z_loc + z_scale * z_noise, expanded)
        x_noise = torch.randn(
            x_loc.shape,
            generator=generator,
            device=x_loc.device,
            dtype=x_loc.dtype,
        )
        samples = (x_loc + x_scale * x_noise).reshape(batch, n_samples, self.x_dim)
        if not torch.isfinite(samples).all():
            raise FloatingPointError(
                "prior-predictive samples contain nonfinite values"
            )
        return samples


class IndexNameCVAECascade(nn.Module):
    """Generate index IV shocks before conditionally generating name shocks.

    The index CVAE consumes conditions shaped ``(B, c_dim)``. The pooled name
    CVAE consumes each name's own condition concatenated with the sampled index
    IV shock, so its condition width is ``c_dim + x_dim``.
    """

    def __init__(
        self,
        x_dim: int,
        c_dim: int,
        index_z_dim: int,
        name_z_dim: int,
        hidden_dim: Sequence[int] = (64, 64),
        use_cuda: bool = False,
    ) -> None:
        super().__init__()
        self.x_dim = x_dim
        self.c_dim = c_dim
        self.index = CVAE(x_dim, c_dim, index_z_dim, hidden_dim, use_cuda)
        self.name = CVAE(
            x_dim,
            c_dim + x_dim,
            name_z_dim,
            hidden_dim,
            use_cuda,
        )

    @torch.no_grad()
    def sample(
        self,
        index_conditions: torch.Tensor,
        name_conditions: torch.Tensor,
        n_samples: int = 1,
        *,
        seed: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw coupled index/name shocks from observable conditions.

        Args:
            index_conditions: Index conditions shaped ``(B, c_dim)``.
            name_conditions: Name-specific conditions shaped ``(B, N, c_dim)``.
            n_samples: Number of joint scenarios per batch row.
            seed: Optional local random seed.

        Returns:
            Index shocks shaped ``(B, S, x_dim)`` and name shocks shaped
            ``(B, S, N, x_dim)``. Every name in a joint scenario receives the
            exact sampled index shock returned for that scenario.
        """
        if (
            name_conditions.ndim != 3
            or name_conditions.shape[0] != index_conditions.shape[0]
            or name_conditions.shape[1] == 0
            or name_conditions.shape[2] != self.c_dim
        ):
            raise ValueError("name_conditions must have shape (batch, names, c_dim)")
        index = self.index.sample(index_conditions, n_samples, seed=seed)
        batch, samples, names = (
            index.shape[0],
            index.shape[1],
            name_conditions.shape[1],
        )
        own = name_conditions[:, None, :, :].expand(batch, samples, names, self.c_dim)
        shared_index = index[:, :, None, :].expand(batch, samples, names, self.x_dim)
        augmented = torch.cat((own, shared_index), dim=-1).reshape(
            batch * samples * names, self.c_dim + self.x_dim
        )
        name_seed = None if seed is None else seed + 1
        generated = self.name.sample(augmented, 1, seed=name_seed)[:, 0]
        return index, generated.reshape(batch, samples, names, self.x_dim)


class CVAEVolClustering(nn.Module):
    """Fit a conditional VAE with FiLM-style decoder scaling.

    ``hidden_dim`` lists encoder and decoder widths, defaulting to ``[64, 64]``.
    """

    def __init__(
        self,
        x_dim: int,
        c_dim: int,
        z_dim: int = 50,
        hidden_dim: Sequence[int] = (64, 64),
        use_cuda: bool = False,
    ) -> None:
        super().__init__()
        self.x_dim = x_dim
        self.c_dim = c_dim
        self.encoder = Encoder(x_dim, c_dim, z_dim, hidden_dim)
        self.decoder = DecoderVolScaling(x_dim, z_dim, c_dim, hidden_dim)

        if use_cuda:
            self.cuda()

        self.use_cuda = use_cuda
        self.z_dim = z_dim

    def fit(
        self,
        train_loader: Iterable[Sequence[torch.Tensor] | torch.Tensor],
        validation_loader: Iterable[Sequence[torch.Tensor] | torch.Tensor],
        *,
        config: TrainingConfig,
        device: str | torch.device | None = None,
    ) -> tuple[TrainingStatus, list[EpochMetrics]]:
        """Fit on ``(x, c)`` batches shaped ``(B, x_dim)``, ``(B, c_dim)``.

        Return the status and epoch metrics; HSIC is unsupported.
        """
        return train_svi(
            self,
            train_loader,
            validation_loader,
            config=config,
            device=device,
        )

    def model(
        self, x: torch.Tensor, c: torch.Tensor, annealing_factor: float = 1.0
    ) -> torch.Tensor:
        """Define the FiLM-scaled conditional generative model for a batch."""
        pyro.module("decoder", self.decoder)

        with pyro.plate("data", x.shape[0]):
            z_loc = torch.zeros(x.shape[0], self.z_dim, dtype=x.dtype, device=x.device)
            z_scale = torch.ones(x.shape[0], self.z_dim, dtype=x.dtype, device=x.device)

            with pyro.poutine.scale(scale=annealing_factor):
                z = pyro.sample("latent", dist.Normal(z_loc, z_scale).to_event(1))

            x_loc, x_scale = self.decoder(z, c)

            pyro.sample(
                "obs",
                dist.Normal(x_loc, x_scale, validate_args=False).to_event(1),
                obs=x.reshape(-1, self.x_dim),
            )
            return x_loc

    def guide(
        self, x: torch.Tensor, c: torch.Tensor, annealing_factor: float = 1.0
    ) -> None:
        """Define the FiLM-scaled conditional variational posterior for a batch."""
        pyro.module("encoder", self.encoder)
        with pyro.plate("data", x.shape[0]):
            z_loc, z_scale = self.encoder(x, c)
            with pyro.poutine.scale(scale=annealing_factor):
                pyro.sample("latent", dist.Normal(z_loc, z_scale).to_event(1))

    def reconstruct(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """Return a stochastic FiLM-scaled reconstruction for a conditioned batch."""
        z_loc, z_scale = self.encoder(x, c)
        z = dist.Normal(z_loc, z_scale).sample()
        x_loc, _ = self.decoder(z, c)
        return x_loc

    def reconstruct_map(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """Return the deterministic FiLM-scaled reconstruction for a conditioned batch."""
        z_loc, _ = self.encoder(x, c)
        x_loc, _ = self.decoder(z_loc, c)
        return x_loc

    def counterfactual_prediction(
        self, x: torch.Tensor, c1: torch.Tensor, c2: torch.Tensor
    ) -> torch.Tensor:
        """Decode the posterior latent from one condition under a new condition."""
        z_loc, _ = self.encoder(x, c1)
        x_loc, _ = self.decoder(z_loc, c2)
        return x_loc


class CVAEEteroschPrior(nn.Module):
    """Fit a conditional VAE with a heteroscedastic latent prior scale.

    ``hidden_dim`` lists encoder and decoder widths, defaulting to ``[64, 64]``.
    """

    def __init__(
        self,
        x_dim: int,
        c_dim: int,
        z_dim: int = 50,
        hidden_dim: Sequence[int] = (64, 64),
        use_cuda: bool = False,
    ) -> None:
        super().__init__()
        self.x_dim = x_dim
        self.c_dim = c_dim
        self.encoder = Encoder(x_dim, c_dim, z_dim, hidden_dim)
        self.decoder = Decoder(x_dim, z_dim, c_dim, hidden_dim)
        self.prior_scale = LatentScale(c_dim, z_dim, hidden_dim)

        if use_cuda:
            self.cuda()

        self.use_cuda = use_cuda
        self.z_dim = z_dim

    def fit(
        self,
        train_loader: Iterable[Sequence[torch.Tensor] | torch.Tensor],
        validation_loader: Iterable[Sequence[torch.Tensor] | torch.Tensor],
        *,
        config: TrainingConfig,
        device: str | torch.device | None = None,
    ) -> tuple[TrainingStatus, list[EpochMetrics]]:
        """Fit on ``(x, c)`` batches shaped ``(B, x_dim)``, ``(B, c_dim)``.

        Return the status and epoch metrics; HSIC is unsupported.
        """
        return train_svi(
            self,
            train_loader,
            validation_loader,
            config=config,
            device=device,
        )

    def model(
        self, x: torch.Tensor, c: torch.Tensor, annealing_factor: float = 1.0
    ) -> torch.Tensor:
        """Define the heteroscedastic-prior conditional generative model for a batch."""
        pyro.module("decoder", self.decoder)
        pyro.module("prior_scale", self.prior_scale)

        with pyro.plate("data", x.shape[0]):
            z_loc = torch.zeros(x.shape[0], self.z_dim, dtype=x.dtype, device=x.device)
            z_scale = self.prior_scale(c)

            with pyro.poutine.scale(scale=annealing_factor):
                z = pyro.sample("latent", dist.Normal(z_loc, z_scale).to_event(1))

            x_loc, x_scale = self.decoder(z, c)

            pyro.sample(
                "obs",
                dist.Normal(x_loc, x_scale, validate_args=False).to_event(1),
                obs=x.reshape(-1, self.x_dim),
            )
            return x_loc

    def guide(
        self, x: torch.Tensor, c: torch.Tensor, annealing_factor: float = 1.0
    ) -> None:
        """Define the heteroscedastic-prior variational posterior for a batch."""
        pyro.module("encoder", self.encoder)
        with pyro.plate("data", x.shape[0]):
            z_loc, z_scale = self.encoder(x, c)
            with pyro.poutine.scale(scale=annealing_factor):
                pyro.sample("latent", dist.Normal(z_loc, z_scale).to_event(1))

    def reconstruct(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """Return a stochastic reconstruction for a conditioned batch."""
        z_loc, z_scale = self.encoder(x, c)
        z = dist.Normal(z_loc, z_scale).sample()
        x_loc, _ = self.decoder(z, c)
        return x_loc

    def reconstruct_map(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """Return the deterministic reconstruction for a conditioned batch."""
        z_loc, _ = self.encoder(x, c)
        x_loc, _ = self.decoder(z_loc, c)
        return x_loc

    def counterfactual_prediction(
        self, x: torch.Tensor, c1: torch.Tensor, c2: torch.Tensor
    ) -> torch.Tensor:
        """Decode the posterior latent from one condition under a new condition."""
        z_loc, _ = self.encoder(x, c1)
        x_loc, _ = self.decoder(z_loc, c2)
        return x_loc


def train(
    data_loaders: Iterable,
    x_dim: int,
    c_dim: int,
    hidden_dim: Sequence[int] = (64, 64),
    z_dim=2,
    beta=1,
    annealing_start=1,
    num_epochs=30,
    heteroscedastic=False,
    dhsic_lambda=0.0,
    test_frequency=5,
    learning_rate=1.0e-3,
    cuda=False,
) -> CVAEEteroschPrior | CVAE:
    """Train a conditional VAE on loaders that yield `(x, c)` batches.

    Deprecated: instantiate the desired CVAE class and call ``fit()`` instead.
    """
    warnings.warn(
        "cvae.train() is deprecated; instantiate a CVAE and call fit() instead",
        DeprecationWarning,
        stacklevel=2,
    )
    # clear param store
    pyro.clear_param_store()

    train_loader, test_loader = data_loaders

    # setup the VAE
    if heteroscedastic:
        # vae = CVAEVolClustering(x_dim=x_dim, c_dim=c_dim, use_cuda=cuda, z_dim=z_dim, hidden_dim=hidden_dim)
        vae = CVAEEteroschPrior(
            x_dim=x_dim, c_dim=c_dim, use_cuda=cuda, z_dim=z_dim, hidden_dim=hidden_dim
        )
    else:
        vae = CVAE(
            x_dim=x_dim, c_dim=c_dim, use_cuda=cuda, z_dim=z_dim, hidden_dim=hidden_dim
        )

    # setup the optimizer
    adam_args = {"lr": learning_rate}
    optimizer = Adam(adam_args)

    # setup the inference algorithm
    if dhsic_lambda > 0:
        elbo = make_elbo_hsic(dhsic_lambda)
    else:
        elbo = Trace_ELBO()

    svi = SVI(vae.model, vae.guide, optimizer, loss=elbo)

    train_elbo = {}
    test_elbo = {}
    # training loop
    for epoch in range(num_epochs):
        progress = min((epoch + 1) / num_epochs, 1.0)
        annealing_factor = (1 - progress) * annealing_start + progress * beta

        # initialize loss accumulator
        epoch_loss = 0.0
        for batch in train_loader:
            x, c = batch
            if cuda:
                x = x.cuda()
                c = c.cuda()
            epoch_loss += svi.step(x, c, annealing_factor)

        # report training diagnostics
        normalizer_train = len(train_loader.dataset)
        total_epoch_loss_train = epoch_loss / normalizer_train
        train_elbo[epoch] = total_epoch_loss_train
        print(
            "[epoch %03d]  average training loss: %.4f"
            % (epoch, total_epoch_loss_train)
        )

        if epoch % test_frequency == 0:
            test_loss = 0.0
            for batch in test_loader:
                x, c = batch
                if cuda:
                    x = x.cuda()
                    c = c.cuda()
                test_loss += svi.evaluate_loss(x, c, annealing_factor)

            # report test diagnostics
            normalizer_test = len(test_loader.dataset)
            total_epoch_loss_test = test_loss / normalizer_test
            test_elbo[epoch] = total_epoch_loss_test
            print(
                "[epoch %03d]  average test loss: %.4f" % (epoch, total_epoch_loss_test)
            )
            plot_llk(train_elbo, test_elbo)

    return vae


if __name__ == "__main__":
    pass
