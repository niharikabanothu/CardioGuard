"""Torch-dependent tests: model shapes, focal loss behaviour, sampler, Grad-CAM."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cardioguard.explain.gradcam import GradCAM1D, chance_mass_ratio, qrs_mass_ratio  # noqa: E402
from cardioguard.losses import FocalLoss, inverse_frequency_alpha  # noqa: E402
from cardioguard.models.cnn1d import CNN1D, count_parameters  # noqa: E402
from cardioguard.sampling import balanced_sampler  # noqa: E402


@pytest.fixture
def model():
    return CNN1D(n_classes=5, base_channels=8, n_blocks=4, dropout=0.0)


def test_forward_shape(model):
    x = torch.randn(7, 1, 256)
    assert model(x).shape == (7, 5)


def test_feature_map_keeps_a_time_axis(model):
    f = model.forward_features(torch.randn(2, 1, 256))
    assert f.ndim == 3
    assert f.shape[2] == 256 // (2 ** 4)  # one max-pool per block
    assert f.shape[1] == model.feature_channels


def test_model_is_small_enough_to_be_honest(model):
    assert 0 < count_parameters(model) < 5_000_000


def test_focal_loss_downweights_easy_examples():
    """Same total CE, but focal shifts mass onto the badly-classified sample."""
    confident = torch.tensor([[8.0, 0.0, 0.0, 0.0, 0.0]])
    wrong = torch.tensor([[0.0, 0.0, 0.0, 0.0, 8.0]])
    y = torch.tensor([0])
    ce = torch.nn.CrossEntropyLoss(reduction="none")
    focal = FocalLoss(gamma=2.0, reduction="none")

    ratio_ce = ce(wrong, y).item() / ce(confident, y).item()
    ratio_focal = focal(wrong, y).item() / focal(confident, y).item()
    assert ratio_focal > ratio_ce


def test_focal_loss_backward_works():
    """Regression guard: an in-place op on exp()'s output would make this raise."""
    net = CNN1D(n_classes=5, base_channels=8, n_blocks=3, dropout=0.0)
    x = torch.randn(8, 1, 128)
    y = torch.randint(0, 5, (8,))
    loss = FocalLoss(alpha=inverse_frequency_alpha([100, 10, 20, 5, 2]), gamma=2.0)(net(x), y)
    loss.backward()
    grads = [p.grad for p in net.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_focal_with_gamma_zero_matches_cross_entropy():
    logits = torch.randn(16, 5)
    y = torch.randint(0, 5, (16,))
    a = FocalLoss(gamma=0.0)(logits, y)
    b = torch.nn.CrossEntropyLoss()(logits, y)
    assert torch.allclose(a, b, atol=1e-5)


def test_inverse_frequency_alpha_favours_rare_classes():
    counts = [90000, 2800, 7000, 800, 15]
    alpha = inverse_frequency_alpha(counts)
    assert alpha.shape == (5,)
    assert alpha[4] > alpha[3] > alpha[1] > alpha[2] > alpha[0]
    assert np.isclose(alpha.mean().item(), 1.0, atol=1e-5)


def test_balanced_sampler_flattens_class_distribution():
    rng = np.random.default_rng(0)
    y = rng.choice(5, size=20000, p=[0.90, 0.03, 0.055, 0.005, 0.01])
    sampler = balanced_sampler(y)
    drawn = np.bincount(y[list(iter(sampler))], minlength=5) / len(y)
    assert drawn.max() < 0.30  # was 0.90 before balancing
    assert drawn.min() > 0.12  # was 0.005


def test_gradcam_shape_and_range(model):
    x = torch.randn(4, 1, 256)
    with GradCAM1D(model, "blocks.3.conv2") as cam:
        sal = cam(x)
    assert sal.shape == (4, 256)
    assert sal.min() >= 0.0 and sal.max() <= 1.0 + 1e-6


def test_gradcam_rejects_bad_layer_name(model):
    with pytest.raises(KeyError):
        GradCAM1D(model, "does.not.exist")


def test_gradcam_hooks_are_removed(model):
    with GradCAM1D(model, "blocks.3.conv2") as cam:
        cam(torch.randn(1, 1, 256))
    assert cam._handles == []


def test_qrs_mass_ratio_detects_concentration():
    n, r, hw = 256, 128, 22
    flat = np.ones((1, n))
    peaked = np.zeros((1, n))
    peaked[0, r - 10 : r + 10] = 1.0

    assert np.isclose(qrs_mass_ratio(flat, r, hw)[0], chance_mass_ratio(n, hw), atol=1e-3)
    assert qrs_mass_ratio(peaked, r, hw)[0] > 0.99


def test_gradcam_finds_the_discriminative_region():
    """Train a tiny net where the label lives in a known slice, then check the
    saliency actually lands there. This is the sanity check that the CAM code
    is wired correctly, not just producing plausible-looking curves."""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    n, T = 512, 128
    y = rng.integers(0, 2, size=n)
    x = rng.normal(scale=0.1, size=(n, 1, T)).astype(np.float32)
    x[:, 0, 60:68] += y[:, None] * 3.0  # the only informative window

    xb = torch.from_numpy(x)
    yb = torch.from_numpy(y.astype(np.int64))
    net = CNN1D(n_classes=2, base_channels=8, n_blocks=3, dropout=0.0)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    for _ in range(60):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(net(xb), yb)
        loss.backward()
        opt.step()
    assert (net(xb).argmax(1) == yb).float().mean() > 0.9

    pos = np.flatnonzero(y == 1)[:32]
    with GradCAM1D(net, "blocks.2.conv2") as cam:
        sal = cam(xb[pos])
    ratio = qrs_mass_ratio(sal, r_index=64, half_width=12).mean()
    assert ratio > 2 * chance_mass_ratio(T, 12)
