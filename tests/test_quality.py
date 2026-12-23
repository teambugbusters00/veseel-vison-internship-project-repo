import numpy as np
from plugins.quality.image_quality import quality_check


def test_quality_returns_core_metrics():
    x = np.random.default_rng(0).normal(1000, 20, (512, 512)).astype(np.float32)
    result = quality_check(x, bit_depth=12)
    assert "blur_score_laplacian" in result.metrics
    assert "noise_proxy" in result.metrics
    assert "contrast_proxy" in result.metrics
    assert any("MTF_requires" in w for w in result.warnings)
    assert any("DQE_requires" in w for w in result.warnings)


def test_clipping_flags():
    x = np.zeros((512, 512), dtype=np.float32)
    x[:, :40] = 4095
    result = quality_check(x, bit_depth=12)
    assert "excessive_black_clipping" in result.flags
    assert "excessive_white_clipping" in result.flags
