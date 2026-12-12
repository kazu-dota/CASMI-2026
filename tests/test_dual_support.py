import textwrap

import numpy as np
import pytest

from competition.kaggle.guarded_fusion.dual import ANCHOR, augment


def test_bonus_only_for_shared_support():
    env = dict(
        np=np,
        model_names=list(range(8)),
        jn_cols=list(range(4)),
        jn_wsum=1,
        alpha_jn=0.45,
        w_log=0.31,
        ix=np.arange(6),
        sig=np.zeros(6),
        sig_self=np.array([1, -1, 3, 4, 2, np.nan]),
        jn4_z=np.array([0.5, 1, -1, 3, 1, 1]),
        valid=np.array([True, True, True, True, False, True]),
    )
    source = textwrap.dedent(augment(ANCHOR))
    exec(source, env)
    baseline = -np.log1p(env["ix"])
    np.testing.assert_allclose(env["sc"] - baseline, [0.155, 0, 0, 0.62, 0, 0])
    for key in ("model_names", "jn_cols"):
        partial = {**env, key: env[key][:-1]}
        exec(source, partial)
        np.testing.assert_allclose(partial["sc"], baseline)


@pytest.mark.parametrize("source", ["", ANCHOR * 2])
def test_unexpected_upstream_source(source):
    with pytest.raises(ValueError):
        augment(source)
