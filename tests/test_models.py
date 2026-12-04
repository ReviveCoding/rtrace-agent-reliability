from rtrace.actors import GenericSFTActor
from rtrace.data import generate_benchmark
from rtrace.features import frame_for
from rtrace.models import ReferenceBank, RiskCritic
from rtrace.policy import PolicyEngine


def test_reference_bank_and_critic_score():
    data = generate_benchmark(
        17,
        {
            "train": 60,
            "development": 0,
            "calibration": 30,
            "final_clean": 0,
            "final_hard": 0,
            "final_compositional": 0,
        },
    )
    policy = PolicyEngine()
    actor = GenericSFTActor()
    refs = ReferenceBank().fit(data["train"], actor, policy, 17)
    train, _ = frame_for(data["train"], actor, policy, 17, refs)
    cal, _ = frame_for(data["calibration"], actor, policy, 19, refs)
    critic = RiskCritic(use_reference=True).fit(train).calibrate(cal)
    scores = critic.score(cal)
    assert len(scores) == len(cal)
    assert ((scores >= 0) & (scores <= 1)).all()


def test_calibration_grid_reuses_base_predictions_and_preserves_choices():
    import copy
    from unittest.mock import patch

    import numpy as np
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss

    from rtrace.metrics import safe_average_precision
    from rtrace.pipeline import _select_calibration_regularization

    x = pd.DataFrame(
        {
            "x": [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0],
            "runtime_prior": [0.2, 0.4, 0.3, 0.8, 0.1, 0.9],
            "critical_label": [0, 1, 0, 1, 0, 1],
        }
    )
    base = LogisticRegression().fit(x[["x"]], x.critical_label)
    candidates = [0.01, 0.02, 0.05, 0.1, 0.5]
    for one_class in (False, True):
        for precalibrated in (False, True):
            critic = RiskCritic(use_reference=False, features=["x"], model=base)
            if precalibrated:
                critic.calibrate(x)
            cal = x.assign(critical_label=0) if one_class else x
            dev = x.iloc[::-1]
            old = {c: copy.deepcopy(critic).calibrate(cal, c) for c in candidates}
            before = critic.score(dev)
            with patch.object(base, "predict_proba", wraps=base.predict_proba) as predict:
                selected, table = _select_calibration_regularization(
                    critic, cal, dev, candidates, "small"
                )
                assert predict.call_count == 2
            for record in table.itertuples():
                scores = old[record.regularization].score(dev)
                assert record.development_brier == brier_score_loss(dev.critical_label, scores)
                assert record.development_pr_auc == safe_average_precision(
                    dev.critical_label, scores
                )
            chosen = old[table.iloc[0]["regularization"]]
            np.testing.assert_array_equal(chosen.score(dev), selected.score(dev))
            np.testing.assert_array_equal(critic.score(dev), before)
            assert selected is not critic
