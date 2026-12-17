import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression

from src.calibration import fit_temperature, probabilities, reliability
from src.linear import attribution


def test_temperature_preserves_ranking_and_bins_cover_one():
    logits = np.array([-9, -5, -2, 1, 3, 10])
    labels = [0, 0, 1, 0, 1, 1]
    result = fit_temperature(logits, labels)
    assert result > 1
    assert list(np.argsort(logits)) == list(np.argsort(probabilities(logits, result)))
    assert sum(row["n"] for row in reliability([0, 1], [0, 1])) == 2


def test_training_mean_shap_reconstructs_logit():
    values = np.asarray([[0, 1, 2], [1, 0, 0], [1, 1, 3], [0, 0, 3]])
    model = LogisticRegression().fit(values, [0, 1, 1, 0])
    result = attribution(csr_matrix(values[0]), np.asarray(["x", "y", "z"]), model,
                         temperature=1.5, limit=1, background=values.mean(axis=0))
    total = result["base_logit"] + result["other_contribution"] + sum(
        feature["contribution"] for feature in result["features"]
    )
    assert np.isclose(total, model.decision_function(values[:1])[0] / 1.5)


def test_image_scores_are_joint_probabilities():
    from src.vision import head_scores

    safety, categories = head_scores(np.array([0.0, 3.0]), np.array([[1.0, 1.0], [3.0, 0.0]]), 2.0, 1.0)
    assert np.allclose(categories.sum(axis=1), safety)
    assert np.allclose(categories[0], [0.25, 0.25])
    assert categories[1, 0] > categories[1, 1]
