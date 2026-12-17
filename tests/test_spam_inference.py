import joblib
import numpy as np
import pytest

from src.spam_model import build_spam_model, freeze_spam_selection


@pytest.mark.parametrize("feature_count", [7, "all"])
def test_frozen_selection_preserves_loaded_model(tmp_path, feature_count):
    training = [
        "Hello there friend",
        "Dinner tonight",
        "My flight is delayed",
        "Claim your prize now",
        "Call to win a free prize",
        "Free prize for you",
    ]
    model = build_spam_model(k=feature_count, min_df=1).fit(training, [0, 0, 0, 1, 1, 1])
    path = tmp_path / "trained.joblib"
    joblib.dump(model, path)
    served = joblib.load(path)
    freeze_spam_selection(served)

    inputs = ["Claim a fr33 prize!", "Дякую за допомогу", "Dinner on Friday?"]
    original_features = model.named_steps["features"]
    served_features = served.named_steps["features"]
    np.testing.assert_array_equal(
        served_features.get_feature_names_out(), original_features.get_feature_names_out()
    )
    assert (served_features.transform(inputs) != original_features.transform(inputs)).nnz == 0
    np.testing.assert_array_equal(served.decision_function(inputs), model.decision_function(inputs))
