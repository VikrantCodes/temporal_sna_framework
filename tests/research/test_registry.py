from app.models.registry import get_model


def test_ml_models_construct():
    assert get_model("ml.isolation_forest") is not None
    assert get_model("ml.one_class_svm") is not None
