"""Schema tests for the per-driver ML input lineage contract."""

from app.models.schemas import MlInput


def test_ml_input_full_sample():
    m = MlInput(feature="grid", label="Grid", source="qualifying", value=3.0,
                model_input=3.0, imputed=False, used_by_model=True)
    assert m.fill is None and m.value == 3.0


def test_ml_input_imputed_and_missing_value():
    m = MlInput(feature="form", label="Form", source="recent", value=None,
                model_input=9.5, imputed=True, fill="training_median",
                used_by_model=True)
    assert m.value is None and m.fill == "training_median"


def test_explanation_passthrough_with_and_without_ml_inputs():
    from app.models.schemas import PredictionContext, RacePredictionResponse
    ctx = {f: None for f in PredictionContext.model_fields}
    for name, f in PredictionContext.model_fields.items():
        if f.is_required():
            ctx[name] = "x" if f.annotation is str else 0
    ctx = {k: v for k, v in ctx.items() if v is not None}
    inp = MlInput(feature="a", label="A", source="s", model_input=1.0,
                  imputed=False, used_by_model=False).model_dump()
    r = RacePredictionResponse(context=ctx, predictions=[
        {"explanation": {"ml_inputs": [inp]}}, {"explanation": {}}])
    out = r.model_dump()["predictions"]
    assert out[0]["explanation"]["ml_inputs"] == [inp]
    assert "ml_inputs" not in out[1]["explanation"]
