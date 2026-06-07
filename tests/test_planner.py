import pytest
import torch
from src.models.planner import Planner, PlanStep


def test_planner_forward_shape():
    planner = Planner(backbone="t5-small")
    input_ids = torch.randint(0, 32100, (2, 64))
    output = planner(input_ids=input_ids, labels=input_ids)
    assert output.logits.shape[0] == 2
    assert output.logits.shape[2] == planner.model.config.vocab_size
    assert output.loss is not None


def test_planner_generate_truncates_long_query():
    planner = Planner(backbone="t5-small", max_input_length=32)
    long_query = "token " * 200
    plan = planner.generate_plan(long_query, beam_size=1)
    assert isinstance(plan, str)
    assert len(plan) > 0


def test_planner_parse_single_step():
    planner = Planner(backbone="t5-small")
    plan_text = "<SUBQ> What year was Einstein born? <RET> dense <FUSION> 0.7 </S>"
    steps = planner.parse_plan(plan_text)
    assert len(steps) == 1
    assert steps[0].sub_query == "What year was Einstein born?"
    assert steps[0].retriever_type == "dense"
    assert steps[0].fusion_weight == 0.7


def test_planner_parse_multi_step():
    planner = Planner(backbone="t5-small")
    plan_text = (
        "<SUBQ> When was Einstein born? <RET> dense <FUSION> 0.8 </S>"
        "<SUBQ> Where did he die? <RET> sparse <FUSION> 0.3 </S>"
        "<SUBQ> How are these related? <RET> hybrid <FUSION> 0.5 </S>"
    )
    steps = planner.parse_plan(plan_text)
    assert len(steps) == 3
    assert steps[0].sub_query == "When was Einstein born?"
    assert steps[0].retriever_type == "dense"
    assert steps[0].fusion_weight == 0.8
    assert steps[1].sub_query == "Where did he die?"
    assert steps[1].retriever_type == "sparse"
    assert steps[1].fusion_weight == 0.3
    assert steps[2].sub_query == "How are these related?"
    assert steps[2].retriever_type == "hybrid"
    assert steps[2].fusion_weight == 0.5


def test_planner_parse_hybrid_retriever():
    planner = Planner(backbone="t5-small")
    plan_text = "<SUBQ> test <RET> hybrid <FUSION> 1.0 </S>"
    steps = planner.parse_plan(plan_text)
    assert steps[0].retriever_type == "hybrid"


def test_planner_parse_boundary_weights():
    planner = Planner(backbone="t5-small")
    for weight in ("0.0", "1.0", "0.5"):
        plan_text = f"<SUBQ> test <RET> dense <FUSION> {weight} </S>"
        steps = planner.parse_plan(plan_text)
        assert steps[0].fusion_weight == float(weight)


def test_planner_parse_clamps_out_of_range_weight():
    planner = Planner(backbone="t5-small")
    plan_text = "<SUBQ> test <RET> dense <FUSION> 2.3 </S>"
    steps = planner.parse_plan(plan_text)
    assert steps[0].fusion_weight == 1.0

    plan_text = "<SUBQ> test <RET> dense <FUSION> -0.5 </S>"
    steps = planner.parse_plan(plan_text)
    assert steps[0].fusion_weight == 0.0


def test_planner_parse_invalid_fusion_weight_fallback():
    planner = Planner(backbone="t5-small")
    plan_text = "<SUBQ> test <RET> dense <FUSION> abc </S>"
    steps = planner.parse_plan(plan_text)
    assert steps[0].fusion_weight == 0.5

    plan_text = "<SUBQ> test <RET> dense <FUSION> </S>"
    steps = planner.parse_plan(plan_text)
    assert steps[0].fusion_weight == 0.5


def test_planner_parse_invalid_retriever_type():
    planner = Planner(backbone="t5-small")
    plan_text = "<SUBQ> test <RET> unknown <FUSION> 0.5 </S>"
    with pytest.raises(ValueError, match="Unknown retriever type"):
        planner.parse_plan(plan_text)


def test_planner_parse_missing_ret_tag():
    planner = Planner(backbone="t5-small")
    plan_text = "<SUBQ> test <FUSION> 0.5 </S>"
    with pytest.raises(ValueError, match="Missing tag: <RET>"):
        planner.parse_plan(plan_text)


def test_planner_parse_missing_subq_tag():
    planner = Planner(backbone="t5-small")
    plan_text = "<RET> dense <FUSION> 0.5 </S>"
    with pytest.raises(ValueError, match="Missing tag: <SUBQ>"):
        planner.parse_plan(plan_text)


def test_planner_parse_missing_fusion_tag():
    planner = Planner(backbone="t5-small")
    plan_text = "<SUBQ> test <RET> dense </S>"
    with pytest.raises(ValueError, match="Missing tag: <FUSION>"):
        planner.parse_plan(plan_text)


def test_planner_parse_empty_input():
    planner = Planner(backbone="t5-small")
    with pytest.raises(ValueError, match="plan_text must not be empty"):
        planner.parse_plan("")


def test_planner_parse_whitespace_input():
    planner = Planner(backbone="t5-small")
    with pytest.raises(ValueError, match="plan_text must not be empty"):
        planner.parse_plan("   ")


def test_planner_constructor_with_config():
    planner = Planner(backbone="t5-small", max_input_length=256, max_plan_length=128, max_plan_steps=3)
    assert planner.max_input_length == 256
    assert planner.max_plan_length == 128
    assert planner.max_plan_steps == 3


def test_planner_parse_respects_max_plan_steps():
    planner = Planner(backbone="t5-small", max_plan_steps=2)
    plan_text = (
        "<SUBQ> q1 <RET> dense <FUSION> 0.5 </S>"
        "<SUBQ> q2 <RET> sparse <FUSION> 0.3 </S>"
        "<SUBQ> q3 <RET> hybrid <FUSION> 0.7 </S>"
    )
    steps = planner.parse_plan(plan_text)
    assert len(steps) == 2
    assert steps[0].sub_query == "q1"
    assert steps[1].sub_query == "q2"
