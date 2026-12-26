"""The metric code behind every quality number in the project. No torch or GPU needed."""
import json

from utils.eval_utils import lenient_parse, score_reply

REF = {"name": "Amina Alaoui", "role": "nurse", "city": "Rabat"}


def test_perfect_reply():
    assert score_reply(json.dumps(REF), REF) == (True, 1.0)


def test_code_fence_fails_strict_but_content_is_right():
    # what the base model does on 150 of 150 val examples
    reply = "```json\n" + json.dumps(REF) + "\n```"
    format_ok, field_acc = score_reply(reply, REF)
    assert format_ok is False and field_acc == 1.0


def test_missing_city_is_the_q4_failure():
    # what Q4_K_M does on 51 of 300 replies
    reply = json.dumps({"name": "Amina Alaoui", "role": "nurse"})
    format_ok, field_acc = score_reply(reply, REF)
    assert format_ok is False and field_acc == 2 / 3


def test_extra_key_fails_strict():
    reply = json.dumps({**REF, "age": "30"})
    format_ok, field_acc = score_reply(reply, REF)
    assert format_ok is False and field_acc == 1.0


def test_wrong_value_keeps_format_but_loses_accuracy():
    reply = json.dumps({**REF, "city": "Fes"})
    format_ok, field_acc = score_reply(reply, REF)
    assert format_ok is True and field_acc == 2 / 3


def test_not_json_at_all():
    assert score_reply("Sorry, I cannot do that.", REF) == (False, 0.0)


def test_lenient_parse_finds_json_in_chatter():
    assert lenient_parse('Here you go: {"a": 1} hope it helps') == {"a": 1}
    assert lenient_parse("no json here") is None
    assert lenient_parse("{not valid}") is None
    assert lenient_parse("[1, 2, 3]") is None   # JSON, but not an object
