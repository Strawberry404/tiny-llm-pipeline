"""Stage 7 logic with a fake model server (no model, no network)."""
import json

import pytest
import requests

from Stage7 import extractor

GOOD = json.dumps({"name": "Amina Alaoui", "role": "nurse", "city": "Rabat"})
NO_CITY = json.dumps({"name": "Amina Alaoui", "role": "nurse"})


class FakeResponse:
    def __init__(self, content=None, status=200, text=""):
        self.status_code, self.text = status, text
        self._content = content

    def json(self):
        if self._content is None:
            raise ValueError("no json")
        return {"choices": [{"message": {"content": self._content}}]}


class FakeSession:
    """Plays back the given replies, one per POST, and records the requests."""
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def post(self, url, json=None, timeout=None):
        self.calls.append(json)
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return item if isinstance(item, FakeResponse) else FakeResponse(item)


S = extractor.Settings(llama_url="http://fake", model="m", max_attempts=2)


def test_prompts_match_training():
    pytest.importorskip("torch")          # stage3_data imports torch and transformers
    from Stage3 import stage3_data
    assert extractor.SYSTEM == stage3_data.SYSTEM
    assert extractor.INSTRUCTION == stage3_data.INSTRUCTION


def test_good_reply_one_attempt():
    session = FakeSession(GOOD)
    out = extractor.extract("some text", S, session)
    assert out["valid"] and out["attempts"] == 1 and out["missing"] == []
    assert out["fields"] == {"name": "Amina Alaoui", "role": "nurse", "city": "Rabat"}
    sent = session.calls[0]
    assert sent["temperature"] == 0 and sent["model"] == "m"
    assert sent["messages"][1]["content"].endswith("Text: some text")


def test_code_fenced_reply_is_accepted():
    out = extractor.extract("t", S, FakeSession("```json\n" + GOOD + "\n```"))
    assert out["valid"] and out["attempts"] == 1


def test_missing_city_is_fixed_by_the_retry():
    session = FakeSession(NO_CITY, GOOD)
    out = extractor.extract("t", S, session)
    assert out["valid"] and out["attempts"] == 2
    # the second request must differ from the first, or greedy decoding repeats the mistake
    second = session.calls[1]["messages"]
    assert second[-2] == {"role": "assistant", "content": NO_CITY}
    assert "missing city" in second[-1]["content"]


def test_missing_city_twice_gives_up_with_partial_result():
    out = extractor.extract("t", S, FakeSession(NO_CITY, NO_CITY))
    assert not out["valid"] and out["attempts"] == 2 and out["missing"] == ["city"]
    assert out["fields"] == {"name": "Amina Alaoui", "role": "nurse"}


def test_not_json_counts_as_all_keys_missing():
    out = extractor.extract("t", S, FakeSession("I cannot help", "still no"))
    assert not out["valid"] and out["missing"] == ["name", "role", "city"]


def test_empty_or_non_string_values_are_missing():
    bad = json.dumps({"name": "Amina", "role": "", "city": 5})
    fields, missing = extractor.check_reply(bad)
    assert fields == {"name": "Amina"} and missing == ["role", "city"]


def test_max_attempts_one_means_no_retry():
    one = extractor.Settings(llama_url="http://fake", model="m", max_attempts=1)
    session = FakeSession(NO_CITY)
    assert extractor.extract("t", one, session)["attempts"] == 1
    assert len(session.calls) == 1


def test_connection_error_becomes_upstream_error():
    with pytest.raises(extractor.UpstreamError):
        extractor.extract("t", S, FakeSession(requests.ConnectionError("refused")))


def test_timeout_is_its_own_error():
    with pytest.raises(extractor.UpstreamTimeout):
        extractor.extract("t", S, FakeSession(requests.Timeout("slow")))


def test_server_error_status():
    with pytest.raises(extractor.UpstreamError, match="500"):
        extractor.extract("t", S, FakeSession(FakeResponse(status=500, text="boom")))


def test_unexpected_response_format():
    with pytest.raises(extractor.UpstreamError, match="format"):
        extractor.extract("t", S, FakeSession(FakeResponse(content=None)))
