"""The adapter against the real SDK, with the network replaced."""

import json

import pytest

from hakem.errors import HakemError
from hakem.providers.anthropic import AnthropicModel

anthropic = pytest.importorskip("anthropic")
httpx = pytest.importorskip("httpx2")


def events(text, stop):
    message = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "m",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 0},
    }
    steps = [
        {"type": "message_start", "message": message},
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": text},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop, "stop_sequence": None},
            "usage": {"output_tokens": 3},
        },
        {"type": "message_stop"},
    ]
    return "".join(f"event: {step['type']}\ndata: {json.dumps(step)}\n\n" for step in steps)


def model(respond, **settings):
    transport = httpx.MockTransport(respond)
    client = anthropic.Anthropic(
        api_key="test",
        base_url="http://test",
        max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=transport),
    )
    return AnthropicModel("m", client=client, **settings)


@pytest.mark.parametrize(
    ("stop", "status"),
    [
        ("end_turn", "ok"),
        ("refusal", "refused"),
        ("max_tokens", "truncated"),
        ("schema_enforcement_failed", "truncated"),
    ],
)
def test_request_and_reply(stop, status):
    sent = []

    def respond(request):
        sent.append(json.loads(request.content))
        headers = {"content-type": "text/event-stream"}
        return httpx.Response(200, headers=headers, text=events("hello", stop))

    reply = model(respond, effort="low").complete("Q?", "Be brief", {"type": "object"})
    assert (reply.text, reply.status) == ("hello", status)
    (body,) = sent
    assert body["model"] == "m"
    assert body["system"] == "Be brief"
    assert body["messages"] == [{"role": "user", "content": "Q?"}]
    assert body["output_config"] == {
        "effort": "low",
        "format": {"type": "json_schema", "schema": {"type": "object"}},
    }
    assert not {"fallbacks", "temperature"} & set(body)


def test_optional_fields_are_left_out():
    sent = []

    def respond(request):
        sent.append(json.loads(request.content))
        headers = {"content-type": "text/event-stream"}
        return httpx.Response(200, headers=headers, text=events("x", "end_turn"))

    model(respond).complete("Q?", None, None)
    assert set(sent[0]) == {"model", "max_tokens", "messages", "stream"}


@pytest.mark.parametrize(
    ("code", "message"), [(401, "credentials"), (404, "does not know"), (400, "400"), (529, "529")]
)
def test_api_errors_are_explained(code, message):
    body = {"type": "error", "error": {"type": "x", "message": "nope"}}
    with pytest.raises(HakemError, match=message):
        model(lambda request: httpx.Response(code, json=body)).complete("Q?", None, None)
