"""Tool calling of epode_infer.server: validation and rendering of tool conversations, reading <tool_call> blocks back as OpenAI
tool_calls, stop_token_ids, and refusal of what is not implemented. The end-to-end tests use a tiny model fitted to make one call."""
import json
import threading
import urllib.error
import urllib.request

import pytest

pytest.importorskip("transformers")

from conftest import TOOL_ANSWER_TEXT, TOOL_CALL_TEXT, TOOL_LAYOUT  # noqa: E402

from epode_infer.server import (  # noqa: E402
    DEFAULT_CHAT,
    EPODE_CHAT,
    TOOLS_HEAD,
    TOOLS_TAIL,
    BadRequest,
    check_messages,
    parse_tool_calls,
    render_builtin,
    render_chat,
    serve,
    tools_from_request,
)

TOOLS = [{"type": "function", "function": {"name": "calculator", "description": "Evaluate an arithmetic expression.",
                                           "parameters": {"type": "object", "properties": {"expression": {"type": "string"}},
                                                          "required": ["expression"]}}}]
ASK = [{"role": "user", "content": "What is 6*7?"}]
CALLED = ASK + [{"role": "assistant", "content": None,
                 "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "calculator", "arguments": '{"expression": "6*7"}'}}]},
                {"role": "tool", "tool_call_id": "call_1", "content": "42"}]


def post(url, body, raw=False):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read().decode() if raw else json.loads(r.read())


# ------------------------------------------------------------------ rendering and parsing (no model)
def test_tool_conversation_in_the_epode_layout():
    msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather in Paris and Rome?"},
            {"role": "assistant", "content": "Let me look.", "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "weather", "arguments": {"city": "Paris"}}},
                {"id": "b", "type": "function", "function": {"name": "weather", "arguments": '{"city": "Rome"}'}}]},
            {"role": "tool", "tool_call_id": "a", "content": "7 C"}, {"role": "tool", "tool_call_id": "b", "content": "15 C"}]
    tools = [{"type": "function", "function": {"name": "weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
    want = ("<|eot|><|system|>\nBe brief.\n\n" + TOOLS_HEAD + "\n" + json.dumps(tools[0], ensure_ascii=False) + TOOLS_TAIL
            + "<|user|>\nWeather in Paris and Rome?"
            + '<|assistant|>\nLet me look.\n<tool_call>\n{"name": "weather", "arguments": {"city": "Paris"}}\n</tool_call>\n'
              '<tool_call>\n{"name": "weather", "arguments": {"city": "Rome"}}\n</tool_call><|reserved_0|>'
            + "<|user|>\n<tool_response>\n7 C\n</tool_response>\n<tool_response>\n15 C\n</tool_response>"
            + "<|assistant|>\n")
    assert render_builtin(check_messages(msgs), tools, EPODE_CHAT) == want


def test_requests_without_tools_render_as_before():
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}, {"role": "assistant", "content": "A"}, {"role": "user", "content": "V"}]
    assert render_builtin(check_messages(msgs), None, DEFAULT_CHAT) == "<|system|>\nS<|user|>\nU<|assistant|>\nA<|user|>\nV<|assistant|>\n"
    assert render_chat(msgs, object(), DEFAULT_CHAT)[1] == ["<|user|>", "<|system|>"]


def test_message_validation():
    assert check_messages([{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}])[0]["content"] == "ab"
    assert check_messages(CALLED)[1] == {"role": "assistant", "content": "", "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": "calculator", "arguments": '{"expression": "6*7"}'}}]}
    for bad in ([{"role": "robot", "content": "x"}], [{"role": "assistant", "content": None}], [{"role": "tool", "content": 5}],
                [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}],
                [{"role": "assistant", "content": "", "tool_calls": [{"function": {"arguments": "{}"}}]}], [], "hello"):
        with pytest.raises(BadRequest):
            check_messages(bad)


def test_reading_tool_calls_from_a_reply():
    one = '<tool_call>\n{"name": "add", "arguments": {"a": 1, "b": 2}}\n</tool_call>'
    assert parse_tool_calls(one) == ("", [{"name": "add", "arguments": {"a": 1, "b": 2}}])
    text, calls = parse_tool_calls("I will add.\n" + one + "\n" + one.replace("1", "5"))
    assert text == "I will add." and [c["arguments"]["a"] for c in calls] == [1, 5]
    assert parse_tool_calls("plain answer") == ("plain answer", None)
    for broken in ('<tool_call>{"name": "add", "arguments": {"a": 1, </tool_call>',        # not JSON
                   '<tool_call>{"name": "add", "arguments": [1, 2]}</tool_call>',           # arguments are not an object
                   '<tool_call>["add"]</tool_call>',                                         # not an object
                   one + '\n<tool_call>{"name": "add", "arguments": {"a": 1'):               # a second call left open
        assert parse_tool_calls(broken) == (broken, None)                                    # returned unchanged, as text


def test_tool_choice():
    assert tools_from_request({"tools": TOOLS}) == TOOLS and tools_from_request({"tools": TOOLS, "tool_choice": "auto"}) == TOOLS
    assert tools_from_request({"tools": TOOLS, "tool_choice": "none"}) is None and tools_from_request({"tools": []}) is None
    for body in ({"tools": TOOLS, "tool_choice": "required"}, {"tools": TOOLS, "tool_choice": {"type": "function", "function": {"name": "calculator"}}},
                 {"tools": "calculator"}, {"tools": [{"type": "function"}]}, {"tools": [{"type": "retrieval", "function": {"name": "x"}}]}):
        with pytest.raises(BadRequest):
            tools_from_request(body)


# ------------------------------------------------------------------ end to end on a fitted tiny model
@pytest.fixture(scope="module")
def tool_server(tool_tokenizer, fit_replies):
    ask = render_chat(ASK, tool_tokenizer, TOOL_LAYOUT, TOOLS)[0]
    called = render_chat(CALLED, tool_tokenizer, TOOL_LAYOUT, TOOLS)[0]
    model = fit_replies([(ask, TOOL_CALL_TEXT), (called, TOOL_ANSWER_TEXT)])
    httpd = serve(model, tool_tokenizer, port=0, model_name="tiny-tools", chat_template=TOOL_LAYOUT)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions"
    httpd.shutdown()
    httpd.server_close()


def test_a_call_comes_back_as_tool_calls(tool_server):
    out = post(tool_server, {"model": "tiny-tools", "messages": ASK, "tools": TOOLS, "max_tokens": 24, "temperature": 0})
    choice = out["choices"][0]
    assert choice["finish_reason"] == "tool_calls" and choice["message"]["content"] is None
    call, = choice["message"]["tool_calls"]
    assert call["type"] == "function" and call["id"].startswith("call_") and call["function"]["name"] == "calculator"
    assert json.loads(call["function"]["arguments"]) == {"expression": "6*7"}                 # arguments are a JSON string, as in the OpenAI API


def test_the_tool_result_is_accepted_and_answered(tool_server):
    out = post(tool_server, {"model": "tiny-tools", "messages": CALLED, "tools": TOOLS, "max_tokens": 24, "temperature": 0})
    choice = out["choices"][0]
    assert choice["message"] == {"role": "assistant", "content": TOOL_ANSWER_TEXT} and choice["finish_reason"] == "stop"


def test_streamed_call(tool_server):
    raw = post(tool_server, {"model": "tiny-tools", "messages": ASK, "tools": TOOLS, "max_tokens": 24, "temperature": 0, "stream": True}, raw=True)
    events = [e[len("data: "):] for e in raw.strip().split("\n\n")]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e)["choices"][0] for e in events[:-1]]
    assert chunks[0]["delta"] == {"role": "assistant"} and chunks[-1]["finish_reason"] == "tool_calls"
    call, = [c for ch in chunks for c in ch["delta"].get("tool_calls", [])]
    assert call["index"] == 0 and call["function"]["name"] == "calculator" and json.loads(call["function"]["arguments"]) == {"expression": "6*7"}


def test_calls_are_read_only_when_tools_are_offered(tool_server, tool_tokenizer, fit_replies):
    # without tools in the request the same text is an ordinary reply: nothing is parsed
    plain = render_chat(ASK, tool_tokenizer, TOOL_LAYOUT)[0]
    model = fit_replies([(plain, TOOL_CALL_TEXT)])
    httpd = serve(model, tool_tokenizer, port=0, chat_template=TOOL_LAYOUT)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions"
        for body in ({"messages": ASK}, {"messages": ASK, "tools": TOOLS, "tool_choice": "none"}):
            msg = post(url, dict(body, max_tokens=24, temperature=0))["choices"][0]
            assert msg["message"] == {"role": "assistant", "content": TOOL_CALL_TEXT} and msg["finish_reason"] == "stop"
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_stop_token_ids_end_the_reply(tool_server, tool_tokenizer):
    stop = tool_tokenizer.convert_tokens_to_ids("is")
    body = {"model": "tiny-tools", "messages": CALLED, "tools": TOOLS, "max_tokens": 24, "temperature": 0, "stop_token_ids": [stop]}
    out = post(tool_server, body)["choices"][0]
    assert out["message"]["content"] == "The answer" and out["finish_reason"] == "stop"
    raw = post(tool_server, dict(body, tools=None, stream=True), raw=True)                    # streaming path (no tools: not buffered)
    assert "is" not in "".join(json.loads(e[6:])["choices"][0]["delta"].get("content", "") for e in raw.strip().split("\n\n")[:-1]).split()


@pytest.mark.parametrize("extra, message", [
    ({"tool_choice": "required"}, "tool_choice"),
    ({"n": 2}, "n must be 1"),
    ({"logprobs": True}, "logprobs"),
    ({"response_format": {"type": "json_object"}}, "response_format"),
    ({"stop_token_ids": "9"}, "stop_token_ids"),
    ({"messages": [{"role": "tool", "content": None}]}, "tool message"),
])
def test_what_is_not_implemented_is_refused(tool_server, extra, message):
    body = {"model": "tiny-tools", "messages": ASK, "tools": TOOLS, "max_tokens": 8, **extra}
    with pytest.raises(urllib.error.HTTPError) as e:
        post(tool_server, body)
    assert e.value.code == 400 and message in json.loads(e.value.read())["error"]["message"]
