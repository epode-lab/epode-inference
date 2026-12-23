"""One tool call across three repositories, on CPU: the epode-inference server, the epode-agent harness and the epode-eval backend.

A tiny model (4 layers, word-level tokenizer) is fitted for a few seconds to answer the agent's first request with one calculator
call and the follow-up, which carries the tool result, with a final answer. Everything else is the real code path of each repository:

    epode-agent  ChatClient sends messages + tools            ->  epode-inference  renders them, generates, parses <tool_call>
    epode-agent  runs the tool, sends the tool message back   ->  epode-inference  renders the result turn, generates the answer
    epode-eval   OpenAIBackend sends the same request         ->  the same server; the call is scored by the BFCL rules and the runner

The test needs the other two packages (pip install -e, or their checkouts on PYTHONPATH); it is skipped when they are missing. It checks
the wire protocol and the rendering, not what a model can do."""
import json
import os
import threading

import pytest

pytest.importorskip("transformers")
epode_agent = pytest.importorskip("epode_agent")
epode_eval = pytest.importorskip("epode_eval")

from conftest import TOOL_ANSWER_TEXT, TOOL_CALL_TEXT, TOOL_LAYOUT  # noqa: E402
from epode_agent import SYSTEM, Agent, ChatClient, Toolbox, calculator  # noqa: E402
from epode_eval import bfcl  # noqa: E402
from epode_eval import run as eval_run  # noqa: E402
from epode_eval.backends import OpenAIBackend  # noqa: E402
from epode_eval.tasks import Task  # noqa: E402

from epode_infer.server import EPODE_CHAT, check_messages, render_builtin, render_chat, serve  # noqa: E402

TASK = "What is 6*7?"
FIRST = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": TASK}]
CALL = {"name": "calculator", "arguments": {"expression": "6*7"}}
SECOND = FIRST + [{"role": "assistant", "content": "", "tool_calls": [{"id": "call_0", "type": "function", "function": {
    "name": "calculator", "arguments": json.dumps(CALL["arguments"])}}]}, {"role": "tool", "tool_call_id": "call_0", "name": "calculator", "content": "42"}]


@pytest.fixture(scope="module")
def toolbox():
    return Toolbox([calculator])            # a read-kind tool: allowed by the default policy


@pytest.fixture(scope="module")
def server(tool_tokenizer, fit_replies, toolbox):
    tools = toolbox.schemas()
    model = fit_replies([(render_chat(FIRST, tool_tokenizer, TOOL_LAYOUT, tools)[0], TOOL_CALL_TEXT),
                         (render_chat(SECOND, tool_tokenizer, TOOL_LAYOUT, tools)[0], TOOL_ANSWER_TEXT)])
    httpd = serve(model, tool_tokenizer, port=0, model_name="tiny-tools", chat_template=TOOL_LAYOUT)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    httpd.shutdown()
    httpd.server_close()


def test_agent_completes_one_tool_call_through_the_server(server, toolbox):
    client = ChatClient(server, "tiny-tools", profile="native", max_tokens=24, retries=0)
    r = Agent(client, toolbox, max_steps=4).run(TASK)
    assert (r.stopped, r.error) == ("answer", ""), r.error
    assert r.answer == TOOL_ANSWER_TEXT and (r.steps, r.calls, r.tool_errors, r.format_errors) == (2, 1, 0, 0)
    roles = [m["role"] for m in r.messages]
    assert roles == ["system", "user", "assistant", "tool", "assistant"]
    call, = r.messages[2]["tool_calls"]
    assert call["function"]["name"] == "calculator" and json.loads(call["function"]["arguments"]) == CALL["arguments"]
    assert r.messages[3]["content"] == "42" and r.messages[3]["tool_call_id"] == call["id"]      # the tool really ran: 6*7
    assert client.usage["requests"] == 2 and client.usage["completion_tokens"] > 0


def test_agent_profile_with_stop_token_ids_is_served(server, toolbox):
    # the profiles of the Epode chat models send stop_token_ids with every request; the server takes them (ids outside the reply here)
    from epode_agent import Profile
    client = ChatClient(server, "tiny-tools", profile=Profile("epode-like", stop_token_ids=[90, 91], max_tokens=24), retries=0)
    r = Agent(client, toolbox, max_steps=4).run(TASK)
    assert r.stopped == "answer" and r.answer == TOOL_ANSWER_TEXT and r.calls == 1


def test_eval_backend_reads_the_same_call(server, toolbox, tmp_path):
    be = OpenAIBackend(server, "tiny-tools", retries=0)
    reply, = be.chat([FIRST], 24, tools=[toolbox.schemas()])
    assert reply.error is None and reply.stopped and reply.tool_calls == [CALL]
    item = dict(messages=FIRST, tools=toolbox.schemas(), gold=[{"calculator": {"expression": ["6*7"]}}], meta=dict(cat="simple", id="x0"))
    res, marks, info = bfcl.score([item], [reply.text], [reply.tool_calls])
    assert marks == [True] and res["bfcl_simple"] == 100.0

    class OneCall(Task):                    # the same item through the runner, as a function-calling task
        name = "bfcl"

        def load(self, n, full):
            return [item]

        def tools(self):
            return [it["tools"] for it in self.items]

        def score(self, replies, tool_calls=None):
            return bfcl.score(self.items, replies, tool_calls)
    rep = eval_run.evaluate(be, ["bfcl"], str(tmp_path), registry={"bfcl": OneCall})
    assert rep["status"] == "complete" and rep["tasks"]["bfcl"]["outcomes"]["correct"] == 1 and eval_run.exit_code(rep) == 0


def test_eval_reports_a_dead_server_as_server_error_not_as_a_wrong_answer(tool_tokenizer, tmp_path):
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]                # a port nobody listens on
    s.close()

    class Ask(Task):
        name = "ask"

        def load(self, n, full):
            return [dict(messages=FIRST)]

        def score(self, replies):
            return {"ask": 0.0}, [False]
    rep = eval_run.evaluate(OpenAIBackend(f"http://127.0.0.1:{port}/v1", "tiny-tools", retries=0, timeout=5), ["ask"], str(tmp_path),
                            registry={"ask": Ask})
    assert rep["tasks"]["ask"]["outcomes"]["server_error"] == 1 and rep["tasks"]["ask"]["outcomes"]["wrong"] == 0
    assert rep["status"] == "incomplete" and eval_run.exit_code(rep) == 2


def test_server_layout_equals_the_chat_template_of_the_models():
    """The server's built-in Epode layout gives the same prompt text as the Jinja chat template the models ship with
    (epode-eval compat/chat_template.jinja), tool conversations included."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(epode_eval.__file__))), "compat", "chat_template.jinja")
    if not os.path.exists(path):
        pytest.skip("epode-eval is installed without its compat/ folder")
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast
    tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel({"<unk>": 0}, unk_token="<unk>")))
    with open(path) as f:
        tok.chat_template = f.read()
    tools = [{"type": "function", "function": {"name": "weather", "description": "Current weather for a city, 气温.",
                                               "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    two = [{"id": "a", "type": "function", "function": {"name": "weather", "arguments": {"city": "Paris"}}},
           {"id": "b", "type": "function", "function": {"name": "weather", "arguments": '{"city": "Rome"}'}}]
    convs = [
        ([{"role": "user", "content": "Hi"}], None),
        ([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello."},
          {"role": "user", "content": "Again?"}], None),
        ([{"role": "user", "content": "Weather in Paris?"}], tools),
        ([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Paris and Rome?"},
          {"role": "assistant", "content": "Let me look.", "tool_calls": two},
          {"role": "tool", "tool_call_id": "a", "content": "7 C"}, {"role": "tool", "tool_call_id": "b", "content": "15 C"}], tools),
        ([{"role": "user", "content": "Paris?"}, {"role": "assistant", "content": None, "tool_calls": two[:1]},
          {"role": "tool", "tool_call_id": "a", "content": "7 C"}, {"role": "assistant", "content": "7 C in Paris."},
          {"role": "user", "content": "Thanks, and Rome?"}], tools),
    ]
    for msgs, tl in convs:
        ours = render_builtin(check_messages(msgs), tl, EPODE_CHAT)
        theirs = tok.apply_chat_template(check_messages(msgs), tools=tl, tokenize=False, add_generation_prompt=True)
        assert ours == theirs
