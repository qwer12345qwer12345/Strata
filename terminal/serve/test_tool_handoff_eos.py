import json
import threading
import unittest
import urllib.request

from serve import test_server as fixtures
from serve.server import (PENALTY_ORIGIN_KEY, TOOL_HANDOFF_WINDOW, ByteTokenizer,
                          ChatTemplate, MockEngine, Service, serve)


THINKING = "Inspect the changes and write the patch.</think>\n\n"
PREAMBLE = "Apply the patch:"
CALL = fixtures.UnfinishedToolCall.WHOLE.removeprefix("</think>\n\n")
VERIFY = "The interface is documented. Let me verify the working tree."
TOOLS = [{"type": "function", "function": {"name": "write", "parameters": {
    "type": "object", "properties": fixtures.UnfinishedToolCall.PROPS}}}]


class RecordingEngine(MockEngine):
    def __init__(self, tok, scripts):
        super().__init__(tok, scripts)
        self.info = {"logit_bias": 1}
        self.calls = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.calls.append((list(ids), max_new, dict(sampling or {})))
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class ToolHandoffEos(unittest.TestCase):
    def service(self, first=THINKING + PREAMBLE, enabled=True):
        tok = ByteTokenizer()
        suffix = "\n" + CALL
        engine = RecordingEngine(tok, [first, suffix[:TOOL_HANDOFF_WINDOW], suffix[TOOL_HANDOFF_WINDOW:]])
        svc = Service(engine, tok, ChatTemplate(fixtures.ROOT / "serve/chat_template.jinja"))
        svc.tool_handoff_eos_retry = enabled
        return svc, engine, tok

    def test_stream_continues_same_prefix_and_delivers_the_call_once(self):
        svc, engine, tok = self.service()
        httpd = serve(svc, port=0)
        try:
            body = {"model": "m", "messages": [{"role": "user", "content": "Apply the patch"}],
                    "tools": TOOLS, "stream": True, "max_tokens": 512, "logit_bias": {"32": -2}}
            request = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions",
                                             data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=10) as response:
                frames = [line[6:] for line in response.read().decode().splitlines() if line.startswith("data: ")]
        finally:
            httpd.shutdown()
            httpd.server_close()

        self.assertEqual(frames[-1], "[DONE]")
        choices = [choice for raw in frames[:-1] for choice in json.loads(raw)["choices"]]
        self.assertEqual([c["finish_reason"] for c in choices if c["finish_reason"]], ["tool_calls"])
        calls = [call for c in choices for call in c["delta"].get("tool_calls", [])]
        self.assertEqual([c["function"]["name"] for c in calls if c["function"].get("name")], ["write"])
        arguments = json.loads("".join(c["function"].get("arguments", "") for c in calls))
        self.assertEqual(arguments["content"], "all of it")
        visible = "".join(c["delta"].get("content") or "" for c in choices)
        self.assertEqual(visible.strip(), PREAMBLE)

        (start, _, _), (handoff, limit, sampling), (continued, left, restored) = engine.calls
        self.assertEqual(handoff, start + tok.encode(THINKING + PREAMBLE, parse_special=True))
        self.assertEqual(continued, handoff + tok.encode(("\n" + CALL)[:limit], parse_special=True))
        self.assertEqual(limit, TOOL_HANDOFF_WINDOW)
        self.assertEqual(left, 512 - (len(continued) - len(start)))
        self.assertEqual(sampling["logit_bias"], {32: -2, **dict.fromkeys(svc.stop_ids, -100)})
        self.assertEqual(restored["logit_bias"], {"32": -2})
        self.assertEqual([p[PENALTY_ORIGIN_KEY] for p in (sampling, restored)], [len(start)] * 2)
        self.assertTrue(all(p["strata_checkpoint"] is False for p in (sampling, restored)))

    def test_normal_stops_and_already_started_calls_are_left_alone(self):
        cases = (
            (THINKING + PREAMBLE, False, True, {}, 512),
            (THINKING + "Done.", True, True, {}, 512),
            (THINKING + "Let me verify the working tree. It is clean.", True, True, {}, 512),
            (THINKING + CALL + "\n\nResults:", True, True, {}, 512),
            (THINKING + "```\nwrite:", True, True, {}, 512),
            (THINKING + PREAMBLE, True, False, {}, 512),
            (THINKING + PREAMBLE, True, True, {"stop": ":"}, 512),
            (THINKING + PREAMBLE, True, True, {}, len(THINKING + PREAMBLE) + 1),
        )
        for first, enabled, with_tools, sampling, cap in cases:
            with self.subTest(first=first, enabled=enabled, with_tools=with_tools, sampling=sampling, cap=cap):
                svc, engine, _ = self.service(first, enabled)
                results = list(svc._run([1], True, [t["function"] for t in TOOLS] if with_tools else [],
                                        cap, sampling, threading.Event()))
                self.assertEqual(results[-1][1]["finish"], "stop")
                self.assertEqual(len(engine.calls), 1)

    def test_verification_sentence_keeps_a_probe_only_when_it_opens_a_call(self):
        class ToolTokenizer(ByteTokenizer):
            SPECIALS = [*ByteTokenizer.SPECIALS, "<tool_call>"]

        tok = ToolTokenizer()
        original = THINKING + VERIFY
        suffix = tok.encode("\n" + CALL, parse_special=True)
        end = TOOL_HANDOFF_WINDOW
        for opens_call, head in ((True, tok.decode(suffix[:end])), (False, "Nothing needed.")):
            with self.subTest(opens_call=opens_call):
                engine = RecordingEngine(tok, [original, head, tok.decode(suffix[end:])])
                svc = Service(engine, tok, ChatTemplate(fixtures.ROOT / "serve/chat_template.jinja"))
                svc.tool_handoff_eos_retry = True
                results = list(svc._run([1], True, [t["function"] for t in TOOLS], 512,
                                        {"temperature": 1.0, "top_p": 0.95}, threading.Event()))
                events = [event for kind, event in results if kind == "event"]
                self.assertEqual([event.call.name for event in events if event.kind == "tool_call"],
                                 ["write"] if opens_call else [])
                self.assertEqual("".join(event.text for event in events if event.kind == "content").strip(), VERIFY)
                self.assertEqual(len(engine.calls), 3 if opens_call else 2)
                self.assertEqual(engine.calls[1][2]["temperature"], 1.0)
                self.assertEqual(results[-1][1]["finish"], "stop")
                if not opens_call:
                    self.assertEqual(results[-1][1]["completion_tokens"],
                                     len(tok.encode(original, parse_special=True)) + 1)


if __name__ == "__main__":
    unittest.main()
