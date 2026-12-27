import copy
import json
import unittest

from llama_service import COUNT, NAMES, PAIRS, REQUESTS, assess, check_counts, command, consume, payload


def stream_lines(name):
    events = []
    for i in range(COUNT):
        if name == "quantinfer":
            event = {"request_id": 71, "token_id": i, "finish_reason": "length" if i == COUNT - 1 else None}
        else:
            event = {"stop": False, "tokens": [i]}
        events.append(event)
    if name == "llama":
        events.append({"tokens": [], "stop": True, "stop_type": "limit", "truncated": False,
                       "tokens_evaluated": 26, "tokens_predicted": COUNT, "tokens_cached": 33,
                       "generation_settings": {"ignore_eos": True,
                                               "logit_bias": [{"bias": None, "token": 17}]},
                       "timings": {"cache_n": 0, "prompt_n": 26}})
    return events


def chunks(events):
    yield 1, b": comment"
    for index, event in enumerate(events):
        yield 20 + 2 * index, b"data: " + json.dumps(event).encode()


def samples():
    # The warm-up has slower timings to detect accidental inclusion.
    return {name: [dict(seconds=1 if i else 30, steal_fraction=.01,
                        streams=[dict(tokens=list(range(COUNT)), suppress_token_ids=[17], ttft_ms=100 if i else 300, tpot_ms=10)
                                 for _ in range(REQUESTS)]) for i in range(PAIRS + 1)] for name in NAMES}


class ServiceComparison(unittest.TestCase):
    def test_matching_greedy_protocol_and_cpu_only_options(self):
        _, left = payload("llama", list(range(26)))
        _, right = payload("quantinfer", list(range(26)), [17])
        self.assertEqual(left["prompt"], right["tokens"])
        self.assertEqual(right["suppress_token_ids"], [17])
        self.assertFalse(left["cache_prompt"])
        self.assertTrue(left["return_tokens"])
        self.assertEqual(left["n_predict"], right["max_new_tokens"])
        for sample in (left, right):
            self.assertEqual(sample["temperature"], 0)
            self.assertTrue(sample["ignore_eos"] and sample["stream"])
        cmd = command("llama", "llama-server", "weights", 1234)
        for option, value in [("--cache-type-k", "f32"), ("--cache-type-v", "f32"),
                              ("--threads", "1"), ("--threads-batch", "1"), ("--n-gpu-layers", "0")]:
            self.assertEqual(cmd[cmd.index(option) + 1], value)

    def test_time_tokens_excluding_completion_metadata(self):
        for name in NAMES:
            result = consume(name, chunks(stream_lines(name)), 26, [17])
            self.assertEqual(result["tokens"], list(range(COUNT)))
            self.assertEqual(result["ttft_ms"], 20)
            self.assertEqual(result["tpot_ms"], 2)

    def test_reference_eog_set_is_required_and_must_match_each_request(self):
        events = stream_lines("llama")
        self.assertEqual(consume("llama", chunks(events), 26)["suppress_token_ids"], [17])
        with self.assertRaises(ValueError):
            payload("quantinfer", [3])
        with self.assertRaises(ValueError):
            consume("llama", chunks(events), 26, [18])
        with self.assertRaises(ValueError):
            consume("quantinfer", chunks(stream_lines("quantinfer")), 26, [1])
        for bias in [[], [{"token": 17}], [{"token": 17, "bias": -1}], [{"token": True, "bias": None}]]:
            events[-1]["generation_settings"]["logit_bias"] = bias
            with self.assertRaises(ValueError):
                consume("llama", chunks(events), 26)
        rows = samples()
        rows["quantinfer"][1]["streams"][0]["suppress_token_ids"] = [18]
        with self.assertRaises(ValueError):
            assess(rows)

    def test_rejects_cached_truncated_and_mixed_streams(self):
        for change in [dict(truncated=True), dict(stop_type="eos"), dict(tokens_predicted=1),
                       dict(timings=dict(cache_n=25, prompt_n=1)), dict(tokens_evaluated=27)]:
            events = stream_lines("llama")
            events[-1].update(change)
            with self.assertRaises(ValueError):
                consume("llama", chunks(events), 26)
        for change in [dict(request_id=3), dict(finish_reason="timeout"), dict(token_id=None)]:
            events = stream_lines("quantinfer")
            events[2].update(change)
            with self.assertRaises(ValueError):
                consume("quantinfer", chunks(events), 26, [17])
        for name in NAMES:
            events = stream_lines(name)
            with self.assertRaises(ValueError):
                consume(name, chunks(events[:-1]), 26, [17])

    def test_counters_require_real_batches_and_exact_completions(self):
        before = dict(requests_total=4, requests_finished_total=4, requests_rejected_total=0,
                      generated_tokens_total=32, batched_forward_steps_total=1,
                      q4_strict_calls_total=1, q4_vnni_calls_total=0)
        after = {k: v * 2 for k, v in before.items()}
        self.assertEqual(check_counts(before, after, 4), before)
        for key in after:
            with self.assertRaises(ValueError):
                check_counts(before, {**after, key: after[key] - 1}, 4)
        with self.assertRaises(ValueError):
            check_counts(before, after, 1)
        after["batched_forward_steps_total"] = 1
        self.assertEqual(check_counts(before, after, 1)["batched_forward_steps_total"], 0)

    def test_service_cannot_silently_fall_back_to_strict_q4(self):
        args = ("quantinfer", "server", "weights", 1234)
        self.assertNotIn("--q4-activation-q8", command(*args))
        self.assertIn("--q4-activation-q8", command(*args, vnni=True))
        self.assertNotIn("--q4-activation-q8", command("llama", *args[1:], vnni=True))
        after = dict(requests_total=4, requests_finished_total=4, requests_rejected_total=0,
                     generated_tokens_total=32, batched_forward_steps_total=0,
                     q4_strict_calls_total=0, q4_vnni_calls_total=28)
        before = dict.fromkeys(after, 0)
        self.assertEqual(check_counts(before, after, 1, True), after)
        with self.assertRaises(ValueError):
            check_counts(before, after, 1, False)
        for change in [dict(q4_vnni_calls_total=0), dict(q4_strict_calls_total=1),
                       dict(q4_vnni_calls_total=0, q4_strict_calls_total=28)]:
            with self.assertRaises(ValueError):
                check_counts(before, {**after, **change}, 1, True)

    def test_enforces_p95_throughput_and_noise(self):
        rows = samples()
        self.assertTrue(assess(rows)["passed"])
        self.assertEqual(assess(rows)["summary"]["llama"]["tokens_per_second"], REQUESTS * COUNT)
        target = rows["quantinfer"]
        target[1]["streams"][0]["ttft_ms"] = 116
        self.assertTrue(assess(rows)["passed"])
        target[1]["streams"][1]["ttft_ms"] = 116
        self.assertFalse(assess(rows)["passed"])
        rows = samples()
        for row in rows["quantinfer"][1:]:
            row["seconds"] = 1.12
        self.assertIn("throughput", assess(rows)["failures"])
        for key, value in [("steal_fraction", .011), ("seconds", 1.26)]:
            rows = samples()
            rows["llama"][1][key] = value
            self.assertFalse(assess(rows)["passed"])

    def test_missing_and_divergent_samples_cannot_pass(self):
        rows = samples()
        for batch in rows["quantinfer"]:
            for stream in batch["streams"]:
                stream["tokens"][0] = 42
        self.assertIn("greedy token divergence", assess(rows)["failures"])
        for key in ["batch", "stream", "token", "timing"]:
            broken = copy.deepcopy(rows)
            target = broken["quantinfer"]
            if key == "batch":
                target.pop()
            if key == "stream":
                target[1]["streams"].pop()
            if key == "token":
                target[2]["streams"][2]["tokens"].pop()
            if key == "timing":
                target[2]["streams"][2]["tpot_ms"] = float("nan")
            with self.assertRaises(ValueError):
                assess(broken)
