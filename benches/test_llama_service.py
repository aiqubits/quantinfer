import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from llama_service import (LLAMA, COUNT, NAMES, PAIRS, REQUESTS, assess, check_affinity, check_counts,
                           command, consume, finalize, median_longest_gap, payload, placement, reference_features,
                           service_table, stream, workload)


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


def report_for(profile):
    cpus, client = placement(profile, [0, 1, 2])
    context, prompts = workload(profile)
    report = dict(llama_revision=LLAMA, measured_pairs=PAIRS, activation={"mode": "strict"},
                  profile=profile, context_per_slot=context, server_cpus=cpus,
                  client_cpu=client, suppress_token_ids=[17], cases=[])
    report["host"] = {"affinity": [*cpus, client],
                      "cpu_locations": [dict(cpu=c, package=0, node="node0", core=c) for c in (*cpus, client)]}
    ticks = {}
    for prompt in prompts:
        for concurrency in (1, REQUESTS):
            paired = samples()
            for name, batches in paired.items():
                for batch in batches:
                    batch.update(workers_before=3, workers_after=3,
                                 cpu_before={f"cpu{cpu}": [0]*8 for cpu in cpus},
                                 cpu_after={f"cpu{cpu}": [99] + [0]*6 + [1] for cpu in cpus})
                    for s in batch["streams"]:
                        s["arrival_ms"] = [s["ttft_ms"] + i * s["tpot_ms"] for i in range(COUNT)]
                    if name == "quantinfer":
                        if len(cpus) > 1:
                            batch["pool_ticks_before"] = ticks.copy()
                            ticks = {tid: ticks.get(tid, 0) + 5 for tid in ("123", "124")}
                            batch["pool_ticks_after"] = ticks.copy()
                        steps = COUNT - 1 if concurrency > 1 else 0
                        prefill = (len(prompt) + 127) // 128
                        forwards = REQUESTS * (prefill + COUNT - 1 - steps) + steps
                        batch["metrics"] = dict(
                            requests_total=4, requests_finished_total=4, requests_rejected_total=0,
                            generated_tokens_total=32, batched_forward_steps_total=steps,
                            batched_sequences_total=steps * REQUESTS, online_gqa_rows_total=0,
                            tied_head_calls_total=REQUESTS * (COUNT - steps) + steps,
                            paged_gqa_rows_total=0,
                            q4_strict_calls_total=forwards * 196 - (prefill - 1) * REQUESTS * 5,
                            q4_vnni_calls_total=0, q4_avx2_calls_total=0)
            clock = (len(report["cases"]) + 1) * 10**15
            for pair in range(PAIRS + 1):
                for name in (NAMES if pair % 2 == 0 else reversed(NAMES)):
                    batch = paired[name][pair]
                    span = batch["seconds"] * 10**9
                    batch.update(start_ns=clock, end_ns=clock + span)
                    for j, s in enumerate(batch["streams"]):
                        start = clock + (j * span // REQUESTS if concurrency == 1 else j)
                        s.update(start_ns=start, sent_ns=start + 1000, end_ns=start + span // REQUESTS)
                    clock += span
            report["cases"].append(dict(prompt=prompt[:], concurrency=concurrency,
                                        samples=paired, gate=assess(paired)))
    return report


class ServiceReplay(unittest.TestCase):
    def test_strict_http_isa_requires_one_shared_cpu_backend(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            server, probe, backend, other = [root / f for f in ("llama-server", "probe", "cpu", "other")]
            for file in (server, probe, backend, other):
                file.touch()
            line = f"libggml-cpu.so.0 => {backend} (0x01)"
            alias = root / "libggml-cpu.so"
            alias.symlink_to(backend)
            with patch("llama_service.subprocess.check_output",
                       side_effect=[line, f"libggml-cpu.so => {alias} (0x02)", "AVX512 = 1\n"]) as run:
                self.assertEqual(reference_features(server), "AVX512 = 1")
                self.assertEqual(run.call_args.args[0], [probe.resolve(), "--cpu-features"])
            for bad in ("", "libggml-cpu.so => not found", f"libggml-cpu.so => {other}", line + "\n" + line):
                with patch("llama_service.subprocess.check_output", side_effect=[line, bad]):
                    with self.assertRaises(ValueError):
                        reference_features(server)

    def test_strict_http_isa_checks_reference_and_every_panel_including_warmup(self):
        avx2 = "AVX2 = 1 | FMA = 1 | F16C = 1 | BMI2 = 1"
        wide = avx2 + " | AVX512 = 1"
        args = ("server", "model.gguf", 1234)
        for isa, good, bad in (("avx2", avx2, wide), ("avx512", wide, avx2)):
            cmd = command("quantinfer", *args, cpu_isa=isa)
            self.assertEqual(cmd[cmd.index("--cpu-isa") + 1], isa)
            self.assertNotIn("--q4-activation-q8-avx2", cmd)
            self.assertNotIn("--cpu-isa", command("llama", *args, cpu_isa=isa))
            with self.assertRaises(ValueError):
                command("quantinfer", *args, mode="q8_avx2", cpu_isa=isa)
            report = report_for("dual")
            with self.assertRaises(ValueError):
                finalize(report, require_isa=isa)
            report.update(cpu_isa=isa, llama_cpu_features=good)
            metric = "q4_strict_avx512_calls_total"
            for case in report["cases"]:
                for batch in case["samples"]["quantinfer"]:
                    counts = batch["metrics"]
                    counts[metric] = counts["q4_strict_calls_total"] if isa == "avx512" else 0
            finalize(report, require_isa=isa)
            self.assertTrue(report["accepted"])
            self.assertIn(isa, service_table(report))
            for info in (bad, None):
                with self.assertRaises(ValueError):
                    finalize(dict(report, llama_cpu_features=info))
            for i in (0, PAIRS):
                counts = report["cases"][-1]["samples"]["quantinfer"][i]["metrics"]
                old = counts.pop(metric)
                with self.assertRaises(ValueError):
                    finalize(report)
                counts[metric] = old - 1 if old else 1
                with self.assertRaises(ValueError):
                    finalize(report)
                counts[metric] = old

    def test_replay_checks_profiles_and_retains_noise_failures(self):
        for profile in ("short", "dual", "long", "dual-long"):
            report = report_for(profile)
            finalize(report)
            self.assertTrue(report["accepted"])
            case = report["cases"][-1]
            noisy = case["samples"]["llama"][1]
            noisy["steal_fraction"] = .02
            for key in noisy["cpu_after"]:
                noisy["cpu_after"][key] = [98] + [0]*6 + [2]
            case["gate"] = assess(case["samples"])
            finalize(report)
            self.assertFalse(report["accepted"])
            self.assertIn("llama steal", service_table(report))

    def test_replay_requires_serial_and_concurrent_windows_on_the_same_clock(self):
        for problem in ("serial", "late", "clock", "elapsed", "missing", "end", "sent", "invalid"):
            report = report_for("short")
            serial = report["cases"][0]["samples"]["llama"][0]
            concurrent = report["cases"][1]["samples"]["quantinfer"][2]
            first, last = concurrent["streams"][0], concurrent["streams"][-1]
            if problem == "serial":
                serial["streams"][1]["start_ns"] -= 1
            elif problem == "late":
                start = first["start_ns"] + int(first["arrival_ms"][-1] * 1e6)
                last.update(start_ns=start, sent_ns=start, end_ns=start + 200_000_000)
            elif problem == "clock":
                concurrent["start_ns"] -= 1
                concurrent["end_ns"] -= 1
            elif problem == "elapsed":
                serial["end_ns"] += 1
            elif problem == "missing":
                del last["sent_ns"]
            elif problem == "end":
                last["end_ns"] = last["start_ns"] + 120_000_000
            elif problem == "sent":
                last["sent_ns"] = last["start_ns"] + 101_000_000
            else:
                last["end_ns"] = float(last["end_ns"])
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                finalize(report)
            self.assertFalse(report["accepted"])

    def test_stream_binds_first_and_last_arrivals_to_request_clock(self):
        for name in NAMES:
            lines = list(chunks(stream_lines(name)))
            response = Mock(status=200)
            response.headers.get_content_type.return_value = "text/event-stream"
            response.__iter__ = Mock(return_value=iter(line for _, line in lines))
            ticks = [0, 500, *(int(ms * 1e6) for ms, _ in lines), 40_000_000]
            with (patch("llama_service.http.client.HTTPConnection") as client,
                  patch("llama_service.time.perf_counter_ns", side_effect=ticks)):
                client.return_value.getresponse.return_value = response
                row = stream(name, 8080, [0] * 26, Mock(), [17])
            self.assertEqual((row["start_ns"], row["sent_ns"], row["end_ns"]), (0, 500, 40_000_000))
            self.assertEqual((row["ttft_ms"], row["arrival_ms"][-1]), (20, 34))

    def test_rejects_partial_matrix_changed_batch_or_edited_latency(self):
        for damage in ("profile", "missing", "duplicate", "prompt", "placement", "gate", "online",
                       "dispatch", "paged", "worker", "ticks", "suppress", "time", "warmup", "order", "error"):
            with self.subTest(damage=damage):
                report = report_for("dual")
                report["accepted"] = True
                cases = report["cases"]
                batch = cases[0]["samples"]["quantinfer"][0]
                stream = cases[-1]["samples"]["llama"][3]["streams"][1]
                if damage == "profile":
                    report["profile"] = "dual-long"
                elif damage == "missing":
                    cases.pop()
                elif damage == "duplicate":
                    cases[-1] = cases[-2]
                elif damage == "prompt":
                    cases[0]["prompt"][0] += 1
                elif damage == "placement":
                    report["client_cpu"] = 0
                elif damage == "gate":
                    cases[-1]["gate"]["passed"] = False
                elif damage == "online":
                    report["activation"]["online_attention"] = True
                elif damage == "dispatch":
                    batch["metrics"]["q4_strict_calls_total"] -= 1
                elif damage == "paged":
                    batch["metrics"]["paged_gqa_rows_total"] = 8
                elif damage == "worker":
                    batch["workers_before"] = 0
                elif damage == "ticks":
                    batch["cpu_after"]["cpu0"][7] = 4
                elif damage == "suppress":
                    report["suppress_token_ids"] = [88]
                elif damage == "time":
                    stream["arrival_ms"][-1] += 1
                elif damage == "warmup":
                    batch["streams"][0]["arrival_ms"][0] += 1
                elif damage == "order":
                    stream["arrival_ms"][1] = 10
                else:
                    report["error"] = "GGUF changed"
                with self.assertRaises(ValueError):
                    finalize(report)
                self.assertFalse(report["accepted"])


class ServiceComparison(unittest.TestCase):
    def test_dual_rejects_a_sibling_driver_or_inconsistent_socket_and_node(self):
        for key, value in (("cpu", 7), ("core", 0), ("core", False), ("package", 1), ("node", "node1")):
            with self.subTest(key=key, value=value):
                report = report_for("dual")
                report["host"]["cpu_locations"][-1][key] = value
                with self.assertRaisesRegex(ValueError, "topology"):
                    finalize(report)

    def test_dual_requires_both_inference_workers_to_advance_across_batches(self):
        for damage in ("missing", "idle", "pid", "backwards", "reset", "count", "boolean", "reused"):
            with self.subTest(damage=damage):
                report = report_for("dual-long")
                report["accepted"] = True
                batch = report["cases"][1]["samples"]["quantinfer"][0]
                before, after = batch["pool_ticks_before"], batch["pool_ticks_after"]
                if damage == "missing":
                    del batch["pool_ticks_after"]
                elif damage == "idle":
                    after["124"] = before["124"]
                elif damage == "pid":
                    after["124x"] = after.pop("124")
                elif damage == "backwards":
                    before["123"] -= 1
                elif damage == "reset":
                    before.clear()
                elif damage == "count":
                    batch["workers_after"] = 1
                elif damage == "boolean":
                    before["123"] = True
                elif damage == "reused":
                    after["125"] = after.pop("124")
                with self.assertRaisesRegex(ValueError, "inference"):
                    finalize(report)
                self.assertFalse(report["accepted"])

    def test_isolated_cpu_placement_and_profile_sizes(self):
        for profile in ("short", "long", "dual", "dual-long"):
            cpus, driver = placement(profile, [2, 5, 9, 13])
            dual = profile.startswith("dual")
            self.assertEqual(cpus, [2, 5] if dual else [2])
            self.assertEqual(driver, 9 if dual else 5)
            context, prompts = workload(profile)
            self.assertEqual([len(v) for v in prompts], [2048] if "long" in profile else [26, 256])
            self.assertGreaterEqual(context, max(map(len, prompts)) + COUNT)
            llama, qi = [command(name, "bin", "model", 1234, "q8_vnni", len(cpus), context)
                         for name in NAMES]
            def option(cmd, flag):
                return int(cmd[cmd.index(flag) + 1])
            self.assertEqual(option(llama, "--ctx-size"), REQUESTS * option(qi, "--context-length"))
            for cmd in [llama, qi]:
                self.assertEqual(option(cmd, "--threads"), len(cpus))
            self.assertEqual(option(llama, "--threads-batch"), len(cpus))
            if "long" in profile:
                self.assertGreaterEqual(option(qi, "--kv-budget-bytes"), REQUESTS * context * 28 * 8 * 128 * 8)
            else:
                self.assertNotIn("--kv-budget-bytes", qi)
        for cores in [[0], [0, 1], [0, 1, 1]]:
            with self.assertRaises(ValueError):
                placement("dual", cores)
        with self.assertRaises(ValueError):
            placement("unknown", [0, 1, 2])

    def test_worker_cpu_ticks_exclude_http_and_child_processes(self):
        process = Mock(pid=123)
        process.poll.return_value = None
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for tid, name in [("11", "quantinfer-cpu-"), ("12", "http")]:
                task = root / tid
                task.mkdir()
                (task / "comm").write_text(name + "\n")
                (task / "stat").write_text(f"{tid} (name ) here) R " + "0 " * 10 + "3 7 100 200")
            with (patch("llama_service.Path", return_value=root),
                  patch("llama_service.os.sched_getaffinity", return_value={0})):
                ticks = {}
                self.assertEqual(check_affinity(process, [0], pool_ticks=ticks), 2)
                self.assertEqual(ticks, {"11": 10})

    def test_reject_escaped_workers_or_silent_single_thread_fallback(self):
        process = Mock(pid=123)
        process.poll.return_value = None
        with patch("llama_service.Path") as path, patch("llama_service.os.sched_getaffinity") as mask:
            workers = [path.return_value / str(i) for i in range(2)]
            for i, worker in enumerate(workers):
                worker.name = str(i)
                (worker / "comm").read_text.return_value = "quantinfer-cpu-"
            path.return_value.iterdir.return_value = workers
            mask.return_value = {2, 5}
            self.assertEqual(check_affinity(process, [2, 5], True), 2)
            mask.return_value = {2, 5, 9}
            with self.assertRaisesRegex(ValueError, "escaped"):
                check_affinity(process, [2, 5])
            mask.return_value = {2, 5}
            path.return_value.iterdir.return_value = workers[:1]
            with self.assertRaisesRegex(ValueError, "inference workers"):
                check_affinity(process, [2, 5], True)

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
                      generated_tokens_total=32, batched_forward_steps_total=1, batched_sequences_total=2,
                      tied_head_calls_total=31, q4_avx2_calls_total=0, q4_strict_calls_total=31 * 196, q4_vnni_calls_total=0, online_gqa_rows_total=0)
        after = {k: v * 2 for k, v in before.items()}
        self.assertEqual(check_counts(before, after, 4, prompt_length=26), before)
        for key in after:
            with self.assertRaises(ValueError):
                check_counts(before, {**after, key: after[key] - 1}, 4, prompt_length=26)
        with self.assertRaises(ValueError):
            check_counts(before, after, 1, prompt_length=26)
        after.update(batched_forward_steps_total=1, batched_sequences_total=2,
                     tied_head_calls_total=before["tied_head_calls_total"] + 32,
                     q4_strict_calls_total=before["q4_strict_calls_total"] + 32 * 196)
        self.assertEqual(check_counts(before, after, 1, prompt_length=26)["batched_forward_steps_total"], 0)

    def test_service_cannot_silently_fall_back_to_strict_q4(self):
        args = ("quantinfer", "server", "weights", 1234)
        self.assertNotIn("--q4-activation-q8", command(*args))
        self.assertIn("--q4-activation-q8", command(*args, mode="q8_vnni"))
        self.assertNotIn("--q4-activation-q8", command("llama", *args[1:], mode="q8_vnni"))
        after = dict(requests_total=4, requests_finished_total=4, requests_rejected_total=0,
                     generated_tokens_total=32, batched_forward_steps_total=0, batched_sequences_total=0,
                     tied_head_calls_total=32, q4_avx2_calls_total=0, q4_strict_calls_total=0, q4_vnni_calls_total=32 * 196, online_gqa_rows_total=0)
        before = dict.fromkeys(after, 0)
        self.assertEqual(check_counts(before, after, 1, "q8_vnni", prompt_length=26), after)
        with self.assertRaises(ValueError):
            check_counts(before, after, 1, "strict", prompt_length=26)
        for change in [dict(q4_vnni_calls_total=0), dict(q4_strict_calls_total=1),
                       dict(q4_vnni_calls_total=0, q4_strict_calls_total=28)]:
            with self.assertRaises(ValueError):
                check_counts(before, {**after, **change}, 1, "q8_vnni", prompt_length=26)

    def test_avx2_service_rejects_missing_or_mixed_q4_coverage(self):
        args = ("bin", "model", 1234)
        cmd = command("quantinfer", *args, mode="q8_avx2", online=True)
        self.assertIn("--q4-activation-q8-avx2", cmd)
        self.assertNotIn("--q4-activation-q8", cmd)
        self.assertNotIn("--q4-activation-q8-avx2", command("llama", *args, mode="q8_avx2"))
        rows = 24 * 28 * REQUESTS
        after = dict(requests_total=4, requests_finished_total=4, requests_rejected_total=0,
                     generated_tokens_total=32, batched_forward_steps_total=7, batched_sequences_total=28,
                     tied_head_calls_total=11, q4_avx2_calls_total=11*196, q4_strict_calls_total=0, q4_vnni_calls_total=0,
                     online_gqa_rows_total=rows)
        before = dict.fromkeys(after, 0)
        self.assertEqual(check_counts(before, after, 4, "q8_avx2", prompt_length=26, online_rows=rows), after)
        for key in ("q4_vnni_calls_total", "q4_avx2_calls_total", "q4_strict_calls_total"):
            with self.assertRaises(ValueError):
                check_counts(before, dict(after, **{key: 1}), 4, "q8_avx2", prompt_length=26, online_rows=rows)
        with self.assertRaises(ValueError):
            check_counts(before, after, 4, "q8_vnni", prompt_length=26, online_rows=rows)
        del before["q4_avx2_calls_total"], after["q4_avx2_calls_total"]
        with self.assertRaises(ValueError):
            check_counts(before, after, 4, "q8_avx2", prompt_length=26, online_rows=rows)

    def test_online_service_needs_paired_vnni_and_exact_row_counts(self):
        args = ("server", "weights", 1234)
        self.assertNotIn("--online-attention", command("llama", *args, mode="q8_vnni", online=True))
        self.assertNotIn("--online-attention", command("quantinfer", *args, mode="q8_vnni"))
        with self.assertRaises(ValueError):
            command("quantinfer", *args, online=True)
        cmd = command("quantinfer", *args, mode="q8_vnni", online=True)
        self.assertEqual(cmd[cmd.index("--online-attention") + 1], "qwen3")
        rows = 24 * 28 * REQUESTS
        after = dict(requests_total=4, requests_finished_total=4, requests_rejected_total=0,
                     generated_tokens_total=32, batched_forward_steps_total=7, batched_sequences_total=28,
                     tied_head_calls_total=11, q4_avx2_calls_total=0, q4_strict_calls_total=0, q4_vnni_calls_total=11 * 196, online_gqa_rows_total=rows)
        before = dict.fromkeys(after, 0)
        self.assertEqual(check_counts(before, after, 4, "q8_vnni", prompt_length=26, online_rows=rows), after)
        for count in [0, rows - 8, rows + 8]:
            with self.assertRaises(ValueError):
                check_counts(before, after, 4, "q8_vnni", prompt_length=26, online_rows=count)
        del before["online_gqa_rows_total"]
        with self.assertRaises(ValueError):
            check_counts(before, after, 4, "q8_vnni", prompt_length=26)

    def test_long_prompts_require_every_chunk_and_decode_projection(self):
        for length, batches, sequences, forwards in [
                (256, 0, 0, 36), (2048, 0, 0, 92),
                (2048, 7, 27, 72), (2048, 8, 28, 72)]:
            concurrency = 4 if batches else 1
            after = dict(requests_total=4, requests_finished_total=4, requests_rejected_total=0,
                         generated_tokens_total=32, batched_forward_steps_total=batches,
                         batched_sequences_total=sequences, online_gqa_rows_total=0,
                         tied_head_calls_total=32 - sequences + batches,
                         q4_avx2_calls_total=0, q4_strict_calls_total=0, q4_vnni_calls_total=forwards * 196)
            before = dict.fromkeys(after, 0)
            self.assertEqual(check_counts(before, after, concurrency, "q8_vnni", prompt_length=length), after)
            strict = dict(after, q4_vnni_calls_total=0,
                          q4_strict_calls_total=196 * forwards - 5 * 4 * (length // 128 - 1))
            self.assertEqual(check_counts(before, strict, concurrency, prompt_length=length), strict)
            with self.assertRaises(ValueError):
                check_counts(before, dict(strict, q4_strict_calls_total=196 * forwards),
                             concurrency, prompt_length=length)
            for change in [dict(tied_head_calls_total=forwards),
                           dict(tied_head_calls_total=31 - sequences + batches),
                           dict(q4_vnni_calls_total=196 * forwards - 1),
                           dict(q4_vnni_calls_total=196 * (forwards - 1)),
                           dict(batched_sequences_total=sequences + 1),
                           dict(batched_sequences_total=29)]:
                with self.assertRaises(ValueError):
                    check_counts(before, {**after, **change}, concurrency, "q8_vnni", prompt_length=length)
            del before["batched_sequences_total"]
            with self.assertRaises(ValueError):
                check_counts(before, after, concurrency, "q8_vnni", prompt_length=length)

    def test_longest_gap_excludes_warmup_ttft_and_cross_stream_intervals(self):
        report = report_for("short")
        batches = report["cases"][1]["samples"]["quantinfer"]
        for batch, gap in zip(batches, (999, 2, 7, 3, 11, 8), strict=True):
            for i, stream in enumerate(batch["streams"]):
                times = [100 * (i + 1) + j for j in range(COUNT)]
                if i == 1:
                    times[-1] = times[-2] + gap
                stream["arrival_ms"] = times
        self.assertEqual(median_longest_gap(batches), 7)
        self.assertIn("7.00 |", service_table(report))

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
