import copy
import unittest

from tmac_pair import DECODE, FIXED, METRICS, assess, check_dispatch


def phase(calls, rows, elements):
    return dict(projections=calls, rows=rows, output_elements=dict(
        avx512x16=elements, avx2x8=0, avx2x1=0, neon=0, scalar=0))


def fixture():
    metrics = dict.fromkeys((*METRICS, *FIXED), 1)
    metrics.update(cpu_execution=None, kv_cache_dtype="f32", prefill_chunk_size=26,
                   decode_tokens=DECODE, max_sequence_length=26+DECODE+8, shared_lm_head_bytes=622329856)
    row = dict(tokens=list(range(DECODE)), metrics=metrics, steal=.001, label="sample")
    reference = [copy.deepcopy(row) for _ in range(6)]
    metrics["tmac_execution"] = dict(prefill=phase(196, 5096, 8945664),
                                     decode=phase(6272, 6272, 11010048))
    return dict(reference=reference, current=[copy.deepcopy(row) for _ in range(6)])


class TmacTests(unittest.TestCase):
    def test_tinyllama_requires_all_22_layers_without_grouped_decode_or_sharing(self):
        samples = fixture()
        for rows in samples.values():
            for row in rows:
                m = row["metrics"]
                m.update(shared_lm_head_bytes=0, prefill_chunk_size=128, max_sequence_length=1960)
                if "tmac_execution" in m:
                    m["tmac_execution"] = dict(prefill=phase(2310, 295680, 756940800),
                                               decode=phase(4928, 4928, 12615680))
        self.assertTrue(assess(samples, 1920, True, tiny=True)["accepted"])
        trace = samples["current"][2]["metrics"]["tmac_execution"]
        trace["decode"]["grouped_gqa_rows"] = 896
        with self.assertRaisesRegex(ValueError, "decode"):
            assess(samples, 1920, True, tiny=True)
        del trace["decode"]["grouped_gqa_rows"]
        samples["reference"][0]["metrics"]["shared_lm_head_bytes"] = 622329856
        with self.assertRaisesRegex(ValueError, "workload"):
            assess(samples, 1920, True, tiny=True)

    def test_warmup_excluded_from_latency_only(self):
        samples = fixture()
        samples["current"][0]["metrics"]["ttft_ms"] = 50
        self.assertTrue(assess(samples, 26, True)["accepted"])
        samples["reference"][0]["tokens"][-1] = 999
        with self.assertRaisesRegex(ValueError, "tokens differ"):
            assess(samples, 26, True)

    def test_detect_incomplete_or_fallback_dispatch_in_either_phase(self):
        trace = fixture()["current"][0]["metrics"]["tmac_execution"]
        for phase in ("prefill", "decode"):
            broken = fixture()["current"][0]["metrics"]["tmac_execution"]
            broken[phase]["rows"] -= 1
            with self.assertRaisesRegex(ValueError, phase):
                check_dispatch(broken, 26, True)
            elements = trace[phase]["output_elements"]
            elements["avx2x8"], elements["avx512x16"] = elements["avx512x16"], 0
            with self.assertRaises(ValueError):
                check_dispatch(trace, 26, True)
        check_dispatch(trace, 26, False)

    def test_long_decode_requires_all_grouped_gqa_rows(self):
        for length, grouped in [(1022, 31), (2048, 32), (4095, 32), (32767, 1)]:
            trace = fixture()["current"][0]["metrics"]["tmac_execution"]
            trace["prefill"] = phase(((length+127)//128)*196, length*196, length*28*12288)
            with self.assertRaisesRegex(ValueError, "decode"):
                check_dispatch(trace, length, True)
            trace["decode"]["grouped_gqa_rows"] = grouped * 28
            check_dispatch(trace, length, True)
            trace["decode"]["grouped_gqa_rows"] -= 1
            with self.assertRaisesRegex(ValueError, "decode"):
                check_dispatch(trace, length, True)

    def test_reject_kv_changes_missing_pairs_and_unstable_runs(self):
        for side in ("reference", "current"):
            for kind in ("kv_cache_capacity_bytes", "prefill_workspace_allocated_bytes"):
                samples = fixture()
                samples[side][-1]["metrics"][kind] += 1
                with self.assertRaisesRegex(ValueError, "allocation"):
                    assess(samples, 26, True)
            samples = fixture()
            samples[side][2]["metrics"]["ttft_ms"] = 2
            self.assertFalse(assess(samples, 26, True)["accepted"])
            samples[side].pop()
            with self.assertRaisesRegex(ValueError, "pairs"):
                assess(samples, 26, True)

    def test_fast_load_cannot_hide_slow_decode_steal_or_rss(self):
        for key in ("peak_rss_kib", "profile_decode_tokens_per_sec", "steal"):
            samples = fixture()
            for row in samples["current"]:
                row["metrics"]["model_load_ms"] = .80
                if key == "steal":
                    row["steal"] = .02
                else:
                    row["metrics"][key] = .90 if key.endswith("sec") else 1.15
            self.assertFalse(assess(samples, 26, True)["accepted"])
