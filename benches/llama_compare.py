"""Comparable greedy CPU timings on exactly one GGUF. Never a native QIF gate."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import runpy
import statistics
import subprocess

from paired_quality import INTEGER_DTYPES, compare
from workload import (cpu_counters, digest, generated_tokens, gqa_dispatch, grouped_gqa_rows, host_report,
                      physical_cpus, steal_fraction)

FIXTURE = runpy.run_path(str(Path(__file__).with_name("qwen3-workload.py")))
METRICS = ('prefill_ms', 'ttft_ms', 'profile_decode_tokens_per_sec')
MAX_STEAL = .01
MAX_SPREAD = 1.25
LLAMA = '0ec4027a2a0183de87c007069adddc06e665f7de'


STRICT_X86 = ('q4_0', 'q4_k', 'q5_k', 'q6_k', 'f32')
COMPACT_MODES = {'f16_fma': 'f16', 'bf16_fma': 'bf16', 'bf16_dot': 'bf16'}


def verified_fused(directory, revision, model_sha, dtype, compact=None):
    if not revision or dtype != (COMPACT_MODES.get(compact) if compact else 'f32'):
        raise ValueError('floating prefill requires matching weights and the source commit')
    control, candidate = (json.loads((directory / name).read_text())
                          for name in ('control.json', 'task-quality.json'))
    compare(control, candidate)
    if (candidate['variant'] != (compact or 'f32_fma') or candidate['source_commit'] != revision
            or candidate['artifact_sha256'] != model_sha):
        raise ValueError('quality evidence does not cover this floating model, mode and commit')
    return dict(mode=compact or 'fused', online_attention=candidate.get('online_attention', False),
                control_sha256=digest(directory / 'control.json'),
                candidate_sha256=digest(directory / 'task-quality.json'),
                reference_sha256=candidate['reference_sha256'])


def calibration_digest(path):
    fields = path.read_text().split()
    if len(fields) != 2 or fields[1] != 'imatrix.json' or not re.fullmatch('[0-9a-f]{64}', fields[0]):
        raise ValueError('invalid calibrated integer identity')
    return fields[0]


def verified_integer(directory, revision, model_sha, dtype):
    """Require both sides of the public task pair for this exact model."""
    if dtype not in (*INTEGER_DTYPES, 'q4_0') or not revision:
        raise ValueError('integer comparison requires Q4_0, K or Q8_0 weights and the source commit')
    control, candidate = (json.loads((directory / name).read_text())
                          for name in ('control.json', 'task-quality.json'))
    compare(control, candidate)
    if (candidate['variant'] != f'{dtype}_integer' or candidate['source_commit'] != revision
            or candidate['artifact_sha256'] != model_sha):
        raise ValueError('quality evidence does not cover this source, format and GGUF')
    calibration = directory / 'imatrix.sha256'
    metadata = {}
    if dtype == 'q4_0' and not calibration.is_file():
        raise ValueError('calibrated AVX2 Q4_0 imatrix identity is missing')
    if calibration.is_file():
        if dtype not in ('q4_k', 'q5_k', 'q4_0'):
            raise ValueError('invalid calibrated integer identity')
        metadata['imatrix_sha256'] = calibration_digest(calibration)
    return dict(mode='q8_avx2' if dtype == 'q4_0' else 'integer', **metadata,
                online_attention=candidate.get('online_attention', False),
                control_sha256=digest(directory / 'control.json'),
                candidate_sha256=digest(directory / 'task-quality.json'),
                reference_sha256=candidate['reference_sha256'])


def verified_vnni(directory, revision, model_sha, dtype):
    """Admit a calibrated candidate only on the exact evaluated bytes."""
    if dtype != 'q4_0' or not revision:
        raise ValueError('VNNI comparison requires Q4_0 and the source commit')
    control, candidate = (json.loads((directory / name).read_text())
                          for name in ('control.json', 'task-quality.json'))
    compare(control, candidate)
    if (candidate['variant'] != 'q4_vnni' or candidate['source_commit'] != revision
            or candidate['artifact_sha256'] != model_sha):
        raise ValueError('quality evidence does not cover this source and GGUF')
    if not (directory / 'imatrix.sha256').is_file():
        raise ValueError('calibrated imatrix identity is missing')
    return dict(mode='q8_vnni', online_attention=candidate.get('online_attention', False),
                control_sha256=digest(directory / 'control.json'),
                candidate_sha256=digest(directory / 'task-quality.json'),
                reference_sha256=candidate['reference_sha256'],
                imatrix_sha256=calibration_digest(directory / 'imatrix.sha256'))


def require_avx2_backend(cpu):
    if cpu.get('requested_isa') != 'Avx2' or cpu.get('effective_isa') != 'Avx2':
        raise ValueError('AVX2 comparison requires requested and effective Avx2 dispatch')


def verify_avx2_reference(info):
    # The pinned GGML backend reports compiled CPU features. Host CPUID
    # alone cannot tell whether the reference was built with -march=native.
    enabled = set(re.findall(r'\b([A-Z0-9_]+)\s*=\s*1\b', info))
    if (not {'AVX2', 'FMA', 'F16C', 'BMI2'} <= enabled
            or any(key.startswith(('AVX512', 'AMX', 'AVX_VNNI')) for key in enabled)):
        raise ValueError(f'expected an AVX2 llama.cpp CPU build, got {info!r}')


def verify_avx512_reference(info):
    if not re.search(r'\bAVX512\s*=\s*1\b', info):
        raise ValueError(f'expected an AVX-512 llama.cpp CPU build, got {info!r}')


def kv_only_prefill(dtype, mode, online, workers):
    resident = dtype in ('q4_0', 'q4_k', 'q5_k', 'q6_k') or (dtype == 'f32' and workers in (1, 2))
    return mode == 'strict' and not online and resident


def verify_dispatch(cpu, dtype, mode, prompt_length, output_count, *, online=False,
                    require_avx512=False, require_avx2=False,
                    require_amx=False, pre_grouped_reference=False, pre_kv_reference=False):
    avx2_q4 = mode == 'q8_avx2'
    dynamic = mode == 'q8_vnni' or avx2_q4
    integer = mode == 'integer'
    compact = mode in COMPACT_MODES
    fused = mode == 'fused' or (compact and mode.endswith('_fma'))
    if (mode not in ('strict', 'q8_vnni', 'q8_avx2', 'integer', 'fused', *COMPACT_MODES)
            or (dynamic and dtype != 'q4_0')
            or (mode == 'fused' and dtype != 'f32')
            or (compact and COMPACT_MODES[mode] != dtype)
            or (not compact and dtype in COMPACT_MODES.values())
            or (integer and dtype not in INTEGER_DTYPES) or min(prompt_length, output_count) <= 0):
        raise ValueError('invalid CPU comparison mode or workload')
    isa = cpu.get('effective_isa')
    if require_avx2:
        require_avx2_backend(cpu)
    if (require_avx512 or require_avx2) and mode == 'strict' and dtype == 'f32':
        target = 'Avx512' if require_avx512 else 'Avx2'
        workers = cpu.get('effective_threads')
        expected = dict(dtype='F32', layout='output_panels_16', isa=target,
                        kernel='f32_panel_13x32' if require_avx512 else 'f32_panel_6x16')
        head = dict(dtype='F32', layout='output_rows', isa='Scalar', kernel='f32_output_dot')
        projections = [e for e in cpu.get('matmul_dispatch', []) if e != head]
        if isa != target or workers not in (1, 2) or projections != [expected]:
            raise ValueError(f'strict {target} F32 projection dispatch required')
    elif require_avx512 or (require_avx2 and mode == 'strict'):
        target = 'Avx512' if require_avx512 else 'Avx2'
        expected = dict(dtype=dtype.upper(), layout='output_rows', isa=target,
                        kernel='decoded_k_output_dot' if dtype.endswith('_k') else 'q4_0_output_dot')
        if dtype == 'q6_k':
            expected.update(layout='output_panels_16',
                            kernel='q6_k_panel_tokens_16' if require_avx512 else 'q6_k_panel_6x16')
            if cpu.get('effective_threads') not in (1, 2):
                raise ValueError('missing or invalid worker count for Q6_K')
        kernels = [e for e in cpu.get('matmul_dispatch', []) if e.get('dtype') != 'F32']
        if dtype not in STRICT_X86 or mode != 'strict' or isa != target or kernels != [expected]:
            raise ValueError(f'strict {target} {dtype} projection dispatch required')
    grouped = (grouped_gqa_rows(prompt_length, output_count, cpu.get('effective_threads', 1))
               if not pre_grouped_reference and isa in ('Avx2', 'Avx512') else 0)
    if cpu.get('grouped_gqa_rows', 0) != grouped:
        raise ValueError('unexpected grouped F32 decode coverage')
    if avx2_q4:
        kernels = [e for e in cpu.get('matmul_dispatch', []) if e.get('dtype') != 'F32']
        expected = dict(dtype='Q4_0', layout='output_rows', isa='Avx2', kernel='q4_0_q8_avx2')
        if kernels != [expected]:
            raise ValueError(f'invalid AVX2 Q4_0 dispatch: {kernels}')
    if compact:
        kernels = [e for e in cpu.get('matmul_dispatch', []) if e.get('dtype') != 'F32']
        expected = dict(dtype=dtype.upper(), layout='row_major', isa=isa, kernel='float16_tile_f32_accumulate')
        # Q/K/V/O plus gate/up/down contain 15 * 1024**2 weights per layer.
        if (isa not in ('Avx2', 'Avx512') or kernels != [expected]
                or (mode == 'bf16_dot' and isa != 'Avx512')
                or cpu.get('compact_projection_bytes') != 2 * 28 * 15 * 1024**2):
            raise ValueError('incomplete compact residency or SIMD dispatch')
    # Only the last chunk needs the final query, O and gate/up/down.
    ordered_rows = (kv_only_prefill(dtype, mode, online, cpu.get('effective_threads'))
                    and not (pre_grouped_reference or pre_kv_reference))
    cached = (prompt_length - 1) // 128 if ordered_rows else 0
    paired_rows = narrow_rows = column_splits = 0
    if mode == 'strict' and dtype.endswith('_k') and isa in ('Avx2', 'Avx512'):
        workers = cpu.get('effective_threads')
        if workers not in (1, 2):
            raise ValueError('missing or invalid worker count for strict K panels')
        # The final Q, O and three MLP projections never enter a row tile
        # on the ordered path. K and V still consume all prompt rows.
        # Both column halves cover the same logical rows. The balanced
        # 8+8 and 12+12 cases retain the original worker partition.
        full, tail = divmod(prompt_length, 128)
        if workers == 2 and 8 <= tail <= 32 and tail not in (16, 24):
            column_splits = 191 if ordered_rows else 192
            active = [tail]
        else:
            span = (tail + workers - 1) // workers
            active = [r for r in (span, tail - span) if r >= 8]
        if isa == 'Avx512':
            paired_rows = full * 128 + sum(active)
        elif dtype in ('q4_k', 'q5_k'):
            narrow_rows = full * 128 + sum(r for r in active if dtype != 'q5_k' or r != 16)
    for phase, expected in [('prefill', column_splits), ('decode', 0)]:
        actual = cpu.get('k_column_splits_' + phase, 0)
        if type(actual) is not int or actual != expected:
            raise ValueError(f'unexpected strict K column splits in {phase}')
    for key, rows in [('paired_k_rows', paired_rows), ('avx2_affine_rows', narrow_rows)]:
        expected = rows * (191 if ordered_rows else 192)
        if cpu.get(key + '_prefill', 0) != expected or cpu.get(key + '_decode', 0) != 0:
            raise ValueError(f'unexpected strict K projection coverage: {key}')
    k_panel_rows = 0
    if integer and dtype.endswith('_k'):
        # The effective float ISA can be AVX-512 on a host without VNNI.
        # Check the selected K product as well as the per-phase counts.
        kernels = [entry for entry in cpu.get('matmul_dispatch', [])
                   if entry.get('dtype') == dtype.upper()]
        allowed = {'Avx2': 'k_q8_k_avx2'}
        if isa == 'Avx512':
            allowed['Avx512'] = 'k_q8_k_avx512_vnni'
        if (isa not in allowed or len(kernels) != 1 or kernels[0].get('layout') != 'output_rows'
                or kernels[0].get('isa') not in allowed
                or kernels[0].get('kernel') != allowed[kernels[0]['isa']]):
            raise ValueError(f'invalid K integer projection dispatch: {kernels}')
        # The GGUF uses K=1024, 2048 or 3072 in all seven projections.
        # The paired matrix is limited to one or two physical cores.
        full, tail = divmod(prompt_length, 128)
        workers = cpu.get('effective_threads', 1)
        single = 24 <= tail <= 32 and workers <= 2
        tiled = tail if single or (tail % 32 == 0 and tail // 32 >= workers) else 0
        k_panel_rows = (128 * full + tiled) * 28 * 7
    if cpu.get('k_panel_rows_prefill', 0) != k_panel_rows or cpu.get('k_panel_rows_decode', 0) != 0:
        raise ValueError('unexpected interleaved K row coverage')
    if (require_avx2 or require_avx512) and mode == 'strict':
        # All 196 K projections have complete resident panels, including tails.
        if (cpu.get('ordered_k_tile_rows_prefill', 0) != 0
                or cpu.get('ordered_k_tile_rows_decode', 0) != 0):
            raise ValueError('unexpected generic K tile coverage')
    if online:
        rows = prompt_length // 8 * 8 * 28
        kernels = {'Avx2': 'gqa_online_4x2', 'Avx512': 'gqa_online_8x2'}
        expected = dict(kernel=kernels.get(isa), isa=isa, query_rows=rows)
        if (not (dynamic or integer or fused or compact) or not rows or isa not in kernels or cpu.get('gqa_online') != expected
                or cpu.get('gqa_prefill') or cpu.get('gqa_prefill_wide')):
            raise ValueError('online prefill did not cover the expected Qwen3 query rows')
    elif 'gqa_online' in cpu:
        raise ValueError('unexpected online attention')

    # The pinned model has 28 layers with seven projections each. Profiled
    # CLI generation runs the last emitted token through the model as well.
    # AMX is opt-in. A chunk with a partial 16-row stripe stays entirely
    # on VNNI, as do all decode calls. Count stripes separately from calls.
    vnni_tail = 0
    if require_amx:
        if mode != 'q8_vnni' or isa not in ('Avx2', 'Avx512'):
            raise ValueError('AMX requires calibrated dynamic Q4_0 with VNNI')
        chunks, tail = divmod(prompt_length, 128)
        vnni_tail = int(tail % 16 != 0)
        stripes = (8 * chunks + (0 if vnni_tail else tail // 16)) * 28 * 7
        if stripes:
            expected = dict(kernel='amx_int8_q4_0_q8_16x16x32', panels=stripes)
            if cpu.get('amx_prefill') != expected:
                raise ValueError('incomplete AMX projection coverage')
        elif 'amx_prefill' in cpu:
            raise ValueError('unexpected AMX tail')
    elif 'amx_prefill' in cpu:
        raise ValueError('unexpected AMX prefill')
    if 'amx_decode' in cpu:
        raise ValueError('unexpected AMX decode')
    w8_panels = integer and dtype == 'q8_0'
    w8_isa = cpu.get('ggml_q8_prefill', {}).get('isa')
    for phase, steps in [('prefill', (prompt_length + 127) // 128), ('decode', output_count)]:
        skipped = cached if phase == 'prefill' else 0
        expected_calls = steps * 28 * 7 - 5 * skipped
        # A final prefill chunk below eight rows uses ordered F32 arithmetic.
        eligible = (steps - int(0 < prompt_length % 128 < 8)) * 196 if phase == 'prefill' else 0
        expected_fused = eligible if fused else 0
        if cpu.get(f'{phase}_bf16_dot_calls', 0) != (eligible if mode == 'bf16_dot' else 0):
            raise ValueError(f'unexpected native BF16 projection coverage in {phase}')
        if compact:
            # The final one-row prompt chunk takes the same ordered matrix-vector
            # path as decode. Two to seven rows still use strict floating tiles.
            streamed = expected_calls if phase == 'decode' else int(prompt_length % 128 == 1) * 196
            if (cpu.get(f'{phase}_float_tile_calls', 0) != expected_calls - streamed
                    or cpu.get(f'{phase}_row_gemv_calls', 0) != streamed):
                raise ValueError(f'incomplete compact projections in {phase}')
        # Two balanced projection groups per layer. A one-token final
        # prompt chunk takes the same vector path as the decode loop.
        single_rows = output_count if phase == 'decode' else int(prompt_length % 128 == 1)
        groups = single_rows * 28 * 2 if compact and cpu.get('effective_threads') == 2 else 0
        if cpu.get(f'{phase}_compact_row_groups', 0) != groups:
            raise ValueError(f'unexpected compact row groups in {phase}')
        strict_k = (mode == 'strict' and dtype in ('q4_k', 'q5_k', 'q6_k')
                    and isa in ('Avx2', 'Avx512') and cpu.get('effective_threads') == 2)
        # Each single-row step groups QKV and gate/up in every layer.
        # A multi-row final chunk groups just the final gate/up.
        k_groups = single_rows * 56 + (steps - single_rows - skipped)
        if cpu.get(f'{phase}_k_panel_row_groups', 0) != (k_groups if strict_k else 0):
            raise ValueError(f'unexpected strict K row groups in {phase}')
        # Q4_K on AVX2 shares a single activation across two output panels.
        # Count completed projections, including one final query when
        # the ordered path uses a single GEMV for the final Q.
        k_gemv = single_rows * 196 + (steps - skipped - single_rows) * (5 if ordered_rows else 4)
        paired_gemv = k_gemv if mode == 'strict' and dtype == 'q4_k' and isa == 'Avx2' else 0
        if cpu.get(f'paired_q4_k_gemv_{phase}', 0) != paired_gemv:
            raise ValueError(f'unexpected paired Q4_K GEMV coverage in {phase}')
        quad = (mode == 'strict' and dtype in ('q4_k', 'q5_k') and isa == 'Avx512'
                and cpu.get('effective_threads') in (1, 2))
        actual = cpu.get(f'quad_affine_gemv_{phase}', 0)
        if type(actual) is not int or actual != (k_gemv if quad else 0):
            raise ValueError(f'unexpected 64-column affine GEMV coverage in {phase}')
        if cpu.get(f'{phase}_fused_float_calls', 0) != expected_fused:
            raise ValueError(f'unexpected FMA projection coverage in {phase}')
        if dtype == 'f32':
            # Short F32 tails below eight rows retain ordered arithmetic.
            # Each intermediate chunk skips five projections. A multi-row
            # final chunk sends just its last Q, O and MLP inputs through GEMV.
            tail = (prompt_length - 1) % 128 + 1
            selected = 5 if ordered_rows and phase == 'prefill' and tail > 1 else 0
            tiles = eligible - 5 * skipped - (selected if tail >= 8 else 0)
            gemv = single_rows * 196 + selected
            if (isa not in ('Avx512', 'Avx2') or cpu.get(f'{phase}_float_tile_calls', 0) != tiles
                    or cpu.get(f'{phase}_row_gemv_calls', 0) != gemv):
                raise ValueError(f'unexpected F32 projection coverage in {phase}')
        resident = (mode in ('strict', 'fused') and dtype == 'f32' and isa in ('Avx2', 'Avx512')
                    and cpu.get('effective_threads') in (1, 2))
        if cpu.get(f'{phase}_f32_panel_calls', 0) != (expected_calls if resident else 0):
            raise ValueError(f'incomplete F32 panel coverage in {phase}')
        calls = cpu.get(f'integer_{phase}', {})
        active = {key: count for key, count in calls.items() if count != 0}
        if active != ({dtype: expected_calls} if integer else {}):
            raise ValueError(f'unexpected integer projection counts in {phase}: {calls}')
        # K QKV and gate/up consume one input each, plus O and down.
        batches = steps * 28 * 4 if integer and dtype.endswith('_k') else 0
        if cpu.get(f'k_input_batches_{phase}', 0) != batches:
            raise ValueError(f'incomplete K input sharing in {phase}')
        # Every decode step retains all 196 projections for one token.
        if phase == 'decode':
            rows = output_count * 196
        elif ordered_rows:
            rows = prompt_length * 191 + 5
        else:
            rows = prompt_length * 192 + steps * 4
        for fmt, key in [('q4_k', 'q4_k_panel_rows'), ('q5_k', 'q5_panel_rows'), ('q6_k', 'q6_panel_rows')]:
            active_panel = dtype == fmt and mode == 'strict' and isa in ('Avx512', 'Avx2')
            if cpu.get(f'{key}_{phase}', 0) != (rows if active_panel else 0):
                raise ValueError(f'unexpected strict {fmt} panel rows in {phase}')
        if w8_panels:
            # All Qwen3-0.6B projections have complete groups of 16 outputs.
            # A CPU advertising AVX-512 can still lack VNNI and select AVX2.
            panels = cpu.get(f'ggml_q8_{phase}', {})
            expected_avx2 = expected_calls if w8_isa == 'Avx2' else 0
            if (isa not in ('Avx2', 'Avx512') or w8_isa not in ('Avx2', isa)
                    or panels.get('isa') != w8_isa or panels.get('output_channels') != 16
                    or panels.get('avx2_calls', 0) != expected_avx2
                    or panels.get('vnni_calls') != expected_calls - expected_avx2):
                raise ValueError(f'incomplete W8A8 panel coverage in {phase}')
        elif f'ggml_q8_{phase}' in cpu:
            raise ValueError(f'unexpected W8A8 panels in {phase}')
        counters = cpu.get(f'ggml_q4_{phase}', {})
        if dtype == 'q4_0':
            if require_amx and phase == 'prefill':
                expected_calls = vnni_tail * 28 * 7
                if not expected_calls:
                    if f'ggml_q4_{phase}' in cpu:
                        raise ValueError('unexpected VNNI projections during AMX prefill')
                    continue
            # For the last partial chunk, 27 layers schedule QKV and
            # gate/up by weight and O/down by column. Only K/V remain
            # multi-row on the final layer.
            tail = prompt_length % 128
            short = (ordered_rows and phase == 'prefill' and cpu.get('effective_threads') == 2
                     and ((isa == 'Avx2' and (8 <= tail <= 16 or 24 <= tail <= 32))
                          or (isa == 'Avx512' and 5 <= tail <= 15)))
            for key, count in [('short_by_weight', 27 * 5 + 2), ('short_by_column', 27 * 2)]:
                value = counters.get(key, 0)
                if type(value) is not int or value != (count if short else 0):
                    raise ValueError(f'unexpected short Q4_0 projection coverage: {phase} {key}')
            if (isa not in ('Avx2', 'Avx512') or counters.get('isa') != ('Avx2' if avx2_q4 else isa)
                    or counters.get('output_channels') != 16
                    or counters.get('vnni_calls') != (expected_calls if mode == 'q8_vnni' else 0)
                    or counters.get('avx2_calls', 0) != (expected_calls if avx2_q4 else 0)
                    or counters.get('strict_calls') != (0 if dynamic else expected_calls)):
                raise ValueError(f'incomplete {mode} Q4 panel coverage in {phase}: {counters}')
        elif counters:
            raise ValueError(f'unexpected Q4 projections in {phase}')


def verify_tied_head(metrics, decoded):
    # This benchmark pins Qwen3-0.6B. Its shared F32 embedding is exactly
    # representable by BF16 panels, including for quantized projections.
    # matmul_dispatch describes the logical fallback, not actual head calls.
    cpu = metrics['cpu_execution']
    isa = cpu.get('effective_isa')
    elements = 151936 * 1024
    if (isa not in ('Avx2', 'Avx512') or metrics.get('shared_lm_head_bytes') != elements * 4
            or cpu.get('tied_bf16_bytes') != elements * 2
            or 'shared_f32_decode' in cpu or any(k.startswith('independent_bf16_') for k in cpu)):
        raise ValueError('expected a shared Qwen3 BF16 vocabulary panel')
    for phase, calls in [('prefill', 1), ('decode', decoded)]:
        hit = cpu.get('tied_bf16_' + phase)
        if (hit != dict(isa=isa, kernel='tied_bf16_128', calls=calls)
                or type(hit['calls']) is not int):
            raise ValueError(f'incomplete Qwen3 BF16 head dispatch in {phase}: {hit}')


def verify_attention(cpu, prompt_length, decoded, threads, *, online, kv_only=False,
                     pre_short_wide_reference=False):
    # The CLI uses 128-row chunks and F32 KV for every comparison.
    expected = gqa_dispatch(cpu.get('effective_isa'), prompt_length, 128, decoded, threads,
                            online=online, kv_only=kv_only,
                            pre_short_wide_reference=pre_short_wide_reference)
    observed = {k: v for k, v in cpu.items() if k.startswith('gqa_') or k == 'grouped_gqa_rows'}
    if observed != expected:
        raise ValueError(f'incomplete Qwen3 GQA dispatch: {observed}, expected {expected}')


def verify_operator_timings(timings, prompt_length, decoded, threads, *, kv_only):
    """Count logical Qwen3 operations even when only part of a phase is grouped."""
    if not isinstance(timings, dict) or set(timings) != {'prefill', 'decode'}:
        raise ValueError('missing or unexpected operator trace phases')
    groups = {'qkv_proj': ('q_proj', 'k_proj', 'v_proj'),
              'kv_proj': ('k_proj', 'v_proj'), 'gate_up_proj': ('gate_proj', 'up_proj')}
    chunks = (prompt_length + 127) // 128
    selected = int(kv_only and threads <= 2 and (prompt_length - 1) % 128 != 0)
    # CLI profiles include the last forward even when its logits are not sampled.
    for phase, steps, heads, skipped, last in (
            ('prefill', chunks, 1, chunks - 1 if kv_only else 0, selected),
            ('decode', decoded, decoded, 0, 0)):
        layers = steps * 28
        queries = layers - skipped
        expected = dict(rope_tables=steps, final_rms=heads, lm_head=heads,
                        input_rms=layers, k_proj=layers, v_proj=layers, kv_append=layers,
                        q_proj=queries, qk_norm_rope=queries - last, k_norm_rope=skipped + last,
                        q_norm_rope=last, gqa=queries, o_proj=queries, residual_rms=queries,
                        gate_proj=queries, up_proj=queries, silu_mul=queries,
                        down_proj=queries, residual=queries)
        counts = {}
        if not isinstance(timings[phase], dict):
            raise ValueError(f'invalid {phase} operator timings')
        for name, item in timings[phase].items():
            if (not isinstance(item, dict) or set(item) != {'calls', 'elapsed_ns'}
                    or any(type(n) is not int or n <= 0 for n in item.values())):
                raise ValueError(f'invalid {phase} operator timing for {name}')
            calls = item['calls']
            if ((name == 'qkv_proj' and calls > queries - last)
                    or (name == 'kv_proj' and calls > skipped + last)):
                raise ValueError(f'unexpected {phase} grouping for {name}')
            for op in groups.get(name, (name,)):
                counts[op] = counts.get(op, 0) + calls
        if counts != {k: v for k, v in expected.items() if v}:
            raise ValueError(f'incomplete {phase} operator trace: {counts}, expected {expected}')


def read_sample(dest, run, prompt, threads, count, *, reference=False, trace=False):
    """Check a single stored probe output or CLI profile and its token log."""
    profile = json.loads(dest.with_suffix('.json').read_text())
    if reference:
        row = profile
        if (trace or row['threads'] != threads or row['prompt_tokens'] != prompt
                or row['requested_context'] != len(prompt) + count + 8):
            raise ValueError(f'{dest}: unexpected llama.cpp workload')
    else:
        row = profile['metrics']
        log = dest.with_suffix('.log').read_text()
        prompts = re.findall(r'^prompt_tokens=(\[[0-9, ]*\])$', log, re.MULTILINE)
        if len(prompts) != 1 or json.loads(prompts[0]) != prompt:
            raise ValueError(f'{dest}: unexpected CLI prompt')
        row['tokens'] = generated_tokens(log)
        cpu = row['cpu_execution']
        online = run['activation'].get('online_attention', False)
        verify_tied_head(row, count)
        kv_only = kv_only_prefill(run['dtype'], run['activation']['mode'], online, threads)
        verify_attention(cpu, len(prompt), count, threads, online=online, kv_only=kv_only)
        verify_dispatch(cpu, run['dtype'], run['activation']['mode'], len(prompt), count,
                        online=online, require_amx=run['require_amx'],
                        require_avx512=run.get('require_avx512', False), require_avx2=run.get('avx2_only', False))
        if (cpu['requested_threads'] != threads or cpu['effective_threads'] != threads
                or row['prefill_chunk_size'] != min(128, len(prompt))
                or profile['artifact_digest_scope'] != 'whole_file'
                or profile['cli_sha256'] != run['binary_sha256']['cli']
                or profile['artifact_sha256'] != run['gguf_sha256']):
            raise ValueError('QuantInfer CPU settings or GGUF changed')
        # Contiguous F32 K and V, 28 layers, 8 heads of width 128. The
        # last unmeasured forward pass also appends one token to the cache.
        stride = 2 * 28 * 8 * 128 * 4
        used = len(prompt) + count
        if (row['decode_tokens'] != count or row['kv_cache_dtype'] != 'f32'
                or row['max_sequence_length'] != used + 8 or row['kv_cache_bytes'] != used * stride
                or row['kv_cache_capacity_bytes'] != (used + 8) * stride
                or row['kv_cache_allocated_bytes'] != (used + 8) * stride):
            raise ValueError(f'{dest}: incorrect decode length or F32 KV accounting')
        timings = cpu.get('operator_timings', {})
        if trace:
            verify_operator_timings(timings, len(prompt), count, threads, kv_only=kv_only)
        elif timings != {}:
            raise ValueError(f'{dest}: unexpected operator trace')
    if not math.isclose(row['profile_decode_tokens_per_sec'] * row['profile_decode_ms'],
                        1000 * (count - 1), rel_tol=1e-9):
        raise ValueError(f'{dest}: decode rate disagrees with duration')
    if (len(row['tokens']) != count or any(type(t) is not int or not 0 <= t < 151936 for t in row['tokens'])
            or any(not math.isfinite(row[k]) or row[k] <= 0 for k in METRICS)):
        raise ValueError('incomplete output or invalid timing')
    if trace:
        return row['tokens'], timings
    return {k: row[k] for k in (*METRICS, 'tokens')}


def measure(args, run, name, prompt, threads, count, label, *, trace=False):
    dest = args.output / label
    with dest.with_suffix('.log').open('w') as log:
        if name == 'llama':
            result = subprocess.run([args.llama, args.model, str(threads), str(count)],
                                    input=' '.join(map(str, prompt)), text=True, capture_output=True,
                                    timeout=3600)
            log.write(result.stderr)
            result.check_returncode()
            dest.with_suffix('.json').write_text(result.stdout)
        else:
            command = [args.cli, 'generate', '--input', args.model, '--backend', 'cpu',
                       '--tokens', ','.join(map(str, prompt)), '--threads', str(threads),
                       '--max-new-tokens', str(count), '--max-sequence-length', str(len(prompt)+count+8),
                       '--kv-cache-dtype', 'f32', '--temperature', '0', '--ignore-eos',
                       '--prefill-chunk-size', '128', '--profile-report', dest.with_suffix('.json')]
            if args.avx2_only:
                command.extend(['--cpu-isa', 'avx2'])
            if args.fused_quality:
                command.append('--bf16-prefill' if args.activation_mode == 'bf16_dot' else '--fused-prefill')
            elif args.vnni_quality:
                command.append('--q4-activation-q8')
            elif args.integer_quality:
                command.append('--q4-activation-q8-avx2' if args.activation_mode == 'q8_avx2'
                               else '--integer-activations')
            if args.online_attention:
                command.append('--online-attention')
            if trace:
                command.append('--trace-cpu-operators')
            result = subprocess.run(command, stdout=subprocess.PIPE, stderr=log, text=True, timeout=3600)
            log.write(result.stdout)
            result.check_returncode()
    return read_sample(dest, run, prompt, threads, count, reference=name == 'llama', trace=trace)


def measured_timings(rows):
    """Yield each gate's measured series in pair order, excluding the warmup."""
    measured = rows[1:]
    for metric in METRICS:
        yield metric, [r[metric] for r in measured]
    # TTFT includes token 1. Combine within samples to preserve correlation.
    requests = [r['ttft_ms'] + 1000 * (len(r['tokens']) - 1) /
                r['profile_decode_tokens_per_sec'] for r in measured]
    if not all(math.isfinite(v) for v in requests):
        raise ValueError('nonfinite derived request time')
    yield 'request_ms', requests


def timing_spread(values):
    return max(values) / min(values)


def summarize(samples, steal, pairs=3):
    if set(samples) != {'llama', 'quantinfer'} or pairs not in (3, 5):
        raise ValueError('expected two runtimes and three or five pairs')
    result = {'steal_fraction': steal, 'stable': 0 <= steal <= MAX_STEAL}
    for key, rows in samples.items():
        if (len(rows) != pairs + 1 or len(rows[0]['tokens']) < 2
                or any(r['tokens'] != rows[0]['tokens'] for r in rows)
                or any(not math.isfinite(r[k]) or r[k] <= 0 for r in rows for k in METRICS)):
            raise ValueError(f'{key} has missing runs or nondeterministic greedy tokens')
        result[key] = {}
        for metric, values in measured_timings(rows):
            result[key][metric] = statistics.median(values)
            result['stable'] &= timing_spread(values) <= MAX_SPREAD
    a, b = (samples[k][0]['tokens'] for k in ('llama', 'quantinfer'))
    if len(a) != len(b):
        raise ValueError('output lengths differ')
    result['first_different_token'] = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    return result


def assess(summary, length, dtype):
    ratios = {k: summary['quantinfer'][k] / summary['llama'][k]
              for k in (*METRICS, 'request_ms')}
    failures = []
    if not summary['stable']:
        failures.append('unstable measurements')
    if summary['first_different_token'] is not None:
        failures.append('greedy token divergence')
    speed = 'profile_decode_tokens_per_sec'
    # Older K, Q8 and float runs qualify decode only. Surface the latency
    # gap for every format without reinterpreting those historical gates.
    latency_failures = [k for k in ('ttft_ms', 'prefill_ms', 'request_ms') if ratios[k] > 1.1]
    target = .95
    if dtype == 'q4_0':
        target = 1.1 if length >= 2048 else 1.
        failures.extend(latency_failures)
    if ratios[speed] < target:
        failures.append(speed)
    return dict(quantinfer_over_llama=ratios, failures=failures,
                minimum_decode_ratio=target, passed=not failures,
                maximum_latency_ratio=1.1, latency_over_limit=latency_failures)


def fixed_prompt(length):
    prompt = FIXTURE['SHORT'] if length == 26 else FIXTURE['LONG_PATTERN'] * (length // 8)
    if len(prompt) != length:
        raise ValueError('unexpected fixed prompt length')
    return prompt


def verify_records(report, directory):
    """Rebuild the samples from raw files, including warmups and separate traces."""
    if report['llama_revision'] != LLAMA:
        raise ValueError('unexpected llama.cpp revision')
    if report.get('avx2_only'):
        verify_avx2_reference(report['llama_cpu_features'])
    if report.get('require_avx512'):
        verify_avx512_reference(report['llama_cpu_features'])
    cpus = report['host']['affinity']
    if len(cpus) != 2 or len(set(cpus)) != 2:
        raise ValueError('expected two distinct benchmark CPUs')
    for case in report['cases']:
        prompt, threads, count = case['prompt'], case['threads'], case['count']
        key = f'{len(prompt)}-{threads}-{count}'
        if case['affinity'] != cpus[:threads]:
            raise ValueError(f'{key}: affinity mismatch')
        for name, samples in case['samples'].items():
            for i, expected in enumerate(samples):
                dest = directory / f'{name}-{key}-{i}'
                if read_sample(dest, report, prompt, threads, count, reference=name == 'llama') != expected:
                    raise ValueError(f'{dest}: raw sample disagrees with comparison')
        if report['trace']:
            ids, timings = read_sample(directory / f'trace-{key}', report, prompt, threads, count, trace=True)
            if (ids != case['samples']['quantinfer'][0]['tokens'] or json.dumps(timings, sort_keys=True)
                    != json.dumps(case.get('operator_timings'), sort_keys=True)):
                raise ValueError(f'{key}: trace does not match the workload or stored timings')
        elif 'operator_timings' in case:
            raise ValueError(f'{key}: unexpected trace timings')


def finalize(report, directory=None):
    cases = report['cases']
    # Replaying a partial upload must not qualify it for acceptance, even
    # when the gates for all cases present in the file are green.
    for key in ('accepted', 'all_targets_met', 'full_request_accepted'):
        report.pop(key, None)
    if not cases:
        raise ValueError('no measured cases')
    matrix = workloads(report['max_prompt'])
    if [(len(c['prompt']), c['threads'], c['count']) for c in cases] != matrix:
        raise ValueError('incomplete or unexpected workload matrix')
    for case, (length, threads, count) in zip(cases, matrix):
        if case['prompt'] != fixed_prompt(length):
            raise ValueError('unexpected prompt tokens')
        cpus = case.get('affinity')
        if not isinstance(cpus, list) or len(cpus) != threads:
            raise ValueError('incomplete affinity for timed CPU counters')
        steal = steal_fraction(case.get('cpu_before'), case.get('cpu_after'), cpus)
        summary = summarize(case['samples'], steal, report['measured_pairs'])
        if len(case['samples']['quantinfer'][0]['tokens']) != count:
            raise ValueError('unexpected output length')
        if summary != case['summary'] or assess(summary, length, report['dtype']) != case['gate']:
            raise ValueError('stored summary or gate disagrees with paired samples')
    if directory is not None:
        verify_records(report, directory)
    report['acceptance_scope'] = 'full_request' if report['dtype'] == 'q4_0' else 'decode'
    report['all_targets_met'] = all(c['gate']['passed'] for c in cases)
    report['accepted'] = (report['mode'] == 'accept' and report['measured_pairs'] == 5
                          and report['all_targets_met'])
    report['full_request_accepted'] = report['accepted'] and all(
        not c['gate']['latency_over_limit'] for c in cases)


def stability_details(case):
    """Identify failing pairs without changing the stored summary or gates."""
    steal = case['summary']['steal_fraction']
    if not 0 <= steal <= MAX_STEAL:
        yield f'CPU steal {steal:.4%} (limit {MAX_STEAL:.0%})'
    for runtime, rows in case['samples'].items():
        for metric, values in measured_timings(rows):
            spread = timing_spread(values)
            if spread > MAX_SPREAD:
                lo, hi = min(values), max(values)
                yield (f'{runtime} {metric} max/min {spread:.4f} '
                       f'(pair {values.index(hi) + 1} = {hi:.4f}, '
                       f'pair {values.index(lo) + 1} = {lo:.4f})')


def comparison_table(report):
    # Show latency even when the historical workflow gate covers decode only.
    scope = report['acceptance_scope']
    result = 'pass' if report['accepted'] else 'fail'
    full = 'pass' if report['full_request_accepted'] else 'fail'
    if report['mode'] != 'accept':
        result = full = 'diagnostic'
    lines = [f"### {report['dtype']} CPU comparison against llama.cpp",
             '', f'Workflow gate ({scope}) **{result}** · Full request **{full}**',
             '', 'Ratios use llama.cpp as the denominator. Latencies must be ≤ 1.10. '
                 'Decode throughput must reach the minimum shown in parentheses.',
             '', '| Input | Threads | Output | Prefill | TTFT | Decode (min) | Request | Unmet targets |',
             '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |']
    for case in report['cases']:
        gate = case['gate']
        ratios = gate['quantinfer_over_llama']
        issues = list(dict.fromkeys(gate['failures'] + gate['latency_over_limit']))
        lines.append(f"| {len(case['prompt'])} | {case['threads']} | {case['count']} "
                     f"| {ratios['prefill_ms']:.3f} | {ratios['ttft_ms']:.3f} "
                     f"| {ratios['profile_decode_tokens_per_sec']:.3f} ({gate['minimum_decode_ratio']:.2f}) "
                     f"| {ratios['request_ms']:.3f} | {', '.join(issues) or '—'} |")
    unstable = [case for case in report['cases'] if not case['summary']['stable']]
    if unstable:
        lines += ['', '### Measurement stability', '',
                  f'Max/min must be ≤ {MAX_SPREAD}. Pair numbers start at 1 after warmup.', '']
        for case in unstable:
            for detail in stability_details(case):
                lines.append(f"- Input {len(case['prompt'])}, threads {case['threads']}, "
                             f"output {case['count']} — {detail}")
    if report.get('trace'):
        lines += ['', '### QuantInfer operator time',
                  '', 'Shares of summed operator time in a separate trace. Decode includes the '
                      'final forward pass. These measurements do not affect the latency gate.',
                  '', '| Input | Threads | Output | Phase | Sum (ms) | Q/K/V + O | FFN projections '
                      '| GQA | SiLU × up | LM head | Other |',
                  '| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
        for case in report['cases']:
            for phase in ('prefill', 'decode'):
                times = {k: t['elapsed_ns'] for k, t in case['operator_timings'][phase].items()}
                total = sum(times.values())
                ffn = sum(times.get(k, 0) for k in ('gate_up_proj', 'gate_proj', 'up_proj', 'down_proj'))
                attn = sum(t for k, t in times.items() if k.endswith('_proj')) - ffn
                parts = [attn, ffn, times['gqa'], times['silu_mul'], times['lm_head']]
                shares = ' | '.join(f'{n/total:.1%}' for n in [*parts, total - sum(parts)])
                lines.append(f"| {len(case['prompt'])} | {case['threads']} | {case['count']} "
                             f"| {phase} | {total/1e6:.2f} | {shares} |")
    return '\n'.join(lines) + '\n'


def workloads(max_prompt):
    if max_prompt not in (2048, 4096, 8192):
        raise ValueError('unsupported maximum prompt')
    cases = [(26, 1, 8), (26, 2, 8), (256, 1, 8), (256, 2, 8),
             (2048, 2, 8), (2048, 2, 128)]
    return cases + [(n, 2, 8) for n in (4096, 8192) if n <= max_prompt]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('cli', 'llama', 'model', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--dtype', choices=('q4_0','q8_0','q4_k','q5_k','q6_k','f32','f16','bf16'), default='q4_0')
    parser.add_argument('--max-prompt', type=int, choices=(2048, 4096, 8192), default=2048)
    quality = parser.add_mutually_exclusive_group()
    quality.add_argument('--integer-quality', type=Path, help='paired GGML integer quality evidence (Q4_0 AVX2, K or Q8_0)')
    quality.add_argument('--fused-quality', type=Path, help='paired floating prefill quality evidence')
    parser.add_argument('--compact-prefill', choices=tuple(COMPACT_MODES))
    quality.add_argument('--vnni-quality', type=Path, help='paired calibrated Q4_0 quality evidence')
    parser.add_argument('--avx2-only', action='store_true',
                        help='require AVX2 dispatch and reference for strict Q4_0/K/F32 or a verified AVX2 quality pair')
    parser.add_argument('--require-avx512', action='store_true',
                        help='require AVX-512 on both sides of a strict Q4_0/K/F32 comparison')
    parser.add_argument('--require-amx', action='store_true',
                        help='require native AMX for every aligned Q4_0 prefill chunk')
    parser.add_argument('--accept', action='store_true', help='five measured pairs, enforce speed gates')
    parser.add_argument('--trace', action='store_true', help='extra untimed QuantInfer operator profile')
    args = parser.parse_args(argv)
    if (args.dtype in COMPACT_MODES.values() or args.compact_prefill) and (
            not args.fused_quality or COMPACT_MODES.get(args.compact_prefill) != args.dtype):
        parser.error('compact comparison requires matching --dtype, --compact-prefill and --fused-quality')
    if args.require_avx512 and (args.dtype not in STRICT_X86 or args.avx2_only or args.require_amx
                                or args.integer_quality or args.vnni_quality or args.fused_quality):
        parser.error('--require-avx512 requires strict Q4_0/K/F32 without activation or FMA options')
    if args.require_amx and (not args.vnni_quality or args.dtype != 'q4_0'):
        parser.error('--require-amx requires --dtype q4_0 and --vnni-quality')
    if args.avx2_only and (args.require_amx or args.vnni_quality or args.compact_prefill == 'bf16_dot'
                           or not (args.dtype in STRICT_X86 or args.integer_quality or args.fused_quality)):
        parser.error('--avx2-only requires strict Q4_0/K/F32 or an integer or FMA quality pair without AMX')
    return args


def main():
    args = parse_args()
    pairs = 5 if args.accept else 3
    args.output.mkdir(exist_ok=False)
    args.hash = digest(args.model)
    cpus = physical_cpus()[:2]
    if len(cpus) != 2:
        raise ValueError('two physical cores on one NUMA node required')
    report = dict(source_commit=os.environ.get('GITHUB_SHA'), dtype=args.dtype,
                  require_amx=args.require_amx, max_prompt=args.max_prompt, trace=args.trace,
                  mode='accept' if args.accept else 'diagnostic', measured_pairs=pairs,
                  host=host_report(cpus), gguf_sha256=args.hash, llama_revision=LLAMA,
                  binary_sha256={k: digest(getattr(args, k)) for k in ('cli', 'llama')}, cases=[])
    report['activation'] = dict(mode='strict')
    if args.vnni_quality or args.integer_quality or args.fused_quality:
        if args.fused_quality:
            report['activation'] = verified_fused(args.fused_quality, report['source_commit'], args.hash,
                                                  args.dtype, args.compact_prefill)
        else:
            verify = verified_vnni if args.vnni_quality else verified_integer
            report['activation'] = verify(args.vnni_quality or args.integer_quality,
                                          report['source_commit'], args.hash, args.dtype)
        report['activation']['quality_run'] = os.environ.get('QUALITY_RUN')
    if args.require_avx512:
        info = subprocess.check_output([args.llama, '--cpu-features'], text=True, timeout=30).strip()
        verify_avx512_reference(info)
        report.update(require_avx512=True, llama_cpu_features=info)
    if args.avx2_only:
        quality_dir = args.integer_quality or args.fused_quality
        if quality_dir:
            for name in ('control.json', 'task-quality.json'):
                require_avx2_backend(json.loads((quality_dir / name).read_text()))
        info = subprocess.check_output([args.llama, '--cpu-features'], text=True, timeout=30).strip()
        verify_avx2_reference(info)
        report.update(avx2_only=True, llama_cpu_features=info)
    args.activation_mode = report['activation']['mode']
    args.online_attention = report['activation'].get('online_attention', False)
    for n, threads, count in workloads(args.max_prompt):
        selected = cpus[:threads]
        os.sched_setaffinity(0, selected)
        prompt = fixed_prompt(n)
        samples = {'llama': [], 'quantinfer': []}
        before = cpu_counters(selected)
        for i in range(pairs + 1):
            for name in (samples if i % 2 == 0 else reversed(samples)):
                label = f'{name}-{n}-{threads}-{count}-{i}'
                print(label, flush=True)
                samples[name].append(measure(args, report, name, prompt, threads, count, label))
        after = cpu_counters(selected)
        summary = summarize(samples, steal_fraction(before, after, selected), pairs)
        gate = assess(summary, n, args.dtype)
        print(f'{n=} {threads=} {count=} {gate}', flush=True)
        report['cases'].append(dict(prompt=prompt, threads=threads, count=count,
                                    affinity=selected, cpu_before=before, cpu_after=after,
                                    samples=samples, summary=summary, gate=gate))
        if args.trace:
            _, report['cases'][-1]['operator_timings'] = measure(
                args, report, 'quantinfer', prompt, threads, count, f'trace-{n}-{threads}-{count}', trace=True)
        (args.output/'comparison.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    if digest(args.model) != args.hash:
        raise ValueError('GGUF modified during comparison')
    finalize(report, args.output)
    (args.output/'comparison.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    table = comparison_table(report)
    print(table)
    if summary_path := os.environ.get('GITHUB_STEP_SUMMARY'):
        with Path(summary_path).open('a', encoding='utf-8') as out:
            out.write(table)
    if args.accept and not report['accepted']:
        raise SystemExit('CPU comparison failed. See comparison.json for all samples and gates.')


if __name__ == '__main__':
    main()
