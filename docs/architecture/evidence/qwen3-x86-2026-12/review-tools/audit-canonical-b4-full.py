from pathlib import Path
import contextlib, hashlib, io, json, math, re, statistics, sys

repo = Path('/root/.codex/worktrees/x86-quantized-reduction-order/quantinfer')
root = Path('/tmp/quantinfer-qwen3-acceptance')
folder = root/'remote-canonical-b4-full'
head = 'b4d9ee3d16c3ebc42a03e0d898b5e6e3113d1921'
reference = '3cd5745116c3e5e6edf3ec20b943ddec201b4686'
sys.path[:0] = [str(repo/'tests/conformance'), str(repo/'benches')]
from qwen3_scope import verify
from regression import read_report, aggregate_reports, check_paired, METRICS

def read(path): return json.loads(path.read_text())
def digest(path): return hashlib.file_digest(path.open('rb'),'sha256').hexdigest()

manifest = read(repo/'model-zoo/manifests/qwen3-0.6b.json')
scope = verify(folder, 'full', head, manifest)
assert scope == read(folder/'qwen3-scope.json')
sequence = read(folder/'qwen3-sequence-quality.json')
for row in sequence['cases']:
    assert 0 <= row['max_logit_error'] <= .001
    assert len(row['kv']) == 28
    assert all(len(x) == 3 and x[0] > 0 and all(re.fullmatch('[0-9a-f]{64}',s) for s in x[1:]) for x in row['kv'])
cpu = []
for variant in ('f32','q8_0','q4_0'):
    report = read(folder/f'qwen3-{variant}-cpu-execution.json')
    assert report['output_rows'] is False
    for row in report['workloads']:
        assert 0 <= row['max_logit_error'] <= .001 and 0 <= row['max_kv_error'] <= .001
        assert row['effective_threads'] == row['requested_threads']
    cpu.append({'variant':variant,'rows':len(report['workloads']),'max_logit_error':max(x['max_logit_error'] for x in report['workloads']),'max_kv_error':max(x['max_kv_error'] for x in report['workloads'])})
native = read(folder/'qwen3-native-qif-quality.json')
assert all(row['generated'] and row['prefill_chunk_size'] == 7 for row in native['records'])
for variant in ('f32','q8_0','q4_0','q4_k','q5_k','q6_k'):
    generations=[row['generated'] for row in native['records'] if row['variant'] == variant]
    assert len(generations) == 6 and all(x == generations[0] for x in generations)
packed = read(folder/'qwen3-packed-q4-quality.json')
assert packed['projections'] == 196 and packed['logits_bit_exact'] and packed['kv_bit_exact']
assert packed['logical_projection_bytes'] - packed['packed_projection_bytes'] == packed['saved_projection_bytes'] == 220200960
http = read(folder/'qwen3-http-chat-quality.json')
assert http['concurrent_streaming'] and http['raw_token_parity'] and http['invalid_inputs_rejected'] == 3 and all(http['lifecycle'].values())
log = (folder/'qwen3-conformance.log').read_text()
assert 'test matches_qwen3_transformers_reference_and_quantized_quality_gates ... ok' in log
assert '1 passed; 0 failed; 0 ignored' in log

paired = []
for variant in ('f32','q8_0','q4_0'):
    samples = {kind:[read_report(folder/f'qwen3-{variant}-paired-samples/{kind}-{i}.txt') for i in range(1,4)] for kind in ('current','reference')}
    medians = {kind:aggregate_reports(rows) for kind,rows in samples.items()}
    assert medians['current']['benchmark_code_commit'] == head
    for kind, report in medians.items():
        saved = read_report(folder/f'qwen3-{variant}-paired-{kind}.txt')
        for key,value in report.items():
            if key in METRICS:
                assert math.isclose(float(value),float(saved[key]),rel_tol=1e-14,abs_tol=1e-18)
            else: assert saved[key] == value, (variant,kind,key)
    with contextlib.redirect_stdout(io.StringIO()): check_paired(medians['current'], medians['reference'], reference)
    paired.append({'variant':variant,'cpu':medians['current']['cpu_model'],'ratios':{key:float(medians['current'][key])/float(medians['reference'][key]) for key in ('prefill_ms','ttft_ms','profile_decode_ms','profile_decode_tokens_per_sec','peak_rss_kib')}})

m = read(folder/'qwen3-memory-audit.json')
assert m['source_commit'] == head and m['passed'] and not m['failures'] and len(m['records']) == 8
assert m['protocol'] == read(repo/'tests/fixtures/qwen3-memory/protocol.json')
for key,path in [('protocol_sha256',repo/'tests/fixtures/qwen3-memory/protocol.json'),('reference_sha256',folder/'qwen3-sequence-reference.json'),('test_source_sha256',repo/'crates/quantinfer/tests/qwen3_memory_audit.rs'),('allocator_source_sha256',repo/'crates/quantinfer/tests/support/heap.rs')]: assert m[key] == digest(path)
for i,row in enumerate(m['records']):
    assert row['workload'] == m['protocol']['cases'][i//2] and row['repetition'] == i%2
    assert row['peak_requested_bytes'] < row['non_weight_plan_bytes']
    assert row['non_weight_plan_bytes'] == sum(v for k,v in row['plan'].items() if k not in ('weight_bytes','maximum_context_length'))
    assert row['retained_requested_bytes'] == row['kv_allocated_bytes']+row['workspace_allocated_bytes']
    assert 0 <= row['maximum_independent_logit_error'] <= .001

s = read(folder/'qwen3-service-quality.json')
assert s['source_commit'] == head and s['source_revision'] == manifest['source_revision'] and s['passed']
for key,path in [('driver_sha256',repo/'tests/conformance/qwen3_service_soak.py'),('http_helper_sha256',repo/'tests/conformance/http_smoke.py'),('reference_sha256',folder/'qwen3-sequence-reference.json')]: assert s[key] == digest(path)
soak=s['soak']; rows=soak['samples']
assert soak['seconds'] >= s['duration_target_seconds'] == 300
assert soak['rounds'] == len(rows) >= s['minimum_rounds'] == 10
assert soak['requests'] == len(rows)*4 and soak['disconnects'] == len(rows) and soak['concurrency'] == 4
for i,row in enumerate(rows,1):
    assert row['round'] == i
    assert row['metrics']['quantinfer_requests_total'] == row['metrics']['quantinfer_requests_finished_total'] == i*4
    assert row['metrics']['quantinfer_requests_rejected_total'] == 0
warm=statistics.median(row['memory']['VmRSS'] for row in rows[:5]); final=statistics.median(row['memory']['VmRSS'] for row in rows[-5:])
assert soak['warm_rss_kib'] == warm and soak['final_rss_kib'] == final and soak['maximum_final_rss_kib'] == warm*1.10+32768 and final <= warm*1.10+32768
assert soak['all_reservations_drained'] and soak['rss_gate_passed']
reload=s['reload']
assert reload['first_at'] < reload['failed_reload_at'] < reload['successful_reload_at'] < reload['stream_finished_at']
assert reload['tokens'] == s['reload_tokens'] == 512 and reload['metrics_during_reload']['quantinfer_requests_finished_total'] == 0
assert all(reload[key] for key in ('old_stream_bit_exact','new_alias_works','removed_alias_rejected','failed_reload_preserved_registry'))

out={'head':head,'actual_checkout':head,'tree':'d7e03eb66306342d9725d06ea7cecf52391668c9','run':50528434919,'passed':True,'scope':scope,'cpu_numerical':cpu,'old_paired_processes_verified':18,'old_paired':paired,'memory_records_verified':8,'service_seconds':soak['seconds'],'service_requests':soak['requests'],'service_disconnects':soak['disconnects'],'active512_reload_verified':True,'api_artifact':{'id':17330215252,'sha256':'05c825e4ca4cd72df31e93e39615f710ba98e1a6b05a2665a755896aacdada42'},'cpu_matrix_output_rows':False,'note':'Direct b4 runtime/full conformance, separate from still-pending b4 AWQ and subsequent d899 AWQ production change. Actual CPU dispatch long inputs are256; independent sequence long input is2048.'}
(root/'canonical-b4-full-conformance-review.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
print('PASS full36/2K, CPU rows:',sum(x['rows'] for x in cpu),'paired raw18, memory8, sustained service',soak['seconds'])
print('paired decode ratios:',[(x['variant'],x['ratios']['profile_decode_ms']) for x in paired])
