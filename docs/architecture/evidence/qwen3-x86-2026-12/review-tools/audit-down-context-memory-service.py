from pathlib import Path
import hashlib, json, math, re, statistics, sys

repo = Path('/root/.codex/worktrees/awq-down-scale-context/quantinfer')
root = Path('/tmp/quantinfer-qwen3-acceptance/remote-down-context')
commit = 'eb0c5b9233c53072d4fea89cf3c0f1d09dc7e2fe'
def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.file_digest(p.open('rb'), 'sha256').hexdigest()
def bound(r, key, p): assert r[key] == sha(p), (key, p)
revision = read(repo / 'model-zoo/manifests/qwen3-0.6b.json')['source_revision']

folder = root / 'qwen3-memory-plan-audit'
m = read(folder / 'memory-quality.json')
assert m['source_commit'] == commit and m['passed'] and not m['failures']
assert m['source_revision'] == revision
protocol = read(repo / 'tests/fixtures/qwen3-memory/protocol.json')
assert m['protocol'] == protocol and protocol['metadata_allowance_bytes'] == 65536
for key, p in [('protocol_sha256', repo/'tests/fixtures/qwen3-memory/protocol.json'), ('reference_sha256', folder/'sequence-reference.json'), ('test_source_sha256',repo/'crates/quantinfer/tests/qwen3_memory_audit.rs'), ('allocator_source_sha256', repo/'crates/quantinfer/tests/support/heap.rs')]: bound(m,key,p)
assert len(m['records']) == 8
for i,row in enumerate(m['records']):
    assert row['workload'] == protocol['cases'][i//2] and row['repetition'] == i%2
    assert row['peak_requested_bytes'] < row['non_weight_plan_bytes']
    assert row['retained_requested_bytes'] == row['kv_allocated_bytes']+row['workspace_allocated_bytes']
    assert 0 <= row['maximum_independent_logit_error'] <= .001
    plan = row['plan']
    assert row['non_weight_plan_bytes'] == sum(v for k,v in plan.items() if k not in ('weight_bytes','maximum_context_length'))
    reference_case = next(c for c in read(folder/'sequence-reference.json')['cases'] if c['name'] == row['workload']['name'])
    assert row['context_tokens'] == row['workload']['prompt_tokens']+len(reference_case['steps'])-1

folder = root / 'qwen3-service-acceptance'
s = read(folder / 'service-quality.json')
assert s['source_commit'] == commit and s['passed'] and s['source_revision'] == revision
for key,p in [('driver_sha256', repo/'tests/conformance/qwen3_service_soak.py'), ('http_helper_sha256', repo/'tests/conformance/http_smoke.py'), ('reference_sha256', folder/'sequence-reference.json')]: bound(s,key,p)
soak=s['soak']; rows=soak['samples']
assert soak['seconds'] >= s['duration_target_seconds'] == 300
assert soak['rounds'] == len(rows) >= s['minimum_rounds'] == 10
assert soak['requests'] == len(rows)*4 and soak['disconnects'] == len(rows) and soak['concurrency'] == 4
for i,row in enumerate(rows,1):
    assert row['round'] == i
    metrics=row['metrics']
    assert metrics['quantinfer_requests_total'] == metrics['quantinfer_requests_finished_total'] == i*4
    assert metrics['quantinfer_requests_rejected_total'] == 0
warm=statistics.median(row['memory']['VmRSS'] for row in rows[:5]); final=statistics.median(row['memory']['VmRSS'] for row in rows[-5:]); limit=warm*1.10+32768
assert soak['warm_rss_kib'] == warm and soak['final_rss_kib'] == final and soak['maximum_final_rss_kib'] == limit and final <= limit
assert soak['all_reservations_drained'] and soak['rss_gate_passed']
reload=s['reload']
assert reload['first_at'] < reload['failed_reload_at'] < reload['successful_reload_at'] < reload['stream_finished_at']
assert reload['tokens'] == s['reload_tokens'] == 512 and reload['metrics_during_reload']['quantinfer_requests_finished_total'] == 0
for k in ['old_stream_bit_exact','new_alias_works','removed_alias_rejected','failed_reload_preserved_registry']: assert reload[k]


out={'source_head':'d899f01cf244e2ac0c6283533c2452bafd0f4c88','actual_checkout':commit,'tree':'91ef6d5191036aead8b5d46dfc6fd71f092771d4','memory':{'run':50538804087,'records':8,'all_peak_below_unpadded_plan':True,'retained_payload_exact':True},'service':{'run':50538804116,'seconds':soak['seconds'],'rounds':len(rows),'requests':soak['requests'],'disconnects':soak['disconnects'],'warm_rss_kib':warm,'final_rss_kib':final,'stream_reload_order_verified':True},'passed':True}
(root.parent/'down-context-memory-service-review.json').write_text(json.dumps(out,indent=2)+'\n')
print('verified',out)
