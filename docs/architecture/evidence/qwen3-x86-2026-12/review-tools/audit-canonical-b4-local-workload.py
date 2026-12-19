from pathlib import Path
import json, subprocess, sys

repo = Path('/root/.codex/worktrees/x86-quantized-reduction-order/quantinfer')
root = Path('/tmp/quantinfer-qwen3-acceptance')
directory = root/'canonical-b4-complete-local-workload'
sys.path.insert(0, str(repo/'benches'))
from workload_matrix import check_case, FIXTURE, LIMITS
from workload import digest

report = json.loads((directory/'summary.json').read_text())
assert report['status'] == 'passed', 'the complete workload must finish successfully first'
assert report['partial_labels'] is None and report['long_context'] is True
head = 'b4d9ee3d16c3ebc42a03e0d898b5e6e3113d1921'
reference = '3c591e6704056afc9a070ac5d2977138a04b1419'
assert report['code_commits'] == {'current': head, 'reference': reference}
assert report['limits'] == LIMITS
assert report['host_before']['architecture'] == 'x86_64' and report['host_before']['affinity'] == [4,6,8,10]
assert report['driver_sha256'] == digest(repo/'benches/qwen3-workload.py')
assert report['sampler_sha256'] == digest(repo/'benches/workload.py')
manifest = json.loads((repo/'model-zoo/manifests/qwen3-0.6b.json').read_text())
assert report['source_manifest_sha256'] == digest(repo/'model-zoo/manifests/qwen3-0.6b.json')
assert report['source_revision'] == manifest['source_revision'] and report['source_files'] == [*manifest['artifacts'],manifest['weights']]
producer = json.loads((root/'canonical-b4-complete-local-workload-producer.json').read_text())
assert producer['source'] == head and producer['reference'] == reference
for n,item in producer['binaries'].items(): assert digest(item['path']) == item['sha256'], n
assert report['converter_sha256'] == producer['binaries']['quantinfer-convert']['sha256']
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip() == head
assert not subprocess.check_output(['git','status','--porcelain'],cwd=repo,text=True).strip()
expected = FIXTURE['configurations'](4,True)
assert len(report['artifacts']) == len(expected) == 15
old = {e['label']:e['files'] for e in json.loads((root/'final-integration-2aea-workload/summary.json').read_text())['artifacts']}
reference_binary = Path('/tmp/quantinfer-qwen3-workload-reference-target/release/quantinfer-cli')
reference_sha = digest(reference_binary)
results = []
for entry,config in zip(report['artifacts'],expected,strict=True):
    label = '-'.join(config[k] for k in ('dtype','profile','codec'))
    assert entry['label'] == label and entry['configuration'] == json.loads(json.dumps(config))
    assert entry['files'] == old[label]
    assert len(entry['cases']) == len(config['workloads'])
    for case,(length,threads) in zip(entry['cases'],config['workloads'],strict=True):
        tokens = FIXTURE['SHORT'] if length == 26 else FIXTURE['LONG_PATTERN']*(length//8)
        exp = {'name':f'{label}-{length}-t{threads}','tokens':tokens,'threads':threads}
        assert case['cli_sha256'] == {'current':producer['binaries']['quantinfer-cli']['sha256'],'reference':reference_sha}
        result = check_case(directory,entry,case,exp)
        results.append(result)
assert len(results) == 19
out = {'passed':True,'source_head':head,'reference_head':reference,'artifacts':15,'workloads':19,'raw_processes_verified':152,'all15_artifact_inventories_match_completed_2aea_stage':True,'source_and_binaries_unchanged':True,'affinity':[4,6,8,10],'host':report['host_before'],'limits':LIMITS,'summary_sha256':digest(directory/'summary.json'),'results':results,'note':'Independent current-source fixed-core acceptance. It does not erase remote run50528103176 reference-stability failure or prove universal CPU performance.'}
(root/'canonical-b4-complete-local-workload-review.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
print('PASS: all15 artifacts /19 workloads /152 original processes; source and binaries unchanged')
