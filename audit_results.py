"""Check the two archived training streams, weights and paired validation counts."""
import argparse
from collections import Counter
import json
from statistics import mean

from evaluate import ROOT, VALIDATION_SHA, read_csv, check_submission
from train import SHA, digest, mine
from verify import PARENT, WEIGHTS, check_weights


def audit(data=None):
    check_submission()
    check_weights()
    assert digest(ROOT/'parent/adapter/adapter_model.safetensors') == PARENT
    results = ROOT/'results'
    get = lambda file: json.loads((results/file).read_text())
    assert get('short14_config.json')['parent_sha'] == PARENT
    assert get('short14_stats.json')['weight_sha256'] == WEIGHTS
    all_groups = read_csv(results/'groups.csv')
    blocks = read_csv(results/'training.csv')
    for key, order, size, length in [('parent','full_42',60,1800), ('short14','short14_42',10,70)]:
        rows = [r for r in all_groups if r['run'] == key]
        assert len(rows) == len(set(r['id'] for r in rows)) == length
        assert [r['id'] for r in rows] == json.loads((ROOT/'orders'/f'{order}.json').read_text())
        for i, r in enumerate(rows):
            k, invalid = int(r['correct']), int(r['invalid'])
            assert 0 <= k <= 8 and 0 <= invalid <= 8-k
            assert int(r['step']) == 1 + i//2
            assert abs((k + .1*(8-k-invalid))/8 - float(r['reward'])) < 1e-7
            assert int(r['active']) == (max(k, invalid, 8-k-invalid) < 8)
            w = .18 if key == 'parent' else [0,.35,.25,.25,.25,.25,.1,.1,0][k]
            assert float(r['prefix_weight']) == w
        for i, block in enumerate([b for b in blocks if b['run']==key]):
            chunk = rows[i*size:(i+1)*size]
            assert int(block['step']) == (i+1)*size//2
            assert abs(mean(float(r['reward']) for r in chunk)-float(block['reward'])) < 1e-7
            assert int(block['active']) == sum(int(r['active']) for r in chunk)
        assert sum(int(b['groups']) for b in blocks if b['run']==key) == length
        avg = mean(float(r['reward']) for r in rows)
        assert round(avg,5) == get(key+'_stats.json')['reward']
        print(f"{key}: mean reward {avg:.5f}, {sum(int(r['active']) for r in rows)}/{length} active")
    pairs = read_csv(results/'validation_predictions.csv')
    assert len(pairs) == len(set(r['id'] for r in pairs)) == 300
    assert sum(r['parent'] != r['short14'] for r in pairs) == 3
    if data is None:
        return
    assert digest(data/'train.csv') == SHA and digest(data/'validation.csv') == VALIDATION_SHA
    by_id = {r['id']:r for r in read_csv(data/'train.csv')}
    rates = {r['id']:int(r['correct'])/8 for r in all_groups if r['run']=='parent'}
    order = [r['id'] for r in mine(by_id, rates, 70, 42)]
    assert order == [r['id'] for r in all_groups if r['run']=='short14']
    print("Regenerated all 70 mined IDs in order from the parent training groups.")
    gold = read_csv(data/'validation.csv')
    assert [r['id'] for r in gold] == [r['id'] for r in pairs]
    for key, expected in [('parent',(100,100,97)), ('short14',(99,100,96)),
                          ('parent_replay',(99,100,97)), ('short14_replay',(100,100,95))]:
        counts = Counter(t['difficulty'] for r,t in zip(pairs,gold) if int(r[key])==int(t['answer']))
        assert tuple(counts[k] for k in ('easy','medium','hard')) == expected
        print(f"{key} {sum(counts.values())}/300 ({sum(counts.values())/300:.2%})",dict(counts))
    for key, expected in [('parent',297), ('short14',298)]:
        matches = sum(r[key] == r[key+'_replay'] for r in pairs)
        assert matches == expected
        print(f"{key} matched the original integer on {matches}/300 replayed items.")
    gains = sum(int(r['short14'])==int(t['answer']) and r['parent']!=r['short14'] for r,t in zip(pairs,gold))
    assert gains == 0
    print("Paired change: two regressions, one changed wrong answer, zero recoveries.")


if __name__ == '__main__':
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, help='Directory with original train.csv and validation.csv')
    audit(parser.parse_args().data)
