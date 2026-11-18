import json
from pathlib import Path
import pytest
from evaluate_v4 import evaluate, maximum_matching


def gt(windows, full=True):
    return {'coverage':{'full_video_reviewed':full},'intervals':[{'id':f'B-{i}', 'start':a,'end':b,'gesture':'B',**kw} for i,(a,b,kw) in enumerate(windows)]}

def det(events):
    return {'events':[{'time_seconds':t,**kw} for t,kw in events]}

def test_three_confirmed_from_user_example():
    base=Path(__file__).parent
    a=json.loads((base/'annotations_v4.json').read_text(encoding='utf-8'))
    d=json.loads((base/'contoh_hasil_testing_v4.json').read_text(encoding='utf-8'))
    r=evaluate(a,d)
    assert r['metrics']['tp']==3 and r['metrics']['fn']==0
    assert r['status']=='NEEDS_FULL_VIDEO_REVIEW'
    assert r['metrics']['precision'] is None

def test_full_review_pass():
    r=evaluate(gt([(1,2,{}),(3,4,{})]),det([(1.5,{}),(3.5,{})]))
    assert r['status']=='PASS' and r['metrics']['precision']==1 and r['metrics']['recall_on_annotated_intervals']==1

def test_extra_event_is_false_positive_if_full_review():
    r=evaluate(gt([(1,2,{})]),det([(1.5,{}),(7,{})]))
    assert r['status']=='FAIL' and r['metrics']['fp']==1 and r['metrics']['tp']==1

def test_false_negative():
    r=evaluate(gt([(1,2,{}),(4,5,{})]),det([(1.5,{})]))
    assert r['status']=='FAIL' and r['metrics']['fn']==1 and r['metrics']['recall_on_annotated_intervals']==.5

def test_one_to_one_duplicate_events():
    r=evaluate(gt([(1,2,{})]),det([(1.4,{}),(1.5,{})]))
    assert r['metrics']['tp']==1 and r['metrics']['fp']==1

def test_augmenting_path_avoids_greedy_matching_error():
    r=evaluate(gt([(1,2,{}),(2,3,{})]),det([(1.8,{}),(1.3,{})]))
    assert r['metrics']['tp']==2

def test_identity_strict_rejects_wrong_person():
    r=evaluate(gt([(1,2,{'person_id':4,'hand':'L'})]),det([(1.5,{'person_id':7,'hand':'L'})]))
    assert r['metrics']['tp']==0 and r['metrics']['fp']==1 and r['metrics']['fn']==1

def test_identity_ignore_override():
    r=evaluate(gt([(1,2,{'person_id':4,'hand':'L'})]),det([(1.5,{'person_id':7,'hand':'L'})]),identity_mode='ignore')
    assert r['metrics']['tp']==1

def test_tolerance_border():
    r=evaluate(gt([(1,2,{})]),det([(2.2,{})]),tolerance=.25)
    assert r['metrics']['tp']==1

def test_partial_doesnt_claim_unreviewed_as_fp():
    r=evaluate(gt([(1,2,{})],full=False),det([(1.5,{}),(7,{})]))
    assert r['metrics']['fp'] is None and r['metrics']['unreviewed_event_count']==1

def test_invalid_intervals():
    with pytest.raises(ValueError):evaluate(gt([(2,1,{})]),det([]))

def test_bad_hand():
    with pytest.raises(ValueError):evaluate(gt([(1,2,{'hand':'X'})]),det([]))
