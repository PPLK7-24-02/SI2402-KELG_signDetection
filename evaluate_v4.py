"""Independent, annotation-driven V4 event evaluation. Does NOT import or edit cctv_v4.py."""
from __future__ import annotations
import argparse
import json
from pathlib import Path


def read_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def validate_annotations(data):
    if not isinstance(data, dict) or not isinstance(data.get('intervals'), list):
        raise ValueError('Annotation JSON must contain intervals: [...]')
    coverage = data.get('coverage', {})
    if not isinstance(coverage, dict) or not isinstance(coverage.get('full_video_reviewed'), bool):
        raise ValueError('coverage.full_video_reviewed must be true or false')
    intervals = []
    seen = set()
    for i, raw in enumerate(data['intervals']):
        if not isinstance(raw,dict): raise ValueError(f'interval[{i}] must be an object')
        name = str(raw.get('id', f'GT-{i+1}'))
        if name in seen: raise ValueError(f'Duplicate interval ID: {name}')
        seen.add(name)
        if raw.get('gesture', 'B') != 'B': raise ValueError(f'{name}: gesture must be B')
        start, end = float(raw['start']), float(raw['end'])
        if not (0 <= start < end): raise ValueError(f'{name}: require 0 <= start < end')
        for key in ('person_id', 'hand'):
            if key == 'hand' and raw.get(key) is not None and raw[key] not in ('L','R'):
                raise ValueError(f'{name}: hand must be L, R, or absent')
        intervals.append({**raw,'id':name,'start':start,'end':end})
    return intervals, coverage['full_video_reviewed']


def validate_events(data):
    if not isinstance(data, dict) or not isinstance(data.get('events'), list):
        raise ValueError('Detection JSON must contain events: [...]')
    events=[]
    for i, event in enumerate(data['events']):
        if not isinstance(event, dict): raise ValueError(f'events[{i}] invalid')
        timestamp=float(event['time_seconds'])
        if timestamp < 0: raise ValueError(f'events[{i}] invalid time')
        if event.get('hand') is not None and event['hand'] not in ('L','R'):
            raise ValueError(f'events[{i}] invalid hand')
        events.append({**event, 'time_seconds':timestamp, 'event_index':i})
    return events


def matchable(gt, event, tolerance, identity_mode):
    t=event['time_seconds']
    if not gt['start'] - tolerance <= t <= gt['end'] + tolerance:return False
    if identity_mode == 'strict':
        for field in ('person_id','hand'):
            if gt.get(field) is not None and event.get(field) != gt[field]: return False
    return True


def maximum_matching(intervals, events, tolerance, identity_mode):
    """One-to-one maximum-cardinality matching; stable, with smallest time error preferred."""
    adjacency=[]
    for gt in intervals:
        mid=(gt['start']+gt['end'])/2
        candidates=[j for j,evt in enumerate(events) if matchable(gt,evt,tolerance,identity_mode)]
        candidates.sort(key=lambda j: (abs(events[j]['time_seconds']-mid),j))
        adjacency.append(candidates)
    # Event-to-GT assignment via augmenting paths prevents a single detection counting twice.
    event_to_gt={}
    def augment(g,visited):
        for e in adjacency[g]:
            if e in visited:continue
            visited.add(e)
            if e not in event_to_gt or augment(event_to_gt[e],visited):
                event_to_gt[e]=g
                return True
        return False
    for g in range(len(intervals)):
        augment(g,set())
    return sorted(((g,e) for e,g in event_to_gt.items()),key=lambda p:p[0])


def evaluate(annotations, detections, tolerance=0.25, identity_mode='strict'):
    if tolerance < 0: raise ValueError('tolerance must be >= 0')
    if identity_mode not in ('strict','ignore'):raise ValueError('identity_mode must be strict or ignore')
    intervals, fully_reviewed = validate_annotations(annotations)
    events = validate_events(detections)
    matches = maximum_matching(intervals,events,tolerance,identity_mode)
    used_gt={g for g,_ in matches}; used_events={e for _,e in matches}
    tp=len(matches); fn=len(intervals)-tp
    remaining=[i for i in range(len(events)) if i not in used_events]
    fp=len(remaining) if fully_reviewed else None
    precision=tp/(tp+fp) if fully_reviewed and tp+fp else None
    recall=tp/(tp+fn) if tp+fn else None
    f1=2*precision*recall/(precision+recall) if precision is not None and recall is not None and precision+recall else None
    paired=[]
    for g,e in matches:
        gt=intervals[g]; ev=events[e]
        paired.append({'annotation_id':gt['id'],'event_index':ev['event_index'],
                       'event_time':ev['time_seconds'], 'annotated_window':[gt['start'],gt['end']],
                       'person_id':ev.get('person_id'),'hand':ev.get('hand'),
                       'score':ev.get('score')})
    report={
        'status':'PASS' if fully_reviewed and fn==0 and fp==0 else ('FAIL' if fully_reviewed else 'NEEDS_FULL_VIDEO_REVIEW'),
        'annotated_windows_all_matched':fn==0,
        'scope':'full_video' if fully_reviewed else 'partial_annotations',
        'metrics':{'tp':tp,'fp':fp,'fn':fn,'precision':precision,'recall_on_annotated_intervals':recall,'f1':f1,
                   'unreviewed_event_count':0 if fully_reviewed else len(remaining)},
        'matched':paired,
        'missed_annotations':[intervals[i] for i in range(len(intervals)) if i not in used_gt],
        'unmatched_events':[events[i] for i in remaining],
        'settings':{'tolerance_seconds':tolerance,'identity_mode':identity_mode,'full_video_reviewed':fully_reviewed},
        'notice':('Complete video reviewed: unmatched detections count as false positives.' if fully_reviewed
                  else 'Partial annotations: unmatched detections are UNREVIEWED, NOT established false positives. '
                       'Precision and PASS/FAIL require a complete annotation review.'),
    }
    return report


def main():
    parser=argparse.ArgumentParser(description='V4 automated acceptance test from interval ground truth and event JSON')
    parser.add_argument('--annotations',default='annotations_v4.json')
    parser.add_argument('--detections',default='hasil_testing.json')
    parser.add_argument('--report',default='evaluation_v4.json')
    parser.add_argument('--tolerance',type=float,default=0.25)
    parser.add_argument('--identity-mode',choices=['strict','ignore'],default='strict')
    args=parser.parse_args()
    result=evaluate(read_json(args.annotations),read_json(args.detections),args.tolerance,args.identity_mode)
    Path(args.report).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    m=result['metrics']
    print(f"[EVALUASI] {result['status']} | TP={m['tp']} FP={m['fp']} FN={m['fn']} | precision={m['precision']} recall={m['recall_on_annotated_intervals']}")
    print(f"[LAPORAN] {args.report}")
    print(f"[CATATAN] {result['notice']}")
    # Nonzero only when a fully reviewed test fails; incomplete coverage is not a testing failure.
    return 1 if result['status']=='FAIL' else 0


if __name__=='__main__':
    raise SystemExit(main())
