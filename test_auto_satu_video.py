"""Small tests that do not need real MediaPipe or the user's private CCTV."""
import csv
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

import auto_satu_video as app
from dataset_utils import read_data


def _landmarks():
    # Synthetic non-B: all 21 points in a rough clenched hand shape.
    points = []
    for i in range(21):
        x = .25 + .01 * (i % 5)
        y = .25 + .01 * (i // 5)
        points.append(SimpleNamespace(x=x,y=y,z=0.0))
    return points


def _test_video(path, frames=12):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 10, (96,96))
    assert writer.isOpened()
    for _ in range(frames):
        writer.write(np.zeros((96,96,3),dtype=np.uint8))
    writer.release()


def test_one_class_is_fallback_and_output_written(tmp_path,monkeypatch):
    video = tmp_path/'sample.mp4'
    _test_video(video)
    monkeypatch.chdir(tmp_path)
    # Create the pre-existing 100 positive examples in compatible V2 shape.
    feat = [0.0]*63
    feat[9*3] = 0.0
    feat[9*3+1] = -1.0
    feat[5*3] = -.5
    feat[17*3] = .5
    app.write_csv(tmp_path/'hand_sign_dataset_v2.csv',
                  [('B',feat,'seed_01',i,'manual') for i in range(100)])

    class FakeScanner:
        def __init__(self,**kwargs): pass
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def scan_frame(self,frame): return []
    monkeypatch.setattr(app,'HandScanner',FakeScanner)

    def fake_processing(video, *, annotated_path=None, mode, **kwargs):
        _test_video(annotated_path, frames=4)
        return {'alert_count':0, 'mode':mode, 'alerts':[]}
    monkeypatch.setattr(app,'process_video',fake_processing)
    args = SimpleNamespace(video=str(video), output='hasil_testing.mp4',
                           expected_alerts=1, scan='global', rotations='0',
                           upscale=1.5, train_max_frames=3,
                           max_per_class=250, min_per_class=30, threshold=.8)
    report = app.run(args)
    assert (tmp_path/'hasil_testing.mp4').is_file()
    assert (tmp_path/'hasil_testing.json').is_file()
    assert report['training_mode'] == 'heuristic_fallback_NO_NEW_ML'
    assert report['test_status'] == 'FAIL'
    assert report['dataset_count']['B'] == 100
    assert report['dataset_count'].get('NOT_B',0) == 0
    rows, skipped = read_data(tmp_path/'hand_sign_dataset_auto_video.csv')
    assert len(rows) == 100 and skipped == 0


def test_pseudolabel_skips_ambiguous(tmp_path,monkeypatch):
    video = tmp_path/'sample.mp4'
    _test_video(video)
    pts = _landmarks()
    class Cand:
        landmarks = pts
    class FakeScanner:
        def __init__(self,**kwargs): pass
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def scan_frame(self,frame): return [Cand()]
    monkeypatch.setattr(app,'HandScanner',FakeScanner)
    # The feature function may reject tiny candidates: test skips instead of inserting data.
    records, counts = app.mine_pseudo_labels(video, scan='global',rotations=(0,),upscale=1.0,
                                              train_max_frames=4,max_per_class=250)
    assert all(label in ('B','NOT_B') for label,*_ in records)
    assert len(records) <= 4


def test_train_random_forest_bundle(tmp_path):
    from train_model import train
    import joblib
    rng = np.random.default_rng(11)
    # Test labels are synthetic, not an estimate of real hand-sign performance.
    recs=[]
    for i in range(55):
        x = rng.normal(0,.05,63)
        x[9*3] = 0
        x[9*3+1] = -1
        x[5*3] = -.5
        x[17*3] = .5
        recs.append(('B', x.tolist(), f'b_{i//5}', i*.5, 'synthetic'))
    for i in range(55):
        x = rng.normal(0,.05,63)
        x[9*3] = 0
        x[9*3+1] = -1
        x[5*3] = -.5
        x[17*3] = .5
        x[12*3+1] = -.1
        recs.append(('NOT_B',x.tolist(), f'n_{i//5}', i*.5, 'synthetic'))
    dataset = tmp_path/'training.csv'
    app.write_csv(dataset,recs)
    out=tmp_path/'model.joblib'
    metrics=train(dataset,out,threshold=.8,min_per_class=30,report_path=tmp_path/'training_report.json')
    assert out.is_file()
    assert metrics['counts']['B']==55 and metrics['counts']['NOT_B']==55
    assert joblib.load(out)['feature_version'] == 'cctv_canonical_v1'


def test_actual_video_writer_with_fake_no_hand_scanner(tmp_path,monkeypatch):
    """Exercise real V2 video processing/writer without needing MediaPipe download."""
    import video_detection
    video = tmp_path/'sample.mp4'
    _test_video(video, frames=22)
    class FakeScanner:
        def __init__(self,**kwargs):
            self.last_stats={'raw_candidates':0,'rejected_quality':0,'accepted_candidates':0}
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def scan_frame(self,frame,roi=None): return []
    monkeypatch.setattr(video_detection,'HandScanner',FakeScanner)
    annotated = tmp_path/'hasil_testing.mp4'
    result = video_detection.process_video(video,mode='heuristic',
                                           annotated_path=annotated,
                                           scan='global',rotations=(0,),progress_every=0)
    assert result['processed_frames'] == 22
    assert result['alert_count'] == 0
    c = cv2.VideoCapture(str(annotated))
    assert c.isOpened()
    assert int(c.get(cv2.CAP_PROP_FRAME_COUNT)) == 22
    c.release()
