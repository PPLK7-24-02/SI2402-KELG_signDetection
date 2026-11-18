import argparse
import pytest
from safe_space_v4_dual import classify_source, check_complete, make_video_command, make_camera_command

def test_sources():
    assert classify_source('0') == ('camera', '0')
    assert classify_source('1') == ('camera', '1')
    assert classify_source('rtsp://example/stream')[0] == 'camera'
    assert classify_source('samples/demo.mp4')[0] == 'video'

def test_complete_frame_check():
    check_complete(59.90, 1108, 59.90, 1108)
    with pytest.raises(RuntimeError):
        check_complete(59.90, 1108, 2.59, 48)
    with pytest.raises(RuntimeError):
        check_complete(59.90, 1108, 30.0, 1108)

def test_video_command_keeps_v4_defaults():
    a=argparse.Namespace(source='samples/test.mp4',output='hasil_testing.mp4',report='hasil_testing.json',display_width=960,every=None,pose_every=None,pose_imgsz=None,roi_size=None,rotations=None)
    cmd=make_video_command(a,'cctv_v4.py')
    assert '--every' not in cmd
    assert '--show' not in cmd
    assert '--output' in cmd

def test_camera_command_uses_live_runner():
    a=argparse.Namespace(source='0',report='out.json',output='out.mp4',save=False,display_width=960,pose_imgsz=None,pose_every=None,roi_size=None,rotations=None,ai_width=None)
    cmd=make_camera_command(a,'safe_space_1x_fixed.py')
    assert '--show' in cmd
    assert '--save' not in cmd
    assert '--source' in cmd
