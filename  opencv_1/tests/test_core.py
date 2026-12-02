import numpy as np
from config import VISION, LABEL_TEMPLATES
from core import VisionProcessor, VisualTrigger, TriggerState
from drivers import MockCamera

def test_mock_camera_frame():
    cam=MockCamera(640,480,120)
    ok,frame=cam.read()
    assert ok and frame.shape==(480,640,3)
    cam.release()

def test_missing_templates_never_pass():
    p=VisionProcessor(VISION,LABEL_TEMPLATES)
    frame=np.zeros((720,1280,3),np.uint8)
    result=p.process_frame(frame, "red", "label_1")
    assert not result.qualified

def test_trigger_one_shot_and_release():
    f=VisualTrigger(3,2)
    assert not f.update(True,True)
    assert not f.update(True,True)
    assert f.update(True,True)
    assert not f.update(True,True)
    assert not f.update(False,False)
    f.update(False,False)
    assert f.state == TriggerState.IDLE
    assert not f.fire_locked
