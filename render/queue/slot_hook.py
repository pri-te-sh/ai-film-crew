# Runs inside every Blender started through /content/queue/blender. Holds one shared slot while a frame renders.
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
from bpy.app.handlers import persistent
import slots
_held = [None]
@persistent
def _take(*_):
    if _held[0] is None: _held[0] = slots.acquire(os.environ.get('FILM', 'other'))
@persistent
def _give(*_):
    if _held[0] is not None: slots.release(_held[0]); _held[0] = None
h = bpy.app.handlers
h.render_pre.append(_take); h.render_post.append(_give); h.render_complete.append(_give); h.render_cancel.append(_give)
