"""Experimental implementations of pyglvideo components.

Import from here to opt into the refactored variants:

    from pyglvideo import GLBridge                  # stable
    from pyglvideo.experimental import GLBridge     # experimental

Currently experimental.glbridge re-exports the stable classes (scaffold);
tests are parametrized over both modules so the refactor can land with a
safety net.
"""
from .glbridge import (GLBridgeRGB, GLBridgeYUV420, GLBridgeNV12,
                       GLBridgeOneshot, CudaBridgeNV12, CudaBridgeRGB, GLBridge)

__all__ = ['GLBridgeRGB', 'GLBridgeYUV420', 'GLBridgeNV12', 'GLBridgeOneshot',
           'CudaBridgeNV12', 'CudaBridgeRGB', 'GLBridge']
