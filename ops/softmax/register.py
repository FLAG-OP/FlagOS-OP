"""Scoped A1 ATen interception; no persistent global monkey-patching."""
from contextlib import contextmanager


@contextmanager
def registered(dispatch_key='PrivateUse1'):
    import torch
    from .kernel.api import _softmax, _softmax_backward_data, softmax
    library = torch.library.Library('aten', 'IMPL', dispatch_key)
    library.impl('_softmax', _softmax)
    library.impl('_softmax_backward_data', _softmax_backward_data)
    # Some vendor stacks override this composite and reject low precision before
    # reaching _softmax. Pin the public entry too; softmax owns custom autograd.
    library.impl('softmax.int', softmax)
    autograd = torch.library.Library('aten','IMPL',
        'AutogradCUDA' if dispatch_key=='CUDA' else 'AutogradPrivateUse1')
    autograd.impl('softmax.int', softmax)
    try:
        yield library
    finally:
        autograd._destroy()
        library._destroy()
