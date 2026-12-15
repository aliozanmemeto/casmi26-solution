"""Load DreaMS Lightning checkpoints without importing the dreams package (its classes are replaced by plain records)."""
import pickle, types, torch


class _Rec:
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.split('.')[0] in ('dreams', 'msml'):
            return type(name, (_Rec,), {'__module__': module})
        return super().find_class(module, name)


_pm = types.ModuleType('dreams_safe_pickle')
_pm.Unpickler = _Unpickler
_pm.load = lambda f, **kw: _Unpickler(f, **kw).load()


def load_ckpt(path):
    return torch.load(path, map_location='cpu', pickle_module=_pm, weights_only=False)
