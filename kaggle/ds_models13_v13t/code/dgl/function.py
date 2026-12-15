class _Lazy:
    """Placeholder returned at import time; raises only if actually used in message passing."""
    def __init__(self, name): self.name = name
    def __call__(self, *a, **k): raise RuntimeError(f'dgl stub: {self.name} used')
def _mk(name):
    def f(*a, **k):
        return _Lazy(name)
    return f
copy_u = _mk('copy_u'); copy_e = _mk('copy_e'); u_mul_e = _mk('u_mul_e'); sum = _mk('sum'); mean = _mk('mean'); max = _mk('max')
u_add_v = _mk('u_add_v'); e_mul_u = _mk('e_mul_u'); copy_src = _mk('copy_src'); copy_edge = _mk('copy_edge'); u_mul_v = _mk('u_mul_v')
u_dot_v = _mk('u_dot_v'); v_mul_e = _mk('v_mul_e'); e_add_v = _mk('e_add_v'); u_add_e = _mk('u_add_e'); min = _mk('min')
