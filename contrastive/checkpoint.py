import hashlib,json,os,tempfile
from pathlib import Path
import numpy as np
from .state import State
from .coords import CoordinateSpec
from .migration import CoordinateState, migrate_state

FORMAT_V1='adam-v1'
FORMAT_V2='adam-v2-coords'

def _sha(body):
    return hashlib.sha256(body.encode()).hexdigest()

def _atomic_dump(path,envelope):
    """Atomically write *envelope* as sorted JSON (temp file, fsync, rename).

    Streaming ``json.dump`` keeps the full serialized envelope out of memory;
    callers serialize the hash body separately and may release it first.
    """
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix=path.name+'.',suffix='.tmp')
    try:
        with os.fdopen(fd,'w') as f:
            json.dump(envelope,f,sort_keys=True,allow_nan=False)
            f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
    return path

def _state_from_payload(data):
    if not isinstance(data,dict):raise ValueError('checkpoint state missing')
    data={k:v for k,v in data.items()}
    for name in ('params','m','v'):
        if name not in data or not isinstance(data[name],dict):raise ValueError('checkpoint incomplete')
        data[name]={k:np.asarray(v,dtype=np.float64) for k,v in data[name].items()}
    if not isinstance(data.get('step'),int) or data['step']<0:raise ValueError('invalid checkpoint step')
    for k,p in data['params'].items():
        if any(k not in data[n] or data[n][k].shape!=p.shape for n in ('m','v')):raise ValueError('checkpoint shape mismatch')
        if any(not np.isfinite(data[n][k]).all() for n in ('params','m','v')) or np.any(data['v'][k]<0):raise ValueError('checkpoint values')
    known={'params','m','v','step','log_scale','scale_m','scale_v','lr','beta1','beta2','epsilon'}
    unknown=set(data)-known
    if unknown:raise ValueError(f'checkpoint has unknown state fields: {sorted(unknown)}')
    return State(**data)

def save(path,state):
    """Persist a training state.

    Plain :class:`State` keeps the legacy ``adam-v1`` envelope semantics.
    A :class:`CoordinateState` is persisted as ``adam-v2-coords``: the complete
    canonical Adam state plus the verified coordinate chart/chain.  Writes are
    atomic (temp file, fsync, rename).
    """
    if isinstance(state,CoordinateState):
        return save_coordinate(path,state)
    data=state.payload()
    body=json.dumps(data,sort_keys=True,allow_nan=False)
    digest=_sha(body)
    del body
    envelope={'format':FORMAT_V1,'sha256':digest,'state':data}
    return _atomic_dump(path,envelope)

def save_coordinate(path,coord):
    data=coord.canonical.payload()
    coords=coord.coords.to_payload()
    signed_body=json.dumps({'state':data,'coordinates':coords},sort_keys=True,allow_nan=False)
    digest=_sha(signed_body)
    del signed_body
    envelope={'format':FORMAT_V2,'sha256':digest,'state':data,'coordinates':coords}
    return _atomic_dump(path,envelope)

def load(path):
    """Load a checkpoint, returning ``State`` (v1) or ``CoordinateState`` (v2).

    Integrity hashes are verified before any object is constructed; a corrupt or
    incomplete file raises ``ValueError`` and never mutates the path.
    """
    x=json.loads(Path(path).read_text())
    fmt=x.get('format')
    if fmt==FORMAT_V1:
        data=x['state']
        body=json.dumps(data,sort_keys=True,allow_nan=False)
        if x.get('sha256')!=_sha(body):raise ValueError('checkpoint integrity')
        return _state_from_payload(data)
    if fmt==FORMAT_V2:
        data=x['state'];coords_data=x.get('coordinates')
        body=json.dumps({'state':data,'coordinates':coords_data},sort_keys=True,allow_nan=False)
        if x.get('sha256')!=_sha(body):raise ValueError('checkpoint integrity')
        canonical=_state_from_payload(data)
        spec=CoordinateSpec.from_payload(coords_data)
        return CoordinateState(canonical=canonical,coords=spec)
    raise ValueError(f'unsupported checkpoint format {fmt!r}')

def migrate_checkpoint(src,Q,dst=None,*,kind='orthogonal',meta=None,atol=1e-10):
    """Migrate checkpoint *src* with orthogonal *Q* and atomically write *dst*.

    ``dst`` defaults to ``src`` (atomic in-place replacement).  The source
    checkpoint is loaded and the transform validated before any destination is
    written, so a non-orthogonal transform or an incomplete/corrupt state leaves
    every existing checkpoint file valid.  Returns ``(CoordinateState, path)``.
    """
    src=Path(src)
    loaded=load(src)
    migrated=migrate_state(loaded,Q,kind=kind,meta=meta,atol=atol)
    target=Path(dst) if dst is not None else src
    save_coordinate(target,migrated)
    return migrated,target
