import multiprocessing as mp
import os,time,tracemalloc
import numpy as np
from .pairs import Registry
from .schedule import shard,balanced
from .towers import encode,pullback
from .objective import anchor_loss
from .gradients import collect,owned,parameter_sum
from .state import commit
from .migration import CoordinateState
from .transport import Session,worker_receive

# Each worker owns input vectors and encoder caches for its assigned occurrences.
# Only projected features and their derivatives cross the post-encoding boundary.
# The start payload carries an optional coordinate fencing record; every features
# reply echoes the coordinate version the worker encoded in, so the parent can
# prove that one step saw exactly one visible coordinate version.
def _worker(conn):
    try:
        while True:
            msg=conn.recv()
            if msg is None:return
            step,phase,payload=msg
            if phase!='start':raise RuntimeError('expected start')
            if len(payload)==5:
                pairs,params,scale,crash,coord=payload
            else:  # legacy 4-tuple protocol (identity coordinates)
                pairs,params,scale,crash=payload;coord=None
            if crash:os._exit(23)
            tracemalloc.start()
            dl=params['left_w1'].shape[0];dr=params['right_w1'].shape[0]
            left=np.asarray([p.left for p in pairs],dtype=float).reshape(-1,dl)
            right=np.asarray([p.right for p in pairs],dtype=float).reshape(-1,dr)
            a,ca=encode(left,params,'left');b,cb=encode(right,params,'right')
            coord_version=coord['version'] if coord else 0
            conn.send((step,'features',(a,b,os.getpid(),coord_version)))
            aa,bb,ix=worker_receive(conn,step,'global')
            result=anchor_loss(aa,bb,ix,scale)
            conn.send((step,'contribution',result))
            ga,gb=worker_receive(conn,step,'owned_gradient')
            pg=pullback(ga,ca,params,'left');pg.update(pullback(gb,cb,params,'right'))
            conn.send((step,'parameter_gradient',pg))
            peak=tracemalloc.get_traced_memory()[1];tracemalloc.stop()
            conn.send((step,'allocation_peak',peak))
            del pairs,params,left,right,a,b,ca,cb,aa,bb,ix,result,ga,gb,pg,payload,msg,coord
    except (EOFError,BrokenPipeError):pass
    finally:conn.close()

def check_feature_versions(features,expected_version):
    """Reject a step whose workers did not all publish the same coordinate version."""
    versions=[item[3] if len(item)>3 else 0 for item in features]
    if any(v!=expected_version for v in versions):
        raise RuntimeError(
            f'coordinate version mixing inside one step: worker versions {versions}, '
            f'expected {expected_version}'
        )
    return versions

class Trainer:
    def __init__(self,world=2,timeout=15.):
        if not isinstance(world,int) or world<1:raise ValueError('positive world required')
        self.world=world;self.timeout=timeout;self._counter=0;self._workers=[];self._connections=[]
    def _start(self):
        context=mp.get_context('spawn')
        for _ in range(self.world):
            parent,child=context.Pipe();p=context.Process(target=_worker,args=(child,),daemon=True)
            p.start();child.close();self._workers.append(p);self._connections.append(parent)
    def close(self):
        # Never send a shutdown frame to a peer that may have stopped reading.
        for p in self._workers:
            if p.is_alive():p.terminate()
        for c in self._connections:c.close()
        for p in self._workers:
            p.join(timeout=2)
            if p.is_alive():p.kill();p.join()
        self._workers=[];self._connections=[]
    def __enter__(self):self._start();return self
    def __exit__(self,*args):self.close()
    def _prepare(self,pairs,counts):
        registry=Registry()
        for p in pairs:registry.add(p)
        if len(registry)!=len(pairs):raise ValueError('deduplicate retransmission before scheduling')
        counts=balanced(len(pairs),self.world) if counts is None else counts
        if len(counts)!=self.world:raise ValueError('one count per worker')
        pieces=shard(pairs,counts)
        return counts,pieces
    def step(self,state,pairs,counts=None,crash_rank=None):
        if isinstance(state,CoordinateState):
            return self._step_coordinate(state,pairs,counts,crash_rank)
        counts,pieces=self._prepare(pairs,counts)
        if not pairs:return state,{'loss':0.,'worker_pids':[],'skipped':True}
        if not self._workers:self._start()
        self._counter+=1;session=Session(self._connections,self._counter,self.timeout);start=time.perf_counter()
        try:
            for rank,part in enumerate(pieces):session.send(rank,'start',(part,state.params,state.log_scale,rank==crash_rank,None))
            features=session.receive('features');check_feature_versions(features,0)
            a=np.concatenate([x[0] for x in features]);b=np.concatenate([x[1] for x in features]);ix=[];offset=0
            for rank,n in enumerate(counts):
                local=np.arange(offset,offset+n);ix.append(local);offset+=n
                session.send(rank,'global',(a,b,local))
            contributions=session.receive('contribution')
            ga=collect([x[1] for x in contributions],len(pairs));gb=collect([x[2] for x in contributions],len(pairs))
            for rank,local in enumerate(ix):session.send(rank,'owned_gradient',(owned(ga,local),owned(gb,local)))
            completed=session.receive('parameter_gradient')
            peaks=session.receive('allocation_peak')
            gradients=parameter_sum(completed,state.params)
            scale_gradient=sum(x[3] for x in contributions)
            updated=commit(state,gradients,scale_gradient)
            return updated,{'loss':sum(x[0] for x in contributions),'gradients':gradients,'scale_gradient':scale_gradient,'worker_pids':[x[2] for x in features],'worker_traced_peak_bytes':peaks,'wire_bytes_sent':session.bytes_sent,'seconds':time.perf_counter()-start,'counts':list(counts),'coord_version':0}
        except BaseException:
            self.close()
            raise
    def _step_coordinate(self,coord,pairs,counts=None,crash_rank=None):
        """One distributed Adam step entirely in *coord*'s visible coordinates.

        Workers receive the visible-coordinate projections and publish
        new-coordinate features.  Returned parameter gradients are in the visible
        frame for external equivalence checks; before Adam the ``w2`` gradients
        are mapped back to the canonical frame (``g @ Q.T``) so the unchanged
        Adam state evolves exactly like the non-migrated reference trajectory.
        """
        counts,pieces=self._prepare(pairs,counts)
        if not pairs:return coord,{'loss':0.,'worker_pids':[],'skipped':True,'coord_version':coord.coords.version}
        if not self._workers:self._start()
        spec=coord.coords;expected_version=spec.version;coord_wire=spec.wire()
        params_visible=coord.params  # fresh visible-frame view for every tower
        self._counter+=1;session=Session(self._connections,self._counter,self.timeout);start=time.perf_counter()
        try:
            for rank,part in enumerate(pieces):
                session.send(rank,'start',(part,params_visible,coord.log_scale,rank==crash_rank,coord_wire))
            features=session.receive('features');versions=check_feature_versions(features,expected_version)
            a=np.concatenate([x[0] for x in features]);b=np.concatenate([x[1] for x in features]);ix=[];offset=0
            for rank,n in enumerate(counts):
                local=np.arange(offset,offset+n);ix.append(local);offset+=n
                session.send(rank,'global',(a,b,local))
            contributions=session.receive('contribution')
            ga=collect([x[1] for x in contributions],len(pairs));gb=collect([x[2] for x in contributions],len(pairs))
            for rank,local in enumerate(ix):session.send(rank,'owned_gradient',(owned(ga,local),owned(gb,local)))
            completed=session.receive('parameter_gradient')
            peaks=session.receive('allocation_peak')
            gradients_visible=parameter_sum(completed,params_visible)
            scale_gradient=sum(x[3] for x in contributions)
            gradients_canonical=dict(gradients_visible)
            for side in ('left','right'):
                key=side+'_w2'
                gradients_canonical[key]=gradients_visible[key]@spec.Q.T
            updated_canonical=commit(coord.canonical,gradients_canonical,scale_gradient)
            updated=CoordinateState(canonical=updated_canonical,coords=spec)
            return updated,{'loss':sum(x[0] for x in contributions),'gradients':gradients_visible,'canonical_gradients':gradients_canonical,'scale_gradient':scale_gradient,'worker_pids':[x[2] for x in features],'worker_coord_versions':versions,'worker_traced_peak_bytes':peaks,'wire_bytes_sent':session.bytes_sent,'seconds':time.perf_counter()-start,'counts':list(counts),'coord_version':expected_version,'coord_hash':spec.hash}
        except BaseException:
            self.close()
            raise

def reference(state,pairs):
    if isinstance(state,CoordinateState):
        return _reference_coordinate(state,pairs)
    if not pairs:return state,{'loss':0.}
    a,ca=encode(np.asarray([p.left for p in pairs]),state.params,'left')
    b,cb=encode(np.asarray([p.right for p in pairs]),state.params,'right')
    loss,ga,gb,gs=anchor_loss(a,b,np.arange(len(pairs)),state.log_scale)
    pg=pullback(ga,ca,state.params,'left');pg.update(pullback(gb,cb,state.params,'right'))
    return commit(state,pg,gs),{'loss':loss,'gradients':pg,'scale_gradient':gs}

def _reference_coordinate(coord,pairs):
    """In-process oracle twin of :meth:`Trainer._step_coordinate`."""
    if not pairs:return coord,{'loss':0.,'coord_version':coord.coords.version}
    spec=coord.coords;params_visible=coord.params
    left=np.asarray([p.left for p in pairs],dtype=np.float64).reshape(len(pairs),-1)
    right=np.asarray([p.right for p in pairs],dtype=np.float64).reshape(len(pairs),-1)
    a,ca=encode(left,params_visible,'left')
    b,cb=encode(right,params_visible,'right')
    loss,ga,gb,gs=anchor_loss(a,b,np.arange(len(pairs)),coord.log_scale)
    pg=pullback(ga,ca,params_visible,'left');pg.update(pullback(gb,cb,params_visible,'right'))
    pg_canonical=dict(pg)
    for side in ('left','right'):
        key=side+'_w2'
        pg_canonical[key]=pg[key]@spec.Q.T
    updated=commit(coord.canonical,pg_canonical,gs)
    return CoordinateState(canonical=updated,coords=spec),{'loss':loss,'gradients':pg,'canonical_gradients':pg_canonical,'scale_gradient':gs,'coord_version':spec.version}
