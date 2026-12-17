"""Target-owned exact float slicing, with atomic logical result publication."""
from dataclasses import dataclass,replace
from hashlib import sha256
import json
from . import exact_float_device as device
from merlin.compiler.semantic.model import pointwise_identity_maps

def _json(r):return (json.dumps(r,sort_keys=True,indent=2)+"\n").encode()

@dataclass(frozen=True)
class FloatSchedule:
    plan: object
    bodies: tuple
    launches: tuple
    chunk_elements: int

def prepare_plan(source, *, io_memory_base=None):
    p=device.prepare_source_plan(source,io_memory_base=io_memory_base);bodies=[];sizes={};launches=[]
    chunk=device.chunk_elements(p)
    for start in range(0,p.count,chunk):
        size=min(chunk,p.count-start)
        if size not in sizes:
            sizes[size]=len(bodies)
            body=replace(source,nodes=tuple(replace(n,type=replace(n.type,shape=(size,)),
                index_maps=() if n.effect=="input" else pointwise_identity_maps(1,len(n.inputs))) for n in source.nodes),
                source_identity=sha256(_json(dict(source_request_digest=source.digest(),count=size))).hexdigest())
            device.prepare_plan(body, io_memory_base=io_memory_base)
            bodies.append(body)
        launches.append(dict(body_index=sizes[size],input_offset_bytes=start*p.width,input_bytes=size*p.width,
                             output_offset_bytes=start*p.output_width,output_bytes=size*p.output_width))
    return FloatSchedule(p,tuple(bodies),tuple(launches),chunk)
