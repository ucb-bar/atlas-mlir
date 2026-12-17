"""Exact float routes using counted tile and lane loops in common virtual IR."""
from .scalar_ssa import ScalarBuilder, round_f32_to_bf16

S='!atlas.virtual_state'
T='!atlas.virtual_bf16'
P='!atlas.virtual_spill'

class Builder(ScalarBuilder):
    def __init__(self,lines):
        super().__init__(lines); self.state='%start'; self.lane_constants=None
    def constant(self,number):
        if self.lane_constants is None:
            return super().constant(number)
        number &= 0xffffffff
        if number not in self.lane_constants:
            self.lane_constants[number]=super().constant(number)
        return self.lane_constants[number]
    def names(self,count):
        result=[f'%scalar{self.serial+i}' for i in range(count)]; self.serial+=count; return result
    def slot(self,name):
        self.lines.append(f'    %{name} = "atlas.virtual_slot"() {{kind = "bf16", words = 512 : i32, slot_word = -1 : i32, purpose = "scratch"}} : () -> {P}')
    def save(self,slot,value):
        self.state=self.value(f'"atlas.virtual_save"({self.state},%{slot},{value}) : ({S},{P},{T}) -> {S}')
    def restore(self,slot):
        state,tile=self.names(2)
        self.lines.append(f'    {state}, {tile} = "atlas.virtual_restore"({self.state},%{slot}) : ({S},{P}) -> ({S},{T})')
        self.state=state; return tile
    def load(self,slot,index,width):
        state,value=self.names(2)
        lane_offset = 0
        if isinstance(index, tuple):
            index, lane_offset = index
        operand='' if isinstance(index,int) else f',{index}'
        type_='' if isinstance(index,int) else ',i32'
        offset=((index if isinstance(index,int) else 0) + lane_offset)*width
        kind = {1: 'lbu', 2: 'lhu', 4: 'lw'}[width]
        self.lines.append(f'    {state}, {value} = "atlas.virtual_slot_load"({self.state},%{slot}{operand}) {{kind = "{kind}", byte_offset = {offset} : i32}} : ({S},{P}{type_}) -> ({S},i32)')
        self.state=state; return value
    def store(self,slot,index,value,width):
        index, lane_offset = index if isinstance(index, tuple) else (index, 0)
        operand='' if isinstance(index,int) else f',{index}'
        type_='' if isinstance(index,int) else ',i32'
        offset=((index if isinstance(index,int) else 0) + lane_offset)*width
        kind = {1: 'sb', 2: 'sh', 4: 'sw'}[width]
        self.state=self.value(f'"atlas.virtual_slot_store"({self.state},%{slot},{value}{operand}) {{kind = "{kind}", byte_offset = {offset} : i32}} : ({S},{P},i32{type_}) -> {S}')
    def unary_lanes(self,count,accumulators,body):
        """Use immediate slot offsets within one bounded unary tile.

        Constants are shared only within this straight-line block. The outer
        counted DMA loop and the complete preflight/publication barrier stay
        intact; scalar live ranges cannot cross a CFG boundary here.
        """
        assert self.lane_constants is None
        self.lane_constants={}
        try:
            for index in range(count):
                accumulators=body(index,accumulators)
            return accumulators
        finally:
            self.lane_constants=None
    def unary_word_pairs(self, operation, count):
        """Read adjacent BF16 encodings once without interpreting their bits."""
        assert operation in ('bf16_to_f32', 'bf16_neg') and count % 2 == 0

        def pair(index, unused):
            word = self.load('left', index, 4)
            if operation == 'bf16_neg':
                self.store('result', index,
                    self.binary('xor', word, self.constant(0x80008000)), 4)
            else:
                self.store('result', 2 * index,
                    self.binary('shl', word, self.constant(16)), 4)
                self.store('result', 2 * index + 1,
                    self.binary('and', word, self.constant(0xffff0000)), 4)
            return []

        self.unary_lanes(count // 2, [], pair)

    def splat(self,bits): return self.value(f'"atlas.virtual_vpu_splat"() {{bits = {bits} : i32}} : () -> {T}')
    def vector_binary(self,kind,a,b): return self.value(f'"atlas.virtual_vpu_binary"({a},{b}) {{kind = "{kind}"}} : ({T},{T}) -> {T}')
    def dma_load(self,address,bytes_):
        state,tile=self.names(2);size=self.constant(bytes_)
        self.lines.append(f'    {state}, {tile} = "atlas.virtual_dma_load_bf16"({self.state},{address},{size}) : ({S},i32,i32) -> ({S},{T})')
        self.state=state; return tile
    def dma_store(self,address,tile,bytes_):
        size=self.constant(bytes_)
        self.state=self.value(f'"atlas.virtual_dma_store_bf16"({self.state},{tile},{address},{size}) : ({S},{T},i32,i32) -> {S}')
    def inputs(self,p,index):
        if p.width == 8:
            if isinstance(index, int):
                return self.load('left', 2 * index, 4), self.load('left', 2 * index + 1, 4)
            base = self.binary('shl', index, self.constant(1))
            return self.load('left', base, 4), self.load('left', (base, 1), 4)
        a=self.load('left',index,p.width)
        d=self.load('right',index,p.width) if len(p.operands)>1 else a
        if p.op=='bf16_sub': d=self.binary('xor',d,self.constant(32768))
        return a,d
    def loop(self,label,count,accumulators,body):
        """Emit a guarded counted loop, carrying state and named scalar values."""
        initial=self.constant(0); names=[f'%{label}_acc{i}' for i in range(len(accumulators))]
        types=','.join([S,'i32']+['i32']*len(names))
        self.lines.append(f'    cf.br ^{label}({",".join([self.state,initial,*accumulators])} : {types})')
        args=','.join([f'%{label}_state: {S}',f'%{label}_index: i32']+[f'{n}: i32' for n in names])
        self.lines.append(f'  ^{label}({args}):');self.state=f'%{label}_state'
        more=self.value(f'arith.cmpi ult, %{label}_index, {self.constant(count)} : i32')
        endnames=[f'%{label}_out{i}' for i in range(len(names))]
        endtypes=','.join([S]+['i32']*len(names))
        self.lines.append(f'    cf.cond_br {more}, ^{label}_body({self.state} : {S}), ^{label}_done({",".join([self.state,*names])} : {endtypes})')
        self.lines.append(f'  ^{label}_body(%{label}_token: {S}):');self.state=f'%{label}_token'
        values=body(f'%{label}_index',names)
        next_=self.binary('add',f'%{label}_index',self.constant(1))
        self.lines.append(f'    cf.br ^{label}({",".join([self.state,next_,*values])} : {types})')
        args=','.join([f'%{label}_end: {S}']+[f'{n}: i32' for n in endnames])
        self.lines.append(f'  ^{label}_done({args}):');self.state=f'%{label}_end'
        return endnames


def cast_vector_preflight():
    from atlas_mlir_native.options import current_codegen_options
    return current_codegen_options().exact_cast_vector_preflight

def cast_vector_refusal(b):
    """Ordered-bit absolute maximum exceeds infinity exactly for a NaN.

    Only the admission test uses VPU arithmetic. Widening still shifts the
    original bits, preserving subnormals, signed zeros and infinities exactly.
    """
    value = b.restore('left')
    maximum = b.vector_binary('max', value, b.vector_binary('mul', value, b.splat(0xbf80)))
    for axis in ('col', 'row'):
        maximum = b.value(f'"atlas.virtual_vpu_reduce"({maximum}) {{kind = "{axis}_max"}} : ({T}) -> {T}')
    b.save('pairs', maximum)
    return b.compare('ult', b.constant(0x7f80), b.load('pairs', 0, 2))


def widen_bf16(builder, word):
    return builder.binary("shl", word, builder.constant(16))


def signed_integer_to_f32(builder, low, high):
    """Pack signed two-word magnitude with FP32 round-to-nearest-even."""
    op, cmp, choose, c = builder.binary, builder.compare, builder.select, builder.constant
    zero = c(0)
    sign = op('shr', high, c(31))
    borrow = cmp('ne', low, zero)
    high = choose(op('sub', op('sub', zero, high), borrow), high, sign)
    low = choose(op('sub', zero, low), low, sign)
    is_zero = cmp('eq', op('or', low, high), zero)
    low_only = cmp('eq', high, zero)
    high = choose(low, high, low_only)
    low = choose(zero, low, low_only)
    exponent = choose(c(158), c(190), low_only)
    for bits in (16, 8, 4, 2, 1):
        shift = cmp('ult', high, c(1 << (32 - bits)))
        shifted = op('or', op('shl', high, c(bits)), op('shr', low, c(32 - bits)))
        high = choose(shifted, high, shift)
        low = choose(op('shl', low, c(bits)), low, shift)
        exponent = op('sub', exponent, choose(c(bits), zero, shift))
    significand = op('shr', high, c(8))
    guard = op('and', op('shr', high, c(7)), c(1))
    sticky_or_odd = op('or', op('and', high, c(0x7f)), op('or', low, op('and', significand, c(1))))
    rounded = op('add', significand, op('and', guard, cmp('ne', sticky_or_odd, zero)))
    packed = op('add', op('shl', op('sub', exponent, c(1)), c(23)), rounded)
    return choose(zero, op('or', op('shl', sign, c(31)), packed), is_zero)


def narrow_bf16(builder, word, *, canonical_nan):
    op, c = builder.binary, builder.constant
    rounded = round_f32_to_bf16(builder, word)
    if canonical_nan:
        magnitude = op("and", word, c(0x7fffffff))
        nan = builder.compare("ult", c(0x7f800000), magnitude)
        return builder.select(c(0x7fc0), rounded, nan)
    return rounded


def virtual_program(p):
    from .exact_float_device import _valid,_compute
    from atlas_mlir_native.options import current_codegen_options
    # Preserve qualified compact images unless expansion is explicitly selected.
    expand_unary=current_codegen_options().exact_float_unroll
    if p.op in ("bf16_add", "bf16_sub"):
        raise ValueError("binary float operations have no authored cast lowering")
    vector_cast=cast_vector_preflight() and p.op == 'bf16_to_f32'
    lines=['module {',f'  func.func @exact_float() -> {S} attributes {{atlas.input_dram_base = {p.io_memory_base} : i64, atlas.input_dram_bytes = {p.output_address-p.io_memory_base} : i64, atlas.output_dram_base = {p.output_address} : i64, atlas.output_dram_bytes = {p.output_bytes+32} : i64}} {{',f'    %start = "atlas.virtual_start"() : () -> {S}']
    b=Builder(lines);c=b.constant;op=b.binary
    lanes=p.tile_lanes;tiles=p.input_bytes//(lanes*p.width)
    slots = ('left','result','pairs','status') if expand_unary else ('left','right','result','pairs','status')
    for slot in slots:b.slot(slot)
    zero=b.splat(0)
    for slot in slots:b.save(slot,zero)
    flag=c(0)
    phases = ('check','compute') if p.requires_preflight else ('compute',)
    for phase in phases:
        right_index=[n.id for n in p.operands].index(p.node.inputs[-1])
        pointers=[c(p.input_addresses[0]),c(p.input_addresses[right_index]),c(p.output_address)]
        def tile_body(tile,values):
            bad,ap,bp,out=values[:4]
            a=b.dma_load(ap,lanes*p.width);b.save('left',a)
            if not expand_unary:
                b.save('right',a)
            if phase == 'check':
                def validate(index,acc):
                    a,d=b.inputs(p,index)
                    return [op('or',acc[0],_valid(b,p,a,d))]
                if vector_cast:
                    bad=op('or',bad,cast_vector_refusal(b))
                else:
                    bad,=(b.loop('preflight_lane',lanes,[bad],validate) if not expand_unary
                          else b.unary_lanes(lanes,[bad],validate))
            if phase != 'check':
                def calculate(index,unused):
                    a, d = b.inputs(p, index)
                    value = _compute(b, p, a, d)
                    if p.output_width == 8:
                        base = 2 * index if isinstance(index, int) else op('shl', index, c(1))
                        b.store('result', base, value[0], 4)
                        b.store('result', (base, 1), value[1], 4)
                    else:
                        b.store('result', index, value, p.output_width)
                    return []
                if expand_unary and p.op in ('bf16_to_f32', 'bf16_neg'):
                    b.unary_word_pairs(p.op, lanes)
                elif not expand_unary:
                    b.loop('scalar_lane',lanes,[],calculate)
                else:
                    b.unary_lanes(lanes,[],calculate)
                b.dma_store(out,b.restore('result'),lanes*p.output_width)
            advanced=[bad,op('add',ap,c(lanes*p.width)),op('add',bp,c(lanes*p.width)),op('add',out,c(lanes*p.output_width))]
            return advanced
        flag,*_=b.loop(phase+'_tile',tiles,[flag,*pointers],tile_body)
        if phase=='check':
            accepted=b.value(f'arith.cmpi eq, {flag}, {c(0)} : i32')
            lines.append(f'    cf.cond_br {accepted}, ^accepted({b.state} : {S}), ^done({b.state},{flag} : {S},i32)')
            lines.append(f'  ^accepted(%accepted_state: {S}):');b.state='%accepted_state'
    lines.append(f'    cf.br ^done({b.state},{flag} : {S},i32)')
    lines.append(f'  ^done(%done_state: {S},%status_code: i32):');b.state='%done_state'
    b.store('status',c(0),'%status_code',4);b.dma_store(c(p.status_address),b.restore('status'),32)
    lines.extend((f'    return {b.state} : {S}','  }','}'))
    return '\n'.join(lines)+'\n'
