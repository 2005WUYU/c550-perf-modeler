"""Register-resident, segmented stable softmax with one cross-group merge."""
import triton
import triton.language as tl


@triton.jit
def segmented(q, pool, table, out, H:tl.constexpr, HK:tl.constexpr, D:tl.constexpr,
              PG:tl.constexpr, N:tl.constexpr, BK:tl.constexpr, TV:tl.constexpr,
              BV:tl.constexpr, GROUPS:tl.constexpr):
    head=tl.program_id(1)
    tokens=tl.arange(0,BK)
    depth=tl.arange(0,D)
    channel=tl.program_id(0)*TV+tl.arange(0,BV)
    slot=tl.load(table+tokens//PG,tokens<N,0)*PG+tokens%PG
    row=(slot*HK+head//(H//HK))*(2*D)
    query=tl.load(q+head*D+depth).to(tl.float32)
    key=tl.load(pool+row[:,None]+depth[None,:],tokens[:,None]<N,0).to(tl.float32)
    value=tl.load(pool+row[:,None]+D+channel[None,:],
                  (tokens[:,None]<N)&(channel[None,:]<D)&(tl.arange(0,BV)[None,:]<TV),0).to(tl.float32)
    scores=tl.where(tokens<N,tl.sum(query[None,:]*key,1)*D**-0.5,-float("inf"))
    # Each group normalizes to its own maximum. The scalar rescale is shared by
    # its denominator and every output channel. An all-padding group carries zero weight.
    subscore=tl.reshape(scores,(GROUPS,BK//GROUPS))
    mx=tl.max(subscore,1)
    shifted=subscore-tl.where(mx!=-float("inf"),mx,0.0)[:,None]
    prob=tl.exp(shifted)
    partial_den=tl.sum(prob,1)
    partial_pv=tl.sum(prob[:,:,None]*tl.reshape(value,(GROUPS,BK//GROUPS,BV)),1)
    alpha=tl.exp(mx-tl.max(mx,0))
    final=tl.sum(alpha[:,None]*partial_pv,0)/tl.sum(alpha*partial_den,0)
    tl.store(out+head*D+channel,final,(channel<D)&(tl.arange(0,BV)<TV))


@triton.jit
def normalization_control(q,pool,table,max_and_den,out,H:tl.constexpr,HK:tl.constexpr,D:tl.constexpr,
                          PG:tl.constexpr,N:tl.constexpr,BK:tl.constexpr,TV:tl.constexpr,BV:tl.constexpr,
                          GIVEN:tl.constexpr, separate_v=None, PAGE_CAP:tl.constexpr=0, LAYOUT:tl.constexpr=0):
    head=tl.program_id(1)
    tokens=tl.arange(0,BK)
    depth=tl.arange(0,D)
    channel=tl.program_id(0)*TV+tl.arange(0,BV)
    if LAYOUT==3:
        slot=tokens
    else:
        slot=tl.load(table+tokens//PG,tokens<N,0)*PG+tokens%PG
    kh=head//(H//HK)
    if LAYOUT==0:
        key_row=(slot*HK+kh)*(2*D)
        value_row=key_row+D
        value_base=pool
    elif LAYOUT==1:
        key_row=(slot*HK+kh)*D
        value_row=key_row
        value_base=separate_v
    else:
        key_row=(kh*(PAGE_CAP*PG)+slot)*D
        value_row=key_row
        value_base=separate_v
    query=tl.load(q+head*D+depth).to(tl.float32)
    key=tl.load(pool+key_row[:,None]+depth[None,:],tokens[:,None]<N,0).to(tl.float32)
    value=tl.load(value_base+value_row[:,None]+channel[None,:],
                  (tokens[:,None]<N)&(channel[None,:]<D)&(tl.arange(0,BV)[None,:]<TV),0).to(tl.float32)
    score=tl.where(tokens<N,tl.sum(query[None,:]*key,1)*D**-0.5,-float("inf"))
    if GIVEN >= 1:
        mx=tl.load(max_and_den+2*head)
    else:
        mx=tl.max(score,0)
    p=tl.exp(score-mx)
    if GIVEN==2:
        den=tl.load(max_and_den+2*head+1)
    else:
        den=tl.sum(p,0)
    result=tl.sum(p[:,None]*value,0)/den
    tl.store(out+head*D+channel,result,(channel<D)&(tl.arange(0,BV)<TV))
