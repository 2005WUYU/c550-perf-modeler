// GPU memory regions and RC QPs for host-posted RoCE Write with immediate notification.
#include <infiniband/verbs.h>
#include <arpa/inet.h>
#include <chrono>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <memory>

struct Endpoint { uint32_t out_qpn, in_qpn; uint8_t gid[16]; };
struct Region { ibv_mr *tx,*rx; };
struct Ring {
    ibv_context* ctx{};
    ibv_pd* pd{};
    ibv_cq* cq{};
    ibv_qp* tx{};
    ibv_qp* rx{};
};
static thread_local char last_error[256];
static int fail(const char* site,int code) {
    std::snprintf(last_error,sizeof(last_error),"%s: %s (%d)",site,strerror(code),code);
    return -1;
}
extern "C" const char* roce_error() { return last_error; }
extern "C" void roce_close(Ring* r) {
    if(!r) return;
    if(r->tx) ibv_destroy_qp(r->tx);
    if(r->rx) ibv_destroy_qp(r->rx);
    if(r->cq) ibv_destroy_cq(r->cq);
    if(r->pd) ibv_dealloc_pd(r->pd);
    if(r->ctx) ibv_close_device(r->ctx);
    delete r;
}
extern "C" Ring* roce_open(const char* name,Endpoint* e) {
    std::unique_ptr<Ring, decltype(&roce_close)> r(new Ring,&roce_close);
    ibv_device** list=ibv_get_device_list(nullptr);
    for(int i=0;list && list[i];i++) if(!strcmp(name,ibv_get_device_name(list[i]))) r->ctx=ibv_open_device(list[i]);
    if(list) ibv_free_device_list(list);
    if(!r->ctx) { fail(name,errno);return nullptr; }
    r->pd=ibv_alloc_pd(r->ctx);
    if(!r->pd) {fail("ibv_alloc_pd",errno);return nullptr;}
    r->cq=ibv_create_cq(r->ctx,32,nullptr,nullptr,0);
    if(!r->cq) {fail("ibv_create_cq",errno);return nullptr;}
    ibv_qp_init_attr q{};
    q.qp_type=IBV_QPT_RC;q.send_cq=q.recv_cq=r->cq;
    q.cap.max_send_wr=q.cap.max_recv_wr=8;q.cap.max_send_sge=q.cap.max_recv_sge=1;
    r->tx=ibv_create_qp(r->pd,&q);r->rx=ibv_create_qp(r->pd,&q);
    if(!r->tx||!r->rx) {fail("ibv_create_qp",errno);return nullptr;}
    ibv_gid gid{};
    if(ibv_query_gid(r->ctx,1,3,&gid)) {fail("query_gid",errno);return nullptr;}
    memcpy(e->gid,gid.raw,16);e->out_qpn=r->tx->qp_num;e->in_qpn=r->rx->qp_num;
    return r.release();
}
static int connect_one(ibv_qp* q,uint32_t peer,const uint8_t* gid) {
    ibv_qp_attr a{};a.qp_state=IBV_QPS_INIT;a.port_num=1;a.qp_access_flags=IBV_ACCESS_REMOTE_WRITE;
    int rc=ibv_modify_qp(q,&a,IBV_QP_STATE|IBV_QP_PORT|IBV_QP_PKEY_INDEX|IBV_QP_ACCESS_FLAGS);
    if(rc) return fail("QP INIT",rc);
    a.qp_state=IBV_QPS_RTR;a.path_mtu=IBV_MTU_1024;a.dest_qp_num=peer;
    a.max_dest_rd_atomic=1;a.min_rnr_timer=1;a.ah_attr.port_num=1;a.ah_attr.is_global=1;
    memcpy(a.ah_attr.grh.dgid.raw,gid,16);a.ah_attr.grh.sgid_index=3;a.ah_attr.grh.hop_limit=16;
    rc=ibv_modify_qp(q,&a,IBV_QP_STATE|IBV_QP_AV|IBV_QP_PATH_MTU|IBV_QP_DEST_QPN|IBV_QP_RQ_PSN|IBV_QP_MAX_DEST_RD_ATOMIC|IBV_QP_MIN_RNR_TIMER);
    if(rc) return fail("QP RTR",rc);
    a.qp_state=IBV_QPS_RTS;a.timeout=18;a.retry_cnt=7;a.rnr_retry=7;a.max_rd_atomic=1;
    rc=ibv_modify_qp(q,&a,IBV_QP_STATE|IBV_QP_TIMEOUT|IBV_QP_RETRY_CNT|IBV_QP_RNR_RETRY|IBV_QP_SQ_PSN|IBV_QP_MAX_QP_RD_ATOMIC);
    return rc ? fail("QP RTS",rc) : 0;
}
extern "C" int roce_connect(Ring* r,Endpoint next,Endpoint prev) {
    int rc=connect_one(r->tx,next.in_qpn,next.gid);
    return rc ? rc : connect_one(r->rx,prev.out_qpn,prev.gid);
}
extern "C" Region* roce_register(Ring* r,void* src,void* dst,size_t bytes,uint32_t* key) {
    auto reg=std::make_unique<Region>();
    reg->tx=ibv_reg_mr(r->pd,src,bytes,IBV_ACCESS_LOCAL_WRITE);
    if(!reg->tx){fail("ibv_reg_mr GPU src",errno);return nullptr;}
    reg->rx=ibv_reg_mr(r->pd,dst,bytes,IBV_ACCESS_LOCAL_WRITE|IBV_ACCESS_REMOTE_WRITE);
    if(!reg->rx){fail("ibv_reg_mr GPU dst",errno);ibv_dereg_mr(reg->tx);return nullptr;}
    *key=reg->rx->rkey;return reg.release();
}
extern "C" void roce_deregister(Region* x) {ibv_dereg_mr(x->tx);ibv_dereg_mr(x->rx);delete x;}
extern "C" int roce_write(Ring* r,Region* m,uint64_t address,uint32_t key,uint32_t bytes) {
    ibv_recv_wr rx{},*bad_rx=nullptr;rx.wr_id=2;
    int code=ibv_post_recv(r->rx,&rx,&bad_rx);
    if(code) return fail("post notification recv",code);
    ibv_sge seg{};seg.addr=(uintptr_t)m->tx->addr;seg.length=bytes;seg.lkey=m->tx->lkey;
    ibv_send_wr tx{},*bad_tx=nullptr;tx.wr_id=1;tx.opcode=IBV_WR_RDMA_WRITE_WITH_IMM;tx.imm_data=htonl(bytes);
    tx.send_flags=IBV_SEND_SIGNALED;tx.sg_list=&seg;tx.num_sge=1;
    tx.wr.rdma.remote_addr=address;tx.wr.rdma.rkey=key;
    code=ibv_post_send(r->tx,&tx,&bad_tx);
    if(code) return fail("post RDMA Write",code);
    int mask=0;
    auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(25);
    while(mask!=3) {
        ibv_wc wc[2];int n=ibv_poll_cq(r->cq,2,wc);
        if(n<0) return fail("poll completion",errno);
        for(int i=0;i<n;i++){
            if(wc[i].status!=IBV_WC_SUCCESS) {
                std::snprintf(last_error,sizeof(last_error),"CQ %u %s vendor=%u",wc[i].status,ibv_wc_status_str(wc[i].status),wc[i].vendor_err);return -1;
            }
            if(wc[i].wr_id==2 && (!(wc[i].wc_flags&IBV_WC_WITH_IMM)||ntohl(wc[i].imm_data)!=bytes)) return fail("unexpected notification",EINVAL);
            mask|=static_cast<int>(wc[i].wr_id);
        }
        if(std::chrono::steady_clock::now()>deadline) return fail("RDMA completion",ETIMEDOUT);
    }
    return 0;
}
