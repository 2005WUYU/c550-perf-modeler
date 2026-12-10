// Standalone host-SDK MCCL check. TCP broadcasts the unique ID. All tensor bytes use the device collective.
#include <mc_runtime.h>
#include <mccl.h>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
static int rank_id;
static void check(bool ok,const char* where){ if(!ok){std::perror(where);std::exit(2);} }
static void mc(mcError_t r){if(r!=mcSuccess){std::fprintf(stderr,"rank %d runtime %s\n",rank_id,mcGetErrorString(r));std::exit(3);}}
static void cl(mcclResult_t r){if(r!=mcclSuccess){std::fprintf(stderr,"rank %d MCCL %s\n",rank_id,mcclGetErrorString(r));std::exit(4);}}
static void xfer(int fd,void* data,size_t size,bool tx){char* p=(char*)data;while(size){ssize_t n=tx?send(fd,p,size,MSG_NOSIGNAL):recv(fd,p,size,0);check(n>0,"TCP unique-id");p+=n;size-=n;}}
int main(int argc,char** argv){
    if(argc!=5)return 1;
    int world=std::atoi(argv[1]),rank=std::atoi(argv[2]),gpu=std::atoi(argv[3]),port=std::atoi(argv[4]);
    rank_id=rank;
    setbuf(stdout,nullptr);
    mc(mcSetDevice(gpu));
    sockaddr_in ad{};ad.sin_family=AF_INET;ad.sin_port=htons(port);inet_pton(AF_INET,"127.0.0.1",&ad.sin_addr);
    mcclUniqueId uid{};
    if(!rank){
        cl(mcclGetUniqueId(&uid));
        int srv=socket(AF_INET,SOCK_STREAM,0),one=1;setsockopt(srv,SOL_SOCKET,SO_REUSEADDR,&one,4);
        check(bind(srv,(sockaddr*)&ad,sizeof(ad))==0,"bind");check(listen(srv,64)==0,"listen");
        for(int i=1;i<world;i++){int fd=accept(srv,nullptr,nullptr);check(fd>=0,"accept");xfer(fd,&uid,sizeof(uid),true);close(fd);}close(srv);
    } else {
        int fd=-1;
        for(int i=0;i<2600;i++){fd=socket(AF_INET,SOCK_STREAM,0);if(connect(fd,(sockaddr*)&ad,sizeof(ad))==0)break;close(fd);fd=-1;std::this_thread::sleep_for(std::chrono::milliseconds(100));}
        check(fd>=0,"connect");xfer(fd,&uid,sizeof(uid),false);close(fd);
    }
    alarm(65);
    std::printf("PHASE rank=%d world=%d exchanged_uid\n",rank,world);
    mcclComm_t comm;cl(mcclCommInitRank(&comm,world,uid,rank));
    std::printf("PHASE rank=%d communicator_ready\n",rank);
    constexpr size_t count=16384;
    float* dev=nullptr;mc(mcMalloc((void**)&dev,count*sizeof(float)));
    std::vector<float> v(count,rank+1.0f);
    mc(mcMemcpy(dev,v.data(),count*sizeof(float),mcMemcpyHostToDevice));
    cl(mcclAllReduce(dev,dev,count,mcclFloat32,mcclSum,comm,0));
    mc(mcDeviceSynchronize());mc(mcMemcpy(v.data(),dev,count*sizeof(float),mcMemcpyDeviceToHost));
    int bad=0; for(float x:v) bad+=x!=world*(world+1)/2;
    std::printf("VERIFY {\"rank\":%d,\"world\":%d,\"bytes\":%zu,\"expected\":%d,\"mismatches\":%d}\n",rank,world,count*sizeof(float),world*(world+1)/2,bad);
    cl(mcclCommDestroy(comm));mc(mcFree(dev));return bad?5:0;
}
