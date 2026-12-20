#include "../backend/cuda/cuda_kernels.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace osmium::cuda_backend;

static void require(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
static bool near(float a,float b,float tol=2e-4f){return std::fabs(a-b)<=tol*(1.0f+std::fabs(b));}
static void upload(void* d,const void* h,std::size_t n){copy_host_to_device(d,h,n);synchronize();}
static void download(void* h,const void* d,std::size_t n){copy_device_to_host(h,d,n);synchronize();}

int main(){
    if(!available()){std::cout<<"SKIP: CUDA runtime found but no CUDA device available; no GPU tests executed.\n";return 0;}
    try {
        // Elementwise, scalar and unary.
        const std::size_t n=10;
        std::vector<float>a(n),b(n),out(n),host(n);
        for(std::size_t i=0;i<n;++i){a[i]=float(i)-4.0f;b[i]=float(i)*0.25f;}
        void *da=allocate(n*sizeof(float)),*db=allocate(n*sizeof(float)),*dy=allocate(n*sizeof(float));
        upload(da,a.data(),n*sizeof(float));upload(db,b.data(),n*sizeof(float));
        binary(static_cast<float*>(da),static_cast<float*>(db),static_cast<float*>(dy),n,'+');download(out.data(),dy,n*sizeof(float));
        for(std::size_t i=0;i<n;++i)require(near(out[i],a[i]+b[i]),"binary add mismatch");
        binary(static_cast<float*>(da),static_cast<float*>(db),static_cast<float*>(dy),n,'-');download(out.data(),dy,n*sizeof(float));
        for(std::size_t i=0;i<n;++i)require(near(out[i],a[i]-b[i]),"binary subtract mismatch");
        binary(static_cast<float*>(da),static_cast<float*>(db),static_cast<float*>(dy),n,'*');download(out.data(),dy,n*sizeof(float));
        for(std::size_t i=0;i<n;++i)require(near(out[i],a[i]*b[i]),"binary multiply mismatch");
        scalar(static_cast<float*>(da),2.0f,static_cast<float*>(dy),n,'+');download(out.data(),dy,n*sizeof(float));
        for(std::size_t i=0;i<n;++i)require(near(out[i],a[i]+2.0f),"scalar add mismatch");
        scalar(static_cast<float*>(da),2.0f,static_cast<float*>(dy),n,'*');download(out.data(),dy,n*sizeof(float));
        for(std::size_t i=0;i<n;++i)require(near(out[i],a[i]*2.0f),"scalar multiply mismatch");
        unary(static_cast<float*>(da),static_cast<float*>(dy),n,UnaryOp::RELU);download(out.data(),dy,n*sizeof(float));
        for(std::size_t i=0;i<n;++i)require(near(out[i],std::max(0.0f,a[i])),"relu mismatch");
        unary(static_cast<float*>(da),static_cast<float*>(dy),n,UnaryOp::SIGMOID);download(out.data(),dy,n*sizeof(float));
        for(std::size_t i=0;i<n;++i)require(near(out[i],1.0f/(1.0f+std::exp(-a[i]))),"sigmoid mismatch");
        unary(static_cast<float*>(da),static_cast<float*>(dy),n,UnaryOp::TANH);download(out.data(),dy,n*sizeof(float));
        for(std::size_t i=0;i<n;++i)require(near(out[i],std::tanh(a[i])),"tanh mismatch");
        unary(static_cast<float*>(da),static_cast<float*>(dy),n,UnaryOp::EXP);download(out.data(),dy,n*sizeof(float));
        for(std::size_t i=0;i<n;++i)require(near(out[i],std::exp(a[i]),5e-4f),"exp mismatch");
        scalar(static_cast<float*>(da),6.0f,static_cast<float*>(dy),n,'+');
        unary(static_cast<float*>(dy),static_cast<float*>(dy),n,UnaryOp::LOG);download(out.data(),dy,n*sizeof(float));
        for(std::size_t i=0;i<n;++i)require(near(out[i],std::log(a[i]+6.0f)),"log mismatch");
        void* ds=allocate(sizeof(float));reduce_sum(static_cast<float*>(da),static_cast<float*>(ds),n);float sum=0;download(&sum,ds,sizeof(float));
        float expected=0;for(float v:a)expected+=v;require(near(sum,expected),"sum mismatch");
        reduce_mean(static_cast<float*>(da),static_cast<float*>(ds),n);download(&sum,ds,sizeof(float));require(near(sum,expected/n),"mean mismatch");
        deallocate(da);deallocate(db);deallocate(dy);deallocate(ds);

        // Matmul CPU parity.
        const std::size_t m=3,k=5,cols=4;
        std::vector<float>ma(m*k),mb(k*cols),mc(m*cols),ref(m*cols,0.0f);
        for(std::size_t i=0;i<ma.size();++i)ma[i]=float(int(i%7)-3)*0.2f;
        for(std::size_t i=0;i<mb.size();++i)mb[i]=float(int(i%5)-2)*0.15f;
        for(std::size_t i=0;i<m;++i)for(std::size_t j=0;j<cols;++j)for(std::size_t q=0;q<k;++q)ref[i*cols+j]+=ma[i*k+q]*mb[q*cols+j];
        void *dma=allocate(ma.size()*4),*dmb=allocate(mb.size()*4),*dmc=allocate(mc.size()*4);
        upload(dma,ma.data(),ma.size()*4);upload(dmb,mb.data(),mb.size()*4);
        matmul(static_cast<float*>(dma),static_cast<float*>(dmb),static_cast<float*>(dmc),m,k,cols);download(mc.data(),dmc,mc.size()*4);
        for(std::size_t i=0;i<mc.size();++i)require(near(mc[i],ref[i]),"matmul mismatch");
        deallocate(dma);deallocate(dmb);deallocate(dmc);

        // Row softmax sums and cross entropy against CPU reference.
        const std::size_t rows=2,vocab=3;
        std::vector<float>logits={1.0f,2.0f,3.0f,-1.0f,0.5f,0.25f},probs(6);
        int labels[2]={2,1};
        void *dl=allocate(6*4),*dp=allocate(6*4),*dt=allocate(2*sizeof(int)),*dce=allocate(4),*scratch=allocate(2*4);
        upload(dl,logits.data(),6*4);upload(dt,labels,sizeof(labels));
        softmax_rows(static_cast<float*>(dl),static_cast<float*>(dp),rows,vocab);download(probs.data(),dp,6*4);
        for(std::size_t r=0;r<rows;++r){float ps=0;for(std::size_t c=0;c<vocab;++c)ps+=probs[r*vocab+c];require(near(ps,1.0f),"softmax row sum mismatch");}
        cross_entropy_indices(static_cast<float*>(dl),static_cast<int*>(dt),static_cast<float*>(dce),static_cast<float*>(scratch),rows,vocab);
        float ce=0;download(&ce,dce,4);
        float refce=0;for(std::size_t r=0;r<rows;++r){float mx=-1e30f;for(std::size_t c=0;c<vocab;++c)mx=std::max(mx,logits[r*vocab+c]);float ss=0;for(std::size_t c=0;c<vocab;++c)ss+=std::exp(logits[r*vocab+c]-mx);refce+=std::log(ss)+mx-logits[r*vocab+labels[r]];}refce/=rows;
        require(near(ce,refce),"cross entropy mismatch");
        deallocate(dl);deallocate(dp);deallocate(dt);deallocate(dce);deallocate(scratch);

        // RMSNorm and embedding test a shape with a non-power-of-two feature size.
        float hx[6]={1,2,3,4,5,6},hw[3]={1,0.5f,2},hy[6];
        int ids[2]={1,0};float emb[6];float table[6]={1,2,3,4,5,6};
        void *dx=allocate(sizeof(hx)),*dw=allocate(sizeof(hw)),*dout=allocate(sizeof(hy)),*dids=allocate(sizeof(ids)),*dtable=allocate(sizeof(table));
        upload(dx,hx,sizeof(hx));upload(dw,hw,sizeof(hw));
        rms_norm(static_cast<float*>(dx),static_cast<float*>(dw),static_cast<float*>(dout),2,3,1e-5f);download(hy,dout,sizeof(hy));
        for(int r=0;r<2;++r){float ss=0;for(int c=0;c<3;++c)ss+=hx[r*3+c]*hx[r*3+c];float inv=1/std::sqrt(ss/3+1e-5f);for(int c=0;c<3;++c)require(near(hy[r*3+c],hx[r*3+c]*inv*hw[c]),"rmsnorm mismatch");}
        upload(dids,ids,sizeof(ids));upload(dtable,table,sizeof(table));
        embedding(static_cast<float*>(dtable),static_cast<int*>(dids),static_cast<float*>(dout),2,2,3);download(emb,dout,sizeof(emb));
        for(int i=0;i<3;++i){require(near(emb[i],table[3+i]),"embedding row 1 mismatch");require(near(emb[3+i],table[i]),"embedding row 0 mismatch");}
        deallocate(dx);deallocate(dw);deallocate(dout);deallocate(dids);deallocate(dtable);

        // Reference attention parity, [B=1,H=1,S=3,D=2].
        const std::size_t seq=3,dim=2; float hq[6]={0.1f,0.2f,0.3f,-0.2f,0.4f,0.1f};
        float hk[6]={0.2f,-0.1f,0.5f,0.3f,-0.3f,0.2f};float hv[6]={1,2,3,4,5,6};float hout[6];
        void *dq=allocate(sizeof(hq)),*dk=allocate(sizeof(hk)),*dv=allocate(sizeof(hv)),*do_=allocate(sizeof(hout));
        upload(dq,hq,sizeof(hq));upload(dk,hk,sizeof(hk));upload(dv,hv,sizeof(hv));
        attention_forward(static_cast<float*>(dq),static_cast<float*>(dk),static_cast<float*>(dv),static_cast<float*>(do_),1,1,seq,dim);
        download(hout,do_,sizeof(hout));
        for(std::size_t i=0;i<seq;++i){float scores[3],mx=-1e30f;for(std::size_t j=0;j<seq;++j){scores[j]=0;for(std::size_t d=0;d<dim;++d)scores[j]+=hq[i*dim+d]*hk[j*dim+d];scores[j]/=std::sqrt(float(dim));mx=std::max(mx,scores[j]);}float den=0;for(float z:scores)den+=std::exp(z-mx);for(std::size_t d=0;d<dim;++d){float ref=0;for(std::size_t j=0;j<seq;++j)ref+=std::exp(scores[j]-mx)/den*hv[j*dim+d];require(near(hout[i*dim+d],ref),"attention mismatch");}}
        deallocate(dq);deallocate(dk);deallocate(dv);deallocate(do_);
        std::cout<<"PASS: CUDA allocation/copy, elementwise, unary, reduction, matmul, softmax, CE, RMSNorm, embedding, reference attention.\n";
        return 0;
    } catch(const std::exception&e){std::cerr<<"CUDA test failure: "<<e.what()<<"\n";return 1;}
}
