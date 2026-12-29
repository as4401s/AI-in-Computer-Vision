// splat.cpp : a small tile rasteriser for Gaussian splats on the processor, with gradients.
#include <vector>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <omp.h>
static inline float fexp(float x){ // exp for x in [-20,0]
  x = x < -20.f ? -20.f : x; float t = x*1.44269504f; float f = floorf(t); float r = t-f; int i=(int)f;
  float p = 1.f + r*(0.693147182f + r*(0.240226507f + r*(0.0555041087f + r*(0.00961812911f + r*0.00133335581f))));
  union{int i; float f;} u; u.i=(i+127)<<23; return p*u.f; }
struct Tiles{ int W,H,tw,th; std::vector<int> start; std::vector<int> item; std::vector<int> used; };
static const int S=16;
static void bin(Tiles&t,int n,const float*u,const float*v,const float*rx,const float*ry){
  t.tw=(t.W+S-1)/S; t.th=(t.H+S-1)/S; int N=t.tw*t.th; t.start.assign(N+1,0); std::vector<int> c(N,0);
  auto range=[&](int i,int&a,int&b,int&c0,int&d){ a=std::max(0,(int)floorf((u[i]-rx[i])/S)); b=std::min(t.tw-1,(int)floorf((u[i]+rx[i])/S)); c0=std::max(0,(int)floorf((v[i]-ry[i])/S)); d=std::min(t.th-1,(int)floorf((v[i]+ry[i])/S)); };
  for(int i=0;i<n;i++){ int a,b,p,q; range(i,a,b,p,q); for(int y=p;y<=q;y++)for(int x=a;x<=b;x++) c[y*t.tw+x]++; }
  for(int k=0;k<N;k++) t.start[k+1]=t.start[k]+c[k]; t.item.resize(t.start[N]); std::vector<int> w(t.start.begin(),t.start.end()-1);
  for(int i=0;i<n;i++){ int a,b,p,q; range(i,a,b,p,q); for(int y=p;y<=q;y++)for(int x=a;x<=b;x++) t.item[w[y*t.tw+x]++]=i; }
  t.used.assign(N,0);
}
static Tiles T;   // one picture at a time
extern "C" {
void set_threads(int k){ omp_set_num_threads(k); }
// all arrays are sorted from front to back. F = colours per Gaussian (3, or 4 with depth)
long render(int n,int W,int H,int F,const float*u,const float*v,const float*A,const float*B,const float*C,const float*rx,const float*ry,const float*op,const float*col,float*img,float*rest){
  T.W=W;T.H=H; bin(T,n,u,v,rx,ry); int N=T.tw*T.th;
  #pragma omp parallel for schedule(dynamic,8)
  for(int k=0;k<N;k++){ int x0=(k%T.tw)*S,y0=(k/T.tw)*S,x1=std::min(W,x0+S),y1=std::min(H,y0+S); float tr[S*S]; float c[8][S*S]; for(int i=0;i<S*S;i++)tr[i]=1; for(int f=0;f<F;f++)memset(c[f],0,sizeof(c[f]));
    int e=T.start[k+1],s=T.start[k]; int z=s;
    for(;z<e;z++){ int i=T.item[z]; int a=std::max(x0,(int)ceilf(u[i]-rx[i]-.5f)),b=std::min(x1-1,(int)floorf(u[i]+rx[i]-.5f)),p=std::max(y0,(int)ceilf(v[i]-ry[i]-.5f)),q=std::min(y1-1,(int)floorf(v[i]+ry[i]-.5f));
      float Ai=A[i],Bi=2*B[i],Ci=C[i],o=op[i]; const float*ci=col+(size_t)i*F;
      for(int y=p;y<=q;y++){ float dy=y+.5f-v[i],e0=Ci*dy*dy,e1=Bi*dy; float*t=tr+(y-y0)*S; float al[S];
        #pragma omp simd
        for(int x=a;x<=b;x++){ float dx=x+.5f-u[i]; float w=fexp(-.5f*(Ai*dx*dx+e1*dx+e0)); float g=o*w; g=g>.9995f?.9995f:g; al[x-x0]=t[x-x0]*g; t[x-x0]*=1-g; }
        for(int f=0;f<F;f++){ float*cc=c[f]+(y-y0)*S,cf=ci[f]; 
          #pragma omp simd
          for(int x=a;x<=b;x++) cc[x-x0]+=al[x-x0]*cf; } }
      if(((z-s)&15)==15){ float m=0; for(int y=0;y<y1-y0;y++)for(int x=0;x<x1-x0;x++) m=std::max(m,tr[y*S+x]); if(m<1e-3f){z++;break;} } }
    T.used[k]=z-s;
    for(int y=y0;y<y1;y++)for(int x=x0;x<x1;x++){ int q=(y-y0)*S+x-x0; for(int f=0;f<F;f++) img[((size_t)y*W+x)*F+f]=c[f][q]; rest[(size_t)y*W+x]=tr[q]; } }
  long tot=0; for(int k=0;k<N;k++) tot+=T.used[k]; return tot; }
// g = dLoss/dimage (H,W,F), gr = dLoss/drest (H,W). Adds the gradients of all numbers of all Gaussians.
void backward(int n,int W,int H,int F,const float*u,const float*v,const float*A,const float*B,const float*C,const float*rx,const float*ry,const float*op,const float*col,const float*rest,const float*g,const float*gr,
   float*gu,float*gv,float*gA,float*gB,float*gC,float*go,float*gc){
  int N=T.tw*T.th; int K=omp_get_max_threads(); std::vector<std::vector<float>> buf(K);
  #pragma omp parallel
  { int me=omp_get_thread_num(); auto&G=buf[me]; int D=6+F; G.assign((size_t)n*D,0.f);
    #pragma omp for schedule(dynamic,8)
    for(int k=0;k<N;k++){ int x0=(k%T.tw)*S,y0=(k/T.tw)*S,x1=std::min(W,x0+S),y1=std::min(H,y0+S); float tr[S*S]; float bk[8][S*S],gg[8][S*S],gR[S*S]; memset(bk,0,sizeof bk); memset(gg,0,sizeof gg);
      // R(rest) behind: d rest / d a_i = -T_i * prod_{j>i}(1-a_j); keep pb = product of what is behind
      float pb[S*S]; for(int i=0;i<S*S;i++)pb[i]=1;
      for(int y=y0;y<y1;y++)for(int x=x0;x<x1;x++){ int q=(y-y0)*S+x-x0; tr[q]=rest[(size_t)y*W+x]; gR[q]=gr[(size_t)y*W+x]; for(int f=0;f<F;f++) gg[f][q]=g[((size_t)y*W+x)*F+f]; }
      int s=T.start[k];
      for(int z=s+T.used[k]-1;z>=s;z--){ int i=T.item[z]; int a=std::max(x0,(int)ceilf(u[i]-rx[i]-.5f)),b=std::min(x1-1,(int)floorf(u[i]+rx[i]-.5f)),p=std::max(y0,(int)ceilf(v[i]-ry[i]-.5f)),q=std::min(y1-1,(int)floorf(v[i]+ry[i]-.5f));
        float Ai=A[i],Bi=2*B[i],Ci=C[i],o=op[i]; const float*ci=col+(size_t)i*F; float su=0,sv=0,sA=0,sB=0,sC=0,so=0,sc[8]={0};
        for(int y=p;y<=q;y++){ float dy=y+.5f-v[i],e0=Ci*dy*dy,e1=Bi*dy; int r=(y-y0)*S-x0; float al[S],da[S],ww[S];
          #pragma omp simd
          for(int x=a;x<=b;x++){ float dx=x+.5f-u[i]; float w=fexp(-.5f*(Ai*dx*dx+e1*dx+e0)); float h=o*w; h=h>.9995f?.9995f:h; ww[x-x0]=w; al[x-x0]=h; tr[r+x]/=(1-h); da[x-x0]=-gR[r+x]*pb[r+x]; }
          for(int f=0;f<F;f++){ float cf=ci[f],sf=0; 
            #pragma omp simd reduction(+:sf)
            for(int x=a;x<=b;x++){ float G1=gg[f][r+x],h=al[x-x0]; da[x-x0]+=G1*(cf-bk[f][r+x]); sf+=G1*tr[r+x]*h; bk[f][r+x]=h*cf+(1-h)*bk[f][r+x]; } sc[f]+=sf; }
          #pragma omp simd reduction(+:su,sv,sA,sB,sC,so)
          for(int x=a;x<=b;x++){ float dx=x+.5f-u[i],h=al[x-x0]; float d=da[x-x0]*tr[r+x]; so+=d*ww[x-x0]; float dq=-.5f*d*h; su-=dq*(2*Ai*dx+Bi*dy); sv-=dq*(Bi*dx+2*Ci*dy); sA+=dq*dx*dx; sB+=dq*2*dx*dy; sC+=dq*dy*dy; pb[r+x]*=1-h; } }
        float*Q=&G[(size_t)i*D]; Q[0]+=su;Q[1]+=sv;Q[2]+=sA;Q[3]+=sB;Q[4]+=sC;Q[5]+=so; for(int f=0;f<F;f++)Q[6+f]+=sc[f]; } }
  }
  int D=6+F;
  #pragma omp parallel for
  for(int i=0;i<n;i++){ float q[14]={0}; for(int t=0;t<K;t++) if(!buf[t].empty()) for(int d=0;d<D;d++) q[d]+=buf[t][(size_t)i*D+d]; gu[i]=q[0];gv[i]=q[1];gA[i]=q[2];gB[i]=q[3];gC[i]=q[4];go[i]=q[5]; for(int f=0;f<F;f++) gc[(size_t)i*F+f]=q[6+f]; }
}
}
