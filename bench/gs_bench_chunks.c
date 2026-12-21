// Encode benchmark over many distinct chunks (realistic small requests) with a token-stream checksum.
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#  define _POSIX_C_SOURCE 200809L
#endif
#if !defined(__x86_64__)
#  define __rdtsc() 0ull
#else
#  include <x86intrin.h>
#endif
#include "greedyspeedy.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(_WIN32)
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#else
#  include <time.h>
#endif

static double now_ns(void){
#if defined(_WIN32)
    LARGE_INTEGER f, q;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&q);
    return (double)q.QuadPart * 1e9 / (double)f.QuadPart;
#else
    struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e9+t.tv_nsec;
#endif
}
static uint8_t *rf(const char *p, size_t *n){
    FILE *f=fopen(p,"rb"); if(!f) return NULL; fseek(f,0,SEEK_END); long l=ftell(f); fseek(f,0,SEEK_SET);
    if(l<0){fclose(f);return NULL;}
    uint8_t *b=malloc(l?l:1);
    if(!b){fclose(f);return NULL;}
    if(fread(b,1,(size_t)l,f)!=(size_t)l){fclose(f);free(b);return NULL;}
    fclose(f); *n=(size_t)l; return b; }
static uint64_t fnv(uint64_t h,const uint16_t*t,size_t n){ for(size_t i=0;i<n;i++){ h^=t[i]; h*=1099511628211ull; } return h; }

int main(int argc,char**argv){
    if(argc<5){fprintf(stderr,"usage: %s dict input chunk(0=whole) rounds [min_ms_per_round] [label]\n",argv[0]);return 2;}
    size_t dl,il; uint8_t*db=rf(argv[1],&dl),*ib=rf(argv[2],&il);
    if(!db||!ib){fprintf(stderr,"read fail\n");return 1;}
    size_t chunk=strtoull(argv[3],0,10); int rounds=atoi(argv[4]);
    double min_ms = argc>5? atof(argv[5]) : 150.0;
    gs_dict*d=NULL; if(gs_dict_from_bytes(db,dl,&d)!=GS_OK){fprintf(stderr,"%s\n",gs_last_error());return 1;}
    uint16_t*tok=malloc(2*(il+64)); if(!chunk||chunk>il) chunk=il;
    size_t nchunks=(il+chunk-1)/chunk;
    // calibrate TSC
    double t0=now_ns(); unsigned long long c0=__rdtsc(); while(now_ns()-t0<50e6){} 
    double ghz=(double)(__rdtsc()-c0)/(now_ns()-t0);
    // correctness pass: checksum of the exact token stream (per-chunk, in order)
    uint64_t h=1469598103934665603ull; size_t total_tok=0;
    for(size_t c=0;c<nchunks;c++){ size_t off=c*chunk, len=(off+chunk<=il)?chunk:il-off, n=0;
        if(gs_encode_u16(d,ib+off,len,NULL,tok,len,&n)!=GS_OK){fprintf(stderr,"enc fail\n");return 1;}
        h=fnv(h,tok,n); h^=n; h*=1099511628211ull; total_tok+=n; }
    // timing: best of `rounds`, each round repeats the full pass until >= min_ms
    double best=1e300;
    for(int r=0;r<rounds;r++){
        size_t reps=0; double s=now_ns(), e;
        do{ for(size_t c=0;c<nchunks;c++){ size_t off=c*chunk, len=(off+chunk<=il)?chunk:il-off, n=0;
                gs_encode_u16(d,ib+off,len,NULL,tok,len,&n);} reps++; e=now_ns(); } while(e-s<min_ms*1e6);
        double npb=(e-s)/((double)reps*il); if(npb<best) best=npb; }
    printf("%-9s tokens=%zu hash=%016llx  %.4f ns/B  %7.1f MB/s  %.2f cyc/B (tsc %.2f GHz)\n",
        argc>6?argv[6]:"", total_tok,(unsigned long long)h,best,1000.0/best,best*ghz,ghz);
    return 0;
}
