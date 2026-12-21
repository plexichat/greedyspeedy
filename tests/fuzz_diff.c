// Differential fuzzer: prints one hash line per case across every encode entry point.
// Build against two library versions and diff the output (see README, "Verifying changes").
#define _POSIX_C_SOURCE 200809L
#include "greedyspeedy.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static uint64_t rs = 88172645463325252ull;
static uint64_t rnd(void){ rs ^= rs<<13; rs ^= rs>>7; rs ^= rs<<17; return rs; }
static uint8_t *rf(const char *p, size_t *n){ FILE *f=fopen(p,"rb"); if(!f){perror(p);exit(3);} fseek(f,0,SEEK_END); long l=ftell(f); fseek(f,0,SEEK_SET); uint8_t*b=malloc(l?l:1); if(fread(b,1,l,f)!=(size_t)l)exit(3); fclose(f); *n=l; return b; }
static uint64_t H(uint64_t h,const void*p,size_t n){ const uint8_t*b=p; for(size_t i=0;i<n;i++){h^=b[i];h*=1099511628211ull;} return h; }
static uint8_t *gen(size_t len, int kind, const uint8_t *corp, size_t cl){
    uint8_t *b = malloc(len ? len : 1);            /* exact-size heap block: ASan flags any overread */
    switch (kind) {
    case 0: for(size_t i=0;i<len;i++) b[i]=(uint8_t)rnd(); break;                 /* binary */
    case 1: { size_t o = cl>len ? rnd()%(cl-len) : 0; memcpy(b, corp+o, len<cl?len:cl); } break; /* real text/code slice */
    case 2: memset(b, "a\0\xff "[rnd()&3], len); break;                           /* single-byte run */
    case 3: { int per=1+rnd()%7; uint8_t pat[8]; for(int i=0;i<8;i++) pat[i]=(uint8_t)rnd(); for(size_t i=0;i<len;i++) b[i]=pat[i%per]; } break; /* periodic */
    case 4: for(size_t i=0;i<len;i++) b[i]="ab \n"[rnd()&3]; break;               /* tiny alphabet */
    default: { size_t o = cl>len ? rnd()%(cl-len) : 0; for(size_t i=0;i<len;i++) b[i] = (rnd()%16==0)? (uint8_t)rnd() : corp[(o+i)%cl]; } break; /* corrupted text */
    }
    return b;
}
int main(int argc,char**argv){
    if(argc<5){fprintf(stderr,"usage: %s dict corpus ncases seed\n",argv[0]);return 2;}
    size_t dl,cl; uint8_t*db=rf(argv[1],&dl); uint8_t*corp=rf(argv[2],&cl); long ncases=atol(argv[3]); rs ^= (uint64_t)atol(argv[4])*0x9E3779B97F4A7C15ull;
    gs_dict*d=NULL; if(gs_dict_from_bytes(db,dl,&d)!=GS_OK){fprintf(stderr,"%s\n",gs_last_error());return 1;}
    static const size_t special[]={0,1,2,3,7,31,32,47,48,63,64,65,100,127,128,159,160,161,255,256,257,300,511,512,513,674,1000,1023,1024,2047,2048,2049,4096,4097,8191,16384,65535,65536,65537,100000,131072,200003};
    uint64_t all=1469598103934665603ull;
    for(long c=0;c<ncases;c++){
        size_t len = (c % 3 == 0) ? special[rnd()%(sizeof special/sizeof*special)] : (rnd()%4==0 ? rnd()%200000 : rnd()%6000);
        int kind = rnd()%6;
        uint8_t *in = gen(len, kind, corp, cl);
        uint64_t h=1469598103934665603ull;
        // 1) exact-size output buffer
        uint16_t *o1 = malloc(2*(len?len:1)); size_t n1=0;
        int r=gs_encode_u16(d,in,len,NULL,o1,len,&n1); h=H(h,&r,4); h=H(h,&n1,8); h=H(h,o1,n1*2);
        // 2) alloc API
        uint16_t *o2=NULL; size_t n2=0; r=gs_encode_u16_alloc(d,in,len,NULL,&o2,&n2); h=H(h,&n2,8); if(o2) h=H(h,o2,n2*2);
        // 3) fused encode+pack (auto mode) with odd-aligned internal body
        uint8_t *pk=NULL; size_t pl=0; r=gs_encode_pack_u16(d,in,len,NULL,0xff,&pk,&pl); h=H(h,&r,4); h=H(h,&pl,8); if(pk) h=H(h,pk,pl);
        // 4) roundtrip through decode
        if(o2 && n2){ uint8_t *dec=NULL; size_t dn=0; r=gs_decode_tokens(d,o2,n2,(int64_t)len,&dec,&dn); if(r!=GS_OK||dn!=len||memcmp(dec,in,len)){printf("ROUNDTRIP FAIL case %ld len %zu kind %d\n",c,len,kind);} free(dec); }
        // 5) output buffer smaller than input -> internal temp path
        if(len>8){ uint16_t *o3=malloc(2*len); size_t n3=0; size_t cap=len/2+1; r=gs_encode_u16(d,in,len,NULL,o3,cap,&n3); h=H(h,&r,4); if(r==GS_OK){h=H(h,&n3,8);h=H(h,o3,n3*2);} free(o3); }
        // 6) batched API with random unequal chunk lengths incl. zeros
        if(len>0){
            size_t nch=1+rnd()%12; gs_chunk ch[12]; size_t cnt[12]; size_t used=0;
            for(size_t k=0;k<nch;k++){ size_t cl2 = (rnd()%5==0)?0:(rnd()% (len/nch+2)); if(used+cl2>len) cl2=len-used; ch[k].data=in+used; ch[k].len=cl2; used+=cl2; }
            size_t cap = (rnd()&1) ? used+nch+8 : used+1;      /* sometimes too small for the lane path */
            uint16_t *ob=malloc(2*(cap?cap:1)); size_t on=0;
            r=gs_encode_u16_batched(d,ch,nch,NULL,ob,cap,&on,cnt,12); h=H(h,&r,4);
            if(r==GS_OK){ h=H(h,&on,8); h=H(h,cnt,nch*8); h=H(h,ob,on*2); }
            free(ob);
        }
        printf("%ld %zu %d %016llx\n",c,len,kind,(unsigned long long)h);
        all=H(all,&h,8);
        free(in);free(o1);free(o2);free(pk);
    }
    printf("ALL %016llx\n",(unsigned long long)all);
    return 0;
}
