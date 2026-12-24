// Single Linux shared-memory decision per arrival. One writer per candidate.
#define _GNU_SOURCE
#include <stdatomic.h>
#include <limits.h>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <errno.h>
#include <time.h>
#include <float.h>
#include <stdint.h>
typedef struct {double delay; uint32_t load,hit; double soc,priority,donor;} Row;
typedef struct { _Atomic int count,gen; int winner,cursor,screened,source; double weights[4]; double floor; int rr; unsigned char turn[16]; } Board;
_Static_assert(sizeof(Board)<128 && sizeof(Row)==40,"ABI");
void configure(Board *p, double a, double b, double c, double d, double floor, int rr){
    p->weights[0]=a;p->weights[1]=b;p->weights[2]=c;p->weights[3]=d;p->floor=floor;p->rr=rr;
}
int arrive(Board *p,int width,int prompt){
    int gen=atomic_load(&p->gen);
    if (atomic_fetch_add(&p->count,1)+1==width) {
        Row *x=(Row*)((char*)p+128);
        double mind=DBL_MAX,score=-1.0;
        int choice=-1;
        for(int i=0;i<128;i++){
            if(p->floor>=0 && x[i].soc<=p->floor){p->screened++;continue;}
            if (x[i].delay<mind)mind=x[i].delay;
        }
        if(p->rr){
            for(int j=0;j<128;j++){
                int i=p->cursor;p->cursor=(i+1)%128;
                if(p->floor<0 || x[i].soc>p->floor){choice=i;break;}
            }
        } else for(int i=0;i<128;i++){
            if(p->floor>=0 && x[i].soc<=p->floor)continue;
            double v=p->weights[0]*(mind/x[i].delay)+p->weights[1]*(1.0/(1.0+x[i].load/64.0))
                 +p->weights[2]*x[i].priority+p->weights[3]*((double)x[i].hit/prompt);
            if (v>score || (v==score && x[i].delay<x[choice].delay)){choice=i;score=v;}
        }
        p->winner=choice;
        p->source=-1;
        if(choice>=0 && !x[choice].hit){
            double best_tokens=0;
            for(int i=0;i<128;i++) if(i!=choice && x[i].donor>best_tokens){
                best_tokens=x[i].donor;p->source=i;
            }
        }
        atomic_store(&p->count,0);
        atomic_store(&p->gen,gen+1);
        syscall(SYS_futex,&p->gen,FUTEX_WAKE,INT_MAX,0,0,0);
    } else {
        const struct timespec deadline={300,0};
        while(atomic_load(&p->gen)==gen){
            if(syscall(SYS_futex,&p->gen,FUTEX_WAIT,gen,&deadline,0,0)<0 && errno==ETIMEDOUT)return -2;
        }
    }
    return p->winner;
}
int screened(Board*p){return p->screened;}


int donor(Board*p){return p->source;}
