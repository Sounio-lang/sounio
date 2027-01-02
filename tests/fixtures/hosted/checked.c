#include <limits.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

extern int quotient(int, int), checked(int, int), diff(int, int), times(int, int);
extern long ninth(long,long,long,long,long,long,long,long,long);
extern double mixed(double,long,double,long,double,long,double,long,double,long,
                    double,long,long,double,double,double,long,long);

static int traps(int (*op)(int, int), int x, int y) {
    pid_t child = fork();
    if (child < 0) return 0;
    if (child == 0) {
        op(x, y);
        _exit(1);
    }
    int status;
    return waitpid(child, &status, 0) == child &&
           WIFSIGNALED(status) && WTERMSIG(status) == SIGTRAP;
}

int main(void) {
    if (checked(-20,62) != 42 || diff(-3,-10) != 7 || times(-7,6) != -42) return 1;
    if (checked(INT_MAX,0) != INT_MAX || diff(INT_MIN,0) != INT_MIN) return 2;
    if (ninth(1,2,3,4,5,6,7,8,9) != 126) return 3;
    if (mixed(1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16.25,17,18) != 223.5) return 4;
    if (!traps(checked,INT_MAX,1) || !traps(diff,INT_MIN,1) ||
        !traps(times,65536,65536)) return 5;
    if (quotient(-42,6) != -7 || !traps(quotient,1,0) || !traps(quotient,INT_MIN,-1)) return 6;
    return 0;
}
