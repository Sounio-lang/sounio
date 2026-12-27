// A transport for the Sounio instrument. Report only normal exit status on
// descriptor 3. Exec errors, wait errors, deadlines and signals censor a run.
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <sys/wait.h>
#include <unistd.h>
int main(int argc, char** argv) {
    if (argc < 2) return 2;
    auto child = fork();
    if (child < 0) return 2;
    if (child == 0) {
        close(3);
        alarm(90);
        execv(argv[1], argv + 1);
        perror("execv");
        // Distinguish a failed launch from every normal application status.
        abort();
    }
    int status;
    while (waitpid(child, &status, 0) < 0) if (errno != EINTR) return 2;
    if (!WIFEXITED(status)) return 2;
    return dprintf(3, "%d\n", WEXITSTATUS(status)) > 0 ? 0 : 2;
}
