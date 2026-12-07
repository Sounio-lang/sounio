#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/resource.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

int main(int argc, char **argv) {
  if (argc < 5) {
    std::fprintf(stderr, "usage: %s <label> <tsv_out> [--stdout FILE] [--stderr FILE] -- <cmd> [args...]\n", argv[0]);
    return 2;
  }

  const char *label = argv[1];
  const char *tsv_out = argv[2];
  const char *stdout_path = nullptr;
  const char *stderr_path = nullptr;
  int cmd_idx = -1;

  for (int i = 3; i < argc; ++i) {
    if (std::strcmp(argv[i], "--") == 0) {
      cmd_idx = i + 1;
      break;
    } else if (std::strcmp(argv[i], "--stdout") == 0 && i + 1 < argc) {
      stdout_path = argv[++i];
    } else if (std::strcmp(argv[i], "--stderr") == 0 && i + 1 < argc) {
      stderr_path = argv[++i];
    } else {
      std::fprintf(stderr, "unknown option: %s\n", argv[i]);
      return 2;
    }
  }

  if (cmd_idx < 0 || cmd_idx >= argc) {
    std::fprintf(stderr, "missing command after --\n");
    return 2;
  }

  auto t0 = std::chrono::steady_clock::now();
  pid_t pid = fork();
  if (pid < 0) {
    std::perror("fork");
    return 2;
  }

  if (pid == 0) {
    if (stdout_path) {
      int fd = open(stdout_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
      if (fd < 0) _exit(126);
      dup2(fd, STDOUT_FILENO);
      close(fd);
    }
    if (stderr_path) {
      int fd = open(stderr_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
      if (fd < 0) _exit(126);
      dup2(fd, STDERR_FILENO);
      close(fd);
    }
    execvp(argv[cmd_idx], &argv[cmd_idx]);
    std::perror("execvp");
    _exit(127);
  }

  int status = 0;
  struct rusage ru {};
  if (wait4(pid, &status, 0, &ru) < 0) {
    std::perror("wait4");
    return 2;
  }
  auto t1 = std::chrono::steady_clock::now();
  int64_t wall_us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
  int64_t wall_ms = wall_us / 1000;

  int rc = 128;
  if (WIFEXITED(status)) rc = WEXITSTATUS(status);
  else if (WIFSIGNALED(status)) rc = 128 + WTERMSIG(status);

  FILE *f = std::fopen(tsv_out, "a");
  if (!f) {
    std::perror("fopen tsv_out");
    return 2;
  }
  std::fprintf(f, "%s\t%d\t%lld\t%lld\t%ld\n",
               label, rc,
               static_cast<long long>(wall_ms),
               static_cast<long long>(wall_us),
               ru.ru_maxrss);
  std::fclose(f);
  return rc;
}
