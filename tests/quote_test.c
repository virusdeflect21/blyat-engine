// Reads one argument per stdin line and prints the Windows command line the launcher would build.
// tests/test_engine.py parses it back with the Microsoft C runtime rules and compares.
#define BLYAT_NO_MAIN
#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wunused-function"
#elif defined(_MSC_VER)
#pragma warning(disable : 4505)
#endif
#include "../src/blyat.c"

int main(void) {
    static char lines[64][4096];
    char *args[64];
    size_t count = 0;
    while (count < 64 && fgets(lines[count], sizeof(lines[count]), stdin)) {
        lines[count][strcspn(lines[count], "\r\n")] = '\0';
        args[count] = lines[count];
        ++count;
    }
    char *line = command_line(args, count);
    fputs(line, stdout);
    free(line);
    return 0;
}
