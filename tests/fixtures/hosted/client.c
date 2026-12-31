extern long answer(long);
extern double blend(double, long, double);

int main(void) {
    if (answer(39) != 42) return 1;
    if (blend(1.25, 4, 2.5) != 7.75) return 2;
    return 0;
}
