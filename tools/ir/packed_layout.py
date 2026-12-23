"""HR11.7 logical 64-bit RAM layout. No assumption about physical RAM primitives."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Layout:
    width: int
    count: int

    def __post_init__(self):
        if not 0 <= self.width <= 64 or self.count < 0 or self.width * self.count >= 1 << 63:
            raise ValueError("invalid record buffer dimensions")

    @property
    def words(self):
        return (self.width * self.count + 63) // 64

    def access(self, index):
        """Ordered (bank, row, write enable mask) tuples for a read-modify-write."""
        if not 0 <= index < self.count:
            raise IndexError(index)
        first, offset = divmod(index * self.width, 64)
        field = ((1 << self.width) - 1) << offset
        lanes = []
        while field:
            lanes.append((first & 1, first >> 1, field & ((1 << 64) - 1)))
            first += 1
            field >>= 64
        return lanes

    def plan(self):
        return dict(record_bits=self.width, records=self.count, words=self.words,
                    even_depth=(self.words + 1) // 2, odd_depth=self.words // 2,
                    word_bits=64, padding_bits=self.words * 64 - self.width * self.count)

    def banked_sounio(self):
        """Sequential reference for BRAM/URAM scheduling with generated put/get."""
        if not self.words:
            return """
fn store_record(i: i64, tag: i64) with Mut, Panic { }
fn load_record(i: i64) -> i64 with Mut, Panic { 0 }
"""
        plan = self.plan()
        storage = f"var EVEN: [i64; {plan['even_depth']}] = [0; {plan['even_depth']}]"
        fetch, commit = "EVEN[0]", "EVEN[0] = value"
        if plan["odd_depth"]:
            storage += f"\nvar ODD: [i64; {plan['odd_depth']}] = [0; {plan['odd_depth']}]"
            fetch = "if (j & 1) == 0 { return EVEN[j >> 1] }\n    ODD[j >> 1]"
            commit = "if (j & 1) == 0 { EVEN[j >> 1] = value } else { ODD[j >> 1] = value }"
        address = f"""let pos = i * {self.width}
    let j = pos >> 6
    let off = pos & 63
    var hi: i64 = 0
    if off + {self.width} > 64 {{ hi = read_word(j + 1) }}"""
        return f"""{storage}
fn read_word(j: i64) -> i64 with Mut, Panic {{
    {fetch}
}}
fn write_word(j: i64, value: i64) with Mut, Panic {{
    {commit}
}}
fn store_record(i: i64, tag: i64) with Mut, Panic {{
    {address}
    let pair = put(read_word(j), hi, off, tag)
    write_word(j, pair.0)
    if off + {self.width} > 64 {{ write_word(j + 1, pair.1) }}
}}
fn load_record(i: i64) -> i64 with Mut, Panic {{
    {address}
    get(read_word(j), hi, off)
}}
"""


if __name__ == "__main__":
    import argparse
    import json

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("width", type=int)
    cli.add_argument("count", type=int)
    cli.add_argument("--sounio", action="store_true")
    args = cli.parse_args()
    layout = Layout(args.width, args.count)
    print(layout.banked_sounio() if args.sounio else json.dumps(layout.plan()))
