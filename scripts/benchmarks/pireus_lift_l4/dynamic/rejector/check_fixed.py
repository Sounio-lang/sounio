"""Compare F8 against panel 3 scores from the original probe executable."""
import csv
from pathlib import Path


def scores(file, probe):
    result = {}
    with Path(file).open() as f:
        for row in csv.reader(f):
            policy, arm = divmod(int(row[2]), 64)
            if policy == probe:
                key = (arm, int(row[3]))
                assert key not in result
                # Ignore config, audit-derived hashes and action strings.
                # Fresh selections now have a distinct diagnostic code.
                result[key] = row[:2] + row[3:48] + row[54:60]
    assert len(result) == 2024
    return result


assert scores('baseline.csv', 8) == scores('1.csv', 63)
print('FIXED8_PASS 2024')
