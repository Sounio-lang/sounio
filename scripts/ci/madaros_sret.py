"""Exercise Madaros against the computed SRET oracle without a bootstrap compiler."""
from sret_differential import main


if __name__ == "__main__":
    main(differential=False)
