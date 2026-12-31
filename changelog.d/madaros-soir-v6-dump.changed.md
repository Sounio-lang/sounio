Madaros `--ir-dump` now reports the sectioned SOIR v6 image size and can write
the image with `-o FILE`. It uses the same bounded function and string profile
as `--ir-roundtrip` and refuses unsupported IR before opening the output file.
