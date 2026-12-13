#!/usr/bin/env python3
"""Build L2 with L1 and check emitted ELF bytes, native behavior, and refusals."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import struct
import subprocess
import tempfile

from l1_diff import MEMORY, MODEL, ROOT, SPOROS, build_l1, require, run


# The integrated first slice published this digest in PR #3941.
LEGACY_CORPUS_SHA256 = "f2e3ba18b4aa6da3ff9e54108f5b1a33e66548ad98d79f0a9adc857e3dda9e90"

EXPRESSION_CORPUS_SHA256 = "7525c5e57c2a75a423a23227ff92e5f01f72352eff139423e4cc14d7cc5d9320"
LOCALS_CORPUS_SHA256 = "d506592c364826f92ecffd06f0ec7b4b989872c0d24eeb3cbf5f7a135249a797"
IF_CORPUS_SHA256 = "10fe51bc5b455a1dbd0e85a9e7178b4beccb962f3ada52af0b0bb41a3fe95064"
FUNCTION_CORPUS_SHA256 = "cd364bcc5e4aea5a5305c7e4041e17b1f45c70fe7dc14cda4542774a63b7c236"
PARAMETER_CORPUS_SHA256 = "d5a2895e82d7059d6522104fea3109cbe393eefa40270cc47796ccf05c439593"
MUTABLE_CORPUS_SHA256 = "846bfcc2086718eb28a8534eb25d04e1b001a753a77a8f1cdf81749f996fa852"
LOOP_CORPUS_SHA256 = "fcd4792d4d99923f232e1524fa6d0ad59669ec7bd4a1fb7635f60bfbda3cccc1"
NEGATION_CORPUS_SHA256 = "ee184f8f438696d260a57d83f554a183362ecb5c403747876cc8f7e837c3db3d"
DIVISION_CORPUS_SHA256 = "40e4f3199e4ddc5be5a66591f7378903cca567b40e3bdcb36d085315f3e7337d"
LOOP_CONTROL_CORPUS_SHA256 = "6aa4809abd515503bd4ab76c79947487b3dc07eeff9d672a4f133cd287797639"
RETURN_CORPUS_SHA256 = "b60f72d8a6980495c4d59871afab69bd7f2d6fc8644f6baee976100e4a69ac90"
LOOP_IF_CORPUS_SHA256 = "12d685fdaa33ff8525b8c9ba93e0a283787dede2040fd2156120b6828e3a679b"
LOOP_ELSE_CORPUS_SHA256 = "0e070a67b202447d60a5aba115cf93456e3cf6cdb8deeda0fefc444cf74752e9"
LOOP_ELSE_IF_CORPUS_SHA256 = "5e093875ad16f8cf52ea619eb19fcbd3ccfacb7d73e4ddb918f3a4d78ca6a2ea"
EXPRESSION_ELSE_IF_CORPUS_SHA256 = "c97528d9488ac1c96ef3223593671af33c2c537fb2406f171dedd5d84830299b"
HEX_CORPUS_SHA256 = "50c5d83bdd3b33477bd485e2deb46878a8076ed6860cd728aaca7658f7f9bbf2"
BIN_OCT_CORPUS_SHA256 = "c4745b27a973f7d43f39514dd53cf4c92320c0628e90500398b9783c22bd508e"
DECIMAL_SEPARATOR_CORPUS_SHA256 = "d2bc0de72adca0cf05e3dce07d64f54f008965a6398c396b370e31f1c38d0330"
LINE_COMMENT_CORPUS_SHA256 = "10936b3d3194490a0be1b6a4d4dc7712ba9799605ec42e6e93457e38641feae9"
BLOCK_COMMENT_CORPUS_SHA256 = "f82381b84e93de3cf0a47be8956beddb904eaea01565415e4dde51b4a0be901b"
CONDITION_AND_CORPUS_SHA256 = "dc9b47baa7d60381e659919f98896efb675934c357ffe4502edd09572a610540"
GLOBAL_ARRAY_CORPUS_SHA256 = "99c5ab1673a3f4ba4a2dbb06b2a8887255eafd5571d63cb639a15bf3427af46d"
GLOBAL_INITIALIZER_CORPUS_SHA256 = "c05d7cca73deb772f18aa217bb7551293136f25de15d74f2ab5b7b57e0cba539"
INDEXED_STORE_CORPUS_SHA256 = "5304af6d2242b733c72933ddc394fc754725367b33d31ffc86db40894f79f14b"
UNIT_HELPER_CORPUS_SHA256 = "af15374e2c9071ee9f399354869e9103e377e769f5de9c170596bfb61698ff90"
BITWISE_CORPUS_SHA256 = "f74388b19a5f59331028158d8b63ae734e63df4eb29f74fe6e9b6360d62acab6"
BODY_IF_CORPUS_SHA256 = "55ae5316d7a4b2db08785312118491e14dca9e997d585d17c26eedb45c4b6adf"
SHIFT_CAST_CORPUS_SHA256 = "c330a1071065e2e66f0ce6288bea0941d6fed001a2a643d614b9ad5c83e43c1f"
BOOL_OR_CORPUS_SHA256 = "9d2c3a8d366abb778ae42acd479d8bd519276810a249041317615ac03eb94769"
BLOCK_LOCAL_CORPUS_SHA256 = "f78621bd808aab9af6aab101cb7762ed5aa7b199a3e511ccf7c934ada7e400de"
PRINT_NOT_CORPUS_SHA256 = "592e74fb46525dd2adbd7477a717f5f19a4dc948ed6ba963c6429e888cdcb70d"
FORWARD_CALL_CORPUS_SHA256 = "6a90c3f9ad9e398e90440b1b131d507b55e51d26cf779554ad835ba7507b8c82"
BOOL_COMPARISON_CORPUS_SHA256 = "d433b209b6f8f5521a7678492f9a6a3502562fb9bf81939623927a02533b749e"
STRING_PARAMETER_CORPUS_SHA256 = "e08ff20e3aaf464f4c1db88a8fdf055f2e9b97b518f49841cd40f2a35a732bd3"
HELPER_CAPACITY_CORPUS_SHA256 = "72c67a1fead4dd77393fdf3e0d9937dced06d42958bfad26aba1b262cc4f68a6"
PARAMETER_CAPACITY_CORPUS_SHA256 = "1c5ec5d5968db4a750d8653669f00dba57a5b42d4efec9694a601317adcb7b81"
F64_CORPUS_SHA256 = "f8e1e9dd300632adb3f91845e2e0b8b97573ae73a8dd8ee4cf369a52ab06943c"
BOOL_PARAMETER_CORPUS_SHA256 = "f17b2c7e7044014abd66c2f9caf0a971e45a67b5ac237c4cf110ec99e1811975"
PRINT_INT_CORPUS_SHA256 = "dd965918db80b5a8612b2c019aacaa77b60aba14f3aea3c7725366f869c84fec"
BOOL_LOCAL_CORPUS_SHA256 = "f8fd0f6975853b5cd9a8988b6629eb1d64c6c080b47ccdbd04d8f8b2ed85afe9"
BOOL_GROUP_CORPUS_SHA256 = "4fdba3c93b32272897d1d8a79672aa6e9e5cd0063f0e2dd93071d9e37a933e7c"
PRINT_CHAR_CORPUS_SHA256 = "0a547b4a1ccdb80e3bcfa44d60126667200719087263650b24110510e04f13b0"
ASSIGNMENT_SYNTAX_CORPUS_SHA256 = "5274324ecb100720f42ebbcf86a887dd9ee372b3c4d23ba58cff55607c9a4b71"
LARGE_ELF_CORPUS_SHA256 = "2ef58d9f35482182e36ad009208db50453140b70d62970e578503196ff71dab7"
FORWARD_GLOBAL_CORPUS_SHA256 = "cfc0e844030ee0471c1f2bcacf74fa4b74e288fad09db32cfed1af49af24e1fa"
DISCARD_CALL_CORPUS_SHA256 = "fac684f05df37d95a64ecbbcaf59cf772153f66e1d31f8245da68483633df555"
PRINT_STRING_CORPUS_SHA256 = "a7ff7b2239a0a292d36bf4fb1f87f028a4a364d264b6308df200cf4848650b35"
LOCAL_ARRAY_CORPUS_SHA256 = "90acb032daeb84e712334ffdadb6153b1d7d949823bc594c54567e0c80d8b2ba"
RADIX_MASK_CORPUS_SHA256 = "45fcff5ddc379c436a1725ae9d0c764e94a19081f04b2804c915ef7753dc87eb"
ADJACENT_CALL_CORPUS_SHA256 = "a7b8f5ea0e475ff99fc9976fc2ce3fe8b731598c6062a482f2c0d7d854999684"
F64_CONVERSION_CORPUS_SHA256 = "abc9e72e72ad2886a0f6da313335fff8ef6b64f54057915a1e2298fa46dfe46c"
BOOL_CAST_CORPUS_SHA256 = "42b81d4686a3327d80f0f21999e0c997ef9f0f517d11b5764e7c8296192a2b00"
STRING_VALUE_CORPUS_SHA256 = "86429ab974a0a09d936fa094b536766385fe8c05cb56358e281228b3d66f0cbe"
WRITE_FILE_CORPUS_SHA256 = "b74c01e29949f7011c349fcfcca46c8eae0f82d3e16fed12f511d69771bde243"
FILE_SIZE_CORPUS_SHA256 = "d3e31a18e89d4b863e3745c072bee43ec6064c009534542480ce269947a7606e"
READ_FILE_CORPUS_SHA256 = "5e4f1bea89fc0b368dc308759943e91da5b28f0ff5f29c88482a73d1059b6c34"
STRING_INDEX_CORPUS_SHA256 = "ad363432a7a2f698034c580e576ae4175c3e2e1eda440604da16a8420b7d95ef"
ARGV_CORPUS_SHA256 = "28ca47ee71a91f60f8b53e88d9b1e33f12073243f96f17c2f6c90018a063d78c"
EXHAUSTIVE_RETURN_CORPUS_SHA256 = "b846c87499d5d0b83f9c0aee6d59aa2df4ade2e28d91e0439d3b3d20ec4e9435"
GLOBALS_BASE = 0x500000
DIVISION_ZERO_MESSAGES = {"/": b"sounio: division by zero\n", "%": b"sounio: remainder by zero\n"}
MAX_HELPERS = 2048
MAX_PARAMETERS = 32
MAX_LOCALS = 256
MAX_NAME_BYTES = 64
MAX_PAREN_DEPTH = 256
LEGACY_CODE_BYTES = 65536
CODE_CAPACITY = 32 * 1024 * 1024


def elf_image(code, entry=0, *, globals_size=0, globals_base=GLOBALS_BASE):
    # ELF64 ET_EXEC, readable/executable code and optional zero-filled RW data.
    ident = bytes.fromhex("7f 45 4c 46 02 01 01") + bytes(9)
    base = 0x400000
    segment_count = 2 if globals_size else 1
    entry_offset = 64 + segment_count * 56
    header = struct.pack(
        "<16sHHIQQQIHHHHHH", ident, 2, 62, 1, base + entry_offset + entry,
        64, 0, 0, 64, 56, segment_count, 0, 0, 0,
    )
    size = entry_offset + len(code)
    segment = struct.pack("<IIQQQQQQ", 1, 5, 0, base, base, size, size, 4096)
    if globals_size:
        segment += struct.pack("<IIQQQQQQ", 1, 6, 0, globals_base, globals_base,
                               0, globals_size, 4096)
    return header + segment + code


def expected_elf(status, *, globals_size=0):
    code = bytes.fromhex("b8 3c 00 00 00 bf") + struct.pack("<I", status) + b"\x0f\x05"
    return elf_image(code, globals_size=globals_size)


def overflow_message(operator):
    return f"sounio: integer overflow (i64 {operator})\n".encode("ascii")


def expected_write_file_code(capacity):
    # Assembled independently with GNU as. Only the buffer capacity immediate varies.
    template = bytearray.fromhex(
        "41 59 41 58 5e 49 81 f9 10 32 54 76 0f 87 da 00 00 00 8b 0e 81 f9 ff 0f"
        "00 00 0f 87 cc 00 00 00 48 81 ec 00 10 00 00 48 83 c6 04 48 89 e7 fc 85"
        "c9 0f 84 0c 00 00 00 ac 84 c0 0f 84 a5 00 00 00 aa e2 f4 c6 07 00 48 89"
        "e7 be 41 02 00 00 ba a4 01 00 00 b8 02 00 00 00 0f 05 48 83 f8 fc 0f 84"
        "ef ff ff ff 48 81 c4 00 10 00 00 48 85 c0 0f 88 7f 00 00 00 48 89 c7 4c"
        "89 c6 4c 89 ca 48 85 d2 0f 84 2c 00 00 00 b8 01 00 00 00 0f 05 48 83 f8"
        "fc 0f 84 ef ff ff ff 48 85 c0 0f 88 21 00 00 00 0f 84 14 00 00 00 48 01"
        "c6 48 29 c2 0f 85 d4 ff ff ff 4d 89 c8 e9 0a 00 00 00 48 c7 c0 fb ff ff"
        "ff 49 89 c0 b8 03 00 00 00 0f 05 4d 85 c0 0f 88 09 00 00 00 48 85 c0 0f"
        "88 16 00 00 00 4c 89 c0 e9 0e 00 00 00 48 81 c4 00 10 00 00 48 c7 c0 ea"
        "ff ff ff 50"
    )
    struct.pack_into("<I", template, 8, capacity)
    return template


def expected_file_size_code(capacity=None):
    # GNU as encoding of the bounded path conversion and Linux x86-64 stat.
    if capacity is None:
        return bytes.fromhex(
            "5e 48 81 ec a0 10 00 00 8b 0e 81 f9 ff 0f 00 00 0f 87 5d 00 00 00 48 83 "
            "c6 04 48 8d bc 24 a0 00 00 00 fc 85 c9 0f 84 0c 00 00 00 ac 84 c0 0f 84 "
            "3f 00 00 00 aa e2 f4 c6 07 00 48 8d bc 24 a0 00 00 00 48 89 e6 b8 04 00 "
            "00 00 0f 05 48 85 c0 0f 88 1e 00 00 00 8b 44 24 18 25 00 f0 00 00 3d 00 "
            "40 00 00 0f 84 0a 00 00 00 48 8b 44 24 30 e9 07 00 00 00 48 c7 c0 ff ff "
            "ff ff 48 81 c4 a0 10 00 00 50 "
        )
    template = bytearray.fromhex(
        "5e 48 81 ec a0 00 00 00 48 89 f7 b9 10 32 54 76 31 c0 fc f2 ae 0f 85 34 "
        "00 00 00 48 89 f7 48 89 e6 b8 04 00 00 00 0f 05 48 85 c0 0f 88 1e 00 00 "
        "00 8b 44 24 18 25 00 f0 00 00 3d 00 40 00 00 0f 84 0a 00 00 00 48 8b 44 "
        "24 30 e9 07 00 00 00 48 c7 c0 ff ff ff ff 48 81 c4 a0 00 00 00 50 "
    )
    struct.pack_into("<I", template, 12, min(capacity, 4096))
    return template


def expected_read_file_code(capacity=None):
    # GNU as encodings for the string-path and array-path variants.
    if capacity is None:
        return bytes.fromhex(
            "5e 48 81 ec 00 10 00 00 8b 0e 81 f9 ff 0f 00 00 0f 87 56 01 00 00 48 83 "
            "c6 04 48 8d bc 24 00 00 00 00 fc 85 c9 0f 84 0c 00 00 00 ac 84 c0 0f 84 "
            "38 01 00 00 aa e2 f4 c6 07 00 48 8d bc 24 00 00 00 00 31 f6 b8 02 00 00 "
            "00 0f 05 48 83 f8 fc 0f 84 ed ff ff ff 48 81 c4 00 10 00 00 48 85 c0 0f "
            "88 0e 01 00 00 41 54 41 55 41 56 41 57 49 89 c4 41 bf 00 10 00 00 41 be "
            "04 00 00 00 31 ff 44 89 fe ba 03 00 00 00 41 ba 22 00 00 00 49 c7 c0 ff "
            "ff ff ff 45 31 c9 b8 09 00 00 00 0f 05 48 85 c0 0f 88 ba 00 00 00 49 89 "
            "c5 4c 89 e7 4b 8d 74 35 00 4c 89 fa 4c 29 f2 31 c0 0f 05 48 83 f8 fc 0f "
            "84 e4 ff ff ff 48 85 c0 0f 8e 51 00 00 00 49 01 c6 49 b8 04 00 00 00 01 "
            "00 00 00 4d 39 c6 0f 84 7c 00 00 00 4d 39 fe 0f 82 bc ff ff ff 4c 89 ef "
            "4c 89 fe 4b 8d 14 3f 4c 39 c2 49 0f 47 d0 41 ba 01 00 00 00 b8 19 00 00 "
            "00 0f 05 48 85 c0 0f 88 4c 00 00 00 49 89 c5 49 89 d7 e9 8a ff ff ff 4c "
            "89 e7 b8 03 00 00 00 0f 05 49 83 ee 04 0f 85 19 00 00 00 4c 89 ef 4c 89 "
            "fe b8 0b 00 00 00 0f 05 4c 8d 2d 38 00 00 00 e9 04 00 00 00 45 89 75 00 "
            "4c 89 e8 41 5f 41 5e 41 5d 41 5c e9 23 00 00 00 bf 2a 00 00 00 b8 3c 00 "
            "00 00 0f 05 48 81 c4 00 10 00 00 48 8d 05 05 00 00 00 e9 04 00 00 00 00 "
            "00 00 00 50 "
        )
    template = bytearray.fromhex(
        "5e 48 89 f7 b9 10 32 54 76 31 c0 fc f2 ae 0f 85 26 01 00 00 48 89 f7 31 "
        "f6 b8 02 00 00 00 0f 05 48 83 f8 fc 0f 84 ed ff ff ff 48 85 c0 0f 88 07 "
        "01 00 00 41 54 41 55 41 56 41 57 49 89 c4 41 bf 00 10 00 00 41 be 04 00 "
        "00 00 31 ff 44 89 fe ba 03 00 00 00 41 ba 22 00 00 00 49 c7 c0 ff ff ff "
        "ff 45 31 c9 b8 09 00 00 00 0f 05 48 85 c0 0f 88 ba 00 00 00 49 89 c5 4c "
        "89 e7 4b 8d 74 35 00 4c 89 fa 4c 29 f2 31 c0 0f 05 48 83 f8 fc 0f 84 e4 "
        "ff ff ff 48 85 c0 0f 8e 51 00 00 00 49 01 c6 49 b8 04 00 00 00 01 00 00 "
        "00 4d 39 c6 0f 84 7c 00 00 00 4d 39 fe 0f 82 bc ff ff ff 4c 89 ef 4c 89 "
        "fe 4b 8d 14 3f 4c 39 c2 49 0f 47 d0 41 ba 01 00 00 00 b8 19 00 00 00 0f "
        "05 48 85 c0 0f 88 4c 00 00 00 49 89 c5 49 89 d7 e9 8a ff ff ff 4c 89 e7 "
        "b8 03 00 00 00 0f 05 49 83 ee 04 0f 85 19 00 00 00 4c 89 ef 4c 89 fe b8 "
        "0b 00 00 00 0f 05 4c 8d 2d 31 00 00 00 e9 04 00 00 00 45 89 75 00 4c 89 "
        "e8 41 5f 41 5e 41 5d 41 5c e9 1c 00 00 00 bf 2a 00 00 00 b8 3c 00 00 00 "
        "0f 05 48 8d 05 05 00 00 00 e9 04 00 00 00 00 00 00 00 50 "
    )
    struct.pack_into("<I", template, 5, min(capacity, 4096))
    return template


def expected_argv_start(entry, start, address):
    # GNU as encoding. Resolve the metadata address and jump back to main.
    code = bytearray.fromhex(
        "bb 10 32 54 76 4c 8b 24 24 4d 85 e4 0f 84 ab 00 00 00 49 ff cc 0f 84 a2 "
        "00 00 00 4c 89 23 4c 8d 6c 24 10 4e 8d 34 e5 00 00 00 00 45 31 ff fc 4b "
        "8b 7c fd 00 48 83 c9 ff 31 c0 f2 ae 48 f7 d1 4d 8d 74 0e 03 49 ff c7 4d "
        "39 e7 0f 82 df ff ff ff 31 ff 4c 89 f6 ba 03 00 00 00 41 ba 22 00 00 00 "
        "49 c7 c0 ff ff ff ff 45 31 c9 b8 09 00 00 00 0f 05 48 85 c0 0f 88 48 00 "
        "00 00 48 89 43 08 4e 8d 34 e0 45 31 ff 4b 8b 74 fd 00 4e 89 34 f8 49 8d "
        "7e 04 31 c9 8a 14 0e 84 d2 0f 84 0b 00 00 00 88 14 0f 48 ff c1 e9 ea ff "
        "ff ff 41 89 0e 4c 8d 34 0f 49 ff c7 4d 39 e7 0f 82 c8 ff ff ff e9 00 00 "
        "00 00 bf 2a 00 00 00 b8 3c 00 00 00 0f 05 "
    )
    struct.pack_into("<I", code, 1, address)
    struct.pack_into("<i", code, 0xbe, entry - (start + 0xc2))
    return code


def expected_expression_elf(postfix, *, local_frame=False, functions=(), unary_handler=False,
                            globals_size=0, globals_base=GLOBALS_BASE, argv=False):
    # Encode hand-written postfix fixtures independently of the L2 parser.
    binary_ops = {"+": "48 01 c8", "-": "48 29 c8", "*": "48 0f af c1"}
    bitwise_ops = {"&": "48 21 c8", "^": "48 31 c8", "|": "48 09 c8"}

    def trap_stub(message):
        return (bytes.fromhex("b8 01 00 00 00 bf 02 00 00 00 48 8d 35 13 00 00 00 ba")
                + struct.pack("<I", len(message))
                + bytes.fromhex("0f 05 b8 3c 00 00 00 bf 01 00 00 00 0f 05")
                + message)

    argv_offset = (globals_size + 7) & ~7
    argv_address = globals_base + argv_offset
    offsets = {}
    code = bytearray()
    if unary_handler:
        code.extend(trap_stub(overflow_message("unary -")))
    for operator in binary_ops:
        offsets[operator] = len(code)
        code.extend(trap_stub(overflow_message(operator)))
    function_offsets = {}
    call_sites = []
    false_jump = {"==": 0x85, "!=": 0x84, "<": 0x8d, "<=": 0x8f, ">": 0x8e, ">=": 0x8c}
    division_jumps = {message: [] for message in (
        DIVISION_ZERO_MESSAGES["/"], DIVISION_ZERO_MESSAGES["%"],
        overflow_message("/"), overflow_message("%"),
    )}
    return_sites = []
    exit_failure = bytes.fromhex("b8 3c 00 00 00 bf 01 00 00 00 0f 05")

    def jump_to_division_trap(message):
        code.extend(b"\x0f\x84")
        division_jumps[message].append(len(code))
        code.extend(bytes(4))

    float_operands = bytes.fromhex("59 58 66 48 0f 6e c0 66 48 0f 6e c9")

    def jump_if_false(relation):
        if isinstance(relation, tuple):
            kind, operator = relation
            assert kind == "f64"
            setcc = {"==": 0x94, "!=": 0x95, "<": 0x92, "<=": 0x96, ">": 0x97, ">=": 0x93}
            code.extend(float_operands + bytes.fromhex("66 0f 2e c1 0f"))
            code.extend((setcc[operator], 0xc0, 0x0f, 0x9a if operator == "!=" else 0x9b, 0xc1))
            code.extend((0x08 if operator == "!=" else 0x20, 0xc8))
            code.extend(bytes.fromhex("84 c0 0f 84"))
        elif relation in ("bool", "bool-not"):
            code.extend(bytes.fromhex("58 48 85 c0 0f"))
            code.append(0x84 if relation == "bool" else 0x85)
        else:
            code.extend(bytes.fromhex("59 58 48 39 c8 0f"))
            code.append(false_jump[relation])
        offset = len(code)
        code.extend(bytes(4))
        return offset

    def patch_forward_jump(offset):
        struct.pack_into("<i", code, offset, len(code) - offset - 4)

    def false_branches(relation, operands=()):
        if isinstance(relation, tuple) and relation[0] == "or":
            true_offsets = []
            groups = relation[1:]
            for group in groups[:-1]:
                failures = false_branches(group)
                code.append(0xe9)
                true_offsets.append(len(code))
                code.extend(bytes(4))
                patch_forward_jumps(failures)
            failures = false_branches(groups[-1])
            patch_forward_jumps(true_offsets)
            return failures
        comparisons = ((operands, relation),) if isinstance(relation, str) else relation
        branches = []
        for values, operator in comparisons:
            emit(values)
            branches.append(jump_if_false(operator))
        return branches

    def patch_forward_jumps(offsets):
        for offset in offsets:
            patch_forward_jump(offset)

    def patch_returns():
        for offset in return_sites:
            patch_forward_jump(offset)
        return_sites.clear()

    def jump_back(target):
        code.append(0xe9)
        code.extend(struct.pack("<i", target - (len(code) + 4)))

    def write_stdout_all():
        retry = len(code)
        code.extend(bytes.fromhex("b8 01 00 00 00 0f 05 48 83 f8 fc 0f 84"))
        code.extend(struct.pack("<i", retry - len(code) - 4))
        code.extend(bytes.fromhex("48 85 c0 7f 0c") + exit_failure)
        code.extend(bytes.fromhex("48 01 c6 48 29 c2 0f 85"))
        code.extend(struct.pack("<i", retry - len(code) - 4))

    def print_decimal():
        code.extend(bytes.fromhex("58 48 83 ec 18 48 8d 74 24 18 49 89 c0 48 85 c0 0f 89"))
        absolute = len(code)
        code.extend(bytes.fromhex("00 00 00 00 48 f7 d8"))
        patch_forward_jump(absolute)
        code.extend(bytes.fromhex("b9 0a 00 00 00"))
        next_digit = len(code)
        code.extend(bytes.fromhex("31 d2 48 f7 f1 80 c2 30 48 ff ce 88 16 48 85 c0 0f 85"))
        code.extend(struct.pack("<i", next_digit - len(code) - 4))
        code.extend(bytes.fromhex("4d 85 c0 0f 89"))
        positive = len(code)
        code.extend(bytes.fromhex("00 00 00 00 48 ff ce c6 06 2d"))
        patch_forward_jump(positive)
        code.extend(bytes.fromhex("48 8d 54 24 18 48 29 f2 bf 01 00 00 00"))
        write_stdout_all()
        code.extend(bytes.fromhex("48 83 c4 18"))

    def emit(items, loop=None):
        for token in items:
            if isinstance(token, int):
                code.extend(b"\x48\xb8" + struct.pack("<q", token) + b"\x50")
            elif isinstance(token, tuple):
                kind, *args = token
                if kind == "load":
                    slot, = args
                    code.extend(b"\xff\xb5" + struct.pack("<i", -8 * (slot + 1)))
                elif kind == "store":
                    slot, = args
                    code.extend(bytes.fromhex("58 48 89 85") + struct.pack("<i", -8 * (slot + 1)))
                elif kind == "parameter":
                    arity, index = args
                    code.extend(b"\xff\xb5" + struct.pack("<i", 16 + 8 * (arity - 1 - index)))
                elif kind in ("call", "unit-call"):
                    function, *arity = args
                    code.append(0xe8)
                    call_sites.append((len(code), function))
                    code.extend(bytes(4))
                    if arity and arity[0]:
                        stack_bytes = 8 * arity[0]
                        if stack_bytes < 128:
                            code.extend(b"\x48\x83\xc4" + bytes((stack_bytes,)))
                        else:
                            code.extend(b"\x48\x81\xc4" + struct.pack("<i", stack_bytes))
                    if kind == "call":
                        code.append(0x50)
                elif kind == "main-frame":
                    code.extend(bytes.fromhex("48 89 e5"))
                elif kind == "discard-result":
                    code.append(0x58)
                elif kind == "drop-locals":
                    count, = args
                    code.extend(b"\x48\x81\xc4" + struct.pack("<I", 8 * count))
                elif kind == "string":
                    message, = args
                    record = struct.pack("<I", len(message)) + message
                    code.extend(b"\xe9" + struct.pack("<i", len(record)))
                    start = len(code)
                    code.extend(record)
                    code.extend(b"\x48\x8d\x05" + struct.pack("<i", start - len(code) - 7))
                    code.append(0x50)
                elif kind == "string-length":
                    code.extend(bytes.fromhex("58 8b 00 50"))
                elif kind == "string-byte":
                    code.extend(bytes.fromhex("59 58 8b 10 48 39 d1 72 0c") + exit_failure)
                    code.extend(bytes.fromhex("48 0f be 44 08 04 50"))
                elif kind == "truncate-byte":
                    code.extend(bytes.fromhex("58 48 0f be c0 50"))
                elif kind == "print":
                    message, = args
                    code.extend(b"\xe9" + struct.pack("<i", len(message)))
                    start = len(code)
                    code.extend(message)
                    if message:
                        code.extend(bytes.fromhex("bf 01 00 00 00 48 8d 35"))
                        code.extend(struct.pack("<i", start - len(code) - 4))
                        code.extend(b"\xba" + struct.pack("<I", len(message)))
                        write_stdout_all()
                elif kind == "print-string":
                    code.extend(bytes.fromhex("5e 8b 16 48 83 c6 04 85 d2 0f 84"))
                    empty = len(code)
                    code.extend(bytes.fromhex("00 00 00 00 bf 01 00 00 00"))
                    write_stdout_all()
                    patch_forward_jump(empty)
                elif kind == "print-int":
                    print_decimal()
                elif kind == "print-char":
                    code.extend(bytes.fromhex("48 89 e6 ba 01 00 00 00 bf 01 00 00 00"))
                    write_stdout_all()
                    code.extend(bytes.fromhex("48 83 c4 08"))
                elif kind == "global-fill":
                    address, count, stride, value = args
                    code.extend(b"\x48\xb8" + struct.pack("<q", value))
                    code.extend(b"\xbf" + struct.pack("<I", address))
                    code.extend(b"\xb9" + struct.pack("<I", count) + b"\xfc")
                    code.extend(bytes.fromhex("f3 aa" if stride == 1 else "f3 48 ab"))
                elif kind == "local-array-fill":
                    size, count, stride, value = args
                    code.extend(b"\x48\x81\xec" + struct.pack("<I", size))
                    code.extend(b"\x48\xb8" + struct.pack("<q", value))
                    code.extend(b"\x48\x89\xe7\xb9" + struct.pack("<I", count) + b"\xfc")
                    code.extend(bytes.fromhex("f3 aa" if stride == 1 else "f3 48 ab"))
                elif kind == "array-pointer":
                    address, = args
                    code.extend(b"\xba" + struct.pack("<I", address) + b"\x52")
                elif kind == "local-array-pointer":
                    disp, = args
                    code.extend(bytes.fromhex("48 8d 95") + struct.pack("<i", disp) + b"\x52")
                elif kind == "write-file":
                    capacity, = args
                    code.extend(expected_write_file_code(capacity))
                elif kind == "file-size":
                    code.extend(expected_file_size_code(*args))
                elif kind == "read-file":
                    code.extend(expected_read_file_code(*args))
                elif kind in ("arg-count", "get-arg"):
                    assert argv
                    code.extend(b"\xba" + struct.pack("<I", argv_address))
                    if kind == "arg-count":
                        code.extend(bytes.fromhex("ff 32"))
                    else:
                        code.extend(bytes.fromhex(
                            "59 48 3b 0a 0f 83 0d 00 00 00 48 8b 42 08 48 8b 04 c8 e9 10 00 00 00 "
                            "48 8d 05 05 00 00 00 e9 04 00 00 00 00 00 00 00 50"
                        ))
                elif kind == "global-scalar":
                    address, = args
                    code.extend(b"\xba" + struct.pack("<I", address) + b"\xff\x32")
                elif kind == "global-scalar-store":
                    address, = args
                    code.extend(b"\x58\xba" + struct.pack("<I", address) + b"\x48\x89\x02")
                elif kind in ("global-load", "global-store-address", "local-array-load", "local-array-address"):
                    address, count, stride = args
                    code.extend(b"\x58\x48\x3d" + struct.pack("<I", count))
                    code.extend(b"\x72\x0c" + exit_failure)
                    if kind.startswith("local"):
                        code.extend(bytes.fromhex("48 8d 95") + struct.pack("<i", address))
                    else:
                        code.extend(b"\xba" + struct.pack("<I", address))
                    if kind in ("global-load", "local-array-load"):
                        instruction = "48 0f be 04 02" if stride == 1 else "48 8b 04 c2"
                        code.extend(bytes.fromhex(instruction + " 50"))
                    else:
                        code.extend(bytes.fromhex("48 8d 14 02 52" if stride == 1 else "48 8d 14 c2 52"))
                elif kind == "global-store":
                    stride, = args
                    code.extend(b"\x58\x5a")
                    if stride == 1:
                        code.extend(bytes.fromhex("48 83 f8 80 7c 06 48 83 f8 7f 7e 0c"))
                        code.extend(exit_failure + b"\x88\x02")
                    else:
                        code.extend(bytes.fromhex("48 89 02"))
                elif kind == "f64-literal":
                    literal, = args
                    code.extend(b"\x48\xb8" + struct.pack("<d", float(literal)) + b"\x50")
                elif kind == "f64-op":
                    operator, = args
                    opcode = {"+": 0x58, "-": 0x5c, "*": 0x59, "/": 0x5e}[operator]
                    code.extend(float_operands + bytes((0xf2, 0x0f, opcode, 0xc1)))
                    code.extend(bytes.fromhex("66 48 0f 7e c0 50"))
                elif kind == "i64-to-f64":
                    code.extend(bytes.fromhex("58 f2 48 0f 2a c0 66 48 0f 7e c0 50"))
                elif kind == "f64-neg":
                    code.extend(bytes.fromhex("48 0f ba 3c 24 3f"))
                elif kind == "bool-flip":
                    code.extend(bytes.fromhex("48 83 34 24 01"))
                elif kind == "bool-value":
                    condition, = args
                    failures = false_branches(condition)
                    emit((1,))
                    code.append(0xe9)
                    end = len(code)
                    code.extend(bytes(4))
                    patch_forward_jumps(failures)
                    emit((0,))
                    patch_forward_jump(end)
                elif kind == "loop-if":
                    condition, relation, body, *otherwise = args
                    false_offsets = false_branches(relation, condition)
                    emit(body, loop)
                    if otherwise:
                        code.append(0xe9)
                        end_offset = len(code)
                        code.extend(bytes(4))
                        patch_forward_jumps(false_offsets)
                        emit(otherwise[0], loop)
                        patch_forward_jump(end_offset)
                    else:
                        patch_forward_jumps(false_offsets)
                elif kind == "if":
                    relation, then, otherwise = args
                    false_offsets = false_branches(relation)
                    emit(then)
                    code.append(0xe9)
                    end_offset = len(code)
                    code.extend(bytes(4))
                    patch_forward_jumps(false_offsets)
                    emit(otherwise)
                    patch_forward_jump(end_offset)
                else:
                    assert kind == "while"
                    condition, relation, body = args
                    start = len(code)
                    false_offsets = false_branches(relation, condition)
                    breaks = []
                    emit(body, (start, breaks))
                    jump_back(start)
                    patch_forward_jumps(false_offsets)
                    for offset in breaks:
                        patch_forward_jump(offset)
            elif token == "break":
                assert loop is not None
                code.append(0xe9)
                loop[1].append(len(code))
                code.extend(bytes(4))
            elif token == "continue":
                assert loop is not None
                jump_back(loop[0])
            elif token == "return":
                code.append(0xe9)
                return_sites.append(len(code))
                code.extend(bytes(4))
            elif token == "neg":
                assert unary_handler
                code.extend(bytes.fromhex("58 48 f7 d8 0f 80"))
                code.extend(struct.pack("<i", -(len(code) + 4)))
                code.append(0x50)
            elif token in DIVISION_ZERO_MESSAGES:
                code.extend(bytes.fromhex("59 58 48 85 c9"))  # pop rcx; pop rax; test rcx, rcx
                jump_to_division_trap(DIVISION_ZERO_MESSAGES[token])
                code.extend(bytes.fromhex("48 83 f9 ff 75 13 48 ba"))
                code.extend(struct.pack("<q", -(1 << 63)))
                code.extend(bytes.fromhex("48 39 d0"))
                jump_to_division_trap(overflow_message(token))
                code.extend(bytes.fromhex("48 99 48 f7 f9"))  # cqo; idiv rcx
                code.append(0x50 if token == "/" else 0x52)
            elif token in ("<<", ">>"):
                code.extend(bytes.fromhex("59 58 48 83 f9 40 72 0c"))
                code.extend(exit_failure)
                code.extend(bytes.fromhex("48 d3 e0 50" if token == "<<" else "48 d3 f8 50"))
            elif token in bitwise_ops:
                code.extend(bytes.fromhex("59 58 " + bitwise_ops[token] + " 50"))
            else:
                code.extend(bytes.fromhex("59 58 " + binary_ops[token] + " 0f 80"))
                code.extend(struct.pack("<i", offsets[token] - (len(code) + 4)))
                code.append(0x50)

    for function, body, *returns_value in functions:
        function_offsets[function] = len(code)
        code.extend(bytes.fromhex("55 48 89 e5"))  # save rbp and create the frame
        emit(body)
        patch_returns()
        if not returns_value or returns_value[0]:
            code.append(0x58)                     # pop rax
        code.extend(bytes.fromhex("c9 c3"))        # leave; ret

    entry = len(code)
    if local_frame:
        code.extend(bytes.fromhex("48 89 e5"))    # mov rbp, rsp
    emit(postfix)
    patch_returns()
    code.extend(bytes.fromhex("5f b8 3c 00 00 00 0f 05"))
    if argv:
        start = len(code)
        code.extend(expected_argv_start(entry, start, argv_address))
        entry = start
        globals_size = argv_offset + 16
    for message, sites in division_jumps.items():
        if sites:
            for offset in sites:
                patch_forward_jump(offset)
            code.extend(trap_stub(message))
    for offset, function in call_sites:
        struct.pack_into("<i", code, offset, function_offsets[function] - (offset + 4))
    return elf_image(code, entry, globals_size=globals_size, globals_base=globals_base)


def native_result(program):
    program.chmod(0o700)
    result = subprocess.run([program], input=b"", capture_output=True, timeout=10)
    return result.returncode, result.stdout, result.stderr


def pinned_lean_single():
    seed = ROOT / "bin/souc-lean-single-x86_64"
    receipt = seed.with_suffix(".SeedReceipt.json")
    require(seed.is_file() and os.access(seed, os.X_OK),
            f"missing or non-executable lean_single seed {seed}")
    require(receipt.is_file(), f"missing lean_single seed receipt {receipt}")
    expected = json.loads(receipt.read_text(encoding="utf-8"))["output_seed"]
    sha256 = hashlib.sha256(seed.read_bytes()).hexdigest()
    require(expected["path"] == seed.relative_to(ROOT).as_posix()
            and expected["sha256"] == sha256,
            f"lean_single seed does not match its receipt (SHA-256 {sha256})")
    print(f"L2_ORACLE lean_single_sha256={sha256}")
    return seed


def reference(souc, text, work, name, expected_status, stderr=b""):
    if souc is None:
        return
    source = work / f"{name}.sio"
    program = work / f"{name}.lean-single.elf"
    source.write_bytes(text)
    result = subprocess.run(
        [souc, source, program], cwd=ROOT, capture_output=True, timeout=15,
    )
    if expected_status is None:
        require(result.returncode == 1 and not program.exists(),
                f"{name}: lean_single did not reject the malformed source "
                f"(exit {result.returncode}, output file {program.exists()})")
        return None
    require(result.returncode == 0 and program.is_file(),
            f"{name}: lean_single build failed: "
            f"{(result.stdout + result.stderr).decode(errors='replace').rstrip()}")
    execution = native_result(program)
    require(execution == (expected_status, b"", stderr),
            f"{name}: unexpected lean_single native result {execution!r}")
    return execution


def check_native_case(vm, compiler, souc, work, name, text, expected, exit_status, stderr=b"", *, stdout=b""):
    first = run(vm, text, compiler, MEMORY)
    second = run(vm, text, compiler, MEMORY)
    require(first == second == (0, expected),
            f"{name}: emitted bytes or exit status differ from the expected ELF")
    output = work / f"{name}.l2.elf"
    output.write_bytes(first[1])
    actual = native_result(output)
    require(actual == (exit_status, stdout, stderr), f"{name}: unexpected native L2 result {actual!r}")
    if souc is not None:
        reference(souc, text, work, name, exit_status, stderr)
    return first[1]


def check_acceptances(vm, compiler, souc, work):
    digest = hashlib.sha256()
    for n in range(100):
        text = f"fn main() -> i64 {{ {n:02d} }}".encode("ascii")
        digest.update(check_native_case(vm, compiler, souc, work, f"exit-{n:02d}",
                                        text, expected_elf(n), n))
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == LEGACY_CORPUS_SHA256, "the original 00–99 ELF corpus changed")
    return corpus_sha256


def check_expressions(vm, compiler, souc, work):
    accepted = (
        ("precedence", "2 + 3 * 4", (2, 3, 4, "*", "+"), 14),
        ("parentheses", "(2 + 3) * 4", (2, 3, "+", 4, "*"), 20),
        ("left-associativity", "20 - 5 - 3", (20, 5, "-", 3, "-"), 12),
        ("right-parentheses", "20 - (5 - 3)", (20, 5, 3, "-", "-"), 18),
        ("whitespace", "\n\t2 + 3\r\n", (2, 3, "+"), 5),
        ("negative-result", "2 - 9", (2, 9, "-"), 249),
        ("wide-mul", "3037000499 * 3037000499", (3037000499, 3037000499, "*"), 41),
        ("i64-max", "9223372036854775807", (9223372036854775807,), 255),
    )
    digest = hashlib.sha256()
    for name, expression, postfix, status in accepted:
        source = f"fn main() -> i64 {{ {expression} }}\n".encode("ascii")
        digest.update(check_native_case(vm, compiler, souc, work, name, source,
                                        expected_expression_elf(postfix), status))

    # These two inputs were outside the grammar of the integrated slice.
    for name, source, status in (
        ("one-digit", b"fn main() -> i64 { 7 }", 7),
        ("trailing-newline", b"fn main() -> i64 { 42 }\n", 42),
    ):
        digest.update(check_native_case(vm, compiler, souc, work, name, source,
                                        expected_elf(status), status))
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == EXPRESSION_CORPUS_SHA256, "the integrated expression corpus changed")
    return len(accepted) + 2, corpus_sha256


def check_locals(vm, compiler, souc, work):
    x, y = ("load", 0), ("load", 1)
    accepted = (
        ("local-reuse", "let x = 5; x * x", (5, x, x, "*"), 25),
        ("local-dependencies", "let x = 6; let y = x + 1; y * x",
         (6, x, 1, "+", y, x, "*"), 42),
        ("local-grouped", "let total = 2 + 3 * 4; (total - 2) * 2",
         (2, 3, 4, "*", "+", x, 2, "-", 2, "*"), 24),
        ("local-newlines", "\nlet x = 7\nlet y = x * 6\ny\n", (7, x, 6, "*", y), 42),
        ("local-shadow", "let x = 5; let x = x + 1; x", (5, x, 1, "+", y), 6),
        ("local-prefix-names", "let x = 3; let x1 = 5; x1 - x", (3, 5, y, x, "-"), 2),
    )
    digest = hashlib.sha256()
    for name, body, postfix, status in accepted:
        source = f"fn main() -> i64 {{ {body} }}".encode("ascii")
        expected = expected_expression_elf(postfix, local_frame=True)
        digest.update(check_native_case(vm, compiler, souc, work, name, source, expected, status))

    source = b"fn main() -> i64 { let x = 9223372036854775807 + 1; 0 }"
    expected = expected_expression_elf((9223372036854775807, 1, "+", 0), local_frame=True)
    check_native_case(vm, compiler, souc, work, "local-initializer-overflow", source,
                      expected, 1, overflow_message("+"))

    malformed = (
        ("local-unbound", b"fn main() -> i64 { let x = 5; missing + x }", True),
        ("local-forward", b"fn main() -> i64 { let x = y + 1; let y = 7; x }", True),
        ("local-self-reference", b"fn main() -> i64 { let x = x + 1; x }", True),
        ("local-missing-separator", b"fn main() -> i64 { let x = 5 x }", False),
        ("local-missing-tail", b"fn main() -> i64 { let x = 5; }", False),
        ("local-slot-limit", b"fn main() -> i64 { " + b"let x = 1; " * (MAX_LOCALS + 1) + b"x }", False),
        ("local-name-limit", b"fn main() -> i64 { let " + b"x" * (MAX_NAME_BYTES + 1) + b" = 1; 0 }", False),
    )
    for name, source, check_seed in malformed:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
        if check_seed:
            reference(souc, source, work, name, None)

    name = b"x" * MAX_NAME_BYTES
    source = b"fn main() -> i64 { " + (b"let " + name + b" = 1; ") * MAX_LOCALS + name + b" }"
    expected = expected_expression_elf((1,) * MAX_LOCALS + (("load", MAX_LOCALS - 1),),
                                       local_frame=True)
    require(run(vm, source, compiler, MEMORY) == (0, expected),
            "maximum locals and name length should emit an exact ELF")
    program = work / "local-boundaries.elf"
    program.write_bytes(expected)
    require(native_result(program) == (1, b"", b""), "boundary local lookup returned the wrong value")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == LOCALS_CORPUS_SHA256, "the published locals corpus changed")
    return len(accepted), len(malformed), corpus_sha256


def check_conditionals(vm, compiler, souc, work):
    comparisons = (
        ("==", (2, 2), (2, 3)),
        ("!=", (2, 3), (2, 2)),
        ("<", (2, 3), (2, 2)),
        ("<=", (2, 2), (3, 2)),
        (">", (3, 2), (2, 2)),
        (">=", (2, 2), (2, 3)),
    )
    fixtures = [
        (f"relation-{index}-{outcome}", f"if {a} {relation} {b} {{ 42 }} else {{ 17 }}",
         (a, b, ("if", relation, (42,), (17,))), status, False)
        for index, (relation, true, false) in enumerate(comparisons)
        for outcome, (a, b), status in (("true", true, 42), ("false", false, 17))
    ]
    big = 9223372036854775807
    overflow = (big, 1, "+")
    x, y = ("load", 0), ("load", 1)
    fixtures.extend((
        ("if-signed", "if 0 - 1 >= 0 { 0 } else { 23 }",
         (0, 1, "-", 0, ("if", ">=", (0,), (23,))), 23, False),
        ("if-nested", "if 1 != 2 { if 3 == 3 { 9 } else { 8 } } else { 7 }",
         (1, 2, ("if", "!=", (3, 3, ("if", "==", (9,), (8,))), (7,))), 9, False),
        ("if-skip-else", f"if 1 <= 2 {{ 17 }} else {{ {big} + 1 }}",
         (1, 2, ("if", "<=", (17,), overflow)), 17, False),
        ("if-skip-then", f"if 1 > 2 {{ {big} + 1 }} else {{ 31 }}",
         (1, 2, ("if", ">", overflow, (31,))), 31, False),
        ("if-local", "let x = 2; let y = if x == 2 { x + 3 } else { 0 }; y * 2",
         (2, x, 2, ("if", "==", (x, 3, "+"), (0,)), y, 2, "*"), 10, True),
    ))
    digest = hashlib.sha256()
    for name, body, postfix, status, local_frame in fixtures:
        source = f"fn main() -> i64 {{ {body} }}".encode("ascii")
        expected = expected_expression_elf(postfix, local_frame=local_frame)
        digest.update(check_native_case(vm, compiler, souc, work, name, source, expected, status))

    source = f"fn main() -> i64 {{ if 1 < 2 {{ {big} + 1 }} else {{ 31 }} }}".encode("ascii")
    expected = expected_expression_elf((1, 2, ("if", "<", overflow, (31,))))
    check_native_case(vm, compiler, souc, work, "if-selected-overflow", source,
                      expected, 1, overflow_message("+"))

    opening = b"if 1 == 1 { "
    closing = b" } else { 0 }"
    nested = opening * MAX_PAREN_DEPTH + b"42" + closing * MAX_PAREN_DEPTH
    postfix = (42,)
    for _ in range(MAX_PAREN_DEPTH):
        postfix = (1, 1, ("if", "==", postfix, (0,)))
    source = b"fn main() -> i64 { " + nested + b" }"
    expected = expected_expression_elf(postfix)
    actual = run(vm, source, compiler, MEMORY)
    require(actual == (0, expected), "maximum conditional nesting should emit an exact ELF")
    program = work / "if-nesting-limit.elf"
    program.write_bytes(actual[1])
    require(native_result(program) == (42, b"", b""), "nested branches returned the wrong value")

    refused = (
        ("if-missing-else", b"fn main() -> i64 { if 1 < 2 { 42 } }", False),
        ("if-single-equals", b"fn main() -> i64 { if 1 = 2 { 42 } else { 0 } }", False),
        ("if-missing-comparison", b"fn main() -> i64 { if 1 { 42 } else { 0 } }", False),
        ("if-unclosed-branch", b"fn main() -> i64 { if 1 < 2 { 42 else { 0 } }", False),
        ("if-unbound-then", b"fn main() -> i64 { if 1 < 2 { missing } else { 42 } }", True),
        ("if-unbound-dead-branch", b"fn main() -> i64 { if 1 < 2 { 42 } else { missing } }", True),
        ("if-nesting-limit", b"fn main() -> i64 { " + opening + nested + closing + b" }", False),
    )
    for name, source, check_seed in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
        if check_seed:
            reference(souc, source, work, name, None)
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == IF_CORPUS_SHA256, "the published conditional corpus changed")
    return len(fixtures), len(refused), corpus_sha256


def check_functions(vm, compiler, souc, work):
    f, g, x = ("call", "f"), ("call", "g"), ("load", 0)
    big = 9223372036854775807
    overflow = (big, 1, "+")
    fixtures = (
        ("function-call", "fn f() -> i64 { 21 } fn main() -> i64 { f() * 2 }",
         (("f", (21,)),), (f, 2, "*"), 42, False),
        ("function-chain", "fn f() -> i64 { 5 } fn g() -> i64 { f() + 2 } fn main() -> i64 { g() * 6 }",
         (("f", (5,)), ("g", (f, 2, "+"))), (g, 6, "*"), 42, False),
        ("function-frames", "fn f() -> i64 { let x = 5; x } fn main() -> i64 { let x = 9; f() + x }",
         (("f", (5, x)),), (9, f, x, "+"), 14, True),
        ("function-nested-frames",
         "fn f() -> i64 { let x = 7; x } fn g() -> i64 { let x = 4; x * f() } "
         "fn main() -> i64 { let x = 3; g() + x }",
         (("f", (7, x)), ("g", (4, x, f, "*"))), (3, g, x, "+"), 31, True),
        ("function-untaken-call",
         f"fn f() -> i64 {{ {big} + 1 }} fn main() -> i64 {{ if 1 < 2 {{ 42 }} else {{ f() }} }}",
         (("f", overflow),), (1, 2, ("if", "<", (42,), (f,))), 42, False),
        ("function-main-entry", f"fn f() -> i64 {{ {big} + 1 }} fn main() -> i64 {{ 42 }}",
         (("f", overflow),), (42,), 42, False),
    )
    digest = hashlib.sha256()
    for name, text, functions, postfix, status, local_frame in fixtures:
        expected = expected_expression_elf(postfix, local_frame=local_frame, functions=functions)
        digest.update(check_native_case(vm, compiler, souc, work, name, text.encode("ascii"),
                                        expected, status))

    source = f"fn f() -> i64 {{ {big} + 1 }} fn main() -> i64 {{ f() }}".encode("ascii")
    expected = expected_expression_elf((f,), functions=(("f", overflow),))
    check_native_case(vm, compiler, souc, work, "function-overflow", source,
                      expected, 1, overflow_message("+"))

    refused = (
        ("function-unknown", b"fn main() -> i64 { missing() }", True),
        ("function-local-isolation", b"fn f() -> i64 { x } fn main() -> i64 { let x = 9; f() }", True),
        ("function-duplicate", b"fn f() -> i64 { 1 } fn f() -> i64 { 2 } fn main() -> i64 { f() }", False),
        ("function-arity", b"fn f() -> i64 { 2 } fn main() -> i64 { f(1) }", False),
        ("function-after-main", b"fn main() -> i64 { 1 } fn f() -> i64 { 2 }", False),
    )
    for name, source, check_seed in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
        if check_seed:
            reference(souc, source, work, name, None)
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == FUNCTION_CORPUS_SHA256, "the published zero-argument function corpus changed")
    return len(fixtures), len(refused), corpus_sha256


def check_parameters(vm, compiler, souc, work):
    first, second = ("parameter", 2, 0), ("parameter", 2, 1)
    one = ("parameter", 1, 0)
    six = tuple(("parameter", 6, i) for i in range(6))
    a, b, c, d, e, f = six
    fixtures = (
        ("argument-order",
         "fn delta(a: i64, b: i64) -> i64 { a - b } fn main() -> i64 { delta(49, 7) }",
         (("delta", (first, second, "-")),), (49, 7, ("call", "delta", 2)), 42),
        ("argument-nested",
         "fn inc(x: i64) -> i64 { x + 1 } fn scale(x: i64, y: i64) -> i64 { x * y } "
         "fn main() -> i64 { scale(inc(5), inc(6)) }",
         (("inc", (one, 1, "+")), ("scale", (first, second, "*"))),
         (5, ("call", "inc", 1), 6, ("call", "inc", 1), ("call", "scale", 2)), 42),
        ("argument-six",
         "fn calc(a: i64, b: i64, c: i64, d: i64, e: i64, f: i64) -> i64 { a + b * c - d + e * f } "
         "fn main() -> i64 { calc(2, 3, 4, 5, 6, 7) }",
         (("calc", (a, b, c, "*", "+", d, "-", e, f, "*", "+")),),
         (2, 3, 4, 5, 6, 7, ("call", "calc", 6)), 51),
        ("argument-shadow",
         "fn f(x: i64) -> i64 { let x = x + 1; x * 2 } fn main() -> i64 { f(20) }",
         (("f", (one, 1, "+", ("load", 0), 2, "*")),), (20, ("call", "f", 1)), 42),
        ("argument-caller-stack",
         "fn f(a: i64, b: i64) -> i64 { a - b } fn main() -> i64 { 100 - f(70, 12) }",
         (("f", (first, second, "-")),), (100, 70, 12, ("call", "f", 2), "-"), 42),
        ("argument-full-width",
         "fn bucket(x: i64) -> i64 { if x > 4294967296 { 40 } else { if x < 0 { 2 } else { 0 } } } "
         "fn main() -> i64 { bucket(4294967297) + bucket(0 - 1) }",
         (("bucket", (one, 4294967296, ("if", ">", (40,), (one, 0, ("if", "<", (2,), (0,)))))),),
         (4294967297, ("call", "bucket", 1), 0, 1, "-", ("call", "bucket", 1), "+"), 42),
    )
    digest = hashlib.sha256()
    for name, text, functions, postfix, status in fixtures:
        expected = expected_expression_elf(postfix, functions=functions)
        digest.update(check_native_case(vm, compiler, souc, work, name, text.encode("ascii"),
                                        expected, status))

    big = 9223372036854775807
    source = (f"fn f(a: i64, b: i64) -> i64 {{ 42 }} fn main() -> i64 {{ "
              f"f({big} + 1, 3037000500 * 3037000500) }}").encode("ascii")
    postfix = (big, 1, "+", 3037000500, 3037000500, "*", ("call", "f", 2))
    expected = expected_expression_elf(postfix, functions=(("f", (42,)),))
    check_native_case(vm, compiler, souc, work, "argument-overflow-order", source,
                      expected, 1, overflow_message("+"))

    refused = (
        ("argument-too-few", b"fn f(x: i64) -> i64 { x } fn main() -> i64 { f() }", True),
        ("argument-too-many", b"fn f(x: i64) -> i64 { x } fn main() -> i64 { f(1, 2) }", True),
        ("parameter-duplicate", b"fn f(x: i64, x: i64) -> i64 { x } fn main() -> i64 { 0 }", False),
        ("parameter-unsupported-type", b"fn f(x: i32) -> i64 { 1 } fn main() -> i64 { 0 }", False),
        ("parameter-main", b"fn main(x: i64) -> i64 { x }", False),
        ("argument-missing-comma", b"fn f(x: i64, y: i64) -> i64 { x } fn main() -> i64 { f(1 2) }", False),
        ("argument-trailing-comma", b"fn f(x: i64) -> i64 { x } fn main() -> i64 { f(1,) }", False),
    )
    for name, source, check_seed in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
        if check_seed:
            reference(souc, source, work, name, None)
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == PARAMETER_CORPUS_SHA256, "the published parameter corpus changed")
    return len(fixtures), len(refused), corpus_sha256


def check_mutable_locals(vm, compiler, souc, work):
    x, y = ("load", 0), ("load", 1)
    store_x, store_y = ("store", 0), ("store", 1)
    fixtures = (
        ("mutable-store", "fn main() -> i64 { var x = 1; x = 42; x }",
         (), (1, 42, store_x, x), True, 42),
        ("mutable-read-before-write", "fn main() -> i64 { var x = 7; x = x * 6; x }",
         (), (7, x, 6, "*", store_x, x), True, 42),
        ("mutable-newline", "fn main() -> i64 {\n var x: i64 = 5\n x = x + 37\n x\n}",
         (), (5, x, 37, "+", store_x, x), True, 42),
        ("mutable-shadow", "fn main() -> i64 { let x = 5; var x = x + 2; x = x * 6; x }",
         (), (5, x, 2, "+", y, 6, "*", store_y, y), True, 42),
        ("mutable-helper",
         "fn f(x: i64) -> i64 { var y = x; y = y * 2; y } fn main() -> i64 { f(21) }",
         (("f", (("parameter", 1, 0), x, 2, "*", store_x, x)),),
         (21, ("call", "f", 1)), False, 42),
        ("typed-let", "fn main() -> i64 { let x: i64 = 42; x }",
         (), (42, x), True, 42),
        ("mutable-two-slots",
         "fn main() -> i64 { var x = 2; var y = x + 1; x = x * y; y = x * y; y - x }",
         (), (2, x, 1, "+", x, y, "*", store_x, x, y, "*", store_y, y, x, "-"), True, 12),
    )
    digest = hashlib.sha256()
    for name, text, functions, postfix, local_frame, status in fixtures:
        expected = expected_expression_elf(postfix, local_frame=local_frame, functions=functions)
        digest.update(check_native_case(vm, compiler, souc, work, name, text.encode("ascii"),
                                        expected, status))

    big = 9223372036854775807
    source = f"fn main() -> i64 {{ var x = 0; x = {big} + 1; 42 }}".encode("ascii")
    expected = expected_expression_elf((0, big, 1, "+", store_x, 42), local_frame=True)
    check_native_case(vm, compiler, souc, work, "mutable-overflow", source,
                      expected, 1, overflow_message("+"))

    refused = (
        ("assign-let", b"fn main() -> i64 { let x = 1; x = 42; x }", True),
        ("assign-parameter", b"fn f(x: i64) -> i64 { x = 42; x } fn main() -> i64 { f(1) }", True),
        ("assign-unknown", b"fn main() -> i64 { x = 42; x }", True),
        ("assign-hidden-var", b"fn main() -> i64 { var x = 1; let x = 2; x = 42; x }", True),
        ("var-unsupported-type", b"fn main() -> i64 { var x: u64 = 1; 0 }", False),
        ("var-missing-initializer", b"fn main() -> i64 { var x: i64; 0 }", False),
        ("assign-missing-rhs", b"fn main() -> i64 { var x = 1; x = ; x }", False),
        ("assign-missing-tail", b"fn main() -> i64 { var x = 1; x = 42; }", False),
    )
    for name, source, check_seed in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
        if check_seed:
            reference(souc, source, work, name, None)
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == MUTABLE_CORPUS_SHA256, "the published mutable locals corpus changed")
    return len(fixtures), len(refused), corpus_sha256


def check_loops(vm, compiler, souc, work):
    x, y, z = ("load", 0), ("load", 1), ("load", 2)
    store_x, store_y, store_z = ("store", 0), ("store", 1), ("store", 2)
    big = 9223372036854775807
    fixtures = (
        ("while-count", "var x = 0; while x < 6 { x = x + 1; } x * 7",
         (0, ("while", (x, 6), "<", (x, 1, "+", store_x)), x, 7, "*"), True),
        ("while-zero-trip", f"var x = 42; while 1 > 2 {{ x = {big} + 1; }} x",
         (42, ("while", (1, 2), ">", (big, 1, "+", store_x)), x), True),
        ("while-nested",
         "var i = 0; var j = 0; var s = 0; while i < 6 { "
         "j = 0; while j < 7 { s = s + 1; j = j + 1; } i = i + 1; } s",
         (0, 0, 0, ("while", (x, 6), "<", (
             0, store_y, ("while", (y, 7), "<", (z, 1, "+", store_z, y, 1, "+", store_y)),
             x, 1, "+", store_x,
         )), z), True),
        ("while-signed", "var x = 3; while x > 0 - 3 { x = x - 1 } x + 45",
         (3, ("while", (x, 0, 3, "-"), ">", (x, 1, "-", store_x)), x, 45, "+"), True),
        ("while-empty", "while 1 > 2 { }; 42", (("while", (1, 2), ">", ()), 42), False),
    )
    digest = hashlib.sha256()
    for name, body, postfix, local_frame in fixtures:
        source = f"fn main() -> i64 {{ {body} }}".encode("ascii")
        expected = expected_expression_elf(postfix, local_frame=local_frame)
        digest.update(check_native_case(vm, compiler, souc, work, name, source, expected, 42))

    source = (b"fn f(n: i64) -> i64 { var x = n; while x != 42 { x = x + 7; } x } "
              b"fn main() -> i64 { f(7) }")
    helper = (("parameter", 1, 0), ("while", (x, 42), "!=", (x, 7, "+", store_x)), x)
    expected = expected_expression_elf((7, ("call", "f", 1)), functions=(("f", helper),))
    digest.update(check_native_case(vm, compiler, souc, work, "while-helper", source, expected, 42))

    source = f"fn main() -> i64 {{ var x = {big}; while x > 0 {{ x = x + 1; }} x }}".encode("ascii")
    expected = expected_expression_elf((big, ("while", (x, 0), ">", (x, 1, "+", store_x)), x),
                                       local_frame=True)
    check_native_case(vm, compiler, souc, work, "while-overflow", source, expected, 1,
                      overflow_message("+"))

    def nested_source(depth):
        return b"fn main() -> i64 { " + b"while 1 > 2 { " * depth + b"} " * depth + b"42 }"

    nested_body = ()
    for _ in range(MAX_PAREN_DEPTH):
        nested_body = (("while", (1, 2), ">", nested_body),)
    expected = expected_expression_elf(nested_body + (42,))
    require(run(vm, nested_source(MAX_PAREN_DEPTH), compiler, MEMORY) == (0, expected),
            "maximum while nesting should emit an exact ELF")

    refused = (
        ("while-assign-let", b"fn main() -> i64 { let x = 1; while 1 > 2 { x = 42; } x }", True),
        ("while-assign-unknown", b"fn main() -> i64 { var x = 1; while 1 > 2 { y = 42; } x }", True),
        ("while-no-comparison", b"fn main() -> i64 { while 1 { } 42 }", False),
        ("while-expression-statement", b"fn main() -> i64 { while 1 > 2 { 5 } 42 }", False),
        ("while-missing-brace", b"fn main() -> i64 { while 1 > 2 {", False),
        ("while-missing-tail", b"fn main() -> i64 { while 1 > 2 { } }", False),
        ("while-depth-limit", nested_source(MAX_PAREN_DEPTH + 1), False),
    )
    for name, source, check_seed in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
        if check_seed:
            reference(souc, source, work, name, None)
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == LOOP_CORPUS_SHA256, "the published while corpus changed")
    return len(fixtures) + 1, len(refused), corpus_sha256


def check_negation(vm, compiler, souc, work):
    minimum = -(1 << 63)
    maximum = (1 << 63) - 1
    cases = (
        ("negated-product", "2 * -3 + 48", (2, -3, "*", 48, "+"), False, False),
        ("subtract-negative", "3 - -39", (3, -39, "-"), False, False),
        ("double-negation", "--42", (-42, "neg"), True, False),
        ("negated-group", "-(2 + 3) + 47", (2, 3, "+", "neg", 47, "+"), True, False),
        ("negated-local", "let x = -42; -x", (-42, ("load", 0), "neg"), True, True),
        ("minimum-literal", f"{minimum} + {maximum} + 43", (minimum, maximum, "+", 43, "+"),
         False, False),
    )
    digest = hashlib.sha256()
    for name, body, postfix, handler, frame in cases:
        source = f"fn main() -> i64 {{ {body} }}".encode("ascii")
        expected = expected_expression_elf(postfix, unary_handler=handler, local_frame=frame)
        digest.update(check_native_case(vm, compiler, souc, work, name, source, expected, 42))

    source = f"fn main() -> i64 {{ -(0 - {maximum} - 1) }}".encode("ascii")
    expected = expected_expression_elf((0, maximum, "-", 1, "-", "neg"), unary_handler=True)
    check_native_case(vm, compiler, souc, work, "negation-overflow", source, expected, 1,
                      overflow_message("unary -"))

    source = b"fn main() -> i64 { " + b"-" * MAX_PAREN_DEPTH + b"42 }"
    expected = expected_expression_elf((-42,) + ("neg",) * (MAX_PAREN_DEPTH - 1), unary_handler=True)
    require(run(vm, source, compiler, MEMORY) == (0, expected),
            "maximum unary nesting should emit an exact ELF")

    refused = (
        ("negation-missing-operand", "-", True),
        ("negation-empty-group", "-()", True),
        ("negative-literal-underflow", str(minimum - 1), False),
        ("negation-depth-limit", "-" * (MAX_PAREN_DEPTH + 1) + "42", False),
    )
    for name, expression, check_seed in refused:
        source = f"fn main() -> i64 {{ {expression} }}".encode("ascii")
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
        if check_seed:
            reference(souc, source, work, name, None)
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == NEGATION_CORPUS_SHA256, "the published negation corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_division(vm, compiler, souc, work):
    minimum = -(1 << 63)
    cases = (
        ("quotient", "84 / 2", (84, 2, "/"), False),
        ("remainder", "87 % 45", (87, 45, "%"), False),
        ("quotient-negative-dividend", "-85 / 2 + 84", (-85, 2, "/", 84, "+"), False),
        ("quotient-negative-divisor", "85 / -2 + 84", (85, -2, "/", 84, "+"), False),
        ("remainder-negative-dividend", "-85 % 2 + 43", (-85, 2, "%", 43, "+"), False),
        ("remainder-negative-divisor", "85 % -2 + 41", (85, -2, "%", 41, "+"), False),
        ("division-precedence", "169 / 2 * 2 % 45 + 9",
         (169, 2, "/", 2, "*", 45, "%", 9, "+"), False),
        ("division-shared-traps", "let x = -84; -x / 2 / 2 + 21",
         (-84, ("load", 0), "neg", 2, "/", 2, "/", 21, "+"), True),
        ("minimum-dividend", f"{minimum} / 2 + 4611686018427387946",
         (minimum, 2, "/", 4611686018427387946, "+"), False),
    )
    digest = hashlib.sha256()
    for name, body, postfix, frame in cases:
        source = f"fn main() -> i64 {{ {body} }}".encode("ascii")
        expected = expected_expression_elf(postfix, local_frame=frame, unary_handler="neg" in postfix)
        digest.update(check_native_case(vm, compiler, souc, work, name, source, expected, 42))

    for operator, kind in (("/", "quotient"), ("%", "remainder")):
        source = f"fn main() -> i64 {{ let z = 0; 42 {operator} z }}".encode("ascii")
        expected = expected_expression_elf((0, 42, ("load", 0), operator), local_frame=True)
        check_native_case(vm, compiler, souc, work, f"{kind}-zero", source, expected, 1,
                          DIVISION_ZERO_MESSAGES[operator])
        source = f"fn main() -> i64 {{ {minimum} {operator} -1 }}".encode("ascii")
        expected = expected_expression_elf((minimum, -1, operator))
        check_native_case(vm, compiler, souc, work, f"{kind}-overflow", source, expected, 1,
                          overflow_message(operator))

        source = f"fn main() -> i64 {{ 42 {operator} 0 }}".encode("ascii")
        name = f"{kind}-literal-zero"
        reference(souc, source, work, name, None)
        expected = expected_expression_elf((42, 0, operator))
        require(run(vm, source, compiler, MEMORY) == (0, expected),
                f"{name}: L2 should emit a checked ELF for literal zero")
        program = work / f"{name}.l2.elf"
        program.write_bytes(expected)
        require(native_result(program) == (1, b"", DIVISION_ZERO_MESSAGES[operator]),
                f"{name}: unexpected L2 native diagnostic")

        source = f"fn main() -> i64 {{ 42 {operator} }}".encode("ascii")
        name = f"{kind}-missing-operand"
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
        reference(souc, source, work, name, None)
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == DIVISION_CORPUS_SHA256, "the published division and remainder corpus changed")
    return len(cases), corpus_sha256


def check_loop_control(vm, compiler, souc, work):
    x, y, z = ("load", 0), ("load", 1), ("load", 2)
    store_x, store_y, store_z = ("store", 0), ("store", 1), ("store", 2)
    maximum = (1 << 63) - 1
    cases = (
        ("break-skips-overflow", f"var x=0; while x<2 {{ x=42; break; x={maximum}+1; }} x",
         (0, ("while", (x, 2), "<", (42, store_x, "break", maximum, 1, "+", store_x)), x)),
        ("break-before-brace", "var x=42; while x>0 { break } x",
         (42, ("while", (x, 0), ">", ("break",)), x)),
        ("continue-rechecks-condition", "var x=0; while x<6 { x=x+1; continue; x=42; } x*7",
         (0, ("while", (x, 6), "<", (x, 1, "+", store_x, "continue", 42, store_x)), x, 7, "*")),
        ("continue-before-brace", "var x=0; while x<6 { x=x+1; continue } x*7",
         (0, ("while", (x, 6), "<", (x, 1, "+", store_x, "continue")), x, 7, "*")),
        ("break-before-newline", "var x=0; while x<2 { x=42; break\nx=0; } x",
         (0, ("while", (x, 2), "<", (42, store_x, "break", 0, store_x)), x)),
        ("repeated-break-sites", "var x=0; while x<2 { x=42; break; break; } x",
         (0, ("while", (x, 2), "<", (42, store_x, "break", "break")), x)),
        ("inner-break-outer-continue",
         "var x=0; var y=0; while x<6 { while y<42 { y=y+7; break; } x=x+1; continue; y=0; } y",
         (0, 0, ("while", (x, 6), "<", (
             ("while", (y, 42), "<", (y, 7, "+", store_y, "break")),
             x, 1, "+", store_x, "continue", 0, store_y,
         )), y)),
        ("inner-continue",
         "var i=0; var j=0; var n=0; while i<6 { j=0; while j<7 { j=j+1; continue; n=99; } "
         "n=n+j; i=i+1; } n",
         (0, 0, 0, ("while", (x, 6), "<", (
             0, store_y, ("while", (y, 7), "<", (y, 1, "+", store_y, "continue", 99, store_z)),
             z, y, "+", store_z, x, 1, "+", store_x,
         )), z)),
    )
    digest = hashlib.sha256()
    for name, body, postfix in cases:
        source = f"fn main() -> i64 {{ {body} }}".encode("ascii")
        expected = expected_expression_elf(postfix, local_frame=True)
        digest.update(check_native_case(vm, compiler, souc, work, name, source, expected, 42))

    refused = (
        ("break-outside-loop", b"fn main() -> i64 { break; 42 }"),
        ("continue-outside-loop", b"fn main() -> i64 { continue; 42 }"),
        ("break-dead-body-assigns-let", b"fn main() -> i64 { let x=42; while 1<2 { break; x=0; } x }"),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
        reference(souc, source, work, name, None)

    source = b"fn main() -> i64 { var x=0; while x<2 { x=42; continue x=0; } x }"
    require(run(vm, source, compiler, MEMORY) == (1, b""),
            "continue-missing-separator: expected L2 exit 1 with empty output")
    reference(souc, source, work, "continue-missing-separator", 42)
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == LOOP_CONTROL_CORPUS_SHA256, "the published loop-control corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_returns(vm, compiler, souc, work):
    maximum = (1 << 63) - 1
    x = ("load", 0)
    arg = ("parameter", 1, 0)
    helper = ("f", (arg, 1, "+", ("while", (x, 42), "<", (x, 2, "*", "return")), 7))
    fixtures = (
        ("return-tail", "fn main() -> i64 { return 42 }", (42, "return"), (), False),
        ("return-tail-semicolon", "fn main() -> i64 { return 42; }", (42, "return"), (), False),
        ("return-skips-overflow", f"fn main() -> i64 {{ return 42; {maximum} + 1 }}",
         (42, "return", maximum, 1, "+"), (), False),
        ("return-skips-binding", "fn main() -> i64 { return 42; let x=0; x }",
         (42, "return", ("main-frame",), 0, x), (), False),
        ("return-from-loop", "fn main() -> i64 { while 1<2 { return 42 } 0 }",
         (("while", (1, 2), "<", (42, "return")), 0), (), False),
        ("return-after-nested-loop",
         "fn main() -> i64 { while 1<2 { while 1>2 { return 0; } return 42; } 0 }",
         (("while", (1, 2), "<", (("while", (1, 2), ">", (0, "return")), 42, "return")), 0),
         (), False),
        ("return-restores-helper-frame",
         "fn f(x:i64) -> i64 { var y=x+1; while y<42 { return y*2; } 7 } "
         "fn main() -> i64 { let a=17; f(a)+f(42)-a+16 }",
         (17, x, ("call", "f", 1), 42, ("call", "f", 1), "+", x, "-", 16, "+"), (helper,), True),
    )
    digest = hashlib.sha256()
    for name, text, postfix, functions, frame in fixtures:
        expected = expected_expression_elf(postfix, local_frame=frame, functions=functions)
        digest.update(check_native_case(vm, compiler, souc, work, name, text.encode("ascii"),
                                        expected, 42))

    refused = (
        ("return-missing-expression", b"fn main() -> i64 { return; }"),
        ("return-dead-unknown", b"fn main() -> i64 { return 42; unknown }"),
        ("return-reserved-binding", b"fn main() -> i64 { let return=42; return }"),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
        if souc is not None:
            reference(souc, source, work, name, None)

    source = b"fn main() -> i64 { while 1<2 { return 42; } }"
    require(run(vm, source, compiler, MEMORY) == (1, b""),
            "return-loop-only: L2 should require a result on the fallthrough path")
    if souc is not None:
        reference(souc, source, work, "return-loop-only", 42)
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == RETURN_CORPUS_SHA256, "the published return corpus changed")
    return len(fixtures), len(refused), corpus_sha256


def check_loop_conditionals(vm, compiler, work):
    x, y, z = ("load", 0), ("load", 1), ("load", 2)
    store_x, store_y, store_z = ("store", 0), ("store", 1), ("store", 2)
    maximum = (1 << 63) - 1
    cases = (
        ("loop-if-assign", "var x=0; while x<6 { x=x+1; if x==6 { x=x*7; } } x",
         (0, ("while", (x, 6), "<", (
             x, 1, "+", store_x, ("loop-if", (x, 6), "==", (x, 7, "*", store_x)),
         )), x)),
        ("loop-if-skips-overflow", f"var x=42; while x>0 {{ if -1>=0 {{ x={maximum}+1; }} break; }} x",
         (42, ("while", (x, 0), ">", (
             ("loop-if", (-1, 0), ">=", (maximum, 1, "+", store_x)), "break",
         )), x)),
        ("loop-if-break", "var x=0; while x<100 { x=x+1; if x<0 { break; } if x==42 { break } } x",
         (0, ("while", (x, 100), "<", (
             x, 1, "+", store_x, ("loop-if", (x, 0), "<", ("break",)),
             ("loop-if", (x, 42), "==", ("break",)),
         )), x)),
        ("loop-if-continue", "var i=0; var s=0; while i<12 { i=i+1; if i%2!=0 { continue }; s=s+i; } s",
         (0, 0, ("while", (x, 12), "<", (
             x, 1, "+", store_x, ("loop-if", (x, 2, "%", 0), "!=", ("continue",)),
             y, x, "+", store_y,
         )), y)),
        ("loop-if-return", "var x=0; while x<10 { x=x+1; if x>=6 { if x<=6 { return x*7; } } } 0",
         (0, ("while", (x, 10), "<", (
             x, 1, "+", store_x,
             ("loop-if", (x, 6), ">=", (("loop-if", (x, 6), "<=", (x, 7, "*", "return")),)),
         )), 0)),
        ("loop-if-inner-break",
         "var i=0; var j=0; var s=0; while i<6 { j=0; while j<20 { j=j+1; if j==7 { break; } } "
         "s=s+j; i=i+1; } s",
         (0, 0, 0, ("while", (x, 6), "<", (
             0, store_y, ("while", (y, 20), "<", (
                 y, 1, "+", store_y, ("loop-if", (y, 7), "==", ("break",)),
             )), z, y, "+", store_z, x, 1, "+", store_x,
         )), z)),
    )
    digest = hashlib.sha256()
    for name, body, postfix in cases:
        source = f"fn main() -> i64 {{ {body} }}".encode("ascii")
        expected = expected_expression_elf(postfix, local_frame=True)
        digest.update(check_native_case(vm, compiler, None, work, name, source, expected, 42))

    def nested_source(count):
        return b"fn main() -> i64 { while 1>2 { " + b"if 1>2 { " * count + b"} " * count + b"} 42 }"

    block = ()
    for _ in range(MAX_PAREN_DEPTH - 1):
        block = (("loop-if", (1, 2), ">", block),)
    expected = expected_expression_elf((("while", (1, 2), ">", block), 42))
    check_native_case(vm, compiler, None, work, "loop-if-depth-boundary",
                      nested_source(MAX_PAREN_DEPTH - 1), expected, 42)

    refused = (
        ("loop-if-missing-comparison", b"fn main() -> i64 { while 1>2 { if 1 { } } 42 }"),
        ("loop-if-checks-dead-assignment", b"fn main() -> i64 { let x=42; while 1>2 { if 1>2 { x=0; } } x }"),
        ("loop-if-expression-as-command", b"fn main() -> i64 { while 1>2 { if 1>2 { 0 } } 42 }"),
        ("loop-if-missing-braces", b"fn main() -> i64 { while 1>2 { if 1>2 break; } 42 }"),
        ("loop-if-depth-limit", nested_source(MAX_PAREN_DEPTH)),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == LOOP_IF_CORPUS_SHA256, "the published loop-if corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_loop_else(vm, compiler, work):
    x, y = ("load", 0), ("load", 1)
    store_x, store_y = ("store", 0), ("store", 1)
    maximum = (1 << 63) - 1
    cases = (
        ("loop-else-skips-false-arm",
         f"var x=0; while x<1 {{ if -1<0 {{ x=42; }} else {{ x={maximum}+1; }} }} x",
         (0, ("while", (x, 1), "<", (
             ("loop-if", (-1, 0), "<", (42, store_x), (maximum, 1, "+", store_x)),
         )), x), True),
        ("loop-else-skips-true-arm",
         f"var x=0; while x<1 {{ if 1<0 {{ x={maximum}+1; }} else {{ x=42; }} }} x",
         (0, ("while", (x, 1), "<", (
             ("loop-if", (1, 0), "<", (maximum, 1, "+", store_x), (42, store_x)),
         )), x), True),
        ("loop-else-both-arms-across-iterations",
         "var i=0; var s=0; while i<6 { i=i+1; if i%2==0 { s=s+10; } else { s=s+4; } } s",
         (0, 0, ("while", (x, 6), "<", (
             x, 1, "+", store_x,
             ("loop-if", (x, 2, "%", 0), "==", (y, 10, "+", store_y), (y, 4, "+", store_y)),
         )), y), True),
        ("loop-else-break-after-continues",
         "var i=0; while i<100 { i=i+1; if i<42 { continue } else { break } i=0; } i",
         (0, ("while", (x, 100), "<", (
             x, 1, "+", store_x, ("loop-if", (x, 42), "<", ("continue",), ("break",)),
             0, store_x,
         )), x), True),
        ("loop-else-nested-return",
         "while 1<2 { if 1<2 { if 1>2 { return 0; } else { return 42; } } else { return 1; } } 0",
         (("while", (1, 2), "<", (
             ("loop-if", (1, 2), "<", (
                 ("loop-if", (1, 2), ">", (0, "return"), (42, "return")),
             ), (1, "return")),
         )), 0), False),
        ("loop-else-empty-and-pending-statements",
         "var else_value=0; while else_value<1 { if 1>2 { }\nelse { }; "
         "if 1<2 { } else_value=42; if 1>2 { } break } else_value",
         (0, ("while", (x, 1), "<", (
             ("loop-if", (1, 2), ">", (), ()), ("loop-if", (1, 2), "<", ()), 42, store_x,
             ("loop-if", (1, 2), ">", ()), "break",
         )), x), True),
    )
    digest = hashlib.sha256()
    for name, body, postfix, frame in cases:
        source = f"fn main() -> i64 {{ {body} }}".encode("ascii")
        expected = expected_expression_elf(postfix, local_frame=frame)
        digest.update(check_native_case(vm, compiler, None, work, name, source, expected, 42))

    refused = (
        ("loop-else-body-required", b"fn main() -> i64 { while 1>2 { if 1<2 { } else break; } 42 }"),
        ("loop-else-duplicate", b"fn main() -> i64 { while 1>2 { if 1<2 { } else { } else { } } 42 }"),
        ("loop-else-orphan", b"fn main() -> i64 { while 1>2 { else { } } 42 }"),
        ("loop-else-after-semicolon", b"fn main() -> i64 { while 1>2 { if 1<2 { }; else { } } 42 }"),
        ("loop-else-dead-assignment", b"fn main() -> i64 { let x=42; while 1>2 { if 1<2 { } else { x=0; } } x }"),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == LOOP_ELSE_CORPUS_SHA256, "the published loop-else corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_loop_else_if(vm, compiler, work):
    x, store_x = ("load", 0), ("store", 0)
    maximum = (1 << 63) - 1
    cases = (
        ("loop-else-if-skips-later-condition",
         f"var x=0; while x<1 {{ if 1<2 {{ x=42; }} else if {maximum}+1>0 {{ x=1; }} else {{ x=2; }} }} x",
         (0, ("while", (x, 1), "<", (
             ("loop-if", (1, 2), "<", (42, store_x), (
                 ("loop-if", (maximum, 1, "+", 0), ">", (1, store_x), (2, store_x)),
             )),
         )), x), True),
        ("loop-else-if-selects-middle-arm",
         "var x=0; while x<1 { if 2<1 { x=1; } else if -1<0 { x=42; } else { x=2; } } x",
         (0, ("while", (x, 1), "<", (
             ("loop-if", (2, 1), "<", (1, store_x), (
                 ("loop-if", (-1, 0), "<", (42, store_x), (2, store_x)),
             )),
         )), x), True),
        ("loop-else-if-selects-fallback",
         "var x=0; while x<1 { if 2<1 { x=1; } else if 3<2 { x=2; } "
         "else if 4<3 { x=3; } else { x=42; } } x",
         (0, ("while", (x, 1), "<", (
             ("loop-if", (2, 1), "<", (1, store_x), (
                 ("loop-if", (3, 2), "<", (2, store_x), (
                     ("loop-if", (4, 3), "<", (3, store_x), (42, store_x)),
                 )),
             )),
         )), x), True),
        ("loop-else-if-keeps-loop-targets",
         "var i=0; while i<60 { i=i+1; if i<42 { continue } else if i==42 { break } else { return 0 } } i",
         (0, ("while", (x, 60), "<", (
             x, 1, "+", store_x, ("loop-if", (x, 42), "<", ("continue",), (
                 ("loop-if", (x, 42), "==", ("break",), (0, "return")),
             )),
         )), x), True),
        ("loop-else-if-falls-through-to-break",
         "var x=42; while x>0 { if 1>2 { x=0; } else if 2>3 { x=1; } break } x",
         (42, ("while", (x, 0), ">", (
             ("loop-if", (1, 2), ">", (0, store_x), (("loop-if", (2, 3), ">", (1, store_x)),)),
             "break",
         )), x), True),
        ("loop-else-if-returns",
         "while 1<2 { if 1>2 { break } else if 2>3 { continue } else if 3>2 { return 42 } } 0",
         (("while", (1, 2), "<", (
             ("loop-if", (1, 2), ">", ("break",), (
                 ("loop-if", (2, 3), ">", ("continue",), (
                     ("loop-if", (3, 2), ">", (42, "return")),
                 )),
             )),
         )), 0), False),
    )
    digest = hashlib.sha256()
    for name, body, postfix, frame in cases:
        source = f"fn main() -> i64 {{ {body} }}".encode("ascii")
        expected = expected_expression_elf(postfix, local_frame=frame)
        digest.update(check_native_case(vm, compiler, None, work, name, source, expected, 42))

    def chain_source(length):
        return (b"fn main() -> i64 { while 1>2 { if 1>2 { }"
                + b" else if 1>2 { }" * (length - 1) + b" else { } } 42 }")

    chain = ()
    for _ in range(MAX_PAREN_DEPTH - 1):
        chain = (("loop-if", (1, 2), ">", (), chain),)
    expected = expected_expression_elf((("while", (1, 2), ">", chain), 42))
    check_native_case(vm, compiler, None, work, "loop-else-if-depth-boundary",
                      chain_source(MAX_PAREN_DEPTH - 1), expected, 42)

    refused = (
        ("loop-else-if-missing-condition", b"fn main() -> i64 { while 1>2 { if 1<2 { } else if { } } 42 }"),
        ("loop-else-if-requires-block", b"fn main() -> i64 { while 1>2 { if 1<2 { } else if 1>2 break; } 42 }"),
        ("loop-else-if-after-semicolon", b"fn main() -> i64 { while 1>2 { if 1<2 { }; else if 1<2 { } } 42 }"),
        ("loop-else-if-checks-dead-assignment",
         b"fn main() -> i64 { let x=42; while 1>2 { if 1<2 { } else if 1>2 { x=0; } } x }"),
        ("loop-else-if-depth-limit", chain_source(MAX_PAREN_DEPTH)),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == LOOP_ELSE_IF_CORPUS_SHA256, "the published loop else-if corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_expression_else_if(vm, compiler, work):
    maximum = (1 << 63) - 1
    wide = (1 << 32) + 42
    arg = ("parameter", 1, 0)
    helper = ("f", (arg, 1, ("if", "==", (1,), (arg, 2, ("if", "==", (wide,), (0,))))))
    cases = (
        ("expression-else-if-skips-late-condition",
         f"fn main() -> i64 {{ if 1<2 {{ 42 }} else if {maximum}+1>0 {{ 0 }} else {{ 1 }} }}",
         (1, 2, ("if", "<", (42,), (maximum, 1, "+", 0, ("if", ">", (0,), (1,))))),
         (), False),
        ("expression-else-if-as-product-operand",
         "fn main() -> i64 { 2 * (if 1>2 { 100 } else if -1<0 { 21 } else { 0 }) }",
         (2, 1, 2, ("if", ">", (100,), (-1, 0, ("if", "<", (21,), (0,)))), "*"),
         (), False),
        ("expression-else-if-fallback-in-local",
         "fn main() -> i64 { let x=if 1>2 { 0 } else if 2>3 { 1 } else if 3>4 { 2 } else { 42 }; x }",
         (1, 2, ("if", ">", (0,), (2, 3, ("if", ">", (1,), (3, 4, ("if", ">", (2,), (42,)))))),
          ("load", 0)),
         (), True),
        ("expression-else-if-wide-helper-result",
         f"fn f(n:i64) -> i64 {{ if n==1 {{ 1 }} else if n==2 {{ {wide} }} else {{ 0 }} }} "
         f"fn main() -> i64 {{ if f(2)=={wide} {{ 42 }} else {{ 0 }} }}",
         (2, ("call", "f", 1), wide, ("if", "==", (42,), (0,))),
         (helper,), False),
        ("expression-else-if-in-comparison",
         "fn main() -> i64 { if 1>2 { 0 } else if (if 1>2 { 0 } else if 1<2 { 42 } else { 1 })==42 "
         "{ 42 } else { 0 } }",
         (1, 2, ("if", ">", (0,), (
             1, 2, ("if", ">", (0,), (1, 2, ("if", "<", (42,), (1,)))),
             42, ("if", "==", (42,), (0,)),
         ))),
         (), False),
    )
    digest = hashlib.sha256()
    for name, source, postfix, functions, frame in cases:
        expected = expected_expression_elf(postfix, local_frame=frame, functions=functions)
        digest.update(check_native_case(vm, compiler, None, work, name, source.encode("ascii"), expected, 42))

    source = f"fn main() -> i64 {{ if 1>2 {{ 0 }} else if 1<2 {{ {maximum}+1 }} else {{ 42 }} }}".encode("ascii")
    expected = expected_expression_elf((
        1, 2, ("if", ">", (0,), (1, 2, ("if", "<", (maximum, 1, "+"), (42,)))),
    ))
    check_native_case(vm, compiler, None, work, "expression-else-if-selected-overflow", source,
                      expected, 1, overflow_message("+"))

    def chain_source(length):
        return (b"fn main() -> i64 { if 1>2 { 0 }"
                + b" else if 1>2 { 0 }" * (length - 1) + b" else { 42 } }")

    chain = (42,)
    for _ in range(MAX_PAREN_DEPTH):
        chain = (1, 2, ("if", ">", (0,), chain))
    check_native_case(vm, compiler, None, work, "expression-else-if-depth-boundary",
                      chain_source(MAX_PAREN_DEPTH), expected_expression_elf(chain), 42)

    refused = (
        ("expression-else-if-needs-fallback",
         b"fn main() -> i64 { if 1<2 { 42 } else if 2<3 { 0 } }"),
        ("expression-else-if-needs-condition",
         b"fn main() -> i64 { if 1<2 { 42 } else if { 0 } else { 1 } }"),
        ("expression-else-if-needs-block",
         b"fn main() -> i64 { if 1<2 { 42 } else if 2<3 0 else { 1 } }"),
        ("expression-else-if-checks-dead-arm",
         b"fn main() -> i64 { if 1<2 { 42 } else if 2<3 { missing } else { 1 } }"),
        ("expression-else-if-depth-limit", chain_source(MAX_PAREN_DEPTH + 1)),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == EXPRESSION_ELSE_IF_CORPUS_SHA256, "the published expression else-if corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_hex_literals(vm, compiler, work):
    maximum = (1 << 63) - 1
    minimum = -(1 << 63)
    cases = (
        ("hex-compact", "0x2a", expected_elf(42)),
        ("hex-uppercase", "0X2A + 0", expected_expression_elf((42, 0, "+"))),
        ("hex-separators-and-leading-zeroes", "0x0000_0000_0000_002A", expected_elf(42)),
        ("hex-negative", "-0x2a + 0x54", expected_expression_elf((-42, 84, "+"))),
        ("hex-signed-maximum", "0x7fFf_FfFf_fFfF_FfFf - 9223372036854775807 + 42",
         expected_expression_elf((maximum, maximum, "-", 42, "+"))),
        ("hex-signed-minimum", "-0x8000_0000_0000_0000 + 0x7fff_ffff_ffff_ffff + 43",
         expected_expression_elf((minimum, maximum, "+", 43, "+"))),
        ("hex-wide-comparison", "if 0x1_0000_002a == 4294967338 { 42 } else { 0 }",
         expected_expression_elf((4294967338, 4294967338, ("if", "==", (42,), (0,))))),
    )
    digest = hashlib.sha256()
    for name, body, expected in cases:
        source = f"fn main() -> i64 {{ {body} }}".encode("ascii")
        digest.update(check_native_case(vm, compiler, None, work, name, source, expected, 42))

    source = b"fn main() -> i64 { -(-0x8000_0000_0000_0000) }"
    expected = expected_expression_elf((minimum, "neg"), unary_handler=True)
    check_native_case(vm, compiler, None, work, "hex-minimum-negation-overflow", source,
                      expected, 1, overflow_message("unary -"))

    refused = (
        ("hex-missing-digits", b"0x"),
        ("hex-invalid-digit", b"0xg"),
        ("hex-invalid-suffix", b"0x2ag"),
        ("hex-leading-separator", b"0x_2a"),
        ("hex-trailing-separator", b"0x2a_"),
        ("hex-consecutive-separators", b"0x2__a"),
        ("hex-signed-underflow", b"-0x8000000000000001"),
        ("hex-64-bit-wraparound", b"0x1000000000000002a"),
    )
    for name, literal in refused:
        source = b"fn main() -> i64 { " + literal + b" }"
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == HEX_CORPUS_SHA256, "the published hexadecimal corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_binary_and_octal_literals(vm, compiler, work):
    maximum = (1 << 63) - 1
    minimum = -(1 << 63)
    cases = (
        ("binary-compact", "0b101010", expected_elf(42)),
        ("octal-compact", "0o52", expected_elf(42)),
        ("binary-uppercase-and-separators", "0B0010_1010 + 0", expected_expression_elf((42, 0, "+"))),
        ("octal-uppercase-and-separators", "0O0_5_2 + 0", expected_expression_elf((42, 0, "+"))),
        ("mixed-radices", "-0b101010 + 0o124 + 0x2a - 42",
         expected_expression_elf((-42, 84, "+", 42, "+", 42, "-"))),
        ("binary-signed-limits", f"-0b{-minimum:b} + 0b{maximum:b} + 43",
         expected_expression_elf((minimum, maximum, "+", 43, "+"))),
        ("octal-signed-limits", f"-0o{-minimum:o} + 0o{maximum:o} + 43",
         expected_expression_elf((minimum, maximum, "+", 43, "+"))),
        ("octal-wide-comparison", "if 0o40_000_000_052 == 4294967338 { 42 } else { 0 }",
         expected_expression_elf((4294967338, 4294967338, ("if", "==", (42,), (0,))))),
    )
    digest = hashlib.sha256()
    for name, body, expected in cases:
        source = f"fn main() -> i64 {{ {body} }}".encode("ascii")
        digest.update(check_native_case(vm, compiler, None, work, name, source, expected, 42))

    refused = (
        ("binary-empty", "0b"),
        ("octal-empty", "0o"),
        ("binary-bad-digit", "0b1012"),
        ("octal-bad-digit", "0o78"),
        ("binary-leading-separator", "0b_1"),
        ("octal-trailing-separator", "0o7_"),
        ("binary-repeated-separator", "0b1__0"),
        ("octal-separator-before-invalid-digit", "0o7_8"),
        ("binary-64-bit-wraparound", f"0b{(1 << 64) + 42:b}"),
        ("binary-signed-underflow", f"-0b{1 - minimum:b}"),
        ("octal-signed-underflow", f"-0o{1 - minimum:o}"),
        ("octal-64-bit-wraparound", f"0o{(1 << 64) + 42:o}"),
    )
    for name, literal in refused:
        source = f"fn main() -> i64 {{ {literal} }}".encode("ascii")
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == BIN_OCT_CORPUS_SHA256, "the published binary and octal corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_decimal_separators(vm, compiler, work):
    maximum = (1 << 63) - 1
    minimum = -(1 << 63)
    cases = (
        ("decimal-separated-compact", "4_2", expected_elf(42)),
        ("decimal-separated-leading-zero", "0_0_42", expected_elf(42)),
        ("decimal-separated-negative", "-4_2 + 8_4", expected_expression_elf((-42, 84, "+"))),
        ("decimal-separated-i64-limits", f"{minimum:_} + {maximum:_} + 4_3",
         expected_expression_elf((minimum, maximum, "+", 43, "+"))),
        ("decimal-separated-wide-comparison", "if 4_294_967_338 == 0x1_0000_002a { 42 } else { 0 }",
         expected_expression_elf((4294967338, 4294967338, ("if", "==", (42,), (0,))))),
        ("decimal-separated-next-line-identifier", "let _42 = 4_2\n_42",
         expected_expression_elf((42, ("load", 0)), local_frame=True)),
    )
    digest = hashlib.sha256()
    for name, body, expected in cases:
        source = f"fn main() -> i64 {{ {body} }}".encode("ascii")
        digest.update(check_native_case(vm, compiler, None, work, name, source, expected, 42))

    source = f"fn main() -> i64 {{ {maximum:_} + 1 }}".encode("ascii")
    expected = expected_expression_elf((maximum, 1, "+"))
    check_native_case(vm, compiler, None, work, "decimal-separated-add-overflow", source,
                      expected, 1, overflow_message("+"))

    refused = (
        ("decimal-separated-trailing", "42_"),
        ("decimal-separated-zero-trailing", "0_"),
        ("decimal-separated-repeated", "4__2"),
        ("decimal-separated-next-to-letter", "4_a"),
        ("decimal-separated-next-to-space", "4_ 2"),
        ("decimal-separated-before-prefix", "0_x2a"),
        ("decimal-separated-positive-overflow", f"{maximum + 1:_}"),
        ("decimal-separated-negative-overflow", f"{minimum - 1:_}"),
    )
    for name, literal in refused:
        source = f"fn main() -> i64 {{ {literal} }}".encode("ascii")
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == DECIMAL_SEPARATOR_CORPUS_SHA256, "the published decimal separator corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_line_comments(vm, compiler, work):
    x = ("load", 0)
    division = expected_expression_elf((84, 2, "/"))
    cases = (
        ("comments-around-program", b"// { ignored }\nfn main() -> i64 { 42 }// at EOF", expected_elf(42)),
        ("comment-separates-function-keyword", b"fn// name follows\nmain() -> i64 { 42 }", expected_elf(42)),
        ("comment-adjacent-to-division", b"fn main() -> i64 { 84/2// ignored / 0\n}", division),
        ("comment-after-division-operator", b"fn main() -> i64 { 84 / // divisor follows\n2 }", division),
        ("comment-terminates-statements",
         b"fn main() -> i64 { var x=40// declaration\r\nx=x+2// assignment\rx }",
         expected_expression_elf((40, x, 2, "+", ("store", 0), x), local_frame=True)),
        ("comment-before-else",
         b"fn main(// no parameters\n) -> // type follows\ni64 { if 1<2 {42}// next arm\nelse {0} }",
         expected_expression_elf((1, 2, ("if", "<", (42,), (0,))))),
        ("empty-comment-at-eof", b"fn main() -> i64 {42}//", expected_elf(42)),
    )
    digest = hashlib.sha256()
    for name, source, expected in cases:
        digest.update(check_native_case(vm, compiler, None, work, name, source, expected, 42))

    refused = (
        ("comment-eof-before-close", b"fn main() -> i64 { 42 // }"),
        ("comment-only-program", b"// fn main() -> i64 { 42 }"),
        ("single-trailing-slash", b"fn main() -> i64 { 42 }/"),
        ("division-eof-before-operand", b"fn main() -> i64 { 42 /"),
        ("comment-splits-comparison-operator", b"fn main() -> i64 { if 1=// split\n=1 {42} else {0} }"),
        ("comment-splits-radix-literal", b"fn main() -> i64 { 0x// split\n2a }"),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == LINE_COMMENT_CORPUS_SHA256, "the published line comment corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_block_comments(vm, compiler, work):
    x = ("load", 0)
    division = expected_expression_elf((84, 2, "/"))
    assignment = expected_expression_elf((40, x, 2, "+", ("store", 0), x), local_frame=True)
    cases = (
        ("blocks-around-program", b"/* ignored */fn main() -> i64 { 42 }/**/", expected_elf(42)),
        ("block-separates-function-keyword", b"fn/* name follows */main() -> i64 { 42 }", expected_elf(42)),
        ("block-before-division-operator", b"fn main() -> i64 { 84/**//2 }", division),
        ("block-after-division-operator", b"fn main() -> i64 { 84 / /* divisor follows */2 }", division),
        ("nested-blocks-and-line-comment", b"// /* ignored\nfn main() -> i64 { /* /* inner */ // { */42 }",
         expected_elf(42)),
        ("block-newlines-terminate-statements",
         b"fn main() -> i64 { var x=40/*\r\n declaration */x=x+2/* /*\r inner */ assignment */x }",
         assignment),
        ("block-preserves-preceding-newline",
         b"fn main() -> i64 { var x=40\n/* declaration */x=x+2\n/* assignment */x }",
         assignment),
    )
    digest = hashlib.sha256()
    for name, source, expected in cases:
        digest.update(check_native_case(vm, compiler, None, work, name, source, expected, 42))

    refused = (
        ("block-unterminated-after-program", b"fn main() -> i64 {42} /*"),
        ("block-outer-unclosed", b"fn main() -> i64 {42} /* outer /* inner */"),
        ("block-inner-unclosed", b"fn main() -> i64 {42} /* outer /* inner"),
        ("block-unmatched-close", b"fn main() -> i64 {42} */"),
        ("block-splits-arrow", b"fn main() -/* split */> i64 {42}"),
        ("block-splits-literal", b"fn main() -> i64 {0x/* split */2a}"),
        ("block-without-linebreak-is-not-a-terminator", b"fn main() -> i64 {var x=40/* inline */x=x+2; x}"),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == BLOCK_COMMENT_CORPUS_SHA256, "the published block comment corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_condition_and(vm, compiler, work):
    x, store_x = ("load", 0), ("store", 0)
    maximum = (1 << 63) - 1
    overflow_test = ((maximum, 1, "+", 0), ">")
    cases = (
        ("and-both-true", "if -1<0&&2==2 {42} else {0}",
         (("if", (((-1, 0), "<"), ((2, 2), "==")), (42,), (0,)),), False),
        ("and-skips-right-overflow", f"if 1>2 && {maximum}+1>0 {{0}} else {{42}}",
         (("if", (((1, 2), ">"), overflow_test), (0,), (42,)),), False),
        ("and-skips-third-after-false-second", f"if 1<2 && 2>3 && {maximum}+1>0 {{0}} else {{42}}",
         (("if", (((1, 2), "<"), ((2, 3), ">"), overflow_test), (0,), (42,)),), False),
        ("and-guarded-division", "if 0!=0 && /* skip */ 42/0>0 {0} else {42}",
         (("if", (((0, 0), "!="), ((42, 0, "/", 0), ">")), (0,), (42,)),), False),
        ("and-in-while", "var x=0; while x<6 && x<8 {x=x+1;} x*7",
         (0, ("while", (), (((x, 6), "<"), ((x, 8), "<")), (x, 1, "+", store_x)), x, 7, "*"), True),
        ("and-in-loop-if", "while 1<2 {if 2>1 && 0!=0 {return 0;} else {return 42;}} 1",
         (("while", (1, 2), "<", (
             ("loop-if", (), (((2, 1), ">"), ((0, 0), "!=")), (0, "return"), (42, "return")),
         )), 1), False),
    )
    digest = hashlib.sha256()
    for name, body, postfix, frame in cases:
        source = f"fn main() -> i64 {{ {body} }}".encode("ascii")
        expected = expected_expression_elf(postfix, local_frame=frame)
        digest.update(check_native_case(vm, compiler, None, work, name, source, expected, 42))

    source = f"fn main() -> i64 {{ if 1<2 && {maximum}+1>0 {{42}} else {{0}} }}".encode("ascii")
    expected = expected_expression_elf((("if", (((1, 2), "<"), overflow_test), (42,), (0,)),))
    check_native_case(vm, compiler, None, work, "and-evaluates-right-overflow", source,
                      expected, 1, overflow_message("+"))

    refused = (
        ("and-single-ampersand", "if 1<2 & 2<3 {42} else {0}"),
        ("and-split-token", "if 1<2 &/* split */& 2<3 {42} else {0}"),
        ("and-missing-right", "if 1<2 && {42} else {0}"),
        ("and-needs-comparisons", "if 1<2 && 3 {42} else {0}"),
        ("and-dead-unbound-name", "if 1>2 && missing<3 {42} else {0}"),
        ("and-not-an-integer-expression", "1 && 2"),
    )
    for name, body in refused:
        source = f"fn main() -> i64 {{ {body} }}".encode("ascii")
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == CONDITION_AND_CORPUS_SHA256, "the published conjunction corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_global_arrays(vm, compiler, work):
    src = b"var SRC: [i8; 16777216] = [0; 16777216]\n"
    byte_load = ("global-load", GLOBALS_BASE, 16777216, 1)
    cases = (
        ("global-array-declaration", src + b"fn main() -> i64 {42}",
         expected_elf(42, globals_size=16777216)),
        ("global-array-final-byte", src + b"fn main() -> i64 { SRC[16777215] + 42 }",
         expected_expression_elf((16777215, byte_load, 42, "+"), globals_size=16777216)),
        ("global-array-in-helper",
         b"var B: [i8; 3] = [0; 3]; var A: [i64; 2] = [0; 2]\n"
         b"fn read(n: i64) -> i64 { A[n] } fn main() -> i64 { read(1) + 42 }",
         expected_expression_elf((1, ("call", "read", 1), 42, "+"), globals_size=24,
                                 functions=(("read", (("parameter", 1, 0),
                                                       ("global-load", GLOBALS_BASE + 8, 2, 8))),))),
    )
    digest = hashlib.sha256()
    for name, source, expected in cases:
        digest.update(check_native_case(vm, compiler, None, work, name, source, expected, 42))

    for name, index in (("global-array-negative-index", -1), ("global-array-past-end", 16777216)):
        source = src + f"fn main() -> i64 {{ SRC[{index}] }}".encode("ascii")
        expected = expected_expression_elf((index, byte_load), globals_size=16777216)
        check_native_case(vm, compiler, None, work, name, source, expected, 1)

    refused = (
        ("global-array-byte-initializer-out-of-range", b"var A: [i8; 2] = [128; 2]\nfn main() -> i64 {42}"),
        ("global-array-length-mismatch", b"var A: [i8; 2] = [0; 3]\nfn main() -> i64 {42}"),
        ("global-array-zero-length", b"var A: [i8; 0] = [0; 0]\nfn main() -> i64 {42}"),
        ("global-array-too-large", b"var A: [i64; 134217729] = [0; 134217729]\nfn main() -> i64 {42}"),
        ("global-array-duplicate", src + src + b"fn main() -> i64 {42}"),
        ("global-array-requires-index", src + b"fn main() -> i64 {SRC}"),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == GLOBAL_ARRAY_CORPUS_SHA256, "the published zero-filled array corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_global_initializers(vm, compiler, work):
    scalar = ("global-scalar", GLOBALS_BASE)
    store = ("global-scalar-store", GLOBALS_BASE)
    cases = (
        ("global-scalar-zero", b"var N: i64 = 0\nfn main() -> i64 {N + 42}",
         expected_expression_elf((scalar, 42, "+"), globals_size=8)),
        ("global-scalar-initialized", b"var N: i64 = -3; fn main() -> i64 {N + 45}",
         expected_expression_elf((("global-fill", GLOBALS_BASE, 1, 8, -3),
                                  scalar, 45, "+"), globals_size=8)),
        ("global-scalar-constant-sum", b"var N: i64 = 0 - 1 + 44 - 1; fn main() -> i64 {N}",
         expected_expression_elf((("global-fill", GLOBALS_BASE, 1, 8, 42), scalar), globals_size=8)),
        ("global-scalar-helper-writes",
         b"var N: i64 = 40; fn inc() -> i64 {N=N+1; N} fn main() -> i64 {N=inc(); N=inc(); N}",
         expected_expression_elf((("global-fill", GLOBALS_BASE, 1, 8, 40),
                                  ("call", "inc"), store, ("call", "inc"), store, scalar),
                                 globals_size=8,
                                 functions=(("inc", (scalar, 1, "+", store, scalar)),))),
        ("global-scalar-local-shadow",
         b"var N: i64 = 7; fn main() -> i64 { var N=0; N=42; N }",
         expected_expression_elf((("global-fill", GLOBALS_BASE, 1, 8, 7), ("main-frame",),
                                  0, 42, ("store", 0), ("load", 0)), globals_size=8)),
        ("global-array-repeated-values",
         b"var A: [i8; 3] = [-2; 3]; var B: [i64; 2] = [44; 2]\nfn main() -> i64 {A[2]+B[1]}",
         expected_expression_elf((("global-fill", GLOBALS_BASE, 3, 1, -2),
                                  ("global-fill", GLOBALS_BASE + 8, 2, 8, 44),
                                  2, ("global-load", GLOBALS_BASE, 3, 1),
                                  1, ("global-load", GLOBALS_BASE + 8, 2, 8), "+"), globals_size=24)),
        ("global-array-short-zero-fill", b"var A: [i64; 64] = [0; 32]\nfn main() -> i64 {A[63]+42}",
         expected_expression_elf((63, ("global-load", GLOBALS_BASE, 64, 8), 42, "+"), globals_size=512)),
    )
    digest = hashlib.sha256()
    for name, source, expected in cases:
        digest.update(check_native_case(vm, compiler, None, work, name, source, expected, 42))

    def declarations(count):
        return b"".join(f"var G{i}: i64 = 0\n".encode("ascii") for i in range(count))

    check_native_case(vm, compiler, None, work, "global-count-boundary",
                      declarations(1024) + b"fn main() -> i64 {42}",
                      expected_elf(42, globals_size=1024 * 8), 42)
    refused = (
        ("scalar-rejects-index", b"var N: i64 = 1; fn main() -> i64 {N[0]}"),
        ("scalar-initializer-unknown-name", b"var N: i64 = 1+x; fn main() -> i64 {42}"),
        ("scalar-initializer-add-overflow", b"var N: i64 = 9223372036854775807+1; fn main() -> i64 {42}"),
        ("scalar-initializer-sub-overflow", b"var N: i64 = -9223372036854775808-1; fn main() -> i64 {42}"),
        ("scalar-immutable-shadow", b"var N: i64 = 1; fn main() -> i64 {let N=2; N=42; N}"),
        ("scalar-parameter-shadow", b"var N: i64 = 1; fn f(N:i64) -> i64 {N=42; N} fn main() -> i64 {42}"),
        ("global-array-short-nonzero-fill", b"var A: [i64; 64] = [1; 32]\nfn main() -> i64 {42}"),
        ("global-count-over-limit", declarations(1025) + b"fn main() -> i64 {42}"),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == GLOBAL_INITIALIZER_CORPUS_SHA256, "the published global initializer corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_indexed_stores(vm, compiler, work):
    array64 = b"var A: [i64; 2] = [0; 2]; "
    array8 = b"var A: [i8; 2] = [0; 2]; "
    ptr64, load64 = ("global-store-address", GLOBALS_BASE, 2, 8), ("global-load", GLOBALS_BASE, 2, 8)
    ptr8, load8 = ("global-store-address", GLOBALS_BASE, 2, 1), ("global-load", GLOBALS_BASE, 2, 1)
    store64, store8 = ("global-store", 8), ("global-store", 1)
    i = ("load", 0)
    cases = (
        ("indexed-store-and-tail-subtraction",
         array64 + b"fn main() -> i64 {A[1]=45; A[1]-3}",
         (1, ptr64, 45, store64, 1, load64, 3, "-"), 16),
        ("indexed-store-byte-sign",
         array8 + b"fn main() -> i64 {A[1]=-128; A[1]+170}",
         (1, ptr8, -128, store8, 1, load8, 170, "+"), 2),
        ("indexed-usize-loop-copy",
         array64 + b"var B: [i64; 2] = [21; 2]; fn main() -> i64 {var i=0;"
                   b" while i<2 {A[(0+i) as usize]=B[i as usize]; i=i+1;} A[0]+A[1]}",
         (("global-fill", GLOBALS_BASE + 16, 2, 8, 21), ("main-frame",), 0,
          ("while", (i, 2), "<", (0, i, "+", ptr64, i, ("global-load", GLOBALS_BASE + 16, 2, 8),
                                   store64, i, 1, "+", ("store", 0))), 0, load64, 1, load64, "+"), 32),
        ("indexed-load-then-multiply",
         b"var A: [i64; 1] = [21; 1]; fn main() -> i64 {A[0 as usize]*2}",
         (("global-fill", GLOBALS_BASE, 1, 8, 21), 0, ("global-load", GLOBALS_BASE, 1, 8), 2, "*"), 8),
        ("indexed-store-full-i64",
         array64 + b"fn main() -> i64 {A[1]=4294967338; if A[1]==4294967338 {42} else {0}}",
         (1, ptr64, 4294967338, store64, 1, load64, 4294967338, ("if", "==", (42,), (0,))), 16),
    )
    digest = hashlib.sha256()
    for name, source, postfix, storage in cases:
        expected = expected_expression_elf(postfix, globals_size=storage)
        digest.update(check_native_case(vm, compiler, None, work, name, source, expected, 42))

    checks = (
        ("indexed-write-checks-before-rhs", array64 + b"fn main() -> i64 {A[-1 as usize]=1/0; 42}",
         (-1, ptr64, 1, 0, "/", store64, 42), 16),
        ("indexed-write-past-end", array64 + b"fn main() -> i64 {A[2]=42; 42}",
         (2, ptr64, 42, store64, 42), 16),
        ("indexed-byte-overflow", array8 + b"fn main() -> i64 {A[0]=128; 42}",
         (0, ptr8, 128, store8, 42), 2),
        ("indexed-byte-underflow", array8 + b"fn main() -> i64 {A[0]=-129; 42}",
         (0, ptr8, -129, store8, 42), 2),
    )
    for name, source, postfix, storage in checks:
        expected = expected_expression_elf(postfix, globals_size=storage)
        check_native_case(vm, compiler, None, work, name, source, expected, 1)

    refused = (
        ("indexed-write-to-scalar", b"var A: i64=0; fn main() -> i64 {A[0]=42; 42}"),
        ("indexed-write-to-shadow", array64 + b"fn main() -> i64 {var A=0; A[0]=42; 42}"),
        ("indexed-write-missing-value", array64 + b"fn main() -> i64 {A[0]=; 42}"),
        ("indexed-cast-unsupported-target", array64 + b"fn main() -> i64 {A[0 as i32]}"),
        ("indexed-cast-respects-token-boundary", array64 + b"fn main() -> i64 {A[0 asusize]}"),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == INDEXED_STORE_CORPUS_SHA256, "the published indexed store corpus changed")
    return len(cases), len(refused), len(checks), corpus_sha256


def check_unit_helpers(vm, compiler, work):
    scalar = ("global-scalar", GLOBALS_BASE)
    store = ("global-scalar-store", GLOBALS_BASE)
    parameter = ("parameter", 1, 0)
    cases = (
        ("unit-empty", b"fn noop() {} fn main() -> i64 {noop(); 42}",
         (("unit-call", "noop"), 42), (("noop", (), False),), 0),
        ("unit-explicit-mutation", b"var N: i64=0; fn set_value(v:i64) with Mut {N=v;} "
                                   b"fn main() -> i64 {set_value(42); N}",
         (42, ("unit-call", "set_value", 1), scalar), (("set_value", (parameter, store), False),), 8),
        ("unit-early-return", b"var N: i64=0; fn set_value(v:i64) with Mut {N=v; return; N=0;} "
                              b"fn main() -> i64 {set_value(42); N}",
         (42, ("unit-call", "set_value", 1), scalar),
         (("set_value", (parameter, store, "return", 0, store), False),), 8),
        ("unit-call-in-loop", b"var N: i64=0; fn step() with Mut {N=N+7;} "
                              b"fn main() -> i64 {while N<42 {step();} N}",
         (("while", (scalar, 42), "<", (("unit-call", "step"),)), scalar),
         (("step", (scalar, 7, "+", store), False),), 8),
        ("unit-then-value-call", b"var N: i64=0; fn set_value(v:i64) with Mut {N=v;} "
                                 b"fn get() -> i64 with Panic, Mut {set_value(42); N} "
                                 b"fn main() -> i64 {get()}",
         (("call", "get"),),
         (("set_value", (parameter, store), False), ("get", (42, ("unit-call", "set_value", 1), scalar))), 8),
    )
    digest = hashlib.sha256()
    for name, source, postfix, functions, storage in cases:
        expected = expected_expression_elf(postfix, globals_size=storage, functions=functions)
        digest.update(check_native_case(vm, compiler, None, work, name, source, expected, 42))

    refused = (
        ("unit-as-value", b"fn noop() {} fn main() -> i64 {noop()+42}"),
        ("unit-initializer-value", b"fn noop() {} fn main() -> i64 {let x=noop(); 42}"),
        ("unit-wrong-arity", b"fn noop() {} fn main() -> i64 {noop(1); 42}"),
        ("unit-valued-return", b"fn noop() {return 42;} fn main() -> i64 {42}"),
        ("unit-valued-tail", b"fn noop() {42} fn main() -> i64 {42}"),
        ("unit-main", b"fn main() {}"),
        ("unit-unknown-effect", b"fn noop() with Unknown {} fn main() -> i64 {42}"),
        ("unit-duplicate-effect", b"fn noop() with Mut, Mut {} fn main() -> i64 {42}"),
        ("unit-missing-mut-effect", b"var N:i64=0; fn f() with Panic {N=42;} fn main() -> i64 {42}"),
        ("unit-missing-inferred-mutation", b"var N:i64=0; fn step() {N=42;} "
                                           b"fn relay() {step();} "
                                           b"fn f() with Panic {relay();} fn main() -> i64 {42}"),
        ("unit-missing-callee-panic", b"fn f() with Panic {} fn g() with Mut {f();} fn main() -> i64 {42}"),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == UNIT_HELPER_CORPUS_SHA256, "the published unit helper corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_bitwise(vm, compiler, work):
    cases = (
        ("bitwise-or", "34|10", (34, 10, "|")),
        ("bitwise-and", "58&47", (58, 47, "&")),
        ("bitwise-xor", "63^21", (63, 21, "^")),
        ("bitwise-precedence", "(32 | 2 ^ 9 & 11) - 1",
         (32, 2, 9, 11, "&", "^", "|", 1, "-")),
        ("bitwise-after-arithmetic", "40+2 & 63", (40, 2, "+", 63, "&")),
        ("bitwise-full-width", "if -1 & 0x1_0000_002a == 4294967338 {42} else {0}",
         (-1, 4294967338, "&", 4294967338, ("if", "==", (42,), (0,)))),
        ("bitwise-and-short-circuit", "if 43&42==42&&32|10==42 {42} else {0}",
         (("if", (((43, 42, "&", 42), "=="), ((32, 10, "|", 42), "==")), (42,), (0,)),)),
    )
    digest = hashlib.sha256()
    for name, body, postfix in cases:
        source = f"fn main() -> i64 {{ {body} }}".encode("ascii")
        digest.update(check_native_case(vm, compiler, None, work, name, source,
                                        expected_expression_elf(postfix), 42))

    refused = (
        ("bitwise-missing-right", "42|"),
        ("bitwise-logical-and-needs-comparisons", "42&&2"),
        ("bitwise-duplicate-xor", "42^^2"),
        ("bitwise-unknown-value", "42|missing"),
    )
    for name, body in refused:
        source = f"fn main() -> i64 {{ {body} }}".encode("ascii")
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == BITWISE_CORPUS_SHA256, "the published bitwise corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_body_conditionals(vm, compiler, work):
    x, store_x = ("load", 0), ("store", 0)
    load = ("global-scalar", GLOBALS_BASE)
    store = ("global-scalar-store", GLOBALS_BASE)
    array_load = ("global-load", GLOBALS_BASE, 1, 8)
    array_store = ("global-store-address", GLOBALS_BASE, 1, 8)
    cases = (
        ("body-if-guard-taken", b"fn main() -> i64 { if 1<2 {return 42} 0 }",
         (("loop-if", (1, 2), "<", (42, "return")), 0), (), 0, False),
        ("body-if-guard-falls-through", b"fn main() -> i64 { if 1>2 {return 0} 42 }",
         (("loop-if", (1, 2), ">", (0, "return")), 42), (), 0, False),
        ("body-if-guard-followed-by-local", b"fn main() -> i64 {if 1>2 {return 0}\nlet x=42; x}",
         (("loop-if", (1, 2), ">", (0, "return")), ("main-frame",), 42, x), (), 0, False),
        ("body-if-local-mutation", b"fn main() -> i64 {var x=0; if 1>2 {x=1;} else {x=42;} x}",
         (0, ("loop-if", (1, 2), ">", (1, store_x), (42, store_x)), x), (), 0, True),
        ("body-if-indexed-mutation", b"var A:[i64;1]=[0;1]; fn main() -> i64 {if 1<2 {A[0]=42;} A[0]}",
         (("loop-if", (1, 2), "<", (0, array_store, 42, ("global-store", 8))), 0, array_load),
         (), 8, False),
        ("body-if-nested-command", b"fn main() -> i64 {if 1<2 {if 3>2 {return 42} return 1;} 0}",
         (("loop-if", (1, 2), "<", (("loop-if", (3, 2), ">", (42, "return")), 1, "return")), 0),
         (), 0, False),
        ("body-if-value-index-then-arithmetic",
         b"var A:[i64;1]=[21;1]; fn main() -> i64 {if 1<2 {A[0]} else {0} * 2}",
         (("global-fill", GLOBALS_BASE, 1, 8, 21), 1, 2,
          ("if", "<", (0, array_load), (0,)), 2, "*"), (), 8, False),
        ("body-if-call-and-interleaved-global",
         b"fn earlier() -> i64 {42} var N:i64=0; fn set() with Mut {N=earlier();} "
         b"fn main() -> i64 {if 1<2 {set();} N}",
         (("loop-if", (1, 2), "<", (("unit-call", "set"),)), load),
         (("earlier", (42,)), ("set", (("call", "earlier"), store), False)), 8, False),
    )
    digest = hashlib.sha256()
    for name, source, postfix, functions, storage, frame in cases:
        expected = expected_expression_elf(postfix, globals_size=storage, functions=functions, local_frame=frame)
        digest.update(check_native_case(vm, compiler, None, work, name, source, expected, 42))

    refused = (
        ("body-if-break-outside-loop", b"fn main() -> i64 {if 1<2 {break;} 42}"),
        ("body-if-continue-outside-loop", b"fn main() -> i64 {if 1<2 {continue;} 42}"),
        ("body-if-missing-fallthrough-value", b"fn main() -> i64 {if 1<2 {return 42;}}"),
        ("body-if-mixed-arms", b"fn main() -> i64 {if 1<2 {return 42;} else {0} 42}"),
        ("body-if-malformed-dead-arm", b"fn main() -> i64 {if 1>2 {return missing;} 42}"),
        ("global-conflicts-with-earlier-helper", b"fn f() -> i64 {1} var f:i64=0; fn main() -> i64 {42}"),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == BODY_IF_CORPUS_SHA256, "the published body conditional corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_shifts_and_casts(vm, compiler, work):
    cases = (
        ("shift-left", b"fn main() -> i64 {21 << 1}", (21, 1, "<<"), 0),
        ("shift-right-signed", b"fn main() -> i64 {(-3 >> 1) + 44}", (-3, 1, ">>", 44, "+"), 0),
        ("shift-precedence", b"fn main() -> i64 {1+20<<1 & 63}", (1, 20, "+", 1, "<<", 63, "&"), 0),
        ("shift-boundary-and-associativity", b"fn main() -> i64 {(-1 << 63 >> 63) + 43}",
         (-1, 63, "<<", 63, ">>", 43, "+"), 0),
        ("shift-in-comparison", b"fn main() -> i64 {if 84>>1<=42 {42} else {0}}",
         (84, 1, ">>", 42, ("if", "<=", (42,), (0,))), 0),
        ("cast-i8-load-to-i64",
         b"var A:[i8;1]=[-2;1]; fn main() -> i64 {(A[0 as usize] as i64 >> 0) + 44}",
         (("global-fill", GLOBALS_BASE, 1, 1, -2), 0, ("global-load", GLOBALS_BASE, 1, 1),
          0, ">>", 44, "+"), 1),
        ("cast-after-pending-global-load", b"var A:[i64;1]=[42;1]; fn main() -> i64 {A[0] as i64}",
         (("global-fill", GLOBALS_BASE, 1, 8, 42), 0, ("global-load", GLOBALS_BASE, 1, 8)), 8),
    )
    digest = hashlib.sha256()
    for name, source, postfix, storage in cases:
        expected = expected_expression_elf(postfix, globals_size=storage)
        digest.update(check_native_case(vm, compiler, None, work, name, source, expected, 42))

    runtime_refused = (("shift-negative-count", ">>", -1), ("shift-count-equals-width", "<<", 64))
    for name, operator, count in runtime_refused:
        source = f"fn main() -> i64 {{42 {operator} {count}}}".encode("ascii")
        expected = expected_expression_elf((42, count, operator))
        check_native_case(vm, compiler, None, work, name, source, expected, 1)

    refused = (
        ("shift-missing-right", b"fn main() -> i64 {42 >>}"),
        ("shift-split-token", b"fn main() -> i64 {21 </* gap */< 1}"),
        ("cast-unsupported-target", b"fn main() -> i64 {42 as i32}"),
        ("cast-usize-outside-index", b"fn main() -> i64 {42 as usize}"),
        ("cast-usize-nonterminal", b"var A:[i64;2]=[0;2]; fn main() -> i64 {A[0 as usize+1]}"),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == SHIFT_CAST_CORPUS_SHA256, "the published shift and cast corpus changed")
    return len(cases), len(refused), len(runtime_refused), corpus_sha256


def check_bool_and_or(vm, compiler, work):
    maximum = (1 << 63) - 1
    n = ("parameter", 1, 0)
    probe = ("probe", (
        ("loop-if", (), ("or", (((n, 0), "<"),), (((n, 2), "=="),)), (
            ("bool-value", (((1,), "bool"),)), "return",
        )),
        ("bool-value", (((n, 3), "=="),)), "return",
    ))
    cases = (
        ("or-skips-right-overflow",
         f"fn main() -> i64 {{if 1<2 || {maximum}+1>0 {{42}} else {{0}}}}".encode("ascii"),
         (("if", ("or", (((1, 2), "<"),), (((maximum, 1, "+", 0), ">"),)), (42,), (0,)),), ()),
        ("or-respects-and-precedence",
         b"fn main() -> i64 {if 1<2 || 1>2 && 2>3 {42} else {0}}",
         (("if", ("or", (((1, 2), "<"),), (((1, 2), ">"), ((2, 3), ">"))), (42,), (0,)),), ()),
        ("or-selects-final-group",
         b"fn main() -> i64 {if 1<2 && 2>3 || false || 2==2 {42} else {0}}",
         (("if", ("or", (((1, 2), "<"), ((2, 3), ">")), (((0,), "bool"),), (((2, 2), "=="),)),
           (42,), (0,)),), ()),
        ("bool-returns-and-calls",
         b"fn probe(n:i64) -> bool {if n<0 || n==2 {return true} return n==3} "
         b"fn main() -> i64 {if probe(3) && probe(-1) && probe(2) && probe(4) {0} else {42}}",
         (("if", tuple(((value, ("call", "probe", 1)), "bool") for value in (3, -1, 2, 4)),
           (0,), (42,)),), (probe,)),
        ("bool-tail-call",
         b"fn no() -> bool {false} fn relay() -> bool {no()} "
         b"fn main() -> i64 {if relay() {0} else {42}}",
         (("if", (((("call", "relay"),), "bool"),), (0,), (42,)),),
         (("no", (("bool-value", (((0,), "bool"),)),)),
          ("relay", (("bool-value", (((("call", "no"),), "bool"),)),)))),
    )
    digest = hashlib.sha256()
    for name, source, postfix, functions in cases:
        expected = expected_expression_elf(postfix, functions=functions)
        digest.update(check_native_case(vm, compiler, None, work, name, source, expected, 42))

    source = f"fn main() -> i64 {{if 1>2 || {maximum}+1>0 {{42}} else {{0}}}}".encode("ascii")
    expected = expected_expression_elf((
        ("if", ("or", (((1, 2), ">"),), (((maximum, 1, "+", 0), ">"),)), (42,), (0,)),
    ))
    check_native_case(vm, compiler, None, work, "or-evaluated-overflow", source,
                      expected, 1, overflow_message("+"))

    refused = (
        ("or-needs-right-operand", b"fn main() -> i64 {if 1<2 || {42} else {0}}"),
        ("or-checks-short-circuited-names", b"fn main() -> i64 {if 1<2 || missing<0 {42} else {0}}"),
        ("bool-rejects-integer-return", b"fn f() -> bool {return 42} fn main() -> i64 {42}"),
        ("bool-rejects-integer-call", b"fn f() -> i64 {1} fn main() -> i64 {if f() {42} else {0}}"),
        ("bool-call-not-i64", b"fn f() -> bool {true} fn main() -> i64 {f()+41}"),
        ("bool-literal-not-i64", b"fn main() -> i64 {true}"),
        ("bool-main", b"fn main() -> bool {true}"),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == BOOL_OR_CORPUS_SHA256, "the published boolean corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_block_locals(vm, compiler, work):
    x, y, z, t = (("load", slot) for slot in range(4))
    store_x, store_y = ("store", 0), ("store", 1)
    drop_one, drop_two = ("drop-locals", 1), ("drop-locals", 2)
    cases = (
        ("block-shadow", b"fn main() -> i64 {var x=2; var y=0; if 1<2 {let x=x+38; y=x;} x+y}",
         (2, 0, ("loop-if", (1, 2), "<", (x, 38, "+", z, store_y, drop_one)), x, y, "+"),
         (), True),
        ("block-loop-reuses-slot", b"fn main() -> i64 {var x=0; var y=0; "
                                    b"while x<6 {x=x+1; let n=x*2; y=y+n;} y}",
         (0, 0, ("while", (x, 6), "<", (x, 1, "+", store_x, x, 2, "*", y, z, "+", store_y, drop_one)), y),
         (), True),
        ("continue-restores-loop-base", b"fn main() -> i64 {var i=0; var s=0; "
                                         b"while i<6 {i=i+1; let x=i*2; "
                                         b"if i<6 {let z=x; s=s+z; continue;} s=s+x;} s}",
         (0, 0, ("while", (x, 6), "<", (
             x, 1, "+", store_x, x, 2, "*",
             ("loop-if", (x, 6), "<", (z, y, t, "+", store_y, drop_two, "continue", drop_one)),
             y, z, "+", store_y, drop_one,
         )), y), (), True),
        ("break-preserves-enclosing-locals", b"fn main() -> i64 {var n=0; "
                                             b"while n<1 {let a=40; while 1<2 {let b=2; n=a+b; break;} "
                                             b"let c=a+2; n=c;} n}",
         (0, ("while", (x, 1), "<", (
             40, ("while", (1, 2), "<", (2, y, z, "+", store_x, drop_one, "break", drop_one)),
             y, 2, "+", z, store_x, drop_two,
         )), x), (), True),
        ("block-main-frame-reuse", b"fn main() -> i64 {if 1<2 {var x=1;} var y=42; y}",
         (("loop-if", (1, 2), "<", (("main-frame",), 1, drop_one)), ("main-frame",), 42, x),
         (), False),
        ("block-return-unwinds-helper", b"fn f() -> i64 {if 1<2 {let x=42; return x;} 0} "
                                         b"fn main() -> i64 {f()}",
         (("call", "f"),),
         (("f", (("loop-if", (1, 2), "<", (42, x, "return", drop_one)), 0)),), False),
    )
    digest = hashlib.sha256()
    for name, source, postfix, functions, frame in cases:
        expected = expected_expression_elf(postfix, functions=functions, local_frame=frame)
        digest.update(check_native_case(vm, compiler, None, work, name, source, expected, 42))

    refused = (
        ("block-local-does-not-escape", b"fn main() -> i64 {if 1<2 {let x=42;} x}"),
        ("block-immutable-shadow", b"fn main() -> i64 {var x=0; if 1<2 {let x=1; x=42;} x}"),
        ("block-sibling-does-not-see-local", b"fn main() -> i64 {var y=0; if 1<2 {let x=42;} else {y=x;} y}"),
        ("loop-local-does-not-escape", b"fn main() -> i64 {while 1>2 {let x=42;} x}"),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == BLOCK_LOCAL_CORPUS_SHA256, "the published scoped local corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_print_and_not(vm, compiler, work):
    escaped = b"line\n\r\t\0\"\\!"
    no = ("no", (("bool-value", (((0,), "bool"),)),))
    cases = (
        ("print-escaped-exact-bytes", rb'fn main() -> i64 {print("line\n\r\t\0\"\\\x21"); 42}',
         (("print", escaped), 42), (), escaped),
        ("print-empty", b'fn main() -> i64 {print(""); 42}',
         (("print", b""), 42), (), b""),
        ("print-under-negated-call", b'fn no() -> bool {false} fn main() -> i64 with IO '
                                    b'{if !no() {print("yes");} 42}',
         (("loop-if", (), (((("call", "no"),), "bool-not"),), (("print", b"yes"),)), 42),
         (no,), b"yes"),
        ("print-short-circuited", b'fn main() -> i64 {if !true && true {print("dead");} 42}',
         (("loop-if", (), (((1,), "bool-not"), ((1,), "bool")), (("print", b"dead"),)), 42), (), b""),
        ("print-recognized-first-branch", b'fn say() with IO {print("one");} '
                                          b'fn main() -> i64 with IO {if !!true {say();} else {print("dead");} 42}',
         (("loop-if", (), (((1,), "bool"),), (("unit-call", "say"),), (("print", b"dead"),)), 42),
         (("say", (("print", b"one"),), False),), b"one"),
        ("not-return", b'fn invert() -> bool {return !false} fn main() -> i64 {if invert() {42} else {0}}',
         (("if", (((("call", "invert"),), "bool"),), (42,), (0,)),),
         (("invert", (("bool-value", (((0,), "bool-not"),)), "return")),), b""),
    )
    digest = hashlib.sha256()
    for name, source, postfix, functions, stdout in cases:
        expected = expected_expression_elf(postfix, functions=functions)
        digest.update(check_native_case(vm, compiler, None, work, name, source, expected, 42, stdout=stdout))

    refused = (
        ("print-unknown-escape", rb'fn main() -> i64 {print("\q"); 42}'),
        ("print-truncated-hex-escape", rb'fn main() -> i64 {print("\x1"); 42}'),
        ("print-open-string", b'fn main() -> i64 {print("open'),
        ("print-literal-only", b'fn main() -> i64 {print(42); 42}'),
        ("print-requires-io", b'fn main() -> i64 with Mut {print("no"); 42}'),
        ("print-propagates-io", b'fn p() {print("no");} fn main() -> i64 with Mut {p(); 42}'),
        ("not-needs-boolean", b'fn main() -> i64 {if !42 {0} else {42}}'),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == PRINT_NOT_CORPUS_SHA256, "the published print and negation corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_forward_calls(vm, compiler, work):
    f, g, h = (("call", name) for name in ("f", "g", "h"))
    x = ("parameter", 1, 0)
    unit_g, unit_h = ("unit-call", "g"), ("unit-call", "h")
    cases = (
        ("forward-argument", b"fn f() -> i64 {g(42)} fn g(x: i64) -> i64 {x} fn main() -> i64 {f()}",
         (("f", (42, ("call", "g", 1))), ("g", (x,))), (f,), b""),
        ("forward-bool", b"fn f() -> i64 {if g() {42} else {0}} "
                         b"fn g() -> bool {true} fn main() -> i64 {f()}",
         (("f", (("if", (((g,), "bool"),), (42,), (0,)),)),
          ("g", (("bool-value", (((1,), "bool"),)),))), (f,), b""),
        ("forward-transitive-io",
         rb'fn f() with IO {g();} fn g() {h();} fn h() { /* } /* { */ */ print("{\"}"); } '
         b'fn main() -> i64 with IO {f(); 42}',
         (("f", (unit_g,), False), ("g", (unit_h,), False), ("h", (("print", b'{"}'),), False)),
         (("unit-call", "f"), 42), b'{"}'),
        ("forward-mutual-recursion",
         b"fn f(x: i64) -> i64 {if x == 0 {42} else {g(x - 1)}} "
         b"fn g(x: i64) -> i64 {f(x - 1)} fn main() -> i64 {f(2)}",
         (("f", (x, 0, ("if", "==", (42,), (x, 1, "-", ("call", "g", 1))))),
          ("g", (x, 1, "-", ("call", "f", 1)))), (2, ("call", "f", 1)), b""),
        ("forward-declared-div",
         b"fn f() -> i64 with Div {g()} fn g() -> i64 with Div {h()} "
         b"fn h() -> i64 {84 / 2} fn main() -> i64 with Div {f()}",
         (("f", (g,)), ("g", (h,)), ("h", (84, 2, "/"))), (f,), b""),
    )
    digest = hashlib.sha256()
    for name, source, functions, postfix, stdout in cases:
        expected = expected_expression_elf(postfix, functions=functions)
        digest.update(check_native_case(vm, compiler, None, work, name, source, expected, 42, stdout=stdout))

    refused = (
        ("forward-wrong-arity",
         b"fn f() -> i64 {g()} fn g(x: i64) -> i64 {x} fn main() -> i64 {f()}"),
        ("forward-unit-as-value",
         b"fn f() -> i64 {g()} fn g() {} fn main() -> i64 {f()}"),
        ("forward-missing-effect",
         b'fn f() with Mut {g();} fn g() {h();} fn h() {print("no");} fn main() -> i64 {f(); 42}'),
        ("forward-recursive-missing-effect",
         b'fn f() with Mut {g();} fn g() {f(); print("no");} fn main() -> i64 {42}'),
        ("forward-div-excluded",
         b'fn f() -> i64 with Mut {g()} fn g() -> i64 with Div {42} fn main() -> i64 {f()}'),
        ("forward-global-name-collision",
         b"fn f() -> i64 {1} var f: i64 = 42; fn main() -> i64 {f()}"),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == FORWARD_CALL_CORPUS_SHA256, "the published forward-call corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_bool_comparisons(vm, compiler, work):
    p = ("call", "p")
    true = ("p", (("bool-value", (((1,), "bool"),)),))
    false = ("p", (("bool-value", (((0,), "bool"),)),))
    flip = ("bool-flip",)
    tests = (
        ("bool-call-equal", b"fn p() -> bool {false} fn main() -> i64 {if p() == false {42} else {0}}",
         (false,), (((p, 0), "=="),)),
        ("bool-call-not-equal", b"fn p() -> bool {true} fn main() -> i64 {if false != p() {42} else {0}}",
         (true,), (((0, p), "!="),)),
        ("bool-negations-before-equality",
         b"fn p() -> bool {true} fn main() -> i64 {if !p() == !true {42} else {0}}",
         (true,), (((p, flip, 1, flip), "=="),)),
        ("bool-equality-precedence",
         b"fn p() -> bool {false} fn main() -> i64 {if true == true && p() == false {42} else {0}}",
         (false,), (((1, 1), "=="), ((p, 0), "=="))),
        ("bool-equality-as-result",
         b"fn p() -> bool {true != false} fn main() -> i64 {if p() {42} else {0}}",
         (("p", (("bool-value", (((1, 0), "!="),)),)),), (((p,), "bool"),)),
    )
    digest = hashlib.sha256()
    for name, source, functions, relation in tests:
        expected = expected_expression_elf((("if", relation, (42,), (0,)),), functions=functions)
        digest.update(check_native_case(vm, compiler, None, work, name, source, expected, 42))

    refused = (
        ("bool-equality-with-integer", b"fn main() -> i64 {if false == 0 {42} else {0}}"),
        ("integer-equality-with-bool", b"fn main() -> i64 {if 0 == false {42} else {0}}"),
        ("bool-ordering", b"fn main() -> i64 {if false < true {42} else {0}}"),
        ("bool-equality-missing-operand", b"fn main() -> i64 {if false != {42} else {0}}"),
        ("bool-chained-equality", b"fn main() -> i64 {if false == true == false {42} else {0}}"),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == BOOL_COMPARISON_CORPUS_SHA256, "the published boolean comparison corpus changed")
    return len(tests), len(refused), corpus_sha256


def check_string_parameters(vm, compiler, work):
    param = ("parameter", 1, 0)
    string_length, string_byte, truncate = ("string-length",), ("string-byte",), ("truncate-byte",)
    byte_at = (param, 2, string_byte)
    fixtures = (
        ("string-forward-with-nul",
         rb'fn relay(s: string) -> i64 {inspect(s)} fn inspect(s: string) -> i64 '
         rb'{if str_len(s) == 3 && str_char_at(s, 1) == 0 {str_char_at(s, 2)} else {0}} '
         rb'fn main() -> i64 {relay("x\0\x2a")}',
         (("relay", (param, ("call", "inspect", 1))),
          ("inspect", (("if", (((param, string_length, 3), "=="),
                               ((param, 1, string_byte, 0), "==")), byte_at, (0,)),))),
         (("string", b"x\0*"), ("call", "relay", 1)), 42),
        ("string-mixed-arguments",
         b'fn at(n: i64, s: string, bias: i64) -> i64 {str_char_at(s, n) + bias} '
         b'fn main() -> i64 {at(1, "a)", 1)}',
         (("at", (("parameter", 3, 1), ("parameter", 3, 0), string_byte,
                  ("parameter", 3, 2), "+")),),
         (1, ("string", b"a)"), 1, ("call", "at", 3)), 42),
        ("string-empty", b'fn main() -> i64 {str_len("") + 42}', (),
         (("string", b""), string_length, 42, "+"), 42),
        ("string-signed-byte", rb'fn main() -> i64 {if str_char_at("\xff", 0) == -1 {42} else {0}}',
         (), (("string", b"\xff"), 0, string_byte, -1, ("if", "==", (42,), (0,))), 42),
        ("string-index-negative", b'fn main() -> i64 {str_char_at("*", -1)}',
         (), (("string", b"*"), -1, string_byte), 1),
        ("string-index-at-end", b'fn main() -> i64 {str_char_at("*", 1)}',
         (), (("string", b"*"), 1, string_byte), 1),
        ("narrow-cast-sign-extends", b'fn main() -> i64 {if (511 as i8) == -1 {42} else {0}}',
         (), (511, truncate, -1, ("if", "==", (42,), (0,))), 42),
    )
    digest = hashlib.sha256()
    for name, source, functions, postfix, status in fixtures:
        expected = expected_expression_elf(postfix, functions=functions)
        digest.update(check_native_case(vm, compiler, None, work, name, source, expected, status))

    refused = (
        ("integer-as-string", b'fn f(s: string) -> i64 {str_len(s)} fn main() -> i64 {f(42)}'),
        ("string-as-integer", b'fn f(n: i64) -> i64 {n} fn main() -> i64 {f("*")}'),
        ("string-parameter-as-integer",
         b'fn f(s: string) -> i64 {s + 1} fn main() -> i64 {f("*")}'),
        ("string-shadowed-by-local",
         b'fn f(s: string) -> i64 {let s = 0; str_len(s)} fn main() -> i64 {f("*")}'),
        ("string-length-wrong-arity", b'fn main() -> i64 {str_len("*", 0)}'),
        ("string-byte-index-type", b'fn main() -> i64 {str_char_at("*", "*")}'),
        ("string-byte-no-index", b'fn main() -> i64 {str_char_at("*")}'),
        ("string-unsupported-escape", rb'fn main() -> i64 {str_len("\q")}'),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == STRING_PARAMETER_CORPUS_SHA256, "the published string parameter corpus changed")
    return len(fixtures), len(refused), corpus_sha256


def check_helper_capacity(vm, compiler, work):
    # Both the forward target and its caller through main exceed a byte-wide slot.
    padding = b"".join(f"fn f{i}() {{}} ".encode("ascii") for i in range(MAX_HELPERS - 2))
    declarations = b"fn first() -> i64 {last()} " + padding + b"fn last() -> i64 with Panic {42} "
    functions = (("first", (("call", "last"),)),
                 *((f"f{i}", (), False) for i in range(MAX_HELPERS - 2)),
                 ("last", (42,)))
    expected = expected_expression_elf((("call", "first"),), functions=functions)
    accepted = declarations + b"fn main() -> i64 with Panic {first()}"
    emitted = check_native_case(vm, compiler, None, work, "maximum-helpers", accepted, expected, 42)

    high_slots = b"".join(f"fn g{i}() {{}} ".encode("ascii") for i in range(257))
    refused = (
        ("helper-capacity-exceeded", declarations + b"fn extra() {} fn main() -> i64 {42}"),
        ("wide-caller-requires-effect",
         b'fn noisy() with IO {} ' + high_slots
         + b'fn silent() with Mut {noisy();} fn main() -> i64 {42}'),
        ("wide-target-requires-effect",
         b'fn silent() with Mut {noisy();} ' + high_slots
         + b'fn noisy() with IO {} fn main() -> i64 {42}'),
        ("wide-main-requires-effect", high_slots
         + b'fn noisy() with IO {} fn main() -> i64 with Mut {noisy(); 42}'),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = hashlib.sha256(emitted).hexdigest()
    require(corpus_sha256 == HELPER_CAPACITY_CORPUS_SHA256, "the published maximum-helper ELF changed")
    return len(refused), corpus_sha256


def check_parameter_capacity(vm, compiler, work):
    digest = hashlib.sha256()
    for count in (7, 15, 16, MAX_PARAMETERS):
        params = ", ".join(f"a{i}: i64" for i in range(count))
        values = tuple(range(1, count + 1))
        args = ", ".join(map(str, values))
        source = (f"fn f({params}) -> i64 {{ a0 - a{count - 1} }} "
                  f"fn main() -> i64 {{ {43 - count} - f({args}) }}").encode("ascii")
        body = (("parameter", count, 0), ("parameter", count, count - 1), "-")
        postfix = (43 - count, *values, ("call", "f", count), "-")
        expected = expected_expression_elf(postfix, functions=(("f", body),))
        digest.update(check_native_case(vm, compiler, None, work, f"arity-{count}", source, expected, 42))

    params = ", ".join(f"a{i}: i64" for i in range(MAX_PARAMETERS + 1))
    too_wide = f"fn f({params}) -> i64 {{ a0 }} fn main() -> i64 {{ 42 }}".encode("ascii")
    require(run(vm, too_wide, compiler, MEMORY) == (1, b""),
            "parameter capacity exceeded: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == PARAMETER_CAPACITY_CORPUS_SHA256, "the published wide-call corpus changed")
    return corpus_sha256


def check_f64(vm, compiler, work):
    def literal(value):
        return ("f64-literal", value)

    def op(operator):
        return ("f64-op", operator)

    def case_if(operands, operator, true=42, false=0):
        return (("if", ((operands, ("f64", operator)),), (true,), (false,)),)

    x, n = ("load", 0), ("load", 1)
    save_x, save_n = ("store", 0), ("store", 1)
    scale = (("scale", (
        ("parameter", 2, 0), ("parameter", 2, 1),
        ("while", (n, 0), ">", (x, literal("2.0"), op("*"), save_x, n, 1, "-", save_n)),
        ("while", (n, 0), "<", (x, literal("2.0"), op("/"), save_x, n, 1, "+", save_n)),
        x, "return",
    )),)
    scale_decl = (b"fn scale(v: f64, n: i64) -> f64 with Mut, Panic, Div { "
                  b"var r = v; var k = n; while k > 0 {r = r * 2.0  k = k - 1} "
                  b"while k < 0 {r = r / 2.0  k = k + 1} return r } ")
    result = (literal("1.25"), 3, ("call", "scale", 2),
              literal("8.0"), -2, ("call", "scale", 2), op("+"), literal("12.0"))
    nan = (literal("0.0"), literal("0.0"), op("/"))
    fixtures = (
        ("f64-scale",
         scale_decl + b"fn main() -> i64 {if scale(1.25, 3) + scale(8.0, -2) == 12.0 {42} else {0}}",
         scale, case_if(result, "==")),
        ("f64-rounded-decimal", b"fn main() -> i64 {if 0.1 + 0.2 > 0.3 {42} else {0}}",
         (), case_if((literal("0.1"), literal("0.2"), op("+"), literal("0.3")), ">")),
        ("f64-large-rounding",
         b"fn main() -> i64 {if 9007199254740993.0 == 9007199254740992.0 {42} else {0}}",
         (), case_if((literal("9007199254740993.0"), literal("9007199254740992.0")), "==")),
        ("f64-small-fraction", b"fn main() -> i64 {if 0.000000000000000001 > 0.0 {42} else {0}}",
         (), case_if((literal("0.000000000000000001"), literal("0.0")), ">")),
        ("f64-nan-not-equal", b"fn main() -> i64 {if 0.0 / 0.0 != 0.0 {42} else {0}}",
         (), case_if((*nan, literal("0.0")), "!=")),
        ("f64-nan-unordered", b"fn main() -> i64 {if 0.0 / 0.0 <= 0.0 {0} else {42}}",
         (), case_if((*nan, literal("0.0")), "<=", true=0, false=42)),
        ("f64-negated-binding",
         b"fn f(x: f64) -> f64 { let y: f64 = -(x - 1.0); y } "
         b"fn main() -> i64 {if f(4.0) == -3.0 {42} else {0}}",
         (("f", (("parameter", 1, 0), literal("1.0"), op("-"), ("f64-neg",), x)),),
         case_if((literal("4.0"), ("call", "f", 1), literal("-3.0")), "==")),
    )
    digest = hashlib.sha256()
    for name, source, functions, postfix in fixtures:
        expected = expected_expression_elf(postfix, functions=functions)
        digest.update(check_native_case(vm, compiler, None, work, name, source, expected, 42))

    refused = (
        ("f64-main-result", b"fn main() -> i64 {1.0}"),
        ("f64-mixed-add", b"fn main() -> i64 {if 1.0 + 1 == 2.0 {42} else {0}}"),
        ("f64-mixed-compare", b"fn main() -> i64 {if 1 == 1.0 {42} else {0}}"),
        ("f64-mismatched-branches", b"fn main() -> i64 {if true {1.0} else {42}}"),
        ("f64-remainder", b"fn main() -> i64 {if 2.0 % 1.0 == 0.0 {42} else {0}}"),
        ("f64-bitwise", b"fn main() -> i64 {if 2.0 | 1 == 0 {42} else {0}}"),
        ("f64-fraction-required", b"fn main() -> i64 {if 42. == 42.0 {42} else {0}}"),
        ("f64-integer-argument",
         b"fn f(x: f64) -> f64 {x} fn main() -> i64 {if f(1) == 1.0 {42} else {0}}"),
        ("f64-invalid-assignment", b"fn main() -> i64 {var x = 0; x = 1.0; 42}"),
        ("f64-invalid-index", b"var A: [i64; 2] = [0; 2]; fn main() -> i64 {A[1.0]}"),
        ("f64-parameter-is-not-string",
         b"fn f(s: string) -> i64 {str_len(s)} fn k(x: f64) -> i64 {f(x)} fn main() -> i64 {k(1.0)}"),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == F64_CORPUS_SHA256, "the published f64 corpus changed")
    return len(fixtures), len(refused), corpus_sha256


def check_bool_parameters(vm, compiler, work):
    flag = ("parameter", 1, 0)
    value = ("parameter", 2, 0)
    flag2 = ("parameter", 2, 1)
    pick = ("pick", (("if", (((flag,), "bool"),), (42,), (0,)),))
    cases = (
        ("bool-parameter-forward",
         b"fn relay(b: bool) -> i64 {pick(!b)} fn pick(p: bool) -> i64 {if p {42} else {0}} "
         b"fn main() -> i64 {relay(false)}",
         (("relay", (("bool-value", (((flag,), "bool-not"),)), ("call", "pick", 1))), pick),
         (("bool-value", (((0,), "bool"),)), ("call", "relay", 1))),
        ("bool-parameter-comparison",
         b"fn pick(n: i64, p: bool) -> i64 {if p == true {n} else {0}} "
         b"fn main() -> i64 {pick(42, 4 < 5 && true)}",
         (("pick", (("if", (((flag2, 1), "=="),), (value,), (0,)),)),),
         (42, ("bool-value", (((4, 5), "<"), ((1,), "bool"))), ("call", "pick", 2))),
        ("bool-parameter-short-circuit",
         b"fn pick(p: bool) -> i64 {if p {42} else {0}} "
         b"fn main() -> i64 {pick(true || 1 / 0 == 0)}",
         (pick,),
         (("bool-value", ("or", (((1,), "bool"),), (((1, 0, "/", 0), "=="),))),
          ("call", "pick", 1))),
        ("bool-parameter-through-bool-return",
         b"fn same(p: bool) -> bool {p} fn pick(p: bool) -> i64 {if p {42} else {0}} "
         b"fn main() -> i64 {pick(same(true))}",
         (("same", (("bool-value", (((flag,), "bool"),)),)), pick),
         (("bool-value", (((
             ("bool-value", (((1,), "bool"),)), ("call", "same", 1)), "bool"),)), ("call", "pick", 1))),
    )
    digest = hashlib.sha256()
    for name, source, functions, postfix in cases:
        expected = expected_expression_elf(postfix, functions=functions)
        digest.update(check_native_case(vm, compiler, None, work, name, source, expected, 42))

    refused = (
        ("plain-integer-is-not-bool",
         b"fn f(p: bool) -> i64 {if p {42} else {0}} fn main() -> i64 {f(1)}"),
        ("bool-parameter-is-not-integer",
         b"fn f(p: bool) -> i64 {p + 42} fn main() -> i64 {f(true)}"),
        ("bool-parameter-shadowed",
         b"fn f(p: bool) -> i64 {let p = 1; if p {42} else {0}} fn main() -> i64 {f(false)}"),
        ("bool-parameter-is-not-string",
         b"fn f(s: string) -> i64 {str_len(s)} fn k(p: bool) -> i64 {f(p)} fn main() -> i64 {k(true)}"),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == BOOL_PARAMETER_CORPUS_SHA256, "the published boolean parameter corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_print_int(vm, compiler, work):
    integer = ("print-int",)
    minimum, maximum = -(1 << 63), (1 << 63) - 1
    samples = (0, -1, 7, 10, -100, maximum, minimum)
    args = b'print("|"); '.join(f"print_int({value}); ".encode("ascii") for value in samples)
    printed = tuple(item for i, value in enumerate(samples)
                    for item in ((("print", b"|"),) if i else ()) + (value, integer))
    cases = (
        ("print-int-decimal-boundaries", b"fn main() -> i64 {" + args + b"42}",
         (), (*printed, 42), False, "|".join(map(str, samples)).encode("ascii")),
        ("print-int-helper-stack",
         b"fn say(n: i64) with IO {let x = n + 1; print_int(x * 2); print_int(x);} "
         b"fn main() -> i64 with IO {let y = 42; say(y); y}",
         (("say", (("parameter", 1, 0), 1, "+", ("load", 0), 2, "*", integer,
                   ("load", 0), integer), False),),
         (42, ("load", 0), ("unit-call", "say", 1), ("load", 0)),
         True, b"8643"),
        ("print-int-untaken",
         b"fn main() -> i64 {if false {print_int(7);} 42}",
         (), (("loop-if", (), (((0,), "bool"),), (7, integer)), 42), False, b""),
    )
    digest = hashlib.sha256()
    for name, source, functions, postfix, frame, stdout in cases:
        expected = expected_expression_elf(postfix, functions=functions, local_frame=frame)
        digest.update(check_native_case(vm, compiler, None, work, name, source, expected, 42, stdout=stdout))

    refused = (
        ("print-int-no-argument", b"fn main() -> i64 {print_int(); 42}"),
        ("print-int-extra-argument", b"fn main() -> i64 {print_int(1, 2); 42}"),
        ("print-int-float", b"fn main() -> i64 {print_int(1.0); 42}"),
        ("print-int-value", b"fn main() -> i64 {let x = print_int(1); 42}"),
        ("print-int-io-effect", b"fn main() -> i64 with Mut {print_int(1); 42}"),
        ("print-int-io-inferred",
         b"fn talk() {print_int(1);} fn main() -> i64 with Mut {talk(); 42}"),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == PRINT_INT_CORPUS_SHA256, "the published print_int corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_bool_locals(vm, compiler, work):
    b = ("load", 0)
    pick_test = ("if", (((b,), "bool"),), (42,), (0,))
    param = ("parameter", 1, 0)
    cases = (
        ("bool-local-inferred-comparison",
         b"fn main() -> i64 {let from_parent = (4 % 2) == 0; if from_parent {42} else {0}}",
         (), (("bool-value", (((4, 2, "%", 0), "=="),)), pick_test)),
        ("bool-local-mutable",
         b"fn pick(p: bool) -> i64 {if p {42} else {0}} "
         b"fn main() -> i64 {var flag: bool = false; flag = !flag && true; pick(flag)}",
         (("pick", (("if", (((param,), "bool"),), (42,), (0,)),)),),
         (("bool-value", (((0,), "bool"),)),
          ("bool-value", (((b,), "bool-not"), ((1,), "bool"))), ("store", 0),
          ("bool-value", (((b,), "bool"),)), ("call", "pick", 1))),
        ("bool-local-short-circuit",
         b"fn main() -> i64 {let flag = true || 1 / 0 == 0; if flag {42} else {0}}",
         (), (("bool-value", ("or", (((1,), "bool"),), (((1, 0, "/", 0), "=="),))), pick_test)),
        ("bool-local-inferred-f64-comparison",
         b"fn main() -> i64 {let flag = 1.0 != 2.0; if flag {42} else {0}}",
         (), (("bool-value", (((("f64-literal", "1.0"), ("f64-literal", "2.0")),
                               ("f64", "!=")),)), pick_test)),
        ("bool-local-shadow-evaluates-initializer",
         b"fn main() -> i64 {let p = false; let p = !p; if p {42} else {0}}",
         (), (("bool-value", (((0,), "bool"),)), ("bool-value", (((b,), "bool-not"),)),
              ("if", (((("load", 1),), "bool"),), (42,), (0,)))),
    )
    digest = hashlib.sha256()
    for name, source, functions, postfix in cases:
        expected = expected_expression_elf(postfix, functions=functions, local_frame=True)
        digest.update(check_native_case(vm, compiler, None, work, name, source, expected, 42))

    refused = (
        ("bool-local-annotation-rejects-integer", b"fn main() -> i64 {let p: bool = 1; 42}"),
        ("bool-local-no-int-result", b"fn main() -> i64 {let p = true; p}"),
        ("bool-local-no-int-arithmetic", b"fn main() -> i64 {let p = true; p + 42}"),
        ("bool-local-no-int-assignment", b"fn main() -> i64 {var p = true; p = 1; 42}"),
        ("bool-local-no-bool-into-int", b"fn main() -> i64 {var p = 0; p = true; 42}"),
        ("bool-local-immutable", b"fn main() -> i64 {let p = true; p = false; 42}"),
        ("bool-local-int-shadow", b"fn main() -> i64 {let p = true; let p = 1; if p {42} else {0}}"),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == BOOL_LOCAL_CORPUS_SHA256, "the published boolean local corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_bool_groups(vm, compiler, work):
    truth, false = (((1,), "bool"),), (((0,), "bool"),)
    division_trap = (((1, 0, "/", 0), "=="),)
    choice = ("bool-value", ("or", false, truth))
    inner_trap = ("bool-value", division_trap)
    skipped = ("bool-value", ("or", truth, (((inner_trap,), "bool"),)))
    negated = ("bool-value", ("or", false, (((1, 2), "=="),)))
    comparison = ("bool-value", (((5, 4), ">"),))
    arg = ("parameter", 1, 0)
    cases = (
        ("bool-group-short-circuit",
         b"fn main() -> i64 {if true && (false || true) && (true || (1 / 0 == 0)) {42} else {0}}",
         (), (("if", (*truth, ((choice,), "bool"), ((skipped,), "bool")), (42,), (0,)),), False),
        ("bool-group-negation",
         b"fn main() -> i64 {if !(false || 1 == 2) {42} else {0}}",
         (), (("if", (((negated,), "bool-not"),), (42,), (0,)),), False),
        ("bool-group-equality",
         b"fn main() -> i64 {if (5 > 4) == (false || true) {42} else {0}}",
         (), (("if", (((comparison, choice), "=="),), (42,), (0,)),), False),
        ("bool-group-inferred-local",
         b"fn main() -> i64 {let flag = (false || true); if flag {42} else {0}}",
         (), (("bool-value", (((choice,), "bool"),)), ("if", (((("load", 0),), "bool"),), (42,), (0,))), True),
        ("bool-group-parameter",
         b"fn f(p: bool) -> i64 {if p {42} else {0}} fn main() -> i64 {f((5 > 4))}",
         (("f", (("if", (((arg,), "bool"),), (42,), (0,)),)),),
         (("bool-value", (((comparison,), "bool"),)), ("call", "f", 1)), False),
        ("numeric-group-operands",
         b"fn main() -> i64 {if (1 + 2) * (7 - 2) == (15) {42} else {0}}",
         (), (1, 2, "+", 7, 2, "-", "*", 15, ("if", "==", (42,), (0,))), False),
    )
    digest = hashlib.sha256()
    for name, source, functions, postfix, frame in cases:
        expected = expected_expression_elf(postfix, functions=functions, local_frame=frame)
        digest.update(check_native_case(vm, compiler, None, work, name, source, expected, 42))

    refused = (
        ("bool-group-unclosed", b"fn main() -> i64 {if (true || false {42} else {0}}"),
        ("bool-group-empty", b"fn main() -> i64 {if () {42} else {0}}"),
        ("bool-group-missing-rhs", b"fn main() -> i64 {if (true &&) {42} else {0}}"),
        ("bool-group-numeric-condition", b"fn main() -> i64 {if true && (42) {42} else {0}}"),
        ("bool-group-numeric-negation", b"fn main() -> i64 {if !(42) {42} else {0}}"),
        ("bool-group-mixed-equality", b"fn main() -> i64 {if (true) == (1) {42} else {0}}"),
        ("bool-group-mixed-add", b"fn main() -> i64 {if (true) + (false) == (true) {42} else {0}}"),
        ("bool-group-arithmetic-negation", b"fn main() -> i64 {if -(true) == false {42} else {0}}"),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == BOOL_GROUP_CORPUS_SHA256, "the published grouped boolean corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_print_char(vm, compiler, work):
    write_byte = ("print-char",)
    cases = (
        ("print-char-low-byte",
         b"fn main() -> i64 {print_char(321); print_char(256); print_char(-1); 42}",
         (), (321, write_byte, 256, write_byte, -1, write_byte, 42), False, b"A\0\xff"),
        ("print-char-keeps-local",
         b"fn out(x: i64) with IO {print_char(x);} "
         b"fn main() -> i64 with IO {let x = 42; out(x); x}",
         (("out", (("parameter", 1, 0), write_byte), False),),
         (42, ("load", 0), ("unit-call", "out", 1), ("load", 0)), True, b"*"),
    )
    digest = hashlib.sha256()
    for name, source, functions, postfix, frame, stdout in cases:
        expected = expected_expression_elf(postfix, functions=functions, local_frame=frame)
        digest.update(check_native_case(vm, compiler, None, work, name, source, expected, 42, stdout=stdout))

    refused = (
        ("print-char-no-argument", b"fn main() -> i64 {print_char(); 42}"),
        ("print-char-extra-argument", b"fn main() -> i64 {print_char(1, 2); 42}"),
        ("print-char-float", b"fn main() -> i64 {print_char(1.0); 42}"),
        ("print-char-value", b"fn main() -> i64 {let x = print_char(1); 42}"),
        ("print-char-io-effect", b"fn main() -> i64 with Mut {print_char(1); 42}"),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == PRINT_CHAR_CORPUS_SHA256, "the published print_char corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_assignment_syntax(vm, compiler, work):
    array = b"var A: [i64; 1] = [0; 1]; "
    address = ("global-store-address", GLOBALS_BASE, 1, 8)
    load = ("global-load", GLOBALS_BASE, 1, 8)
    store = ("global-store", 8)
    flag = (((1,), "bool"),)
    write = (0, address, 42, store)
    cases = (
        ("indexed-command-followed-by-return",
         array + b"fn set() with Mut {if true {A[0]=42  return} A[0]=0;} "
         b"fn main() -> i64 with Mut {set(); A[0]}",
         (("set", (("loop-if", (), flag, (*write, "return")), 0, address, 0, store), False),),
         (("unit-call", "set"), 0, load), 42),
        ("indexed-command-followed-by-indexed-command",
         array + b"fn main() -> i64 {if true {A[0]=21 A[0]=A[0]*2} A[0]}",
         (), (("loop-if", (), flag, (0, address, 21, store, 0, address, 0, load, 2, "*", store)),
              0, load), 42),
        ("indexed-command-bounds-first",
         array + b"fn main() -> i64 {if true {A[-1]=1/0  return 42} 42}",
         (), (("loop-if", (), flag, (-1, address, 1, 0, "/", store, 42, "return")), 42), 1),
        ("parameter-equality-tail",
         array + b"fn same(x: i64) -> bool {x == 42} fn main() -> i64 {if same(42) {42} else {0}}",
         (("same", (("bool-value", (((("parameter", 1, 0), 42), "=="),)),)),),
         (("if", (((42, ("call", "same", 1)), "bool"),), (42,), (0,)),), 42),
        ("indexed-equality-tail",
         array + b"fn empty() -> bool {A[0] == 0} fn main() -> i64 {if empty() {42} else {0}}",
         (("empty", (("bool-value", (((0, load, 0), "=="),)),)),),
         (("if", ((((("call", "empty"),), "bool"),)), (42,), (0,)),), 42),
    )
    digest = hashlib.sha256()
    for name, source, functions, postfix, status in cases:
        expected = expected_expression_elf(postfix, functions=functions, globals_size=8)
        digest.update(check_native_case(vm, compiler, None, work, name, source, expected, status))

    refused = (
        ("indexed-command-needs-gap", array + b"fn main() -> i64 {if true {A[0]=42return 42} 42}"),
        ("indexed-command-needs-top-level-separator", array + b"fn main() -> i64 {A[0]=42 A[0]}"),
        ("indexed-command-unknown-statement", array + b"fn main() -> i64 {if true {A[0]=42 garbage} 42}"),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == ASSIGNMENT_SYNTAX_CORPUS_SHA256, "the published assignment syntax corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_large_elf_layout(vm, compiler, work):
    def expected_for_padding(padding, globals_base):
        scalar = ("global-scalar", globals_base)
        array = globals_base + 8
        load = ("global-load", array, 1, 8)
        helper_outputs = (
            ("first", (("call", "last"),)),
            ("pad", (("print", padding),), False),
            ("last", (scalar, 25, "+", ("global-scalar-store", globals_base),
                      0, ("global-store-address", array, 1, 8), 0, load, 2, "*",
                      ("global-store", 8), scalar, 0, load, "+")),
        )
        return expected_expression_elf(
            (("global-fill", globals_base, 1, 8, 7), ("global-fill", array, 1, 8, 5),
             ("call", "first")),
            functions=helper_outputs, globals_size=16, globals_base=globals_base,
        )

    legacy_span = GLOBALS_BASE - 0x400000
    overhead = len(expected_for_padding(b"x", GLOBALS_BASE)) - 1
    digest = hashlib.sha256()
    for overhang, globals_base in ((0, GLOBALS_BASE), (1, GLOBALS_BASE + 4096)):
        padding = b"x" * (legacy_span + overhang - overhead)
        source = (b"var N: i64 = 7; var A: [i64;1] = [5;1]; "
                  b"fn first() -> i64 {last()} fn pad() {print(\"" + padding + b"\");} "
                  b"fn last() -> i64 {N=N+25; A[0]=A[0]*2; N+A[0]} "
                  b"fn main() -> i64 {first()}")
        expected = expected_for_padding(padding, globals_base)
        require(len(expected) == legacy_span + overhang, "large ELF fixture crossed the wrong boundary")
        digest.update(check_native_case(vm, compiler, None, work, f"large-elf-overhang-{overhang}",
                                        source, expected, 42))
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == LARGE_ELF_CORPUS_SHA256, "the published large ELF corpus changed")
    return corpus_sha256


def check_large_call_table(vm, compiler, work):
    count = 16385
    source = b"fn noop() {} fn main() -> i64 {" + b"noop();" * count + b"42}"
    expected = expected_expression_elf((("unit-call", "noop"),) * count + (42,),
                                       functions=(("noop", (), False),))
    check_native_case(vm, compiler, None, work, "large-call-table", source, expected, 42)


def check_code_capacity(vm, compiler, work):
    statement = (0, ("print-int",))
    empty = len(expected_expression_elf((42,), functions=(("pad", (), False),)))
    single = len(expected_expression_elf((42,), functions=(("pad", statement, False),)))
    # The compiler's body buffer includes the six-byte helper frame and
    # eleven-byte main result. The ELF header and trap stubs are emitted later.
    frame_bytes = 17
    stride = single - empty
    repetitions = (CODE_CAPACITY - frame_bytes) // stride
    prefix = b"fn pad() {" + b"print_int(0);" * repetitions
    suffix = b"} fn main() -> i64 {42}"
    actual = run(vm, prefix + suffix, compiler, MEMORY)
    expected = expected_expression_elf((42,), functions=(("pad", statement * repetitions, False),))
    require(actual == (0, expected), "ELF just inside the program code limit differed from the expected ELF")
    program = work / "code-limit.elf"
    program.write_bytes(actual[1])
    require(native_result(program) == (42, b"", b""), "large ELF returned an unexpected result")
    require(run(vm, prefix + b"print_int(0);" + suffix, compiler, MEMORY) == (1, b""),
            "program beyond the code capacity did not exit 1 with empty output")
    return frame_bytes + repetitions * stride, hashlib.sha256(actual[1]).hexdigest()


def check_forward_globals(vm, compiler, work):
    scalar = ("global-scalar", GLOBALS_BASE)
    scalar_store = ("global-scalar-store", GLOBALS_BASE)
    byte_load = ("global-load", GLOBALS_BASE, 2, 1)
    aligned_scalar = ("global-scalar", GLOBALS_BASE + 8)
    cases = (
        ("forward-global-initialized-scalar",
         b"fn inc() -> i64 with Mut {N=N+39; N} var N:i64=3; fn main() -> i64 with Mut {inc()}",
         (("inc", (scalar, 39, "+", scalar_store, scalar)),),
         (("global-fill", GLOBALS_BASE, 1, 8, 3), ("call", "inc")), 8, 42),
        ("forward-globals-interleaved",
         b"fn calc() -> i64 {A[1]+N} var A:[i8;2]=[-1;2]\n"
         b"/* between declarations */ fn adjust() -> i64 {calc()+1} "
         b"var N:i64=42; fn main() -> i64 {adjust()}",
         (("calc", (1, byte_load, aligned_scalar, "+")), ("adjust", (("call", "calc"), 1, "+"))),
         (("global-fill", GLOBALS_BASE, 2, 1, -1), ("global-fill", GLOBALS_BASE + 8, 1, 8, 42),
          ("call", "adjust")), 16, 42),
        ("forward-global-indexed-write",
         b"fn set(x:i64) with Mut {B[0 as usize]=x;} var B:[i64;1]=[0;1]; "
         b"fn main() -> i64 with Mut {set(42); B[0]}",
         (("set", (0, ("global-store-address", GLOBALS_BASE, 1, 8), ("parameter", 1, 0),
                   ("global-store", 8)), False),),
         (42, ("unit-call", "set", 1), 0, ("global-load", GLOBALS_BASE, 1, 8)), 8, 42),
        ("forward-global-array-bounds",
         b"fn f() -> i64 {A[2]} var A:[i8;2]=[0;2]; fn main() -> i64 {f()}",
         (("f", (2, byte_load)),), (("call", "f"),), 2, 1),
    )
    digest = hashlib.sha256()
    for name, source, functions, postfix, storage, status in cases:
        expected = expected_expression_elf(postfix, functions=functions, globals_size=storage)
        digest.update(check_native_case(vm, compiler, None, work, name, source, expected, status))

    refused = (
        ("forward-global-is-not-scalar",
         b"fn f() -> i64 {A} var A:[i64;1]=[0;1]; fn main() -> i64 {f()}"),
        ("forward-global-missing-effect",
         b"fn f() with Panic {N=42;} var N:i64=0; fn main() -> i64 {42}"),
        ("forward-global-duplicate",
         b"fn f() -> i64 {N} var N:i64=0; var N:i64=1; fn main() -> i64 {f()}"),
        ("forward-global-call-collision",
         b"fn f() -> i64 {N} var N:i64=0; fn N() -> i64 {42} fn main() -> i64 {f()}"),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == FORWARD_GLOBAL_CORPUS_SHA256, "the published forward global corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_discarded_calls(vm, compiler, work):
    discard = ("discard-result",)
    report = ("report", (("parameter", 1, 0), ("print-int",), 0))
    truth = (((1,), "bool"),)
    value = ("value", (40,))
    cases = (
        ("discard-value-call-in-unit-body",
         b"fn wrap() with IO {if true {report(42)}} "
         b"fn report(n:i64) -> i64 with IO {print_int(n); 0} "
         b"fn main() -> i64 with IO {wrap(); 42}",
         (("wrap", (("loop-if", (), truth, (42, ("call", "report", 1), discard)),), False), report),
         (("unit-call", "wrap"), 42), b"42"),
        ("discard-value-call-in-command-loop",
         b"fn value() -> i64 {40} fn main() -> i64 {while false {value()} 42}",
         (value,), (("while", (), (((0,), "bool"),), (("call", "value"), discard)), 42), b""),
        ("discard-value-call-in-if-without-else",
         b"fn value() -> i64 {40} fn main() -> i64 {if true {value()} 42}",
         (value,), (("loop-if", (), truth, (("call", "value"), discard)), 42), b""),
        ("discard-after-explicit-separator",
         b"fn value() -> i64 {40} fn main() -> i64 {value(); value()+2}",
         (value,), (("call", "value"), discard, ("call", "value"), 2, "+"), b""),
        ("discard-after-newline",
         b'fn span(s:string, n:i64) -> i64 {str_len(s)+n} '
         b'fn main() -> i64 {span(")", (1+1) /* ) */)\n42}',
         (("span", (("parameter", 2, 0), ("string-length",), ("parameter", 2, 1), "+")),),
         (("string", b")"), 1, 1, "+", ("call", "span", 2), discard, 42), b""),
        ("value-call-continues-after-newline",
         b"fn value() -> i64 {40} fn main() -> i64 {value()\n + 2}",
         (value,), (("call", "value"), 2, "+"), b""),
        ("value-call-is-conditional-tail",
         b"fn value() -> i64 {42} fn main() -> i64 {if true {value()} else {0}}",
         (("value", (42,)),), (("if", truth, (("call", "value"),), (0,)),), b""),
        ("discard-bool-and-f64-results",
         b"fn yes() -> bool {true} fn decimal() -> f64 {1.5} "
         b"fn main() -> i64 {yes(); decimal(); 42}",
         (("yes", (("bool-value", truth),)), ("decimal", (("f64-literal", "1.5"),))),
         (("call", "yes"), discard, ("call", "decimal"), discard, 42), b""),
    )
    digest = hashlib.sha256()
    for name, source, functions, postfix, stdout in cases:
        expected = expected_expression_elf(postfix, functions=functions)
        digest.update(check_native_case(vm, compiler, None, work, name, source, expected, 42, stdout=stdout))

    refused = (
        ("discard-value-call-needs-separator",
         b"fn f() -> i64 {1} fn main() -> i64 {f() 42}"),
        ("discard-value-call-still-checks-arity",
         b"fn f(x:i64) -> i64 {x} fn main() -> i64 {f(); 42}"),
        ("discard-value-call-still-checks-effects",
         b"fn f() -> i64 with IO {0} fn main() -> i64 with Mut {f(); 42}"),
        ("discarded-call-leaves-no-result",
         b"fn f() -> i64 {42} fn main() -> i64 {f();}"),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == DISCARD_CALL_CORPUS_SHA256, "the published discarded call corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_print_string(vm, compiler, work):
    output = ("print-string",)
    say = ("say", (("parameter", 1, 0), output), False)
    cases = (
        ("print-forwarded-string-bytes",
         rb'fn relay(s: string) with IO {say(s);} fn say(msg: string) with IO {print(msg);} '
         rb'fn main() -> i64 with IO {relay("A\0\xff"); 42}',
         (("relay", (("parameter", 1, 0), ("unit-call", "say", 1)), False), say),
         (("string", b"A\0\xff"), ("unit-call", "relay", 1), 42), b"A\0\xff"),
        ("print-empty-string-parameter",
         b'fn say(msg: string) {print(msg);} fn main() -> i64 with IO {say(""); print("done"); 42}',
         (say,),
         (("string", b""), ("unit-call", "say", 1), ("print", b"done"), 42), b"done"),
        ("print-string-retains-integer-parameter",
         b'fn say(msg: string, n: i64) -> i64 with IO {print(msg); n} '
         b'fn main() -> i64 with IO {say("answer", 42)}',
         (("say", (("parameter", 2, 0), output, ("parameter", 2, 1))),),
         (("string", b"answer"), 42, ("call", "say", 2)), b"answer"),
    )
    digest = hashlib.sha256()
    for name, source, functions, postfix, stdout in cases:
        expected = expected_expression_elf(postfix, functions=functions)
        digest.update(check_native_case(vm, compiler, None, work, name, source, expected, 42, stdout=stdout))

    refused = (
        ("print-string-rejects-i64-parameter",
         b'fn say(n: i64) {print(n);} fn main() -> i64 {say(42); 42}'),
        ("print-string-rejects-shadowed-parameter",
         b'fn say(s: string) {let s = 42; print(s);} fn main() -> i64 {say("a"); 42}'),
        ("print-string-rejects-extra-argument",
         b'fn say(s: string) {print(s, s);} fn main() -> i64 {say("a"); 42}'),
        ("print-string-requires-io",
         b'fn say(s: string) with Mut {print(s);} fn main() -> i64 {say("a"); 42}'),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == PRINT_STRING_CORPUS_SHA256, "the published print string corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_local_arrays(vm, compiler, work):
    fill = ("local-array-fill", 16, 2, 8, 0)
    address = ("local-array-address", -16, 2, 8)
    load = ("local-array-load", -16, 2, 8)
    store = ("global-store", 8)
    i = ("load", 0)
    release_array = ("drop-locals", 2)
    parameter = ("parameter", 1, 0)
    cases = (
        ("local-array-scalar-offsets",
         b"fn main() -> i64 {let x=10; var a:[i64;2]=[1;2]; let y=7; a[1]=25; x+y+a[1]}",
         (), (10, ("local-array-fill", 16, 2, 8, 1), 7,
              1, ("local-array-address", -24, 2, 8), 25, store,
              i, ("load", 3), "+", 1, ("local-array-load", -24, 2, 8), "+"), True, 42),
        ("local-byte-array-sign",
         b"fn main() -> i64 {let a:[i8;3]=[-1;3]; 43+a[2]}",
         (), (("local-array-fill", 8, 3, 1, -1), 43, 2, ("local-array-load", -8, 3, 1), "+"),
         True, 42),
        ("local-byte-array-store",
         b"fn main() -> i64 {var a:[i8;3]=[0;1]; a[2]=0xfe as i8; 44+a[2]}",
         (), (("local-array-fill", 8, 3, 1, 0), 2, ("local-array-address", -8, 3, 1),
              254, ("truncate-byte",), ("global-store", 1), 44, 2,
              ("local-array-load", -8, 3, 1), "+"), True, 42),
        ("local-array-loop-cleanup",
         b"fn main() -> i64 {var i=0; while i<3 {var a:[i64;2]=[0;1]; a[0]=i; i=i+1; "
         b"if i<3 {continue;} break;} let last=39; last+i}",
         (), (0, ("while", (i, 3), "<",
                  (fill, 0, ("local-array-address", -24, 2, 8), i, store, i, 1, "+", ("store", 0),
                   ("loop-if", (i, 3), "<", (release_array, "continue")),
                   release_array, "break", release_array)), 39, ("load", 1), i, "+"), True, 42),
        ("local-array-recursive-frame",
         b"fn total(n:i64) -> i64 {var a:[i64;2]=[0;2]; a[0]=n; "
         b"if n>0 {return total(n-1)+a[0]} return a[0]} fn main() -> i64 {total(8)+6}",
         (("total", (fill, 0, address, parameter, store,
                     ("loop-if", (parameter, 0), ">", (
                         parameter, 1, "-", ("call", "total", 1), 0, load, "+", "return")),
                     0, load, "return")),), (8, ("call", "total", 1), 6, "+"), False, 42),
        ("local-array-bounds-first",
         b"fn main() -> i64 {var a:[i64;2]=[0;2]; a[-1]=1/0; 42}",
         (), (fill, -1, address, 1, 0, "/", store, 42), True, 1),
    )
    digest = hashlib.sha256()
    for name, source, functions, postfix, frame, status in cases:
        expected = expected_expression_elf(postfix, functions=functions, local_frame=frame)
        digest.update(check_native_case(vm, compiler, None, work, name, source, expected, status))

    refused = (
        ("local-array-immutable", b"fn main() -> i64 {let a:[i64;1]=[0;1]; a[0]=42; a[0]}"),
        ("local-array-no-scalar-conversion", b"fn main() -> i64 {var a:[i64;1]=[0;1]; a}"),
        ("local-array-no-whole-assignment", b"fn main() -> i64 {var a:[i64;1]=[0;1]; a=42; 42}"),
        ("local-array-no-bool-index", b"fn main() -> i64 {var a:[i64;1]=[0;1]; a[(true)]}"),
        ("local-array-invalid-initializer", b"fn main() -> i64 {var a:[i64;2]=[1;1]; 42}"),
        ("local-array-invalid-byte", b"fn main() -> i64 {var a:[i8;1]=[128;1]; 42}"),
        ("local-array-zero-length", b"fn main() -> i64 {var a:[i64;0]=[0;0]; 42}"),
        ("local-array-frame-limit", b"fn main() -> i64 {let x=42; var a:[i64;131072]=[0;1]; x}"),
        ("local-scalar-shadows-array",
         b"var a:[i64;1]=[42;1]; fn main() -> i64 {let a=0; a[0]}"),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == LOCAL_ARRAY_CORPUS_SHA256, "the published local array corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_radix_bit_patterns(vm, compiler, work):
    minimum = -(1 << 63)
    bit_mask = (1 << 64) - 1
    cases = (
        ("radix-hexadecimal-sign-bit", b"fn main() -> i64 {if 42|0x8000_0000_0000_0000 "
         b"== -9223372036854775766 {42} else {0}}",
         (42, minimum, "|", minimum + 42, ("if", "==", (42,), (0,))), 0, 42, b""),
        ("radix-binary-full-mask", f"fn main() -> i64 {{0b{bit_mask:b}&42}}".encode("ascii"),
         (-1, 42, "&"), 0, 42, b""),
        ("radix-octal-signed-shift", f"fn main() -> i64 {{if 0o{bit_mask:o} >> 63 == -1 "
         f"{{42}} else {{0}}}}".encode("ascii"),
         (-1, 63, ">>", -1, ("if", "==", (42,), (0,))), 0, 42, b""),
        ("radix-global-initializer",
         b"var N:i64=0xFFFF_FFFF_FFFF_FFFF; fn main() -> i64 {N+43}",
         (("global-fill", GLOBALS_BASE, 1, 8, -1), ("global-scalar", GLOBALS_BASE), 43, "+"), 8, 42, b""),
        ("radix-signed-overflow-still-traps", b"fn main() -> i64 {0x8000000000000000-1}",
         (minimum, 1, "-"), 0, 1, overflow_message("-")),
    )
    digest = hashlib.sha256()
    for name, source, postfix, storage, status, stderr in cases:
        expected = expected_expression_elf(postfix, globals_size=storage)
        digest.update(check_native_case(vm, compiler, None, work, name, source, expected, status, stderr))

    refused = (
        ("radix-mask-is-not-an-array-length",
         b"fn main() -> i64 {var x:[i64;0xffffffffffffffff]=[0;1]; 42}"),
        ("radix-mask-too-wide-in-initializer",
         b"var N:i64=0x10000000000000000; fn main() -> i64 {42}"),
        ("radix-mask-not-a-float",
         b"fn main() -> i64 {if 0xffffffffffffffff.0 == 1.0 {42} else {0}}"),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == RADIX_MASK_CORPUS_SHA256, "the published radix bit pattern corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_adjacent_calls(vm, compiler, work):
    scalar = ("global-scalar", GLOBALS_BASE)
    i = ("load", 0)
    truth = (((1,), "bool"),)
    cases = (
        ("loop-call-before-assignment",
         b"var N:i64=0; fn step() {N=N+14;} "
         b"fn main() -> i64 {var i=0; while i<3 {step() i=i+1} N}",
         (("step", (scalar, 14, "+", ("global-scalar-store", GLOBALS_BASE)), False),),
         (0, ("while", (i, 3), "<", (("unit-call", "step"), i, 1, "+", ("store", 0))), scalar),
         True, 8, b""),
        ("loop-discarded-call-before-return",
         b"fn f() -> i64 {7} fn main() -> i64 {while true {f() return 42} 0}",
         (("f", (7,)),),
         (("while", (), truth, (("call", "f"), ("discard-result",), 42, "return")), 0),
         False, 0, b""),
        ("adjacent-output-commands-in-arm",
         b'fn main() -> i64 {if true {print("a") print_char(98)} 42}',
         (), (("loop-if", (), truth, (("print", b"a"), 98, ("print-char",))), 42),
         False, 0, b"ab"),
    )
    digest = hashlib.sha256()
    for name, source, functions, postfix, frame, storage, stdout in cases:
        expected = expected_expression_elf(postfix, functions=functions, local_frame=frame,
                                           globals_size=storage)
        digest.update(check_native_case(vm, compiler, None, work, name, source, expected, 42, stdout=stdout))

    refused = (
        ("adjacent-call-needs-gap", b"fn f() {} fn main() -> i64 {while true {f()return 42} 0}"),
        ("adjacent-top-level-needs-separator", b"fn f() {} fn main() -> i64 {f() return 42}"),
        ("adjacent-call-needs-command", b"fn f() {} fn main() -> i64 {while true {f() unknown} 0}"),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == ADJACENT_CALL_CORPUS_SHA256, "the published adjacent call corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_float_conversions(vm, compiler, work):
    minimum, maximum = -(1 << 63), (1 << 63) - 1
    cast = ("i64-to-f64",)

    def bits(value):
        return struct.unpack("<q", struct.pack("<d", value))[0]

    cases = (
        ("i64-to-f64-round-positive", b"f64_to_bits(9007199254740993 as f64) == 0x4340000000000000",
         (9007199254740993, cast, bits(float(9007199254740993)))),
        ("i64-to-f64-round-negative", b"f64_to_bits(-9007199254740995 as f64) == 0xc340000000000002",
         (-9007199254740995, cast, bits(float(-9007199254740995)))),
        ("i64-to-f64-maximum", b"f64_to_bits(9223372036854775807 as f64) == 0x43e0000000000000",
         (maximum, cast, bits(float(maximum)))),
        ("i64-to-f64-minimum", b"f64_to_bits(-9223372036854775808 as f64) == 0xc3e0000000000000",
         (minimum, cast, bits(float(minimum)))),
        ("f64-to-bits-negative-zero", b"f64_to_bits(-0.0) == 0x8000000000000000",
         (("f64-literal", "-0.0"), bits(-0.0))),
        ("f64-to-bits-infinity", b"f64_to_bits(1.0 / 0.0) == 0x7ff0000000000000",
         (("f64-literal", "1.0"), ("f64-literal", "0.0"), ("f64-op", "/"), bits(float("inf")))),
        ("f64-identity-cast", b"f64_to_bits(1.5 as f64) == 0x3ff8000000000000",
         (("f64-literal", "1.5"), bits(1.5))),
    )
    digest = hashlib.sha256()
    for name, condition, operands in cases:
        source = b"fn main() -> i64 {if " + condition + b" {42} else {0}}"
        expected = expected_expression_elf((*operands, ("if", "==", (42,), (0,))))
        digest.update(check_native_case(vm, compiler, None, work, name, source, expected, 42))

    refused = (
        ("f64-to-bits-requires-f64", b"fn main() -> i64 {f64_to_bits(42)}"),
        ("f64-to-bits-no-argument", b"fn main() -> i64 {f64_to_bits()}"),
        ("f64-to-bits-extra-argument", b"fn main() -> i64 {f64_to_bits(1.0, 2.0)}"),
        ("f64-cast-rejects-bool", b"fn main() -> i64 {f64_to_bits((true) as f64)}"),
        ("f64-to-i64-numeric-cast-unsupported", b"fn main() -> i64 {42.0 as i64}"),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == F64_CONVERSION_CORPUS_SHA256, "the published f64 conversion corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_bool_casts(vm, compiler, work):
    parameter = ("parameter", 1, 0)
    truth = (((1,), "bool"),)
    cases = (
        ("bool-call-to-i64-into-binding",
         b"fn matched(v:i64) -> bool {v==42} fn main() -> i64 {let hit=matched(42) as i64; "
         b"let miss=matched(0) as i64; hit*42+miss}",
         (("matched", (("bool-value", (((parameter, 42), "=="),)),)),),
         (42, ("call", "matched", 1), 0, ("call", "matched", 1),
          ("load", 0), 42, "*", ("load", 1), "+"), True),
        ("bool-literal-to-i64-precedence",
         b"fn main() -> i64 {if true as i64 == 1 {42 + false as i64} else {0}}",
         (), (1, 1, ("if", "==", (42, 0, "+"), (0,))), False),
        ("bool-param-to-i64", b"fn f(b:bool) -> i64 {b as i64} fn main() -> i64 {f(true)+41}",
         (("f", (parameter,)),), (("bool-value", truth), ("call", "f", 1), 41, "+"), False),
        ("bool-local-to-i64", b"fn main() -> i64 {let yes = true; yes as i64 + 41}",
         (), (("bool-value", truth), ("load", 0), 41, "+"), True),
        ("bool-comparison-group-to-i64", b"fn main() -> i64 {(120 < 130) as i64 * 42}",
         (), (("bool-value", (((120, 130), "<"),)), 42, "*"), False),
    )
    digest = hashlib.sha256()
    for name, source, functions, postfix, frame in cases:
        expected = expected_expression_elf(postfix, functions=functions, local_frame=frame)
        digest.update(check_native_case(vm, compiler, None, work, name, source, expected, 42))

    refused = (
        ("bool-no-implicit-arithmetic", b"fn main() -> i64 {true+42}"),
        ("bool-no-implicit-comparison", b"fn main() -> i64 {if false == 0 {42} else {0}}"),
        ("bool-no-implicit-return", b"fn main() -> i64 {false}"),
        ("i64-no-bool-cast", b"fn main() -> i64 {(42 as bool) as i64}"),
        ("bool-no-direct-i8-cast", b"fn main() -> i64 {true as i8}"),
        ("bool-not-applied-to-cast-integer", b"fn main() -> i64 {if !true as i64 == 1 {42} else {0}}"),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == BOOL_CAST_CORPUS_SHA256, "the published boolean cast corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_string_values(vm, compiler, work):
    def literal(message):
        return ("string", message)

    output = ("print-string",)
    length = ("string-length",)
    load = ("load", 0)
    choice = ("if", "==", (literal(b"division by zero"),), (literal(b"remainder by zero"),))
    cases = (
        ("string-conditional-local-to-helper",
         b'fn say(s:string) with IO {print(s);} fn main() -> i64 with IO {let op=29; '
         b'let reason=if op==20 {"division by zero"} else {"remainder by zero"}; say(reason); 42}',
         (("say", (("parameter", 1, 0), output), False),),
         (29, load, 20, choice, ("load", 1), ("unit-call", "say", 1), 42), True, b"remainder by zero"),
        ("string-assignment-and-empty-branch",
         rb'fn main() -> i64 {var message:string = ""; '
         rb'message = if false {""} else {"a\0\xff"}; print(message); str_len(message)+39}',
         (), (literal(b""), ("if", (((0,), "bool"),), (literal(b""),), (literal(b"a\0\xff"),)),
              ("store", 0), load, output, load, length, 39, "+"), True, b"a\0\xff"),
        ("string-conditional-direct-argument",
         b'fn main() -> i64 {str_len(if true {"ab"} else {"."})+40}',
         (), (("if", (((1,), "bool"),), (literal(b"ab"),), (literal(b"."),)), length, 40, "+"), False, b""),
        ("string-local-shadow-and-index",
         b'fn f(s:string) -> i64 {let s = "Z"; str_char_at(s,0)-48} fn main() -> i64 {f("b")}',
         (("f", (literal(b"Z"), load, 0, ("string-byte",), 48, "-")),),
         (literal(b"b"), ("call", "f", 1)), False, b""),
    )
    digest = hashlib.sha256()
    for name, source, functions, postfix, frame, stdout in cases:
        expected = expected_expression_elf(postfix, functions=functions, local_frame=frame)
        digest.update(check_native_case(vm, compiler, None, work, name, source, expected, 42, stdout=stdout))

    refused = (
        ("string-incompatible-arms", b'fn main() -> i64 {let s = if true {"a"} else {1}; 42}'),
        ("string-incompatible-assignment", b'fn main() -> i64 {var s = "a"; s = 42; 42}'),
        ("string-no-implicit-arithmetic", b'fn main() -> i64 {"a"+"b"}'),
        ("string-no-address-comparison", b'fn main() -> i64 {if "a"=="a" {42} else {0}}'),
        ("string-no-numeric-negation", b'fn main() -> i64 {let s = -"a"; 42}'),
        ("string-no-numeric-result", b'fn main() -> i64 {"a"}'),
        ("string-no-direct-condition", b'fn main() -> i64 {if "a" {42} else {0}}'),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == STRING_VALUE_CORPUS_SHA256, "the published string value corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_string_indexes(vm, compiler, work):
    index = ("string-byte",)
    load = ("load", 0)
    cases = (
        ("string-index-local",
         b'fn main() -> i64 {let s="*x"; s[0 as usize]}',
         (("string", b"*x"), load, 0, index), (), True, 42),
        ("string-index-parameter",
         b'fn f(s:string) -> i64 {s[1]} fn main() -> i64 {f("x*")}',
         (("string", b"x*"), ("call", "f", 1)),
         (("f", (("parameter", 1, 0), 1, index)),), False, 42),
        ("string-index-literal-nul",
         rb'fn main() -> i64 {"x\0*"[1]+42}',
         (("string", b"x\0*"), 1, index, 42, "+"), (), False, 42),
        ("string-index-signed-byte",
         rb'fn main() -> i64 {("\xff")[0]+43}',
         (("string", b"\xff"), 0, index, 43, "+"), (), False, 42),
        ("string-index-in-if-arm",
         b'fn main() -> i64 {let s="*"; if true {s[0]} else {0}}',
         (("string", b"*"), ("if", (((1,), "bool"),), (load, 0, index), (0,))), (), True, 42),
        ("string-index-negative",
         b'fn main() -> i64 {"*"[0-1]}',
         (("string", b"*"), 0, 1, "-", index), (), False, 1),
        ("string-index-at-length",
         b'fn main() -> i64 {"*"[1]}',
         (("string", b"*"), 1, index), (), False, 1),
        ("string-index-empty",
         b'fn main() -> i64 {""[0]}',
         (("string", b""), 0, index), (), False, 1),
    )
    digest = hashlib.sha256()
    for name, source, postfix, functions, frame, status in cases:
        expected = expected_expression_elf(postfix, functions=functions, local_frame=frame)
        digest.update(check_native_case(vm, compiler, None, work, name, source, expected, status))
    refused = (
        ("string-index-float", b'fn main() -> i64 {"*"[0.0]}'),
        ("string-index-bool", b'fn main() -> i64 {"*"[false]}'),
        ("string-index-integer-base", b'fn main() -> i64 {42[0]}'),
        ("string-index-assignment", b'fn main() -> i64 {var s="*"; s[0]=0; 42}'),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == STRING_INDEX_CORPUS_SHA256, "the published string indexing corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_write_file(vm, compiler, work):
    array = b"var DATA:[i8;4]=[0;4]; "
    ptr = ("array-pointer", GLOBALS_BASE)
    index = ("global-store-address", GLOBALS_BASE, 4, 1)
    store = ("global-store", 1)
    write = ("write-file", 4)
    path = ("string", b"out.bin")
    cases = (
        ("write-file-truncates-and-writes",
         array + b'fn main() -> i64 with IO, Mut {DATA[0]=65; DATA[2]=-1; '
         b'if write_file("out.bin", DATA, 3)==3 {42} else {0}}',
         (0, index, 65, store, 2, index, -1, store,
          path, ptr, 3, write, 3, ("if", "==", (42,), (0,))), False, 4, b"A\0\xff"),
        ("write-file-zero-length",
         array + b'fn main() -> i64 {if write_file("out.bin", DATA, 0)==0 {42} else {0}}',
         (path, ptr, 0, write, 0, ("if", "==", (42,), (0,))), False, 4, b""),
        ("write-file-invalid-length-no-truncation",
         array + b'fn main() -> i64 {if write_file("out.bin", DATA, 5)==-22 {42} else {0}}',
         (path, ptr, 5, write, -22, ("if", "==", (42,), (0,))), False, 4, b"previous"),
        ("write-file-nul-in-path-no-truncation",
         array + rb'fn main() -> i64 {if write_file("out.bin\0tail", DATA, 1)==-22 {42} else {0}}',
         (("string", b"out.bin\0tail"), ptr, 1, write, -22, ("if", "==", (42,), (0,))), False, 4, b"previous"),
        ("write-file-open-error",
         array + b'fn main() -> i64 {if write_file("missing/out.bin", DATA, 3)<0 {42} else {0}}',
         (("string", b"missing/out.bin"), ptr, 3, write, 0, ("if", "<", (42,), (0,))), False, 4, b"previous"),
        ("write-file-local-array-and-string",
         b'fn main() -> i64 {let data:[i8;3]=[42;3]; let p="out.bin"; '
         b'if write_file(p, data, 3)==3 {42} else {0}}',
         (("local-array-fill", 8, 3, 1, 42), path, ("load", 1), ("local-array-pointer", -8),
          3, ("write-file", 3), 3, ("if", "==", (42,), (0,))), True, 0, b"***"),
    )
    digest = hashlib.sha256()
    for name, source, postfix, frame, storage, contents in cases:
        expected = expected_expression_elf(postfix, local_frame=frame, globals_size=storage)
        first = run(vm, source, compiler, MEMORY)
        second = run(vm, source, compiler, MEMORY)
        require(first == second == (0, expected), f"{name}: ELF differs from the expected bytes")

        directory = work / name
        directory.mkdir()
        output = directory / "out.bin"
        output.write_bytes(b"previous")
        program = directory / "program.elf"
        program.write_bytes(first[1])
        program.chmod(0o700)
        process = subprocess.run([program], cwd=directory, capture_output=True, timeout=10)
        require((process.returncode, process.stdout, process.stderr) == (42, b"", b""),
                f"{name}: unexpected native result")
        require(output.read_bytes() == contents, f"{name}: output file differs from the expected bytes")
        digest.update(first[1])

    refused = (
        ("write-file-nonbyte-array", b'var A:[i64;1]=[0;1]; fn main() -> i64 {write_file("out", A, 1)}'),
        ("write-file-scalar-buffer", b'var A:i64=0; fn main() -> i64 {write_file("out", A, 1)}'),
        ("write-file-nonstring-path", array + b"fn main() -> i64 {write_file(1, DATA, 1)}"),
        ("write-file-noninteger-count", array + b'fn main() -> i64 {write_file("out", DATA, 1.0)}'),
        ("write-file-io-effect", array + b'fn main() -> i64 with Mut {write_file("out", DATA, 1)}'),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == WRITE_FILE_CORPUS_SHA256, "the published write_file corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_file_size(vm, compiler, work):
    size = ("file-size",)
    match = ("if", "==", (42,), (0,))
    global_path = b"var P:[i8;2]=[0;2]; "
    set_global = (0, ("global-store-address", GLOBALS_BASE, 2, 1), 97, ("global-store", 1))
    cases = (
        ("file-size-string", b'fn main() -> i64 with IO {if file_size("a")==3 {42} else {0}}',
         (("string", b"a"), size, 3, match), False, 0),
        ("file-size-empty-file", b'fn main() -> i64 {if file_size("empty")==0 {42} else {0}}',
         (("string", b"empty"), size, 0, match), False, 0),
        ("file-size-sparse",
         b'fn main() -> i64 {if file_size("sparse")==4294967303 {42} else {0}}',
         (("string", b"sparse"), size, 4294967303, match), False, 0),
        ("file-size-missing", b'fn main() -> i64 {if file_size("absent")==-1 {42} else {0}}',
         (("string", b"absent"), size, -1, match), False, 0),
        ("file-size-directory", b'fn main() -> i64 {if file_size(".")==-1 {42} else {0}}',
         (("string", b"."), size, -1, match), False, 0),
        ("file-size-interior-nul", rb'fn main() -> i64 {if file_size("a\0b")==-1 {42} else {0}}',
         (("string", b"a\0b"), size, -1, match), False, 0),
        ("file-size-global-buffer",
         global_path + b"fn main() -> i64 with IO, Mut {P[0]=97; if file_size(P)==3 {42} else {0}}",
         (*set_global, ("array-pointer", GLOBALS_BASE), ("file-size", 2), 3, match), False, 2),
        ("file-size-unterminated-buffer",
         b"var P:[i8;1]=[97;1]; fn main() -> i64 {if file_size(P)==-1 {42} else {0}}",
         (("global-fill", GLOBALS_BASE, 1, 1, 97), ("array-pointer", GLOBALS_BASE),
          ("file-size", 1), -1, match), False, 1),
        ("file-size-local-buffer",
         global_path + b"fn main() -> i64 {var P:[i8;2]=[0;2]; P[0]=97; if file_size(P)==3 {42} else {0}}",
         (("local-array-fill", 8, 2, 1, 0), 0, ("local-array-address", -8, 2, 1),
          97, ("global-store", 1), ("local-array-pointer", -8), ("file-size", 2), 3, match), True, 2),
        ("file-size-string-shadows-array",
         global_path + b'fn main() -> i64 {let P="a"; if file_size(P)==3 {42} else {0}}',
         (("string", b"a"), ("load", 0), size, 3, match), True, 2),
    )
    digest = hashlib.sha256()
    for name, source, postfix, frame, globals_size in cases:
        expected = expected_expression_elf(postfix, local_frame=frame, globals_size=globals_size)
        first = run(vm, source, compiler, MEMORY)
        second = run(vm, source, compiler, MEMORY)
        require(first == second == (0, expected), f"{name}: ELF differs from the expected bytes")

        directory = work / name
        directory.mkdir()
        (directory / "a").write_bytes(b"abc")
        (directory / "empty").touch()
        if name == "file-size-sparse":
            with (directory / "sparse").open("wb") as sparse:
                sparse.truncate(4294967303)
        program = directory / "program.elf"
        program.write_bytes(first[1])
        program.chmod(0o700)
        process = subprocess.run([program], cwd=directory, capture_output=True, timeout=10)
        require((process.returncode, process.stdout, process.stderr) == (42, b"", b""),
                f"{name}: unexpected native result")
        digest.update(first[1])

    refused = (
        ("file-size-nonbyte-array", b"var P:[i64;1]=[0;1]; fn main() -> i64 {file_size(P)}"),
        ("file-size-integer", b"fn main() -> i64 {file_size(1)}"),
        ("file-size-missing-argument", b"fn main() -> i64 {file_size()}"),
        ("file-size-extra-argument", b'fn main() -> i64 {file_size("a", 1)}'),
        ("file-size-io-effect", b'fn main() -> i64 with Mut {file_size("a")}'),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == FILE_SIZE_CORPUS_SHA256, "the published file_size corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_read_file(vm, compiler, work):
    read = ("read-file",)
    output = ("print-string",)
    length = ("string-length",)
    binary = b"A\0\xff"
    large = bytes(range(256)) * 40 + b"tail"
    fixtures = {"a": binary, "b": large, "e": b"", "page": b"P" * 4092}
    cases = (
        ("read-file-binary",
         b'fn main() -> i64 with IO {print(read_file("a")); 42}',
         (("string", b"a"), read, output, 42), False, 0, binary),
        ("read-file-growth-preserves-earlier-read",
         b'fn main() -> i64 {let a=read_file("b"); print(read_file("a")); print(a); 42}',
         (("string", b"b"), read, ("string", b"a"), read, output, ("load", 0), output, 42),
         True, 0, binary + large),
        ("read-file-at-buffer-boundary",
         b'fn main() -> i64 {print(read_file("page")); 42}',
         (("string", b"page"), read, output, 42), False, 0, fixtures["page"]),
        ("read-file-empty",
         b'fn main() -> i64 {str_len(read_file("e"))+42}',
         (("string", b"e"), read, length, 42, "+"), False, 0, b""),
        ("read-file-missing",
         b'fn main() -> i64 {str_len(read_file("missing"))+42}',
         (("string", b"missing"), read, length, 42, "+"), False, 0, b""),
        ("read-file-directory",
         b'fn main() -> i64 {str_len(read_file("."))+42}',
         (("string", b"."), read, length, 42, "+"), False, 0, b""),
        ("read-file-embedded-nul-in-path",
         rb'fn main() -> i64 {str_len(read_file("a\0x"))+42}',
         (("string", b"a\0x"), read, length, 42, "+"), False, 0, b""),
        ("read-file-global-buffer",
         b"var P:[i8;2]=[0;2]; fn main() -> i64 {P[0]=97; print(read_file(P)); 42}",
         (0, ("global-store-address", GLOBALS_BASE, 2, 1), 97, ("global-store", 1),
          ("array-pointer", GLOBALS_BASE), ("read-file", 2), output, 42), False, 2, binary),
        ("read-file-unterminated-local-buffer",
         b"fn main() -> i64 {let p:[i8;1]=[97;1]; str_len(read_file(p))+42}",
         (("local-array-fill", 8, 1, 1, 97), ("local-array-pointer", -8), ("read-file", 1),
          length, 42, "+"), True, 0, b""),
    )
    digest = hashlib.sha256()
    for name, source, postfix, frame, globals_size, stdout in cases:
        first = run(vm, source, compiler, MEMORY)
        require(first[0] == 0, f"{name}: L2 refused a valid read_file program")
        expected = expected_expression_elf(postfix, local_frame=frame, globals_size=globals_size)
        second = run(vm, source, compiler, MEMORY)
        require(first == second == (0, expected), f"{name}: ELF differs from the expected bytes")
        directory = work / name
        directory.mkdir()
        for file_name, contents in fixtures.items():
            (directory / file_name).write_bytes(contents)
        program = directory / "program.elf"
        program.write_bytes(first[1])
        program.chmod(0o700)
        process = subprocess.run([program], cwd=directory, capture_output=True, timeout=10)
        require((process.returncode, process.stdout, process.stderr) == (42, stdout, b""),
                f"{name}: unexpected native result")
        digest.update(first[1])

    refused = (
        ("read-file-nonbyte-array", b"var P:[i64;1]=[0;1]; fn main() -> i64 {str_len(read_file(P))}"),
        ("read-file-integer", b"fn main() -> i64 {str_len(read_file(1))}"),
        ("read-file-missing-argument", b"fn main() -> i64 {str_len(read_file())}"),
        ("read-file-extra-argument", b'fn main() -> i64 {str_len(read_file("a", 1))}'),
        ("read-file-io-effect", b'fn main() -> i64 with Mut {str_len(read_file("a"))}'),
        ("read-file-numeric-result", b'fn main() -> i64 {read_file("a")}'),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == READ_FILE_CORPUS_SHA256, "the published read_file corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_argv(vm, compiler, work):
    count = ("arg-count",)
    get = ("get-arg",)
    output = ("print-string",)
    length = ("string-length",)
    load = ("load", 0)
    pick = ("if", "==", (42,), (0,))
    large = b"x" * 65537
    cases = (
        ("argv-count-no-arguments", b"fn main() -> i64 {if arg_count()==0 {42} else {0}}",
         (), (count, 0, pick), (), False, 0, b""),
        ("argv-count-excludes-name", b"fn main() -> i64 {if arg_count()==3 {42} else {0}}",
         (b"abc", b"", b"d"), (count, 3, pick), (), False, 0, b""),
        ("argv-copy-and-retain",
         b'fn main() -> i64 {let first=get_arg(0); print(get_arg(1)); print(first); 42}',
         (b"a b\xff", b"\xc3\xa7"),
         (0, get, 1, get, output, load, output, 42), (), True, 0, b"\xc3\xa7a b\xff"),
        ("argv-empty-argument", b'fn main() -> i64 {str_len(get_arg(1))+42}',
         (b"not empty", b""), (1, get, length, 42, "+"), (), False, 0, b""),
        ("argv-negative", b'fn main() -> i64 {str_len(get_arg(0-1))+42}',
         (b"abc",), (0, 1, "-", get, length, 42, "+"), (), False, 0, b""),
        ("argv-past-end", b'fn main() -> i64 {str_len(get_arg(arg_count()))+42}',
         (b"abc",), (count, get, length, 42, "+"), (), False, 0, b""),
        ("argv-no-arguments-lookup", b'fn main() -> i64 {str_len(get_arg(0))+42}',
         (), (0, get, length, 42, "+"), (), False, 0, b""),
        ("argv-helper-with-existing-globals",
         b'var B:[i8;1]=[42;1]; fn f(i:i64) -> i64 {str_len(get_arg(i))} '
         b'fn main() -> i64 {if f(0)==65537 {B[0]} else {0}}',
         (large,), (("global-fill", GLOBALS_BASE, 1, 1, 42), 0, ("call", "f", 1), 65537,
                    ("if", "==", (0, ("global-load", GLOBALS_BASE, 1, 1)), (0,))),
         (("f", (("parameter", 1, 0), get, length)),), False, 1, b""),
    )
    digest = hashlib.sha256()
    for name, source, arguments, postfix, functions, frame, storage, stdout in cases:
        first = run(vm, source, compiler, MEMORY)
        require(first[0] == 0, f"{name}: L2 refused a valid argv program")
        expected = expected_expression_elf(postfix, functions=functions, local_frame=frame,
                                           globals_size=storage, argv=True)
        second = run(vm, source, compiler, MEMORY)
        require(first == second == (0, expected), f"{name}: ELF differs from the expected bytes")
        program = work / f"{name}.elf"
        program.write_bytes(first[1])
        program.chmod(0o700)
        process = subprocess.run([program, *arguments], capture_output=True,
                                 env={"SPOROS_ARGV_SENTINEL": "not an argument"}, timeout=10)
        require((process.returncode, process.stdout, process.stderr) == (42, stdout, b""),
                f"{name}: unexpected native result")
        digest.update(first[1])

    refused = (
        ("argv-count-extra-argument", b"fn main() -> i64 {arg_count(0)}"),
        ("argv-get-missing-argument", b"fn main() -> i64 {str_len(get_arg())}"),
        ("argv-get-extra-argument", b"fn main() -> i64 {str_len(get_arg(0, 1))}"),
        ("argv-get-noninteger-index", b"fn main() -> i64 {str_len(get_arg(true))}"),
        ("argv-get-numeric-result", b"fn main() -> i64 {get_arg(0)}"),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == ARGV_CORPUS_SHA256, "the published argv corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_exhaustive_returns(vm, compiler, work):
    pick = ("loop-if", (1, 2), "<", (42, "return"), (0, "return"))
    second = ("loop-if", (2, 3), "<", (42, "return"), (0, "return"))
    cases = (
        ("returns-both-branches",
         b"fn main() -> i64 {if 1<2 {return 42} else {return 0}}", (pick,), ()),
        ("returns-else-if-chain",
         b"fn main() -> i64 {if 1>2 {return 0} else if 2<3 {return 42} else {return 0}}",
         (("loop-if", (1, 2), ">", (0, "return"), (second,)),), ()),
        ("returns-nested-first-command",
         b"fn main() -> i64 {if 1<2 {if 2<3 {return 42} else {return 0}} else {return 0}}",
         (("loop-if", (1, 2), "<", (second,), (0, "return")),), ()),
        ("returns-from-helper",
         b"fn f(x:i64) -> i64 {if x<2 {return 42} else {return 0}} fn main() -> i64 {f(1)}",
         (1, ("call", "f", 1)),
         (("f", (("loop-if", (("parameter", 1, 0), 2), "<", (42, "return"), (0, "return")),)),)),
        ("returns-else-selected",
         b"fn main() -> i64 {if 1>2 {return 0} else {return 42}}",
         (("loop-if", (1, 2), ">", (0, "return"), (42, "return")),), ()),
    )
    digest = hashlib.sha256()
    for name, source, postfix, functions in cases:
        expected = expected_expression_elf(postfix, functions=functions)
        digest.update(check_native_case(vm, compiler, None, work, name, source, expected, 42))
    refused = (
        ("returns-without-else", b"fn main() -> i64 {if 1<2 {return 42}}"),
        ("returns-missing-chain-else", b"fn main() -> i64 {if 1<2 {return 42} else if 2<3 {return 0}}"),
        ("returns-missing-nested-else", b"fn main() -> i64 {if 1<2 {if 2<3 {return 42}} else {return 0}}"),
        ("returns-one-arm-falls-through", b"fn main() -> i64 {if 1<2 {let x=0;} else {return 42}}"),
        ("returns-loop-may-not-run",
         b"fn main() -> i64 {while 1<2 {if 2<3 {return 0} else {return 42}}}"),
    )
    for name, source in refused:
        require(run(vm, source, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    corpus_sha256 = digest.hexdigest()
    require(corpus_sha256 == EXHAUSTIVE_RETURN_CORPUS_SHA256, "the published exhaustive return corpus changed")
    return len(cases), len(refused), corpus_sha256


def check_wide_signature_registry(vm, compiler, work):
    # Compile the actual registry used during whole-source self-compilation.
    source = (ROOT / "self-hosted/compiler/lean_single.sio").read_bytes()
    declarations = re.findall(rb"^var (?:FNSIG_\w+|SCAN_TY(?:_HASH|_NEXT)?):[^\n]*", source, re.M)
    helpers = []
    for name in (b"scan_fnsig_param_type", b"fnsig_intern_scratch"):
        match = re.search(rb"^fn " + name + rb"\([^\n]*\n.*?^}", source, re.M | re.S)
        require(match is not None, f"wide signature probe could not find {name.decode()}")
        helpers.append(match[0])
    fixture = b"""
fn main() -> i64 {
    FNSIG_SCRATCH_ARITY = 23
    let first = fnsig_intern_scratch()
    if first <= 0 || fnsig_intern_scratch() != first { return 11 }
    FNSIG_SCRATCH_PARAM_TY[22] = 1
    FNSIG_SCRATCH_PARAM_HASH[22] = 42
    let second = fnsig_intern_scratch()
    if second <= 0 || second == first || fnsig_intern_scratch() != second { return 12 }
    scan_fnsig_param_type(second, 22)
    if SCAN_TY != 1 || SCAN_TY_HASH != 42 { return 13 }
    scan_fnsig_param_type(second, 23)
    if SCAN_TY != 0 || SCAN_TY_HASH != 0 { return 14 }
    FNSIG_SCRATCH_ARITY = 32
    FNSIG_SCRATCH_PARAM_TY[31] = 2
    let last = fnsig_intern_scratch()
    if last <= 0 { return 15 }
    scan_fnsig_param_type(last, 31)
    if SCAN_TY != 2 { return 16 }
    FNSIG_SCRATCH_ARITY = 33
    if fnsig_intern_scratch() != 0 { return 17 }
    42
}
"""
    program = b"\n".join([*declarations, *helpers]) + fixture
    first = run(vm, program, compiler, MEMORY)
    second = run(vm, program, compiler, MEMORY)
    require(first == second and first[0] == 0, "wide signature probe ELF was not reproduced")
    executable = work / "signature-registry.elf"
    executable.write_bytes(first[1])
    result = native_result(executable)
    require(result == (42, b"", b""), f"wide signature probe failed: {result!r}")
    digest = hashlib.sha256(first[1]).hexdigest()
    require(digest == "1d9272d1aaa8e0e92810e657969b6e390b2f3863f8dede9898faf701a28f10d5",
            "the wide signature probe ELF changed")
    return digest


def check_boundaries(vm, compiler, work):
    nesting = b"(" * MAX_PAREN_DEPTH + b"42" + b")" * MAX_PAREN_DEPTH
    source = b"fn main() -> i64 { " + nesting + b" }"
    require(run(vm, source, compiler, MEMORY) == (0, expected_elf(42)),
            "maximum supported nesting should compile")

    # Keep the exact-code regression at the old 64 KiB boundary.
    additions = (LEGACY_CODE_BYTES - 11) // 23
    source = b"fn main() -> i64 { 1" + b" + 1" * additions + b" }"
    expected = expected_expression_elf((1,) + (1, "+") * additions)
    actual = run(vm, source, compiler, MEMORY)
    require(actual == (0, expected), "near-capacity expression should emit an exact ELF")
    program = work / "code-buffer-near-capacity.elf"
    program.write_bytes(actual[1])
    require(native_result(program) == ((additions + 1) % 256, b"", b""),
            "near-capacity expression returned an unexpected native result")


def check_overflows(vm, compiler, souc, work):
    fixtures = (
        ("i64-add-overflow", "(9223372036854775807 + 1) * 3",
         (9223372036854775807, 1, "+", 3, "*"), "+"),
        ("i64-sub-overflow", "0 - 9223372036854775807 - 1 - 1",
         (0, 9223372036854775807, "-", 1, "-", 1, "-"), "-"),
        ("i64-mul-overflow", "3037000500 * 3037000500", (3037000500, 3037000500, "*"), "*"),
    )
    for name, expression, postfix, operator in fixtures:
        source = f"fn main() -> i64 {{ {expression} }}".encode("ascii")
        check_native_case(vm, compiler, souc, work, name, source,
                          expected_expression_elf(postfix), 1, overflow_message(operator))
    return len(fixtures)


def check_refusals(vm, compiler, souc, work):
    malformed = (
        ("non-decimal", b"fn main() -> i64 { 4x }"),
        ("truncated", b"fn main() -> i64 { 42"),
        ("invalid-expression", b"fn main() -> i64 { ? }"),
        ("missing-operand", b"fn main() -> i64 { 2 + }"),
        ("empty-parentheses", b"fn main() -> i64 { () }"),
        ("i64-literal-overflow", b"fn main() -> i64 { 9223372036854775808 }"),
    )
    for name, text in malformed:
        require(run(vm, text, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
        reference(souc, text, work, name, None)

    strict = (
        ("trailing-token", b"fn main() -> i64 { 42 }!", 42),
        ("unclosed-parenthesis", b"fn main() -> i64 { (2 + 3 * 4 }", 14),
    )
    for name, text, reference_status in strict:
        require(run(vm, text, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
        if souc is not None:
            reference(souc, text, work, name, reference_status)
            print(f"L2_SCOPE_REFUSAL {name} lean_single_native_exit={reference_status}")
    depth = MAX_PAREN_DEPTH + 1
    l2_only = (
        ("unexpected-operator", b"fn main() -> i64 { 2 + * 3 }"),
        ("parenthesis-limit", b"fn main() -> i64 { " + b"(" * depth + b"42" + b")" * depth + b" }"),
    )
    for name, text in l2_only:
        require(run(vm, text, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
    return len(malformed), len(strict), len(l2_only)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--return-only", action="store_true",
                        help="run the return fixtures without using lean_single")
    subset.add_argument("--code-capacity-only", action="store_true",
                        help="check both sides of the 32 MiB code limit without using lean_single")
    parser.add_argument("--no-lean-single", action="store_true",
                        help="run the complete L2 gate against independent fixture expectations")
    args = parser.parse_args()
    require(platform.system() == "Linux" and platform.machine() == "x86_64",
            "L2 native gate requires Linux x86-64")
    source_path = SPOROS / "l2.sexp"
    require(source_path.is_file(), "missing L2 source")
    souc = None if args.return_only or args.code_capacity_only or args.no_lean_single else pinned_lean_single()
    vm = MODEL / "sporos_vm"
    with tempfile.TemporaryDirectory(prefix="sporos-l2-") as name:
        work = Path(name)
        _, l1 = build_l1(work, (SPOROS / "l1.sexp").read_bytes())
        source = source_path.read_bytes()
        rc, image = run(vm, source, l1, MEMORY)
        require(rc == 0 and image.startswith(b"SPR1"), "L1 refused L2 source")
        require(run(MODEL / "spr1_check", image)[0] == 0, "spr1_check refused the L2 image")
        compiler = work / "l2.spb"
        compiler.write_bytes(image)
        if args.code_capacity_only:
            size, corpus = check_code_capacity(vm, compiler, work)
            print(f"L2_CODE_CAPACITY_PASS accepted_code_bytes={size} "
                  f"elf_sha256={corpus} l2_spr1_sha256={hashlib.sha256(image).hexdigest()}")
            return
        if args.return_only:
            accepted, refused, corpus = check_returns(vm, compiler, None, work)
            print(f"L2_RETURN_PASS return_acceptances={accepted} return_refusals={refused + 1} "
                  f"return_corpus_sha256={corpus} l2_spr1_sha256={hashlib.sha256(image).hexdigest()}")
            return
        digest = check_acceptances(vm, compiler, souc, work)
        expressions, expression_digest = check_expressions(vm, compiler, souc, work)
        check_boundaries(vm, compiler, work)
        locals_accepted, locals_refused, locals_digest = check_locals(vm, compiler, souc, work)
        if_accepted, if_refused, if_digest = check_conditionals(vm, compiler, souc, work)
        fn_accepted, fn_refused, fn_digest = check_functions(vm, compiler, souc, work)
        arg_accepted, arg_refused, arg_digest = check_parameters(vm, compiler, souc, work)
        var_accepted, var_refused, var_digest = check_mutable_locals(vm, compiler, souc, work)
        loop_accepted, loop_refused, loop_digest = check_loops(vm, compiler, souc, work)
        neg_accepted, neg_refused, neg_digest = check_negation(vm, compiler, souc, work)
        div_accepted, div_digest = check_division(vm, compiler, souc, work)
        control_accepted, control_refused, control_digest = check_loop_control(vm, compiler, souc, work)
        return_accepted, return_refused, return_digest = check_returns(vm, compiler, souc, work)
        loop_if_accepted, loop_if_refused, loop_if_digest = check_loop_conditionals(vm, compiler, work)
        loop_else_accepted, loop_else_refused, loop_else_digest = check_loop_else(vm, compiler, work)
        else_if_accepted, else_if_refused, else_if_digest = check_loop_else_if(vm, compiler, work)
        value_if_accepted, value_if_refused, value_if_digest = check_expression_else_if(vm, compiler, work)
        hex_accepted, hex_refused, hex_digest = check_hex_literals(vm, compiler, work)
        radix_accepted, radix_refused, radix_digest = check_binary_and_octal_literals(vm, compiler, work)
        decimal_accepted, decimal_refused, decimal_digest = check_decimal_separators(vm, compiler, work)
        comment_accepted, comment_refused, comment_digest = check_line_comments(vm, compiler, work)
        block_accepted, block_refused, block_digest = check_block_comments(vm, compiler, work)
        and_accepted, and_refused, and_digest = check_condition_and(vm, compiler, work)
        array_accepted, array_refused, array_digest = check_global_arrays(vm, compiler, work)
        init_accepted, init_refused, init_digest = check_global_initializers(vm, compiler, work)
        store_accepted, store_refused, store_checks, store_digest = check_indexed_stores(vm, compiler, work)
        unit_accepted, unit_refused, unit_digest = check_unit_helpers(vm, compiler, work)
        bitwise_accepted, bitwise_refused, bitwise_digest = check_bitwise(vm, compiler, work)
        body_if_accepted, body_if_refused, body_if_digest = check_body_conditionals(vm, compiler, work)
        shift_accepted, shift_refused, shift_runtime, shift_digest = check_shifts_and_casts(vm, compiler, work)
        bool_accepted, bool_refused, bool_digest = check_bool_and_or(vm, compiler, work)
        scope_accepted, scope_refused, scope_digest = check_block_locals(vm, compiler, work)
        print_accepted, print_refused, print_digest = check_print_and_not(vm, compiler, work)
        forward_accepted, forward_refused, forward_digest = check_forward_calls(vm, compiler, work)
        compare_accepted, compare_refused, compare_digest = check_bool_comparisons(vm, compiler, work)
        string_accepted, string_refused, string_digest = check_string_parameters(vm, compiler, work)
        capacity_refused, capacity_digest = check_helper_capacity(vm, compiler, work)
        arity_digest = check_parameter_capacity(vm, compiler, work)
        float_accepted, float_refused, float_digest = check_f64(vm, compiler, work)
        bool_param_accepted, bool_param_refused, bool_param_digest = check_bool_parameters(vm, compiler, work)
        print_int_accepted, print_int_refused, print_int_digest = check_print_int(vm, compiler, work)
        bool_local_accepted, bool_local_refused, bool_local_digest = check_bool_locals(vm, compiler, work)
        group_accepted, group_refused, group_digest = check_bool_groups(vm, compiler, work)
        char_accepted, char_refused, char_digest = check_print_char(vm, compiler, work)
        assignment_accepted, assignment_refused, assignment_digest = check_assignment_syntax(vm, compiler, work)
        large_elf_digest = check_large_elf_layout(vm, compiler, work)
        check_large_call_table(vm, compiler, work)
        forward_data_accepted, forward_data_refused, forward_data_digest = check_forward_globals(vm, compiler, work)
        discard_accepted, discard_refused, discard_digest = check_discarded_calls(vm, compiler, work)
        string_output_accepted, string_output_refused, string_output_digest = check_print_string(vm, compiler, work)
        local_array_accepted, local_array_refused, local_array_digest = check_local_arrays(vm, compiler, work)
        radix_mask_accepted, radix_mask_refused, radix_mask_digest = check_radix_bit_patterns(vm, compiler, work)
        adjacent_call_accepted, adjacent_call_refused, adjacent_call_digest = check_adjacent_calls(vm, compiler, work)
        conversion_accepted, conversion_refused, conversion_digest = check_float_conversions(vm, compiler, work)
        bool_cast_accepted, bool_cast_refused, bool_cast_digest = check_bool_casts(vm, compiler, work)
        string_value_accepted, string_value_refused, string_value_digest = check_string_values(vm, compiler, work)
        file_accepted, file_refused, file_digest = check_write_file(vm, compiler, work)
        size_accepted, size_refused, size_digest = check_file_size(vm, compiler, work)
        read_accepted, read_refused, read_digest = check_read_file(vm, compiler, work)
        index_accepted, index_refused, index_digest = check_string_indexes(vm, compiler, work)
        argv_accepted, argv_refused, argv_digest = check_argv(vm, compiler, work)
        exhaustive_accepted, exhaustive_refused, exhaustive_digest = check_exhaustive_returns(vm, compiler, work)
        wide_signature_digest = check_wide_signature_registry(vm, compiler, work)
        overflow_checks = check_overflows(vm, compiler, souc, work)
        shared, excluded, l2_only = check_refusals(vm, compiler, souc, work)
        verdict = "L2_NATIVE_PASS" if souc is None else "L2_DIFF_PASS"
        print(f"{verdict} legacy_acceptances=100 expression_acceptances={expressions} "
              f"overflow_checks={overflow_checks} boundary_acceptances=2 shared_refusals={shared} scope_refusals={excluded} "
              f"l2_only_refusals={l2_only} elf_corpus_sha256={digest} "
              f"expression_corpus_sha256={expression_digest} "
              f"locals_acceptances={locals_accepted} locals_refusals={locals_refused} "
              f"locals_boundary_acceptances=1 locals_overflow_checks=1 "
              f"locals_corpus_sha256={locals_digest} "
              f"if_acceptances={if_accepted} if_refusals={if_refused} "
              f"if_boundary_acceptances=1 if_overflow_checks=1 "
              f"if_corpus_sha256={if_digest} "
              f"function_acceptances={fn_accepted} function_refusals={fn_refused} "
              f"function_boundary_acceptances=1 function_overflow_checks=1 "
              f"function_corpus_sha256={fn_digest} "
              f"parameter_acceptances={arg_accepted} parameter_refusals={arg_refused} "
              f"parameter_overflow_checks=1 parameter_corpus_sha256={arg_digest} "
              f"mutable_acceptances={var_accepted} mutable_refusals={var_refused} "
              f"mutable_overflow_checks=1 mutable_corpus_sha256={var_digest} "
              f"loop_acceptances={loop_accepted} loop_refusals={loop_refused} "
              f"loop_overflow_checks=1 loop_boundary_acceptances=1 loop_corpus_sha256={loop_digest} "
              f"negation_acceptances={neg_accepted} negation_refusals={neg_refused} "
              f"negation_overflow_checks=1 negation_boundary_acceptances=1 negation_corpus_sha256={neg_digest} "
              f"division_acceptances={div_accepted} division_refusals=2 division_runtime_checks=4 "
              f"division_scope_differences=2 division_corpus_sha256={div_digest} "
              f"loop_control_acceptances={control_accepted} loop_control_shared_refusals={control_refused} "
              f"loop_control_scope_refusals=1 loop_control_corpus_sha256={control_digest} "
              f"return_acceptances={return_accepted} return_shared_refusals={return_refused} "
              f"return_scope_refusals=1 return_corpus_sha256={return_digest} "
              f"loop_if_acceptances={loop_if_accepted} loop_if_refusals={loop_if_refused} "
              f"loop_if_boundary_acceptances=1 loop_if_corpus_sha256={loop_if_digest} "
              f"loop_else_acceptances={loop_else_accepted} loop_else_refusals={loop_else_refused} "
              f"loop_else_corpus_sha256={loop_else_digest} "
              f"loop_else_if_acceptances={else_if_accepted} loop_else_if_refusals={else_if_refused} "
              f"loop_else_if_boundary_acceptances=1 loop_else_if_corpus_sha256={else_if_digest} "
              f"expression_else_if_acceptances={value_if_accepted} expression_else_if_refusals={value_if_refused} "
              f"expression_else_if_boundary_acceptances=1 expression_else_if_overflow_checks=1 "
              f"expression_else_if_corpus_sha256={value_if_digest} "
              f"hex_acceptances={hex_accepted} hex_refusals={hex_refused} hex_overflow_checks=1 "
              f"hex_corpus_sha256={hex_digest} "
              f"bin_oct_acceptances={radix_accepted} bin_oct_refusals={radix_refused} "
              f"bin_oct_corpus_sha256={radix_digest} "
              f"decimal_separator_acceptances={decimal_accepted} decimal_separator_refusals={decimal_refused} "
              f"decimal_separator_overflow_checks=1 decimal_separator_corpus_sha256={decimal_digest} "
              f"line_comment_acceptances={comment_accepted} line_comment_refusals={comment_refused} "
              f"line_comment_corpus_sha256={comment_digest} "
              f"block_comment_acceptances={block_accepted} block_comment_refusals={block_refused} "
              f"block_comment_corpus_sha256={block_digest} "
              f"condition_and_acceptances={and_accepted} condition_and_refusals={and_refused} "
              f"condition_and_overflow_checks=1 condition_and_corpus_sha256={and_digest} "
              f"global_array_acceptances={array_accepted} global_array_refusals={array_refused} "
              f"global_array_bounds_checks=2 global_array_corpus_sha256={array_digest} "
              f"global_initializer_acceptances={init_accepted} global_initializer_refusals={init_refused} "
              f"global_initializer_boundary_acceptances=1 global_initializer_corpus_sha256={init_digest} "
              f"indexed_store_acceptances={store_accepted} indexed_store_refusals={store_refused} "
              f"indexed_store_runtime_checks={store_checks} indexed_store_corpus_sha256={store_digest} "
              f"unit_helper_acceptances={unit_accepted} unit_helper_refusals={unit_refused} "
              f"unit_helper_corpus_sha256={unit_digest} "
              f"bitwise_acceptances={bitwise_accepted} bitwise_refusals={bitwise_refused} "
              f"bitwise_corpus_sha256={bitwise_digest} "
              f"body_if_acceptances={body_if_accepted} body_if_refusals={body_if_refused} "
              f"body_if_corpus_sha256={body_if_digest} "
              f"shift_cast_acceptances={shift_accepted} shift_cast_refusals={shift_refused} "
              f"shift_cast_runtime_checks={shift_runtime} shift_cast_corpus_sha256={shift_digest} "
              f"bool_or_acceptances={bool_accepted} bool_or_refusals={bool_refused} "
              f"bool_or_overflow_checks=1 bool_or_corpus_sha256={bool_digest} "
              f"block_local_acceptances={scope_accepted} block_local_refusals={scope_refused} "
              f"block_local_corpus_sha256={scope_digest} "
              f"print_not_acceptances={print_accepted} print_not_refusals={print_refused} "
              f"print_not_corpus_sha256={print_digest} "
              f"forward_acceptances={forward_accepted} forward_refusals={forward_refused} "
              f"forward_corpus_sha256={forward_digest} "
              f"bool_comparison_acceptances={compare_accepted} bool_comparison_refusals={compare_refused} "
              f"bool_comparison_corpus_sha256={compare_digest} "
              f"string_acceptances={string_accepted} string_refusals={string_refused} "
              f"string_corpus_sha256={string_digest} "
              f"helper_capacity={MAX_HELPERS} helper_capacity_refusals={capacity_refused} "
              f"helper_capacity_corpus_sha256={capacity_digest} "
              f"parameter_capacity={MAX_PARAMETERS} parameter_capacity_corpus_sha256={arity_digest} "
              f"f64_acceptances={float_accepted} f64_refusals={float_refused} "
              f"f64_corpus_sha256={float_digest} "
              f"bool_parameter_acceptances={bool_param_accepted} bool_parameter_refusals={bool_param_refused} "
              f"bool_parameter_corpus_sha256={bool_param_digest} "
              f"print_int_acceptances={print_int_accepted} print_int_refusals={print_int_refused} "
              f"print_int_corpus_sha256={print_int_digest} "
              f"bool_local_acceptances={bool_local_accepted} bool_local_refusals={bool_local_refused} "
              f"bool_local_corpus_sha256={bool_local_digest} "
              f"bool_group_acceptances={group_accepted} bool_group_refusals={group_refused} "
              f"bool_group_corpus_sha256={group_digest} "
              f"print_char_acceptances={char_accepted} print_char_refusals={char_refused} "
              f"print_char_corpus_sha256={char_digest} "
              f"assignment_syntax_acceptances={assignment_accepted} assignment_syntax_refusals={assignment_refused} "
              f"assignment_syntax_corpus_sha256={assignment_digest} "
              f"large_call_acceptances=1 large_elf_acceptances=2 large_elf_corpus_sha256={large_elf_digest} "
              f"forward_global_acceptances={forward_data_accepted} forward_global_refusals={forward_data_refused} "
              f"forward_global_corpus_sha256={forward_data_digest} "
              f"discard_call_acceptances={discard_accepted} discard_call_refusals={discard_refused} "
              f"discard_call_corpus_sha256={discard_digest} "
              f"print_string_acceptances={string_output_accepted} print_string_refusals={string_output_refused} "
              f"print_string_corpus_sha256={string_output_digest} "
              f"local_array_acceptances={local_array_accepted} local_array_refusals={local_array_refused} "
              f"local_array_corpus_sha256={local_array_digest} "
              f"radix_mask_acceptances={radix_mask_accepted} radix_mask_refusals={radix_mask_refused} "
              f"radix_mask_corpus_sha256={radix_mask_digest} "
              f"adjacent_call_acceptances={adjacent_call_accepted} adjacent_call_refusals={adjacent_call_refused} "
              f"adjacent_call_corpus_sha256={adjacent_call_digest} "
              f"f64_conversion_acceptances={conversion_accepted} f64_conversion_refusals={conversion_refused} "
              f"f64_conversion_corpus_sha256={conversion_digest} "
              f"bool_cast_acceptances={bool_cast_accepted} bool_cast_refusals={bool_cast_refused} "
              f"bool_cast_corpus_sha256={bool_cast_digest} "
              f"string_value_acceptances={string_value_accepted} string_value_refusals={string_value_refused} "
              f"string_value_corpus_sha256={string_value_digest} "
              f"write_file_acceptances={file_accepted} write_file_refusals={file_refused} "
              f"write_file_corpus_sha256={file_digest} "
              f"file_size_acceptances={size_accepted} file_size_refusals={size_refused} "
              f"file_size_corpus_sha256={size_digest} "
              f"read_file_acceptances={read_accepted} read_file_refusals={read_refused} "
              f"read_file_corpus_sha256={read_digest} "
              f"string_index_acceptances={index_accepted} string_index_refusals={index_refused} "
              f"string_index_corpus_sha256={index_digest} "
              f"argv_acceptances={argv_accepted} argv_refusals={argv_refused} "
              f"argv_corpus_sha256={argv_digest} "
              f"exhaustive_return_acceptances={exhaustive_accepted} exhaustive_return_refusals={exhaustive_refused} "
              f"exhaustive_return_corpus_sha256={exhaustive_digest} "
              f"wide_signature_elf_sha256={wide_signature_digest} "
              f"l2_spr1_sha256={hashlib.sha256(image).hexdigest()}")


if __name__ == "__main__":
    main()
