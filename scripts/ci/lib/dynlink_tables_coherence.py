"""Check both directions of the native symbol to SONAME mapping."""
import re
from pathlib import Path


def body(source, name):
    match = re.search(r"^fn " + name + r"\(.*?^}", source, re.M | re.S)
    if not match:
        raise ValueError(f"missing function {name}")
    return match.group()


def check(source):
    names = body(source, "native_v2_dynlink_lib_id_for_name")
    libraries = body(source, "native_v2_dynlink_soname_for_lib_id")
    math = body(source, "native_v2_libm_id")
    symbols = re.findall(
        r'let (\w+) = make_name\("([^"]+)"\)\s+'
        r'if native_v2_name_buf_eq\(sym_buf, sym_len, \1.buf, \1.len\) '
        r'\{ return (\d+) }', names)
    routes = re.findall(r'if native_v2_libm_id\(.*?\) > 0 \{ return (\d+) }', names)
    functions = re.findall(r'if name_eq_lit\(n, "([^"]+)"\) \{ return [1-9]\d* }', math)
    rows = re.findall(r'if lib_id == (\d+) \{ return "([^"]+)" }', libraries)
    if len(routes) != 1 or len(functions) < 6 or len(symbols) < 14:
        raise ValueError("incomplete extraction of symbol routes")
    if len(symbols) != names.count("native_v2_name_buf_eq("):
        raise ValueError("unrecognized symbol comparison")
    ids = {lid for _, _, lid in symbols} | set(routes)
    if len(rows) != len(ids) or set(dict(rows)) != ids or len(ids) < 8:
        raise ValueError("missing, duplicate or orphaned SONAME")
    if dict(rows)[routes[0]] != "libm.so.6":
        raise ValueError("wrong libm route")
    if len({name for _, name, _ in symbols} | set(functions)) != len(symbols) + len(functions):
        raise ValueError("duplicate symbol")
    return rows


if __name__ == "__main__":
    source = Path("self-hosted/native/codegen_x86_linux.sio").read_text()
    rows = check(source)
    for lid, soname in rows:
        missing = source.replace(f'if lib_id == {lid} {{ return "{soname}" }}', '')
        try:
            check(missing)
        except ValueError:
            continue
        raise SystemExit(f"accepted missing SONAME {soname}")
    print(f"dynlink tables coherent, {len(rows)} deletion controls rejected")
