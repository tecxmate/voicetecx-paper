"""Simplified to Traditional Chinese with ICU's Hans-Hant transliterator, loaded through ctypes.

The FLEURS Mandarin and CSZS references are in Simplified characters, and some open models write Simplified
characters. Before scoring, both the reference and the output go through to_traditional(): ICU's Hans-Hant transform,
then every 臺 becomes 台 (the scorer folds 台 and 臺 together in any case). Text without a character in
U+4E00-U+9FFF is returned unchanged.

ICU comes with the operating system: libicucore on macOS, libicuuc / libicui18n on Linux (package libicu). Different
ICU versions can map a rare character differently; the paper's numbers were computed with the ICU of macOS 26.
"""
import ctypes
import ctypes.util
import re


def _load():
    """Return (utrans_openU, utrans_transUChars), or raise RuntimeError when ICU is not found."""
    candidates = []
    mac = ctypes.util.find_library('icucore')
    if mac:
        candidates.append(mac)
    linux = ctypes.util.find_library('icui18n')
    if linux:
        candidates.append(linux)
    for name in candidates:
        try:
            lib = ctypes.CDLL(name)
        except OSError:
            continue
        version = re.search(r'\.so\.(\d+)', name)
        for suffix in ([f'_{version.group(1)}'] if version else []) + ['']:
            if hasattr(lib, 'utrans_openU' + suffix):
                open_u = getattr(lib, 'utrans_openU' + suffix)
                open_u.restype = ctypes.c_void_p
                trans = getattr(lib, 'utrans_transUChars' + suffix)
                trans.restype = None
                return open_u, trans
    raise RuntimeError('ICU not found: install libicu (Linux) or run on macOS')


_open_u, _trans = _load()
_U_BUFFER_OVERFLOW_ERROR = 15


def _utf16(s):
    b = s.encode('utf-16-le', 'surrogatepass')
    return b, len(b) // 2


def _make_transliterator(ident):
    err = ctypes.c_int(0)
    idb, idn = _utf16(ident)
    t = _open_u(ctypes.create_string_buffer(idb, len(idb)), idn, 0, None, 0, None, ctypes.byref(err))
    if err.value > 0 or not t:
        raise RuntimeError(f'ICU could not open {ident}: error {err.value}')
    return t


_HANS_HANT = _make_transliterator('Hans-Hant')


def _transform(s):
    b, n = _utf16(s)
    cap = max(16, n * 8 + 16)
    while True:
        buf = (ctypes.c_uint16 * cap)()
        ctypes.memmove(buf, b, len(b))
        length, limit, err = ctypes.c_int32(n), ctypes.c_int32(n), ctypes.c_int(0)
        _trans(ctypes.c_void_p(_HANS_HANT), buf, ctypes.byref(length), ctypes.c_int32(cap),
               ctypes.c_int32(0), ctypes.byref(limit), ctypes.byref(err))
        if err.value == _U_BUFFER_OVERFLOW_ERROR:
            cap *= 4
            continue
        if err.value > 0:
            raise RuntimeError(f'ICU Hans-Hant: error {err.value}')
        return bytes(buf)[:length.value * 2].decode('utf-16-le', 'surrogatepass')


def to_traditional(s):
    """Simplified characters in s as Traditional (ICU Hans-Hant), with 臺 written 台."""
    if not any(0x4E00 <= ord(c) <= 0x9FFF for c in s):
        return s
    return _transform(s).replace('臺', '台')
