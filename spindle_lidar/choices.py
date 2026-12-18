# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
The choices of the encoder, and an option to fix them per lidar instead of per sweep.

Where the encoder can code a stream in several ways, it tries them per sweep, keeps the smallest, and the payload says
which (a flag or a byte). Every such place is a site with a name, and this module can fix the option of every site:
- Search (the default, FIXED is None): every option is tried. record() writes the sizes of the options and the option
  taken into LOG, so a script can pick the best option per lidar from many sweeps.
- Fixed (FIXED a dict {site: option}): only the option of the table is coded. Where it is not possible for a sweep
  (a rule of the format forbids it, for example a table of times with too many distinct times), the site takes the
  option its rule allows. A site that is not in the table takes its first option (the default).
The decoder is the same in both: it reads the option from the payload.

The sites: the four flags of the core (elevation, azimuth, and the range with or without the gap mask and the best-of
predictor, coding.py), the order exceptions (laser_blocks.py), the order from the lossless times (codec.py), and per
extra channel the predictor and coder of every integer stream, the number of rANS tables, the table of distinct times
and the trajectory of the pose (channels.py). The intensity RDO and the number of intensity levels are no such sites:
they are set per sweep to keep the rank correlation of the intensity.
"""

import contextlib
import threading
from typing import Dict, Optional, Tuple

FIXED: Optional[Dict[str, str]] = None      # None: search. Else the option of every site.
LOG: Dict[str, dict] = {}                   # Site -> {'sizes': {option: bytes} or None, 'took': option}.
UNSEEN: Dict[str, int] = {}                 # Fixed: the sites that were not in the table, and how often.
_local = threading.local()                  # The scope of every thread (the encoder runs parts of a sweep on threads).
_lock = threading.Lock()


def _scope() -> list:
    """ The scope of this thread: the parts being coded, outermost first. """
    if not hasattr(_local, 'scope'):
        _local.scope = []
    return _local.scope


def current() -> Tuple[str, ...]:
    """ The scope of this thread, to hand to the threads that do a part of its work (see inherit()). """
    return tuple(_scope())


@contextlib.contextmanager
def inherit(saved: Tuple[str, ...]):
    """
    Code within the scope of another thread: a thread doing a part of the work of the thread that started it.
    :param saved: The scope of that thread (current()).
    """
    stack = _scope()
    before = list(stack)
    stack[:] = list(saved)
    try:
        yield
    finally:
        stack[:] = before


@contextlib.contextmanager
def scope(name: Optional[str]):
    """
    The part of the payload being coded (a lidar of the file, an extra channel), the prefix of the sites inside.
    :param name: The name, or None (no prefix).
    """
    if name is None:
        yield
        return
    stack = _scope()
    stack.append(str(name))
    try:
        yield
    finally:
        stack.pop()


def site(name: str) -> str:
    """
    The full name of a site.
    :param name: The name of a site.
    :return: Its full name, with the parts being coded.
    """
    return '/'.join(_scope() + [name])


def fixed(name: str, default: str) -> Optional[str]:
    """
    The fixed option of a site.
    :param name: The name of a site.
    :param default: Its first option, taken where the table has none.
    :return: None while searching, else the fixed option of the site.
    """
    if FIXED is None:
        return None
    key = site(name)
    if key not in FIXED:
        with _lock:
            UNSEEN[key] = UNSEEN.get(key, 0) + 1
        return default
    return FIXED[key]


def record(name: str, took: str, sizes: Optional[Dict[str, int]] = None) -> None:
    """
    Note the option a site took in this sweep.
    :param name: The name of the site.
    :param took: The option taken.
    :param sizes: The bytes of every option tried (None: the site is picked by the most frequent option).
    """
    key = site(name)
    with _lock:
        LOG[key] = {'sizes': None if sizes is None else {str(k): float(v) for k, v in sizes.items()},
                    'took': str(took)}

