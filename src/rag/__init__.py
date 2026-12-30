# Chroma needs sqlite3 3.35 or newer. Some hosts ship an older one, so use the bundled build there.
import sqlite3 as _sqlite3
import sys as _sys

if _sqlite3.sqlite_version_info < (3, 35, 0):
    try:
        _sys.modules["sqlite3"] = __import__("pysqlite3")
    except ImportError:
        pass  # Chroma then reports the version problem itself
