"""Optional C++11 native extension build hook for `pip install -e .` / `pip install .`.

Compiles `luwu/_luwu_native.cpp` into `luwu._luwu_native` when a C++11 compiler is
available. If no compiler is present, installation still succeeds and `luwu` uses
its pure-Python elementary-axiom sandbox fallback until `scripts/build_native.py` is run.
"""

from __future__ import annotations

import os
import platform
import sysconfig
import warnings

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


def _is_multi_arch_macos() -> bool:
    if platform.system() != "Darwin":
        return False
    flags = f"{os.environ.get('ARCHFLAGS', '')} {sysconfig.get_config_var('CFLAGS') or ''}"
    return flags.count("-arch ") >= 2


class OptionalBuildExt(build_ext):
    def run(self):
        self._skipped_exts = set()
        try:
            super().run()
        except Exception as exc:
            warnings.warn(
                f"Optional C++11 extension build skipped ({exc}). "
                "LuWu will install with its pure-Python elementary-axiom sandbox fallback; "
                "run `python scripts/build_native.py` with g++ or clang++ to enable native speed.",
                RuntimeWarning,
            )

    def build_extension(self, ext):
        if getattr(self.compiler, "compiler_type", "") == "msvc":
            warnings.warn(
                f"Skipping optional C++11 extension '{ext.name}': MSVC is not supported "
                "(luwu._luwu_native requires GCC or Clang, e.g., Linux, macOS, WSL, or MinGW-w64). "
                "LuWu will install with its pure-Python elementary-axiom sandbox fallback; "
                "run `python scripts/build_native.py` with g++ or clang++ to enable native speed.",
                RuntimeWarning,
            )
            self._skipped_exts.add(ext.name)
            return
        try:
            super().build_extension(ext)
        except Exception as exc:
            if "-march=native" in ext.extra_compile_args:
                ext.extra_compile_args = [a for a in ext.extra_compile_args if a != "-march=native"]
                try:
                    super().build_extension(ext)
                    return
                except Exception as exc2:
                    exc = exc2
            warnings.warn(
                f"Could not compile optional C++11 extension '{ext.name}' ({exc}). "
                "LuWu will install with its pure-Python fallback; run "
                "`python scripts/build_native.py` once g++ or clang++ is installed.",
                RuntimeWarning,
            )
            self._skipped_exts.add(ext.name)

    def copy_extensions_to_source(self):
        skipped = getattr(self, "_skipped_exts", set())
        orig_exts = self.extensions
        self.extensions = [
            ext
            for ext in orig_exts
            if ext.name not in skipped and os.path.isfile(self.get_ext_fullpath(ext.name))
        ]
        try:
            if self.extensions:
                super().copy_extensions_to_source()
        finally:
            self.extensions = orig_exts

    def get_outputs(self):
        skipped = getattr(self, "_skipped_exts", set())
        skipped_paths = {os.path.abspath(self.get_ext_fullpath(name)) for name in skipped}
        return [
            p
            for p in super().get_outputs()
            if os.path.abspath(p) not in skipped_paths and os.path.isfile(p)
        ]

    def get_output_mapping(self):
        skipped = getattr(self, "_skipped_exts", set())
        skipped_paths = {os.path.abspath(self.get_ext_fullpath(name)) for name in skipped}
        mapping = super().get_output_mapping() if hasattr(super(), "get_output_mapping") else {}
        return {
            dest: src
            for dest, src in mapping.items()
            if os.path.abspath(src) not in skipped_paths and os.path.isfile(src)
        }


compile_args = ["-O3", "-std=c++11", "-fwrapv", "-Wno-unused-function"]
if os.environ.get("LUWU_PORTABLE", "0") != "1" and not _is_multi_arch_macos():
    compile_args.append("-march=native")

define_macros = []
if os.environ.get("LUWU_UNTHROTTLED", "0") == "1":
    define_macros.append(("LUWU_UNTHROTTLED", "1"))

ext_modules = []
if os.environ.get("LUWU_NO_NATIVE", "0") != "1":
    ext_modules.append(
        Extension(
            "luwu._luwu_native",
            sources=["luwu/_luwu_native.cpp"],
            language="c++",
            define_macros=define_macros,
            extra_compile_args=compile_args,
        )
    )

setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": OptionalBuildExt},
)
