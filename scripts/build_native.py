"""Cross-platform zero-dependency builder for the LuWu native C++11 extension (`luwu._luwu_native`).

Usage:
  python scripts/build_native.py                    # Build default Unseen-131 luwu/_luwu_native.{so,pyd}
  python scripts/build_native.py --unthrottled      # Build unthrottled Tarjan-SCC variant (Fig. 4 / Table S6)
  python scripts/build_native.py --no-march-native  # Portable binary (no -march=native)
  python scripts/build_native.py --cxx clang++      # Use explicit C++ compiler
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import sysconfig


ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = ROOT / "luwu"
SRC_NAME = "_luwu_native.cpp"
MOD_NAME = "_luwu_native"


def _find_compiler(preferred: str | None) -> str:
    """Return a GCC/Clang C++11 compiler executable (g++ or clang++)."""
    def _reject_if_msvc(exe: str) -> str:
        if Path(exe).stem.lower() in ("cl", "clang-cl"):
            raise RuntimeError(
                f"MSVC-compatible driver ({exe}) is not supported for `luwu._luwu_native.cpp`, which uses "
                "GCC/Clang C++11 extensions. Please build with `g++` or `clang++` "
                "(e.g., on Linux, macOS, WSL, or MinGW-w64), or use the pure-Python fallback."
            )
        return exe

    if preferred:
        return _reject_if_msvc(shutil.which(preferred) or preferred)

    env_cxx = os.environ.get("CXX")
    if env_cxx:
        return _reject_if_msvc(shutil.which(env_cxx) or env_cxx)

    for cand in ("g++", "clang++"):
        exe = shutil.which(cand)
        if exe:
            return exe

    hint = (
        " Install MinGW-w64 (`g++`), use WSL on Windows, or use the built-in pure-Python fallback."
        if os.name == "nt"
        else " Install GCC (`g++`) or Clang (`clang++`), or pass `--cxx`."
    )
    raise RuntimeError("No GCC/Clang C++11 compiler found on PATH (tried g++, clang++)." + hint)


def _is_multi_arch_macos() -> bool:
    if platform.system() != "Darwin":
        return False
    flags = f"{os.environ.get('ARCHFLAGS', '')} {sysconfig.get_config_var('CFLAGS') or ''}"
    return flags.count("-arch ") >= 2


def build_native(compiler: str, march_native: bool, unthrottled: bool = False) -> Path:
    src = PKG_DIR / SRC_NAME
    if not src.exists():
        raise FileNotFoundError(f"Missing C++ source: {src}")

    py_inc = sysconfig.get_path("include")
    if not py_inc:
        raise RuntimeError("Could not locate Python C-API include directory via sysconfig.")

    is_win = os.name == "nt"
    is_mac = platform.system() == "Darwin"
    if march_native and _is_multi_arch_macos():
        march_native = False
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or (".pyd" if is_win else ".so")
    out_path = PKG_DIR / f"{MOD_NAME}{ext_suffix}"

    def _make_cmd(use_march: bool, win_static_pthread: bool = True) -> list[str]:
        c = [
            compiler,
            "-O3",
            "-std=c++11",
            "-fwrapv",
            "-shared",
            "-Wall",
            "-Wno-unused-function",
            f"-I{py_inc}",
        ]
        if unthrottled:
            c.append("-DLUWU_UNTHROTTLED")
        if is_win:
            if sys.maxsize > 2**32:
                c.append("-DMS_WIN64")
            c.append("-D__USE_MINGW_ANSI_STDIO=1")
        if use_march:
            c.append("-march=native")
        if not is_win:
            c.append("-fPIC")
        if is_mac:
            c.extend(["-undefined", "dynamic_lookup"])
        c.extend([str(src), "-o", str(out_path)])
        if is_win:
            ver = f"{sys.version_info.major}{sys.version_info.minor}"
            py_dll = Path(sys.base_prefix) / f"python{ver}.dll"
            if py_dll.is_file():
                c.append(str(py_dll))
            else:
                py_libs = Path(sys.base_prefix) / "libs"
                c.extend([f"-L{py_libs}", f"-lpython{ver}"])
            if win_static_pthread:
                c.extend(["-static-libgcc", "-static-libstdc++", "-Wl,-Bstatic", "-lwinpthread", "-Wl,-Bdynamic"])
            else:
                c.extend(["-static-libgcc", "-static-libstdc++"])
        return c

    variant = "unthrottled Tarjan-SCC (LUWU_UNTHROTTLED)" if unthrottled else "default"
    cmd = _make_cmd(march_native, win_static_pthread=True)
    print(f"[build_native] Compiling {src.relative_to(ROOT)} -> {out_path.relative_to(ROOT)} [{variant}]")
    print("  $", " ".join(cmd))
    try:
        subprocess.run(cmd, check=True, cwd=str(ROOT))
    except subprocess.CalledProcessError:
        retried = False
        if march_native:
            print("  [build_native] Retrying without -march=native for compiler/arch compatibility...")
            cmd = _make_cmd(False, win_static_pthread=True)
            print("  $", " ".join(cmd))
            try:
                subprocess.run(cmd, check=True, cwd=str(ROOT))
                retried = True
            except subprocess.CalledProcessError:
                if not is_win:
                    raise
        if not retried and is_win:
            print("  [build_native] Retrying without -lwinpthread (Win32-thread / LLVM-MinGW fallback)...")
            cmd = _make_cmd(False, win_static_pthread=False)
            print("  $", " ".join(cmd))
            subprocess.run(cmd, check=True, cwd=str(ROOT))
        elif not retried:
            raise

    # Remove any conflicting stale extension binaries only after the new build succeeds
    for old in PKG_DIR.glob(f"{MOD_NAME}.*"):
        if old.suffix in (".pyd", ".so") and old != out_path:
            old.unlink()
    size_kb = out_path.stat().st_size / 1024.0
    print(f"  OK ({size_kb:.1f} KB)")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the LuWu native C++11 extension.")
    parser.add_argument("--cxx", default=None, help="Explicit GCC/Clang C++ compiler path (g++, clang++).")
    parser.add_argument(
        "--no-march-native",
        action="store_true",
        help="Omit -march=native for cross-CPU portability.",
    )
    parser.add_argument(
        "--unthrottled",
        action="store_true",
        help="Compile with -DLUWU_UNTHROTTLED (unthrottled Tarjan-SCC build used for Fig. 4 / Table S6).",
    )
    args = parser.parse_args()
    compiler = _find_compiler(args.cxx)
    build_native(compiler, march_native=not args.no_march_native, unthrottled=args.unthrottled)


if __name__ == "__main__":
    main()
