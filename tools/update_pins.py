"""Updates the pinned versions of requirements.txt and requirements-build.txt
to the newest ones that pip resolves together, and the version of
whisper_faster.py when something changed.

Run it in a clean virtual environment (the monthly workflow does it):
    python tools/update_pins.py
It prints "changed=true|false" and "version=X.Y.Z" for $GITHUB_OUTPUT.

The macOS lines (onnxruntime and numpy for macOS 11) are kept as they are.
CTranslate2 stays in its major version: the GPU zip has the CUDA 12 / cuDNN 9
libraries that CTranslate2 4.x needs.
"""

import importlib.metadata as md
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ["requirements.txt", "requirements-build.txt"]
PIN = re.compile(r"^([A-Za-z0-9_.\-]+)==([^\s;]+)(\s*;.*)?$")
SAME_MAJOR = {"ctranslate2"}


def darwin_only(marker):
    return bool(marker) and re.sub(r"[\s']", "", marker).replace('"', "") .endswith("sys_platform==darwin")


def pinned():
    """The packages pinned with ==, but the macOS only lines."""
    names = []
    for f in FILES:
        for line in open(os.path.join(ROOT, f), encoding="utf-8"):
            m = PIN.match(line.strip())
            if m and not darwin_only(m.group(3)) and m.group(1) not in names:
                names.append(m.group(1))
    return names


def specs(names):
    """What pip upgrades: the names, the SAME_MAJOR ones below the next major."""
    out = []
    for n in names:
        if n.lower() in SAME_MAJOR:
            for f in FILES:
                for line in open(os.path.join(ROOT, f), encoding="utf-8"):
                    m = PIN.match(line.strip())
                    if m and m.group(1) == n:
                        n = "%s<%d" % (n, int(m.group(2).split(".")[0]) + 1)
                        break
                else:
                    continue
                break
        out.append(n)
    return out


def main():
    names = pinned()
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "--upgrade"] + specs(names))
    new = {n.lower().replace("_", "-"): md.version(n) for n in names}

    changed = []
    for f in FILES:
        path = os.path.join(ROOT, f)
        with open(path, encoding="utf-8", newline="") as h:
            lines = h.read().splitlines(True)
        out = []
        for line in lines:
            m = PIN.match(line.strip())
            key = m.group(1).lower().replace("_", "-") if m else None
            marker = m.group(3) if m else None
            if m and key in new and not darwin_only(marker):
                if new[key] != m.group(2):
                    changed.append("%s %s -> %s" % (m.group(1), m.group(2), new[key]))
                    eol = line[len(line.rstrip("\r\n")):]
                    line = "%s==%s%s%s" % (m.group(1), new[key], marker or "", eol)
            out.append(line)
        with open(path, "w", encoding="utf-8", newline="") as h:
            h.write("".join(out))

    # version: minor +1 when the pins changed
    src = os.path.join(ROOT, "whisper_faster.py")
    text = open(src, encoding="utf-8", newline="").read()
    ver = re.search(r'__version__ = "(\d+)\.(\d+)\.(\d+)"', text)
    version = "%s.%s.%s" % ver.groups()
    if changed:
        version = "%s.%d.0" % (ver.group(1), int(ver.group(2)) + 1)
        text = text.replace(ver.group(0), '__version__ = "%s"' % version)
        with open(src, "w", encoding="utf-8", newline="") as h:
            h.write(text)

    for c in changed:
        print(c, file=sys.stderr)
    print("changed=%s" % ("true" if changed else "false"))
    print("version=%s" % version)
    print("summary=%s" % "; ".join(changed))


if __name__ == "__main__":
    main()
