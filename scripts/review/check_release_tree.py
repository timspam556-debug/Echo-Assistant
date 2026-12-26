"""Check release paths, not file contents. Exit 0: clean, 1: blocked, 2: error."""
import argparse
import io
import re
import stat
import subprocess
import sys
import unicodedata
import zipfile

BLOCK = set(""".git .ssh .aws .gnupg edited_masks masks review.json labels
annotations patients dicom dicomdir sessions logs runs outputs checkpoints
artifacts .env keys secrets credentials ground_truth dicoms medical_data
review_log.json dataset_index.json""".split())
SAFE = set("""py pyi c cpp h hpp md rst txt toml yaml yml json ini cfg
xml html css js ts sh ps1 cmd bat gitignore gitattributes editorconfig
license""".split())
DEMO_FILES = {"docs/demo/synthetic-workflow.png", "docs/demo/synthetic-gui-workflow.png"}  # reviewed generated geometry only
PLAIN = {"readme", ".env.example", "license", "copying", "notice", "dockerfile", "makefile"}

def reason(path, isdir, *, archive=False):
    for p in path.split("/"):
        if (p in {"", ".", ".."} or p.endswith((" ", ".")) or
                any(c in '\\:<>"|?*' or unicodedata.category(c)[0] == "C" for c in p)
                or re.fullmatch(r"(con|conin\$|conout\$|prn|aux|nul|com[1-9]|lpt[1-9])(\..*)?", p)
                or re.match(r"[^/]{1,6}~[0-9]", p)):
            return "unsafe path"
        if (p in BLOCK or p.startswith(("runs_", "logs_", "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519"))
                or p.startswith(".env") and p != ".env.example"
                or not p.endswith(".py") and re.search(r"(^|[._-])(patients?|annotations?)([._-]|$)", p)
                or re.search(r"(^|[._-])(credentials?|secrets?|tokens?|(?:private|api)[._-]?key)([._-]|$)", p)):
            return "restricted name"
    name = path.rsplit("/", 1)[-1]
    demo_allowed = path in DEMO_FILES or (archive and path.startswith("echo-assistant/")
                                        and path[len("echo-assistant/"):] in DEMO_FILES)
    if not isdir and not demo_allowed and name not in PLAIN and (
            "." not in name or name.rsplit(".", 1)[1] not in SAFE):
        return "non-source file"
    return ""

def gitrows(repo):
    raw = subprocess.check_output(["git", "-C", repo, "ls-files", "-z",
                                   "--stage", "--full-name", "--", ":/"])
    for row in raw.split(b"\0")[:-1]:
        meta, name = row.split(b"\t", 1)
        mode, _, stage = meta.split()
        yield name.decode("utf8"), False, mode not in {b"100644", b"100755"} or stage != b"0"

def ziprows(src):
    with zipfile.ZipFile(src) as z:
        for i in z.infolist():  # central directory only; never open a member
            d = i.is_dir()
            typ = stat.S_IFMT(i.external_attr >> 16)
            bad = typ not in {0, stat.S_IFDIR if d else stat.S_IFREG}
            yield i.orig_filename, d, bad or bool(i.flag_bits & 1 or i.external_attr & 0x400)

def scan(rows, log=print, *, archive=False):
    files, dirs, seen = set(), set(), set()
    count = errors = 0
    for raw, d, special in rows:
        count += 1
        p = unicodedata.normalize("NFKC", raw).casefold()
        if d and p.endswith("/"):
            p = p[:-1]
        if len(p) > 4096 or p.count("/") > 128:
            errors += 1
            log("path too long or deep")
            continue
        parents = {p[:m.start()] for m in re.finditer("/", p)}
        err = reason(p, d, archive=archive)
        if special or p in seen or parents & files or not d and p in dirs:
            err = "special entry or path collision"
        if err:
            log(f"{err}: {ascii(raw)}")
            errors += 1
        seen.add(p)
        dirs.update(parents)
        (dirs if d else files).add(p)
    if not files:
        raise ValueError("no release files")
    log(f"{count} entries, {errors} blocked")
    return int(bool(errors))

def selftest():
    bad = [".git/config", "review.json", "edited_masks/a.png", "logs/a.txt",
           "a.pt", "v.mp4", "a.dcm", "nested.zip", ".env.local", "a.pem",
           "patient_notes.json", "docs/demo/unreviewed.png", "../a.py", "/a.md", "C:/a.md", "a\\b.md", "a.md:alt", "nul.txt"]
    for name in bad + ["README.md", ".env.example", "src/main.py", "annotation_prediction.py", "docs/demo/synthetic-workflow.png", "docs/demo/synthetic-gui-workflow.png"]:
        if bool(reason(name.casefold(), False)) != (name in bad):
            raise ValueError(f"self-test: {name}")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("a.py", "")
        z.writestr("A.py", "")
    quiet = lambda _: None
    if scan(ziprows(buf), quiet) != 1 or scan([("a.md", False, False)], quiet) != 0:
        raise ValueError("scan self-test")
    if scan([("ok.py", False, True)], quiet) != 1:
        raise ValueError("special entry self-test")
    for prefix, expect in [("Echo-Assistant/", 0), ("another/", 1), ("Echo-Assistant/patients/", 1)]:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr(prefix + "docs/demo/synthetic-workflow.png", "")
            z.writestr(prefix + "docs/demo/synthetic-gui-workflow.png", "")
        if scan(ziprows(buf), quiet, archive=True) != expect:
            raise ValueError(f"archive demo paths self-test: {prefix}")
    if scan([("Echo-Assistant/docs/demo/synthetic-workflow.png", False, False)], quiet) != 1:
        raise ValueError("prefixed demo must not be allowed in Git index")
    print(f"self-test OK: {len(bad) + 13} cases")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--repo", metavar="DIR", default=".")
    g.add_argument("--zip", metavar="FILE")
    g.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        selftest()
        return 0
    return scan(ziprows(a.zip), archive=True) if a.zip is not None else scan(gitrows(a.repo))

if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.CalledProcessError, zipfile.BadZipFile) as e:
        print(f"check failed: {e}", file=sys.stderr)
        sys.exit(2)
