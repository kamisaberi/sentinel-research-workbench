#!/usr/bin/env python3
"""
Updates all 7 official manuscript templates in `stage8_build_official_full_papers.py`:
  - Removes `Science Park 402, 1098 XH Amsterdam, The Netherlands`
  - Sets author affiliation to `Mehr Astan University`
  - Lists `kamran.saberifard@stu.mehrastan.ac.ir` alongside `kamran.saberifard@aryorithm.com` and `kamisaberi@gmail.com`
"""
from pathlib import Path

TARGET = Path("/home/kami/sentinel-research-workbench/same_machine_public_benchmark/runners/stage8_build_official_full_papers.py")


def main():
    txt = TARGET.read_text(encoding="utf-8")

    replacements = [
        # Bibliography note cleanup
        (
            "note    = {Aryorithm Technologies B.V., Amsterdam},",
            "note    = {SSRN Preprint},",
        ),
        # 1. Elsevier
        (
            r"\ead{{kamran.saberifard@aryorithm.com}}",
            r"\ead{{kamran.saberifard@stu.mehrastan.ac.ir}}",
        ),
        (
            r"\cortext[cor1]{{Corresponding author. Alternative email: kamisaberi@gmail.com}}",
            r"\cortext[cor1]{{Corresponding author. Alternative emails: kamran.saberifard@aryorithm.com; kamisaberi@gmail.com}}",
        ),
        (
            r"\address[1]{{Aryorithm Technologies B.V., Science Park 402, 1098 XH Amsterdam, The Netherlands}}",
            r"\address[1]{{Mehr Astan University}}",
        ),
        # 2. MDPI
        (
            r"\address{{$^{{1}}$\quad Aryorithm Technologies B.V., Science Park 402, 1098 XH Amsterdam, The Netherlands}}",
            r"\address{{$^{{1}}$\quad Mehr Astan University}}",
        ),
        (
            r"\corres{{Correspondence: kamran.saberifard@aryorithm.com; kamisaberi@gmail.com}}",
            r"\corres{{Correspondence: kamran.saberifard@stu.mehrastan.ac.ir; kamran.saberifard@aryorithm.com; kamisaberi@gmail.com}}",
        ),
        (
            r"\funding{{This research received no external public funding and was conducted at Aryorithm Technologies B.V.}}",
            r"\funding{{This research received no external funding.}}",
        ),
        # 3. IEEE
        (
            r"\thanks{{K.~Saberifard is with Aryorithm Technologies B.V., Science Park 402, 1098 XH Amsterdam, The Netherlands (e-mail: kamran.saberifard@aryorithm.com; kamisaberi@gmail.com).}}",
            r"\thanks{{K.~Saberifard is with Mehr Astan University (e-mail: kamran.saberifard@stu.mehrastan.ac.ir; kamran.saberifard@aryorithm.com; kamisaberi@gmail.com).}}",
        ),
        (
            r"is the Founder and Chief Systems Architect of Aryorithm Technologies B.V., Amsterdam, The Netherlands, and an M.Sc.\ Cybersecurity candidate.",
            r"is an M.Sc.\ Cybersecurity candidate at Mehr Astan University and Chief Systems Architect of the Blackbox Sentinel research ecosystem.",
        ),
        # 4. ACM
        (
            r"\email{{kamran.saberifard@aryorithm.com}}",
            r"\email{{kamran.saberifard@stu.mehrastan.ac.ir}}" + "\n" + r"\authornote{{Alternative emails: kamran.saberifard@aryorithm.com; kamisaberi@gmail.com}}",
        ),
        (
            "  \\institution{{Aryorithm Technologies B.V.}}\n  \\streetaddress{{Science Park 402}}\n  \\city{{Amsterdam}}\n  \\country{{The Netherlands}}",
            "  \\institution{{Mehr Astan University}}\n  \\city{{Astaneh-ye Ashrafiyeh}}\n  \\country{{Iran}}",
        ),
        # 5. USENIX
        (
            r"\author{{{{\rm Kamran Saberifard}}\\ Aryorithm Technologies B.V., Amsterdam \\ \texttt{{kamran.saberifard@aryorithm.com}}}}",
            r"\author{{{{\rm Kamran Saberifard}}\\ Mehr Astan University \\ \texttt{{kamran.saberifard@stu.mehrastan.ac.ir}} \\ \small \texttt{{kamran.saberifard@aryorithm.com}} \;|\; \texttt{{kamisaberi@gmail.com}}}}",
        ),
        # 6. Springer LNCS
        (
            r"\institute{{Aryorithm Technologies B.V., Science Park 402, 1098 XH Amsterdam, The Netherlands \\ \email{{kamran.saberifard@aryorithm.com}}}}",
            r"\institute{{Mehr Astan University \\ \email{{kamran.saberifard@stu.mehrastan.ac.ir}} \\ \email{{kamran.saberifard@aryorithm.com}} \\ \email{{kamisaberi@gmail.com}}}}",
        ),
        # 7. Industrial Dossier
        (
            r"\author{{\textbf{{Kamran Saberifard}} --- Chief Systems Architect, Aryorithm Technologies B.V. \\ \small Science Park 402, 1098 XH Amsterdam, The Netherlands \quad|\quad \texttt{{kamran.saberifard@aryorithm.com}}}}",
            r"\author{{\textbf{{Kamran Saberifard}} --- Mehr Astan University \\ \small \texttt{{kamran.saberifard@stu.mehrastan.ac.ir}} \quad|\quad \texttt{{kamran.saberifard@aryorithm.com}} \quad|\quad \texttt{{kamisaberi@gmail.com}}}}",
        ),
    ]

    missing = []
    for old, new in replacements:
        if old not in txt:
            missing.append(old[:80])
        else:
            txt = txt.replace(old, new, 1)

    if missing:
        raise RuntimeError(f"Some expected blocks did not match:\n" + "\n".join(missing))

    TARGET.write_text(txt, encoding="utf-8")
    print(f"  [PASS] Updated all {len(replacements)} affiliation/email blocks in {TARGET.name}")


if __name__ == "__main__":
    main()