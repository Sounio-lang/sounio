# Build of the N-26 priority note

- Toolchain: Tectonic 0.17.0 (XeTeX-based, fetches the Latin Modern fonts on first run); packages: geometry, lmodern, amsmath, booktabs, enumitem, hyperref, xurl, microtype.
- Build, from the worktree root:

      cd notes/n26 && tectonic -X compile n26-note.tex

- Result: 5 pages, no overfull-box or undefined-reference warnings at the last build.
- Source commit of the Lean files: afe73dd88a3692c41cdb9759341974ac016e8664 (worktree clean apart from untracked `.enola/` and `notes/n26/`). Nothing was committed, no PR or issue was opened.
- Lean was not run locally. Axiom facts come from the CI log of run 49134533432, job "Lean Proofs" (id 151145664853).

| file | sha256 |
|---|---|
| n26-note.tex | a012411c9e7f8b13be3f24ee37fcf9829435e144390de460c20eb3e29d3a42cb |
| n26-note.pdf | 1cd9c86c11e102aa82b198e26a891e905a39ed5fc24030339c70724221d070fe |

Open items for the founder: confirm the wording of clause (1) (the theorem is a conjunction, see the note's Section 1); confirm the AI-use declaration.

DONE ./notes/n26/n26-note.pdf

## Revision 2 (2026-12-13, founder decision)
- Clause (1) now states the theorem's conjunction (no shared registered source AND every cross pair covered by an authorised in-scope assertion); AI-use declaration confirmed by the founder.
- Built with latexmk/pdflatex (TeX Live), 5 pages, no undefined references.

| file | sha256 |
|---|---|
| n26-note.tex | b33dfbf4a213b472d6b0fcff1e80aa39f754fbc1b35bcafda789664cf6783988 |
| n26-note.pdf | 610da38423560c1ab4c180307be91529cfd41a820cbe9e740ead44ee2941b658 |

## Revision 3 (2026-12-13, after the two-agent check)
- Fixed: checker wording in clause (2), abstract and condition (d) (replay is under the listed assertions, CE:158); GTC messages (lib.py:4706-4733 at v1.5.1); search-protocol languages per round and per-agent verdicts; t3c_none_iff provenance; group-model prose (fold, not close); arXiv/OSDI DOIs.
- Built with latexmk/pdflatex, 5 pages, no undefined references, no overfull boxes.

| file | sha256 |
|---|---|
| n26-note.tex | a5ef80c1dfd99e039a78cf89013f6cb2340edf42eabded8ce0278512f9587bf8 |
| n26-note.pdf | 811b05862adfa78ccfce7d4ddc986b7a56568423bdb730b9e3db0fb55abf2861 |

## Revision 4 (2026-12-13, authorship)
- Founder's choice: Dionisio Chiuratto Agourakis added as co-author (Sounio Language Project); first author's affiliation as in N-01 v3; author-contributions section added.
- 6 pages, no undefined references, no overfull boxes.

| file | sha256 |
|---|---|
| n26-note.tex | 56386f19de6c706a675e0e9499c8a9e5a2fb8706f57334cb17c645d71c27a7e9 |
| n26-note.pdf | ee46ff1cdbd3789ecaa3cd3212c5efc5988a983c212e832236b6537d8695fb71 (md5 8d052d138489f9113bdcd8461e76d066) |
