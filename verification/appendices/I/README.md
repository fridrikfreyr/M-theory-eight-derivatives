# I The action and code on GitHub

Anchors: `app:data` (Appendix I), `tab:W5-files` (Table 16). The numbers in parentheses are those of the present build of the paper and may change with pagination. The TeX labels are stable.

**What this appendix states.** The [action directory](../../../action/) contains one plain-text file per sum of monomials of Appendix G (`tab:W5-files`), a file `weights.txt`, and the file `shifted_bilinears.txt` of Appendix H. A line is an exact rational coefficient, an integer or `p//q`, followed by the factors `R:abcd`, `G:abcd`, `D:abcde`, `C:abc` and `E:abcdefghijk`. The weights are $`\tfrac14`$ for $`E`$, $`4`$ and $`-1`$ for the two Chern–Simons monomials, and 1 otherwise. A translator converts the files to the conventions of the derivation code: the numerical symbol $`\varepsilon^{01\cdots10}=+1`$ in place of the tensor $`\epsilon`$, and the normalization $`\langle t_8t_8R^4\rangle=-192\,stu\,M_\text{tree}`$ of amplitudes.

## Commands (Python, standard library; from `verification/`)

```sh
python3 ../tools/convention.py identify ../action        # the 17 files of tab:W5-files and weights.txt, conventions of the paper
python3 ../tools/convention.py check ../action           # translation and its inverse return the files; PASS
python3 setup_action.py                                  # input/action/: the conventions of the derivation, read by every program
python3 setup_action.py --selftest                       # the translator refuses a second conversion, the wrong direction, ...: 9 of 9 passed
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B examples/example_io.py   # every operator file read through the shared reader
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/flux/shifted_table.py   # the table of Appendix H read as published
```

All of these take under a second. They belong to the shared setup and to the Section 4.1 package. Their expected output and their guards are described in [`../../README.md`](../../README.md), in the translator section of the public [`README.md`](../../../README.md), and in the [Section 4.1 guide](../../04-holography/4.1-freund-rubin/README.md). The numbers of monomials of each file are printed by the loop in the [Appendix G guide](../G/README.md).

| statement of Appendix I | check | class | limit |
|---|---|---|---|
| the file set of `tab:W5-files`; the weights | `convention.py identify ../action`; the setup refuses an incomplete set or one with unexpected weights | comparison | it identifies a convention, not the coefficients |
| the line format (coefficients `p//q`, factors and index letters) | the shared reader `scripts/fourd/evaluate.py` (`example_io.py`) parses all 17 operator files; `shifted_table.py` checks every factor and index letter of the table and refuses a malformed line | comparison | format only |
| the translator and the conventions of the derivation | `convention.py check`, `setup_action.py --selftest` | setup | a round trip passes for any coefficients |
| $`\epsilon`$ only in the parity-odd files | the setup checks that the seven parity-odd files contain $`\epsilon`$ in every monomial and the others in none | comparison | — |
| the repository includes both the action and the code used to derive it | `../code/eight/` stores the operators that are inputs of later steps, which up to terms with coefficient zero are files of the action; see the [Appendix G guide](../G/README.md) | comparison | no command of this directory compares them |
| $`\langle t_8t_8R^4\rangle=-192\,stu\,M_\text{tree}`$ in the conventions of the derivation | `../code/eight/test_eight.jl`, claim E1 (the 36 monomials of $`t_8t_8R^4`$ at two points; Julia, the whole test 18 min, 2.4 GB); `../code/contact/test_contact.jl`, claims C6 and C6b (the brackets of Peeters, Plefka and Stern give the same $`-192`$ with the weights 16 and $`\tfrac83`$; 40 s, 2.2 GB); described in `code/README.md` | action (Julia) | not run in a public copy of this directory |

The SHA-256 checksums of the published files are in `../../SHA256SUMS`; from `verification/`, `shasum -a 256 -c SHA256SUMS` compares them with the files of `../action/`. The setup also records the checksums of `../action/` when it runs and refuses to continue if the files change afterwards.
