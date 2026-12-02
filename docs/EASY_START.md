# Easy start — your campaign, in one page

For someone who has a design table and an assay budget, and no intention of
learning a command line. Two commands exist; the first is the one to use.

```bash
pip install -e .      # once
binderkit app         # opens a page in your browser
```

Drop in your table. Confirm what the columns are. Say how you filtered. Choose
what you want back. You get one HTML page with everything in it, which you can
forward to anyone.

Nothing leaves your machine. The page, the reference curve and the whole
analysis are local, and there is no network call in any of it.

---

## The four steps, and why each one is there

**1. Your design table.** CSV, TSV, Excel or Parquet, with any column names.
The page shows you what it read — the delimiter it guessed, the headers it
tidied, the first rows — because a tool that silently repairs its input is a
tool you cannot check.

**2. What each column is.** Five things are looked for: the confidence score
the designs were ranked on, the name of each design, which designs you ordered,
the measured outcome, and the target. Each comes back with the evidence behind
it, like *the header contains 'synthesis'; every value is yes/no-like*. Fix
anything wrong from the dropdown. Only the score is required.

**3. How you filtered.** The part no tool can do for you, and the part that
makes your hit rate mean something to anyone else. The page offers the
thresholds your table's own distributions point at — *this column stops dead at
0.55, which is a 1-in-16 coincidence* — and you tick the ones you actually
applied. A tick is **you** stating it; the report records it as declared by you.
What you leave unticked is recorded too, as considered and not confirmed.

**4. What you want back.** The report always. Optionally an order sheet for a
well budget, every design's probability of binding, and the reference curve
itself. Everything ticked arrives in the one page, with the tables written
beside it as CSV.

## What comes out

| File | What it is |
|---|---|
| `<name>_report.html` | the page: five judged sections, then whatever else you asked for, then how it was produced |
| `<name>_order_sheet.csv` | the designs to order, shaped for a synthesis order |
| `<name>_order_sheet.txt` | the paragraph to paste into a budget request |
| `<name>_probabilities.csv` | every design, its probability and its interval |
| `<name>_plan.json` | every choice you made, so the run repeats |

The HTML has no scripts and no external files. It opens from an email
attachment on a machine that has never seen this repository, and it will still
open in five years on a machine with no network.

## Any column names: how that works

Your table does not have to look like this repository's. The mapping is a
**crosswalk onto a controlled vocabulary** — a small set of canonical fields,
each with a list of spellings, and a normaliser that makes `ipSAE (mean)` and
`ipsae_mean` the same string. It is the same shape as the mapping step in
clinical data work (OMOP CDM ETL, CDISC SDTM annotation), where arbitrary
source columns are mapped onto a fixed model by a reviewable table rather than
by code, and the resolved mapping is kept as an artefact so a run can be read
back — Frictionless Data's Table Schema, in spirit if not in format.

Two properties of those systems are the ones worth copying, and both are here.

**Evidence, not names alone.** A column called `score` whose values run 0 to
100 is not a confidence score in [0, 1]. Every match carries name evidence
*and* value evidence, and the confidence is the weaker of the two.

**The mapping is written down.** What was read as what is in the plan file and
in the report, so a reader who was not there can see whether the tool read your
table the way you meant it.

So these all work, and all map to the same field:

```
ipsae_mean · iPSAE (mean) · iPSAE_Mean · ipsae average · confidence · score
ordered · Picked? · Sent For Synthesis · selected · plated · tested
bound · Binds? · SPR Result · hit · is_binder · outcome · label
```

and these values are all read the way you read them:

```
yes · Y · true · 1 · Bound · hit          ->  yes
no  · N · false · 0 · Not Bound · NOT_BOUND · non-binder  ->  no
blank · untested · n/a                    ->  nobody measured it
```

**What it will not do is map scales.** The reference curves are fitted on
ipSAE-family scores, because that is the only score the 1,320-design release
reports alongside wet-lab outcomes. A column recognised as ipTM, pLDDT, PAE,
RMSD or interface energy is named, described, and then **refused for
calibration** — it is a different quantity, sometimes on a different scale and
sometimes running the other way, and pushing it through the ipSAE curve would
look right and be wrong. The sections that need no curve — the filter ledger,
the selection fingerprint, the conditional hit rate — still run.

## The same thing from a terminal

```bash
binderkit prepare designs.xlsx -o plan.json   # read the table, propose a plan
# edit plan.json: move any suggestion you applied into `stages`
binderkit report designs.xlsx --record plan.json -o report.html --order-sheet 20
```

`prepare` prints which column it read as what and why, and writes the
suggestions into `suggested_stages`, **not** into `stages`, so nothing you did
not confirm can reach the ledger. `report` takes the same plan the page writes,
so a run started in the browser finishes in a script and the other way round.

`report` also works with no plan at all, on a table whose columns it has never
seen:

```bash
binderkit report designs.csv -o report.html
```

You get the fingerprint, the reference comparison and a `STOP` on the ledger,
because no filters were declared — which is the honest verdict, and the reason
step 3 exists.

## What this cannot do for you

Short version, with the full list in [`LIMITATIONS.md`](LIMITATIONS.md) section
7e.

- **It cannot know what you filtered on.** It can spot where a column's values
  stop dead, which catches about 95% of real cuts in testing and misses three
  kinds completely: a cut in a thin tail, a cut on a coarse integer column, and
  a cut on a column that is not in your file. **No suggestion is not evidence
  that you did not filter.**
- **It can suggest a cut you never made**, on about 4% of column edges in
  tables where nothing was filtered. That is why each one comes with its
  evidence and an unticked box, rather than arriving in the ledger.
- **A mapping can be confidently wrong** about a column that is named and
  shaped like one thing and means another. Read step 2 before you press the
  button; it takes ten seconds and it is printed in the report either way.
- **It is one person's program on one machine.** No accounts, no uploads, no
  authentication, loopback only. Do not expose it on a network interface.
